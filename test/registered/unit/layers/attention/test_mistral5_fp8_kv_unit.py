# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Mistral 5's explicitly selectable E4M3 attention K/V cache ("LeChonk FP8 KV").

CPU-only by design, like the DSA suite it sits beside: what has to be pinned before
any SM120 run is the *contract* — one E4M3 code per value and one raw uint8
binary32 exponent byte per 128 values, four per physical slot in K0 K1 V0 V1
order, written exactly once per store, moved with the row they belong to, and read
back through a dequantization that matches an oracle computed from the stored bytes
rather than from the values that went in. All of that is plain-torch arithmetic.

The one thing CPU coverage cannot settle is the Triton sparse-GQA kernel reading the
dequantized workspace; those cases are here too, skipped with the device, and they
compare the kernel against the same oracle the CPU path runs.

Nano's real KV shape is used throughout: 16 Q heads / 1 KV head / head_dim 256, a
4 x 128 learned FP8 indexer (separate from this cache and already FP8), top-2048.
"""

import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import mistral5_dsa_backend as B
from sglang.srt.layers.attention import mistral5_dsa_kernels as K
from sglang.srt.layers.attention import mistral5_fp8_kv as KV
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    MISTRAL5_DSA_INDEX_PAGE as INDEX_PAGE,
)
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    Mistral5DsaTokenToKVPool,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SOURCE = Path(__file__).resolve().parents[5] / "python" / "sglang" / "srt"
FP8_SOURCE = SOURCE / "layers" / "attention" / "mistral5_fp8_kv.py"
TOPK = 2048
SMALL_TOPK = 128
KV_HEAD_DIM = 256
HEAD_NUM = 1
INDEX_HEAD_DIM = 128
N_INDEX_HEADS = 4
Q_HEADS = 16
DSA_LAYERS = [1, 3]
FIRST_SLOT = INDEX_PAGE  # slots [0, page) are the pool's reserved padding page
TABLE_ROWS = 3
TABLE_WIDTH = 64 * 40  # > SMALL_TOPK, and room for a request's private tail
POOL_SIZE = FIRST_SLOT + TABLE_ROWS * TABLE_WIDTH


# --------------------------------------------------------------- CPU-side oracle


def _reference_scale(amax: float) -> float:
    """``ceil_to_pow2(amax / 448)`` by way of ``math``, floor included."""
    if amax == 0.0:
        return 0.0
    raw = amax / 448.0
    if raw >= 2.0**-126:
        exponent = math.ceil(math.log2(raw))
        if 2.0**exponent == raw:  # exact tie stays where it is
            return float(raw)
        return float(2.0**exponent)
    return 0.0  # rounds up past the subnormal range -> flushed


def _reference_exponent(scale: float) -> int:
    """Raw binary32 exponent field for an independent power-of-two scale."""
    if scale == 0.0:
        return 0
    # frexp returns (0.5, e) for 2**(e-1); binary32 stores e + 126.
    return math.frexp(scale)[1] + 126


def _exponent_to_float(byte: int) -> float:
    """Decode a raw binary32 exponent field without the production reader."""
    if byte == 0:
        return 0.0
    if byte == 255:
        return float("inf")
    return math.ldexp(1.0, byte - 127)


def _reference_row(values, group=128):
    """Independent (e4m3 bytes, raw exponent bytes) for one flat K or V row."""
    codes, exponents = [], []
    for start in range(0, len(values), group):
        block = [float(v) for v in values[start : start + group]]
        scale = _reference_scale(max((abs(v) for v in block), default=0.0))
        inv = 0.0 if scale == 0.0 else 1.0 / scale
        for v in block:
            q = max(-448.0, min(448.0, v * inv))
            codes.append(_e4m3_byte(q))
        exponents.append(_reference_exponent(scale))
    return codes, exponents


def _e4m3_byte(x: float) -> int:
    """Round-to-nearest-even E4M3FN byte, from the float, no torch involved."""
    if x == 0.0:
        return 0x00 if math.copysign(1.0, x) > 0 else 0x80
    sign = 0x80 if x < 0 else 0
    x = abs(x)
    if x >= 2.0**-6:  # normal: 3 mantissa bits, bias 7
        exponent = math.floor(math.log2(x))
        exponent = max(exponent, -6)
        step = 2.0 ** (exponent - 3)
        mantissa = round(x / step)
        if mantissa == 16:
            exponent, mantissa = exponent + 1, 8
        if exponent > 8:
            return sign | 0x7E  # saturate to 448 (the caller clamps first anyway)
        return sign | ((exponent + 7) << 3) | (mantissa - 8)
    step = 2.0**-9  # subnormal: no implicit leading bit
    mantissa = round(x / step)
    if mantissa == 8:
        return sign | (1 << 3)
    return sign | int(mantissa)


def _index_inputs(rows, query="zeros", device=None):
    """Index tensors for a step, all four on ``device``.

    A query that scores a key by its first coordinate when the selection has to be
    deterministic, and otherwise zeros: the index cache is maintained regardless of
    what these score. Every one of them lands on ``device`` rather than being moved
    there later, because a step that mixes a host index tensor with a device cache
    fails on the GPU and cannot fail on CPU, where the fixture was written.
    """
    one = torch.tensor(1.0, device=device, dtype=torch.float32)
    q = torch.zeros(rows, 1, INDEX_HEAD_DIM, device=device, dtype=torch.float8_e4m3fn)
    if query == "one_head":
        q[..., 0] = one.to(torch.float8_e4m3fn)
    return dict(
        dsa_index_q_fp8=q,
        dsa_index_weights=torch.ones(rows, 1, device=device),
        dsa_index_k_fp8=torch.zeros(
            rows, INDEX_HEAD_DIM, device=device, dtype=torch.float8_e4m3fn
        ),
        dsa_index_k_scale=torch.ones(rows, device=device),
    )


def _decode_reference(k_bytes, v_bytes, exponents, group=128):
    """Dequantize stored bytes with an independent raw-exponent oracle."""
    scales = [_exponent_to_float(b) for b in exponents]
    per_part = len(scales) // 2
    k = [
        _torch_e4m3_to_float(b) * scales[i // group]
        for i, b in enumerate(k_bytes[: per_part * group])
    ]
    v = [
        _torch_e4m3_to_float(b) * scales[per_part + i // group]
        for i, b in enumerate(v_bytes[: per_part * group])
    ]
    return torch.tensor(k), torch.tensor(v)


def _torch_e4m3_to_float(byte: int) -> float:
    return (
        torch.tensor([byte], dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
        .item()
    )


def _dense_attention(q, keys, values, sm_scale):
    """Plain fp32 attention over every row given — the oracle's attention stage."""
    scores = torch.einsum("hd,kd->hk", q.float(), keys.float()) * sm_scale
    probabilities = torch.softmax(scores, dim=-1)
    return torch.einsum("hk,kd->hd", probabilities, values.float())


# -------------------------------------------------------------- test fixtures

_PARALLEL = None


def setUpModule():
    global _PARALLEL
    _PARALLEL = patch.object(
        B,
        "get_parallel",
        new=lambda: SimpleNamespace(attn_tp_size=1, attn_tp_rank=0),
    )
    _PARALLEL.start()


def tearDownModule():
    _PARALLEL.stop()


def _text_config(index_topk=SMALL_TOPK, fp8_kv=True, scale_floor=None):
    text = SimpleNamespace(
        model_type="mistral5_text",
        hidden_size=1024,
        head_dim=KV_HEAD_DIM,
        num_attention_heads=Q_HEADS,
        num_key_value_heads=1,
        index_n_heads=N_INDEX_HEADS,
        index_head_dim=INDEX_HEAD_DIM,
        index_topk=index_topk,
        indexer_norm_eps=1e-6,
        dsa_fp8_kv_cache=fp8_kv,
    )
    if scale_floor is not None:
        text.dsa_fp8_kv_cache_scale_floor = scale_floor
    return text


def _nano_config(text):
    return SimpleNamespace(
        architectures=["Mistral5ForCausalLM"],
        model_type="mistral5",
        text_config=text,
        get_text_config=lambda: text,
    )


def _host_side_stores(pool):
    """Bind one host-side pool's writer so a CUDA runner does not steal it.

    ``memory_pool._set_kv_buffer_impl`` picks ``sglang::store_cache`` from the
    process-wide platform detection, not from the tensors it is handed, so where CUDA
    is visible every store this module makes -- including the ones into a pool built
    with ``device="cpu"`` -- goes to the CUDA-only JIT kernel and dies on the device
    mismatch before anything about where the row landed gets asserted. These pools
    therefore run that same production writer with only its accelerator branch off:
    the row views, the CPU custom op where the platform has one, and the scatter a
    CPU runner already takes all stay as they are, slot bound included -- the cache
    has exactly the ``size_limit`` rows, so an out-of-range slot still fails on the
    assignment. ``patch.multiple`` restores the detection even when a store raises,
    and a pool built on a real device is left alone, so the kernel path is still what
    the device-side fixture tests.
    """
    backing = pool.full_kv_pool
    write = backing._store_kv_layer

    def store(*args, **kwargs):
        with patch.multiple(memory_pool, _is_cuda=False, _is_hip=False):
            return write(*args, **kwargs)

    backing._store_kv_layer = store


def _pool(
    dtype=torch.float8_e4m3fn,
    layers=DSA_LAYERS,
    head_dim=KV_HEAD_DIM,
    head_num=HEAD_NUM,
    page_size=INDEX_PAGE,
    size=POOL_SIZE,
    device="cpu",
):
    pool = Mistral5DsaTokenToKVPool(
        size=size,
        dtype=dtype,
        page_size=page_size,
        head_num=head_num,
        head_dim=head_dim,
        full_attention_layer_ids=list(layers),
        device=str(device),
        mamba_pool=None,
        mistral5_index_head_dim=INDEX_HEAD_DIM,
    )
    if torch.device(device).type == "cpu":
        _host_side_stores(pool)
    return pool


def _req_to_token(rows=TABLE_ROWS, width=TABLE_WIDTH):
    table = torch.zeros(rows, width, dtype=torch.int64)
    for r in range(rows):
        table[r] = torch.arange(width) + FIRST_SLOT + r * width
    return table


def _runner(pool, table, context_len=1 << 20, text=None, fp8=True, device="cpu"):
    text = _text_config() if text is None else text
    model_dtype = torch.bfloat16
    model_config = SimpleNamespace(
        hf_config=_nano_config(text),
        hf_text_config=text,
        dtype=model_dtype,
        context_len=context_len,
        get_num_kv_heads=lambda tp: 1,
    )
    return SimpleNamespace(
        device=device,
        model_config=model_config,
        kv_cache_dtype=torch.float8_e4m3fn if fp8 else model_dtype,
        kv_cache_dtype_str="fp8_e4m3" if fp8 else "auto",
        page_size=INDEX_PAGE,
        token_to_kv_pool=pool,
        req_to_token_pool=SimpleNamespace(req_to_token=table),
        prefill_attention_backend_str="flashinfer",
        decode_attention_backend_str="flashinfer",
    )


class _FakeDense:
    """The wrapped dense backend: counts calls, never returns an answer by accident."""

    needs_cpu_seq_lens = False
    supports_ragged_verify_graph = False

    def __init__(self):
        self.extends = 0
        self.decodes = 0

    def init_forward_metadata(self, forward_batch):
        pass

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        pass

    def init_forward_metadata_in_graph(self, forward_batch):
        pass

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def shared_read_ends(self, forward_mode):
        return SharedReadEnds.IN_REPLAY

    @property
    def verify_mask(self):
        return None

    @property
    def data_type(self):
        return torch.bfloat16

    def _zero(self, q, layer):
        return torch.zeros(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self.extends += 1
        return self._zero(q, layer)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self.decodes += 1
        return self._zero(q, layer)


def _layer(layer_id=DSA_LAYERS[0]):
    return SimpleNamespace(
        layer_id=layer_id,
        tp_q_head_num=Q_HEADS,
        tp_k_head_num=1,
        tp_v_head_num=1,
        head_dim=KV_HEAD_DIM,
        qk_head_dim=KV_HEAD_DIM,
        v_head_dim=KV_HEAD_DIM,
        scaling=KV_HEAD_DIM**-0.5,
        sliding_window_size=-1,
    )


_MODE = SimpleNamespace(
    is_target_verify=lambda: False,
    is_extend=lambda: True,
    is_decode=lambda: False,
)
_DECODE_MODE = SimpleNamespace(
    is_target_verify=lambda: False,
    is_extend=lambda: False,
    is_decode=lambda: True,
)


class _HostlessLens:
    """A GPU-only ``seq_lens`` mirror: asking it for a host value would sync."""

    device = "cpu"

    def __init__(self, values):
        self.values = torch.tensor(values, dtype=torch.int64)

    def max(self):
        raise AssertionError("synced the batch inside a captured graph")

    @property
    def shape(self):
        """Metadata only: the causal bound can size-check the lengths it was handed
        without reading any of them, which is the whole point of this mirror."""
        return self.values.shape

    def to(self, dtype):
        return self.values.to(dtype)

    def clamp(self, *args, **kwargs):
        return self.values.clamp(*args, **kwargs)

    def __getitem__(self, item):
        return self.values[item]

    def reshape(self, *shape):
        return self.values.reshape(*shape)


def _extend_batch(table, prefix_lens, extend_lens, device=None):
    """The batch the scheduler hands the backend on an extend step."""
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    positions, out = [], []
    for req, (p, e) in enumerate(zip(prefix_lens, extend_lens)):
        positions.extend(range(p, p + e))
        out.extend(table[req, p : p + e].tolist())

    def on(tensor):
        # Everything the step indexes a device buffer with lives on that device;
        # the host mirror the step plan reads is the one exception.
        return tensor if device is None else tensor.to(device)

    return SimpleNamespace(
        batch_size=len(prefix_lens),
        req_pool_indices=on(torch.arange(len(prefix_lens), dtype=torch.int64)),
        seq_lens=on(torch.tensor(seq_lens, dtype=torch.int32)),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        extend_seq_lens=on(torch.tensor(extend_lens, dtype=torch.int32)),
        extend_seq_lens_cpu=list(extend_lens),
        extend_prefix_lens=on(torch.tensor(prefix_lens, dtype=torch.int32)),
        positions=on(torch.tensor(positions, dtype=torch.int64)),
        out_cache_loc=on(torch.tensor(out, dtype=torch.int64)),
        forward_mode=_MODE,
    )


def _decode_batch(table, seq_lens, device=None):
    n = len(seq_lens)

    def on(tensor):
        return tensor if device is None else tensor.to(device)

    return SimpleNamespace(
        batch_size=n,
        req_pool_indices=on(torch.arange(n, dtype=torch.int64)),
        seq_lens=on(torch.tensor(seq_lens, dtype=torch.int64)),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        extend_seq_lens=None,
        extend_seq_lens_cpu=None,
        extend_prefix_lens=None,
        positions=on(torch.tensor([s - 1 for s in seq_lens], dtype=torch.int64)),
        out_cache_loc=on(
            torch.tensor(
                [int(table[r, seq_lens[r] - 1]) for r in range(n)], dtype=torch.int64
            )
        ),
        forward_mode=_DECODE_MODE,
    )


def _kv(tokens, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, HEAD_NUM, KV_HEAD_DIM, generator=gen)


def _dequantize(k_rows, v_rows, scale_rows, slots, page_size=INDEX_PAGE):
    """``dequantize_rows`` with the fixture pool's page size (the padding page it
    reserves is part of the address space, not a row to attend)."""
    return KV.dequantize_rows(k_rows, v_rows, scale_rows, slots, page_size=page_size)


def _write(pool, layer_id, loc, k, v):
    pool.set_kv_buffer(
        SimpleNamespace(layer_id=layer_id),
        torch.as_tensor(loc, dtype=torch.int64, device=k.device),
        k.to(torch.bfloat16),
        v.to(torch.bfloat16),
    )


# ------------------------------------------------------------------ the format


class TestNativeFormat(unittest.TestCase):
    """One code per value, one raw exponent byte per 128, K0 K1 V0 V1."""

    def setUp(self):
        torch.manual_seed(3)
        self.k = _kv(6, seed=11).to(torch.bfloat16)
        self.v = _kv(6, seed=12).to(torch.bfloat16)

    def test_four_uint8_exponents_per_token_in_k0_k1_v0_v1_order(self):
        k_fp8, v_fp8, scales = KV.quantize_kv(self.k, self.v)
        self.assertEqual(k_fp8.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(scales.shape), (6, 4))
        self.assertEqual(scales.dtype, torch.uint8)
        # The raw field has the binary32 bias: zero is zero and 127 is 1.0.
        self.assertEqual(_exponent_to_float(0), 0.0)
        self.assertEqual(_exponent_to_float(127), 1.0)
        # K's two blocks first, then V's: each half prices head_dim / 128 of them.
        for row in range(6):
            for part, tensor in ((0, self.k), (2, self.v)):
                for block in range(2):
                    amax = float(
                        tensor[row, 0, block * 128 : (block + 1) * 128].abs().amax()
                    )
                    self.assertEqual(
                        scales[row, part + block].item(),
                        _reference_exponent(_reference_scale(amax)),
                        "exponent is not ceil_to_pow2(amax / 448) of its own block",
                    )

    def test_every_scale_is_a_power_of_two(self):
        _, _, scales = KV.quantize_kv(self.k * 1e6, self.v / 1e6)
        for value in scales.reshape(-1).tolist():
            mantissa, _ = math.frexp(_exponent_to_float(value))
            self.assertEqual(mantissa, 0.5, f"{value!r} is not 2**n")

    def test_a_zero_block_stores_scale_zero_and_reads_back_zero(self):
        k = self.k.clone()
        v = self.v.clone()
        k[2, 0, :128] = 0.0
        k_fp8, _, scales = KV.quantize_kv(k, v)
        self.assertEqual(scales[2, 0].item(), 0)
        self.assertEqual(float(k_fp8[2, 0, :128].float().abs().max()), 0.0)
        rows = FIRST_SLOT + 6
        k_rows = torch.zeros(rows, KV_HEAD_DIM, dtype=torch.float8_e4m3fn)
        scale_rows = torch.zeros(rows, 4, dtype=torch.uint8)
        k_rows[FIRST_SLOT:] = k_fp8.reshape(6, -1)
        scale_rows[FIRST_SLOT:] = scales
        k_dq, _, valid = _dequantize(
            k_rows, k_rows, scale_rows, torch.arange(FIRST_SLOT, rows)
        )
        self.assertTrue(bool(valid.all()))
        self.assertEqual(float(k_dq[2, :128].abs().max()), 0.0)

    def test_the_amax_floor_widens_the_block_before_the_exponent(self):
        """``dsa_fp8_kv_cache_scale_floor`` is the checkpoint's, and it is honored."""
        tiny = (self.k * 1e-9).float()
        plain = KV.quantize_kv(tiny, tiny)[2]
        floored = KV.quantize_kv(tiny, tiny, scale_floor=1e-6)[2]
        self.assertGreater(float(floored.min()), float(plain.min()))
        # 448 * 1e-6 is the amax floor, so no exponent goes below its ceil_to_pow2.
        floor = _reference_exponent(_reference_scale(448 * 1e-6))
        for row in floored.reshape(-1).tolist():
            self.assertGreaterEqual(row, floor)
            self.assertEqual(math.frexp(_exponent_to_float(row))[0], 0.5)

    def test_range_the_block_must_not_overflow(self):
        k = torch.full((1, 1, KV_HEAD_DIM), 700.0)  # amax / 448 = 1.5625 -> scale 2
        v = torch.full((1, 1, KV_HEAD_DIM), 448.0)
        k_fp8, _, scales = KV.quantize_kv(k, v)
        self.assertEqual(scales[0, :2].tolist(), [128, 128])  # binary32 exponent for 2
        self.assertEqual(_exponent_to_float(128), 2.0)
        # 700 / 2 = 350, and the E4M3 grid at that magnitude steps by 32.
        self.assertEqual(float(k_fp8.float().abs().max()), 352.0)
        self.assertLessEqual(float(k_fp8.float().abs().max()), 448.0)
        # An exact power-of-two amax needs no rounding up at all.
        _, _, exact = KV.quantize_kv(torch.full((1, 1, KV_HEAD_DIM), 448.0), v)
        self.assertEqual(exact[0, :2].tolist(), [127, 127])

    def test_quantizing_the_same_values_twice_gives_the_same_bytes(self):
        first = KV.quantize_kv(self.k, self.v)
        second = KV.quantize_kv(self.k.clone(), self.v.clone())
        for a, b in zip(first, second):
            self.assertTrue(
                torch.equal(a.view(torch.uint8), b.view(torch.uint8)),
                "the quantizer is not a function of its input",
            )

    def test_geometry_the_scale_row_cannot_hold_is_refused(self):
        for kwargs in (
            {"head_num": 2, "head_dim": 256},  # would need 8 scales
            {"head_num": 1, "head_dim": 96},  # not a whole number of blocks
            {"head_num": 1, "head_dim": 192},
            {"head_num": 1, "head_dim": 128, "v_head_dim": 256},  # K/V of two widths
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    KV.kv_scales_per_slot(**kwargs)
        self.assertEqual(
            KV.kv_scales_per_slot(head_num=2, head_dim=128),
            KV.MISTRAL5_FP8_KV_SCALES_PER_SLOT,
        )

    def test_a_page_granular_or_head_major_kv_layout_is_refused(self):
        """The reader gathers one row per slot; other layouts have none to gather."""
        pool = _pool()
        # What the guard reads on a real HND / page-major pool, faked at the label.
        pool.full_kv_pool.kv_cache_layout = "page_major_layer_major"
        with self.assertRaises(NotImplementedError) as ctx:
            pool._require_supported_fp8_geometry(head_num=1, head_dim=KV_HEAD_DIM)
        self.assertIn("page_major_layer_major", str(ctx.exception))


class TestPoolStore(unittest.TestCase):
    """The pool writes both halves of a row, at the slots it was given, once."""

    def setUp(self):
        self.pool = _pool()
        self.layer = SimpleNamespace(layer_id=DSA_LAYERS[0])

    def test_a_store_writes_payload_and_exponents_at_the_same_slots(self):
        loc = torch.tensor([FIRST_SLOT, FIRST_SLOT + 7, FIRST_SLOT + 65])
        k, v = _kv(3, seed=21).to(torch.bfloat16), _kv(3, seed=22).to(torch.bfloat16)
        _write(self.pool, DSA_LAYERS[0], loc, k, v)
        k_cache, v_cache = self.pool.get_kv_buffer(DSA_LAYERS[0])
        scales = self.pool.get_kv_scale_rows(DSA_LAYERS[0])
        self.assertEqual(k_cache.dtype, torch.float8_e4m3fn)
        for i, slot in enumerate(loc.tolist()):
            _, expected = _reference_row(k[i, 0].tolist())
            self.assertEqual(scales[slot, :2].tolist(), expected)
            k_dq, v_dq, _ = _dequantize(
                k_cache.reshape(k_cache.shape[0], -1),
                v_cache.reshape(v_cache.shape[0], -1),
                scales,
                torch.tensor([slot]),
            )
            ref_k, ref_v = _decode_reference(
                k_cache[slot, 0].view(torch.uint8).tolist(),
                v_cache[slot, 0].view(torch.uint8).tolist(),
                scales[slot].tolist(),
            )
            self.assertTrue(torch.equal(k_dq[0].float(), ref_k))
            self.assertTrue(torch.equal(v_dq[0].float(), ref_v))

    def test_discontiguous_slots_touch_nothing_else(self):
        scales = self.pool.get_kv_scale_rows(DSA_LAYERS[0])
        before = scales.clone()
        _write(
            self.pool,
            DSA_LAYERS[0],
            torch.tensor([FIRST_SLOT + 3, FIRST_SLOT + 900]),
            _kv(2, seed=31).to(torch.bfloat16),
            _kv(2, seed=32).to(torch.bfloat16),
        )
        changed = (scales != before).any(-1).nonzero().flatten().tolist()
        self.assertEqual(changed, [FIRST_SLOT + 3, FIRST_SLOT + 900])

    def test_scales_are_the_layers_of_the_layer_that_wrote_them(self):
        _write(
            self.pool,
            DSA_LAYERS[1],
            torch.tensor([FIRST_SLOT]),
            _kv(1, seed=41).to(torch.bfloat16),
            _kv(1, seed=42).to(torch.bfloat16),
        )
        rows = self.pool.kv_scales
        self.assertEqual(float(rows[0, FIRST_SLOT].abs().max()), 0.0)
        self.assertGreater(float(rows[1, FIRST_SLOT].abs().max()), 0.0)

    def test_an_unquantized_or_already_quantized_payload_is_refused(self):
        bf16 = _kv(1, seed=51).to(torch.bfloat16)
        fp8 = bf16.to(torch.float8_e4m3fn)
        with self.assertRaises(NotImplementedError):
            self.pool.set_kv_buffer(self.layer, torch.tensor([FIRST_SLOT]), fp8, fp8)
        with self.assertRaises(NotImplementedError):
            self.pool.set_kv_buffer(
                self.layer,
                torch.tensor([FIRST_SLOT]),
                bf16,
                bf16,
                0.5,  # a per-tensor descale would be a second quantization
                1.0,
            )
        # A scale *tensor* is the same refusal, and must not reach a truth test.
        with self.assertRaises(NotImplementedError):
            self.pool.set_kv_buffer(
                self.layer,
                torch.tensor([FIRST_SLOT]),
                bf16,
                bf16,
                torch.ones(1, 1),
                torch.ones(1, 1),
            )
        # Neither may have written anything: the cache stays what the last store made
        # it, rather than half a row.
        self.assertEqual(
            float(self.pool.get_kv_scale_rows(DSA_LAYERS[0]).abs().max()), 0.0
        )

    def test_the_bf16_control_pool_still_casts_without_scales(self):
        pool = _pool(dtype=torch.bfloat16)
        self.assertIsNone(pool.kv_scales)
        k = _kv(1, seed=61).to(torch.bfloat16)
        pool.set_kv_buffer(self.layer, torch.tensor([FIRST_SLOT]), k, k)
        self.assertTrue(
            torch.equal(pool.get_kv_buffer(DSA_LAYERS[0])[0][FIRST_SLOT], k[0])
        )

    def test_the_scale_buffer_is_page_viewable_and_counted(self):
        """Four uint8 exponent bytes per token; 256 bytes per 64-token page/layer."""
        rows, page_rows = self.pool.kv_scales, self.pool.kv_scales_page_pool
        self.assertEqual(rows.dtype, torch.uint8)
        self.assertEqual(rows.shape[-1], 4)
        self.assertEqual(tuple(page_rows[0].shape)[1], INDEX_PAGE * 4)
        self.assertEqual(page_rows[0].shape[1], 256)
        ptrs, lens, item_lens = self.pool.get_kv_scale_state_buf_infos()
        self.assertEqual(len(ptrs), len(DSA_LAYERS))
        self.assertEqual(item_lens, [INDEX_PAGE * 4] * len(DSA_LAYERS))
        self.assertEqual(lens, [rows.nbytes // len(DSA_LAYERS)] * len(DSA_LAYERS))
        # get_kv_size_bytes counts them, so the pool's own reported memory does.
        k_size, _ = self.pool.get_kv_size_bytes()
        self.assertGreaterEqual(k_size, rows.nbytes)
        self.assertEqual(
            rows.nbytes,
            len(DSA_LAYERS) * (POOL_SIZE + INDEX_PAGE) * KV.MISTRAL5_FP8_KV_SCALE_BYTES,
        )

    def test_a_store_of_a_zero_row_batch_needs_no_rows_to_infer_a_shape(self):
        """A padded step calls the writer with no tokens at all."""
        empty = torch.zeros(0, HEAD_NUM, KV_HEAD_DIM, dtype=torch.bfloat16)
        k_fp8, v_fp8, scales = KV.quantize_kv(empty, empty)
        self.assertEqual(tuple(k_fp8.shape), (0, HEAD_NUM, KV_HEAD_DIM))
        self.assertEqual(tuple(scales.shape), (0, KV.MISTRAL5_FP8_KV_SCALES_PER_SLOT))
        _write(
            self.pool,
            DSA_LAYERS[0],
            torch.tensor([], dtype=torch.int64),
            empty,
            empty,
        )


class TestMovementAndRetraction(unittest.TestCase):
    """A row that travels keeps its exponents, or dequantizes by the wrong power."""

    def setUp(self):
        self.pool = _pool()
        # The base pool's own CPU move (the tiled byte copy is a CUDA path).
        self.pool.full_kv_pool.use_native_move_kv_cache = True
        self.loc = torch.tensor([FIRST_SLOT + 4, FIRST_SLOT + 5])
        self.k = _kv(2, seed=71).to(torch.bfloat16)
        self.v = _kv(2, seed=72).to(torch.bfloat16)
        _write(self.pool, DSA_LAYERS[0], self.loc, self.k, self.v)

    def _read(self, slots):
        k_cache, v_cache = self.pool.get_kv_buffer(DSA_LAYERS[0])
        return _dequantize(
            k_cache.reshape(k_cache.shape[0], -1),
            v_cache.reshape(v_cache.shape[0], -1),
            self.pool.get_kv_scale_rows(DSA_LAYERS[0]),
            slots,
        )

    def test_moving_a_slot_moves_its_scales(self):
        before = self._read(self.loc)
        dst = torch.tensor([FIRST_SLOT + 200, FIRST_SLOT + 301])
        self.pool.move_kv_cache(dst, self.loc)
        after = self._read(dst)
        self.assertTrue(torch.equal(before[0], after[0]))
        self.assertTrue(torch.equal(before[1], after[1]))

    def test_a_retract_restore_round_trip_is_bit_identical(self):
        """A backed-up row comes back with the exponents it was written with."""
        before = self._read(self.loc)
        cpu = self.pool.get_cpu_copy(self.loc, mamba_indices=None)
        _, _, _, scales_cpu = cpu
        self.assertEqual(tuple(scales_cpu.shape), (len(DSA_LAYERS), 2, 4))
        k_cache, v_cache = self.pool.get_kv_buffer(DSA_LAYERS[0])
        self.pool.kv_scales[:, self.loc] = 0
        k_cache[self.loc] = 0
        v_cache[self.loc] = 0
        self.assertEqual(float(self._read(self.loc)[0].abs().max()), 0.0)
        self.pool.load_cpu_copy(cpu, self.loc, mamba_indices=None)
        self.assertEqual(
            scales_cpu[0].tolist(),
            self.pool.get_kv_scale_rows(DSA_LAYERS[0])[self.loc].tolist(),
        )
        after = self._read(self.loc)
        self.assertTrue(torch.equal(before[0], after[0]))
        self.assertTrue(torch.equal(before[1], after[1]))

    def test_old_fp32_scale_snapshot_is_refused_before_mutation(self):
        cpu = self.pool.get_cpu_copy(self.loc, mamba_indices=None)
        old_cpu = (*cpu[:3], torch.ones_like(cpu[3], dtype=torch.float32))
        k_cache, v_cache = self.pool.get_kv_buffer(DSA_LAYERS[0])
        old_k = k_cache[self.loc].view(torch.uint8).clone()
        old_v = v_cache[self.loc].view(torch.uint8).clone()
        k_cache[self.loc] = torch.bitwise_not(old_k).view(torch.float8_e4m3fn)
        v_cache[self.loc] = torch.bitwise_not(old_v).view(torch.float8_e4m3fn)
        self.assertFalse(torch.equal(k_cache[self.loc].view(torch.uint8), old_k))
        self.assertFalse(torch.equal(v_cache[self.loc].view(torch.uint8), old_v))
        before = (
            k_cache.view(torch.uint8).clone(),
            v_cache.view(torch.uint8).clone(),
            self.pool.kv_scales.clone(),
        )
        with self.assertRaisesRegex(TypeError, "uint8"):
            self.pool.load_cpu_copy(old_cpu, self.loc, mamba_indices=None)
        for current, previous in zip(
            (k_cache.view(torch.uint8), v_cache.view(torch.uint8), self.pool.kv_scales),
            before,
        ):
            self.assertTrue(torch.equal(current, previous))


# ------------------------------------------------------------------- the reader


class TestScaleAwareAttention(unittest.TestCase):
    """The read path against an oracle decoded from the stored bytes."""

    def setUp(self):
        self.pool = _pool()
        self.table = _req_to_token()
        self.backend = B.Mistral5DsaAttnBackend(
            _runner(self.pool, self.table), _FakeDense()
        )
        self.layer = _layer()

    def _fill(self, req, length, seed=91):
        k = _kv(length, seed=seed).to(torch.bfloat16)
        v = _kv(length, seed=seed + 1).to(torch.bfloat16)
        loc = self.table[req, :length]
        _write(self.pool, DSA_LAYERS[0], loc, k, v)
        return loc

    def _oracle(self, query, slots):
        """Dense fp32 attention for one query over the stored rows of ``slots``."""
        k_cache, v_cache = self.pool.get_kv_buffer(DSA_LAYERS[0])
        rows = self.pool.get_kv_scale_rows(DSA_LAYERS[0])
        keys, values = [], []
        for slot in slots.tolist():
            k_bytes = k_cache[slot, 0].view(torch.uint8).tolist()
            v_bytes = v_cache[slot, 0].view(torch.uint8).tolist()
            decoded = _decode_reference(k_bytes, v_bytes, rows[slot].tolist())
            keys.append(decoded[0].to(torch.bfloat16))
            values.append(decoded[1].to(torch.bfloat16))
        return _dense_attention(
            query.reshape(1, -1),
            torch.stack(keys),
            torch.stack(values),
            self.layer.scaling,
        ).squeeze(0)

    def test_dense_prefix_matches_the_dequantized_oracle(self):
        """The first prompt, at or below top-k: every causal key, scale-aware."""
        length = SMALL_TOPK - 8
        loc = self._fill(0, length)
        batch = _extend_batch(self.table, [0], [length])
        self.backend.init_forward_metadata(batch)
        gen = torch.Generator().manual_seed(93)
        q = torch.randn(length, Q_HEADS * KV_HEAD_DIM, generator=gen).to(torch.bfloat16)
        out = self.backend.forward_extend(
            q,
            _kv(length, seed=94).to(torch.bfloat16),
            _kv(length, seed=95).to(torch.bfloat16),
            self.layer,
            batch,
            True,
            **_index_inputs(length),
        )
        self.assertFalse(self.backend.is_sparse)
        # Row 0 attends to nothing but itself; the last row to the whole prefix. The
        # oracle is handed the very query the layer was handed, and the causal bound
        # is exactly the leading count the row is allowed to read.
        for row in (0, length - 1):
            query = q[row].view(Q_HEADS, KV_HEAD_DIM)[0]
            expected = self._oracle(query, loc[: row + 1])
            got = out[row].view(Q_HEADS, KV_HEAD_DIM)[0]
            self.assertLess(
                (got.float() - expected.float()).abs().max(),
                3e-2,
                f"row {row} of a dense E4M3 prefix does not match the oracle",
            )

    def test_the_dense_prefix_does_not_read_past_its_own_causal_length(self):
        """The columns past a row's length hold the next request's slots, not -1."""
        loc = self._fill(0, 64)
        self._fill(1, 64, seed=99)
        rows = KV.causal_window_slots(
            self.table[0, :128],
            torch.tensor([17]),
            page_size=INDEX_PAGE,
            num_slots=self.pool.kv_scales.shape[1],
        )
        self.assertEqual(int((rows >= 0).sum()), 17)
        self.assertEqual(rows[:17].tolist(), loc[:17].tolist())
        self.assertTrue(bool((rows[17:] == -1).all()))

    def test_sparse_rows_match_the_oracle_over_the_kept_keys(self):
        length = 300
        loc = self._fill(0, length)
        batch = _decode_batch(self.table, [length])
        self.backend.init_forward_metadata(batch)
        q = (
            _kv(1, seed=101)
            .to(torch.bfloat16)
            .reshape(1, 1, KV_HEAD_DIM)
            .repeat(1, Q_HEADS, 1)
        )
        k_cache, v_cache = self.pool.get_kv_buffer(DSA_LAYERS[0])
        scale_rows = self.pool.get_kv_scale_rows(DSA_LAYERS[0])
        keys, values = [], []
        for slot in loc.tolist():
            decoded = _decode_reference(
                k_cache[slot, 0].view(torch.uint8).tolist(),
                v_cache[slot, 0].view(torch.uint8).tolist(),
                scale_rows[slot].tolist(),
            )
            keys.append(decoded[0].to(torch.bfloat16))
            values.append(decoded[1].to(torch.bfloat16))
        out = KV.sparse_mqa_attention_fp8(
            q,
            self.pool.get_kv_buffer(DSA_LAYERS[0])[0],
            self.pool.get_kv_buffer(DSA_LAYERS[0])[1],
            self.pool.get_kv_scale_rows(DSA_LAYERS[0]),
            loc.reshape(1, -1),
            sm_scale=self.layer.scaling,
            kv_lens=torch.tensor([length], dtype=torch.int32),
            page_size=INDEX_PAGE,
        )
        expected = _dense_attention(
            q[0], torch.stack(keys), torch.stack(values), self.layer.scaling
        )
        self.assertLess((out[0] - expected).abs().max(), 1e-2)

    def test_masked_and_out_of_range_slots_read_as_zeros_not_as_garbage(self):
        k_cache, v_cache = self.pool.get_kv_buffer(DSA_LAYERS[0])
        scales = self.pool.get_kv_scale_rows(DSA_LAYERS[0])
        _write(
            self.pool,
            DSA_LAYERS[0],
            torch.tensor([FIRST_SLOT]),
            _kv(1, seed=111).to(torch.bfloat16),
            _kv(1, seed=112).to(torch.bfloat16),
        )
        slots = torch.tensor([[FIRST_SLOT, -1, 0, scales.shape[0] + 5]])
        k, v, _ = _dequantize(
            k_cache.reshape(k_cache.shape[0], -1),
            v_cache.reshape(v_cache.shape[0], -1),
            scales,
            slots,
        )
        self.assertGreater(float(k[0, 0].abs().max()), 0.0)
        self.assertEqual(float(k[0, 1:].abs().max()), 0.0)
        self.assertEqual(float(v[0, 1:].abs().max()), 0.0)

    def test_a_nan_in_a_masked_row_cannot_poison_the_output(self):
        """The reserved padding page holds someone else's residue; it must not leak.

        A masked slot is steered to row 0, which is the allocator's scratch page and
        is therefore whatever the last padded step wrote -- here deliberately the one
        byte pattern (E4M3 NaN, non-finite exponent) that turns ``0 * garbage`` into NaN
        and a masked column into a NaN output.
        """
        k_cache, v_cache = self.pool.get_kv_buffer(DSA_LAYERS[0])
        scales = self.pool.get_kv_scale_rows(DSA_LAYERS[0])
        _write(
            self.pool,
            DSA_LAYERS[0],
            torch.tensor([FIRST_SLOT]),
            _kv(1, seed=111).to(torch.bfloat16),
            _kv(1, seed=112).to(torch.bfloat16),
        )
        k_cache[0] = torch.full(
            (1, 1, KV_HEAD_DIM), float("nan"), dtype=torch.float32
        ).to(torch.float8_e4m3fn)
        scales[0] = 255  # binary32 exponent field for infinity
        k, v, _ = _dequantize(
            k_cache.reshape(k_cache.shape[0], -1),
            v_cache.reshape(v_cache.shape[0], -1),
            scales,
            torch.tensor([[FIRST_SLOT, -1]]),
        )
        self.assertTrue(bool(torch.isfinite(k).all()), "a masked row leaked a NaN")
        self.assertTrue(bool(torch.isfinite(v).all()), "a masked row leaked a NaN")
        self.assertGreater(float(k[0, 0].abs().max()), 0.0)
        self.assertEqual(float(k[0, 1].abs().max()), 0.0)


class TestTransientWorkspace(unittest.TestCase):
    """What the read path materializes, and what bounds it."""

    def test_the_workspace_shape_is_the_selection_not_the_context(self):
        rows, width, dim = 5, 128, KV_HEAD_DIM
        # One E4M3 row plus one BF16 row per selected value, each side, and 33 bytes
        # of scales / masks / remap per selected slot: proportional to the selection,
        # never to the context the selection came out of.
        self.assertEqual(
            KV.dequant_workspace_bytes(rows, width, dim),
            2 * rows * width * dim * (1 + 2) + rows * width * 34,
        )
        # Linear in the chunk's rows, and in nothing else: doubling the chunk doubles
        # the workspace, doubling the *context* does not change it at all.
        self.assertEqual(
            KV.dequant_workspace_bytes(2 * rows, width, dim),
            2 * KV.dequant_workspace_bytes(rows, width, dim),
        )

    def test_a_long_prefill_is_chunked_to_the_budget(self):
        """The gather is bounded by rows x topk x dim, never by the whole prefix."""
        from sglang.srt.layers.attention.mistral5_dsa_kernels import (
            SCORE_CHUNK_BYTES,
            attention_row_chunk,
        )

        rows, width, heads, dim = 4096, TOPK, Q_HEADS, KV_HEAD_DIM
        budget = SCORE_CHUNK_BYTES // 2
        chunk = attention_row_chunk(rows, width, heads, dim, budget=budget)
        self.assertLess(chunk, rows)
        peak = KV.dequant_workspace_bytes(chunk, width, dim)
        self.assertLessEqual(peak, budget)
        # The number the run reports, pinned: at Nano's shape the E4M3 read costs one
        # chunk of BF16 keys and values per layer, and the 4096-row prefill it serves
        # would cost 12 GiB if the whole selected context were expanded per row.
        self.assertEqual((chunk, peak), (61, 196_136_960))
        self.assertEqual(KV.dequant_workspace_bytes(rows, width, dim) // 2**30, 12)
        got = KV.sparse_mqa_attention_fp8(
            torch.zeros(2, heads, dim),
            torch.zeros(128, 1, dim, dtype=torch.float8_e4m3fn),
            torch.zeros(128, 1, dim, dtype=torch.float8_e4m3fn),
            torch.full((128, 4), 127, dtype=torch.uint8),
            (torch.arange(2 * width).reshape(2, width) % 64) + INDEX_PAGE,
            sm_scale=0.1,
            kv_lens=torch.tensor([width, width // 2], dtype=torch.int32),
            page_size=INDEX_PAGE,
        )
        self.assertEqual(tuple(got.shape), (2, heads, dim))
        self.assertEqual(float(got.abs().max()), 0.0)


class TestPathsAndGuards(unittest.TestCase):
    """Who writes, who reads, and what is refused instead of degraded."""

    def setUp(self):
        self.pool = _pool()
        self.table = _req_to_token()
        self.backend = B.Mistral5DsaAttnBackend(
            _runner(self.pool, self.table), _FakeDense()
        )
        self.layer = _layer()

    def _inputs(self, rows):
        return _index_inputs(rows)

    def test_kv_is_written_once_per_layer_step_and_not_at_all_without_save(self):
        writes = []
        real = self.pool.set_kv_buffer

        def counting(*args, **kwargs):
            writes.append(args[1].numel())
            return real(*args, **kwargs)

        batch = _extend_batch(self.table, [0], [8])
        with patch.object(self.pool, "set_kv_buffer", counting):
            self.backend.init_forward_metadata(batch)
            args = (
                torch.zeros(8, Q_HEADS * KV_HEAD_DIM),
                _kv(8, 1).to(torch.bfloat16),
                _kv(8, 2).to(torch.bfloat16),
                self.layer,
                batch,
            )
            self.backend.forward_extend(*args, True, **self._inputs(8))
            self.assertEqual(writes, [8])
            writes.clear()
            self.backend.forward_extend(*args, False, **self._inputs(8))
            self.assertEqual(writes, [])

    def test_save_kv_cache_false_still_writes_nothing_on_a_dense_prefix(self):
        self.backend.is_sparse = True
        batch = _decode_batch(self.table, [SMALL_TOPK + 1])
        self.backend.init_forward_metadata(batch)
        writes = []
        real = self.pool.set_kv_buffer
        with patch.object(
            self.pool,
            "set_kv_buffer",
            lambda *a, **k: writes.append(1) or real(*a, **k),
        ):
            q = torch.zeros(1, Q_HEADS * KV_HEAD_DIM, dtype=torch.bfloat16)
            self.backend.forward_decode(
                q,
                _kv(1, 3).to(torch.bfloat16),
                _kv(1, 4).to(torch.bfloat16),
                self.layer,
                batch,
                False,
                **self._inputs(1),
            )
        self.assertEqual(writes, [])

    def test_a_dense_step_handed_to_the_wrapped_backend_is_refused(self):
        """The E4M3 cache has no dense-kernel reader, so nothing goes there quietly."""
        batch = _decode_batch(self.table, [SMALL_TOPK + 1])
        self.backend.init_forward_metadata(batch)
        q = torch.zeros(1, Q_HEADS * KV_HEAD_DIM, dtype=torch.bfloat16)
        dense = _FakeDense()
        self.backend._dense_backend = dense
        with self.assertRaisesRegex(NotImplementedError, "dense backend"):
            self.backend.forward_decode(q, q, q, _layer(2), batch, True)
        self.assertEqual(dense.decodes, 0)

    def test_the_scale_floor_of_the_checkpoint_reaches_the_pool(self):
        text = _text_config(scale_floor=1e-4)
        pool = _pool()
        backend = B.Mistral5DsaAttnBackend(
            _runner(pool, _req_to_token(), text=text), _FakeDense()
        )
        self.assertEqual(backend.kv_scale_floor, 1e-4)
        self.assertEqual(pool.kv_scale_floor, 1e-4)

    def test_a_checkpoint_without_an_fp8_kv_cache_is_refused_by_name(self):
        runner = _runner(_pool(), _req_to_token(), text=_text_config(fp8_kv=False))
        with self.assertRaises(NotImplementedError) as ctx:
            B.create_mistral5_dsa_backend(runner, _FakeDense())
        self.assertIn("dsa_fp8_kv_cache", str(ctx.exception))

    def test_a_dense_only_context_refuses_the_fp8_cache(self):
        """Below top-k every step stays dense, and dense cannot read this cache."""
        runner = _runner(
            _pool(), _req_to_token(), context_len=SMALL_TOPK, text=_text_config()
        )
        with self.assertRaises(NotImplementedError) as ctx:
            B.create_mistral5_dsa_backend(runner, _FakeDense())
        self.assertIn("--kv-cache-dtype auto", str(ctx.exception))

    def test_a_pool_without_scales_cannot_serve_an_fp8_cache(self):
        runner = _runner(_pool(dtype=torch.bfloat16), _req_to_token())
        with self.assertRaises(TypeError):
            B.Mistral5DsaAttnBackend(runner, _FakeDense())

    def test_pd_disaggregation_is_refused_until_the_scales_can_transfer(self):
        """The payload has a transfer component; these exponents do not (yet)."""
        runner = _runner(_pool(), _req_to_token())
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                runner.server_args = SimpleNamespace(disaggregation_mode=mode)
                with self.assertRaises(NotImplementedError) as ctx:
                    B.Mistral5DsaAttnBackend(runner, _FakeDense())
                self.assertIn("get_kv_scale_state_buf_infos", str(ctx.exception))
        runner.server_args = SimpleNamespace(disaggregation_mode="null")
        self.assertTrue(B.Mistral5DsaAttnBackend(runner, _FakeDense()).is_fp8_kv)

    def test_the_bf16_control_path_is_unchanged(self):
        pool = _pool(dtype=torch.bfloat16)
        backend = B.Mistral5DsaAttnBackend(
            _runner(pool, _req_to_token(), fp8=False), _FakeDense()
        )
        self.assertFalse(backend.is_fp8_kv)
        seen = {}

        def fake(q, k_cache, v_cache, slots, sm_scale, *, kv_lens, kernel=None):
            seen["kv_lens"] = kv_lens
            return torch.zeros(q.shape[0], q.shape[1], q.shape[2], dtype=q.dtype)

        batch = _decode_batch(self.table, [SMALL_TOPK + 1])
        backend.init_forward_metadata(batch)
        with patch.object(K, "sparse_mqa_attention", fake):
            q = torch.zeros(1, Q_HEADS * KV_HEAD_DIM, dtype=torch.bfloat16)
            backend.forward_decode(q, q, q, self.layer, batch, False, **self._inputs(1))
        self.assertEqual(int(seen["kv_lens"][0]), SMALL_TOPK)

    def test_the_read_path_syncs_nothing_a_captured_graph_could_trip_over(self):
        """Source assertion: no host round-trip anywhere in the E4M3 read path."""
        tree = ast.parse(FP8_SOURCE.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(
                    node.func.attr,
                    ("item", "tolist", "numpy", "cpu"),
                    ast.dump(node)[:80],
                )


class TestDecodeGraphReplay(unittest.TestCase):
    """Capture plans the table; replay reads live lengths through the FP8 path."""

    def setUp(self):
        self.pool = _pool()
        self.table = _req_to_token()
        self.backend = B.Mistral5DsaAttnBackend(
            _runner(self.pool, self.table), _FakeDense()
        )
        self.layer = _layer()
        for req in range(2):
            _write(
                self.pool,
                DSA_LAYERS[0],
                self.table[req, : SMALL_TOPK + 1],
                _kv(SMALL_TOPK + 1, seed=200 + req).to(torch.bfloat16),
                _kv(SMALL_TOPK + 1, seed=300 + req).to(torch.bfloat16),
            )
            K.store_index_k(
                self.pool.get_index_k_packed_buffer(DSA_LAYERS[0]),
                self.table[req, : SMALL_TOPK + 1],
                torch.full((SMALL_TOPK + 1, INDEX_HEAD_DIM), 1.0).to(
                    torch.float8_e4m3fn
                ),
                torch.ones(SMALL_TOPK + 1),
                index_head_dim=INDEX_HEAD_DIM,
            )

    def _captured(self, lengths):
        batch = _decode_batch(self.table, lengths)
        batch.seq_lens = _HostlessLens(lengths)
        return batch

    def test_replay_reads_the_live_length_not_the_capture_dummy(self):
        batch = self._captured([SMALL_TOPK + 1])
        captured = batch.seq_lens.values
        with patch.object(torch.cuda, "is_current_stream_capturing", lambda: True):
            self.backend.init_forward_metadata_out_graph(batch, in_capture=True)
            self.assertTrue(self.backend.is_sparse)
            first = self.backend.forward_decode(
                torch.zeros(1, Q_HEADS * KV_HEAD_DIM, dtype=torch.bfloat16),
                _kv(1, 5).to(torch.bfloat16),
                _kv(1, 6).to(torch.bfloat16),
                self.layer,
                batch,
                False,
                **_index_inputs(1),
            )
            # Replay shortens the live sequence in the buffer the graph already
            # captured -- it never hands the backend a new tensor to find.
            captured.fill_(17)
            self.backend.init_forward_metadata_in_graph(batch)
            second = self.backend.forward_decode(
                torch.zeros(1, Q_HEADS * KV_HEAD_DIM, dtype=torch.bfloat16),
                _kv(1, 5).to(torch.bfloat16),
                _kv(1, 6).to(torch.bfloat16),
                self.layer,
                batch,
                False,
                **_index_inputs(1),
            )
        self.assertEqual(tuple(first.shape), (1, Q_HEADS * KV_HEAD_DIM))
        self.assertFalse(torch.equal(first, second))
        self.assertIs(self.backend.rows.context_lens.values, captured)
        self.assertEqual(int(self.backend.rows.context_lens[0]), 17)


class TestChunkedExtensionAcrossTopK(unittest.TestCase):
    """One request's steps, at Nano's real top-2048, across the sparse boundary.

    The first prompt is chunked, so the same request is dense on one step and sparse on
    the next, and the switch must not lose or double-write a token: the KV and index
    bytes are written by whichever step brought them in, and read back -- with their
    scales -- by the reader that step happens to use.
    """

    def setUp(self):
        self.text = _text_config(index_topk=TOPK)
        self.pool = _pool()
        # A table and a pool wide enough for one request's whole 2056-token prefix.
        self.table = _req_to_token(rows=2, width=TOPK + 128)
        self.backend = B.Mistral5DsaAttnBackend(
            _runner(self.pool, self.table, text=self.text), _FakeDense()
        )
        self.layer = _layer()
        loc = torch.cat([self.table[0, :TOPK], self.table[1, :TOPK]])
        # Every committed row of both requests holds the same K and the same V, and
        # the same index key, so the answer to any query is that V exactly -- see the
        # assertions. The scale buffer proves the rest: the exponents have to be right
        # for a mean of identical rows to come back as the row's own value.
        _write(
            self.pool,
            DSA_LAYERS[0],
            loc,
            torch.ones(len(loc), 1, KV_HEAD_DIM, dtype=torch.bfloat16),
            torch.full((len(loc), 1, KV_HEAD_DIM), 2.0, dtype=torch.bfloat16),
        )
        K.store_index_k(
            self.pool.get_index_k_packed_buffer(DSA_LAYERS[0]),
            loc,
            torch.ones(len(loc), INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn),
            torch.ones(len(loc)),
            index_head_dim=INDEX_HEAD_DIM,
        )
        self.new_k = torch.zeros(8, 1, KV_HEAD_DIM, dtype=torch.bfloat16)
        self.new_v = torch.zeros(8, 1, KV_HEAD_DIM, dtype=torch.bfloat16)

    def _batch(self, prefix, count, requests=(0,)):
        batch = _extend_batch(
            self.table, [prefix] * len(requests), [count] * len(requests)
        )
        batch.req_pool_indices = torch.tensor(list(requests), dtype=torch.int64)
        return batch

    def _extend(self, batch, rows, seed=1234):
        self.backend.init_forward_metadata(batch)
        gen = torch.Generator().manual_seed(seed)
        q = torch.randn(rows, Q_HEADS * KV_HEAD_DIM, generator=gen).to(torch.bfloat16)
        return self.backend.forward_extend(
            q,
            # The step's own K/V matches what is already committed, but its index key
            # is zero: the newest tokens are unscoreable, which makes them exactly the
            # shed the boundary has to produce, and every causal key is still V = 2.
            torch.ones(rows, 1, KV_HEAD_DIM, dtype=torch.bfloat16),
            torch.full((rows, 1, KV_HEAD_DIM), 2.0, dtype=torch.bfloat16),
            self.layer,
            batch,
            True,
            **_index_inputs(rows, query="one_head"),
        )

    def test_the_last_dense_chunk_is_exact(self):
        out = self._extend(self._batch(TOPK - 64, 64), 64)
        self.assertFalse(self.backend.is_sparse)
        self.assertEqual(tuple(out.shape), (64, Q_HEADS * KV_HEAD_DIM))
        # Every one of the 64 rows read only committed rows, all of them V = 2.0, so a
        # dense prefix that stayed scale-aware returns 2.0 -- and an unscaled read of
        # these E4M3 bytes (whose codes are nowhere near 2.0) would not.
        self.assertLess((out.float() - 2.0).abs().max(), 1e-3)

    def test_the_first_sparse_chunk_sheds_the_keys_it_just_wrote(self):
        batch = self._batch(TOPK, 8)
        out = self._extend(batch, 8)
        self.assertTrue(self.backend.is_sparse)
        self.assertEqual(tuple(out.shape), (8, Q_HEADS * KV_HEAD_DIM))
        slots, valid = self.backend._select_slots(
            self.layer,
            batch,
            _index_inputs(8, query="one_head")["dsa_index_q_fp8"],
            torch.ones(8, 1),
            self.backend.rows,
            self.backend.score_width_step,
        )
        self.assertEqual(valid.max().item(), TOPK)
        kept = {int(v) for v in slots.reshape(-1).tolist() if v >= 0}
        causal = set(self.table[0, : TOPK + 8].tolist())
        self.assertEqual(kept, causal - set(self.table[0, TOPK : TOPK + 8].tolist()))
        # Those eight rows therefore attend the 2048 committed keys and none of their
        # own zero rows: the mean is still exactly 2.0, one token past the boundary.
        self.assertLess((out.float() - 2.0).abs().max(), 1e-3)

    def test_mixed_requests_read_only_their_own_rows(self):
        """Two requests in one sparse step: each row's answer comes from its slots."""
        batch = self._batch(TOPK, 8, requests=(0, 1))
        out = self._extend(batch, 16, seed=4321)
        self.assertEqual(tuple(out.shape), (16, Q_HEADS * KV_HEAD_DIM))
        slots, valid = self.backend._select_slots(
            self.layer,
            batch,
            _index_inputs(16, query="one_head")["dsa_index_q_fp8"],
            torch.ones(16, 1),
            self.backend.rows,
            self.backend.score_width_step,
        )
        runs = [set(self.table[r].tolist()) for r in (0, 1)]
        for row in range(16):
            row_slots = {int(v) for v in slots[row].tolist() if v >= 0}
            self.assertTrue(
                row_slots <= runs[row // 8],
                f"row {row} selected a slot outside request {row // 8}'s run",
            )
        self.assertEqual(int(valid.min()), TOPK)
        # Same reason as above, and this is the cross-request leak: a row that read
        # the other request's run would still see 2.0, but a row that read the gap
        # between the two runs -- an unwritten slot, whose scales are still zero --
        # would see its mean dragged toward zero.
        self.assertLess((out.float() - 2.0).abs().max(), 1e-3)


class TestSlotValidity(unittest.TestCase):
    """A slot that names no row is dropped, not attended as an innocuous zero.

    The reviewer's case, exactly: 130 E4M3 rows of ones; exponent 127 (scale 1) on
    every real row, exponent 130 (scale 8) on the rest of the allocator's reserved
    page so a leak shows as a value, and a non-finite exponent on row 0 so a leak
    shows as NaN. A query of zeros scores
    every column the same, so whatever survives the mask decides the answer outright:
    one row means the reference value, two means it was diluted, and the poisoned row
    would poison the whole output.
    """

    NUM_SLOTS = 130

    def _cache(self, page_size, num_slots=NUM_SLOTS):
        """E4M3 ones: real rows scaled by 1, padding by 8, row 0 poisoned.

        Row ``page_size + 1`` carries V = 3 so a pair of real rows averages to 2, and
        an attended padding row averages to 4.5 -- a dropped column and a diluted one
        cannot be confused, and neither can a poisoned one.
        """
        pool = _pool(
            page_size=page_size,
            size=num_slots - page_size,
            layers=[DSA_LAYERS[0]],
        )
        k_cache, v_cache = pool.get_kv_buffer(DSA_LAYERS[0])
        scales = pool.get_kv_scale_rows(DSA_LAYERS[0])
        k_cache[:] = torch.tensor(1.0).to(torch.float8_e4m3fn)
        v_cache[:] = torch.tensor(1.0).to(torch.float8_e4m3fn)
        v_cache[page_size + 1] = torch.tensor(3.0).to(torch.float8_e4m3fn)
        scales[:] = 130  # raw binary32 exponent for scale 8
        scales[0] = 255  # raw binary32 exponent for infinity
        scales[page_size:] = 127  # raw binary32 exponent for scale 1
        return pool, k_cache, v_cache, scales

    def _row(
        self, pool, k_cache, v_cache, scales, slots, kv_lens, page_size, kernel=None
    ):
        out = KV.sparse_mqa_attention_fp8(
            torch.zeros(len(slots), Q_HEADS, KV_HEAD_DIM),
            k_cache,
            v_cache,
            scales,
            torch.tensor(slots, dtype=torch.int64),
            sm_scale=0.1,
            kv_lens=torch.tensor(kv_lens, dtype=torch.int32),
            page_size=page_size,
            kernel=kernel,
        )
        return out[:, 0, 0]

    def test_reserved_poisoned_and_out_of_range_slots_are_not_attended(self):
        for page_size in (INDEX_PAGE, 2 * INDEX_PAGE):
            with self.subTest(page_size=page_size):
                pool, k, v, scales = self._cache(page_size)
                real = (page_size, page_size + 1)
                both = self._row(
                    pool, k, v, scales, [list(real)], [2], page_size=page_size
                )[0]
                # Exactly (1 + 3) / 2, so the workspace's own row 0 stayed a key.
                self.assertAlmostEqual(float(both), 2.0, places=6)
                decoys = [0, page_size // 2, self.NUM_SLOTS + 4, -1]
                for decoy in decoys:
                    got = self._row(
                        pool, k, v, scales, [[real[0], decoy]], [2], page_size=page_size
                    )[0]
                    self.assertTrue(
                        bool(torch.isfinite(got)), f"decoy {decoy} leaked a NaN"
                    )
                    # Only the real row survived: an attended one would average to
                    # 4.5 (padding, V = 1 * 8) or 0.5 (past the pool, zeroed here).
                    self.assertAlmostEqual(float(got), 1.0, places=6)

    def _spy_kernel(self, seen):
        """Stands in for the Triton entry point and records what it would be handed."""

        def kernel(q, k_ws, v_ws, indices, cu_q, cu_k, kv_lens, scale, max_q):
            seen["indices"] = indices.clone()
            seen["kv_lens"] = kv_lens.clone()
            return torch.zeros(q.shape[0], q.shape[1], q.shape[2], dtype=q.dtype)

        return kernel

    def test_a_stale_tail_inside_the_rounded_tile_never_reaches_the_kernel(self):
        """kv_lens says 2, and inside the tile the kernel believes the index.

        The tail here is *physically valid* — four real rows of a page-128 cache —
        so a mask built from pool bounds alone would hand the kernel [0, 1, 2, 3]
        and the row's own live count would silently attend two keys the query was
        not allowed to see. What the CUDA kernel is passed is asserted, not inferred
        from an output the CPU oracle would have masked anyway.
        """
        pool, k, v, scales = self._cache(2 * INDEX_PAGE, num_slots=140)
        seen = {}
        self._row(
            pool,
            k,
            v,
            scales,
            [[128, 129, 130, 131]],
            [2],
            page_size=2 * INDEX_PAGE,
            kernel=self._spy_kernel(seen),
        )
        self.assertEqual(seen["indices"].reshape(-1).tolist(), [0, 1, -1, -1])
        self.assertEqual(seen["kv_lens"].reshape(-1).tolist(), [2])

    def test_a_poisoned_or_out_of_range_slot_is_dropped_before_the_kernel(self):
        """The other cause, kept separate: the physical bound, inside the live count.

        Both decoys sit *within* the row's four live columns, so only the pool-bound
        rule can drop them: slot 0 is the allocator's reserved page (a non-finite
        scale), slot 150 is past the 140 rows the pool has. Either would otherwise
        reach the kernel as an attendable workspace position.
        """
        pool, k, v, scales = self._cache(2 * INDEX_PAGE, num_slots=140)
        seen = {}
        self._row(
            pool,
            k,
            v,
            scales,
            [[128, 129, 0, 150]],
            [4],
            page_size=2 * INDEX_PAGE,
            kernel=self._spy_kernel(seen),
        )
        self.assertEqual(seen["indices"].reshape(-1).tolist(), [0, 1, -1, -1])

    def test_the_step_fixtures_put_every_device_side_tensor_on_the_step_device(self):
        """Meta device: no GPU needed to prove a fixture does not mix devices."""
        # Slot *values* come from the host-side table (a meta tensor has no data to
        # read); the batch tensors the step gets are what must land on the device.
        table = _req_to_token(rows=2, width=TABLE_WIDTH)
        inputs = _index_inputs(3, query="one_head", device="meta")
        for name, tensor in inputs.items():
            self.assertEqual(tensor.device.type, "meta", f"{name} stayed on the host")
        for batch in (
            _extend_batch(table, [1], [2], device="meta"),
            _decode_batch(table, [3, 3], device="meta"),
        ):
            for name in (
                "req_pool_indices",
                "seq_lens",
                "positions",
                "out_cache_loc",
            ):
                value = getattr(batch, name)
                if value is None:
                    continue
                self.assertEqual(
                    value.device.type, "meta", f"{name} stayed on the host"
                )
            # The host mirror the step plan reads is deliberately still on the host.
            self.assertEqual(batch.seq_lens_cpu.device.type, "cpu")

    def test_the_dense_prefix_masks_the_slots_the_reader_would_drop(self):
        pool, _, _, scales = self._cache(INDEX_PAGE)
        window = torch.arange(10, dtype=torch.int64) * 8  # 0, 8, ... 72
        slots = KV.causal_window_slots(
            window.unsqueeze(0),
            torch.tensor([len(window)]),
            page_size=INDEX_PAGE,
            num_slots=self.NUM_SLOTS,
        )
        kept = [int(s) for s in slots[0].tolist() if s >= 0]
        self.assertEqual(kept, [64, 72])


class TestReadPathOnEveryDevice(unittest.TestCase):
    """Store, read, compare against the reference — CPU here, CUDA where it exists.

    One fixture body runs per available device. On CPU the attention stage is the
    tree's torch oracle; on CUDA it is the Triton sparse-GQA kernel, so a green SM120
    run is what proves the kernel reads this workspace correctly. Nothing is claimed
    about a device that was not there: ``devices()`` is what the cases iterate.

    Tolerance, and why it is not a shrug: the workspace values are *exact* in BF16
    (E4M3's 3 explicit mantissa bits inside BF16's 7, times a power of two), and the
    reference is FP32 over those same values, so the only gap is the kernel rounding
    its softmax probabilities to BF16 (<= 2**-9 relative) and accumulating in a
    different order (<= ~2**-20 relative over a 2048-key tile). With |V| <= 4 in these
    fixtures that is ~1e-2; 3e-2 leaves headroom and is still ~3 orders below the
    quantization step the cache itself takes, and far below the factor of a wrong
    exponent, which is what an unscaled read would actually be.
    """

    TOLERANCE = 3e-2
    # Exactly the fixture's index_topk, so a first prompt of this length is still a
    # dense step and one token more is not.
    LENGTH = SMALL_TOPK
    COMMITTED = SMALL_TOPK + 8

    @classmethod
    def devices(cls):
        return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    def _build(self, device, seed=401):
        """A pool, a two-request table and a backend, with both requests written.

        Request 1 carries different K and V bytes from request 0, so the second
        attention check is a check: a row that read across the request boundary
        would be scored against the other request's exponents and would not match
        the reference, and the initial scale count below is the fixture proving it
        wrote both.
        """
        pool = _pool(device=device)
        table = _req_to_token(rows=2, width=max(TABLE_WIDTH, self.COMMITTED + 8)).to(
            device
        )
        backend = B.Mistral5DsaAttnBackend(
            _runner(pool, table, device=device), _FakeDense()
        )
        layer = _layer()
        for req in (0, 1):
            _write(
                pool,
                DSA_LAYERS[0],
                table[req, : self.COMMITTED],
                _kv(self.COMMITTED, seed=seed + 2 * req).to(device),
                _kv(self.COMMITTED, seed=seed + 2 * req + 1).to(device),
            )
        written = int((pool.get_kv_scale_rows(DSA_LAYERS[0]) != 0).any(-1).sum())
        self.assertEqual(written, 2 * self.COMMITTED)
        self.assertEqual(
            int((pool.get_kv_scale_rows(DSA_LAYERS[1]) != 0).any(-1).sum()),
            0,
            "only one DSA layer was written; the other must stay empty",
        )
        return pool, table, backend, layer, table[:, : self.COMMITTED]

    def _reference(self, pool, loc, rows):
        """Dense fp32 attention over the stored rows, decoded by hand on the host."""
        k_cache, v_cache = pool.get_kv_buffer(DSA_LAYERS[0])
        scales = pool.get_kv_scale_rows(DSA_LAYERS[0])
        device = k_cache.device
        keys, values = [], []
        for slot in [int(s) for s in (loc.tolist() if hasattr(loc, "tolist") else loc)]:
            decoded = _decode_reference(
                k_cache[slot, 0].view(torch.uint8).cpu().tolist(),
                v_cache[slot, 0].view(torch.uint8).cpu().tolist(),
                scales[slot].cpu().tolist(),
            )
            keys.append(decoded[0].to(device=device, dtype=torch.bfloat16))
            values.append(decoded[1].to(device=device, dtype=torch.bfloat16))
        return _dense_attention(
            rows.to(device), torch.stack(keys), torch.stack(values), KV_HEAD_DIM**-0.5
        )

    def test_the_first_prompt_off_the_device_cache_matches_the_reference(self):
        for device in self.devices():
            with self.subTest(device=device):
                pool, table, backend, layer, loc = self._build(device)
                batch = _extend_batch(table, [0], [self.LENGTH], device=device)
                backend.init_forward_metadata(batch)
                gen = torch.Generator().manual_seed(7)
                q = torch.randn(self.LENGTH, Q_HEADS * KV_HEAD_DIM, generator=gen).to(
                    device=device, dtype=torch.bfloat16
                )
                out = backend.forward_extend(
                    q,
                    _kv(self.LENGTH, seed=41).to(device),
                    _kv(self.LENGTH, seed=42).to(device),
                    layer,
                    batch,
                    True,
                    **_index_inputs(self.LENGTH, device=device),
                )
                self.assertFalse(backend.is_sparse)
                # Row 0 has one key and the last row has all of them: two different
                # causal lengths, both against the same stored bytes.
                for row in (0, self.LENGTH - 1):
                    query = q[row].view(Q_HEADS, KV_HEAD_DIM)
                    expected = self._reference(pool, table[0, : row + 1], query)
                    got = out[row].view(Q_HEADS, KV_HEAD_DIM)
                    self.assertLess(
                        (got.float() - expected.float()).abs().max(), self.TOLERANCE
                    )

    def test_a_decode_step_matches_the_reference_over_the_keys_it_kept(self):
        for device in self.devices():
            with self.subTest(device=device):
                pool, table, backend, layer, loc = self._build(device)
                # Both requests carry an index key per committed token, at the same
                # locations as their KV, and the step writes its own new one.
                for req in (0, 1):
                    K.store_index_k(
                        pool.get_index_k_packed_buffer(DSA_LAYERS[0]),
                        table[req, : self.COMMITTED],
                        torch.full(
                            (self.COMMITTED, INDEX_HEAD_DIM),
                            1.0,
                            device=device,
                            dtype=torch.float32,
                        ).to(torch.float8_e4m3fn),
                        torch.ones(self.COMMITTED, device=device),
                        index_head_dim=INDEX_HEAD_DIM,
                    )
                batch = _decode_batch(
                    table, [self.COMMITTED, self.COMMITTED], device=device
                )
                backend.init_forward_metadata(batch)
                q = torch.full(
                    (2, Q_HEADS * KV_HEAD_DIM),
                    0.5,
                    device=device,
                    dtype=torch.bfloat16,
                )
                # One dict, one set of tensors: the step and the re-scoring of its
                # own selection must look at the same index inputs, on the same device.
                inputs = _index_inputs(2, device=device)
                out = backend.forward_decode(
                    q,
                    _kv(2, seed=43).to(device),
                    _kv(2, seed=44).to(device),
                    layer,
                    batch,
                    True,
                    **inputs,
                )
                slots, valid = backend._select_slots(
                    layer,
                    batch,
                    inputs["dsa_index_q_fp8"],
                    inputs["dsa_index_weights"],
                    backend.rows,
                    backend.score_width_step,
                )
                # One COMMITTED-long sequence past a top-k-wide cache: the selection
                # keeps top-k of them, and the reference reads exactly what it kept.
                self.assertEqual(int(valid.max()), self.LENGTH)
                for row in range(2):
                    kept = [s for s in slots[row].tolist() if s >= 0]
                    self.assertEqual(len(kept), self.LENGTH)
                    query = q[row].view(Q_HEADS, KV_HEAD_DIM)
                    expected = self._reference(pool, kept, query)
                    got = out[row].view(Q_HEADS, KV_HEAD_DIM)
                    self.assertLess(
                        (got.float() - expected.float()).abs().max(), self.TOLERANCE
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "the Triton kernel needs a GPU")
    def test_the_triton_kernel_matches_the_eager_oracle_on_the_same_workspace(self):
        """Independent implementations of one formula, not a kernel compared to itself.

        ``_attend`` on CUDA runs the tree's Triton sparse-GQA kernel over the
        workspace; the eager oracle folds the same softmax over the same rows in
        FP32. Any disagreement is the kernel's, and only the device can show it.
        """
        pool, table, backend, layer, loc = self._build("cuda")
        slots = loc[: self.LENGTH].reshape(1, -1)
        k_ws, v_ws, _ = _dequantize(
            pool.get_kv_buffer(DSA_LAYERS[0])[0].reshape(-1, KV_HEAD_DIM),
            pool.get_kv_buffer(DSA_LAYERS[0])[1].reshape(-1, KV_HEAD_DIM),
            pool.get_kv_scale_rows(DSA_LAYERS[0]),
            slots,
        )
        q = torch.full(
            (1, Q_HEADS, KV_HEAD_DIM), 0.25, device="cuda", dtype=torch.bfloat16
        )
        kv_lens = torch.tensor([self.LENGTH], dtype=torch.int32, device="cuda")
        kernel_out = backend._attend(
            q.reshape(1, Q_HEADS * KV_HEAD_DIM),
            layer,
            slots,
            kv_lens,
        ).view(1, Q_HEADS, KV_HEAD_DIM)
        eager = K.sparse_mqa_attention_torch(
            q,
            k_ws.reshape(-1, 1, KV_HEAD_DIM),
            v_ws.reshape(-1, 1, KV_HEAD_DIM),
            torch.arange(self.LENGTH, dtype=torch.int32, device="cuda").reshape(
                1, self.LENGTH
            ),
            sm_scale=layer.scaling,
            kv_lens=kv_lens,
        )
        self.assertLess(
            (kernel_out.float() - eager.float()).abs().max(), self.TOLERANCE
        )


if __name__ == "__main__":
    unittest.main()
