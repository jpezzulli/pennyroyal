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
"""Mistral 5 DSA: one cached prefix, continued twice, then physically reused.

CPU-only by design, like the DSA suites it sits beside. The neighbours pin the
one-request case: ``test_mistral5_dsa_sparse_mqa_unit`` moves slots and selects
inside a single request's own run, ``test_mistral5_fp8_kv_unit`` backs up one
request's rows and walks one request across the top-k boundary. Neither has two
live requests whose ``req_to_token`` rows name the **same** physical prefix slots,
and that is the situation a shared prefix actually creates -- the place where the
three things that must agree on a token can disagree: the E4M3 K/V payload, the
four block exponents that say how to read it, and the packed FP8 index key that
decides whether the token gets attended at all. Once a branch retires, its suffix
page goes to somebody else, so the proof also has to name the bytes that write may
touch.

The boundary is the model side and nothing more: a real
``Mistral5DsaTokenToKVPool``, request-slot tables built by hand, real
``Mistral5DsaAttnBackend`` steps. No scheduler, radix cache, HiCache or allocator
runs here. On a live run the common-prefix match is what hands two children the
same prefix range; here the children's table rows are simply built to name it, so
what is claimed is "a prefix that arrives shared stays correct across two
continuations and a page hand-off", not "radix caching shares prefixes".

Everything the fixture writes is exact on the E4M3 grid by construction: each
128-value block is a hand-encoded code vector whose largest coordinate is exactly
448, multiplied by a known power of two, so the exponent the writer must store is
known before it runs and the stored bytes are compared byte for byte rather than
within a quantization tolerance. That is what makes a mismatched pairing loud: a
row read against another token's exponent is wrong by a power of two, and here it
is wrong by a known one.

Nano's shape, shrunk to what a CPU box carries: 16 Q heads / 1 KV head / head_dim
256, a 4 x 128 learned FP8 indexer, ``index_topk=128`` over the 64-token index
pages, two DSA layers, a few hundred token slots. Selection is compared as sets
with an asserted score gap at the boundary, never as a tie order, so nothing here
depends on how ``torch.topk`` happens to resolve equal values.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import mistral5_dsa_backend as B
from sglang.srt.layers.attention import mistral5_dsa_kernels as K
from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    MISTRAL5_DSA_INDEX_PAGE as INDEX_PAGE,
)
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    Mistral5DsaTokenToKVPool,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TOPK = 128  # the fixture checkpoint's index_topk; the backend insists on % 4 == 0
KV_HEAD_DIM = 256
HEAD_NUM = 1
Q_HEADS = 16
INDEX_HEAD_DIM = 128
N_INDEX_HEADS = 4
DSA_LAYERS = (1, 3)
N_PREFIX = 2 * INDEX_PAGE  # == TOPK: the first prompt is dense, exactly at the bound
N_SUFFIX = INDEX_PAGE  # one page per branch: the continuation crosses that bound
FIRST_SLOT = INDEX_PAGE  # slots [0, page) are the pool's reserved padding page
PREFIX_SLOTS = [FIRST_SLOT + i for i in range(N_PREFIX)]  # pages 1-2, the shared run
SUFFIX_A_SLOTS = [FIRST_SLOT + N_PREFIX + i for i in range(N_SUFFIX)]  # page 3
# page 5: the layout skips a page so the two branches are not merely adjacent
SUFFIX_B_SLOTS = [FIRST_SLOT + 2 * N_PREFIX + i for i in range(N_SUFFIX)]
BRANCH_SLOTS = {"a": SUFFIX_A_SLOTS, "b": SUFFIX_B_SLOTS}
TABLE_WIDTH = N_PREFIX + N_SUFFIX  # one request's whole continuation, in slots
POOL_SIZE = 6 * INDEX_PAGE  # 384 token slots, plus the reserved page the pool adds
BRANCH_ROWS = list(range(N_SUFFIX))
# Row i of a continuation sits at position N_PREFIX + i, so its causal set is this
# many keys -- every row's set past the threshold, which is the whole point.
CONTEXT_LENS = [N_PREFIX + i + 1 for i in BRANCH_ROWS]

# Relative to the largest |V| a row attends. The workspace the reader builds is
# exact in BF16 (E4M3's four significant bits inside BF16's eight, times a power of
# two), so the only disagreement with a hand oracle is the BF16 the answer comes back
# in -- at most 2**-9 of a value bounded by that same largest |V| -- plus the order
# its fp32 sums accumulate in. Doubled for the latter, which is about what this file
# measures (2.2e-3 at worst); and still an order below the factor-of-four minimum
# that a mismatched exponent between neighbouring tokens is, which the swapped-scale
# control below confirms.
TOLERANCE = 2**-8
_PARALLEL = None


# ------------------------------------------------ the fixture's cache contents


def _decode_bytes(raw: torch.Tensor) -> torch.Tensor:
    """The values a tensor of E4M3FN bytes holds, decoded by hand.

    The oracle has to read what the pool wrote without asking the module that wrote
    it, so this and the byte arithmetic in :class:`_Rows` are the only places the
    fixture's notion of the format lives.
    """
    b = raw.to(torch.int32)
    exponent, mantissa = (b >> 3) & 15, b & 7
    normal = exponent > 0
    sign = torch.where(b >= 128, -1.0, 1.0)
    weight = torch.where(
        normal,
        torch.ldexp(torch.ones_like(exponent, dtype=torch.float64), exponent - 7),
        torch.full_like(exponent, 2.0**-9, dtype=torch.float64),
    )
    fraction = torch.where(
        normal,
        1.0 + mantissa.to(torch.float64) / 8.0,
        mantissa.to(torch.float64),
    )
    return sign * fraction * weight


def _decode_exponents(raw: torch.Tensor) -> torch.Tensor:
    """Decode biased binary32 exponent bytes without the production reader."""
    exponent = raw.to(torch.int32)
    values = torch.ldexp(torch.ones_like(exponent, dtype=torch.float64), exponent - 127)
    return torch.where(
        exponent == 0,
        torch.zeros_like(values),
        torch.where(
            exponent == 255,
            torch.full_like(values, float("inf")),
            values,
        ),
    )


def _block_exponents(i, low, salt):
    """The four power-of-two exponents token ``i`` must store, six octaves apart.

    Within one token the offsets ``0, 2, 4, 6`` never collide modulo 8, so the row is
    four distinct exponents and a payload read against another of its own positions
    is off by at least a factor of four rather than looking like a rounding
    difference. Across tokens the row has period eight -- ``3 * i`` is taken modulo 8,
    so a run stores eight distinct rows and token ``i + 8`` repeats token ``i``: a
    swap between two tokens is visible for most pairs and invisible for pairs eight
    apart, and the control that swaps two rows checks the pair it chose differs before
    it swaps. ``salt`` shifts the whole row, so the two DSA layers of one request do
    not store the same exponents either.

    The spread is deliberately capped at one run of octaves. These exponents are the
    magnitude of a K row the attention softmax then scores, and softmax is sensitive
    to the *absolute* score: widen this by twenty octaves and the difference between
    two fp32 summation orders (2**-7 of a score) is worth e**100 of probability, so
    the oracle and the reader would disagree for reasons that have nothing to do with
    the cache.
    """
    return [low + ((3 * i + salt + 2 * j) % 8) for j in range(4)]


class _Rows:
    """Intended cache contents for one run of logical tokens, exact in E4M3.

    ``k`` / ``v`` / ``index_key`` are the values the model wrote, ``k_bytes`` /
    ``v_bytes`` / ``index_bytes`` the codes those values must be stored as, and
    ``scales`` are the raw uint8 exponent fields and ``index_scales`` the FP32
    multipliers that must sit beside them. Every code is a grid point and every scale
    is a power of two, and each block's largest
    coordinate is pinned to exactly 448, so the writer has nothing left to round and
    no room to disagree about which token owns which bytes.

    ``index_low`` sets one run's index-key magnitudes apart from the other runs' on
    purpose: a branch's suffix keys then outrank every prefix key by far more than
    the per-key dot product varies, so which keys survive top-k follows from the
    cache layout rather than from luck -- and a stale row scores zero, not something
    in the middle of the pack.
    """

    def __init__(self, count, seed, low_exponent, index_low, salt):
        gen = torch.Generator().manual_seed(seed)
        # Five 128-value blocks per token: K's two, V's two, and the index key's.
        mantissas = torch.randint(8, 16, (count, 5, 128), generator=gen)
        # Grid exponents in [3, 7]: every code is an integer in [1, 240], well under
        # the 448 the pinned coordinate carries, so a block's amax is never a tie.
        grid = torch.randint(3, 8, (count, 5, 128), generator=gen)
        signs = torch.randint(0, 2, (count, 5, 128), generator=gen).bool()
        signs[:, 4] = False  # index keys non-negative: every key scores above zero
        mantissas[:, :, 0] = 14
        grid[:, :, 0] = 8  # 14 * 2**5 == 448: the block's amax, exactly
        signs[:, :, 0] = False
        codes = torch.ldexp(mantissas.float(), grid - 3) * torch.where(signs, -1.0, 1.0)
        code_bytes = (
            (signs.to(torch.int64) << 7)
            | ((grid.to(torch.int64) + 7) << 3)
            | (mantissas.to(torch.int64) - 8)
        ).to(torch.uint8)
        exp4 = [_block_exponents(i, low_exponent, salt) for i in range(count)]
        scales = torch.exp2(torch.tensor(exp4, dtype=torch.float32))
        exp_index = [index_low + ((3 * i + salt + 3) % 8) for i in range(count)]
        index_scales = torch.exp2(torch.tensor(exp_index, dtype=torch.float32))
        exponents = torch.cat([scales, index_scales.view(count, 1)], dim=1)
        full = codes * exponents.view(count, 5, 1)
        self.count = count
        self.exp4 = exp4
        # KV stores the biased binary32 exponent field, not its FP32 multiplier.
        self.scales = torch.tensor(
            [[exponent + 127 for exponent in row] for row in exp4],
            dtype=torch.uint8,
        )
        self.index_scales = index_scales
        self.k = full[:, :2].reshape(count, KV_HEAD_DIM).contiguous()
        self.v = full[:, 2:4].reshape(count, KV_HEAD_DIM).contiguous()
        self.k_bytes = code_bytes[:, :2].reshape(count, KV_HEAD_DIM).contiguous()
        self.v_bytes = code_bytes[:, 2:4].reshape(count, KV_HEAD_DIM).contiguous()
        self.index_bytes = code_bytes[:, 4].contiguous()

    def kv(self):
        """(k, v) as the writer wants them: ``[tokens, head_num, head_dim]``."""
        return (
            self.k.reshape(self.count, HEAD_NUM, KV_HEAD_DIM).to(torch.bfloat16),
            self.v.reshape(self.count, HEAD_NUM, KV_HEAD_DIM).to(torch.bfloat16),
        )

    def index_inputs(self, rows):
        """Indexer outputs for a step whose query is one head of 448s, weight 1.

        One non-zero head, so the scorer's weighted-ReLU form reduces to ``sum(codes)
        * scale`` and the test can recompute a stored key's score from its bytes
        without reimplementing the einsum.
        """
        q = torch.zeros(rows, N_INDEX_HEADS, INDEX_HEAD_DIM)
        q[:, 0] = 448.0
        return dict(
            dsa_index_q_fp8=q.to(torch.float8_e4m3fn),
            dsa_index_weights=torch.ones(rows, N_INDEX_HEADS),
            dsa_index_k_fp8=self.index_bytes[:rows].view(torch.float8_e4m3fn),
            dsa_index_k_scale=self.index_scales[:rows],
        )


def _step_rows(*parts):
    """Several token runs, laid out in the row order of one batch step."""
    out = _Rows.__new__(_Rows)
    out.count = sum(part.count for part in parts)
    for name in (
        "k",
        "v",
        "k_bytes",
        "v_bytes",
        "index_bytes",
        "scales",
        "index_scales",
    ):
        setattr(out, name, torch.cat([getattr(part, name) for part in parts], dim=0))
    out.exp4 = [exp for part in parts for exp in part.exp4]
    return out


def _by_layer(*parts):
    """``_step_rows`` of each DSA layer's own copy of ``parts`` (one per layer)."""
    return {layer: _step_rows(*[part[layer] for part in parts]) for layer in DSA_LAYERS}


def _tokens(count, seed, low_exponent, index_low, salt):
    """One run's token data, per DSA layer: the layers of a request differ."""
    return {
        layer: _Rows(count, seed + 7 * layer, low_exponent, index_low, salt + layer)
        for layer in DSA_LAYERS
    }


# --------------------------------------------------------------- test fixtures


def setUpModule():
    """The TP1 fixture has no process groups, so the attention-TP geometry that
    production reads live is pinned for this module only -- and handed back."""
    global _PARALLEL
    _PARALLEL = patch.object(
        B,
        "get_parallel",
        new=lambda: SimpleNamespace(attn_tp_size=1, attn_tp_rank=0),
    )
    _PARALLEL.start()


def tearDownModule():
    _PARALLEL.stop()


def _text_config(index_topk=TOPK):
    return SimpleNamespace(
        model_type="mistral5_text",
        hidden_size=1024,
        head_dim=KV_HEAD_DIM,
        num_attention_heads=Q_HEADS,
        num_key_value_heads=HEAD_NUM,
        index_n_heads=N_INDEX_HEADS,
        index_head_dim=INDEX_HEAD_DIM,
        index_topk=index_topk,
        indexer_norm_eps=1e-6,
        dsa_fp8_kv_cache=True,
    )


def _nano_config(text):
    return SimpleNamespace(
        architectures=["Mistral5ForCausalLM"],
        model_type="mistral5",
        text_config=text,
        get_text_config=lambda: text,
    )


def _host_side_stores(pool):
    """Bind one host-side pool's writer so a CUDA-visible process does not steal it.

    ``memory_pool._set_kv_buffer_impl`` picks its kernel from the process-wide
    platform detection rather than from the tensors it is handed, so wherever CUDA is
    visible every store this module makes -- including the ones into a pool built
    with ``device="cpu"`` -- takes the CUDA-only path and dies on the device mismatch
    before anything about where the row landed gets asserted. These pools therefore
    run that same production writer with only its accelerator branch off: the row
    views, the CPU custom op where the platform has one and the scatter a CPU runner
    already takes all stay as they are, slot bound included. ``patch.multiple``
    restores the detection even when a store raises.
    """
    backing = pool.full_kv_pool
    write = backing._store_kv_layer

    def store(*args, **kwargs):
        with patch.multiple(memory_pool, _is_cuda=False, _is_hip=False):
            return write(*args, **kwargs)

    backing._store_kv_layer = store


def _pool(size=POOL_SIZE):
    pool = Mistral5DsaTokenToKVPool(
        size=size,
        dtype=torch.float8_e4m3fn,
        page_size=INDEX_PAGE,
        head_num=HEAD_NUM,
        head_dim=KV_HEAD_DIM,
        full_attention_layer_ids=list(DSA_LAYERS),
        device="cpu",
        mamba_pool=None,
        mistral5_index_head_dim=INDEX_HEAD_DIM,
    )
    _host_side_stores(pool)
    return pool


def _layer(layer_id=DSA_LAYERS[0]):
    return SimpleNamespace(
        layer_id=layer_id,
        tp_q_head_num=Q_HEADS,
        tp_k_head_num=HEAD_NUM,
        tp_v_head_num=HEAD_NUM,
        head_dim=KV_HEAD_DIM,
        qk_head_dim=KV_HEAD_DIM,
        v_head_dim=KV_HEAD_DIM,
        scaling=KV_HEAD_DIM**-0.5,
        sliding_window_size=-1,
    )


class _FakeDense:
    """The wrapped dense backend. It cannot read this cache, so it must not run."""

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
        from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds

        return SharedReadEnds.IN_REPLAY

    @property
    def verify_mask(self):
        return None

    @property
    def data_type(self):
        return torch.bfloat16

    def _refused(self, mode, layer):
        raise AssertionError(
            f"the wrapped dense backend ran a {mode} step for layer {layer.layer_id}: "
            "an E4M3 cache is read by the DSA stage, whose kernels take the block "
            "scales, and the dense kernels have no answer to give here"
        )

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self.extends += 1
        return self._refused("extend", layer)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self.decodes += 1
        return self._refused("decode", layer)


_MODE = SimpleNamespace(
    is_target_verify=lambda: False,
    is_extend=lambda: True,
    is_decode=lambda: False,
)


def _runner(pool, table):
    text = _text_config()
    model_config = SimpleNamespace(
        hf_config=_nano_config(text),
        hf_text_config=text,
        dtype=torch.bfloat16,
        context_len=2 * TABLE_WIDTH,  # past index_topk, so the DSA stage stays on
        get_num_kv_heads=lambda tp: HEAD_NUM,
    )
    return SimpleNamespace(
        device="cpu",
        model_config=model_config,
        kv_cache_dtype=torch.float8_e4m3fn,
        kv_cache_dtype_str="fp8_e4m3",
        page_size=INDEX_PAGE,
        token_to_kv_pool=pool,
        req_to_token_pool=SimpleNamespace(req_to_token=table),
        prefill_attention_backend_str="flashinfer",
        decode_attention_backend_str="flashinfer",
    )


def _table(rows):
    """``[len(rows), TABLE_WIDTH]`` int64 slot table from one slot list per row."""
    table = torch.zeros(len(rows), TABLE_WIDTH, dtype=torch.int64)
    for row, slots in enumerate(rows):
        table[row, : len(slots)] = torch.tensor(slots, dtype=torch.int64)
    return table


def _extend_batch(table, req_rows, prefix_lens, extend_lens):
    """The batch the scheduler hands the backend on an extend step."""
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    positions, out = [], []
    for row, (p, e) in zip(req_rows, zip(prefix_lens, extend_lens)):
        positions.extend(range(p, p + e))
        out.extend(table[row, p : p + e].tolist())
    return SimpleNamespace(
        batch_size=len(req_rows),
        req_pool_indices=torch.tensor(req_rows, dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32),
        # The real batch's host mirror: the step plan and the per-request scoring
        # bound both read this rather than syncing a gather back.
        extend_seq_lens_cpu=list(extend_lens),
        extend_prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32),
        positions=torch.tensor(positions, dtype=torch.int64),
        out_cache_loc=torch.tensor(out, dtype=torch.int64),
        forward_mode=_MODE,
    )


def _query(rows, seed):
    """The step's attention query: the same seed makes two steps comparable."""
    return torch.randn(
        rows, Q_HEADS * KV_HEAD_DIM, generator=torch.Generator().manual_seed(seed)
    ).to(torch.bfloat16)


class _Fixture:
    """One pool, one hand-built slot table, one backend, and who owns each slot.

    ``intent`` maps a physical slot to ``(rows, index)``: the logical token whose
    bytes belong there *now*, updated by every write. Once a retired branch's page
    has been handed out, that map is the only thing left that can answer "is this
    slot still paired with its own token?".
    """

    def __init__(self, table_rows, size=POOL_SIZE):
        self.table = _table(table_rows)
        self.pool = _pool(size)
        self.backend = B.Mistral5DsaAttnBackend(
            _runner(self.pool, self.table), _FakeDense()
        )
        self.dense = self.backend._dense_backend
        self.intent = {}

    # ------------------------------------------------------------------ writes

    def _forward(self, batch, tokens_by_layer, seed, save_kv_cache):
        rows = int(batch.extend_seq_lens.sum())
        q = _query(rows, seed)
        outs = {}
        for layer_id, tokens in tokens_by_layer.items():
            k, v = tokens.kv()
            outs[layer_id] = (
                self.backend.forward_extend(
                    q,
                    k,
                    v,
                    _layer(layer_id),
                    batch,
                    save_kv_cache,
                    **tokens.index_inputs(rows),
                )
                .clone()
                .reshape(rows, Q_HEADS, KV_HEAD_DIM)
            )
        if save_kv_cache:
            offset = 0
            for length in batch.extend_seq_lens_cpu:
                for i in range(length):
                    self.intent[int(batch.out_cache_loc[offset + i])] = (
                        tokens_by_layer,
                        offset + i,
                    )
                offset += length
        return outs

    def extend(self, req_rows, prefix_lens, extend_lens, tokens, seed):
        """One EXTEND step over every DSA layer: ``(answers per layer, batch)``.

        ``tokens`` is a per-layer mapping; :func:`_by_layer` builds one for a whole
        step, whose rows are the requests of that batch laid out end to end.
        """
        batch = _extend_batch(self.table, req_rows, prefix_lens, extend_lens)
        self.backend.init_forward_metadata(batch)
        return self._forward(batch, tokens, seed, True), batch

    def replay(self, batch, tokens, seed):
        """The same step with its writes already committed: nothing is stored.

        ``save_kv_cache=False`` is how a re-planned step reads a prefix somebody else
        wrote, so what comes back depends on the cache and on nothing else.
        """
        self.backend.init_forward_metadata(batch)
        return self._forward(batch, tokens, seed, False), batch

    def selected(self, batch, tokens, layer_id):
        """The step's own ``(slots, valid_counts)``, re-run for one layer."""
        inputs = tokens.index_inputs(int(batch.extend_seq_lens.sum()))
        return self.backend._select_slots(
            _layer(layer_id),
            batch,
            inputs["dsa_index_q_fp8"],
            inputs["dsa_index_weights"],
            self.backend.rows,
            self.backend.score_width_step,
        )

    # ------------------------------------------------------------------- reads

    def stored(self, layer_id, slot):
        """Raw K/V/exponent/index bytes and the FP32 index scale at ``slot``."""
        k_cache, v_cache = self.pool.get_kv_buffer(layer_id)
        packed = self.pool.get_index_k_packed_buffer(layer_id)
        keys, key_scales = K.index_key_views(packed, index_head_dim=INDEX_HEAD_DIM)
        page, offset = divmod(int(slot), INDEX_PAGE)
        return (
            k_cache[slot, 0].view(torch.uint8).clone(),
            v_cache[slot, 0].view(torch.uint8).clone(),
            self.pool.get_kv_scale_rows(layer_id)[slot].view(torch.uint8).clone(),
            keys[page, offset].clone(),
            key_scales[page, offset].clone(),
        )

    def digest(self, layer_id, slot):
        """Every byte the cache holds for one token of one layer, as one value."""
        return b"".join(part.numpy().tobytes() for part in self.stored(layer_id, slot))

    def digests(self, layer_id, slots):
        return {int(slot): self.digest(layer_id, slot) for slot in slots}

    def mispaired(self, layer_id, slots):
        """The slots whose stored bytes no longer spell the token that lives there.

        Answers the pairing question for every written slot without asserting, so a
        negative control can name exactly which tokens it broke, and only those.
        """
        bad = []
        for slot in slots:
            by_layer, i = self.intent[int(slot)]
            tokens = by_layer[layer_id]
            k_bytes, v_bytes, scales, index_bytes, index_scale = self.stored(
                layer_id, int(slot)
            )
            if (
                not torch.equal(k_bytes, tokens.k_bytes[i])
                or not torch.equal(v_bytes, tokens.v_bytes[i])
                or not torch.equal(scales, tokens.scales[i])
                or not torch.equal(index_bytes, tokens.index_bytes[i])
                or float(index_scale) != float(tokens.index_scales[i])
            ):
                bad.append(int(slot))
        return bad

    def decoded(self, layer_id, slots):
        """Decode stored payload and exponent bytes without the production reader."""
        k_cache, v_cache = self.pool.get_kv_buffer(layer_id)
        rows = torch.as_tensor(list(slots), dtype=torch.long)
        scales = _decode_exponents(self.pool.get_kv_scale_rows(layer_id)[rows])
        out = []
        for cache, part in ((k_cache, slice(0, 2)), (v_cache, slice(2, 4))):
            codes = _decode_bytes(cache[rows, 0].view(torch.uint8)).view(
                rows.shape[0], 2, KV_HEAD_DIM // 2
            )
            out.append((codes * scales[:, part].view(-1, 2, 1)).flatten(1))
        return out[0].float(), out[1].float()

    def attention_oracle(self, layer_id, q, slots, valid):
        """Dense fp32 attention over each row's kept slots, from the stored bytes.

        Independent of ``mistral5_fp8_kv``: the codes are decoded with
        :func:`_decode_bytes` and multiplied by their own block exponents by hand, so
        a payload that reached the reader with somebody else's exponent shows up as
        an answer this oracle did not predict. Also returns the attention mass each
        kept slot collected over the row, which is how a negative control picks the
        keys whose exponents actually move the result.
        """
        outs, mass = [], {}
        for row in range(q.shape[0]):
            kept = [
                int(s) for s in slots[row, : int(valid[row])].tolist() if int(s) >= 0
            ]
            keys, values = self.decoded(layer_id, kept)
            queries = q[row].reshape(Q_HEADS, KV_HEAD_DIM).float()
            scores = torch.einsum("hd,kd->hk", queries, keys) * _layer(layer_id).scaling
            probabilities = torch.softmax(scores, dim=-1)
            outs.append(torch.einsum("hk,kd->hd", probabilities, values).float())
            for col, slot in enumerate(kept):
                mass[slot] = mass.get(slot, 0.0) + float(probabilities[:, col].sum())
        return torch.stack(outs), mass

    def expected_selection(self, layer_id, req_row, length):
        """What top-k the stored index bytes imply for one row, computed by hand.

        Returns the kept slots alongside the score gap at the k-th boundary: a tie
        there would make the answer ``torch.topk``'s tie order rather than a property
        of the cache, so the caller asserts on the gap instead of trusting it.
        """
        window = self.table[req_row, : int(length)]
        packed = self.pool.get_index_k_packed_buffer(layer_id)
        codes, scales = K.gather_index_k(packed, window, index_head_dim=INDEX_HEAD_DIM)
        # The fixture's query is one head of 448s with weight 1 and its index keys
        # are non-negative, so the scorer's weighted-ReLU form is exactly this.
        scores = torch.relu(codes.double().sum(dim=-1)) * scales.double()
        order = torch.argsort(scores, descending=True)
        take = min(int(length), TOPK)
        kept = {int(window[p]) for p in order[:take].tolist()}
        gap = (
            float(scores[order[take - 1]] - scores[order[take]])
            if length > take
            else float("inf")
        )
        return kept, gap

    def value_scale(self, layer_id, slots):
        """The largest |V| anywhere in a selection: the unit the tolerance uses."""
        flat = sorted({int(s) for row in slots.tolist() for s in row if int(s) >= 0})
        _, values = self.decoded(layer_id, flat)
        return float(values.abs().max())


def _shared_tokens():
    """The four runs of the fixture, one per logical owner of a page.

    ``low_exponent`` sets each run's K/V magnitudes, and ``index_low`` -- which only
    the index cache reads -- puts every branch's suffix keys far above every prefix
    key, so a branch keeps its own page and the shared prefix is cut by score.
    """
    return {
        "prefix": _tokens(N_PREFIX, 1000, low_exponent=-10, index_low=-20, salt=1),
        "a": _tokens(N_SUFFIX, 2000, low_exponent=-6, index_low=-6, salt=2),
        "b": _tokens(N_SUFFIX, 3000, low_exponent=-6, index_low=-5, salt=3),
        "c": _tokens(N_SUFFIX, 4000, low_exponent=-6, index_low=-4, salt=4),
    }


def _shared_fixture(tokens=None):
    """Parent wrote a prefix; branches A and B continue it, each on its own page.

    The table rows are the whole of what "shared" means here: rows 1 and 2 both name
    slots 64..191 -- row 0's own prompt -- and then each names one page no other row
    can reach. Row 3 is the request handed A's page once A is done.
    """
    tokens = tokens or _shared_tokens()
    fix = _Fixture(
        [
            PREFIX_SLOTS,
            PREFIX_SLOTS + SUFFIX_A_SLOTS,
            PREFIX_SLOTS + SUFFIX_B_SLOTS,
            SUFFIX_A_SLOTS,
        ]
    )
    # The prompt ends exactly at the threshold, so it is the one step allowed to
    # attend densely -- and it still has to have maintained the index cache.
    fix.extend([0], [0], [N_PREFIX], tokens["prefix"], seed=11)
    facts = {"prefix_sparse": fix.backend.is_sparse}
    # Digested here, not later: after the parent's own write and before either
    # suffix runs, so what survives the continuations is measured against what they
    # could have rewritten and not against a second read of their own output. The
    # digest leads with the token's K payload, which is what proves this capture
    # caught the write rather than an empty pool.
    prefix_digests = {}
    for layer in DSA_LAYERS:
        written = tokens["prefix"][layer].k_bytes.numpy().tobytes()
        digests = fix.digests(layer, PREFIX_SLOTS)
        for i, slot in enumerate(PREFIX_SLOTS):
            assert digests[slot].startswith(
                written[i * KV_HEAD_DIM : (i + 1) * KV_HEAD_DIM]
            ), f"layer {layer} slot {slot}: the parent's write is not on disk yet"
        prefix_digests[layer] = digests
    facts["prefix_digests"] = prefix_digests
    # One step, both branches: 128 query rows over two requests that share half
    # their keys and disagree about the rest.
    branch_out, branch_batch = fix.extend(
        [1, 2],
        [N_PREFIX, N_PREFIX],
        [N_SUFFIX, N_SUFFIX],
        _by_layer(tokens["a"], tokens["b"]),
        seed=12,
    )
    facts.update(
        sparse=fix.backend.is_sparse,
        spans=list(fix.backend.rows.spans),
        groups=list(fix.backend.rows.groups),
        dense_calls=fix.dense.extends + fix.dense.decodes,
    )
    return fix, tokens, branch_out, branch_batch, facts


def _fresh_fixture(tokens):
    """The same two logical requests, each with a private copy of its prefix.

    No sharing at all: row 0 holds prefix+A, row 1 holds prefix+B, each in its own
    contiguous run, and the continuation is the same step with the same query. If
    sharing a prefix changed what a continuation selected or attended, these answers
    would disagree with the shared ones.
    """
    run_a = [FIRST_SLOT + i for i in range(TABLE_WIDTH)]
    run_b = [slot + TABLE_WIDTH for slot in run_a]
    fix = _Fixture([run_a, run_b], size=FIRST_SLOT + 2 * TABLE_WIDTH)
    fix.extend(
        [0, 1],
        [0, 0],
        [N_PREFIX, N_PREFIX],
        _by_layer(tokens["prefix"], tokens["prefix"]),
        seed=11,
    )
    branch_out, branch_batch = fix.extend(
        [0, 1],
        [N_PREFIX, N_PREFIX],
        [N_SUFFIX, N_SUFFIX],
        _by_layer(tokens["a"], tokens["b"]),
        seed=12,
    )
    return fix, branch_out, branch_batch


class TestSharedPrefixContinuations(unittest.TestCase):
    """Two continuations of one prefix, and the page the first one leaves behind."""

    @classmethod
    def setUpClass(cls):
        (
            cls.fix,
            cls.tokens,
            cls.branch_out,
            cls.branch_batch,
            cls.plan,
        ) = _shared_fixture()
        cls.step_rows = _by_layer(cls.tokens["a"], cls.tokens["b"])
        cls.written = PREFIX_SLOTS + SUFFIX_A_SLOTS + SUFFIX_B_SLOTS
        cls.selections = {}
        for branch, start in (("a", 0), ("b", N_SUFFIX)):
            for layer in DSA_LAYERS:
                slots, valid = cls.fix.selected(
                    cls.branch_batch, cls.step_rows[layer], layer
                )
                cls.selections[(branch, layer)] = (
                    slots[start : start + N_SUFFIX],
                    valid[start : start + N_SUFFIX],
                )

    # ------------------------------------------------------------------ fixture

    def test_the_first_prompt_stayed_dense_and_the_continuations_did_not(self):
        """The prefix ends at index_topk, so only the suffixes need selection."""
        self.assertFalse(
            self.plan["prefix_sparse"],
            "a prompt of exactly index_topk tokens keeps every causal key",
        )
        self.assertTrue(self.plan["sparse"], "the continuations did not cross over")
        self.assertEqual(self.plan["spans"], [N_SUFFIX, N_SUFFIX])
        self.assertEqual(
            self.plan["groups"], [(0, 0, N_SUFFIX), (1, N_SUFFIX, 2 * N_SUFFIX)]
        )
        self.assertEqual(
            self.plan["dense_calls"],
            0,
            "the wrapped dense backend answered a step: an E4M3 cache has no dense "
            "reader, so a fall-through would be a silent whole-context attention",
        )

    def test_the_fixture_spreads_the_exponents_it_swaps(self):
        """Without this the byte comparisons below could not fail for a scale.

        If every token of a run stored one exponent row, a swapped or lost scale row
        would be invisible and the pairing checks would pass vacuously. The rows have
        period eight (see :func:`_block_exponents`), so no per-token uniqueness is
        claimed here: what the checks actually lean on is four distinct exponents six
        octaves apart inside every token, and a run that stores more than one row.
        """
        for layer in DSA_LAYERS:
            for run in ("prefix", "a", "b", "c"):
                rows = self.tokens[run][layer]
                for i, exponents in enumerate(rows.exp4):
                    self.assertEqual(len(set(exponents)), 4, f"{run} token {i}")
                    self.assertEqual(
                        max(exponents) - min(exponents),
                        6,
                        f"{run} token {i}: the four exponents do not span six octaves, "
                        "so a mismatched one could pass as a rounding difference",
                    )
                stored = {tuple(e) for e in rows.exp4}
                self.assertGreater(
                    len(stored),
                    1,
                    f"{run}: every token stored one scale row, so a swap between two "
                    "of them would be indistinguishable from no swap at all",
                )

    # ---------------------------------------------------------------- the bytes

    def test_every_written_slot_holds_the_token_it_was_written_for(self):
        """Payload, all four exponents and the index key agree on one logical token.

        Both layers, the shared prefix and both private suffixes: the comparison is
        against the bytes the fixture asked for, so a store that addressed the right
        slot with the wrong row -- or the right row in another layer's pages -- fails
        here instead of arriving as a plausible number.
        """
        for layer in DSA_LAYERS:
            self.assertEqual(
                self.fix.mispaired(layer, self.written),
                [],
                f"layer {layer}: a payload, an exponent or an index key came apart "
                "from the logical token it was written for",
            )

    def test_the_shared_prefix_bytes_survive_both_continuations(self):
        """Continuations append to a shared prefix; they do not rewrite its pages.

        Against the digest taken while only the parent had written, so this is a
        before/after and not two reads of one post-continuation state.
        """
        for layer in DSA_LAYERS:
            self.assertEqual(
                self.fix.digests(layer, PREFIX_SLOTS),
                self.plan["prefix_digests"][layer],
                f"layer {layer}: the shared prefix moved while its children ran",
            )

    # --------------------------------------------------------------- selection

    def test_each_branch_selects_the_shared_prefix_and_only_its_own_suffix(self):
        for branch, req_row in (("a", 1), ("b", 2)):
            own = set(BRANCH_SLOTS[branch])
            foreign = set(BRANCH_SLOTS["b" if branch == "a" else "a"])
            for layer in DSA_LAYERS:
                slots, valid = self.selections[(branch, layer)]
                for i, row in enumerate(BRANCH_ROWS):
                    expected, gap = self.fix.expected_selection(
                        layer, req_row, CONTEXT_LENS[i]
                    )
                    kept = {int(s) for s in slots[row].tolist() if int(s) >= 0}
                    self.assertGreater(
                        gap,
                        0.0,
                        "the fixture tied at the top-k boundary, so the expected set "
                        "below would be torch.topk's tie order and not a fact about "
                        "the cache",
                    )
                    self.assertEqual(
                        kept,
                        expected,
                        f"branch {branch} row {row} of layer {layer} attended a "
                        "different key set than its stored index bytes imply",
                    )
                    self.assertLessEqual(
                        kept,
                        own | set(PREFIX_SLOTS),
                        f"branch {branch} reached a slot its own row does not name",
                    )
                    self.assertFalse(
                        kept & foreign,
                        f"branch {branch} attended a slot of the other branch",
                    )
                    self.assertEqual(int(valid[row]), min(CONTEXT_LENS[i], TOPK))
                    # A branch's own keys all outrank the prefix's, so it keeps every
                    # suffix token causally visible to the row and cuts the shared
                    # prefix by score: sharing never gets to assume a prefix token in.
                    self.assertEqual(
                        kept & own,
                        set(BRANCH_SLOTS[branch][: i + 1]),
                        f"branch {branch} row {row} lost one of its own suffix keys",
                    )

    # ---------------------------------------------------------------- attention

    def test_each_branch_answer_is_the_stored_bytes_of_its_own_selection(self):
        q = _query(2 * N_SUFFIX, 12)
        for branch, start in (("a", 0), ("b", N_SUFFIX)):
            for layer in DSA_LAYERS:
                slots, valid = self.selections[(branch, layer)]
                oracle, _ = self.fix.attention_oracle(
                    layer, q[start : start + N_SUFFIX], slots, valid
                )
                got = self.branch_out[layer][start : start + N_SUFFIX]
                scale = self.fix.value_scale(layer, slots)
                err = float((got.double() - oracle.double()).abs().max() / scale)
                self.assertLess(
                    err,
                    TOLERANCE,
                    f"branch {branch} layer {layer}: relative error {err}. The answer "
                    "is not the softmax over the slots the selection named, decoded "
                    "with the exponents stored beside them",
                )

    def test_the_two_branches_answer_differently(self):
        """Otherwise the check above would be satisfied by either branch's answer."""
        for layer in DSA_LAYERS:
            out = self.branch_out[layer]
            self.assertGreater(
                float((out[-1].double() - out[N_SUFFIX - 1].double()).abs().max()),
                1e-3,
                f"layer {layer}: both continuations of one prefix returned one answer",
            )

    # -------------------------------------------------- the page changes hands

    def test_a_reused_suffix_page_touches_nothing_but_itself(self):
        """A's page goes to a new request while B is still continuing the prefix.

        Its own fixture copy, because this is the one case that writes over a live
        pool: everything else in this class reads the state the two continuations
        left behind.
        """
        fix, tokens, branch_out, branch_batch, _ = _shared_fixture()
        step_rows = _by_layer(tokens["a"], tokens["b"])
        written = PREFIX_SLOTS + SUFFIX_A_SLOTS + SUFFIX_B_SLOTS
        before = {layer: fix.digests(layer, written) for layer in DSA_LAYERS}
        chose = {
            layer: fix.selected(branch_batch, step_rows[layer], layer)[0]
            for layer in DSA_LAYERS
        }
        fix.extend([3], [0], [N_SUFFIX], tokens["c"], seed=13)
        for layer in DSA_LAYERS:
            after = fix.digests(layer, written)
            changed = {slot for slot in after if after[slot] != before[layer][slot]}
            self.assertEqual(
                changed,
                set(SUFFIX_A_SLOTS),
                f"layer {layer}: the hand-off wrote outside the page it was given, or "
                "left part of that page holding the retired branch's bytes",
            )
            self.assertEqual(
                fix.mispaired(layer, written),
                [],
                f"layer {layer}: the reuse write took a live token's bytes apart",
            )
        again = fix.replay(branch_batch, step_rows, 12)[0]
        for layer in DSA_LAYERS:
            slots, _ = fix.selected(branch_batch, step_rows[layer], layer)
            self.assertEqual(
                slots[N_SUFFIX:].tolist(),
                chose[layer][N_SUFFIX:].tolist(),
                f"layer {layer}: the surviving branch selects differently after its "
                "sibling's page was handed out",
            )
            self.assertTrue(
                torch.equal(again[layer][N_SUFFIX:], branch_out[layer][N_SUFFIX:]),
                f"layer {layer}: the surviving branch's answer moved",
            )
            self.assertFalse(
                torch.equal(again[layer][:N_SUFFIX], branch_out[layer][:N_SUFFIX]),
                f"layer {layer}: the retired branch's answer survived its own page "
                "being rewritten, so nothing above actually reads that page",
            )

    # ------------------------------------------------------ the fresh reference

    def test_a_shared_continuation_matches_a_fresh_request(self):
        """Same logical tokens, no sharing: the same keys and the same answer.

        The fresh pool rebuilds each branch as one request's own contiguous run, with
        a private copy of the prefix at different physical slots, so anything sharing
        cost this continuation shows up as a different key set or a different number
        rather than as a plausible-looking answer.
        """
        fresh, fresh_out, fresh_batch = _fresh_fixture(self.tokens)
        step_rows = _by_layer(self.tokens["a"], self.tokens["b"])
        for branch, fresh_row, shared_row, start in (
            ("a", 0, 1, 0),
            ("b", 1, 2, N_SUFFIX),
        ):
            for layer in DSA_LAYERS:
                slots, valid = fresh.selected(fresh_batch, step_rows[layer], layer)
                slots = slots[start : start + N_SUFFIX]
                valid = valid[start : start + N_SUFFIX]
                shared_slots, shared_valid = self.selections[(branch, layer)]
                self.assertEqual(
                    valid.tolist(),
                    shared_valid.tolist(),
                    f"branch {branch} layer {layer}: the valid counts changed",
                )
                fresh_rows = _logical_positions_by_row(fresh, fresh_row, slots, valid)
                shared_rows = _logical_positions_by_row(
                    self.fix, shared_row, shared_slots, shared_valid
                )
                self.assertEqual(
                    fresh_rows,
                    shared_rows,
                    f"branch {branch} layer {layer}: a query row of the shared prefix "
                    "holds different logical keys than the same row of a fresh request",
                )
                # Teeth for the row-wise form: hand two rows' key sets to each other
                # and only the per-row comparison notices, because every branch row
                # keeps TOPK keys and the step's union is unchanged by the swap. That
                # is the mismatch a flattened comparison across the whole step would
                # have waved through as long as the valid counts agreed.
                shuffled = slots.clone()
                shuffled[[0, 1]] = shuffled[[1, 0]]
                moved = _logical_positions_by_row(fresh, fresh_row, shuffled, valid)
                self.assertEqual(
                    sorted({p for row in moved for p in row}),
                    sorted({p for row in fresh_rows for p in row}),
                    "the swap moved keys between rows and not just across them",
                )
                self.assertNotEqual(
                    moved,
                    fresh_rows,
                    "the row-wise comparison cannot see keys changing rows either",
                )
                self.assertTrue(
                    torch.equal(
                        fresh_out[layer][start : start + N_SUFFIX],
                        self.branch_out[layer][start : start + N_SUFFIX],
                    ),
                    f"branch {branch} layer {layer}: a continuation of a shared "
                    "prefix does not return the fresh request's answer",
                )
                if branch == "b":
                    # Branch B is the one whose copy cannot land on the same
                    # addresses, so it is the one that proves the comparison above is
                    # about shared bytes rather than about a slot number it already
                    # knew. (Branch A's private copy coincides with the shared prefix
                    # by construction; there, what differs is who wrote it.)
                    self.assertNotEqual(
                        slots.tolist(),
                        shared_slots.tolist(),
                        "the fresh request landed on the same physical slots after "
                        "all, so the comparison above proved nothing about sharing",
                    )


def _logical_positions_by_row(fix, req_row, slots, valid):
    """Each query row's kept slots, as logical positions in that request's sequence.

    Per row rather than one union over the step: two selections can cover the same
    keys and still be different answers once the keys have changed rows, and a union
    cannot tell those apart even when the valid counts agree. Order within a row is
    dropped, because that order is the scorer's ranking and not something a fresh
    copy is required to reproduce.
    """
    where = {int(slot): p for p, slot in enumerate(fix.table[req_row].tolist())}
    rows = []
    for row in range(slots.shape[0]):
        kept = [int(s) for s in slots[row, : int(valid[row])].tolist() if int(s) >= 0]
        rows.append(sorted({where[s] for s in kept}))
    return rows


class TestPairingHasTeeth(unittest.TestCase):
    """The controls: a stale sidecar row and a mismatched exponent are both visible.

    Each starts from the healthy fixture and breaks one thing on purpose, because a
    comparison the cache could fail without moving the answer past the tolerance
    proves nothing about the cache.
    """

    def setUp(self):
        (
            self.fix,
            self.tokens,
            self.branch_out,
            self.branch_batch,
            _,
        ) = _shared_fixture()
        self.step_rows = _by_layer(self.tokens["a"], self.tokens["b"])
        self.layer = DSA_LAYERS[0]
        self.other = DSA_LAYERS[1]
        self.slots, self.valid = self.fix.selected(
            self.branch_batch, self.step_rows[self.layer], self.layer
        )
        self.a_slots = self.slots[:N_SUFFIX]
        self.a_valid = self.valid[:N_SUFFIX]
        # Every DSA layer has its own indexer and so its own key set: the other
        # layer's baseline is its own, not this one's.
        self.other_slots, _ = self.fix.selected(
            self.branch_batch, self.step_rows[self.other], self.other
        )
        self.other_a_slots = self.other_slots[:N_SUFFIX]
        self.q = _query(2 * N_SUFFIX, 12)[:N_SUFFIX]
        self.scale = self.fix.value_scale(self.layer, self.a_slots)
        self.out_a = self.branch_out[self.layer][:N_SUFFIX]

    @staticmethod
    def _kept(slots, row):
        return {int(s) for s in slots[row].tolist() if int(s) >= 0}

    def _assert_still_exact(self, out, slots, valid):
        """Branch A's answer for ``slots``: still exactly the bytes it attended."""
        rows = slots.shape[0]
        oracle, _ = self.fix.attention_oracle(self.layer, self.q[:rows], slots, valid)
        err = float(
            (out[self.layer][:rows].double() - oracle.double()).abs().max() / self.scale
        )
        self.assertLess(
            err,
            TOLERANCE,
            f"the branch's answer is no longer the bytes it attended (error {err})",
        )

    def test_a_stale_index_key_stops_being_selected_for_its_own_token(self):
        """The selection follows the sidecar bytes, not the request table.

        A prefix slot can keep a live K/V row and a live table entry and still have
        nothing usable in the index cache -- moved away, or restored without the
        sidecar, which is why the pool refuses to run under HiCache at all. The
        branch must lose that token and stay exact, not silently attend it.
        """
        last = N_SUFFIX - 1  # the widest cut of them all
        kept_before = self._kept(self.a_slots, last)
        victim = next(slot for slot in PREFIX_SLOTS if slot in kept_before)
        packed = self.fix.pool.get_index_k_packed_buffer(self.layer)
        keys, key_scales = K.index_key_views(packed, index_head_dim=INDEX_HEAD_DIM)
        page, offset = divmod(victim, INDEX_PAGE)
        saved = keys[page, offset].clone(), key_scales[page, offset].clone()
        keys[page, offset] = 0
        key_scales[page, offset] = 0

        out = self.fix.replay(self.branch_batch, self.step_rows, 12)[0]
        slots, valid = self.fix.selected(
            self.branch_batch, self.step_rows[self.layer], self.layer
        )
        for row in BRANCH_ROWS:
            self.assertNotIn(
                victim,
                self._kept(slots, row),
                f"row {row} still attends a prefix token whose index key is gone",
            )
            expected, gap = self.fix.expected_selection(
                self.layer, 1, CONTEXT_LENS[row]
            )
            self.assertGreater(
                gap, 0.0, "the stale row tied its replacement at the boundary"
            )
            self.assertEqual(
                self._kept(slots, row),
                expected,
                f"row {row}: the selection is not what the stale bytes imply",
            )
        self._assert_still_exact(out, slots[:N_SUFFIX], valid[:N_SUFFIX])
        # The other layer kept its own copy of that row, so it kept its own answer:
        # one layer's stale sidecar is that layer's problem alone.
        other_slots, _ = self.fix.selected(
            self.branch_batch, self.step_rows[self.other], self.other
        )
        self.assertEqual(
            other_slots[:N_SUFFIX].tolist(),
            self.other_a_slots.tolist(),
            "poisoning one layer's index cache moved another layer's selection",
        )
        self.assertIn(
            victim,
            self._kept(other_slots, last),
            "that token is not in the untouched layer's selection either, so its "
            "disappearance below says nothing about the sidecar",
        )

        keys[page, offset], key_scales[page, offset] = saved
        restored, _ = self.fix.selected(
            self.branch_batch, self.step_rows[self.layer], self.layer
        )
        self.assertEqual(
            self._kept(restored, last),
            kept_before,
            "the selection did not come back with the index bytes",
        )

    def test_two_swapped_scale_rows_are_not_a_rounding_difference(self):
        """Exponents belong to a payload: move them and the answer moves by much."""
        _, mass = self.fix.attention_oracle(
            self.layer, self.q, self.a_slots, self.a_valid
        )
        scales = self.fix.pool.get_kv_scale_rows(self.layer)
        ranked = sorted(mass, key=lambda slot: -mass[slot])
        first = ranked[0]
        second = next(
            s for s in ranked[1:] if not torch.equal(scales[s], scales[first])
        )

        scales[[first, second]] = scales[[second, first]]
        out = self.fix.replay(self.branch_batch, self.step_rows, 12)[0]
        moved = float(
            (out[self.layer][:N_SUFFIX].double() - self.out_a.double()).abs().max()
            / self.scale
        )
        self.assertGreater(
            moved,
            40 * TOLERANCE,
            "a payload read against another token's exponent moved the answer by less "
            "than the tolerance the healthy comparison passes inside, so that "
            "comparison could not have seen the mismatch",
        )
        # The reader is still doing its job: it dequantized what was stored, and what
        # was stored is now the wrong exponent for that payload.
        self._assert_still_exact(out, self.a_slots, self.a_valid)
        touched = sorted([first, second])
        self.assertEqual(
            self.fix.mispaired(self.layer, PREFIX_SLOTS + SUFFIX_A_SLOTS),
            touched,
            "the pairing check did not name exactly the two tokens it should have",
        )
        self.assertEqual(
            self.fix.mispaired(self.other, touched),
            [],
            "one layer's scale rows are not that layer's own",
        )
        slots, _ = self.fix.selected(
            self.branch_batch, self.step_rows[self.layer], self.layer
        )
        self.assertEqual(
            slots.tolist(),
            self.slots.tolist(),
            "an exponent moved the selection, so selection and attention cannot be "
            "blamed on each other here",
        )


if __name__ == "__main__":
    unittest.main()
