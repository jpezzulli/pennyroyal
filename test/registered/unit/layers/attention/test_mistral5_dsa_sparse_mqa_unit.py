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
"""Mistral 5 DSA selection boundary, index-cache layout and pool sizing.

CPU-only by design. The sparse-MQA path is ported from sgl-project/sglang PR
59465 onto Pennyroyal 3.3.1, and what has to be pinned before any GPU run is the
decision the model depends on: when dense attention is still exact, when top-k
selection becomes mandatory, which slots a row may reach, and what the index
cache costs. Those are pure-torch properties, so they are tested as such — the
attention kernel a CUDA box runs (the tree's own Triton sparse-GQA kernel) is
checked here against the torch oracle below.

Nano's real shape is used throughout: 16 Q heads / 1 KV head / head_dim 256, a
4 x 128 learned FP8 indexer, and top-2048.
"""

import ast
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import attention_registry as REG
from sglang.srt.layers.attention import mistral5_dsa_backend as B
from sglang.srt.layers.attention import mistral5_dsa_kernels as K
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    MISTRAL5_DSA_INDEX_PAGE as INDEX_PAGE,
)
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    Mistral5DsaTokenToKVPool,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SOURCE = Path(__file__).resolve().parents[5] / "python" / "sglang" / "srt"
SERVER_ARGS = SOURCE / "server_args.py"
POOL_SOURCE = SOURCE / "mem_cache" / "mistral5_dsa_kv_pool.py"
KERNELS = "sglang.srt.layers.attention.mistral5_dsa_kernels"
TOPK = 2048
HEAD_DIM = 128
N_HEADS = 4
DSA_LAYERS = [1, 3, 5, 7, 9, 11, 13, 15]
MISTRAL5_ROW_BYTES = HEAD_DIM + 4  # one token of packed index cache
# One request owns one contiguous slot run, so a row's slots are separable from
# every other row's by construction.
TABLE_ROWS = 3
TABLE_WIDTH = INDEX_PAGE * 33  # > topk + a request's private tail
FIRST_SLOT = INDEX_PAGE  # slots [0, page) are the pool's reserved padding page
POOL_SIZE = FIRST_SLOT + TABLE_ROWS * TABLE_WIDTH


def _slot_run(req):
    """The half-open slot run request ``req``'s table row maps into."""
    low = FIRST_SLOT + req * TABLE_WIDTH
    return low, low + TABLE_WIDTH


_PARALLEL = None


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


def _text_config(index_topk=TOPK, index_head_dim=HEAD_DIM):
    return SimpleNamespace(
        model_type="mistral5_text",
        hidden_size=1024,
        head_dim=256,
        num_attention_heads=16,
        num_key_value_heads=1,
        index_n_heads=N_HEADS,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        indexer_norm_eps=1e-6,
    )


def _nano_config(arch="Mistral5ForCausalLM", text=None):
    """The nested config the checkpoint carries: text fields under ``text_config``."""
    text = _text_config() if text is None else text
    return SimpleNamespace(
        architectures=[arch],
        model_type="mistral5",
        text_config=text,
        get_text_config=lambda: text,
    )


def _pool(
    page_size=INDEX_PAGE,
    size=POOL_SIZE,
    layers=None,
    dtype=torch.bfloat16,
    head_dim=256,
    device="cpu",
):
    return Mistral5DsaTokenToKVPool(
        size=size,
        dtype=dtype,
        page_size=page_size,
        head_num=1,
        head_dim=head_dim,
        full_attention_layer_ids=layers if layers is not None else DSA_LAYERS,
        device=device,
        mamba_pool=None,
        mistral5_index_head_dim=HEAD_DIM,
    )


def _req_to_token(rows=TABLE_ROWS, width=TABLE_WIDTH):
    """Request ``r`` owns the slot run ``[r * width, (r + 1) * width)``."""
    table = torch.zeros(rows, width, dtype=torch.int64)
    for r in range(rows):
        table[r] = torch.arange(width) + FIRST_SLOT + r * width
    return table


def _write_index(packed, slots, keys):
    q_fp8, scale = K.quantize_fp8_pow2(keys)
    K.store_index_k(packed, slots, q_fp8, scale, index_head_dim=HEAD_DIM)


def _indexer(text=None):
    """A freshly built indexer with finite weights (the loader has not run)."""
    indexer = B.Mistral5DSAIndexer(text or _text_config(), None, "")
    with torch.no_grad():
        for param in indexer.parameters():
            param.normal_(0.0, 0.02)
        for norm in (indexer.q_input_norm, indexer.k_norm):
            norm.weight.fill_(1.0)
            norm.bias.zero_()
    return indexer


def _runner(
    pool,
    req_to_token,
    context_len=8192,
    text=None,
    model_dtype=torch.bfloat16,
    kv_cache_dtype=None,
    page_size=INDEX_PAGE,
):
    text = _text_config() if text is None else text
    model_config = SimpleNamespace(
        hf_config=_nano_config(text=text),
        hf_text_config=text,
        dtype=model_dtype,
        context_len=context_len,
        get_num_kv_heads=lambda tp: 1,
    )
    return SimpleNamespace(
        device="cpu",
        model_config=model_config,
        kv_cache_dtype=model_dtype if kv_cache_dtype is None else kv_cache_dtype,
        kv_cache_dtype_str="auto" if kv_cache_dtype is None else "fp8_e4m3",
        page_size=page_size,
        token_to_kv_pool=pool,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        prefill_attention_backend_str="flashinfer",
        decode_attention_backend_str="flashinfer",
    )


class _FakeDense:
    """Stands in for the resolved dense full-attention backend."""

    needs_cpu_seq_lens = False
    supports_ragged_verify_graph = False

    def __init__(self, pool=None):
        self.extends = 0
        self.decodes = 0
        self.token_to_kv_pool = pool
        self.req_to_token_pool = None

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
        # The real enum, matching the base default the beta's FlashInfer
        # backend gets audited to on decode.
        return SharedReadEnds.IN_REPLAY

    @property
    def verify_mask(self):
        return None

    @property
    def data_type(self):
        return torch.bfloat16

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self.extends += 1
        return torch.zeros(
            q.shape[0], layer.tp_q_head_num * layer.v_head_dim, dtype=q.dtype
        )

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self.decodes += 1
        return torch.zeros(
            q.shape[0], layer.tp_q_head_num * layer.v_head_dim, dtype=q.dtype
        )


def _forward_batch(runner, prefix_lens, extend_lens, table=None):
    """The batch the scheduler hands the backend on an extend step."""
    table = _req_to_token() if table is None else table
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    positions, out = [], []
    for req, (p, e) in enumerate(zip(prefix_lens, extend_lens)):
        positions.extend(range(p, p + e))
        out.extend(table[req, p : p + e].tolist())
    return SimpleNamespace(
        batch_size=len(prefix_lens),
        req_pool_indices=torch.arange(len(prefix_lens), dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32),
        # The real ForwardBatch carries the host-side copy too, and the DSA group
        # plan reads it rather than syncing a gather back.
        extend_seq_lens_cpu=list(extend_lens),
        extend_prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32),
        positions=torch.tensor(positions, dtype=torch.int64),
        out_cache_loc=torch.tensor(out, dtype=torch.int64),
        forward_mode=SimpleNamespace(
            is_target_verify=lambda: False,
            is_extend=lambda: True,
            is_decode=lambda: False,
        ),
    )


def _fake_module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _layer(layer_id=DSA_LAYERS[0], heads=16, head_dim=256):
    return SimpleNamespace(
        layer_id=layer_id,
        tp_q_head_num=heads,
        tp_k_head_num=1,
        tp_v_head_num=1,
        head_dim=head_dim,
        qk_head_dim=head_dim,
        v_head_dim=head_dim,
        scaling=head_dim**-0.5,
        sliding_window_size=-1,
    )


class TestSelectionBoundary(unittest.TestCase):
    """2047 / 2048 / 2049 across the top-2048 threshold."""

    def test_at_and_below_topk_is_not_sparse(self):
        for length in (2047, 2048):
            with self.subTest(length=length):
                self.assertFalse(K.extend_is_sparse(length, TOPK))

    def test_one_past_topk_is_sparse(self):
        self.assertTrue(K.extend_is_sparse(TOPK + 1, TOPK))

    def test_invalid_topk_raises_instead_of_defaulting_dense(self):
        with self.assertRaises(ValueError):
            K.extend_is_sparse(10, 0)

    def test_selection_at_boundary_drops_exactly_the_lowest_key(self):
        scores = torch.tensor([[float(i) for i in range(1, TOPK + 2)]])
        selected = K.causal_topk(
            scores, torch.tensor([TOPK + 1], dtype=torch.int32), TOPK
        )
        self.assertEqual(selected.shape, (1, TOPK))
        self.assertEqual(sorted(selected[0].tolist()), list(range(1, TOPK + 1)))
        self.assertEqual(selected[0, 0].item(), TOPK, "best score first")

    def test_short_row_keeps_every_causal_key_and_pads(self):
        scores = torch.tensor([[3.0, 1.0, 2.0, 9.0]])
        selected = K.causal_topk(scores, torch.tensor([3], dtype=torch.int32), TOPK)
        # Position 3 has the row's best score but sits outside the causal
        # window; the other three are all kept and the tail is -1 padded.
        self.assertEqual(sorted(selected[0, :3].tolist()), [0, 1, 2])
        self.assertTrue((selected[0, 3:] == -1).all())

    def test_causality_beats_score_at_the_edge(self):
        scores = torch.zeros(1, 8)
        scores[0, 4] = 100.0
        selected = K.causal_topk(scores, torch.tensor([3], dtype=torch.int32), 4)
        self.assertEqual(sorted(v for v in selected[0].tolist() if v >= 0), [0, 1, 2])
        self.assertEqual(selected[0, 3].item(), -1)

    def test_selection_is_independent_of_the_row_chunking(self):
        scores = torch.rand(7, 4096)
        lengths = torch.tensor(
            [4096, 17, 2048, 2049, 2050, 100, 4096], dtype=torch.int32
        )
        whole = K.causal_topk(scores, lengths, TOPK)
        for size in (1, 2, 3, 5):
            pieces = [
                K.causal_topk(scores[i : i + size], lengths[i : i + size], TOPK)
                for i in range(0, 7, size)
            ]
            self.assertTrue(torch.equal(whole, torch.cat(pieces)))


class TestIndexScoreContract(unittest.TestCase):
    """The score identity deep_gemm.fp8_mqa_logits / fp8_paged_mqa_logits compute."""

    def _score(self, q, keys, weights, scales):
        return K.index_key_scores(
            q.to(torch.float8_e4m3fn),
            weights,
            keys.to(torch.float8_e4m3fn),
            scales,
        )

    def test_the_reference_case_scores_one(self):
        # Reviewer's repro: q = k = -1, weight = 1, key scale = 1 scores 1. An extra
        # ReLU or requantization on the query's coordinates scored this 0.
        q = torch.tensor([[[-1.0]]])
        keys = torch.tensor([[-1.0]])
        self.assertEqual(
            self._score(q, keys, torch.ones(1, 1), torch.ones(1)).item(), 1.0
        )

    def test_a_signed_query_contributes_through_a_signed_key(self):
        q = torch.tensor([[[1.0, -1.0]]])
        keys = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
        got = self._score(q, keys, torch.ones(1, 1), torch.ones(2))
        # dot(k0) = 0 -> relu 0; dot(k1) = 2 -> relu 2.
        self.assertEqual(got.tolist(), [[0.0, 2.0]])

    def test_weights_are_signed_and_per_head(self):
        q = torch.tensor([[[1.0], [1.0]]])
        keys = torch.tensor([[1.0]])
        weights = torch.tensor([[3.0, -1.0]])
        got = self._score(q, keys, weights, torch.ones(1))
        self.assertEqual(got.tolist(), [[2.0]])

    def test_each_key_carries_its_own_scale(self):
        q = torch.ones(1, 1, 4)
        keys = torch.ones(3, 4)
        scales = torch.tensor([1.0, 2.0, 0.5])
        got = self._score(q, keys, torch.ones(1, 1), scales)
        torch.testing.assert_close(got, torch.tensor([[4.0, 8.0, 2.0]]))

    def test_a_shared_window_scores_the_same_as_per_row_copies(self):
        torch.manual_seed(7)
        q = torch.randn(4, N_HEADS, HEAD_DIM)
        keys = torch.randn(11, HEAD_DIM)
        weights = torch.randn(4, N_HEADS)
        scales = 2.0 ** torch.randint(-3, 3, (11,)).float()
        shared = K.index_key_scores(
            q.to(torch.float8_e4m3fn), weights, keys.to(torch.float8_e4m3fn), scales
        )
        per_row = K.index_key_scores(
            q.to(torch.float8_e4m3fn),
            weights,
            keys.to(torch.float8_e4m3fn).unsqueeze(0).expand(4, -1, -1),
            scales.unsqueeze(0).expand(4, -1),
        )
        torch.testing.assert_close(shared, per_row, atol=0, rtol=0)

    def test_top_k_matches_an_independent_oracle(self):
        torch.manual_seed(8)
        scores = torch.randn(3, 128)
        lengths = torch.tensor([128, 40, 7], dtype=torch.int32)
        selected = K.causal_topk(scores, lengths, 32)
        for row, length in enumerate(lengths.tolist()):
            keep = selected[row][selected[row] >= 0].tolist()
            self.assertEqual(len(keep), min(length, 32))
            self.assertTrue(all(p < length for p in keep), "causal bound")
            threshold = (
                scores[row, :length].sort(descending=True).values[min(length, 32) - 1]
            )
            self.assertTrue(
                bool((scores[row, keep] >= threshold).all()), "not the top scores"
            )
            self.assertEqual(len(set(keep)), len(keep), "a key was kept twice")

    def test_the_kernel_group_plan_gives_every_row_its_own_causal_set(self):
        slots = torch.tensor([[7, 9, -1], [3, -1, -1]], dtype=torch.int32)
        kv_lens = torch.tensor([2, 1], dtype=torch.int64)
        cu_q, group_lens, max_q = K.triton_sparse_mqa_args(
            slots, kv_lens, torch.device("cpu")
        )
        # One row per group: the kernel's visible = kv_len - 1 + 1 + 0 per row, so it
        # reads exactly the valid prefix the selection emitted.
        self.assertEqual(cu_q.tolist(), [0, 1, 2])
        self.assertEqual(group_lens.tolist(), [2, 1])
        self.assertEqual(max_q, 1)

    def test_the_cuda_dispatch_passes_one_row_groups(self):
        """The real argument contract of _chunk_prefill, without a GPU."""
        seen = {}

        def fake_kernel(q, k, v, indices, cu_q, cu_k, kv_lens, scale, max_q):
            seen.update(
                indices=indices,
                cu_q=cu_q,
                cu_k=cu_k,
                kv_lens=kv_lens,
                scale=scale,
                max_q=max_q,
                q=q,
            )
            return torch.zeros(q.shape[0], q.shape[1], q.shape[2])

        q = torch.zeros(3, 2, 8)
        slots = torch.tensor([[4, 5], [7, -1], [1, 2]], dtype=torch.int64)
        out = K.sparse_mqa_attention(
            q,
            torch.zeros(16, 1, 8),
            torch.zeros(16, 1, 8),
            slots,
            sm_scale=0.125,
            kv_lens=torch.tensor([2, 1, 2]),
            kernel=fake_kernel,
        )
        self.assertEqual(tuple(out.shape), (3, 2, 8))
        self.assertEqual(seen["max_q"], 1, "one row per group: no dead CTAs")
        self.assertEqual(seen["cu_q"].tolist(), [0, 1, 2, 3])
        self.assertEqual(seen["kv_lens"].tolist(), [2, 1, 2])
        self.assertIsNone(seen["cu_k"], "slots are pool addresses, not ragged rows")
        self.assertEqual(seen["indices"].dtype, torch.int32)
        self.assertTrue(torch.equal(seen["indices"], slots.to(torch.int32)))
        self.assertEqual(seen["scale"], 0.125)


class TestIndexCacheLayout(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.pool = _pool()
        self.packed = self.pool.get_index_k_packed_buffer(DSA_LAYERS[0])

    def test_buffer_is_page_bytes_of_keys_then_scales(self):
        self.assertEqual(
            tuple(self.packed.shape),
            (-(-(POOL_SIZE + INDEX_PAGE) // INDEX_PAGE), INDEX_PAGE * (HEAD_DIM + 4)),
        )
        self.assertEqual(self.packed.dtype, torch.uint8)

    def test_keys_and_scales_round_trip(self):
        # Slot 63 would not do: page 0 is the allocator's scratch, so a key stored
        # there is not readable as a token's key (see the scratch test below).
        slots = torch.tensor([INDEX_PAGE, 130, 4000, 127])
        keys = torch.randn(4, HEAD_DIM)
        _write_index(self.packed, slots, keys)
        got_keys, got_scales = K.gather_index_k(
            self.packed, slots, index_head_dim=HEAD_DIM
        )
        dequant = got_keys * got_scales.unsqueeze(-1)
        # A round-up power-of-two UE8M0 scale keeps the absolute error inside
        # two E4M3 steps of the block's own magnitude (2^-4 of amax at worst).
        amax = keys.abs().amax(dim=-1, keepdim=True)
        self.assertTrue(
            bool(((dequant - keys).abs() <= amax / 8 + 1e-6).all()),
            f"FP8 round-trip escaped the E4M3 step: {(dequant - keys).abs().max()}",
        )
        self.assertTrue(bool((got_scales > 0).all()))
        log2 = got_scales.log2()
        self.assertTrue(
            bool((log2 == log2.round()).all()),
            "UE8M0 scales must stay exact powers of two",
        )

    def test_a_batch_window_keeps_its_shape_and_its_owners(self):
        """[rows, width] in, [rows, width] scales out -- never flattened.

        Two requests in one gather: if the window came back flat, both rows would be
        read as one longer shared key list and each request would score the other's
        slots.
        """
        _write_index(
            self.packed,
            torch.tensor([64, 65, 127, 128, 447]),
            torch.randn(5, HEAD_DIM),
        )
        window = torch.tensor([[64, 65, 127], [128, 447, -1]], dtype=torch.int64)
        keys, scales = K.gather_index_k(self.packed, window, index_head_dim=HEAD_DIM)
        self.assertEqual(tuple(keys.shape), (2, 3, HEAD_DIM))
        self.assertEqual(tuple(scales.shape), (2, 3))
        self.assertTrue(bool((keys[1, 2] == 0).all()), "padding read a live key")
        self.assertEqual(float(scales[1, 2]), 0.0)
        single, single_scales = K.gather_index_k(
            self.packed, window.reshape(-1), index_head_dim=HEAD_DIM
        )
        self.assertEqual(tuple(single.shape), (6, HEAD_DIM))
        self.assertTrue(
            torch.equal(single[:5], keys.reshape(-1, HEAD_DIM)[:5]),
            "the same slots scored differently by shape",
        )

        torch.manual_seed(21)
        queries = torch.randn(2, N_HEADS, HEAD_DIM).abs() + 0.25
        weights = torch.rand(2, N_HEADS) + 0.25
        q_fp8, _ = K.quantize_fp8_pow2(queries.reshape(-1, HEAD_DIM))
        q_fp8 = q_fp8.view(2, N_HEADS, HEAD_DIM)
        scores = K.index_key_scores(q_fp8, weights, keys, scales)
        self.assertEqual(tuple(scores.shape), (2, 3), "batched windows must not merge")
        # Row 1 never sees request 0's keys, and its padding column scores zero.
        per_row = K.index_key_scores(
            q_fp8,
            weights,
            keys[1].unsqueeze(0).expand(2, -1, -1),
            scales[1].unsqueeze(0).expand(2, -1),
        )
        self.assertEqual(float(scores[1, 2]), 0.0)
        self.assertAlmostEqual(float(scores[1, 0]), float(per_row[1, 0]), places=5)

    def test_the_reserved_page_holds_no_token_keys(self):
        """Slots inside the allocator's reserved page read empty, move empty."""
        K.store_index_k(
            self.packed,
            torch.tensor([-1, -1, INDEX_PAGE]),
            torch.full((3, HEAD_DIM), 3.0, dtype=torch.float8_e4m3fn),
            torch.full((3,), 8.0),
            index_head_dim=HEAD_DIM,
        )
        got, got_scales = K.gather_index_k(
            self.packed, torch.tensor([0, -1, INDEX_PAGE]), index_head_dim=HEAD_DIM
        )
        self.assertTrue(bool((got[:2] == 0).all()), "scratch residue read as a key")
        self.assertEqual(got_scales[:2].tolist(), [0.0, 0.0])
        self.assertTrue(bool((got[2] == 3.0).all()), "the real slot did not store")
        self.assertEqual(float(got_scales[2]), 8.0)
        # A move out of the reserved page hands over nothing, not the residue.
        live = torch.tensor(self.packed.shape[0] * INDEX_PAGE - 1)
        K.move_index_k(self.packed, live, torch.tensor([0]), index_head_dim=HEAD_DIM)
        moved, moved_scales = K.gather_index_k(
            self.packed, live, index_head_dim=HEAD_DIM
        )
        self.assertTrue(bool((moved == 0).all()))
        self.assertEqual(float(moved_scales), 0.0)

    def test_helpers_address_a_device_pool_from_host_slots(self):
        """A host slot list against a non-CPU cache: no device mix in the mask.

        Reproduced on the meta device, which needs no GPU: the base pool accepts
        host indices, and the sidecar's ``where`` must not be handed a CPU condition
        with meta/device data.
        """
        packed = self.packed.to("meta")
        host_slots = torch.tensor([[64, 65], [127, -1]], dtype=torch.int64)
        keys, scales = K.gather_index_k(packed, host_slots, index_head_dim=HEAD_DIM)
        self.assertEqual(keys.device.type, "meta")
        self.assertEqual(tuple(keys.shape), (2, 2, HEAD_DIM))
        self.assertEqual(tuple(scales.shape), (2, 2))
        pool = _pool(layers=[DSA_LAYERS[0]])
        blob = pool._index_bytes_at(packed, host_slots.reshape(-1))
        self.assertEqual(blob.device.type, "meta")
        self.assertEqual(tuple(blob.shape), (4, HEAD_DIM + 4))
        pool._store_index_bytes_at(packed, host_slots.reshape(-1), blob)
        # The FP8 KV scale buffer takes the same host list (it exists only for an
        # FP8 cache, which the attention side refuses on this bring-up path).
        fp8_pool = _pool(layers=[DSA_LAYERS[0]], dtype=torch.float8_e4m3fn)
        self.assertIsNotNone(fp8_pool.kv_scales)
        _, _, _, scales_cpu = fp8_pool.get_cpu_copy(
            torch.tensor([64, 127]), mamba_indices=None
        )
        # One row per requested slot; four raw exponent bytes each (K/V, two blocks).
        self.assertEqual(tuple(scales_cpu.shape), (len(DSA_LAYERS[:1]), 2, 4))
        self.assertEqual(scales_cpu.dtype, torch.uint8)
        self.assertEqual(scales_cpu.device.type, "cpu")

    def test_a_store_touches_only_its_own_page(self):
        slots = torch.tensor([INDEX_PAGE - 4, INDEX_PAGE - 1])
        _write_index(self.packed, slots, torch.randn(2, HEAD_DIM))
        before = self.packed.clone()
        _write_index(self.packed, torch.tensor([INDEX_PAGE]), torch.randn(1, HEAD_DIM))
        self.assertTrue(
            torch.equal(before[0], self.packed[0]), "a page-1 store clobbered page 0"
        )
        self.assertFalse(torch.equal(before[1], self.packed[1]))

    def test_store_rejects_a_wrong_key_width(self):
        with self.assertRaises(ValueError):
            K.store_index_k(
                self.packed,
                torch.tensor([0]),
                torch.zeros(1, 64, dtype=torch.float8_e4m3fn),
                torch.ones(1),
                index_head_dim=HEAD_DIM,
            )

    def test_store_rejects_a_row_scale_mismatch(self):
        with self.assertRaises(ValueError):
            K.store_index_k(
                self.packed,
                torch.tensor([0, 1, 2]),
                torch.zeros(1, HEAD_DIM, dtype=torch.float8_e4m3fn),
                torch.ones(1),
                index_head_dim=HEAD_DIM,
            )

    def test_move_index_k_moves_keys_between_slots(self):
        _write_index(self.packed, torch.tensor([128]), torch.randn(1, HEAD_DIM))
        K.move_index_k(
            self.packed,
            torch.tensor([192]),
            torch.tensor([128]),
            index_head_dim=HEAD_DIM,
        )
        moved, _ = K.gather_index_k(
            self.packed, torch.tensor([192]), index_head_dim=HEAD_DIM
        )
        original, _ = K.gather_index_k(
            self.packed, torch.tensor([128]), index_head_dim=HEAD_DIM
        )
        self.assertTrue(torch.equal(moved, original))

    def test_padding_slot_never_reads_back_a_real_key(self):
        """Padded locations read as empty and never land on a live row.

        ``PagedTokenToKVPoolAllocator.clear`` reserves page 0 and assigns pages
        1..n, so the highest slot -- the last row of the last page -- is a live
        token, and the reserved page's rows are the only scratch available.
        """
        num_pages = self.packed.shape[0]
        highest = num_pages * INDEX_PAGE - 1
        _write_index(
            self.packed,
            torch.tensor([0, INDEX_PAGE, highest]),
            torch.randn(3, HEAD_DIM),
        )
        keys, scales = K.gather_index_k(
            self.packed, torch.tensor([-1, highest]), index_head_dim=HEAD_DIM
        )
        self.assertTrue(bool((keys[0] == 0).all()), "a padding slot read a live key")
        self.assertEqual(float(scales[0]), 0.0, "a padding slot read a live scale")
        before = self.packed.clone()
        _write_index(self.packed, torch.tensor([-1, -1]), torch.randn(2, HEAD_DIM))
        self.assertTrue(
            torch.equal(before[1:], self.packed[1:]),
            "a -1 store clobbered an allocated page; only page 0 is scratch",
        )
        # And the top of the address space stays writable by a real store.
        K.store_index_k(
            self.packed,
            torch.tensor([highest]),
            torch.full((1, HEAD_DIM), 6.0, dtype=torch.float8_e4m3fn),
            torch.ones(1),
            index_head_dim=HEAD_DIM,
        )
        live, live_scales = K.gather_index_k(
            self.packed, torch.tensor([highest]), index_head_dim=HEAD_DIM
        )
        self.assertTrue(bool((live[0] == 6.0).all()))
        self.assertEqual(float(live_scales[0]), 1.0)

    def test_a_store_of_a_real_slot_leaves_the_scratch_page_alone(self):
        _write_index(self.packed, torch.tensor([INDEX_PAGE]), torch.randn(1, HEAD_DIM))
        self.assertTrue(
            bool((self.packed[0] == 0).all()),
            "a real store wrote through the allocator's reserved page",
        )

    def test_the_real_pool_moves_its_own_sidecar(self):
        """move_kv_cache is the compaction path; the index keys have to come too."""
        pool = _pool(layers=DSA_LAYERS[:2], head_dim=1)
        mha = pool.full_kv_pool
        mha.use_native_move_kv_cache = True  # the base pool's own CPU move
        src = torch.tensor([64, 128, 192])
        dst = torch.tensor([256, 320, 384])

        def write(buf, slots, values):
            buf[slots.long(), 0] = values.to(buf.dtype).view(len(slots), 1)

        write(mha.k_buffer[0], src, torch.tensor([1.0, 2.0, 3.0]))
        write(mha.v_buffer[0], src, torch.tensor([4.0, 5.0, 6.0]))
        write(mha.k_buffer[1], src, torch.tensor([7.0, 8.0, 9.0]))
        for i, layer in enumerate(DSA_LAYERS[:2]):
            _write_index(
                pool.get_index_k_packed_buffer(layer),
                src,
                torch.full((3, HEAD_DIM), float(i + 1)),
            )
        pool.move_kv_cache(dst, src)
        self.assertTrue(
            torch.equal(
                mha.k_buffer[0][dst.long(), 0].reshape(3).float(),
                torch.tensor([1.0, 2.0, 3.0]),
            ),
            "the base KV move did not happen either",
        )
        for i, layer in enumerate(DSA_LAYERS[:2]):
            keys, scales = K.gather_index_k(
                pool.get_index_k_packed_buffer(layer), dst, index_head_dim=HEAD_DIM
            )
            self.assertTrue(
                bool(((keys * scales.unsqueeze(-1)) == float(i + 1)).all()),
                f"layer {layer} kept no index keys after the pool moved them",
            )
            self.assertTrue(bool((scales > 0).all()))
            # A compaction move is a copy: the source rows stay put until the
            # allocator hands them out again, and the destination must carry the
            # *same* bytes -- moved verbatim, not re-quantized on the way.
            left, left_scales = K.gather_index_k(
                pool.get_index_k_packed_buffer(layer), src, index_head_dim=HEAD_DIM
            )
            self.assertTrue(
                torch.equal(left, keys) and torch.equal(left_scales, scales),
                f"layer {layer}'s move changed the index bytes",
            )

    def test_a_bigger_kv_page_copies_the_slots_it_was_given(self):
        # --page-size may be any multiple of the index block; the backup is per slot,
        # so a bigger KV page changes nothing about which rows travel.
        pool = _pool(page_size=4 * INDEX_PAGE, size=1024)
        packed = pool.get_index_k_packed_buffer(DSA_LAYERS[0])
        indices = torch.arange(INDEX_PAGE, 6 * INDEX_PAGE)
        _write_index(packed, indices, torch.randn(len(indices), HEAD_DIM))
        copy = pool.get_cpu_copy(indices, mamba_indices=None)
        self.assertEqual(
            copy[2][0].shape,
            (len(indices), HEAD_DIM + 4),
            "the snapshot is one row per requested slot",
        )
        packed.zero_()
        pool.load_cpu_copy(copy, indices, mamba_indices=None)
        got, scales = K.gather_index_k(packed, indices, index_head_dim=HEAD_DIM)
        self.assertTrue(bool((scales > 0).all()), "a 64-token block was skipped")
        self.assertTrue(bool((got.abs().sum(dim=-1) > 0).all()))


class TestRequestIsolation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.pool = _pool()
        self.table = _req_to_token()
        self.runner = _runner(self.pool, self.table)

    def test_slot_window_rows_stay_per_request(self):
        batch = _forward_batch(self.runner, [128, 128], [1, 1], table=self.table)
        backend = B.Mistral5DsaAttnBackend(self.runner, _FakeDense(self.pool))
        backend._init_dsa_metadata(batch)
        window = backend._request_slot_window(batch, 256)
        for row in range(2):
            low, high = _slot_run(row)
            visible = window[row, :129]
            self.assertTrue(
                bool(((visible >= low) & (visible < high)).all()),
                f"row {row} reached slots of another request",
            )
        self.assertFalse(bool((window[0, :129] == window[1, :129]).any()))

    def test_paged_and_flat_slot_addressing_agree(self):
        table = self.table[1, :512]
        page_table = K.page_table_from_slots(table.reshape(1, -1))
        positions = torch.tensor([[0, 5, 63, 64, 127, 200, -1]], dtype=torch.int32)
        slots = K.slots_from_positions(page_table, positions)
        want = [int(table[p]) if p >= 0 else -1 for p in positions[0].tolist()]
        self.assertEqual(slots[0].tolist(), want)

    def test_cached_prefix_continuation_selects_prefix_slots(self):
        """Keys written by an earlier forward are selectable by a later one."""
        packed = self.pool.get_index_k_packed_buffer(DSA_LAYERS[0])
        prefix_slots = self.table[1, :128]
        _write_index(packed, prefix_slots, torch.randn(128, HEAD_DIM))
        new_slot = self.table[1, 128].reshape(1)
        _write_index(packed, new_slot, torch.randn(1, HEAD_DIM))
        window = torch.cat([prefix_slots, new_slot]).reshape(1, -1)
        scores = torch.ones(1, window.shape[1])
        scores[:, :10] = 5.0  # the cached prefix scores best
        positions = K.causal_topk(scores, torch.tensor([129], dtype=torch.int32), 16)
        selected = K.slots_from_positions(K.page_table_from_slots(window), positions)
        self.assertTrue(bool((selected >= prefix_slots[0]).all()))
        self.assertTrue(bool((selected <= new_slot[0]).all()))
        self.assertEqual(
            sorted(selected[0, :10].tolist()), sorted(prefix_slots[:10].tolist())
        )

    def test_the_window_is_one_row_per_request_not_per_query_row(self):
        """An 8K-token prefill of one request must price one window."""
        batch = _forward_batch(self.runner, [TABLE_WIDTH - 8], [8], table=self.table)
        backend = B.Mistral5DsaAttnBackend(self.runner, _FakeDense(self.pool))
        backend._init_dsa_metadata(batch)
        window = backend._request_slot_window(batch, 256)
        self.assertEqual(tuple(window.shape), (batch.batch_size, 256))
        # The group plan, not a per-row gather, is what turns those window rows into
        # the rows of the flattened batch: one request extending 8 tokens is one
        # window and one group of 8 rows.
        rows = backend.rows
        self.assertEqual(rows.spans, [8])
        self.assertEqual(rows.groups, [(0, 0, 8)])
        per_row = window[rows.requests.long()]
        self.assertEqual(tuple(per_row.shape), (8, 256))
        self.assertTrue(bool((per_row[0] == per_row[7]).all()))
        self.assertIs(backend._slot_window_batch, batch)

    def test_decode_window_rows_are_the_request_rows(self):
        batch = _forward_batch(self.runner, [128, 128], [1, 1], table=self.table)
        batch.forward_mode = SimpleNamespace(
            is_target_verify=lambda: False,
            is_extend=lambda: False,
            is_decode=lambda: True,
        )
        backend = B.Mistral5DsaAttnBackend(self.runner, _FakeDense(self.pool))
        backend._init_dsa_metadata(batch)
        window = backend._request_slot_window(batch, 256)
        self.assertTrue(bool((window[1] == self.table[1, :256]).all()))
        low, high = _slot_run(1)
        self.assertTrue(bool(((window[1] >= low) & (window[1] < high)).all()))


class TestSparseAttentionOracle(unittest.TestCase):
    """The torch oracle the CUDA kernel is checked against."""

    def setUp(self):
        torch.manual_seed(1)
        self.head_dim = 8
        self.k = torch.randn(64, 1, self.head_dim)
        self.v = torch.randn(64, 1, self.head_dim)

    def _dense_reference(self, q, slots):
        keys = self.k[slots.long()].reshape(len(slots), -1, self.head_dim)
        values = self.v[slots.long()].reshape(len(slots), -1, self.head_dim)
        logits = torch.einsum("rhd,rkd->rhk", q, keys) * self.head_dim**-0.5
        return torch.einsum("rhk,rkd->rhd", torch.softmax(logits, dim=-1), values)

    def test_all_visible_rows_match_dense_attention(self):
        q = torch.randn(3, 2, self.head_dim)
        slots = torch.tensor(
            [[5, 9, 11, 40], [0, 3, 21, 63], [7, 8, 30, 31]], dtype=torch.int32
        )
        out = K.sparse_mqa_attention_torch(
            q,
            self.k,
            self.v,
            slots,
            sm_scale=self.head_dim**-0.5,
            kv_lens=torch.full((3,), 4),
        )
        for row in range(3):
            torch.testing.assert_close(
                out[row],
                self._dense_reference(q[row : row + 1], slots[row : row + 1])[0],
                atol=1e-5,
                rtol=1e-4,
            )

    def test_only_the_valid_prefix_of_a_row_is_read(self):
        q = torch.randn(1, 1, self.head_dim)
        slots = torch.tensor([[3, 4, 5, 6]], dtype=torch.int32)
        got = K.sparse_mqa_attention_torch(
            q,
            self.k,
            self.v,
            slots,
            sm_scale=self.head_dim**-0.5,
            kv_lens=torch.tensor([2]),
        )
        torch.testing.assert_close(
            got, self._dense_reference(q, slots[:, :2]), atol=1e-5, rtol=1e-4
        )

    def test_masked_entries_do_not_dilute_the_output(self):
        q = torch.randn(1, 1, self.head_dim)
        slots = torch.tensor([[7, 8, -1, -1]], dtype=torch.int32)
        got = K.sparse_mqa_attention_torch(
            q,
            self.k,
            self.v,
            slots,
            sm_scale=self.head_dim**-0.5,
            kv_lens=torch.tensor([2]),
        )
        torch.testing.assert_close(
            got, self._dense_reference(q, slots[:, :2]), atol=1e-5, rtol=1e-4
        )

    def test_empty_row_is_zero_not_nan(self):
        q = torch.randn(2, 1, self.head_dim)
        slots = torch.tensor([[4, 5], [9, 9]], dtype=torch.int32)
        got = K.sparse_mqa_attention_torch(
            q,
            self.k,
            self.v,
            slots,
            sm_scale=self.head_dim**-0.5,
            kv_lens=torch.tensor([2, 0]),
        )
        self.assertTrue(bool(torch.isfinite(got).all()))
        self.assertTrue(bool((got[1] == 0).all()))


class TestStepPlan(unittest.TestCase):
    """One plan per batch, sized by the live tokens, without syncing in a graph."""

    def setUp(self):
        torch.manual_seed(9)
        self.head_dim = 8
        self.pool = _pool(layers=[1], head_dim=self.head_dim)
        self.table = _req_to_token()
        # A 1M-token model context: the plan must not price the whole thing.
        self.runner = _runner(
            self.pool, self.table, context_len=1 << 20, page_size=INDEX_PAGE
        )
        self.backend = B.Mistral5DsaAttnBackend(self.runner, _FakeDense(self.pool))
        self.layer = _layer(1, heads=1, head_dim=self.head_dim)
        self.packed = self.pool.get_index_k_packed_buffer(1)

    def _decode_batch(self, seq_lens, table=None):
        table = self.table if table is None else table
        n = len(seq_lens)
        return SimpleNamespace(
            batch_size=n,
            req_pool_indices=torch.arange(n, dtype=torch.int64),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
            extend_seq_lens=None,
            extend_seq_lens_cpu=None,
            extend_prefix_lens=None,
            positions=torch.tensor([s - 1 for s in seq_lens], dtype=torch.int64),
            out_cache_loc=torch.tensor(
                [table[r, seq_lens[r] - 1] for r in range(n)], dtype=torch.int64
            ),
            forward_mode=SimpleNamespace(
                is_target_verify=lambda: False,
                is_extend=lambda: False,
                is_decode=lambda: True,
            ),
        )

    def test_decode_prices_the_live_window_not_the_model_context(self):
        batch = self._decode_batch([2049, 3])
        self.backend._init_dsa_metadata(batch)
        self.assertEqual(self.backend.score_width_step, TOPK + INDEX_PAGE)
        self.assertLess(self.backend.score_width_step, self.backend.score_width)
        window = self.backend._request_slot_window(batch, self.backend.score_width_step)
        self.assertEqual(tuple(window.shape), (2, TOPK + INDEX_PAGE))
        # The other request's live prefix must not reach past its own slots.
        low, high = _slot_run(1)
        self.assertTrue(bool(((window[1] >= low) & (window[1] < high)).all()))

    def test_the_plan_makes_no_device_sync_while_capturing(self):
        class _Hostless:
            """A GPU-only tensor: asking it for a host value would sync."""

            device = "cpu"

            def max(self):
                raise AssertionError("synced the batch inside a captured graph")

            def to(self, dtype):
                return torch.tensor([2049], dtype=dtype)

        batch = self._decode_batch([2049])
        batch.seq_lens_cpu = None
        batch.seq_lens = _Hostless()
        with patch.object(torch.cuda, "is_current_stream_capturing", lambda: True):
            self.backend._init_dsa_metadata(batch)
        # No host copy and in-graph: the static bound is the honest fallback.
        self.assertEqual(self.backend.score_width_step, self.backend.score_width)

    def test_decoding_past_the_boundary_sheds_exactly_one_key(self):
        """Short decode stays exact; the step that crosses top-k sheds one key.

        Every live key sits in (0.5, 1) so it carries a strictly positive FP8 code;
        the one below is all zeros, an unambiguous and unique minimum. Ranking by key
        *magnitude* would not be deterministic: per-token UE8M0 scales erase it.
        """
        # A wider table and a bigger pool than setUp gave us: rebuild the backend on
        # them, since it holds the pool it reads index keys from.
        self.table = _req_to_token(width=4096)
        self.pool = _pool(size=4096, layers=[1], head_dim=self.head_dim)
        self.runner = _runner(
            self.pool, self.table, context_len=1 << 20, page_size=INDEX_PAGE
        )
        self.backend = B.Mistral5DsaAttnBackend(self.runner, _FakeDense(self.pool))
        self.packed = self.pool.get_index_k_packed_buffer(1)
        keys = 0.5 + 0.5 * torch.rand(4096, HEAD_DIM)
        keys[0] = 0.0  # the sacrifice: an unscoreable key at position 0
        _write_index(self.packed, self.table[0, :4096], keys)
        q_fp8 = torch.zeros(1, 1, HEAD_DIM, dtype=torch.float8_e4m3fn)
        q_fp8[0, 0, 0] = 1.0
        weights = torch.ones(1, 1)
        shed = {}
        for length in (100, TOPK - 1, TOPK, TOPK + 1):
            batch = self._decode_batch([length])
            self.backend.init_forward_metadata(batch)
            slots, valid = self.backend._select_slots(
                self.layer,
                batch,
                q_fp8,
                weights,
                self.backend.rows,
                self.backend.score_width_step,
            )
            self.assertEqual(int(valid[0]), min(length, TOPK))
            causal = set(self.table[0, :length].tolist())
            kept = set(int(v) for v in slots[0] if v >= 0)
            self.assertTrue(kept <= causal, "selected a key outside the causal set")
            shed[length] = causal - kept
        # At or below the threshold every causal key survives, which is the set the
        # dense kernel would have read: exact, not a substitute.
        for length in (100, TOPK - 1, TOPK):
            self.assertEqual(shed[length], set())
        # One token past it, exactly one key is shed: the unscoreable one, scored
        # here independently of the backend's gather (the same quantized bytes, the
        # same identity, no causal mask and no chunking in the way).
        window = self.table[0, : TOPK + 1]
        keys_fp8, key_scales = K.gather_index_k(
            self.packed, window, index_head_dim=HEAD_DIM
        )
        scores = K.index_key_scores(q_fp8, weights, keys_fp8, key_scales)[0]
        worst = int(scores.argmin())
        self.assertEqual(worst, 0, "the fixture lost its unique minimum")
        self.assertEqual(shed[TOPK + 1], {int(window[worst])})

    def test_a_sparse_step_without_index_inputs_is_refused(self):
        batch = self._decode_batch([TOPK + 1])
        self.backend.init_forward_metadata(batch)
        self.assertTrue(self.backend.is_sparse)
        q = torch.zeros(1, 1, self.head_dim, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "no index tensors"):
            self.backend.forward_decode(q, q, q, self.layer, batch, True)
        # A model's non-sparse layer legitimately has none, and still goes dense.
        dense = _FakeDense(self.pool)
        self.backend._dense_backend = dense
        plain_layer = _layer(2, heads=1, head_dim=self.head_dim)
        out = self.backend.forward_decode(q, q, q, plain_layer, batch, True)
        self.assertEqual(dense.decodes, 1)
        self.assertEqual(tuple(out.shape), (1, 1 * self.head_dim))

    def test_attention_goes_through_the_single_kernels_helper(self):
        batch = self._decode_batch([TOPK + 1])
        self.backend.init_forward_metadata(batch)
        seen = {}

        def fake(q, k_cache, v_cache, slots, sm_scale, *, kv_lens, kernel=None):
            seen["kv_lens"] = kv_lens
            seen["slots"] = slots
            return torch.zeros(q.shape[0], q.shape[1], q.shape[2], dtype=q.dtype)

        with patch.object(K, "sparse_mqa_attention", fake):
            q = torch.zeros(1, 1, self.head_dim, dtype=torch.bfloat16)
            out = self.backend.forward_decode(
                q,
                q,
                q,
                self.layer,
                batch,
                False,
                dsa_index_q_fp8=torch.zeros(1, 1, HEAD_DIM, dtype=torch.float8_e4m3fn),
                dsa_index_weights=torch.ones(1, 1),
            )
        # The backend hands the attention stage flat rows and takes flat rows back.
        self.assertEqual(tuple(out.shape), (1, 1 * self.head_dim))
        self.assertEqual(seen["kv_lens"].tolist(), [TOPK])
        self.assertEqual(tuple(seen["slots"].shape), (1, TOPK))


class TestDecodeGraphReplay(unittest.TestCase):
    """The capture/replay contract of the decode CUDA graph, on CPU.

    The graph runner plans once at capture with dummy ``seq_len_fill_value``
    lengths in the static batch, then updates *those buffers in place* at every
    replay. Everything a captured kernel must see therefore has to live in the
    pool or in those stable buffers -- never in a per-plan copy: a converted
    snapshot keeps the dummy values, and once the next replan drops its last
    Python reference the allocator can hand its storage to someone else while
    the recorded kernels keep reading it.
    """

    CONTEXT = 8192  # the beta's configured capacity, not the dummy length

    def setUp(self):
        gen = torch.Generator().manual_seed(11)
        self.head_dim = 8
        # A radix-cached prefix arrives as a table row, so a request's pages are
        # not physically contiguous: scramble whole index pages inside its run.
        self.page_order = torch.randperm(self.CONTEXT // INDEX_PAGE, generator=gen)
        self.table = torch.empty(3, self.CONTEXT, dtype=torch.int64)
        for r in range(3):
            run = torch.arange(self.CONTEXT, dtype=torch.int64) + (
                FIRST_SLOT + r * self.CONTEXT
            )
            self.table[r] = run.view(-1, INDEX_PAGE)[self.page_order].reshape(-1)
        self.pool = _pool(
            size=FIRST_SLOT + 3 * self.CONTEXT, layers=[1], head_dim=self.head_dim
        )
        self.packed = self.pool.get_index_k_packed_buffer(1)
        self.runner = _runner(
            self.pool, self.table, context_len=self.CONTEXT, page_size=INDEX_PAGE
        )
        self.backend = B.Mistral5DsaAttnBackend(self.runner, _FakeDense(self.pool))
        self.layer = _layer(1, heads=1, head_dim=self.head_dim)
        # Every real key scores strictly positive; request 1's logical position 0
        # is an all-zero key, the unique minimum it must shed one past top-k.
        keys = 0.5 + 0.5 * torch.rand(3 * self.CONTEXT, HEAD_DIM, generator=gen)
        keys = keys.view(3, self.CONTEXT, HEAD_DIM)
        keys[1, 0] = 0.0
        for r in range(3):
            _write_index(self.packed, self.table[r], keys[r])
        self.q_fp8 = torch.zeros(2, N_HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn)
        self.q_fp8[:, :, 0] = 1.0
        self.weights = torch.zeros(2, N_HEADS)
        self.weights[:, 0] = 1.0

    def _decode_fm(self):
        return SimpleNamespace(
            is_target_verify=lambda: False,
            is_extend=lambda: False,
            is_decode=lambda: True,
        )

    def _static_batch(self, bs, seq_lens=None):
        """The decode graph runner's static batch: int64 buffers of the kind
        ``fill_from`` updates in place, seeded with the capture fill value."""
        seq = torch.full((bs,), 1, dtype=torch.int64)
        if seq_lens is not None:
            seq = torch.tensor(seq_lens, dtype=torch.int64)
        return SimpleNamespace(
            batch_size=bs,
            req_pool_indices=torch.zeros(bs, dtype=torch.int64),
            seq_lens=seq,
            seq_lens_cpu=seq.clone(),
            extend_seq_lens=None,
            extend_seq_lens_cpu=None,
            extend_prefix_lens=None,
            positions=(seq - 1).clone(),
            out_cache_loc=torch.zeros(bs, dtype=torch.int64),
            forward_mode=self._decode_fm(),
        )

    def _capture(self, bs=2):
        """Run the runner's capture-side callbacks; freeze what the graph records."""
        fb = self._static_batch(bs)
        backend = self.backend
        backend.init_forward_metadata_out_graph(fb, in_capture=True)
        backend._request_slot_window(fb, backend.score_width_step)
        backend.init_forward_metadata_in_graph(fb)
        return fb, (backend.rows, backend.score_width_step)

    def _replay(self, fb, captured, live_rows):
        """Replay the captured callbacks against the in-place-updated static buffers.

        ``fill_from`` has just written the live lengths and request rows into the
        runner's stable buffers; the out-graph replan then runs (the step that
        used to free the captured snapshot), and the replay re-executes the
        *captured* tensors -- the replan cannot replace them, so the pinned pair
        stands in for the graph's recorded pointers.
        """
        self.backend.init_forward_metadata_out_graph(fb)
        rows, width = captured
        self.backend.rows = rows
        self.backend.score_width_step = width
        # The captured in-graph body rebuilt the slot window (warmup's eager
        # gather must not be what the kernels read), so the replayed gather
        # recomputes it from the refreshed buffers.
        self.backend.init_forward_metadata_in_graph(fb)
        seen = {}

        def fake(q, k_cache, v_cache, slots, sm_scale, *, kv_lens, kernel=None):
            seen["slots"] = slots
            seen["kv_lens"] = kv_lens
            return torch.zeros(q.shape[0], q.shape[1], q.shape[2], dtype=q.dtype)

        with patch.object(K, "sparse_mqa_attention", fake):
            q = torch.zeros(live_rows, 1, self.head_dim, dtype=torch.bfloat16)
            out = self.backend.forward_decode(
                q,
                q,
                q,
                self.layer,
                fb,
                False,
                dsa_index_q_fp8=self.q_fp8[:live_rows],
                dsa_index_weights=self.weights[:live_rows],
            )
        self.assertEqual(tuple(out.shape), (live_rows, self.head_dim))
        return seen["slots"], seen["kv_lens"]

    def test_capture_plans_the_full_request_table_not_the_dummy_length(self):
        fb, (rows, width) = self._capture()
        # The dummy mirror is still 1; a width derived from it would freeze 64.
        self.assertEqual(fb.seq_lens_cpu.tolist(), [1, 1])
        self.assertEqual(width, self.CONTEXT)
        self.assertEqual(width, self.backend.score_width)
        # A captured eager warmup gather spanned the whole configured table...
        window = self.backend._request_slot_window(fb, width)
        self.assertEqual(tuple(window.shape), (2, self.CONTEXT))
        # ...and capture planning must not leak into the next *eager* step's
        # short shapes: a 65-token live decode still pays 128, not 8192.
        eager = self._static_batch(1, seq_lens=[65])
        self.backend.init_forward_metadata(eager)
        self.assertEqual(self.backend.score_width_step, 2 * INDEX_PAGE)
        self.backend._reset_slot_window()
        window = self.backend._request_slot_window(eager, self.backend.score_width_step)
        self.assertEqual(tuple(window.shape), (1, 2 * INDEX_PAGE))

    def test_captured_causal_lens_alias_the_stable_length_buffer(self):
        """The lifetime bug: the graph's causal bound must BE the runner buffer.

        A converted copy is dead storage the moment the next replan drops it --
        the recorded kernels would read whatever the allocator placed there.
        """
        fb, (rows, width) = self._capture()
        self.assertIs(rows.context_lens.dtype, torch.int64)
        self.assertEqual(rows.context_lens.data_ptr(), fb.seq_lens.data_ptr())
        # An eager prefill replan: this is what used to drop the converted
        # snapshot on the floor. The captured storage outlives it because it is
        # the pool-side buffer, and its values flow live.
        self.backend.init_forward_metadata(_forward_batch(self.runner, [0], [10]))
        self.assertEqual(rows.context_lens.data_ptr(), fb.seq_lens.data_ptr())
        self.assertEqual(rows.context_lens.tolist(), [1, 1])

    def test_replay_sees_live_lengths_and_live_request_rows(self):
        fb, captured = self._capture()
        live_run = set(self.table[1].tolist())
        row_zero = set(self.table[0].tolist())
        for live in (2, 65, 2048, 2049):
            with self.subTest(live=live):
                # fill_from semantics: in-place int64 updates; the live request
                # now owns table row 1, the padded tail keeps the ZERO/FILL
                # policy (req row 0, sentinel length 1).
                fb.seq_lens.fill_(1)
                fb.seq_lens[0] = live
                fb.req_pool_indices[0] = 1
                slots, valid = self._replay(fb, captured, live_rows=2)
                self.assertEqual(valid.tolist(), [min(live, TOPK), 1])
                kept = set(int(v) for v in slots[0, : int(valid[0])])
                causal = set(self.table[1, :live].tolist())
                if live <= TOPK:
                    # Page-rounded capture width covers every causal key, even
                    # at 65 where the dummy plan would have clipped at 64.
                    self.assertEqual(kept, causal)
                else:
                    self.assertEqual(kept, causal - {int(self.table[1, 0])})
                self.assertTrue(kept <= live_run)
                # The padded row is causally clipped to its sentinel length.
                self.assertEqual(
                    set(int(v) for v in slots[1, : int(valid[1])]),
                    {int(self.table[0, 0])},
                )
                # Masked/padding columns never fetch a foreign physical slot:
                # every non-negative entry belongs to one of the two table rows.
                unmasked = [int(v) for v in slots.reshape(-1).tolist() if v >= 0]
                self.assertTrue(set(unmasked) <= (live_run | row_zero), unmasked)

    def test_extend_capture_keeps_the_live_length_plan(self):
        """The prefill graph runner passes the same in_capture flag for EXTEND.

        The full-table width is a decode-graph rule: the captured decode
        kernels outlive the dummy batch, the prefill plan's dense/sparse
        choice must not. A 5-token extend stays short and exact at capture...
        """
        fb = _forward_batch(self.runner, [0], [5])
        self.backend.init_forward_metadata_out_graph(fb, in_capture=True)
        self.assertFalse(self.backend.is_sparse)
        self.assertEqual(self.backend.score_width_step, INDEX_PAGE)
        # ...and the continuation that crosses top-k still switches to sparse
        # at its live, page-rounded width.
        fb = _forward_batch(self.runner, [TOPK], [5])
        self.backend.init_forward_metadata_out_graph(fb, in_capture=True)
        self.assertTrue(self.backend.is_sparse)
        self.assertEqual(self.backend.score_width_step, TOPK + INDEX_PAGE)

    def test_graph_decode_declares_post_replay_shared_reads(self):
        """The req_to_token gather sits in forward, after the in-graph read marker.

        Forwarding the dense backend's IN_REPLAY bound would let the overlap
        scheduler reuse a shared request row while the captured gather can
        still be reading it, so this backend's fence lands after the replay.
        """
        decode_fm = self._decode_fm()
        extend_fm = SimpleNamespace(
            is_target_verify=lambda: False,
            is_extend=lambda: True,
            is_decode=lambda: False,
        )
        verify_fm = SimpleNamespace(
            is_target_verify=lambda: True,
            is_extend=lambda: False,
            is_decode=lambda: False,
        )
        # The beta's FlashInfer bound IN_REPLAY is pushed to POST_REPLAY...
        self.assertIs(
            self.backend.shared_read_ends(decode_fm), SharedReadEnds.POST_REPLAY
        )
        # ...a dense backend still owing an audit keeps its coarse fence: the
        # LATER of the two bounds wins, UNKNOWN outranks POST_REPLAY.
        self.backend._dense_backend.shared_read_ends = lambda fm: SharedReadEnds.UNKNOWN
        self.assertIs(self.backend.shared_read_ends(decode_fm), SharedReadEnds.UNKNOWN)
        # Every other mode keeps the wrapped dense backend's audited bound.
        self.assertIs(self.backend.shared_read_ends(extend_fm), SharedReadEnds.UNKNOWN)
        self.assertIs(self.backend.shared_read_ends(verify_fm), SharedReadEnds.UNKNOWN)


class TestBackendFactory(unittest.TestCase):
    """What the launcher gets, and what is refused rather than quietly degraded."""

    def test_above_threshold_returns_the_dsa_backend(self):
        backend = B.create_mistral5_dsa_backend(
            _runner(_pool(), _req_to_token(), context_len=TOPK + 1), _FakeDense()
        )
        self.assertIsInstance(backend, B.Mistral5DsaAttnBackend)
        self.assertTrue(backend.supports_mistral5_dsa)
        self.assertEqual(backend.index_topk, TOPK)
        self.assertEqual(backend.page_size, INDEX_PAGE)
        self.assertFalse(backend.is_fp8_kv)

    def test_at_or_below_threshold_keeps_the_dense_backend(self):
        dense = _FakeDense()
        self.assertIs(
            B.create_mistral5_dsa_backend(
                _runner(_pool(), _req_to_token(), context_len=TOPK), dense
            ),
            dense,
        )

    def test_no_silent_dense_substitute_above_threshold(self):
        with self.assertLogs(level="WARNING") as logs:
            B.create_mistral5_dsa_backend(
                _runner(_pool(), _req_to_token(), context_len=TOPK), _FakeDense()
            )
        self.assertTrue(
            any("exact because" in line for line in logs.output),
            "the one allowed dense fallback must announce itself",
        )
        backend = B.create_mistral5_dsa_backend(
            _runner(_pool(), _req_to_token(), context_len=TOPK + 1), _FakeDense()
        )
        self.assertIsInstance(backend, B.Mistral5DsaAttnBackend)

    def test_fp8_kv_layout_is_resolved_by_name_not_ignored(self):
        """E4M3 selects the scale-aware backend; any other quantized cache raises.

        The BF16-bring-up refusal of --kv-cache-dtype fp8_e4m3 is retired (the E4M3
        K/V cache is served here now, see ``mistral5_fp8_kv``); what still has to
        refuse is a quantized cache whose exponents this reader does not have.
        """
        runner = _runner(
            _pool(dtype=torch.float8_e4m3fn),
            _req_to_token(),
            context_len=8192,
            kv_cache_dtype=torch.float8_e4m3fn,
        )
        backend = B.create_mistral5_dsa_backend(runner, _FakeDense())
        self.assertIsInstance(backend, B.Mistral5DsaAttnBackend)
        self.assertTrue(backend.is_fp8_kv)
        for kv_dtype, kv_str in (
            (torch.float8_e4m3fn, "mxfp8"),
            (torch.float8_e5m2, "fp8_e5m2"),
            (torch.float16, "auto"),
        ):
            with self.subTest(kv_cache_dtype_str=kv_str):
                runner = _runner(
                    _pool(dtype=torch.float8_e4m3fn),
                    _req_to_token(),
                    context_len=8192,
                    kv_cache_dtype=kv_dtype,
                )
                runner.kv_cache_dtype_str = kv_str
                with self.assertRaises(NotImplementedError) as ctx:
                    B.create_mistral5_dsa_backend(runner, _FakeDense())
                self.assertIn("--kv-cache-dtype", str(ctx.exception))

    def test_page_size_not_a_multiple_of_the_index_block_raises(self):
        with self.assertRaises(ValueError) as ctx:
            _pool(page_size=32)
        self.assertIn("--page-size", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            _pool(page_size=1)
        self.assertIn("--page-size", str(ctx.exception))

    def test_backend_rejects_a_page_size_it_cannot_address(self):
        runner = _runner(
            _pool(page_size=64), _req_to_token(), context_len=8192, page_size=32
        )
        with self.assertRaises(ValueError) as ctx:
            B.Mistral5DsaAttnBackend(runner, _FakeDense())
        self.assertIn("--page-size", str(ctx.exception))

    def test_wrong_pool_type_raises(self):
        runner = _runner(_pool(), _req_to_token(), context_len=8192)
        runner.token_to_kv_pool = SimpleNamespace(
            full_attention_layer_id_mapping={1: 0}
        )
        with self.assertRaises(TypeError):
            B.Mistral5DsaAttnBackend(runner, _FakeDense())

    def test_draft_and_dense_only_configs_keep_their_backend(self):
        dense = _FakeDense()
        for label, arch in (
            ("mtp-draft", "Mistral5ForCausalLMMTP"),
            ("target", "Mistral5ForCausalLM"),
        ):
            for topk in (None, TOPK):
                with self.subTest(label=label, topk=topk):
                    text = _text_config(index_topk=topk)
                    runner = _runner(
                        _pool(),
                        _req_to_token(),
                        context_len=8192,
                        text=text,
                    )
                    runner.model_config.hf_config = _nano_config(
                        arch=arch, text=_text_config(index_topk=topk)
                    )
                    sparse = label == "target" and topk is not None
                    got = B.create_mistral5_dsa_backend(runner, dense)
                    want = B.Mistral5DsaAttnBackend if sparse else _FakeDense
                    self.assertIsInstance(got, want)

    def test_wrapping_is_idempotent(self):
        runner = _runner(_pool(), _req_to_token(), context_len=8192)
        backend = B.create_mistral5_dsa_backend(runner, _FakeDense())
        self.assertIs(B.create_mistral5_dsa_backend(runner, backend), backend)

    def test_launch_flags_are_explicit(self):
        self.assertEqual(
            B.launch_defaults(_text_config()),
            {
                "page_size": INDEX_PAGE,
                "attention_backend": "flashinfer",
                "kv_cache_dtype": "auto",
                "dtype": "bfloat16",
            },
        )

    def test_every_advertised_flag_is_a_real_server_arg(self):
        # A recipe that names a flag the parser does not have is worse than no
        # recipe: it reads as a guarantee and then silently does nothing. ServerArgs
        # derives `--field-name` from the dataclass field, so fields are the test.
        fields = SERVER_ARGS.read_text()
        for key in B.launch_defaults(_text_config()):
            self.assertRegex(
                fields, rf"(?m)^    {key}: ", f"--{key.replace('_', '-')} is not a flag"
            )
        # ... and top-k is not one of them: this release derives it from the
        # checkpoint's text config, so a recipe flag would be a lie.
        self.assertIn("get_dsa_index_topk(hf_config)", fields)

    def test_delegation_reaches_the_dense_backend(self):
        pool = _pool()
        dense = _FakeDense(pool)
        dense.req_to_token_pool = SimpleNamespace(req_to_token=_req_to_token())
        backend = B.Mistral5DsaAttnBackend(_runner(pool, _req_to_token()), dense)
        self.assertIs(backend.token_to_kv_pool, pool)
        self.assertEqual(backend.get_cuda_graph_seq_len_fill_value(), 1)
        self.assertIs(backend.data_type, torch.bfloat16)
        self.assertIsNone(backend.verify_mask)
        self.assertTrue(backend.support_triton())
        # Non-decode modes delegate verbatim (decode is the audited deviation:
        # no earlier than POST_REPLAY, see TestDecodeGraphReplay).
        self.assertIs(
            backend.shared_read_ends(
                SimpleNamespace(
                    is_target_verify=lambda: False,
                    is_extend=lambda: True,
                    is_decode=lambda: False,
                )
            ),
            SharedReadEnds.IN_REPLAY,
        )


class TestSparseForward(unittest.TestCase):
    """Store, score, select, attend — through the real pool on CPU."""

    def setUp(self):
        torch.manual_seed(4)
        self.head_dim = 8
        self.pool = _pool(layers=[1], head_dim=self.head_dim)
        self.table = _req_to_token()
        self.runner = _runner(self.pool, self.table, context_len=TOPK + 1)
        self.dense = _FakeDense(self.pool)
        self.backend = B.Mistral5DsaAttnBackend(self.runner, self.dense)
        self.layer = _layer(1, heads=1, head_dim=self.head_dim)
        self.k_cache = self.pool.full_kv_pool.k_buffer[0]
        self.v_cache = self.pool.full_kv_pool.v_buffer[0]
        self.packed = self.pool.get_index_k_packed_buffer(1)
        # Position 0's index key is all zeros, so its score is the unique minimum
        # and the key that top-k sheds; the rest are random directions (per-token
        # UE8M0 scales erase key magnitude, so a by-size ranking would be all ties).
        self.direction = torch.zeros(HEAD_DIM)
        self.direction[0] = 1.0
        self.n = TOPK + 1
        self.slots = self.table[0, : self.n]
        index_keys = 0.5 + 0.5 * torch.rand(self.n, HEAD_DIM)
        index_keys[0] = 0.0
        _write_index(self.packed, self.slots, index_keys)
        attn_keys = torch.stack(
            [
                torch.tensor([(i + 1) / self.n] + [0.0] * (self.head_dim - 1))
                for i in range(self.n)
            ]
        )
        self.attn_keys = torch.stack(
            [
                torch.tensor([(i + 1) / self.n] + [0.0] * (self.head_dim - 1))
                for i in range(self.n)
            ]
        )
        self.attn_values = torch.stack(
            [
                torch.tensor([((i % 7) + 1) / 7.0] + [0.0] * (self.head_dim - 1))
                for i in range(self.n)
            ]
        )
        self.k_cache[self.slots.long(), 0] = self.attn_keys.to(torch.bfloat16)
        self.v_cache[self.slots.long(), 0] = self.attn_values.to(torch.bfloat16)

    def _index_query(self):
        q = torch.zeros(1, 1, HEAD_DIM)
        q[:, 0, 0] = 1.0
        q_fp8, _ = K.quantize_fp8_pow2(q.reshape(-1, HEAD_DIM))
        return q_fp8.view(1, 1, HEAD_DIM), torch.ones(1, 1)

    def test_sparse_extend_output_is_dense_attention_over_the_kept_keys(self):
        batch = _forward_batch(self.runner, [self.n - 1], [1], table=self.table)
        self.backend._init_dsa_metadata(batch)
        self.assertTrue(self.backend.is_sparse)
        q_fp8, weights = self._index_query()
        new_key = self.attn_keys[-1:]
        k_fp8, k_scale = K.quantize_fp8_pow2(torch.full((1, HEAD_DIM), 0.75))
        out = self.backend.forward_extend(
            torch.tensor([[[1.0] + [0.0] * (self.head_dim - 1)]]).to(torch.bfloat16),
            new_key.to(torch.bfloat16).unsqueeze(1),
            self.attn_values[-1:].to(torch.bfloat16).unsqueeze(1),
            self.layer,
            batch,
            True,
            dsa_index_q_fp8=q_fp8,
            dsa_index_weights=weights,
            dsa_index_k_fp8=k_fp8,
            dsa_index_k_scale=k_scale,
        )
        first = torch.tensor([1.0] + [0.0] * (self.head_dim - 1)).reshape(-1, 1)
        logits = (self.attn_keys[1:] @ first).squeeze(-1)
        probabilities = torch.softmax(logits * self.head_dim**-0.5, dim=-1)
        expected = probabilities @ self.attn_values[1:]
        torch.testing.assert_close(
            out.float().reshape(-1), expected.float(), atol=2e-2, rtol=2e-2
        )
        self.assertEqual(self.dense.extends, 0)
        self.assertEqual(self.dense.decodes, 0)

    def test_the_dropped_key_is_not_attended(self):
        """A value only the worst key carries must vanish from the output."""
        first = torch.tensor([1.0] + [0.0] * (self.head_dim - 1))
        values = torch.zeros_like(self.attn_values)
        # Amplified by the row length so a leaked key is unmistakable next to the
        # ~1/topk probability every causal key carries here.
        values[0] = first * self.n
        self.v_cache[self.slots.long(), 0] = values.to(torch.bfloat16)
        batch = _forward_batch(self.runner, [self.n - 1], [1], table=self.table)
        self.backend._init_dsa_metadata(batch)
        q_fp8, weights = self._index_query()
        k_fp8, k_scale = K.quantize_fp8_pow2(torch.full((1, HEAD_DIM), 0.75))
        out = self.backend.forward_extend(
            torch.tensor([[[1.0] + [0.0] * (self.head_dim - 1)]]).to(torch.bfloat16),
            self.attn_keys[-1:].to(torch.bfloat16).unsqueeze(1),
            values[-1:].to(torch.bfloat16).unsqueeze(1),
            self.layer,
            batch,
            True,
            dsa_index_q_fp8=q_fp8,
            dsa_index_weights=weights,
            dsa_index_k_fp8=k_fp8,
            dsa_index_k_scale=k_scale,
        )
        # Attending every causal key (what a dense substitute would do) gives the
        # dropped key's value a real weight; the sparse result must not have it.
        logits = (self.attn_keys @ first).squeeze(-1) * self.head_dim**-0.5
        all_keys = torch.softmax(logits, dim=-1) @ values
        self.assertGreater(all_keys.abs().max().item(), 5e-2)
        self.assertLess(out.float().abs().max().item(), 1e-2)

    def test_selection_does_not_depend_on_where_the_chunks_fall(self):
        # The chunk size is a memory bound, not a semantic: force it to one row and
        # to everything, and the selection must agree.
        batch = _forward_batch(self.runner, [TOPK + 1, 100], [3, 2], table=self.table)
        self.backend._init_dsa_metadata(batch)
        hidden = torch.randn(5, 1024)
        q_fp8, weights, _, _ = _indexer()(hidden)
        rows = self.backend.rows
        args = (
            self.layer,
            batch,
            q_fp8,
            weights,
            rows,
            self.backend.score_width_step,
        )
        with patch.object(B, "score_row_chunk", lambda *a, **k: 1):
            one_slots, one_valid = self.backend._select_slots(*args)
        with patch.object(B, "score_row_chunk", lambda *a, **k: 500):
            all_slots, all_valid = self.backend._select_slots(*args)
        # Same keys, possibly a different order inside the list: compare the sets.
        self.assertEqual(one_valid.tolist(), all_valid.tolist())
        for row in range(5):
            self.assertEqual(
                sorted(one_slots[row][one_slots[row] >= 0].tolist()),
                sorted(all_slots[row][all_slots[row] >= 0].tolist()),
            )

    def test_a_group_plan_that_does_not_cover_the_rows_is_refused(self):
        # Spans come from the same batch as the rows, so a mismatch means plan and
        # tensors are from different steps: refuse rather than quietly score less.
        batch = _forward_batch(self.runner, [TOPK + 1, 100], [3, 2], table=self.table)
        self.backend._init_dsa_metadata(batch)
        rows = self.backend.rows
        rows.spans = [3]
        hidden = torch.randn(5, 1024)
        q_fp8, weights, _, _ = _indexer()(hidden)
        with self.assertRaisesRegex(ValueError, "cover 3 rows but 5 were scored"):
            self.backend._select_slots(
                self.layer,
                batch,
                q_fp8,
                weights,
                rows,
                self.backend.score_width_step,
            )

    def test_select_slots_reports_causal_counts_and_own_slots_only(self):
        batch = _forward_batch(self.runner, [TOPK + 1, 100], [3, 2], table=self.table)
        self.backend._init_dsa_metadata(batch)
        hidden = torch.randn(5, 1024)
        q_fp8, weights, _, _ = _indexer()(hidden)
        slots, valid = self.backend._select_slots(
            self.layer,
            batch,
            q_fp8,
            weights,
            self.backend.rows,
            self.backend.score_width_step,
        )
        self.assertEqual(slots.shape, (5, TOPK))
        self.assertEqual(valid.tolist(), [TOPK, TOPK, TOPK, 101, 102])
        for row in range(5):
            low, high = _slot_run(row // 3)
            own = slots[row][slots[row] >= 0]
            self.assertTrue(bool(((own >= low) & (own < high)).all()))
            # Causality: nothing past the row's own position.
            self.assertTrue(bool((own <= batch.out_cache_loc[row]).all()))

    def test_below_threshold_still_writes_the_index_cache(self):
        """Short contexts stay dense but must not skip the cache the long
        continuation will read."""
        batch = _forward_batch(self.runner, [10], [8], table=self.table)
        self.backend._init_dsa_metadata(batch)
        self.assertFalse(self.backend.is_sparse)
        q_fp8, weights, k_fp8, k_scale = _indexer()(torch.randn(8, 1024))
        self.backend.forward_extend(
            torch.randn(8, 1, self.head_dim, dtype=torch.bfloat16),
            torch.randn(8, 1, self.head_dim, dtype=torch.bfloat16),
            torch.randn(8, 1, self.head_dim, dtype=torch.bfloat16),
            self.layer,
            batch,
            True,
            dsa_index_q_fp8=q_fp8,
            dsa_index_weights=weights,
            dsa_index_k_fp8=k_fp8,
            dsa_index_k_scale=k_scale,
        )
        self.assertEqual(self.dense.extends, 1)
        keys, scales = K.gather_index_k(
            self.packed, batch.out_cache_loc, index_head_dim=HEAD_DIM
        )
        self.assertTrue(bool((scales > 0).all()))
        self.assertTrue(bool((keys.abs().sum() > 0)))

    def test_fused_index_k_store_is_refused_not_ignored(self):
        batch = _forward_batch(self.runner, [10], [8], table=self.table)
        self.backend._init_dsa_metadata(batch)
        q_fp8, weights, _, _ = _indexer()(torch.randn(8, 1024))
        with self.assertRaises(NotImplementedError):
            self.backend.forward_extend(
                torch.randn(8, 1, self.head_dim, dtype=torch.bfloat16),
                torch.randn(8, 1, self.head_dim, dtype=torch.bfloat16),
                torch.randn(8, 1, self.head_dim, dtype=torch.bfloat16),
                self.layer,
                batch,
                True,
                dsa_index_q_fp8=q_fp8,
                dsa_index_weights=weights,
                dsa_index_k_raw=torch.randn(8, HEAD_DIM),
            )

    def test_verify_mode_is_refused_not_silently_dense(self):
        batch = _forward_batch(self.runner, [10], [8], table=self.table)
        batch.forward_mode = SimpleNamespace(
            is_target_verify=lambda: True,
            is_extend=lambda: True,
            is_decode=lambda: False,
        )
        with self.assertRaises(NotImplementedError):
            self.backend.init_forward_metadata(batch)


class TestModelIndexerContract(unittest.TestCase):
    """The names and shapes W1's models/mistral5.py imports from this module."""

    def setUp(self):
        torch.manual_seed(5)
        self.text = _text_config()
        self.attention = B.Mistral5Attention(self.text, 1, None, "model.layers.1.attn")

    def test_parameter_names_match_the_checkpoint(self):
        self.assertEqual(
            {name for name, _ in self.attention.named_children()},
            {"qkv_proj", "o_proj", "indexer", "attn"},
        )
        indexer = self.attention.indexer
        self.assertEqual(
            {name.split(".")[0] for name, _ in indexer.named_parameters()},
            {"q_input_norm", "wq_b", "wk", "k_norm", "weights_proj"},
        )

    def test_tp1_head_geometry(self):
        self.assertEqual(self.attention.num_heads, 16)
        self.assertEqual(self.attention.num_kv_heads, 1)
        self.assertEqual(self.attention.q_size, 16 * 256)
        self.assertEqual(self.attention.kv_size, 256)
        self.assertEqual(self.attention.attn.head_dim, 256)
        self.assertEqual(self.attention.attn.scaling, 256**-0.5)

    def test_indexer_shapes(self):
        indexer = self.attention.indexer
        q_fp8, weights, k_fp8, k_scale = indexer(torch.randn(6, 1024))
        self.assertEqual(tuple(q_fp8.shape), (6, N_HEADS, HEAD_DIM))
        self.assertEqual(q_fp8.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(weights.shape), (6, N_HEADS))
        self.assertEqual(tuple(k_fp8.shape), (6, HEAD_DIM))
        self.assertEqual(tuple(k_scale.shape), (6, 1))
        fused_q, fused_w, k_raw = indexer.forward_fused(torch.randn(6, 1024))
        self.assertEqual(tuple(fused_q.shape), (6, 32, HEAD_DIM))
        self.assertEqual(tuple(fused_w.shape), (6, 32))
        self.assertEqual(tuple(k_raw.shape), (6, HEAD_DIM))
        self.assertEqual(indexer.weight_scale, (N_HEADS**-0.5) * (HEAD_DIM**-0.5))

    def test_indexer_rejects_a_key_width_the_cache_cannot_hold(self):
        with self.assertRaises(ValueError):
            B.Mistral5DSAIndexer(_text_config(index_head_dim=64), None, "")

    class _Capture(torch.nn.Module):
        supports_mistral5_dsa = True

        def __init__(self):
            super().__init__()
            self.kwargs = {}

        def forward(self, q, k, v, forward_batch, save_kv_cache=True, **kwargs):
            self.kwargs = kwargs
            self.q = q
            return torch.zeros(q.shape[0], 16 * 256, dtype=q.dtype)

    def test_attention_routes_indexer_outputs_to_the_backend(self):
        capture = self._Capture()
        self.attention.attn = capture
        original = B.get_attn_backend
        B.get_attn_backend = lambda: capture
        try:
            hidden = torch.randn(4, 1024)
            qkv, _ = self.attention.qkv_proj(hidden)
            batch = ForwardBatch(
                forward_mode=ForwardMode.EXTEND,
                batch_size=1,
                input_ids=torch.arange(4),
                req_pool_indices=torch.tensor([1]),
                seq_lens=torch.tensor([4], dtype=torch.int32),
                out_cache_loc=torch.arange(FIRST_SLOT, FIRST_SLOT + 4),
                seq_lens_sum=4,
            )
            out = self.attention._forward_qkv(hidden, qkv, batch)
        finally:
            B.get_attn_backend = original
        self.assertEqual(self.attention.qkv_proj.output_size, 16 * 256 + 2 * 256)
        self.assertEqual(tuple(capture.q.shape), (4, 16 * 256))
        self.assertEqual(out.shape, (4, 16 * 256))
        for key in (
            "dsa_index_q_fp8",
            "dsa_index_weights",
            "dsa_index_k_fp8",
            "dsa_index_k_scale",
            "aux_tensors",
        ):
            self.assertIn(key, capture.kwargs)
        self.assertEqual(capture.kwargs["dsa_index_k_fp8"].dtype, torch.float8_e4m3fn)

    def test_a_backend_without_dsa_support_stays_dense(self):
        class _Plain(torch.nn.Module):
            def forward(self, q, k, v, forward_batch, save_kv_cache=True, **kwargs):
                assert not any(name.startswith("dsa_index_") for name in kwargs)
                return torch.zeros(q.shape[0], 16 * 256, dtype=q.dtype)

        plain = _Plain()
        plain.supports_mistral5_dsa = False
        self.attention.attn = plain
        original = B.get_attn_backend
        B.get_attn_backend = lambda: plain
        try:
            hidden = torch.randn(2, 1024)
            qkv, _ = self.attention.qkv_proj(hidden)
            self.attention._forward_qkv(hidden, qkv, SimpleNamespace())
        finally:
            B.get_attn_backend = original

    def test_forward_sp_refuses_a_sharded_indexer(self):
        original = B.get_parallel
        B.get_parallel = lambda: SimpleNamespace(attn_tp_size=2, attn_tp_rank=1)
        try:
            self.attention.forward_sp(
                torch.randn(4, 1024),
                SimpleNamespace(),
                num_tokens=4,
                padded_tokens=4,
                tp_group=None,
            )
        except NotImplementedError as exc:
            self.assertIn("TP1", str(exc))
        else:
            self.fail("TP>1 sequence parallel must refuse, not compute a partial shard")
        finally:
            B.get_parallel = original


class TestPoolSizing(unittest.TestCase):
    """The sidecar has to fit inside the budget the profiler hands out."""

    def test_bytes_per_token_matches_the_paged_layout(self):
        self.assertEqual(
            Mistral5DsaTokenToKVPool.mistral5_dsa_bytes_per_token(
                index_head_dim=HEAD_DIM, num_layers=len(DSA_LAYERS)
            ),
            (HEAD_DIM + 4) * len(DSA_LAYERS),
        )
        self.assertEqual(
            K.index_k_bytes_per_token(
                index_head_dim=HEAD_DIM, num_layers=len(DSA_LAYERS)
            ),
            Mistral5DsaTokenToKVPool.mistral5_dsa_bytes_per_token(
                index_head_dim=HEAD_DIM, num_layers=len(DSA_LAYERS)
            ),
        )

    def test_pool_reports_the_index_cache_in_its_kv_size(self):
        size = 2048
        pool = _pool(size=size)
        k_size, v_size = pool.get_kv_size_bytes()
        self.assertEqual(
            k_size - v_size, len(DSA_LAYERS) * (size + INDEX_PAGE) * (HEAD_DIM + 4)
        )
        # The whole sidecar, not just the difference, has to be inside mem_usage.
        self.assertGreater(
            pool.mem_usage,
            len(DSA_LAYERS) * (size + INDEX_PAGE) * (HEAD_DIM + 4) / 2**30 / 2,
        )

    def test_configurator_charges_the_index_cache(self):
        charged = DefaultPoolConfigurator._compute_mistral5_dsa_cell_size(
            hf_config=_nano_config(), num_layers=len(DSA_LAYERS)
        )
        self.assertEqual(charged, (HEAD_DIM + 4) * len(DSA_LAYERS))
        for label, config in (
            (
                "qfn",
                _nano_config(text=SimpleNamespace(model_type="qwen3_next")),
            ),
            ("mtp-draft", _nano_config(arch="Mistral5ForCausalLMMTP")),
        ):
            with self.subTest(label):
                self.assertEqual(
                    DefaultPoolConfigurator._compute_mistral5_dsa_cell_size(
                        hf_config=config, num_layers=len(DSA_LAYERS)
                    ),
                    0,
                )
        self.assertEqual(
            DefaultPoolConfigurator._compute_mistral5_dsa_cell_size(
                hf_config=_nano_config(), num_layers=0
            ),
            0,
        )

    # ---- the E4M3 pool's other per-token buffer: raw K/V exponent bytes -----
    #
    # Four of them per token per full-attention layer (4 bytes), on the price.
    # Everything below is measured against the real allocation, so the numbers
    # are the pool's rather than a formula restated next to the formula.

    SCALE_BYTES = 4  # 4 uint8 exponent bytes per token per layer

    def _charged_sidecar(self, dtype, layers):
        return DefaultPoolConfigurator._compute_mistral5_dsa_cell_size(
            hf_config=_nano_config(), num_layers=len(layers), kv_cache_dtype=dtype
        )

    def _cell_size(
        self, dtype, layers=DSA_LAYERS, config=None, kv_cache_dtype_str=None
    ):
        """Nano TP1 per-token price, straight out of ``_compute_cell_size``.

        ``kv_cache_dtype_str`` defaults to the flag that resolves to ``dtype`` on
        CUDA; pass it to price a spelling whose resolved dtype is shared (HIP's
        fnuz, ``mxfp8`` -> e4m3) because the charge is gated on the dtype.
        """
        config = _nano_config() if config is None else config
        text = config.text_config
        kvc = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=config,
                hf_text_config=text,
                head_dim=256,
                v_head_dim=256,
                get_num_kv_heads=lambda *a: 1,
            ),
            kv_cache_dtype=dtype,
            layer_info=SimpleNamespace(
                start_layer=0, end_layer=48, num_effective_layers=len(layers)
            ),
            is_draft_worker=False,
            use_mla_backend=False,
        )
        parallel = SimpleNamespace(
            attn_tp_size=1,
            attn_dcp_size=1,
            attn_cp_size=1,
            config=SimpleNamespace(enable_dsa_cache_layer_split=False),
        )
        if kv_cache_dtype_str is None:
            kv_cache_dtype_str = {
                torch.bfloat16: "auto",
                torch.float8_e4m3fn: "fp8_e4m3",
            }[dtype]
        configurator = object.__new__(DefaultPoolConfigurator)
        configurator.kv_cache_dtype_str = kv_cache_dtype_str
        with (
            patch(
                "sglang.srt.model_executor.pool_configurator.get_parallel",
                lambda: parallel,
            ),
            patch("sglang.srt.layers.cp.utils.get_parallel", lambda: parallel),
            patch(
                "sglang.srt.model_executor.pool_configurator.mambaish_config",
                lambda mc: None,
            ),
        ):
            return configurator._compute_cell_size(kvc, len(layers))

    def _grants(self, cell_size, budget, page_size=INDEX_PAGE):
        """``calculate_pool_sizes`` on a pinned cell size: budget -> tokens."""
        configurator = object.__new__(DefaultPoolConfigurator)
        configurator._cell_size = cell_size
        configurator._draft_fixed_bytes = 0
        configurator._draft_window = None
        return configurator.calculate_pool_sizes(budget, page_size).max_total_num_tokens

    def _assert_priced_like_it_allocates(self, dtype, layers, device, size=128):
        """Charge the pool equals the sidecar the pool allocated, per slot.

        Every slot costs the same, so subtracting the reserved padding page's
        share and dividing by the real token count is the per-token footprint --
        the padding page is left out of the price convention for the MHA pool
        this sidecar sits next to, so leaving it in here would compare the wrong
        two numbers.
        """
        scales = self.SCALE_BYTES if dtype == torch.float8_e4m3fn else 0
        pool = _pool(size=size, dtype=dtype, layers=layers, device=device)
        charged = self._charged_sidecar(dtype, layers)
        slots = size + INDEX_PAGE
        self.assertEqual(
            charged,
            (HEAD_DIM + 4 + scales) * len(layers),
            "the charge moved off the layout it is supposed to price",
        )
        k_size, v_size = pool.get_kv_size_bytes()
        base_k, base_v = pool.full_kv_pool.get_kv_size_bytes()
        sidecar = k_size + v_size - base_k - base_v
        self.assertEqual(
            sidecar,
            charged * slots,
            "the pool allocated a sidecar the pricing does not describe",
        )
        self.assertEqual(
            (sidecar - charged * INDEX_PAGE) // size,
            charged,
            "excluding only the padding page, the real bytes are not the price",
        )
        self.assertIs(pool.kv_scales is not None, dtype == torch.float8_e4m3fn)
        self.assertEqual(
            pool.kv_scales.nbytes if pool.kv_scales is not None else 0,
            scales * len(layers) * slots,
            "the scale buffer is not 4 uint8 exponent bytes per token per layer",
        )
        if pool.kv_scales_page_pool:
            # The transfer view is the same bytes under the same names: one row
            # of page_size * 4 uint8 per KV page, totalling the buffer. PD
            # disagg hands these widths to the wire, so they are not free to
            # move just because the price now mentions the scales.
            self.assertEqual(
                sum(int(b.nbytes) for b in pool.kv_scales_page_pool),
                pool.kv_scales.nbytes,
            )
            self.assertEqual(
                {tuple(b.shape) for b in pool.kv_scales_page_pool},
                {(slots // INDEX_PAGE, INDEX_PAGE * 4)},
            )

    def test_the_price_covers_the_kv_scales_the_pool_allocates(self):
        """The sidecar the pool allocates is the sidecar the profiler charges.

        Before this the price stopped at the index cache, so an E4M3 run was
        charged 5152 B/token against a pool that occupies 5184, and the missing
        32 B/token came out of memory the run had already promised elsewhere.
        """
        for label, dtype in (("bf16", torch.bfloat16), ("e4m3", torch.float8_e4m3fn)):
            for layers in (DSA_LAYERS, DSA_LAYERS[:3]):
                with self.subTest(
                    f"{label}, {len(layers)} of {len(DSA_LAYERS)} layers"
                ):
                    self._assert_priced_like_it_allocates(dtype, layers, "cpu")

    @unittest.skipUnless(
        torch.cuda.is_available(), "the GPU case sizes a pool on the device"
    )
    def test_a_device_pool_is_priced_the_same_way(self):
        """Same invariant on the hardware this release runs on (SM120, TP1).

        Not evidence from this box, which has no GPU: it is the CPU measurement
        above re-run against a device allocation, where the memory-saver region
        and the caching allocator are in the path. Skips on a CPU runner.
        """
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(str(dtype)):
                self._assert_priced_like_it_allocates(dtype, DSA_LAYERS, "cuda")

    def test_only_the_fp8_dtype_pays_for_scales(self):
        """A dtype with no scale buffer gets no scale charge, at any layer count.

        The gate is the dtype the pool allocates on, not the ``--kv-cache-dtype``
        flag spelling: on HIP the flag resolves to ``float8_e4m3fnuz``, the pool
        allocates no scale buffer for it, and so neither does the price.
        """
        for n_layers in (0, 1, len(DSA_LAYERS)):
            for label, dtype in (
                ("bf16", torch.bfloat16),
                ("e4m3fnuz", getattr(torch, "float8_e4m3fnuz", torch.bfloat16)),
            ):
                with self.subTest(f"{label}, {n_layers} layers"):
                    self.assertEqual(
                        self._charged_sidecar(dtype, DSA_LAYERS[:n_layers]),
                        (HEAD_DIM + 4) * n_layers,
                    )
            with self.subTest(f"e4m3, {n_layers} layers"):
                self.assertEqual(
                    self._charged_sidecar(torch.float8_e4m3fn, DSA_LAYERS[:n_layers])
                    - (HEAD_DIM + 4) * n_layers,
                    self.SCALE_BYTES * n_layers,
                )

    def test_the_cell_size_prices_the_scales_too(self):
        """End to end through ``_compute_cell_size``, not just the sidecar hook."""
        bf16 = self._cell_size(torch.bfloat16)
        e4m3 = self._cell_size(torch.float8_e4m3fn)
        # KV (8 x 512 x 2) + index cache (8 x 132); no scale buffer allocated.
        self.assertEqual(bf16, 9248)
        # Same shape at 1 B/element, and 8 x 4 exponent bytes the E4M3 pool allocates.
        self.assertEqual(e4m3, 5184)
        self.assertEqual(
            e4m3 - (256 + 256) * len(DSA_LAYERS) - (HEAD_DIM + 4) * len(DSA_LAYERS),
            self.SCALE_BYTES * len(DSA_LAYERS),
            "the FP8 scale charge is not one per attention layer",
        )
        self.assertEqual(self._cell_size(torch.float8_e4m3fn, []), 0)
        self.assertEqual(
            self._cell_size(torch.float8_e4m3fn, DSA_LAYERS[:3]),
            (512 + HEAD_DIM + 4 + self.SCALE_BYTES) * 3,
        )
        with self.subTest("the gate is the resolved dtype, not the flag spelling"):
            # On HIP, --kv-cache-dtype fp8_e4m3 resolves to float8_e4m3fnuz, for
            # which the pool allocates no scale buffer, so the price stops at the
            # index cache there even under the same flag.
            fnuz = getattr(torch, "float8_e4m3fnuz", None)
            if fnuz is not None:
                self.assertEqual(
                    self._cell_size(fnuz, kv_cache_dtype_str="fp8_e4m3"),
                    5152,
                )
        with self.subTest("non-Mistral KV is not re-priced by this charge"):
            # QFN's shape: the same E4M3 KV, no Mistral 5 index cache, so no
            # sidecar bytes at all -- the charge stays 0 and Flash-Next sizing
            # is exactly what it was.
            qfn = self._cell_size(
                torch.float8_e4m3fn,
                config=_nano_config(
                    text=SimpleNamespace(
                        model_type="qwen3_next", index_head_dim=HEAD_DIM
                    )
                ),
            )
            self.assertEqual(qfn, 512 * len(DSA_LAYERS))
            self.assertEqual(
                self._cell_size(
                    torch.float8_e4m3fn,
                    config=_nano_config(arch="Mistral5ForCausalLMMTP"),
                ),
                512 * len(DSA_LAYERS),
                "the MTP draft has no index cache to price either",
            )

    def test_the_unpriced_scales_would_have_granted_pages_that_do_not_exist(self):
        """The boundary the missing charge caused: too many tokens, too few pages.

        A budget that holds exactly 4,718,592 real E4M3 tokens (144 MiB more than
        the index-cache-only price accounts for) priced 4,747,840 tokens, and a
        pool that big needs more memory than the budget is.
        """
        tokens = 4_718_592
        # 4 B / token / attention layer -> exactly Nano's 8 full layers.
        self.assertEqual(self.SCALE_BYTES * len(DSA_LAYERS), 32)
        self.assertEqual(self.SCALE_BYTES * len(DSA_LAYERS) * tokens, 144 * 2**20)
        # 5184 stays the budget's independent footing: it is the per-token
        # footprint measured off the real CPU pool, not this task's price. The
        # grant is priced by _compute_cell_size, and 5152 is the historical
        # control -- the price as it stood before the scales were accounted for.
        budget = 5184 * tokens
        cell_size = self._cell_size(torch.float8_e4m3fn)
        self.assertEqual(self._grants(cell_size, budget), tokens)
        over_granted = self._grants(5152, budget)
        self.assertGreater(over_granted, tokens)
        self.assertGreater(over_granted * 5184, budget, "the over-grant actually fits")
        self.assertEqual(
            (over_granted - tokens) % INDEX_PAGE,
            0,
            "a page-rounded grant is off by whole pages",
        )
        self.assertEqual(over_granted - tokens, 457 * INDEX_PAGE)
        # An explicit token budget is the other entry point, and it is a
        # constraint rather than a price: the corrected cell size must not
        # shrink a usable request, only the auto-sized one.
        configurator = object.__new__(DefaultPoolConfigurator)
        configurator._cell_size = cell_size
        configurator._draft_fixed_bytes = 0
        configurator._draft_window = None
        self.assertEqual(
            configurator.calculate_pool_sizes_from_max_tokens(
                tokens + 32, INDEX_PAGE
            ).max_total_num_tokens,
            tokens,
        )

    def test_cpu_copy_carries_index_keys(self):
        pool = _pool()
        packed = pool.get_index_k_packed_buffer(DSA_LAYERS[0])
        indices = torch.arange(INDEX_PAGE, 3 * INDEX_PAGE)
        _write_index(packed, indices, torch.randn(len(indices), HEAD_DIM))
        copied = pool.get_cpu_copy(indices, mamba_indices=None)
        self.assertEqual(len(copied), 4)
        self.assertIsNotNone(copied[2])
        packed.zero_()
        pool.load_cpu_copy(copied, indices, mamba_indices=None)
        restored, _ = K.gather_index_k(packed, indices, index_head_dim=HEAD_DIM)
        self.assertTrue(bool(restored.abs().sum() > 0))

    def test_a_reordered_backup_restores_in_the_callers_order(self):
        """The base KV copy follows logical token order; so must the sidecar.

        Two page runs are backed up out of order (later run first) and restored onto
        a contiguous destination. Each run carries its own value, so a copy that
        sorted or deduplicated the slot list -- or worked a whole page at a time --
        shows up as a K row and an index key that disagree.
        """
        pool = _pool(layers=DSA_LAYERS[:2], size=POOL_SIZE, head_dim=1)
        mha = pool.full_kv_pool
        run_a = torch.arange(128, 128 + INDEX_PAGE)  # logical page 2, backed up first
        run_b = torch.arange(64, 64 + INDEX_PAGE)  # logical page 1, earlier slots
        indices = torch.cat([run_a, run_b])
        dst = torch.arange(192, 192 + 2 * INDEX_PAGE)
        for layer in DSA_LAYERS[:2]:
            packed = pool.get_index_k_packed_buffer(layer)
            for run, value in ((run_a, 2.0), (run_b, 1.0)):
                K.store_index_k(
                    packed,
                    run,
                    torch.full((len(run), HEAD_DIM), value, dtype=torch.float8_e4m3fn),
                    torch.ones(len(run)),
                    index_head_dim=HEAD_DIM,
                )
        for i in range(2):
            mha.k_buffer[i][run_a.long(), 0] = 2.0
            mha.k_buffer[i][run_b.long(), 0] = 1.0
        copied = pool.get_cpu_copy(indices, mamba_indices=None)
        pool.load_cpu_copy(copied, dst, mamba_indices=None)
        for i, layer in enumerate(DSA_LAYERS[:2]):
            keys, scales = K.gather_index_k(
                pool.get_index_k_packed_buffer(layer), dst, index_head_dim=HEAD_DIM
            )
            dequantized = (keys * scales.unsqueeze(-1)).amax(dim=-1)
            self.assertEqual(
                dequantized.tolist(),
                [2.0] * INDEX_PAGE + [1.0] * INDEX_PAGE,
                "the sidecar was restored in page order, not the caller's order",
            )
            restored_kv = mha.k_buffer[i][dst.long(), 0].reshape(-1).float().tolist()
            self.assertEqual(
                restored_kv,
                dequantized.tolist(),
                "KV rows and index keys landed on different slots",
            )

    def test_a_partial_backup_touches_only_the_slots_it_covered(self):
        """Whole-page copies would write rows the caller never asked about."""
        pool = _pool(layers=[DSA_LAYERS[0], DSA_LAYERS[1]], size=POOL_SIZE, head_dim=1)
        mha = pool.full_kv_pool
        src = torch.arange(64, 192)
        for layer in (DSA_LAYERS[0], DSA_LAYERS[1]):
            _write_index(
                pool.get_index_k_packed_buffer(layer),
                src,
                torch.randn(len(src), HEAD_DIM),
            )
        neighbours = torch.tensor([321])
        for layer in (DSA_LAYERS[0], DSA_LAYERS[1]):
            _write_index(
                pool.get_index_k_packed_buffer(layer),
                neighbours,
                torch.full((1, HEAD_DIM), 7.0),
            )
        mha.k_buffer[0][65] = torch.full((1, 1), 3.0, dtype=mha.k_buffer[0].dtype)
        copied = pool.get_cpu_copy(torch.tensor([65]), mamba_indices=None)
        pool.load_cpu_copy(copied, torch.tensor([320]), mamba_indices=None)
        for layer in (DSA_LAYERS[0], DSA_LAYERS[1]):
            moved, moved_scales = K.gather_index_k(
                pool.get_index_k_packed_buffer(layer),
                torch.tensor([320]),
                index_head_dim=HEAD_DIM,
            )
            self.assertTrue(bool((moved_scales > 0).all()))
            untouched, untouched_scales = K.gather_index_k(
                pool.get_index_k_packed_buffer(layer),
                neighbours,
                index_head_dim=HEAD_DIM,
            )
            self.assertTrue(
                bool(((untouched * untouched_scales.unsqueeze(-1)) == 7.0).all()),
                "a one-slot restore overwrote its neighbour's index key",
            )
        self.assertTrue(bool((mha.k_buffer[0][320].float().abs().sum() > 0)))
        self.assertEqual(mha.k_buffer[0][321].float().sum().item(), 0.0)

    def test_hicache_is_refused_rather_than_half_backed_up(self):
        with self.assertRaises(NotImplementedError) as ctx:
            Mistral5DsaTokenToKVPool(
                size=2048,
                dtype=torch.bfloat16,
                page_size=INDEX_PAGE,
                head_num=1,
                head_dim=256,
                full_attention_layer_ids=DSA_LAYERS,
                device="cpu",
                mamba_pool=None,
                mistral5_index_head_dim=HEAD_DIM,
                enable_hierarchical_cache=True,
            )
        self.assertIn("--enable-hierarchical-cache", str(ctx.exception))

    def test_index_head_dim_predicate(self):
        self.assertEqual(
            Mistral5DsaTokenToKVPool.index_head_dim_of(_nano_config()), HEAD_DIM
        )
        self.assertIsNone(
            Mistral5DsaTokenToKVPool.index_head_dim_of(
                _nano_config(text=SimpleNamespace(model_type="qwen3_next"))
            )
        )
        self.assertIsNone(
            Mistral5DsaTokenToKVPool.index_head_dim_of(
                _nano_config(arch="Mistral5ForCausalLMMTP")
            )
        )


class TestAttentionBackendWrapper(unittest.TestCase):
    """The registry wiring, exercised -- not grepped.

    ``ModelConfig._derive_hybrid_model`` populates ``full_attention_layer_ids`` only
    for hybrid-SWA shapes, so a NemoChonk ModelConfig has no such attribute: the
    wrapper has to take the layer list from the registered (unwrapped) config of the
    model that owns its full-attention side, and must keep reading the old place for
    every other hybrid.
    """

    NANO_LAYERS = [5, 9, 14, 19, 24, 29, 34, 38]

    class _Recorder:
        def __init__(self, full, linear, layers):
            type(self).last = {"full": full, "linear": linear, "layers": layers}

    def setUp(self):
        self.R = _FakeDense()
        pool = _pool()
        self.runner = _runner(pool, _req_to_token(), context_len=TOPK + 1)
        self.runner.use_mla_backend = False
        self.runner.is_draft_worker = False
        self.pool = pool

    def _call(self, backend_module, spec_config, model_layers):
        self._Recorder.last = {}
        spec = SimpleNamespace(
            backend_class_name=f"{backend_module}.Mistral5GDPAttnBackend",
            hybrid_backend_class_name="test.recorder.Hybrid",
            full_attn_backend_factory_name=None,
        )
        # What the runner's own model config knows about full-attention layers.
        # ``_MISSING`` reproduces a NemoChonk ModelConfig, whose derivation never
        # ran because it is not a hybrid-SWA shape.
        # The wrapper reads the layer list off ``runner.model_config``, which for a
        # NemoChonk shape never had it derived; other hybrids do have it.
        model_config = self.runner.model_config
        if model_layers is not _MISSING:
            model_config.full_attention_layer_ids = model_layers
        elif hasattr(model_config, "full_attention_layer_ids"):
            del model_config.full_attention_layer_ids
        wanted = f"{backend_module}.Mistral5GDPAttnBackend"
        real_import = REG.import_backend_class

        def fake_import(name):
            if name == wanted:
                return lambda runner: "linear-backend"
            if name == "test.recorder.Hybrid":
                return self._Recorder
            return real_import(name)

        with (
            patch.object(
                REG, "get_linear_attn_config", lambda cfg: (spec, spec_config)
            ),
            patch.object(REG, "import_backend_class", fake_import),
            patch.object(REG, "hybrid_gdn_config", lambda mc: None),
            patch.object(REG, "kimi_linear_config", lambda mc: None),
            patch.object(REG, "hybrid_lightning_config", lambda mc: None),
            patch.object(REG, "mambaish_config", lambda mc: mc),
            # The branch's own imports are of linear-attention backends this test
            # does not exercise, and the Triton helpers behind them do not load on a
            # CPU-only box; stand in for them so the wrapper's own logic runs.
            patch.dict(
                sys.modules,
                {
                    name: _fake_module(name, **attrs)
                    for name, attrs in (
                        (
                            "sglang.kernels.ops.attention.fla.utils",
                            {"check_environments": lambda: None},
                        ),
                        (
                            "sglang.srt.layers.attention.linear.kda_backend",
                            {"KDAAttnBackend": object},
                        ),
                        (
                            "sglang.srt.layers.attention.linear.lightning_backend",
                            {"LightningAttentionBackend": object},
                        ),
                        (
                            "sglang.srt.layers.attention.linear.utils",
                            {
                                "resolve_linear_attn_backends": lambda *a, **k: (
                                    None,
                                    None,
                                )
                            },
                        ),
                        (
                            "sglang.srt.layers.attention.linear.gdn_backend",
                            {
                                "GDNAttnBackend": object,
                                "flashinfer_gdn_prefill_default": lambda *a, **k: None,
                            },
                        ),
                        (
                            "sglang.srt.layers.attention.hybrid_linear_attn_backend",
                            {
                                "HybridLinearAttnBackend": self._Recorder,
                                "Mamba2AttnBackend": object,
                            },
                        ),
                    )
                },
            ),
        ):
            got = REG.attn_backend_wrapper(self.runner, self.R)
        self.assertIs(got.__class__, self._Recorder)
        return self._Recorder.last

    def test_nano_takes_its_layers_from_the_registered_config(self):
        last = self._call(
            "sglang.srt.layers.attention.mistral5_gdp_backend",
            SimpleNamespace(full_attention_layer_ids=self.NANO_LAYERS),
            # A ModelConfig that never derived the list: reading it would raise.
            _MISSING,
        )
        self.assertIsInstance(last["full"], B.Mistral5DsaAttnBackend)
        self.assertEqual(last["layers"], self.NANO_LAYERS)
        self.assertEqual(last["linear"], "linear-backend")

    def test_a_model_that_does_not_own_its_attention_side_is_untouched(self):
        last = self._call(
            "sglang.srt.layers.attention.some_other_gdp_backend",
            SimpleNamespace(full_attention_layer_ids=[1, 2, 3]),
            [7, 8, 9],
        )
        self.assertIs(last["full"], self.R, "the resolved backend must pass through")
        self.assertEqual(
            last["layers"],
            [7, 8, 9],
            "another hybrid still reads the runner's own layer list",
        )


class _Missing:
    """Stand-in for a ModelConfig attribute that was never derived."""

    def __getattr__(self, item):
        raise AttributeError(item)


_MISS_SENTINEL = _Missing()
_MISSING = _MISS_SENTINEL


class TestQfnImportIsolation(unittest.TestCase):
    """Sizing a cache the model does not have must not import what it does not have."""

    class _Blocker:
        def __init__(self, name):
            self.name = name
            self.hits = 0

        def find_module(self, fullname, path=None):
            if fullname == self.name:
                self.hits += 1
                return self
            return None

        def load_module(self, fullname):
            raise ImportError(f"{fullname} was imported on a non-Mistral path")

    def _blocked(self, fn):
        sys.modules.pop(KERNELS, None)
        blocker = self._Blocker(KERNELS)
        sys.meta_path.insert(0, blocker)
        try:
            out = fn()
        finally:
            sys.meta_path.remove(sys.meta_path[0])
            del blocker
        self.assertNotIn(
            KERNELS, sys.modules, "the Nano kernels were imported by memory planning"
        )
        return out

    def test_the_sidecar_predicate_needs_no_kernels(self):
        self.assertEqual(
            self._blocked(
                lambda: DefaultPoolConfigurator._compute_mistral5_dsa_cell_size(
                    hf_config=_nano_config(), num_layers=len(DSA_LAYERS)
                )
            ),
            (HEAD_DIM + 4) * len(DSA_LAYERS),
        )
        self.assertEqual(
            self._blocked(
                lambda: DefaultPoolConfigurator._compute_mistral5_dsa_cell_size(
                    hf_config=_nano_config(),
                    num_layers=len(DSA_LAYERS),
                    kv_cache_dtype=torch.float8_e4m3fn,
                )
            ),
            (HEAD_DIM + 4 + 4) * len(DSA_LAYERS),
            "pricing the FP8 scales must not reach for the FP8 kernels",
        )
        self.assertEqual(
            self._blocked(
                lambda: DefaultPoolConfigurator._compute_mistral5_dsa_cell_size(
                    hf_config=_nano_config(
                        text=SimpleNamespace(model_type="qwen3_next")
                    ),
                    num_layers=len(DSA_LAYERS),
                    kv_cache_dtype=torch.float8_e4m3fn,
                )
            ),
            0,
        )

    def test_the_pool_module_does_not_import_the_kernels_at_arm(self):
        """A deferred import keeps `import mistral5_dsa_kv_pool` cheap for everyone."""
        tree = ast.parse(POOL_SOURCE.read_text())
        for node in tree.body:
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                self.assertNotIn("mistral5_dsa_kernels", name, ast.dump(node)[:80])


class TestSourceContract(unittest.TestCase):
    """The wiring the model (W1) and the launcher depend on."""

    def read(self, *parts):
        return SOURCE.joinpath(*parts).read_text()

    def test_cache_configurator_selects_the_dsa_pool_for_mistral5(self):
        src = self.read("mem_cache", "kv_cache_configurator.py")
        self.assertIn("Mistral5DsaTokenToKVPool", src)
        self.assertIn("mistral5_index_head_dim", src)
        # The QFN / Qwen QSA pools must stay reachable: the DSA branch is one
        # elif ahead of them, not a replacement for them.
        self.assertIn("QwenDSATokenToKVPool", src)
        self.assertIn("QSATokenToKVPool", src)

    def test_registry_wires_the_full_attention_factory(self):
        src = self.read("layers", "attention", "attention_registry.py")
        self.assertIn("create_mistral5_dsa_backend", src)
        self.assertIn("mistral5_gdp_backend", src)
        self.assertIn("full_attn_factory", src)

    def test_pool_sizing_is_wired_into_the_cell_size(self):
        src = self.read("model_executor", "pool_configurator.py")
        body = src.split("def _compute_cell_size", 1)[1]
        body = body.split("def calculate_pool_sizes", 1)[0]
        self.assertIn("_compute_mistral5_dsa_cell_size(", body)
        self.assertIn("cell_size +=", body)
        # The resolved dtype rides along, so the scale charge is the pool's own
        # dtype test rather than a second opinion on which dtypes have scales.
        self.assertIn("kv_cache_dtype=kv_cache_dtype", body)

    def test_the_scale_width_is_defined_once(self):
        """Pricing reads the pool's layout constants instead of restating them."""
        pool_src = POOL_SOURCE.read_text()
        self.assertIn("MISTRAL5_DSA_KV_SCALE_FLOATS", pool_src)
        self.assertIn("MISTRAL5_DSA_KV_SCALE_BYTES", pool_src)
        self.assertIn(
            "page_size * MISTRAL5_DSA_KV_SCALE_BYTES",
            pool_src,
            "the scale page view went back to a bare width",
        )
        pricing = self.read("model_executor", "pool_configurator.py")
        pricing = pricing.split("def _compute_mistral5_dsa_cell_size", 1)[1].split(
            "def _compute_qsa_cell_size", 1
        )[0]
        self.assertIn("kv_dtype=kv_cache_dtype", pricing)
        for stray in ("* 16", "16 *", "* 4)"):
            self.assertNotIn(stray, pricing, "the sidecar width got restated here")

    def test_nano_backends_are_not_imported_eagerly(self):
        src = self.read("layers", "attention", "attention_registry.py")
        for line in src.splitlines():
            if line.startswith(("from ", "import ")):
                self.assertNotIn("mistral5", line)
        self.assertIn("import_backend_class", src)

    def test_backend_does_not_assume_deepgemm_or_trtllm(self):
        src = self.read("layers", "attention", "mistral5_dsa_backend.py")
        self.assertNotIn("import deep_gemm", src)
        self.assertNotIn("trtllm_batch_decode_with_kv_cache", src)
        self.assertIn("sparse_mqa_attention", src)

    def test_dsa_branch_is_gated_so_qfn_cache_is_unchanged(self):
        src = self.read("mem_cache", "kv_cache_configurator.py")
        branch = src.split("def _build_hybrid_linear_kv_pool", 1)[1]
        dsa_at = branch.index("if mistral5_index_head_dim is not None:")
        qsa_at = branch.index("elif qsa_profile is None:")
        self.assertLess(
            dsa_at,
            qsa_at,
            "the DSA pool must be an added branch, not a replacement for QFN's",
        )
        self.assertIn("index_head_dim_of", branch)
        self.assertIn("enable_hierarchical_cache", branch)
        # QFN / Qwen shapes still land on the pools they had before.
        self.assertIn("pool_class = HybridLinearKVPool", branch)
        self.assertIn("pool_class = QwenDSATokenToKVPool", branch)
        self.assertIn("pool_class = QSATokenToKVPool", branch)


if __name__ == "__main__":
    unittest.main()
