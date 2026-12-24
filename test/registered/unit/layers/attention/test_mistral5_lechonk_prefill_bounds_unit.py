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
"""LeChonk (Mistral 5 Nano DSA) mixed-length EXTEND selection bounds.

CPU-only by design. One EXTEND step scores every request at the batch's
page-rounded longest sequence length, so a short prompt riding with a long
continuation gathers and scores the long request's whole context for nothing.
The per-request bound lives on the live host lengths the step plan already
trusts, so what has to be pinned here is exactly what it may and may not move:

* an eager EXTEND group gathers/scores no more than its own page-rounded
  sequence length, while the longest group still prices the batch width;
* the selection itself — scoring, causal mask, top-k, position-to-slot mapping
  and the exact valid counts — is IDENTICAL to full-width scoring down to the
  physical slot, including exact ties at the top-k boundary: the narrowed
  scores are right-padded with -inf to the baseline rank width before ranking
  (the tie test probes the unpadded narrow ranking to show this is what keeps
  tied keys from being re-shuffled by the bound);
* a captured batch (width baked while replay carries the live lengths), a batch
  without the host mirror, and decode all keep the conservative batch width;
* the bound reads only host metadata: no device-to-host conversion runs inside
  the scoring loop;
* slot selection never touches the attention KV storage, so it cannot depend on
  its dtype.

Reference sources (pinned, same lineage as the ported backend):
  * sgl-project/sglang PR 59465 (JustinTong0323/sglang@3ea0f99),
    ``python/sglang/srt/layers/attention/mistral5_dsa_backend.py`` — Apache-2.0.
  * the vLLM Mistral 5 reference, ``vllm/models/mistral/mistral_large5/nvidia/
    indexer.py`` (shisa-ai/Mistral5-NemoChonk-Preview) — Apache-2.0.

Nano's real selection shape is used throughout: a 4 x 128 learned FP8 indexer
and top-2048 over the 64-token index pages.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import mistral5_dsa_backend as B
from sglang.srt.layers.attention import mistral5_dsa_kernels as K
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    MISTRAL5_DSA_INDEX_PAGE as INDEX_PAGE,
)
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    Mistral5DsaTokenToKVPool,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TOPK = 2048  # text_config.index_topk of the released Nano checkpoint
HEAD_DIM = 128  # the one block the UE8M0 scale covers
N_HEADS = 4
ATT_HEAD_DIM = 8  # attention head_dim shrunk; selection never reads the KV cache
DSA_LAYER = 1
FIRST_SLOT = INDEX_PAGE  # slots [0, page) are the pool's reserved padding page
TABLE_ROWS = 3
TABLE_WIDTH = INDEX_PAGE * 40  # 2560: a 2049-token request plus stale tail
POOL_SIZE = FIRST_SLOT + TABLE_ROWS * TABLE_WIDTH
# The shipped recipe runs a 1,048,576-token context; the bound math is
# width-independent, so the fixture prices the same page rounding at 2560.
CONTEXT_LEN = 1_048_576


def _extend_fm():
    return SimpleNamespace(
        is_target_verify=lambda: False,
        is_extend=lambda: True,
        is_decode=lambda: False,
    )


def _decode_fm():
    return SimpleNamespace(
        is_target_verify=lambda: False,
        is_extend=lambda: False,
        is_decode=lambda: True,
    )


def _pool(device="cpu", dtype=torch.bfloat16):
    return Mistral5DsaTokenToKVPool(
        size=POOL_SIZE,
        dtype=dtype,
        page_size=INDEX_PAGE,
        head_num=1,
        head_dim=ATT_HEAD_DIM,
        full_attention_layer_ids=[DSA_LAYER],
        device=device,
        mamba_pool=None,
        mistral5_index_head_dim=HEAD_DIM,
    )


def _table(device="cpu"):
    """Request ``r`` owns the (page-scrambled) slot run of its table row."""
    gen = torch.Generator().manual_seed(7)
    pages = torch.arange(TABLE_WIDTH // INDEX_PAGE)
    table = torch.empty(TABLE_ROWS, TABLE_WIDTH, dtype=torch.int64)
    for r in range(TABLE_ROWS):
        order = torch.randperm(pages.numel(), generator=gen)
        run = (
            (
                torch.arange(TABLE_WIDTH, dtype=torch.int64)
                + FIRST_SLOT
                + r * TABLE_WIDTH
            )
            .view(-1, INDEX_PAGE)[order]
            .reshape(-1)
        )
        table[r] = run
    return table.to(device)


def _text_config(index_topk=TOPK):
    return SimpleNamespace(
        model_type="mistral5_text",
        hidden_size=1024,
        head_dim=256,
        num_attention_heads=16,
        num_key_value_heads=1,
        index_n_heads=N_HEADS,
        index_head_dim=HEAD_DIM,
        index_topk=index_topk,
        indexer_norm_eps=1e-6,
    )


class _FakeDense:
    """Selection never reaches the attention stage in this module."""


_PARALLEL = None


def setUpModule():
    """The TP1 fixture has no process groups, so the attention-TP geometry
    production reads live is pinned for this module only -- and handed back
    (same contract as the DSA selection unit suite)."""
    global _PARALLEL
    _PARALLEL = patch.object(
        B,
        "get_parallel",
        new=lambda: SimpleNamespace(attn_tp_size=1, attn_tp_rank=0),
    )
    _PARALLEL.start()


def tearDownModule():
    _PARALLEL.stop()


def _backend(pool, table, device="cpu", index_topk=TOPK):
    text = _text_config(index_topk=index_topk)
    runner = SimpleNamespace(
        device=device,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["Mistral5ForCausalLM"],
                text_config=text,
                get_text_config=lambda: text,
            ),
            hf_text_config=text,
            dtype=torch.bfloat16,
            context_len=CONTEXT_LEN,
            get_num_kv_heads=lambda tp: 1,
        ),
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str="auto",
        page_size=INDEX_PAGE,
        token_to_kv_pool=pool,
        req_to_token_pool=SimpleNamespace(req_to_token=table),
        prefill_attention_backend_str="flashinfer",
    )
    return B.Mistral5DsaAttnBackend(runner, _FakeDense())


def _layer():
    return SimpleNamespace(
        layer_id=DSA_LAYER,
        tp_q_head_num=16,
        tp_k_head_num=1,
        tp_v_head_num=1,
        head_dim=ATT_HEAD_DIM,
        qk_head_dim=ATT_HEAD_DIM,
        v_head_dim=ATT_HEAD_DIM,
        scaling=ATT_HEAD_DIM**-0.5,
    )


_TABLE = _table()


def _write_keys(packed, row, n_keys):
    """Strictly ordered per-position scores over table ``row``'s first slots.

    Identical FP8 byte blocks (one exact 1.0 quantization) under a per-column
    scale ladder ``1 + i/8192``: every column scores ``A * scale_i`` with the
    same positive query factor ``A``, so positions never tie and the kept set
    is exactly the causal tail. Key content is orthogonal to a width bound —
    the bound only ever removes causally masked columns.
    """
    payload = torch.full((n_keys, HEAD_DIM), 1.0)
    q_fp8, _ = K.quantize_fp8_pow2(payload)
    scales = 1.0 + torch.arange(n_keys, dtype=torch.float32) / 8192.0
    K.store_index_k(
        packed, _TABLE[row, :n_keys], q_fp8, scales, index_head_dim=HEAD_DIM
    )
    return scales


def _indexer_queries(n_rows, seed):
    gen = torch.Generator().manual_seed(seed)
    # Positive queries keep every FP8 dot positive under the ladder keys, so
    # the score of a column is its (unique) scale times one shared row factor.
    q = 0.25 + torch.rand(n_rows, N_HEADS, HEAD_DIM, generator=gen)
    q_fp8, q_scale = K.quantize_fp8_pow2(q.reshape(-1, HEAD_DIM))
    weights = (
        (torch.rand(n_rows, N_HEADS, generator=gen) + 0.25)
        * q_scale.view(n_rows, N_HEADS)
        * (N_HEADS**-0.5)
        * (HEAD_DIM**-0.5)
    )
    return q_fp8.view(n_rows, N_HEADS, HEAD_DIM), weights


def _extend_batch(prefix_lens, extend_lens, req_rows, host_lens=True, device="cpu"):
    """The extend batch the scheduler hands the backend, in the given request order.

    ``req_rows[b]`` is the ``req_to_token`` row of batch position ``b``, so the
    batch order and the table rows separate freely (mixed-order batches reuse
    the same requests at the same physical slots). ``host_lens=False``
    reproduces the metadata pass that only carries the GPU lengths.
    """
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    positions, out = [], []
    for req, (p, e) in zip(req_rows, zip(prefix_lens, extend_lens)):
        positions.extend(range(p, p + e))
        out.extend(_TABLE[req, p : p + e].tolist())
    return SimpleNamespace(
        batch_size=len(prefix_lens),
        req_pool_indices=torch.tensor(req_rows, dtype=torch.int64, device=device),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        seq_lens_cpu=(torch.tensor(seq_lens, dtype=torch.int32) if host_lens else None),
        extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32, device=device),
        extend_seq_lens_cpu=list(extend_lens),
        extend_prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32, device=device),
        positions=torch.tensor(positions, dtype=torch.int64, device=device),
        out_cache_loc=torch.tensor(out, dtype=torch.int64, device=device),
        forward_mode=_extend_fm(),
    )


def _observed_select(backend, batch, rows, width, q_fp8, weights, layer=None):
    """Run one selection, reporting the gathered and score-GEMM column counts.

    Both recorders pass through to the real kernels; the widths they report are
    what the slot gather and the score GEMM were actually built at, in group
    order (one gather per request, one GEMM per chunk). Ranking runs at the
    baseline width regardless — narrowed scores are -inf padded before the
    top-k — so these are the widths the bound removes work AT, not the matrix
    the selector sees.
    """
    gathers, scores = [], []
    real_gather = B.gather_index_k
    real_scores = B.index_key_scores

    def gather(packed, slots, **kw):
        gathers.append(int(slots.shape[-1]))
        return real_gather(packed, slots, **kw)

    def score(q, w, k_fp8, k_scale):
        scores.append(int(k_fp8.shape[-2]))
        return real_scores(q, w, k_fp8, k_scale)

    with (
        patch.object(B, "gather_index_k", gather),
        patch.object(B, "index_key_scores", score),
    ):
        out_slots, out_valid = backend._select_slots(
            layer or _layer(), batch, q_fp8, weights, rows, width
        )
    return out_slots, out_valid, gathers, scores


def _causal_set_oracle(scores, context_lens, topk):
    """The kept *positions* per row as sets — an independent reading of the mask.

    Deliberately not ``causal_topk``: the point is to re-derive which keys are
    legal (the causal bound is the only law) and how many survive, from the
    full-width score matrix itself.
    """
    out = []
    for row in range(scores.shape[0]):
        limit = int(context_lens[row])
        kept = torch.topk(scores[row, :limit], min(limit, topk), sorted=False).indices
        out.append({int(i) for i in kept.tolist()})
    return out


class _SelectionFixture(unittest.TestCase):
    def setUp(self):
        self.pool = _pool()
        self.packed = self.pool.get_index_k_packed_buffer(DSA_LAYER)
        self.table = _TABLE
        self.backend = _backend(self.pool, self.table)
        self.layer = _layer()


class TestMixedLengthBounds(_SelectionFixture):
    """The issue, pinned: a short request must not price the long one's context."""

    def setUp(self):
        super().setUp()
        for row in range(TABLE_ROWS):
            _write_keys(self.packed, row, n_keys=2049)
        # Queries belong to requests, not row positions: each request keeps the
        # same indexer rows wherever it sits in the batch.
        self.q_long, self.w_long = _indexer_queries(49, seed=23)
        self.q_short, self.w_short = _indexer_queries(65, seed=24)
        self.q_fp8 = torch.cat([self.q_long, self.q_short])
        self.weights = torch.cat([self.w_long, self.w_short])
        self.q_fp8_swapped = torch.cat([self.q_short, self.q_long])
        self.weights_swapped = torch.cat([self.w_short, self.w_long])
        self.q_deep, self.w_deep = _indexer_queries(2049, seed=25)

    def test_short_group_in_long_batch_scores_only_its_own_length(self):
        batch = _extend_batch([2000, 0], [49, 65], [0, 1])
        self.backend._init_dsa_metadata(batch)
        self.assertTrue(self.backend.is_sparse)
        slots, valid, gathers, scores = _observed_select(
            self.backend,
            batch,
            self.backend.rows,
            self.backend.score_width_step,
            self.q_fp8[:114],
            self.weights[:114],
        )
        batch_width = K.score_width(2049, INDEX_PAGE)
        # Group order is batch order: the long continuation first, then the
        # short prompt. The long group keeps the batch width (its own bound IS
        # the batch width); the short group is bounded to its own length.
        self.assertEqual(gathers, [batch_width, K.score_width(65, INDEX_PAGE)])
        self.assertEqual(set(scores), {batch_width, K.score_width(65, INDEX_PAGE)})
        self.assertEqual(valid[:49].tolist(), [min(2001 + i, TOPK) for i in range(49)])
        self.assertEqual(valid[49:].tolist(), list(range(1, 66)))
        # Every short row kept its whole causal set (rows are shorter than top-k).
        for row in range(49, 114):
            self.assertEqual(int((slots[row] >= 0).sum()), int(valid[row]))

    def test_mixed_row_order_bounds_follow_the_request(self):
        """The bound is a per-request fact: swapping the batch order swaps it."""
        forward = _extend_batch([2000, 0], [49, 65], [0, 1])
        swapped = _extend_batch([0, 2000], [65, 49], [1, 0])
        self.backend._init_dsa_metadata(forward)
        a_slots, a_valid, a_gather, _ = _observed_select(
            self.backend,
            forward,
            self.backend.rows,
            self.backend.score_width_step,
            self.q_fp8[:114],
            self.weights[:114],
        )
        self.backend._init_dsa_metadata(swapped)
        b_slots, b_valid, b_gather, _ = _observed_select(
            self.backend,
            swapped,
            self.backend.rows,
            self.backend.score_width_step,
            self.q_fp8_swapped,
            self.weights_swapped,
        )
        self.assertEqual(a_gather, [2112, 128])
        self.assertEqual(b_gather, [128, 2112])
        # Same requests, same rows, same selection regardless of the neighbour
        # (the two requests live in different table rows, so compare per request).
        self.assertTrue(
            torch.equal(a_slots[:49], b_slots[65:])
            and torch.equal(a_valid[:49], b_valid[65:])
        )
        self.assertTrue(
            torch.equal(a_slots[49:], b_slots[:65])
            and torch.equal(a_valid[49:], b_valid[:65])
        )

    def test_empty_group_and_coverage_survive_the_bound(self):
        """A zero-span request keeps the offset bookkeeping honest."""
        batch = _extend_batch([2000, 500, 0], [49, 0, 65], [0, 2, 1])
        self.backend._init_dsa_metadata(batch)
        slots, valid, gathers, _ = _observed_select(
            self.backend,
            batch,
            self.backend.rows,
            self.backend.score_width_step,
            self.q_fp8[:114],
            self.weights[:114],
        )
        # The empty middle group is gathered at its own bound, not the batch's,
        # and contributes no chunks.
        self.assertEqual(gathers, [2112, 512, 128])
        self.assertEqual(valid[:49].tolist(), [min(2001 + i, TOPK) for i in range(49)])
        self.assertEqual(valid[49:].tolist(), list(range(1, 66)))
        self.assertTrue((slots >= -1).all())

    def test_group_bounds_at_the_page_edges(self):
        """63/64/65-token neighbours round to 64/64/128, never to the batch width."""
        for short_len, bounded in ((63, 64), (64, 64), (65, 128)):
            with self.subTest(short_len=short_len):
                batch = _extend_batch([2000, 0], [49, short_len], [0, 1])
                self.backend._init_dsa_metadata(batch)
                _, _, gathers, scores = _observed_select(
                    self.backend,
                    batch,
                    self.backend.rows,
                    self.backend.score_width_step,
                    self.q_fp8[: 49 + short_len],
                    self.weights[: 49 + short_len],
                )
                self.assertEqual(gathers, [2112, bounded])
                self.assertEqual(set(scores), {2112, bounded})

    def test_long_prefix_short_extend_keeps_the_whole_causal_set(self):
        """Bounding may drop only columns no row could causally reach."""
        batch = _extend_batch([1900, 0], [149, 65], [0, 1])
        self.backend._init_dsa_metadata(batch)
        q = torch.cat([self.q_deep[:149], self.q_short])
        w = torch.cat([self.w_deep[:149], self.w_short])
        slots, valid, gathers, _ = _observed_select(
            self.backend,
            batch,
            self.backend.rows,
            self.backend.score_width_step,
            q,
            w,
        )
        self.assertEqual(gathers, [2112, 128])
        # The long request's rows reach every position up to their own length:
        # compare against the oracle reading of the full-width score matrix.
        keys, key_scales = K.gather_index_k(
            self.packed, self.table[0, :2112], index_head_dim=HEAD_DIM
        )
        scores = K.index_key_scores(q[:149], w[:149], keys, key_scales)
        context = self.backend.rows.context_lens[:149]
        self.assertEqual(
            [torch.unique(scores[r, : int(context[r])]).numel() for r in range(149)],
            [int(c) for c in context.tolist()],
            "fixture produced tied scores",
        )
        oracle = _causal_set_oracle(scores, context, TOPK)
        for row in range(149):
            got = {int(p) for p in slots[row][slots[row] >= 0].tolist()}
            self.assertEqual(
                got,
                {int(self.table[0, p]) for p in oracle[row]},
                f"row {row} lost a causal key to the bound",
            )
            self.assertEqual(int(valid[row]), min(int(context[row]), TOPK))

    def test_sparse_threshold_2048_stays_dense_and_2049_selects(self):
        dense_batch = _extend_batch([0, 0], [2048, 65], [0, 1])
        self.backend._init_dsa_metadata(dense_batch)
        self.assertFalse(self.backend.is_sparse)
        sparse_batch = _extend_batch([0, 0], [2049, 65], [0, 1])
        self.backend._init_dsa_metadata(sparse_batch)
        self.assertTrue(self.backend.is_sparse)
        deep = torch.cat([self.q_deep, self.q_short])
        deep_w = torch.cat([self.w_deep, self.w_short])
        slots, valid, gathers, _ = _observed_select(
            self.backend,
            sparse_batch,
            self.backend.rows,
            self.backend.score_width_step,
            deep,
            deep_w,
        )
        self.assertEqual(gathers, [2112, 128])
        # A 2049-deep row is one key past the threshold: exactly top-k survive,
        # and the short neighbour keeps its whole causal set.
        self.assertEqual(int(valid[2048]), TOPK)
        self.assertEqual(valid[2049:].tolist(), list(range(1, 66)))
        self.assertTrue((slots[2048] >= 0).all())


class TestSelectionPreserved(_SelectionFixture):
    """Bounded scoring must not move the selection the full width performed."""

    def setUp(self):
        super().setUp()
        for row in range(TABLE_ROWS):
            _write_keys(self.packed, row, n_keys=2049)
        self.q_fp8, self.weights = _indexer_queries(2114, seed=32)

    def _bounded_and_full(self, backend, batch, rows, width, q, w):
        """Same step, two readings: the host bound applied, then withheld."""
        bounded = backend._select_slots(self.layer, batch, q, w, rows, width)
        host = batch.seq_lens_cpu
        batch.seq_lens_cpu = None  # the bound is now provably unavailable
        backend._reset_slot_window()
        full = backend._select_slots(self.layer, batch, q, w, rows, width)
        batch.seq_lens_cpu = host
        return bounded, full

    def test_distinct_scores_select_the_exact_same_slots(self):
        batch = _extend_batch([2000, 0], [49, 65], [0, 1])
        self.backend._init_dsa_metadata(batch)
        # The fixture's scores must actually be distinct inside the causal set
        # of the deepest row, or this test proves nothing.
        keys, scales = K.gather_index_k(
            self.packed, self.table[0, :2049], index_head_dim=HEAD_DIM
        )
        row_scores = K.index_key_scores(
            self.q_fp8[48:49], self.weights[48:49], keys, scales
        )[0]
        self.assertEqual(
            torch.unique(row_scores[:2049]).numel(), 2049, "fixture tied scores"
        )
        (b_slots, b_valid), (f_slots, f_valid) = self._bounded_and_full(
            self.backend,
            batch,
            self.backend.rows,
            self.backend.score_width_step,
            self.q_fp8[:114],
            self.weights[:114],
        )
        self.assertTrue(torch.equal(b_slots, f_slots))
        self.assertTrue(torch.equal(b_valid, f_valid))

    def test_declined_fused_extend_scores_uses_the_cpu_control(self):
        # 2049/63 are sparse; the short gather includes its page tail at 63,
        # one column beyond its 63 causal keys.
        batch = _extend_batch([2048, 62], [1, 1], [1, 0])
        batch.forward_mode = ForwardMode.EXTEND
        backend = self.backend
        backend._init_dsa_metadata(batch)
        self.assertTrue(backend.is_sparse)
        width = backend.score_width_step
        self.assertEqual(width, 2112)
        q, w = self.q_fp8[:2], self.weights[:2]

        # Different local ladders make scale reuse visible.  The short row's
        # page-tail key is deliberately its highest finite score.
        payload = torch.full((width, HEAD_DIM), 1.0)
        key_fp8, _ = K.quantize_fp8_pow2(payload)
        positions = torch.arange(width, dtype=torch.float32)
        ladders = [1.0 + positions / 8192.0, 1.0 + positions / 4096.0]
        ladders[0][:63] = ladders[0][:63].flip(0)
        ladders[0][63] = 4.0
        self.assertFalse(torch.equal(ladders[0][:64], ladders[1][:64]))
        for row, scales in enumerate(ladders):
            K.store_index_k(
                self.packed,
                self.table[row, :width],
                key_fp8,
                scales,
                index_head_dim=HEAD_DIM,
            )

        (bounded_slots, bounded_valid), (full_slots, full_valid) = (
            self._bounded_and_full(backend, batch, backend.rows, width, q, w)
        )
        self.assertEqual(full_valid.tolist(), [TOPK, 63])
        self.assertTrue((full_slots[1, 63:] == -1).all())

        real_is_cuda = torch.Tensor.is_cuda
        real_fused_scores = B.lechonk.index_scores_from_dots

        def is_cuda(tensor):
            # Only the caller's query is eligible; dots and all other tensors
            # retain their real CPU device.
            return tensor is q or real_is_cuda.__get__(tensor)

        with (
            patch.object(backend, "_fused_extend_scores", True),
            patch.object(torch.Tensor, "is_cuda", new=property(is_cuda)),
            patch.object(
                B.lechonk, "index_scores_from_dots", wraps=real_fused_scores
            ) as fused_scores,
            patch.object(B, "causal_topk", wraps=B.causal_topk) as causal_topk,
            patch.object(
                B,
                "causal_topk_from_causal_scores",
                wraps=B.causal_topk_from_causal_scores,
            ) as causal_scores,
        ):
            slots, valid, gathers, scores = _observed_select(
                backend, batch, backend.rows, width, q, w
            )
            # Both real EXTEND groups attempt the helper; its CPU-dot decline
            # must take the same scoring and ranking path as the CPU control.
            self.assertEqual(fused_scores.call_count, 2)
            self.assertEqual(gathers, [2112, 64])
            self.assertEqual(scores, [2112, 64])
            self.assertTrue(torch.equal(slots, bounded_slots))
            self.assertTrue(torch.equal(slots, full_slots))
            self.assertTrue(torch.equal(valid, bounded_valid))
            self.assertTrue(torch.equal(valid, full_valid))
            self.assertEqual(valid.tolist(), [TOPK, 63])
            self.assertTrue((slots[1, :63] >= 0).all())
            self.assertTrue((slots[1, 63:] == -1).all())
            self.assertNotIn(int(self.table[0, 63]), slots[1].tolist())
            for row, req_row in ((0, 1), (1, 0)):
                own = slots[row][slots[row] >= 0]
                low = FIRST_SLOT + req_row * TABLE_WIDTH
                self.assertTrue(bool(((own >= low) & (own < low + TABLE_WIDTH)).all()))
            causal_scores.assert_not_called()
            self.assertEqual(causal_topk.call_count, 2)
            self.assertEqual(
                [call.args[0].shape[1] for call in causal_topk.call_args_list],
                [2112, 2112],
            )
            short_scores, short_context = causal_topk.call_args_list[1].args[:2]
            self.assertEqual(short_context.tolist(), [63])
            self.assertTrue(torch.isfinite(short_scores[0, :64]).all())
            self.assertTrue(bool(short_scores[0, 63] > short_scores[0, :63].max()))
            self.assertTrue(torch.isneginf(short_scores[0, 64:]).all())
            for call, (req_row, group_width, context) in zip(
                fused_scores.call_args_list,
                ((1, 2112, 2049), (0, 64, 63)),
            ):
                self.assertFalse(call.args[0].is_cuda)
                _, expected_scales = K.gather_index_k(
                    self.packed,
                    self.table[req_row, :group_width],
                    index_head_dim=HEAD_DIM,
                )
                self.assertTrue(torch.equal(call.args[2], expected_scales))
                self.assertEqual(call.args[3].tolist(), [context])
                self.assertEqual(call.args[4].shape, (1, 2112))

            # MIXED reuses the same inputs and bounds but is not ordinary EXTEND.
            fused_scores.reset_mock()
            batch.forward_mode = ForwardMode.MIXED
            backend._init_dsa_metadata(batch)
            mixed_slots, mixed_valid, mixed_gathers, mixed_scores = _observed_select(
                backend, batch, backend.rows, width, q, w
            )
            fused_scores.assert_not_called()
            causal_scores.assert_not_called()
            self.assertEqual(mixed_gathers, [2112, 64])
            self.assertEqual(mixed_scores, [2112, 64])
            self.assertTrue(torch.equal(mixed_slots, full_slots))
            self.assertTrue(torch.equal(mixed_valid, full_valid))

    def test_chunking_under_the_bound_selects_the_same_slots(self):
        """Per-group chunk sizes may move: rows are scored over their whole
        (bounded) window, so boundaries cannot change the answer."""
        batch = _extend_batch([2000, 0], [49, 65], [0, 1])
        self.backend._init_dsa_metadata(batch)
        rows = self.backend.rows
        width = self.backend.score_width_step
        q, w = self.q_fp8[:114], self.weights[:114]
        with patch.object(B, "score_row_chunk", lambda *a, **k: 1):
            one = self.backend._select_slots(self.layer, batch, q, w, rows, width)
        with patch.object(B, "score_row_chunk", lambda *a, **k: 500):
            allrows = self.backend._select_slots(self.layer, batch, q, w, rows, width)
        self.assertTrue(torch.equal(one[0], allrows[0]))
        self.assertTrue(torch.equal(one[1], allrows[1]))

    def test_exact_ties_at_the_real_topk_boundary_keep_the_same_slots(self):
        """Review reproduction: zero-query ties across the whole window, at the
        real top-2048 cutoff and on a tied short row. Tied index scores are not
        interchangeable K/V — the bound may not re-shuffle which physical slot
        wins a tied rank, and ranking at the baseline width (padded -inf) is
        what keeps it from doing so.
        """
        q_fp8 = torch.zeros(67, N_HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn)
        weights = torch.ones(67, N_HEADS)
        # Batch width: page_round(max(2100, 2433, 65)) = 2496. Request 0 narrows
        # to page_round(2100) = 2112 — the exact boundary the review saw (one
        # slot removed and one added without the padded ranking), request 1 is
        # the batch max, and the 65-token request narrows to 128.
        batch = _extend_batch([2099, 2432, 0], [1, 1, 65], [0, 1, 2])
        backend = self.backend
        backend._init_dsa_metadata(batch)
        (b_slots, b_valid), (f_slots, f_valid) = self._bounded_and_full(
            backend, batch, backend.rows, backend.score_width_step, q_fp8, weights
        )
        self.assertTrue(
            torch.equal(b_slots, f_slots),
            "exact ties moved physical slots across the top-2048 cutoff",
        )
        self.assertTrue(torch.equal(b_valid, f_valid))
        # Changing the batch order moves nothing either.
        swapped = _extend_batch([0, 2099, 2432], [65, 1, 1], [2, 0, 1])
        backend._init_dsa_metadata(swapped)
        (s_slots, s_valid), (_, _) = self._bounded_and_full(
            backend, swapped, backend.rows, backend.score_width_step, q_fp8, weights
        )
        # Flat row layout: first batch [A(1), B(1), short(65)], swapped
        # [short(65), A(1), B(1)] -- compare per request.
        self.assertTrue(torch.equal(s_valid[65:], f_valid[:2]))
        self.assertTrue(torch.equal(s_valid[:65], f_valid[2:]))
        self.assertTrue(
            torch.equal(s_slots[65:], f_slots[:2]),
            "tied selection drifted when the batch order changed",
        )
        self.assertTrue(torch.equal(s_slots[:65], f_slots[2:]))
        # Safety: each long row's kept slots belong to its own table row.
        for row, req in ((0, 0), (1, 1)):
            own = f_slots[row][f_slots[row] >= 0]
            low = FIRST_SLOT + req * TABLE_WIDTH
            self.assertTrue(bool(((own >= low) & (own < low + TABLE_WIDTH)).all()))
        # The demonstration of the previous failure: the SAME tied scores ranked
        # at the narrow width (what the first cut did) resolve differently from
        # the baseline width — the padded ranking is not a no-op convenience.
        narrow_long = K.causal_topk(
            torch.zeros(1, 2112), torch.tensor([2100], dtype=torch.int32), TOPK
        )
        baseline_long = K.causal_topk(
            torch.zeros(1, 2496), torch.tensor([2100], dtype=torch.int32), TOPK
        )
        self.assertNotEqual(
            narrow_long[0].tolist(),
            baseline_long[0].tolist(),
            "fixture lost its top-k tie sensitivity; the padded ranking proves nothing",
        )
        narrow_short = K.causal_topk(
            torch.zeros(1, 128), torch.tensor([65], dtype=torch.int32), TOPK
        )
        baseline_short = K.causal_topk(
            torch.zeros(1, 2496), torch.tensor([65], dtype=torch.int32), TOPK
        )
        self.assertNotEqual(
            narrow_short[0].tolist(),
            baseline_short[0].tolist(),
            "fixture lost its short-row tie sensitivity",
        )
        # And the padded ranking is by construction the baseline's own input:
        # -inf exactly where the baseline's causal mask already put -inf.
        padded = torch.nn.functional.pad(
            torch.zeros(1, 2112), (0, 384), value=-float("inf")
        )
        self.assertEqual(
            K.causal_topk(padded, torch.tensor([2100], dtype=torch.int32), TOPK)[
                0
            ].tolist(),
            baseline_long[0].tolist(),
        )


class TestConservativeWidths(_SelectionFixture):
    """Where the host bound cannot be trusted, the batch width must stand."""

    def setUp(self):
        super().setUp()
        for row in range(TABLE_ROWS):
            _write_keys(self.packed, row, n_keys=2049)
        self.q_fp8, self.weights = _indexer_queries(2114, seed=42)

    def test_absent_host_lengths_keep_the_full_width(self):
        batch = _extend_batch([2000, 0], [49, 65], [0, 1], host_lens=False)
        rows = B._Mistral5DsaRows(
            requests=torch.tensor([0] * 49 + [1] * 65, dtype=torch.int32),
            context_lens=torch.tensor(
                list(range(2001, 2050)) + list(range(1, 66)), dtype=torch.int32
            ),
            spans=[49, 65],
        )
        width = K.score_width(2049, INDEX_PAGE)
        _, valid, gathers, scores = _observed_select(
            self.backend,
            batch,
            rows,
            width,
            self.q_fp8[:114],
            self.weights[:114],
        )
        self.assertEqual(gathers, [width, width])
        self.assertEqual(set(scores), {width})
        self.assertEqual(valid[49:].tolist(), list(range(1, 66)))

    def test_stream_capture_keeps_the_full_width(self):
        """A captured plan is replayed with other lengths: the bound is baked
        too early to be allowed to shrink here."""
        batch = _extend_batch([2000, 0], [49, 65], [0, 1])
        self.backend._init_dsa_metadata(batch)
        with (
            patch.object(torch.cuda, "is_available", lambda: True),
            patch.object(torch.cuda, "is_current_stream_capturing", lambda: True),
        ):
            _, _, gathers, _ = _observed_select(
                self.backend,
                batch,
                self.backend.rows,
                self.backend.score_width_step,
                self.q_fp8[:114],
                self.weights[:114],
            )
        self.assertEqual(gathers, [2112, 2112])

    def test_decode_selection_is_unchanged(self):
        """The decode branch belongs to its own step plan and its own patch."""
        seq = torch.tensor([2049, 65], dtype=torch.int64)
        batch = SimpleNamespace(
            batch_size=2,
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
            seq_lens=seq,
            seq_lens_cpu=seq.clone(),
            extend_seq_lens=None,
            extend_seq_lens_cpu=None,
            extend_prefix_lens=None,
            positions=seq - 1,
            out_cache_loc=torch.tensor([FIRST_SLOT, FIRST_SLOT], dtype=torch.int64),
            forward_mode=_decode_fm(),
        )
        self.backend._init_dsa_metadata(batch)
        _, _, gathers, scores = _observed_select(
            self.backend,
            batch,
            self.backend.rows,
            self.backend.score_width_step,
            self.q_fp8[:2],
            self.weights[:2],
        )
        self.assertEqual(gathers, [2112, 2112])
        self.assertEqual(set(scores), {2112})


class TestHotPathHygiene(_SelectionFixture):
    def setUp(self):
        super().setUp()
        for row in range(TABLE_ROWS):
            _write_keys(self.packed, row, n_keys=2049)
        self.q_fp8, self.weights = _indexer_queries(2114, seed=52)

    def test_bounded_selection_never_syncs_the_device(self):
        batch = _extend_batch([2000, 0], [49, 65], [0, 1])
        self.backend._init_dsa_metadata(batch)

        def no_sync(*args, **kwargs):
            raise AssertionError("device-to-host conversion in the scoring loop")

        with patch.object(torch.Tensor, "item", no_sync):
            slots, valid = self.backend._select_slots(
                self.layer,
                batch,
                self.q_fp8[:114],
                self.weights[:114],
                self.backend.rows,
                self.backend.score_width_step,
            )
        self.assertEqual(slots.shape, (114, TOPK))
        self.assertEqual(valid.numel(), 114)


class TestDtypeIndependence(_SelectionFixture):
    def test_selection_is_independent_of_kv_storage_dtype(self):
        """Index mapping addresses slots; what the attention cache stores its
        values as cannot move a selection."""
        for row in range(TABLE_ROWS):
            _write_keys(self.packed, row, n_keys=2049)
        q_fp8, weights = _indexer_queries(2114, seed=62)
        batch = _extend_batch([2000, 0], [49, 65], [0, 1])
        self.backend._init_dsa_metadata(batch)
        bf16 = self.backend._select_slots(
            self.layer,
            batch,
            q_fp8[:114],
            weights[:114],
            self.backend.rows,
            self.backend.score_width_step,
        )
        other_pool = _pool(dtype=torch.float32)
        other_packed = other_pool.get_index_k_packed_buffer(DSA_LAYER)
        other_packed.copy_(self.packed)  # identical index cache, different KV dtype
        other = _backend(other_pool, _TABLE)
        other._init_dsa_metadata(batch)
        fp32 = other._select_slots(
            self.layer,
            batch,
            q_fp8[:114],
            weights[:114],
            other.rows,
            other.score_width_step,
        )
        self.assertTrue(torch.equal(bf16[0], fp32[0]))
        self.assertTrue(torch.equal(bf16[1], fp32[1]))


@unittest.skipUnless(
    torch.cuda.is_available(),
    "SM120 reproducible check: run this file on the target box; CPU CI skips it",
)
class TestOnDevice(_SelectionFixture):
    """The same bound/equality contract with the tensors on the GPU.

    The Triton attention stage is out of scope here (the existing suites cover
    it); this pins that the selection itself — the only thing the bound moves —
    agrees with the full-width scoring on device as well as on the CPU oracle,
    with the bound actually in effect (the spies check the narrowed gather and
    score GEMM widths) and BOTH groups carrying distinct, nonzero scores so no
    row leans on tie resolution.
    """

    def test_bounded_matches_full_width_on_device(self):
        device = "cuda"
        pool = _pool(device=device)
        packed = pool.get_index_k_packed_buffer(DSA_LAYER)
        table = _table(device=device)
        backend = _backend(pool, table, device=device)
        payload = torch.full((2049, HEAD_DIM), 1.0)
        q_fp8, _ = K.quantize_fp8_pow2(payload)
        scales = 1.0 + torch.arange(2049, dtype=torch.float32) / 8192.0
        for req_row in (0, 1):  # both requests get real, distinct-scoring keys
            K.store_index_k(
                packed,
                table[req_row, :2049],
                q_fp8.to(device),
                scales.to(device),
                index_head_dim=HEAD_DIM,
            )
        gen = torch.Generator().manual_seed(9)
        q = 0.25 + torch.rand(114, N_HEADS, HEAD_DIM, generator=gen)
        q_fp8, q_scale = K.quantize_fp8_pow2(q.reshape(-1, HEAD_DIM))
        weights = (torch.rand(114, N_HEADS, generator=gen) + 0.25) * q_scale.view(
            114, N_HEADS
        )
        q_fp8, weights = q_fp8.to(device), weights.to(device)
        batch = _extend_batch([2000, 0], [49, 65], [0, 1], device=device)
        backend._init_dsa_metadata(batch)
        b_slots, b_valid, b_gather, b_score = _observed_select(
            backend,
            batch,
            backend.rows,
            backend.score_width_step,
            q_fp8.view(114, N_HEADS, HEAD_DIM),
            weights,
        )
        self.assertEqual(b_gather, [2112, 128])
        self.assertEqual(set(b_score), {2112, 128})
        batch.seq_lens_cpu = None
        backend._reset_slot_window()
        f_slots, f_valid, f_gather, _ = _observed_select(
            backend,
            batch,
            backend.rows,
            backend.score_width_step,
            q_fp8.view(114, N_HEADS, HEAD_DIM),
            weights,
        )
        self.assertEqual(f_gather, [2112, 2112])
        self.assertTrue(
            torch.equal(b_slots.cpu(), f_slots.cpu()),
            "device selection moved because of the width bound",
        )
        self.assertTrue(torch.equal(b_valid.cpu(), f_valid.cpu()))


if __name__ == "__main__":
    unittest.main()
