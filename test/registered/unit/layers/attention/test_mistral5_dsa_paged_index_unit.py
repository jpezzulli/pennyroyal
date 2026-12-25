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
"""The captured-decode index selection of Mistral 5 DSA on SM120 ("LeChonk").

CPU-only on purpose: what a recorded decode graph has to get right is not the
attention kernel's arithmetic but the *reach* of the scoring -- how many index
keys a step reads, whose keys they are, which of them survive the causal top-k,
and how they map to physical slots -- and all of that is a property of plain
torch over the paged cache layout. The Triton twin is checked against the torch
mirror below on the GPU box (``TestPagedKernelOnDevice``, which is also the only
place a graph can be recorded), and so is the manual single-GPU replay regression
``test/manual/attention/test_mistral5_dsa_decode_replay.py``.

Nano's shape throughout: a 4 x 128 learned FP8 indexer, top-2048, a 64-token
index-cache page, and a 1,048,576-token configured context -- the width a capture
plan must not price out of a request that holds one token.
"""

import gc
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention import mistral5_dsa_backend as B
from sglang.srt.layers.attention import mistral5_dsa_kernels as K
from sglang.srt.layers.attention import mistral5_lechonk_index as L
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.attention.mistral5_dsa_kernels import causal_topk
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    MISTRAL5_DSA_INDEX_PAGE as INDEX_PAGE,
)
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    Mistral5DsaTokenToKVPool,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SOURCE = Path(__file__).resolve().parents[5] / "python" / "sglang" / "srt"
TOPK = 2048
HEAD_DIM = 128  # the indexer's key width (the MQA head_dim is 256; unused here)
N_HEADS = 4
KV_HEAD_DIM = 8
CONTEXT_LEN = 1 << 20  # the release's configured context
TABLE_ROWS = 4
FIRST_SLOT = INDEX_PAGE  # slots [0, page) are the pool's reserved padding page
SENTINEL = -12345.0  # a score no crafted or quantized key can produce
# The crafted scores tie exactly OCTAVES * ODD_STEPS apart, so a table row of
# fewer tokens than that cannot hold a tie and the top-k cut is the data's.
OCTAVES, ODD_STEPS = 14, 1016

_PARALLEL = None


def setUpModule():
    """Pin the attention-TP geometry production reads live (this fixture has no
    process groups) for this module only, and hand it back afterwards."""
    global _PARALLEL
    _PARALLEL = patch.object(
        B,
        "get_parallel",
        new=lambda: SimpleNamespace(attn_tp_size=1, attn_tp_rank=0),
    )
    _PARALLEL.start()


def tearDownModule():
    _PARALLEL.stop()


# ----------------------------------------------------------------- fixtures


def _text_config():
    return SimpleNamespace(
        model_type="mistral5_text",
        hidden_size=1024,
        head_dim=256,
        num_attention_heads=16,
        num_key_value_heads=1,
        index_n_heads=N_HEADS,
        index_head_dim=HEAD_DIM,
        index_topk=TOPK,
        indexer_norm_eps=1e-6,
    )


def _table(pages, rows=TABLE_ROWS, stride=37, dtype=torch.int32):
    """Request ``r``'s logical page ``p`` lands on physical page ``p * stride % pages``.

    Whole index pages, shuffled inside the row's own run: that is what the pool
    does, and what a radix hit or a retraction restore does again mid-life, so a
    stale (row, column) read cannot land on the page the live mapping points at.
    ``stride=1`` leaves the pages in order, which is what the megabyte-wide
    fixture does so it can craft only the pages its live prefixes land on.
    ``dtype`` is int32 because that is what ``ReqToTokenPool`` allocates
    (``mem_cache/memory_pool.py``); the kernel loads it either way, and the int64
    case is exercised by the CUDA class.
    """
    order = (torch.arange(pages, dtype=torch.long) * stride) % pages
    row_ids = torch.arange(rows, dtype=torch.long)
    physical = FIRST_SLOT // INDEX_PAGE + row_ids[:, None] * pages + order[None, :]
    inside = torch.arange(INDEX_PAGE, dtype=torch.long)
    return (
        (physical[:, :, None] * INDEX_PAGE + inside)
        .reshape(rows, pages * INDEX_PAGE)
        .to(dtype)
    )


def _craft(ordinates):
    """Key bytes whose score under ``_index_inputs`` is exactly ``(1+2a) * 2**j``.

    ``a = (o // OCTAVES) % ODD_STEPS`` and ``j = o % OCTAVES``: one odd FP8 code
    followed by even filler codes, so the dot with an all-ones query head is the
    exact sum of the codes -- an odd integer below 2**24, so exact in FP32 in any
    summation order, which is what lets a torch einsum and a Triton tree
    reduction be compared bit for bit -- and a UE8M0 scale of an exact power of
    two. Two ordinals tie exactly ``OCTAVES * ODD_STEPS`` apart.
    """
    o = torch.as_tensor(ordinates, dtype=torch.long).reshape(-1)
    odd = 1 + 2 * ((o // OCTAVES) % ODD_STEPS)
    filler = torch.arange(0, HEAD_DIM - 1, dtype=torch.long)
    take = (odd[:, None] - 1 - 16 * filler).clamp(0, 16)
    values = torch.zeros(o.shape[0], HEAD_DIM, dtype=torch.float32)
    values[:, 0] = 1
    values[:, 1:] = take.to(torch.float32)
    if not torch.equal(values.to(torch.int32).sum(-1).to(torch.long), odd):
        raise AssertionError("crafted key did not fit 128 FP8 codes")
    scales = torch.pow(torch.tensor(2.0), (o % OCTAVES).to(torch.float32))
    return values.to(torch.float8_e4m3fn).view(torch.uint8), scales


def _index_inputs(rows, heads=N_HEADS):
    """Indexer outputs: one all-ones FP8 query head with weight 1, the rest zero."""
    q = torch.zeros(rows, heads, HEAD_DIM, dtype=torch.float8_e4m3fn)
    q[:, 0, :] = 1.0
    w = torch.zeros(rows, heads, dtype=torch.float32)
    w[:, 0] = 1.0
    return q, w


def _mode(decode=True, extend=False):
    return SimpleNamespace(
        is_target_verify=lambda: False,
        is_extend=lambda: extend,
        is_decode=lambda: decode,
    )


def _decode_batch(table, req_rows, seq_lens, device=None):
    """A decode batch on the int64 buffers ``fill_from`` updates in place."""
    move = (lambda t: t.to(device)) if device is not None else (lambda t: t)
    seq = torch.tensor(list(seq_lens), dtype=torch.int64)
    rows = torch.tensor(list(req_rows), dtype=torch.int64)
    tail = (seq - 1).clamp(min=0)
    return SimpleNamespace(
        batch_size=len(seq_lens),
        req_pool_indices=move(rows),
        seq_lens=move(seq),
        seq_lens_cpu=seq.clone(),
        extend_seq_lens=None,
        extend_seq_lens_cpu=None,
        extend_prefix_lens=None,
        positions=move(tail.clone()),
        out_cache_loc=move(table[rows, tail]),
        forward_mode=_mode(),
    )


def _extend_batch(table, prefixes, spans, device=None):
    move = (lambda t: t.to(device)) if device is not None else (lambda t: t)
    positions, locs, seq = [], [], []
    for row, (prefix, span) in enumerate(zip(prefixes, spans)):
        positions.extend(range(prefix, prefix + span))
        locs.extend(table[row, prefix : prefix + span].tolist())
        seq.append(prefix + span)
    return SimpleNamespace(
        batch_size=len(prefixes),
        req_pool_indices=move(torch.arange(len(prefixes), dtype=torch.int64)),
        seq_lens=move(torch.tensor(seq, dtype=torch.int32)),
        seq_lens_cpu=torch.tensor(seq, dtype=torch.int32),
        extend_seq_lens=move(torch.tensor(spans, dtype=torch.int32)),
        extend_seq_lens_cpu=list(spans),
        extend_prefix_lens=move(torch.tensor(prefixes, dtype=torch.int32)),
        positions=move(torch.tensor(positions, dtype=torch.int64)),
        out_cache_loc=move(torch.tensor(locs, dtype=torch.int64)),
        forward_mode=_mode(decode=False, extend=True),
    )


class _FakeDense:
    """The resolved dense backend. A DSA decode that reached it failed."""

    needs_cpu_seq_lens = False
    supports_ragged_verify_graph = False

    def __init__(self, pool=None):
        self.token_to_kv_pool = pool
        self.req_to_token_pool = None
        self.out_graph_prep_calls = 0

    def init_forward_metadata(self, forward_batch):
        pass

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        self.out_graph_prep_calls += 1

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

    def _refuse(self, mode):
        raise AssertionError(f"DSA decode delegated {mode} to the dense backend")

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self._refuse("extend")

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self._refuse("decode")


class _Fixture:
    """Pool, request table and DSA backend over a 1M-token context.

    ``pool_pages`` is deliberately settable below the table's own extent: the
    width a captured step may score is the *cache*, not the context the model was
    configured with, and that clamp is what the checks below read off.
    """

    def __init__(
        self,
        pages=64,
        pool_pages=None,
        device="cpu",
        table=None,
        craft_pages=None,
        table_dtype=torch.int32,
    ):
        self.table = (_table(pages, dtype=table_dtype) if table is None else table).to(
            device
        )
        if pool_pages is None:
            # The allocator's reserved page, then one run of ``pages`` physical
            # pages per row of the table.
            pool_pages = FIRST_SLOT // INDEX_PAGE + self.table.shape[0] * pages
        self.pool_pages = pool_pages
        pool = Mistral5DsaTokenToKVPool(
            size=self.pool_pages * INDEX_PAGE - INDEX_PAGE,
            dtype=torch.bfloat16,
            page_size=INDEX_PAGE,
            head_num=1,
            head_dim=KV_HEAD_DIM,
            full_attention_layer_ids=[1],
            device=device,
            mamba_pool=None,
            mistral5_index_head_dim=HEAD_DIM,
        )
        self.pool = pool
        self.packed = pool.get_index_k_packed_buffer(1)
        self.cache_slots = self.packed.shape[0] * INDEX_PAGE
        text = _text_config()
        self.runner = SimpleNamespace(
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
            req_to_token_pool=SimpleNamespace(req_to_token=self.table),
            prefill_attention_backend_str="flashinfer",
            decode_attention_backend_str="flashinfer",
        )
        self.backend = B.Mistral5DsaAttnBackend(self.runner, _FakeDense())
        self.layer = SimpleNamespace(
            layer_id=1,
            tp_q_head_num=16,
            tp_k_head_num=1,
            head_dim=256,
            scaling=256**-0.5,
        )
        # A distinct crafted key in every slot the cache can hold, so a read of a
        # live token is unambiguously that token's and an out-of-cache slot (which
        # a wider table hands back as an empty key) scores zero. ``craft_pages``
        # stops early for the megabyte-wide fixture, where only the live prefixes
        # are ever scored and the rest of the cache can stay the zeros it was born
        # with (an empty key, which is itself a case worth having).
        slots = torch.arange(
            FIRST_SLOT,
            FIRST_SLOT
            + (
                self.cache_slots - FIRST_SLOT
                if craft_pages is None
                else craft_pages * INDEX_PAGE
            ),
            dtype=torch.long,
        )
        q_fp8, scale = _craft(slots - FIRST_SLOT)
        # The scatter's index *locations* may be host-side (``scratch_addressing``
        # moves them to the pool's device); the key bytes and scales being scattered
        # must already live where the pool does, or a CUDA pool is written from host
        # values and the fixture is not testing what the box runs.
        K.store_index_k(
            self.packed,
            slots.to(device),
            q_fp8.view(torch.float8_e4m3fn).to(device),
            scale.to(device),
            index_head_dim=HEAD_DIM,
        )

    # -- the two paths, on one batch ---------------------------------------

    def capture(self, fb):
        """Plan ``fb`` the way the decode graph runner does at capture.

        ``fb`` has to be the batch the runner keeps -- its ``seq_lens`` and
        ``req_pool_indices`` are the buffers ``fill_from`` updates in place, and
        the plan records those tensors rather than a copy, which is the point.
        """
        self.backend.init_forward_metadata_out_graph(fb, in_capture=True)
        self.backend.init_forward_metadata_in_graph(fb)
        return self.backend.rows, self.backend.score_width_step

    def replay(self, fb, captured, q, w):
        """The recorded selection, run after a replan threw the plan away.

        On the box the replay itself runs no Python; this re-executes what was
        recorded against buffers that have since been updated in place, which is
        the same thing the recorded kernels see.
        """
        rows, width = captured
        self.backend.init_forward_metadata_out_graph(fb)  # the replay-prep replan
        self.backend.rows, self.backend.score_width_step = rows, width
        self.backend._paged_decode_step = True
        self.backend.init_forward_metadata_in_graph(fb)
        return self.backend._select_slots(self.layer, fb, q, w, rows, width)

    def eager(self, fb, q, w):
        """The same step off graph: the live-length plan and the grouped path."""
        self.backend.init_forward_metadata(fb)
        return self.backend._select_slots(
            self.layer,
            fb,
            q,
            w,
            self.backend.rows,
            self.backend.score_width_step,
        )


# ------------------------------------------------------------- shared checks


def _kept(slots, valid):
    """The slots each row actually contributes, and the -1 padding after them."""
    out = []
    for row in range(slots.shape[0]):
        count = int(valid[row])
        out.append(set(int(s) for s in slots[row, :count].tolist()))
        assert bool((slots[row, count:] == -1).all()), "-1 padding moved"
    return out


class TestCapturedPlan(unittest.TestCase):
    """Which step goes paged, and how far that step is allowed to reach."""

    def setUp(self):
        self.fx = _Fixture(pages=64)

    def test_only_captured_decode_goes_paged(self):
        backend = self.fx.backend
        backend.init_forward_metadata_out_graph(
            _decode_batch(self.fx.table, [0, 1], [1, 1]), in_capture=True
        )
        self.assertTrue(backend._paged_decode_step)
        # A decode step outside a graph knows its live lengths: grouped path.
        backend.init_forward_metadata(
            _decode_batch(self.fx.table, [0, 1], [TOPK + 1, 65])
        )
        self.assertFalse(backend._paged_decode_step)
        # So does a captured EXTEND batch: the prefill runner passes the same
        # in_capture flag, and there the live-length plan is both available and
        # the smaller bound.
        backend.init_forward_metadata_out_graph(
            _extend_batch(self.fx.table, [TOPK], [5]), in_capture=True
        )
        self.assertFalse(backend._paged_decode_step)
        # And so does replay preparation -- the in-graph work is already recorded.
        backend.init_forward_metadata_out_graph(
            _decode_batch(self.fx.table, [0, 1], [TOPK + 1, 65])
        )
        self.assertFalse(backend._paged_decode_step)

    def test_capture_allocates_the_scratch_before_the_capture(self):
        backend = self.fx.backend
        self.assertIsNone(backend._index_scratch)
        backend.init_forward_metadata_out_graph(
            _decode_batch(self.fx.table, [0, 1], [1, 1]), in_capture=True
        )
        scratch = backend._index_scratch
        self.assertIsNotNone(scratch)
        self.assertEqual(scratch.shape, (2, backend._paged_score_width()))
        self.assertEqual(scratch.dtype, torch.float32)
        # The width is the cache's, not the megabyte of context the model has.
        self.assertLess(scratch.shape[1], CONTEXT_LEN)

    def test_reaching_further_than_the_cache_could_score_nothing(self):
        """A table wider than the index cache: the tail holds no key to read."""
        wide = _Fixture(pages=1024, pool_pages=FIRST_SLOT // INDEX_PAGE + 4 * 64)
        self.assertEqual(wide.table.shape[1], 1024 * INDEX_PAGE)
        self.assertEqual(wide.backend._paged_score_width(), wide.cache_slots)
        self.assertLess(wide.cache_slots, wide.table.shape[1])
        # A table the cache covers: the request row itself is the bound.
        self.assertEqual(self.fx.backend._paged_score_width(), self.fx.table.shape[1])

    def test_the_scratch_outlives_the_graph_captured_against_it(self):
        backend = self.fx.backend
        first = backend._index_score_scratch(2, 4096)
        self.assertEqual(first.shape, (2, 4096))
        again = backend._index_score_scratch(2, 4096)
        self.assertEqual(first.data_ptr(), again.data_ptr())  # reused, not reallocated
        grown = backend._index_score_scratch(4, 4096)
        self.assertEqual(grown.shape, (4, 4096))
        pointers = [t.data_ptr() for t in backend._index_scratch_blocks]
        self.assertIn(first.data_ptr(), pointers)  # a graph still writes into it
        self.assertIn(grown.data_ptr(), pointers)
        self.assertNotEqual(first.data_ptr(), grown.data_ptr())


class TestPagedSelectionMatchesTheBase(unittest.TestCase):
    """Old path and new path over one step: the same keys, slots and counts."""

    def setUp(self):
        self.fx = _Fixture(pages=64)  # 4096 tokens per request row, no ties in a row
        self.q, self.w = _index_inputs(4)

    def _both(self, seq_lens, req_rows):
        fb = _decode_batch(self.fx.table, req_rows, seq_lens)
        rows = len(seq_lens)
        captured = self.fx.capture(fb)
        paged = self.fx.replay(fb, captured, self.q[:rows], self.w[:rows])
        eager = self.fx.eager(fb, self.q[:rows], self.w[:rows])
        return paged, eager

    def test_mixed_lengths_reproduce_the_grouped_selection(self):
        """One long row and short ones, across the 64-token page and top-2048 bounds."""
        cases = [
            ([TOPK + 1, 65, 64, 1], [0, 1, 2, 3]),  # the boundaries themselves
            ([TOPK, TOPK - 1, 2, 1], [3, 2, 1, 0]),  # and the same, re-numbered
            ([TOPK + 1] * 4, [1, 0, 3, 2]),  # every row past the threshold
            ([1, 1, 1, 1], [0, 1, 2, 3]),  # every row still the capture dummy
            ([4096, 4095, 64, 0], [0, 1, 2, 3]),  # a whole row, and an empty one
        ]
        for lens, rows in cases:
            with self.subTest(lens=lens, rows=rows):
                (slots, valid), (base_slots, base_valid) = self._both(lens, rows)
                self.assertTrue(torch.equal(valid, base_valid))
                self.assertEqual(valid.tolist(), [min(x, TOPK) for x in lens])
                # Same scores -> same ranking, order included. Below top-k both
                # paths keep the whole causal set; above it the crafted scores are
                # strictly ordered, so nothing is left to a tie-break.
                self.assertTrue(torch.equal(slots, base_slots))
                for row, request in enumerate(rows):
                    owned = set(self.fx.table[request].tolist())
                    kept = _kept(slots, valid)[row]
                    self.assertTrue(kept <= owned, f"row {row} read another request")
                    if lens[row]:
                        self.assertTrue(kept, "a live row that selected nothing")

    def test_below_topk_the_selection_is_the_causal_set_itself(self):
        (slots, valid), _ = self._both([TOPK + 1, 65, 64, 1], [0, 1, 2, 3])
        for row, length in enumerate((TOPK + 1, 65, 64, 1)):
            kept = _kept(slots, valid)[row]
            self.assertEqual(len(kept), int(valid[row]))
            causal = set(self.fx.table[row, :length].tolist())
            if length <= TOPK:
                self.assertEqual(kept, causal)  # exact: every causal key survives
            else:
                self.assertEqual(len(causal - kept), 1)  # and shed exactly one
                scores = [
                    (1 + 2 * ((o // OCTAVES) % ODD_STEPS)) * 2 ** (o % OCTAVES)
                    for o in range(length)
                ]
                dropped = causal - kept
                self.assertEqual(
                    dropped,
                    {int(self.fx.table[row, scores.index(min(scores))])},
                    "the shed key was not the causal set's weakest",
                )

    def test_a_replayed_step_follows_the_buffers_not_the_plan(self):
        """One recorded plan; the buffers it reads are updated underneath it."""
        fb = _decode_batch(self.fx.table, [0, 1], [TOPK + 1, 65])
        captured = self.fx.capture(fb)
        for lens, rows in (
            ([1, TOPK + 1], [2, 3]),  # shrunk and grown, requests re-numbered
            ([65, TOPK + 1], [3, 2]),  # swapped
            ([0, 1], [0, 0]),  # an empty row and a padded one
            ([4096, 4094], [1, 0]),  # longer than capture ever saw
            ([65, 65], [0, 1]),  # and back
        ):
            with self.subTest(lens=lens, rows=rows):
                fb.seq_lens.copy_(torch.tensor(lens, dtype=torch.int64))
                fb.seq_lens_cpu.copy_(fb.seq_lens)
                fb.req_pool_indices.copy_(torch.tensor(rows, dtype=torch.int64))
                slots, valid = self.fx.replay(fb, captured, self.q[:2], self.w[:2])
                base_slots, base_valid = self.fx.eager(fb, self.q[:2], self.w[:2])
                self.assertTrue(torch.equal(valid, base_valid))
                self.assertTrue(torch.equal(slots, base_slots))

    def test_uniform_target_verify_replay_reads_each_live_chain(self):
        """A captured W4 verify step follows all three live replay buffers."""
        width = 4
        fb = _decode_batch(self.fx.table, [0, 2], [65, 70])
        fb.positions = torch.tensor([65, 66, 67, 68, 70, 71, 72, 73], dtype=torch.int64)
        fb.out_cache_loc = self.fx.table[
            torch.tensor([0, 0, 0, 0, 2, 2, 2, 2]), fb.positions
        ].to(torch.int64)
        fb.forward_mode = ForwardMode.TARGET_VERIFY
        fb.spec_info = SimpleNamespace(
            draft_token_num=width,
            topk=1,
            ragged_verify_layout=None,
            tree_topk=1,
        )
        q, w = _index_inputs(2 * width)
        captured = self.fx.capture(fb)
        self.assertTrue(self.fx.backend._paged_decode_step)

        # Replay shrinks both committed prefixes and reverses nonconsecutive
        # request rows in place. The second chain crosses the 64-token page;
        # every later proposal and stale suffix key remains populated.
        fb.positions.copy_(
            torch.tensor([60, 61, 62, 63, 62, 63, 64, 65], dtype=torch.int64)
        )
        fb.seq_lens.copy_(torch.tensor([60, 62], dtype=torch.int64))
        fb.seq_lens_cpu.copy_(fb.seq_lens)
        fb.req_pool_indices.copy_(torch.tensor([2, 0], dtype=torch.int64))
        fb.out_cache_loc.copy_(
            self.fx.table[torch.tensor([2, 2, 2, 2, 0, 0, 0, 0]), fb.positions].to(
                torch.int64
            )
        )

        expected_valid = [61, 62, 63, 64, 63, 64, 65, 66]
        expected = [
            {int(slot) for slot in self.fx.table[request, :bound]}
            for request, prefix in ((2, 60), (0, 62))
            for bound in range(prefix + 1, prefix + width + 1)
        ]
        for path in ("replay", "eager"):
            with self.subTest(path=path):
                if path == "replay":
                    slots, valid = self.fx.replay(fb, captured, q, w)
                else:
                    slots, valid = self.fx.eager(fb, q, w)
                self.assertEqual(valid.tolist(), expected_valid)
                # Each row includes its current token and excludes every later
                # proposal, however populated, plus the other request's slots.
                self.assertEqual(_kept(slots, valid), expected)

    def test_irregular_ngram_verify_is_refused_before_planning(self):
        """A uniform row product does not make NGRAM's sibling tree a chain."""
        prefixes = [65, 70]
        width, requests = 3, len(prefixes)
        fb = _decode_batch(self.fx.table, [0, 2], prefixes)
        fb.positions = torch.tensor(
            [[p, p + 1, p + 1] for p in prefixes], dtype=torch.int64
        ).reshape(-1)
        # Siblings share logical positions, but physical outputs use p, p+1, p+2.
        output_positions = torch.tensor(
            [[p, p + 1, p + 2] for p in prefixes], dtype=torch.int64
        ).reshape(-1)
        fb.out_cache_loc = self.fx.table[
            torch.tensor([0, 0, 0, 2, 2, 2]), output_positions
        ].to(torch.int64)
        fb.forward_mode = ForwardMode.TARGET_VERIFY

        # Root -> {1, 2}; NgramVerifyInput supplies tree_topk=-1 itself.
        tree_mask = torch.tensor([[1, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=torch.bool)
        fb.spec_info = NgramVerifyInput(
            custom_mask=tree_mask.repeat(requests, 1, 1).reshape(-1),
            positions=fb.positions,
            retrieve_index=torch.arange(requests * width, dtype=torch.int64).reshape(
                requests, width
            ),
            retrieve_next_token=torch.tensor([[1, -1, -1]] * requests),
            retrieve_next_sibling=torch.tensor([[-1, 2, -1]] * requests),
            draft_token_num=width,
        )

        backend = self.fx.backend
        dense = backend._dense_backend
        with patch.object(dense, "init_forward_metadata") as eager_prep:
            with self.assertRaisesRegex(
                NotImplementedError, "fixed chain drafts only.*tree_topk=-1"
            ):
                backend.init_forward_metadata(fb)
            eager_prep.assert_not_called()
        with self.assertRaisesRegex(
            NotImplementedError, "fixed chain drafts only.*tree_topk=-1"
        ):
            backend.init_forward_metadata_out_graph(fb, in_capture=True)
        self.assertIsNone(backend.rows)
        self.assertIsNone(backend._index_scratch)
        self.assertEqual(backend._dense_backend.out_graph_prep_calls, 0)

    def test_native_w4_replay_clears_stale_score_tails(self):
        """The native W4 fast path reuses scores without admitting stale tails."""
        backend = self.fx.backend
        width = 4
        num_rows = 2 * width
        fb = _decode_batch(self.fx.table, [0, 1], [TOPK + 3, 5])
        fb.positions = torch.empty(num_rows, dtype=torch.int64)
        fb.out_cache_loc = torch.empty(num_rows, dtype=torch.int64)
        fb.forward_mode = ForwardMode.TARGET_VERIFY
        fb.spec_info = SimpleNamespace(
            draft_token_num=width, topk=1, ragged_verify_layout=None
        )
        q, w = _index_inputs(num_rows)
        nonzero_w = w[width - 1].clone()
        w.zero_()  # all but one query tie at zero, including across top-k
        w[width - 1] = nonzero_w

        def set_live(committed, requests):
            fb.seq_lens.copy_(torch.tensor(committed, dtype=torch.int64))
            fb.seq_lens_cpu.copy_(fb.seq_lens)
            fb.req_pool_indices.copy_(torch.tensor(requests, dtype=torch.int64))
            positions = torch.cat(
                [torch.arange(n, n + width, dtype=torch.int64) for n in committed]
            )
            fb.positions.copy_(positions)
            query_requests = torch.repeat_interleave(fb.req_pool_indices, width)
            fb.out_cache_loc.copy_(
                self.fx.table[query_requests, positions].to(torch.int64)
            )
            return positions + 1

        set_live([TOPK + 3, 5], [0, 1])
        spec = SimpleNamespace(speculative_draft_model_revision=None)
        model = SimpleNamespace(revision=None)
        with (
            patch.object(backend, "_dense_verify_prep_is_dead", True),
            patch.object(B, "get_spec", return_value=spec),
            patch.object(B, "get_model", return_value=model),
        ):
            captured = self.fx.capture(fb)
            captured_rows, recorded_width = captured
            self.assertTrue(backend._paged_decode_step)
            # _select_slots_paged clamps the recorded width to the actual table.
            captured_width = min(recorded_width, backend._paged_score_width())
            scratch = backend._index_scratch
            self.assertEqual(scratch.shape, (num_rows, captured_width))
            for target, draft, committed, requests in (
                (None, None, [TOPK + 3, 5], [0, 1]),
                (None, None, [TOPK - 1, 1], [2, 0]),
                ("rev", "rev", [TOPK - 1, 0], [1, 2]),
                ("target", "draft", [TOPK - 1, 1], [3, 1]),
            ):
                spec.speculative_draft_model_revision = draft
                model.revision = target
                bounds = set_live(committed, requests)
                stale = 12345.0
                scratch.fill_(stale)
                reference_scores = torch.full(
                    (num_rows, captured_width), stale, dtype=torch.float32
                )
                reference_scores.masked_fill_(
                    torch.arange(captured_width)[None, :] < bounds[:, None], 0.0
                )
                bound = int(bounds[width - 1])
                ordinals = (
                    self.fx.table[requests[0], :bound].to(torch.long) - FIRST_SLOT
                )
                # The nonzero query's expected scores come from the supplied
                # request's physical slots, not from the scorer's key inputs.
                reference_scores[width - 1, :bound] = (
                    1 + 2 * ((ordinals // OCTAVES) % ODD_STEPS)
                ).to(torch.float32) * torch.pow(
                    torch.tensor(2.0), (ordinals % OCTAVES).to(torch.float32)
                )
                slots, valid = self.fx.replay(fb, captured, q, w)
                scores = scratch[:num_rows, :captured_width]
                self.assertEqual(bounds.tolist(), captured_rows.context_lens.tolist())
                # Rank independently reconstructed scores at the recorded width,
                # with the original mask, rather than an eager-width path or a set.
                reference_positions = causal_topk(reference_scores, bounds, TOPK)
                table_rows = torch.repeat_interleave(
                    torch.tensor(requests, dtype=torch.long), width
                )
                reference_slots = L.live_slots_for_positions(
                    self.fx.table, table_rows, reference_positions
                )
                reference_valid = bounds.clamp(max=TOPK).to(torch.int32)
                self.assertTrue(torch.equal(slots, reference_slots))
                self.assertTrue(torch.equal(valid, reference_valid))
                equal_revisions = target == draft
                for row, bound in enumerate(bounds.tolist()):
                    live = min(bound, captured_width)
                    self.assertTrue(
                        torch.equal(scores[row, :live], reference_scores[row, :live])
                    )
                    if equal_revisions:
                        self.assertTrue(
                            bool((scores[row, live:] == -float("inf")).all())
                        )
                    else:
                        self.assertTrue(bool((scores[row, live:] == stale).all()))
                    self.assertTrue(bool((slots[row, int(valid[row]) :] == -1).all()))

    def test_out_of_graph_verify_skip_refuses_stale_dense_plan(self):
        backend = self.fx.backend
        dense = backend._dense_backend
        backend._dense_verify_prep_is_dead = True
        width = 4
        fb = _decode_batch(self.fx.table, [0, 2], [65, 70])
        fb.positions = torch.tensor([65, 66, 67, 68, 70, 71, 72, 73], dtype=torch.int64)
        fb.out_cache_loc = self.fx.table[
            torch.tensor([0, 0, 0, 0, 2, 2, 2, 2]), fb.positions
        ].to(torch.int64)
        fb.forward_mode = ForwardMode.TARGET_VERIFY
        fb.spec_info = SimpleNamespace(
            draft_token_num=width, topk=1, ragged_verify_layout=None
        )

        backend.init_forward_metadata_out_graph(fb)

        self.assertEqual(dense.out_graph_prep_calls, 0)
        self.assertTrue(backend._dense_prep_skipped)
        self.assertTrue(backend._verify_plan)
        self.assertEqual(backend.rows.requests.tolist(), [0] * width + [1] * width)
        self.assertEqual(
            backend.rows.context_lens.tolist(), (fb.positions + 1).tolist()
        )
        self.assertEqual(backend.rows.spans, [width, width])

        # BF16 and this below-top-k verify rule out the other fallback guards.
        self.assertFalse(backend.is_fp8_kv)
        self.assertFalse(backend.is_sparse)
        with self.assertRaisesRegex(
            NotImplementedError, "prefill plan this backend skips"
        ):
            backend.forward_extend(None, None, None, self.fx.layer, fb)

        ordinary = _decode_batch(self.fx.table, [0, 1], [65, 70])
        backend.init_forward_metadata_out_graph(ordinary)
        self.assertFalse(backend._dense_prep_skipped)
        self.assertEqual(dense.out_graph_prep_calls, 1)

    def test_recycled_pages_move_the_slots_under_one_length(self):
        """A radix hand-over: whole pages of another row, the length unchanged."""
        fb = _decode_batch(self.fx.table, [0, 1], [TOPK + 1, 65])
        captured = self.fx.capture(fb)
        span = 32 * INDEX_PAGE  # a whole number of pages, as the allocator hands out
        self.fx.table[0, :span] = self.fx.table[3, 10 * INDEX_PAGE :][:span]
        slots, valid = self.fx.replay(fb, captured, self.q[:2], self.w[:2])
        base_slots, base_valid = self.fx.eager(fb, self.q[:2], self.w[:2])
        self.assertEqual(valid.tolist(), base_valid.tolist())
        # Row 0 now holds two rows' ordinal runs, which is where a crafted pair can
        # tie, so the ranking's *set* is the invariant here, not its order.
        self.assertEqual(_kept(slots, valid), _kept(base_slots, base_valid))
        # The handed-over prefix really was scored as itself: those slots belong to
        # row 3's physical run and now sit in row 0's ranking.
        low = int(self.fx.table[3, 10 * INDEX_PAGE])
        run = set(range(low, low + span))
        kept = _kept(slots, valid)[0]
        self.assertTrue(kept & run, "a recycled prefix nobody selected")

    def test_padded_heads_contribute_exactly_zero(self):
        """A head past index_n_heads is a zero key with a zero weight, not garbage."""
        fb = _decode_batch(self.fx.table, [0, 1, 2, 3], [TOPK + 1, 65, 64, 1])
        captured = self.fx.capture(fb)
        narrow = self.fx.replay(fb, captured, self.q, self.w)
        wide_q, wide_w = _index_inputs(4, heads=32)
        wide = self.fx.replay(fb, captured, wide_q, wide_w)
        self.assertTrue(torch.equal(narrow[0], wide[0]))
        self.assertTrue(torch.equal(narrow[1], wide[1]))

    def test_a_replan_cannot_move_the_row_index_the_recorded_step_reads(self):
        """``rows.requests`` is a device temporary, and the step may not lean on it.

        ``_init_dsa_metadata`` builds the arange outside the capture and every
        replan -- which replay preparation runs, ``decode_cuda_graph_runner.py``'s
        ``init_forward_metadata_out_graph`` -- builds another one, so on the box the
        recorded read would be into storage the allocator had already handed on: a
        dead weakref, not a plan. The paged selection therefore addresses the
        runner's own ``req_pool_indices`` by row position, under the batch-order
        invariant the decode plan states. Scribbling over the dead arange is what a
        recycled block looks like from here, and it must not move the answer.
        """
        fb = _decode_batch(self.fx.table, [0, 1], [TOPK + 1, 65])
        recorded = self.fx.capture(fb)
        rows, dead = recorded[0], recorded[0].requests
        ref = weakref.ref(dead)
        base = self.fx.replay(fb, recorded, self.q[:2], self.w[:2])
        # A real replan, and the plan the capture made is no longer the backend's.
        self.fx.eager(fb, self.q[:2], self.w[:2])
        self.assertIsNot(self.fx.backend.rows, rows)
        self.assertIsNot(self.fx.backend.rows.requests, dead)
        dead.fill_(17)  # row 17 does not exist; only a stale read could see it
        again = self.fx.replay(fb, recorded, self.q[:2], self.w[:2])
        self.assertTrue(torch.equal(again[0], base[0]))
        self.assertTrue(torch.equal(again[1], base[1]))
        # The live rows still decide it, corpse left where it lies.
        fb.req_pool_indices.copy_(torch.tensor([3, 2], dtype=torch.int64))
        moved = self.fx.replay(fb, recorded, self.q[:2], self.w[:2])
        reference = self.fx.eager(fb, self.q[:2], self.w[:2])
        self.assertEqual(_kept(moved[0], moved[1]), _kept(reference[0], reference[1]))
        # And the temporary really was the plan's own, not something the recorded
        # step kept a reference to: once the plan is gone it is collectable.
        del recorded, rows, dead, again, moved
        gc.collect()
        self.assertIsNone(ref(), "the row index outlived the plan that made it")

    def test_the_paged_step_never_gathers_a_slot_window(self):
        lens = [TOPK + 1, 65, 64, 1]
        fb = _decode_batch(self.fx.table, [0, 1, 2, 3], lens)
        captured = self.fx.capture(fb)
        self.fx.replay(fb, captured, self.q, self.w)
        self.assertIsNone(self.fx.backend._slot_window)


class TestScoringIsBounded(unittest.TestCase):
    """The live-length guard runs before the reads, so cost follows the request."""

    def setUp(self):
        self.fx = _Fixture(pages=256)  # 16384 tokens per request row
        self.q, self.w = _index_inputs(4)
        self.width = self.fx.backend._paged_score_width()

    def _counts(self, fn):
        """How many index keys one step reads, counting every gather."""
        seen = []

        def spy(packed, slots, **kwargs):
            seen.append(int(torch.as_tensor(slots).numel()))
            return K.gather_index_k(packed, slots, **kwargs)

        target = "gather_index_k"
        with patch.object(L, target, spy), patch.object(B, target, spy):
            fn()
        return seen

    def test_only_the_live_prefix_is_read_or_written(self):
        lens = [TOPK + 1, 65, 1, 0]
        fb = _decode_batch(self.fx.table, [0, 1, 2, 3], lens)
        rows, width = self.fx.capture(fb)
        table_rows = fb.req_pool_indices[rows.requests.to(torch.long)]
        scores = self.fx.backend._index_score_scratch(4, self.width)
        scores.fill_(-12345.0)  # what the previous step left in every column
        read = self._counts(
            lambda: L.paged_index_key_scores(
                self.fx.packed,
                self.fx.table,
                table_rows,
                rows.context_lens,
                self.q,
                self.w,
                index_head_dim=HEAD_DIM,
                out=scores,
            )
        )
        # One read per row, of exactly that row's live prefix; the empty row is
        # not read at all, and nothing walks the width the plan was priced at.
        self.assertEqual(read, [min(x, self.width) for x in lens if x])
        self.assertLess(sum(read), 4 * width)
        for row, length in enumerate(lens):
            live = min(length, self.width)
            if live:
                self.assertTrue(
                    bool((scores[row, :live] > 0).any()),
                    "a live prefix that never got a score",
                )
            # Past the guard the scratch is untouched -- not zeroed, not scored.
            # The causal bound of the ranking is what keeps it out.
            self.assertTrue(bool((scores[row, live:] == -12345.0).all()))

    def test_the_grouped_path_reads_the_table_the_paged_path_skips(self):
        """The same batch, both paths, counted: the step's keys, not the width's."""
        lens = [TOPK + 1, 65, 1, 0]
        fb = _decode_batch(self.fx.table, [0, 1, 2, 3], lens)
        captured = self.fx.capture(fb)
        paged_read = self._counts(lambda: self.fx.replay(fb, captured, self.q, self.w))
        grouped_read = self._counts(lambda: self.fx.eager(fb, self.q, self.w))
        self.assertEqual(sum(paged_read), sum(lens))
        # The grouped path prices every row by the batch's widest, page-rounded
        # length -- the cost this path exists to take out.
        self.assertEqual(sum(grouped_read), 4 * (TOPK + INDEX_PAGE))
        self.assertLess(sum(paged_read), sum(grouped_read))

    def test_the_scratch_is_priced_by_the_clamped_table(self):
        """4 bytes per token of the clamped width per row -- and not the only such.

        The causal mask ``causal_topk`` applies, the column ``arange`` it compares
        against and the sorted positions it returns are all sized by the same
        width; the scratch is only the one allocation this path keeps on purpose,
        because a recorded graph must write a fixed address.
        """
        self.assertEqual(L.index_score_scratch_bytes(4, self.width), 4 * self.width * 4)
        scratch = self.fx.backend._index_score_scratch(4, self.width)
        self.assertEqual(
            scratch.numel() * 4, L.index_score_scratch_bytes(4, self.width)
        )
        self.assertEqual(scratch.dtype, torch.float32)


class TestKernelAddressing(unittest.TestCase):
    """The kernel works out page and offset from the slot itself: check that."""

    def setUp(self):
        self.fx = _Fixture(pages=64)

    def test_page_offsets_and_strides_reproduce_the_shared_gather(self):
        """``slot -> (page, offset) -> view[page, offset]`` is ``gather_index_k``.

        The kernel reads the key bytes and the UE8M0 scale through the strided
        views ``index_key_views`` hands out, with the page and offset it derives
        from the slot. That is the same addressing, spelled out of the layout the
        pool owns -- including the scale region's offset into the layer's slice,
        which is the part a hand-rolled byte computation gets wrong.
        """
        keys, scales = K.index_key_views(self.fx.packed, index_head_dim=HEAD_DIM)
        slots = self.fx.table[0, :1000].to(torch.long)
        page_ids, offsets = K.page_ids_and_offsets(slots)
        in_cache = (slots >= INDEX_PAGE) & (slots < self.fx.cache_slots)
        gathered, gathered_scales = K.gather_index_k(
            self.fx.packed, slots, index_head_dim=HEAD_DIM
        )
        self.assertTrue(
            torch.equal(
                keys[page_ids, offsets].view(torch.float8_e4m3fn).float(), gathered
            )
        )
        self.assertTrue(
            torch.equal(
                torch.where(in_cache, scales[page_ids, offsets], scales.new_zeros(())),
                gathered_scales,
            )
        )
        # The strides the launcher passes are the ones the view is addressed by.
        self.assertEqual(keys.stride(2), 1)
        self.assertEqual(scales.stride(1), 1)


class TestSlotMapping(unittest.TestCase):
    """Positions -> physical slots, through the live table, -1 kept as -1."""

    def test_positions_map_through_the_request_rows_of_the_step(self):
        table = _table(64)
        positions = torch.tensor(
            [[0, 63, -1, 4095], [10, 11, 12, -1]], dtype=torch.int32
        )
        for rows in ([0, 1], [3, 1], [2, 0]):
            slots = L.live_slots_for_positions(
                table, torch.tensor(rows, dtype=torch.int64), positions
            )
            self.assertEqual(slots.shape, positions.shape)
            self.assertEqual(slots.dtype, torch.int32)
            for r, row in enumerate(rows):
                for c, position in enumerate(positions[r].tolist()):
                    if position < 0:
                        self.assertEqual(int(slots[r, c]), -1)
                    else:
                        self.assertEqual(int(slots[r, c]), int(table[row, position]))

    def test_padding_positions_do_not_fetch_slot_zero(self):
        table = _table(64)
        slots = L.live_slots_for_positions(
            table,
            torch.tensor([0, 1], dtype=torch.int64),
            torch.full((2, TOPK), -1, dtype=torch.int32),
        )
        self.assertTrue(bool((slots == -1).all()))

    def test_a_slot_beyond_the_cache_is_an_empty_key_that_scores_zero(self):
        """A table wider than the index cache: its far pages hold no key to score.

        ``gather_index_k`` hands a slot at or past the last page back as an empty
        key with a zero scale, so such a column scores zero and can only be kept
        where the causal set is smaller than top-k. Above the threshold it is the
        one key the row sheds, and every key the cache can actually read survives.
        """
        fx = _Fixture(pages=1024, pool_pages=FIRST_SLOT // INDEX_PAGE + 4 * 64)
        self.assertLess(fx.cache_slots, fx.table.shape[1])
        q, w = _index_inputs(1)
        fb = _decode_batch(fx.table, [0], [TOPK + 1])
        captured = fx.capture(fb)
        slots, valid = fx.replay(fb, captured, q, w)
        self.assertEqual(int(valid[0]), TOPK)
        causal = fx.table[0, : TOPK + 1].tolist()
        kept = _kept(slots, valid)[0]
        shed = [int(slot) for slot in causal if int(slot) not in kept]
        self.assertEqual(len(shed), 1)
        self.assertGreaterEqual(shed[0], fx.cache_slots, "an in-cache key was shed")
        in_cache = {int(slot) for slot in causal if int(slot) < fx.cache_slots}
        self.assertTrue(
            in_cache <= kept, "a key the cache holds lost to one it does not"
        )
        # The empty keys all tie at zero, so which of them the row sheds is the
        # ranking's business; an in-cache key never is.
        self.assertGreater(
            len(causal) - len(in_cache), 1, "fixture needs tied empty keys"
        )


@unittest.skipUnless(torch.cuda.is_available(), "the Triton twin needs a CUDA device")
class TestPagedKernelOnDevice(unittest.TestCase):
    """The kernel's arithmetic and a recorded graph: what this box cannot run.

    Two fixtures of identical content, one per device, so the torch mirror is a
    reference computed on its own tensors rather than CUDA pointers handed to a
    host-side loop. The request table is the production int32 (``ReqToTokenPool``)
    and the length / request-row buffers are the int64 ones ``fill_from`` updates;
    the int64 table is covered on its own because the kernel loads either. The
    recorded-path cases warm the kernel outside the capture first, as
    ``capture_one``'s warmups do, and go through the runner's own replay
    preparation with the buffers changed underneath, so nothing is frozen.

    On the SM120 target: ``python3 test/registered/unit/layers/attention/
    test_mistral5_dsa_paged_index_unit.py`` (plus the manual single-GPU replay
    regression in ``test/manual/attention/``).
    """

    LENS = (TOPK + 1, 65, 64, 1, 0)
    ROWS = (0, 1, 2, 3, 0)

    def setUp(self):
        self.cu = _Fixture(pages=256, device="cuda")
        self.cpu = _Fixture(pages=256, device="cpu")  # same table, same crafted keys
        self.width = self.cu.backend._paged_score_width()
        self.assertEqual(self.cu.table.dtype, torch.int32)
        self.assertEqual(self.cu.table.shape, self.cpu.table.shape)
        # ``torch.equal`` needs one device, so compare a host snapshot; the fixtures
        # themselves stay where they were built (production tensors in place).
        self.assertTrue(torch.equal(self.cu.table.cpu(), self.cpu.table))

    def _score(self, fx, out, rows=None, lens=None):
        """One paged scoring call on ``fx``'s own device, from the same step.

        ``rows`` / ``lens`` default to the class's batch; a caller scoring the
        state a replay left in the buffers passes those instead.
        """
        rows = list(self.ROWS if rows is None else rows)
        lens = list(self.LENS if lens is None else lens)
        fb = _decode_batch(fx.table, rows, lens, fx.backend.device)
        q, w = (t.to(fx.backend.device) for t in _index_inputs(len(rows)))
        out.fill_(SENTINEL)
        L.paged_index_key_scores(
            fx.packed,
            fx.table,
            fb.req_pool_indices,
            fb.seq_lens,
            q,
            w,
            index_head_dim=HEAD_DIM,
            out=out,
        )
        return out

    def test_kernel_scores_what_the_torch_mirror_scores(self):
        """Crafted scores are exact in FP32 in any order, so this is bit equality."""
        cuda_out = torch.empty((5, self.width), dtype=torch.float32, device="cuda")
        out = self._score(self.cu, cuda_out)
        ref = self._score(self.cpu, torch.empty((5, self.width), dtype=torch.float32))
        out, ref = out.cpu(), ref.cpu()
        for row, length in enumerate(self.LENS):
            live = min(length, self.width)
            self.assertTrue(
                torch.equal(out[row, :live], ref[row, :live]),
                f"row {row}: a difference here is a real divergence from the "
                "oracle, not summation rounding -- the crafted keys are exact",
            )
            self.assertTrue(
                bool((out[row, live:] == SENTINEL).all()),
                f"row {row}: columns past the live length were written anyway",
            )

    def test_kernel_loads_the_request_table_at_either_integer_width(self):
        """int32 is what production allocates; int64 must score the same keys."""
        wide = _Fixture(pages=256, device="cuda", table_dtype=torch.int64)
        self.assertEqual(self.cu.table.dtype, torch.int32)  # what production allocates
        self.assertEqual(wide.table.dtype, torch.int64)
        # Same mapping, spelled in both widths: normalize for the comparison only.
        self.assertTrue(
            torch.equal(wide.table, self.cu.table.to(torch.int64)),
            "the two device tables do not hold the same slots",
        )
        out32 = self._score(self.cu, torch.empty((5, self.width), device="cuda"))
        out64 = self._score(wide, torch.empty((5, self.width), device="cuda"))
        self.assertTrue(torch.equal(out32, out64))

    def test_realistic_signed_inputs_stay_inside_the_measured_drift(self):
        """Real indexer output: signed FP8 heads, nontrivial weights, tight margins.

        Not bit equality -- the kernel and ``torch.einsum`` sum the same FP32
        products in different orders, and neither order is the other's. What is
        checked is that the difference is far too small to move a selection except
        where two causal scores were already that close: the drift is measured
        against an FP64 evaluation of the same expression, every position the two
        rankings disagree on must sit within that drift of the k-th boundary, and any
        row whose measured boundary is at least 100 times its measured drift must
        rank identically. Which rows those are is a property of the draw and is
        counted, never assumed: a CPU reproduction of this seed measured margins of
        0.0437, 0.4373, 0 and 0, so the crafted row is no promise of a wide boundary
        -- its ordinal run spans more than one tie period, and two of its keys can
        land on the same score at the cut. A zero margin is an exact tie, which both
        rankings may break either way; what that does to the attended set stays
        unresolved until this runs on real weights on the box.
        """
        rows, live = 4, TOPK + 1
        gen = torch.Generator().manual_seed(17)
        q = torch.randn(rows, N_HEADS, HEAD_DIM, generator=gen).mul_(4.0)
        q_fp8, q_scale = K.quantize_fp8_pow2(q.reshape(-1, HEAD_DIM))
        q_fp8 = q_fp8.view(rows, N_HEADS, HEAD_DIM)
        weights = (
            torch.randn(rows, N_HEADS, generator=gen).mul_(8.0)
            * q_scale.view(rows, N_HEADS)
            * K.weights_scale(n_heads=N_HEADS, head_dim=HEAD_DIM)
        )
        keys = torch.randn((rows - 1) * live, HEAD_DIM, generator=gen)
        codes, scales = K.quantize_fp8_pow2(keys)
        for fx in (self.cu, self.cpu):  # same bytes into both caches
            for row in range(rows - 1):
                K.store_index_k(
                    fx.packed,
                    fx.table[row, :live].to(fx.backend.device),
                    codes[row * live : (row + 1) * live].to(fx.backend.device),
                    scales[row * live : (row + 1) * live].to(fx.backend.device),
                    index_head_dim=HEAD_DIM,
                )
        fb = _decode_batch(self.cu.table, list(range(rows)), [live] * rows, "cuda")
        out = torch.empty((rows, self.width), dtype=torch.float32, device="cuda")
        out.fill_(SENTINEL)
        L.paged_index_key_scores(
            self.cu.packed,
            self.cu.table,
            fb.req_pool_indices,
            fb.seq_lens,
            q_fp8.cuda(),
            weights.cuda(),
            index_head_dim=HEAD_DIM,
            out=out,
        )
        out, q_fp8, weights = out.cpu(), q_fp8.cpu(), weights.cpu()
        separated = 0
        for row in range(rows):
            cache_keys, cache_scales = K.gather_index_k(
                self.cpu.packed, self.cpu.table[row, :live], index_head_dim=HEAD_DIM
            )
            exact = (
                F.relu(
                    torch.einsum("hd,kd->hk", q_fp8[row].double(), cache_keys.double())
                )
                * weights[row].double()[:, None]
            ).sum(0) * cache_scales.double()
            drift = float((out[row, :live].double() - exact).abs().max())
            # A tolerance, not a measurement: FP32 reordering of a 128-term dot is
            # far below this, and a failure here means something else is wrong.
            self.assertLess(drift, float(exact.abs().max()) * 1e-5, f"row {row}")
            ordered = exact.sort(descending=True).values
            boundary = float(ordered[TOPK - 1])
            margin = boundary - float(ordered[TOPK])
            mine = causal_topk(
                out[row : row + 1, :live], torch.tensor([live], dtype=torch.int64), TOPK
            )[0]
            exact_positions = causal_topk(
                exact.to(torch.float32)[None, :],
                torch.tensor([live], dtype=torch.int64),
                TOPK,
            )[0]
            kept, wanted = set(mine.tolist()), set(exact_positions.tolist())
            for position in kept ^ wanted:
                self.assertLessEqual(
                    abs(float(exact[position]) - boundary),
                    drift,
                    f"row {row}: a swap wider than the measured drift",
                )
            if margin > 100 * drift:  # measured, not assumed: may be no row at all
                separated += 1
                self.assertEqual(
                    kept, wanted, f"row {row}: boundary well outside drift"
                )
        self.assertGreater(separated, 0, "fixture produced no well-separated boundary")

    def test_recorded_graph_replays_live_state_without_rerunning_python(self):
        q, w = (t.cuda() for t in _index_inputs(2))
        fb = _decode_batch(self.cu.table, [0, 1], [TOPK + 1, 65], "cuda")
        backend = self.cu.backend
        recorded = self.cu.capture(fb)
        self.cu.replay(fb, recorded, q, w)  # warm the recorded path outside capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            backend.init_forward_metadata_in_graph(fb)
            slots, valid = backend._select_slots(
                self.cu.layer, fb, q, w, recorded[0], recorded[1]
            )
        for lens, req_rows in (([1, TOPK + 1], [2, 3]), ([4096, 2], [3, 1])):
            with self.subTest(lens=lens, rows=req_rows):
                fb.seq_lens.copy_(torch.tensor(lens, dtype=torch.int64, device="cuda"))
                # The host mirror moves with the device buffer: the reference step
                # plans from it, and a stale one under-covers the causal bound.
                fb.seq_lens_cpu.copy_(torch.tensor(lens, dtype=torch.int64))
                fb.req_pool_indices.copy_(
                    torch.tensor(req_rows, dtype=torch.int64, device="cuda")
                )
                backend.init_forward_metadata_out_graph(fb)  # production replay prep

                def boom(*args, **kwargs):
                    raise AssertionError("the replay ran Python, not the graph")

                backend._select_slots = boom
                try:
                    graph.replay()
                finally:
                    del backend._select_slots
                torch.cuda.synchronize()
                # What the recorded step ranks, and so what the reference below has
                # to be scored at: the clamped table, not the megabyte of context.
                self.assertEqual(backend._index_scratch.shape, (2, self.width))
                reference = self.cpu.eager(
                    _decode_batch(self.cpu.table, req_rows, lens),
                    *_index_inputs(2),
                )
                self.assertEqual(valid.cpu().tolist(), reference[1].tolist())
                kept, from_eager = (
                    _kept(slots.cpu(), valid.cpu()),
                    _kept(reference[0], reference[1]),
                )
                # The same live step, scored off graph on the host by the torch
                # mirror of the recorded kernel (bit-identical to the grouped path).
                host = self._score(
                    self.cpu,
                    torch.empty((2, self.width), dtype=torch.float32),
                    req_rows,
                    lens,
                )
                # Which of two keys that tie exactly at the k-th score takes the last
                # slot is ``torch.topk``'s, and its tie rule is per-device: this
                # fixture's 4096-key row cuts at 70080, where slots 50400 and 64624
                # hold that score, and the host and the device each kept one of them.
                # So rank the independent scores with *this* device's top-k: the
                # retained slots are then comparable exactly, no slot exempted and no
                # slack, and the eager step is held to the scores it keeps, which no
                # tie-break can move. A slot or a score error moves one or the other.
                cut = causal_topk(
                    host.cuda(),
                    torch.tensor(lens, dtype=torch.int64, device="cuda"),
                    TOPK,
                )
                self.assertEqual(
                    kept,
                    _kept(
                        L.live_slots_for_positions(
                            self.cu.table,
                            torch.tensor(req_rows, dtype=torch.int64, device="cuda"),
                            cut,
                        ).cpu(),
                        valid.cpu(),
                    ),
                )
                for row, request in enumerate(req_rows):
                    owned = dict(
                        zip(self.cpu.table[request].tolist(), host[row].tolist())
                    )
                    self.assertEqual(
                        sorted(owned[int(s)] for s in kept[row]),
                        sorted(owned[int(s)] for s in from_eager[row]),
                        f"row {row}: a difference other than two keys of one score "
                        "trading places at the cut",
                    )

    def test_recorded_work_is_bounded_by_the_live_length(self):
        """Zero the scratch, replay a dummy batch, and only two columns move."""
        q, w = (t.cuda() for t in _index_inputs(2))
        fb = _decode_batch(self.cu.table, [0, 1], [TOPK + 1, 65], "cuda")
        backend = self.cu.backend
        recorded = self.cu.capture(fb)
        self.cu.replay(fb, recorded, q, w)  # warm outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            backend._select_slots(self.cu.layer, fb, q, w, recorded[0], recorded[1])
        backend._index_scratch.zero_()
        fb.seq_lens.copy_(torch.ones(2, dtype=torch.int64, device="cuda"))
        fb.seq_lens_cpu.copy_(torch.ones(2, dtype=torch.int64))
        backend.init_forward_metadata_out_graph(fb)
        graph.replay()
        torch.cuda.synchronize()
        written = backend._index_scratch > 0
        self.assertEqual(int(written.sum().item()), 2)  # one key per one-token row


class TestFullConfiguredContext(unittest.TestCase):
    """The release's own width: 1,048,576 columns of table, one token at a time."""

    PAGES = CONTEXT_LEN // INDEX_PAGE

    def setUp(self):
        # Two rows over one physical run (the run is not what is under test at this
        # width) and only the pages the live prefixes land on crafted, so the
        # fixture costs the cache the context needs and nothing more.
        table = _table(self.PAGES, rows=1, stride=1).repeat(2, 1)
        self.fx = _Fixture(
            pages=self.PAGES,
            pool_pages=FIRST_SLOT // INDEX_PAGE + self.PAGES,
            table=table,
            craft_pages=40,
        )

    def test_captured_width_is_the_configured_table_itself(self):
        self.assertEqual(self.fx.table.shape, (2, CONTEXT_LEN))
        self.assertGreaterEqual(self.fx.cache_slots, CONTEXT_LEN)
        self.assertEqual(self.fx.backend._paged_score_width(), CONTEXT_LEN)

    def test_a_megabyte_of_table_is_scored_by_its_live_prefix(self):
        """One row past top-k, one dummy: the step reads 2050 keys, not 2M."""
        lens = [TOPK + 1, 1]
        q, w = _index_inputs(2)
        base = []
        paged = []

        def spy(base_or_paged):
            def inner(packed, slots, **kwargs):
                base_or_paged.append(int(torch.as_tensor(slots).numel()))
                count = base_or_paged[-1]
                return (
                    torch.zeros(count, HEAD_DIM, dtype=torch.float32),
                    torch.zeros(count, dtype=torch.float32),
                )

            return inner

        fb = _decode_batch(self.fx.table, [0, 1], lens)
        rows, width = captured = self.fx.capture(fb)
        self.assertEqual(width, CONTEXT_LEN)
        with patch.object(B, "gather_index_k", spy(base)):
            # The base's captured step: the grouped path at the captured width.
            self.fx.backend._paged_decode_step = False
            self.fx.backend._select_slots(self.fx.layer, fb, q, w, rows, width)
        with patch.object(L, "gather_index_k", spy(paged)):
            self.fx.replay(fb, captured, q, w)
        # Every row of the base step reads the whole table; the paged step reads
        # each row's own live prefix and nothing else.
        self.assertEqual(base, [CONTEXT_LEN, CONTEXT_LEN])
        self.assertEqual(paged, [TOPK + 1, 1])
        slots, valid = self.fx.replay(fb, captured, q, w)
        self.assertEqual(valid.tolist(), [TOPK, 1])
        self.assertEqual(self.fx.backend._index_scratch.shape, (2, CONTEXT_LEN))
        self.assertEqual(
            self.fx.backend._index_scratch.numel() * 4,
            L.index_score_scratch_bytes(2, CONTEXT_LEN),
        )
        # The dummy row attends the token it has, whatever it is worth: the causal
        # bound decides the set below top-k, not the score.
        self.assertEqual(int(slots[1, 0]), int(self.fx.table[1, 0]))
        self.assertTrue(bool((slots[1, 1:] == -1).all()))
        # And the long row shed exactly its weakest crafted key.
        kept = _kept(slots, valid)[0]
        causal = {int(s) for s in self.fx.table[0, : TOPK + 1].tolist()}
        shed = causal - kept
        self.assertEqual(shed, {int(self.fx.table[0, 0])})  # ordinal 0 scores 1


class TestSourceContract(unittest.TestCase):
    """The guard is inside the kernel, and the path to it never syncs."""

    def read(self, *parts):
        return SOURCE.joinpath(*parts).read_text()

    def test_the_kernel_reads_its_bound_from_device_memory(self):
        src = self.read("layers", "attention", "mistral5_lechonk_index.py")
        kernel = src.split("def _paged_index_key_scores_kernel", 1)[1].split(
            "def paged_index_key_scores(", 1
        )[0]
        for host_side in (".item()", ".tolist()", ".cpu()", "int(", "max()"):
            self.assertNotIn(host_side, kernel, f"{host_side} inside the kernel")
        # The bound is loaded, then applied, then anything is read: no load of a
        # slot, a key or a scale may sit ahead of the loop bound it clips.
        bound = kernel.index("tl.load(ctx_ptr")
        first_load = kernel.index("tl.load(table_ptr", bound)
        self.assertLess(bound, kernel.index("range(start, stop"))
        self.assertLess(bound, first_load)
        self.assertIn("tl.load(req_ptr", kernel[bound:])

    def test_the_cuda_branch_does_not_gather_keys(self):
        src = self.read("layers", "attention", "mistral5_lechonk_index.py")
        launcher = src.split("def paged_index_key_scores(", 1)[1].split(
            "def paged_index_key_scores_torch", 1
        )[0]
        self.assertNotIn("gather_index_k(", launcher)
        self.assertIn("index_key_views(", launcher)  # for its layout, not a gather
        self.assertNotIn(".item()", launcher)
        self.assertNotIn("seq_lens_cpu", launcher)

    def test_the_recorded_step_addresses_the_row_buffer_not_a_plan_temporary(self):
        """The one device operand a replan can invalidate must stay out of the path."""
        src = self.read("layers", "attention", "mistral5_dsa_backend.py")
        paged = src.split("def _select_slots_paged", 1)[1].split(
            "def _sparse_attention", 1
        )[0]
        self.assertIn("forward_batch.req_pool_indices[:num_rows]", paged)
        self.assertNotIn("rows.requests.to(", paged)  # the arange is shape only
        self.assertIn("batch_order", paged)

    def test_the_backend_keeps_the_selection_it_already_had(self):
        src = self.read("layers", "attention", "mistral5_dsa_backend.py")
        paged = src.split("def _select_slots_paged", 1)[1].split(
            "def _sparse_attention", 1
        )[0]
        self.assertIn("causal_topk(", paged)
        for host_side in (".item()", ".tolist()", "seq_lens_cpu", "gather_index_k("):
            self.assertNotIn(host_side, paged)

    def test_no_sm100_only_dependency_and_no_new_precision(self):
        src = self.read("layers", "attention", "mistral5_lechonk_index.py")
        for missing in ("deep_gemm", "tcgen05", "cutlass", "trtllm", "bfloat16"):
            self.assertNotIn(missing, src)
        self.assertIn("float8e4nv", src)  # the cache's own FP8, read as stored
        self.assertIn("float32", src)  # and scored in FP32, as before


if __name__ == "__main__":
    unittest.main()
