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
"""Does the *recorded* Mistral 5 DSA decode graph read live state?

An opt-in, single-GPU, no-server, no-checkpoint regression for
``Mistral5DsaAttnBackend``. It lives in ``test/manual`` because it needs one CUDA
device (and the tree's Triton sparse-GQA kernel) and is not wired into CI.

What it pins: after ``torch.cuda.CUDAGraph`` capture, a replay must attend the
lengths, the ``req_to_token`` rows and the cache slots that are live *at replay*,
not the ones that were live at capture. A graph whose scoring width or causal
length was read from the padded dummy batch is wrong here, and *how* the
implementation avoids that (static capture width, an in-graph cast, refreshed
captured storage in the replay-prep hook, ...) is deliberately not asserted.

Method: build the DSA backend over the real hybrid pool (BF16 attention cache +
paged FP8 index cache) with Nano's geometry — 4 x 128 indexer, top-2048, 16 Q
heads / 1 KV head of 256 — for one DSA layer, 24640 slots and a 3-row request
table, then mirror ``DecodeCudaGraphRunner``: static int64 ``seq_lens`` plus its
host mirror at the backend's dummy fill value,
``init_forward_metadata_out_graph(fb, in_capture=True)`` before capture and
``init_forward_metadata_in_graph(fb)`` inside it, two deterministic warmups on a
side stream, capture, then mutate *those same buffers* in place and
``graph.replay()`` behind production's own ``build_replay_fb_view`` preparation view.
The dense full-attention backend is a stand-in (a DSA decode
step never delegates to it); the sparse selection, the paged index cache, the KV
write and the Triton attention are the production code. Every test starts from a
snapshot of the caches, so no case inherits another's writes.

Each replay is compared against ``_direct_reference``, which re-derives the
causal top-k from its own masked ordering and the attention from the cache bytes
*as the step left them* — so a store that landed on a stale slot shows up there,
and the live-slot test below checks the written bytes directly.

The fixture makes that comparison exact rather than statistical: every stored
attention key is zero, so the sparse softmax is uniform over the kept keys and the
expected output is their plain mean (invariant to the order the ranking produced),
and the stored index keys are crafted so each score is an exact small odd integer
times an exact power of two — strictly ordered, no top-k tie to lean on and no
approximate ordering assumed. ``TestFixture`` re-checks that on any machine,
without a GPU or a graph.

Run on the SM120 box:

    python test/manual/attention/test_mistral5_dsa_decode_replay.py -v

Skips cleanly (the graph class only) where there is no CUDA device.
"""

from __future__ import annotations

import unittest
import unittest.mock
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention import mistral5_dsa_backend as B
from sglang.srt.layers.attention import mistral5_dsa_kernels as K
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    MISTRAL5_DSA_INDEX_PAGE as INDEX_PAGE,
)
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import Mistral5DsaTokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    build_replay_fb_view,
)

# Nano's DSA geometry and the widest case the graph has to survive.
TOPK = 2048
INDEX_HEADS = 4
INDEX_HEAD_DIM = 128
HEADS = 16
HEAD_DIM = 256
CONTEXT_LEN = 8192
DSA_LAYER = 1
BATCH = 2

# Three request rows: requests 0/1 and a spare whose pages get recycled onto
# request 0 mid-test. Request r owns a shuffled block of PAGES_PER_ROW whole
# physical pages (page 0 stays the allocator's reserved padding page), so no two
# requests share a page and a stale (row, column) read lands on another request's
# data — on a different page of it than it used to be, because pages are shuffled.
TABLE_ROWS = 3
TABLE_WIDTH = CONTEXT_LEN
PAGES_PER_ROW = TABLE_WIDTH // INDEX_PAGE
PAGE_PERM = 37  # odd, so p * 37 mod PAGES_PER_ROW is a permutation of the pages
FIRST_SLOT = INDEX_PAGE  # slots [0, page) are the pool's reserved padding page
POOL_SLOTS = FIRST_SLOT + TABLE_ROWS * TABLE_WIDTH
NUM_INDEX_PAGES = (POOL_SLOTS + INDEX_PAGE) // INDEX_PAGE
# The page-aligned span the spare row lends to request 0, and the span of request 0
# it lends it to. A whole number of pages, like a radix hit or a retraction restore.
RECYCLE_PAGES = 2048 // INDEX_PAGE
RECYCLE_SRC = 4992  # 78 * INDEX_PAGE

# The crafted score of an ordinal is (1 + 2a) * 2**j with j < OCTAVES and
# a < ODD_STEPS, so two ordinals tie exactly OCTAVES * ODD_STEPS apart; that is
# 14224, wider than one row's 8192-slot physical block, so a single request can
# never hold a tie. A recycled union of two rows' blocks spans further, which is
# why the boundary gap is asserted per case after the writes and the recycling.
OCTAVES = 14  # 2**13 keeps every crafted score under 2**24, so FP32 is exact
ODD_STEPS = 1016  # 127 filler codes of at most 16, plus the odd leading code
WRITE_ORDINAL = OCTAVES * ODD_STEPS - 1  # the top of the highest octave

# (row 0 length, row 1 length) pairs the graph is replayed with. 64/65 cross the
# index cache's own page, TOPK/TOPK+1 cross the selection threshold, CONTEXT_LEN
# is the model bound, and 1 is a padded row nobody expects to be read.
CASES = (
    (64, TOPK),
    (65, TOPK + 1),
    (TOPK + 1, 65),
    (CONTEXT_LEN, 1),
    (CONTEXT_LEN, TOPK + 1),
    (TOPK + 1, 64),  # the rows swapped and the request mapping unchanged
)


_PARALLEL = None


def setUpModule():
    """TP1 with no process groups: pin the attention-TP geometry the backend reads
    off the live parallel state, and hand it back afterwards."""
    global _PARALLEL
    _PARALLEL = unittest.mock.patch.object(
        B,
        "get_parallel",
        new=lambda: SimpleNamespace(attn_tp_size=1, attn_tp_rank=0),
    )
    _PARALLEL.start()


def tearDownModule():
    _PARALLEL.stop()


# --------------------------------------------------------------------- fixture


def _text_config():
    return SimpleNamespace(
        model_type="mistral5_text",
        hidden_size=1024,
        head_dim=HEAD_DIM,
        num_attention_heads=HEADS,
        num_key_value_heads=1,
        index_n_heads=INDEX_HEADS,
        index_head_dim=INDEX_HEAD_DIM,
        index_topk=TOPK,
        indexer_norm_eps=1e-6,
    )


def _runner(pool, table, device):
    """Just enough ModelRunner for the DSA factory and the backend's own checks."""
    text = _text_config()
    hf_config = SimpleNamespace(
        architectures=["Mistral5ForCausalLM"],
        model_type="mistral5",
        text_config=text,
        get_text_config=lambda: text,
    )
    return SimpleNamespace(
        device=device,
        model_config=SimpleNamespace(
            hf_config=hf_config,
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
        decode_attention_backend_str="flashinfer",
    )


def _layer():
    return SimpleNamespace(
        layer_id=DSA_LAYER,
        tp_q_head_num=HEADS,
        tp_k_head_num=1,
        tp_v_head_num=1,
        head_dim=HEAD_DIM,
        qk_head_dim=HEAD_DIM,
        v_head_dim=HEAD_DIM,
        scaling=HEAD_DIM**-0.5,
        sliding_window_size=-1,
    )


def _req_to_token(device=None):
    """Request ``r``'s logical page ``p`` lands on physical page::

        FIRST_SLOT // INDEX_PAGE + r * PAGES_PER_ROW + (p * PAGE_PERM) % PAGES_PER_ROW

    Real paging rather than a flat stride: ``INDEX_PAGE`` tokens contiguous inside a
    page, each row owning ``PAGES_PER_ROW`` distinct whole pages, page 0 left to the
    allocator, and the pages of a row shuffled so a stale table read cannot land on
    the physical page the live mapping points at.
    """
    logical = torch.arange(PAGES_PER_ROW, dtype=torch.long)
    rows = torch.arange(TABLE_ROWS, dtype=torch.long)
    physical = (
        FIRST_SLOT // INDEX_PAGE
        + rows[:, None] * PAGES_PER_ROW
        + (logical[None, :] * PAGE_PERM) % PAGES_PER_ROW
    )
    inside = torch.arange(INDEX_PAGE, dtype=torch.long)
    slots = physical[:, :, None] * INDEX_PAGE + inside[None, None, :]
    table = slots.reshape(TABLE_ROWS, TABLE_WIDTH).to(torch.int32)
    return table.to(device) if device is not None else table


def _recycle(table):
    """Hand a page-aligned span of the spare row's pages to request 0, in place."""
    table[0, : RECYCLE_PAGES * INDEX_PAGE] = table[
        2, RECYCLE_SRC : RECYCLE_SRC + RECYCLE_PAGES * INDEX_PAGE
    ]


def _fp8(values):
    """The FP8 bytes of ``values`` (an e4m3 byte is an encoding, not a magnitude)."""
    return values.to(torch.float8_e4m3fn).view(torch.uint8)


def _craft(ordinates):
    """Raw index-key bytes for ``ordinates``: ``(codes uint8[n, 128], scale fp32[n])``.

    The key is one odd FP8 code followed by even ones, so its dot product with the
    fixture's all-ones query head is exactly the sum of its own codes — an odd
    integer under 2**24, with no rounding to reason about — and the UE8M0 scale
    contributes ``2 ** (ordinal % OCTAVES)``. Two ordinals share a score exactly
    ``OCTAVES * ODD_STEPS`` apart.
    """
    o = torch.as_tensor(ordinates, dtype=torch.long).reshape(-1)
    odd = 1 + 2 * ((o // OCTAVES) % ODD_STEPS)
    filler = torch.arange(0, INDEX_HEAD_DIM - 1, dtype=torch.long)
    take = (odd[:, None] - 1 - 16 * filler).clamp(0, 16)
    values = torch.zeros(o.shape[0], INDEX_HEAD_DIM, dtype=torch.float32)
    values[:, 0] = 1
    values[:, 1:] = take.to(torch.float32)
    if not torch.equal(values.to(torch.int32).sum(-1).to(torch.long), odd):
        raise AssertionError("crafted key did not fit 128 FP8 codes")
    scales = torch.pow(torch.tensor(2.0), (o % OCTAVES).to(torch.float32))
    return _fp8(values), scales


def _index_inputs(num_rows):
    """Indexer outputs for the step: one all-ones FP8 query head, weight 1 on it."""
    values = torch.zeros(num_rows, INDEX_HEADS, INDEX_HEAD_DIM, dtype=torch.float32)
    values[:, 0, :] = 1
    weights = torch.zeros(num_rows, INDEX_HEADS, dtype=torch.float32)
    weights[:, 0] = 1.0
    return _fp8(values).view(torch.float8_e4m3fn), weights


def _write_keys(num_rows):
    """The index keys of the token each decode row writes.

    The top of the highest octave, one step apart per row, so the written token is
    always attended. They share a score class with two pre-filled keys of the row
    whose physical block covers slots 14209/14223, which can only put *both* members
    at the head of the ranking, never across the top-k cut — and the boundary gap is
    asserted per case either way.
    """
    return _craft(WRITE_ORDINAL - torch.arange(num_rows, dtype=torch.long) * OCTAVES)


def _values(num_rows, seed):
    """A fresh +-1 V row per token, so every write changes the expected mean."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, (num_rows, 1, HEAD_DIM), generator=g) * 2 - 1).to(
        torch.bfloat16
    )


def _fill_caches(packed, k_cache, v_cache, seed=7):
    """Crafted index key, zero attention key and a +-1 value row in every slot."""
    slots = torch.arange(FIRST_SLOT, packed.shape[0] * INDEX_PAGE, dtype=torch.long)
    _store_keys(packed, slots, *_craft(slots))
    g = torch.Generator().manual_seed(seed)
    v_cache.copy_(
        (torch.randint(0, 2, v_cache.shape, generator=g) * 2 - 1)
        .to(v_cache.dtype)
        .to(v_cache.device)
    )
    k_cache.zero_()


def _store_keys(packed, slots, codes, scales):
    where = packed.device
    K.store_index_k(
        packed,
        slots.to(where),
        codes.to(where).view(torch.float8_e4m3fn),
        scales.to(where),
        index_head_dim=INDEX_HEAD_DIM,
    )


def _preset_slots(packed, k_cache, v_cache, locs, payload_v):
    """Park a known, *different* state at the slots a step is about to write.

    Without this the write is not observable: the attention key cache is already
    zero and the payload key is zero, and an earlier case may have left this very
    index key and value row here. So the target slots start at attention key 1, the
    negated payload value row, and the lowest crafted index keys (scores 1 and 2,
    against the payload's 16.6M) with scales 1 and 2 against the payload's 8192 —
    every one of K, V, key bytes and key scale has to change for the write to land.
    """
    locs = locs.to(packed.device)
    _store_keys(
        packed, locs, *_craft(torch.arange(locs.numel(), dtype=torch.long))
    )
    k_cache[locs] = 1
    v_cache[locs] = -payload_v.to(v_cache.device)


def _direct_reference(
    packed, table, v_cache, req_pool_indices, seq_lens, index_q, index_w
):
    """Expected attention out of the cache itself, computed on the host.

    Independent of the backend, of anything a graph froze and of the production
    selection helper it is checking: take the *live* table rows, gather that wide a
    window, score the FP8 index keys the cache actually holds now, rank the causal
    columns and keep the top ``index_topk`` of that ordering, then average the V
    rows it points at. The average (not a softmax) is the expectation because every
    stored attention key is zero, so all kept keys carry the same weight and the
    answer does not depend on the order the ranking produced.

    Returns ``(expected, boundary_gaps)``; ``boundary_gaps`` is the score gap
    between the last kept key and the first dropped one of each row whose causal set
    is bigger than ``topk`` (+1 where causality, not the scores, decided the set),
    which is what makes the selection unambiguous.
    """
    lens = seq_lens.to(torch.long).cpu()
    rows = req_pool_indices.to(torch.long).cpu()
    width = int(lens.max())
    window = table.to(torch.long).cpu()[rows, :width]
    keys, key_scales = K.gather_index_k(
        packed.cpu(), window, index_head_dim=INDEX_HEAD_DIM
    )
    scores = K.index_key_scores(index_q.cpu(), index_w.cpu(), keys, key_scales)
    ordered, order = scores.masked_fill(
        torch.arange(width) >= lens[:, None], -float("inf")
    ).sort(dim=-1, descending=True)
    kept = lens.clamp(max=TOPK)
    inside = ordered.gather(1, (kept - 1)[:, None]).squeeze(1)
    outside = ordered.gather(1, kept.clamp(max=width - 1)[:, None]).squeeze(1)
    gaps = torch.where(lens > TOPK, inside - outside, torch.ones_like(inside))
    chosen = order[:, : int(kept.max())]
    visible = torch.arange(chosen.shape[1]) < kept[:, None]
    gathered = v_cache.cpu()[window.gather(1, chosen)].squeeze(2).float()
    mean = (gathered * visible[:, :, None]).sum(1) / kept[:, None].to(torch.float32)
    return mean.unsqueeze(1).expand(-1, HEADS, -1).contiguous().to(torch.bfloat16), gaps


class TestFixture(unittest.TestCase):
    """The crafted data, checked where it is cheap: on CPU, no graph."""

    def _caches(self):
        packed = torch.zeros(
            NUM_INDEX_PAGES, INDEX_PAGE * (INDEX_HEAD_DIM + 4), dtype=torch.uint8
        )
        k_cache = torch.zeros(
            POOL_SLOTS + INDEX_PAGE, 1, HEAD_DIM, dtype=torch.bfloat16
        )
        v_cache = torch.zeros_like(k_cache)
        _fill_caches(packed, k_cache, v_cache)
        return packed, k_cache, v_cache

    def test_crafted_scores_are_unique_inside_one_request(self):
        """No row may hold two keys of equal score: the top-k cut must be the data's,
        not a tie-break. Two ordinals tie 14224 apart and a request owns an 8192-slot
        block of physical pages, so one request cannot hold a tie at all."""
        slots = torch.arange(FIRST_SLOT, POOL_SLOTS + INDEX_PAGE)
        codes, scales = _craft(slots)
        scores = (
            codes.view(torch.float8_e4m3fn).float().to(torch.int32).sum(-1)
            * scales.to(torch.int64)
        )
        self.assertTrue(bool((scales.log2() % 1 == 0).all()))  # UE8M0: exact powers
        self.assertEqual(int(scores.max()), 2031 * 2**13)  # exact in FP32 (< 2**24)
        for row in _req_to_token():
            kept = scores[row.to(torch.long) - FIRST_SLOT]
            self.assertEqual(len(set(kept.tolist())), kept.numel())

    def test_the_request_table_addresses_whole_shuffled_pages(self):
        """The fixture pages like the pool does, so a stale table read cannot be right:
        64 contiguous tokens inside a page, each row owning ``PAGES_PER_ROW`` distinct
        physical pages in a shuffled order, page 0 left to the allocator, and the
        recycled span an aligned run of whole pages taken from the spare row.
        """
        table = _req_to_token()
        span = RECYCLE_PAGES * INDEX_PAGE
        inside = torch.arange(INDEX_PAGE)[None, :].expand(PAGES_PER_ROW, -1)
        for r, row in enumerate(table):
            pages = row.view(PAGES_PER_ROW, INDEX_PAGE)
            self.assertTrue(torch.equal(pages % INDEX_PAGE, inside))
            self.assertEqual(
                set((pages // INDEX_PAGE)[:, 0].tolist()),
                set(range(1 + r * PAGES_PER_ROW, 1 + (r + 1) * PAGES_PER_ROW)),
            )  # distinct whole pages of this row's block, so page 0 is never live
            self.assertFalse(
                torch.equal(
                    pages[:, 0] // INDEX_PAGE,
                    1 + r * PAGES_PER_ROW + torch.arange(PAGES_PER_ROW),
                )
            )  # shuffled, so the live mapping is not the physical order
        _recycle(table)
        self.assertTrue(
            torch.equal(
                table[0, :span],
                _req_to_token()[2, RECYCLE_SRC : RECYCLE_SRC + span],
            )
        )

    def test_reference_stays_strict_for_every_case_and_its_writes(self):
        """The boundary stays strict across the writes the cases make — including the
        preset state the live-slot test parks on those slots before replaying."""
        index_q, index_w = _index_inputs(BATCH)
        recycled = _req_to_token()
        _recycle(recycled)
        for table in (_req_to_token(), recycled):
            packed, k_cache, v_cache = self._caches()
            for tick, case in enumerate(CASES):
                for rows in ((0, 1), (1, 0)):
                    lens, rows_t = torch.tensor(case), torch.tensor(rows)
                    before, _ = _direct_reference(
                        packed, table, v_cache, rows_t, lens, index_q, index_w
                    )
                    locs = table[rows_t, lens - 1].to(torch.long)
                    payload_v = _values(BATCH, tick)
                    _preset_slots(packed, k_cache, v_cache, locs, payload_v)
                    _store_keys(packed, locs, *_write_keys(BATCH))
                    v_cache[locs] = payload_v
                    expected, gaps = _direct_reference(
                        packed, table, v_cache, rows_t, lens, index_q, index_w
                    )
                    with self.subTest(case=case, rows=rows, recycled=table is recycled):
                        self.assertGreaterEqual(
                            int(gaps.min()), 1, "top-k boundary tied"
                        )
                        # Each row's written key is inside its own causal set and its
                        # value row replaced the preset one, so the expectation moves.
                        self.assertFalse(torch.equal(expected, before))

    def test_preset_state_differs_from_the_payload_it_is_meant_to_reveal(self):
        """K, V, index bytes and index scale each start different from the payload and
        end equal to it once the store runs, so the live-slot test observes a write."""
        packed, k_cache, v_cache = self._caches()
        locs = _req_to_token()[[0, 1], torch.tensor([64, 2048])].to(torch.long)
        payload_v = _values(BATCH, 31)
        payload_codes, payload_scales = _write_keys(BATCH)
        _preset_slots(packed, k_cache, v_cache, locs, payload_v)
        keys, scales = K.index_key_views(packed, index_head_dim=INDEX_HEAD_DIM)
        pages = [divmod(int(slot), INDEX_PAGE) for slot in locs.tolist()]
        for row, (page, offset) in enumerate(pages):
            self.assertFalse(torch.equal(keys[page, offset], payload_codes[row]))
            self.assertNotEqual(float(scales[page, offset]), float(payload_scales[row]))
            self.assertTrue(bool((k_cache[locs[row]] != 0).all()))
            self.assertFalse(torch.equal(v_cache[locs[row]], payload_v[row]))
        _store_keys(packed, locs, payload_codes, payload_scales)
        v_cache[locs] = payload_v
        k_cache[locs] = 0
        for row, (page, offset) in enumerate(pages):
            self.assertTrue(torch.equal(keys[page, offset], payload_codes[row]))
            self.assertEqual(float(scales[page, offset]), float(payload_scales[row]))
            self.assertTrue(bool((k_cache[locs[row]] == 0).all()))
            self.assertTrue(torch.equal(v_cache[locs[row]], payload_v[row]))

    def test_replay_view_is_the_production_view_over_the_recorded_buffers(self):
        """The mirror's replay preparation, checked on CPU where it can be built.

        The view comes from production ``build_replay_fb_view``, so its buffer-backed
        fields must alias the storage the graph recorded while the step's write
        locations come from the runtime batch: same content as the graph's buffer,
        different tensor. The dummy request rows stay zeros until a case loads real
        ones, and every call builds a new view object.
        """
        mirror = _DsaGraphMirror(
            SimpleNamespace(), _StandInDense(), _layer(), torch.device("cpu"), BATCH
        )
        view = mirror.replay_view()
        self.assertIsNot(view, mirror.batch)
        for name, buffer in (
            ("seq_lens", mirror.seq_lens),
            ("req_pool_indices", mirror.req_pool_indices),
            ("positions", mirror.positions),
            ("input_ids", mirror.input_ids),
        ):
            self.assertEqual(getattr(view, name).data_ptr(), buffer.data_ptr())
        self.assertTrue(
            torch.equal(view.req_pool_indices, torch.zeros(BATCH, dtype=torch.int64))
        )
        self.assertEqual(view.seq_lens_cpu.tolist(), [1, 1])  # the backend's fill value
        self.assertEqual(view.seq_lens_cpu.data_ptr(), mirror.seq_lens_cpu.data_ptr())
        self.assertEqual(view.seq_lens_sum, 2)
        self.assertIsNone(view.mamba_track_indices)
        self.assertIsNone(view.spec_info)
        self.assertEqual(view.num_padding, 0)
        self.assertEqual(view.forward_mode, view.actual_forward_mode)
        self.assertEqual(
            view.out_cache_loc.data_ptr(), mirror.runtime_out_cache_loc.data_ptr()
        )
        self.assertNotEqual(
            view.out_cache_loc.data_ptr(), mirror.out_cache_loc.data_ptr()
        )
        self.assertTrue(
            torch.equal(view.out_cache_loc, mirror.out_cache_loc)
        )  # same content, different tensor
        codes, scales = _write_keys(BATCH)
        locs = _req_to_token()[[0, 1], torch.tensor([64, 2048])].to(torch.int64)
        mirror.load(
            torch.tensor([65, TOPK + 1]),
            torch.tensor([1, 0]),
            locs,
            codes,
            scales,
            _values(BATCH, 5),
        )
        again = mirror.replay_view()
        self.assertIsNot(again, view)
        self.assertEqual(again.seq_lens.data_ptr(), view.seq_lens.data_ptr())
        self.assertTrue(torch.equal(again.seq_lens, torch.tensor([65, TOPK + 1])))
        self.assertTrue(torch.equal(again.out_cache_loc, mirror.out_cache_loc))
        self.assertNotEqual(
            again.out_cache_loc.data_ptr(), mirror.out_cache_loc.data_ptr()
        )
        self.assertTrue(
            torch.equal(again.seq_lens_cpu, mirror.runtime_seq_lens_cpu)
        )  # pinned mirror matches the runtime batch's
        self.assertEqual(again.seq_lens_sum, 65 + TOPK + 1)

    def test_reference_of_a_one_token_row_is_just_that_value_row(self):
        packed, _, v_cache = self._caches()
        table = _req_to_token()
        expected, gaps = _direct_reference(
            packed,
            table,
            v_cache,
            torch.tensor([1]),
            torch.tensor([1]),
            *_index_inputs(1),
        )
        slot = int(table[1, 0])
        self.assertTrue(torch.equal(expected[0, 3], v_cache[slot, 0]))
        self.assertEqual(int(gaps[0]), 1)  # causality, not the scores, cut this row


# --------------------------------------------------------------- graph mirror


class _StandInDense:
    """Stand-in for the dense full-attention backend the runner resolved.

    Only the graph-metadata surface is reachable here, and it records what ran and
    whether the capture region was open. Either forward means the sparse selection
    was skipped, which is this file's premise, so they refuse instead of answering.
    """

    def __init__(self):
        self.calls = []
        self.capturing = False

    def _hook(self, name, in_capture=None):
        self.calls.append((name, in_capture, self.capturing))

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        self._hook("out_graph", in_capture)

    def init_forward_metadata_in_graph(self, forward_batch):
        self._hook("in_graph")

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        self._hook("init_cuda_graph_state")

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def _refuse(self, mode):
        raise AssertionError(
            f"Mistral 5 DSA decode delegated {mode} to the dense backend: the "
            "sparse selection is the thing under test, not an optimization."
        )

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self._refuse("extend")

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self._refuse("decode")


class _DsaGraphMirror:
    """``DecodeCudaGraphRunner`` reduced to what one DSA decode graph touches.

    The static buffers are the ones the runner keeps alive for the graph's whole
    life (``DecodeInputBuffers``: int64 ``seq_lens``, ``req_pool_indices`` and
    ``out_cache_loc`` all zero-initialised, a host ``seq_lens_cpu`` mirror, the
    backend's own dummy fill value); the hook order is ``capture_one_shape``'s; the
    two warmups on a side stream and the ``torch.cuda.CUDAGraph`` capture are
    ``FullCudaGraphBackend.capture_one``'s. Replay preparation gets a fresh
    ``build_replay_fb_view``-shaped object each time, whose fields are sliced
    aliases of those same static tensors rather than the capture batch. Left out:
    the TP barrier and the memory-saver region, which a TP1 test with no process
    groups has no use for.
    """

    def __init__(self, backend, dense, layer, device, num_rows):
        self.backend, self.dense, self.layer = backend, dense, layer
        self.device, self.num_rows = device, num_rows
        self.fill = dense.get_cuda_graph_seq_len_fill_value()
        g = torch.Generator().manual_seed(11)
        # Attention Q is arbitrary (K is zero everywhere, so its logits are); the K
        # this step writes is zero, which is what keeps the expected output a plain
        # mean of the selected value rows.
        self.q = (
            (torch.rand(num_rows, HEADS, HEAD_DIM, generator=g) * 2 - 1)
            .to(torch.bfloat16)
            .to(device)
        )
        self.k = torch.zeros(num_rows, 1, HEAD_DIM, dtype=torch.bfloat16, device=device)
        self.v = torch.zeros_like(self.k)
        self.index_q, self.index_w = (t.to(device) for t in _index_inputs(num_rows))
        self.index_k = torch.zeros(
            num_rows, INDEX_HEAD_DIM, dtype=torch.uint8, device=device
        )
        self.index_scale = torch.ones(num_rows, dtype=torch.float32, device=device)
        self.seq_lens = torch.full(
            (num_rows,), self.fill, dtype=torch.int64, device=device
        )
        self.seq_lens_cpu = torch.full((num_rows,), self.fill, dtype=torch.int64)
        # Zero-initialised, as DecodeInputBuffers.create makes them: the graph is
        # captured against dummy rows and every case loads the real ones in place.
        self.req_pool_indices = torch.zeros(num_rows, dtype=torch.int64, device=device)
        self.positions = torch.zeros(num_rows, dtype=torch.int64, device=device)
        self.input_ids = torch.zeros(num_rows, dtype=torch.int64, device=device)
        # The graph records a write through this stable buffer; the runtime batch's
        # own locations are a separate tensor that ``load`` copies into it, exactly
        # as ``fill_from`` does, and hand to the replay-prep view.
        self.out_cache_loc = torch.zeros(num_rows, dtype=torch.int64, device=device)
        self.runtime_out_cache_loc = torch.zeros_like(self.out_cache_loc)
        # The runtime batch carries its own host copy of the lengths; the view only
        # gets the pinned mirror when that one exists, which is how
        # ``needs_cpu_seq_lens`` reaches the backend.
        self.runtime_seq_lens_cpu = torch.full(
            (num_rows,), self.fill, dtype=torch.int64
        )
        self.runtime_seq_lens_sum = int(self.seq_lens_cpu.sum())
        self.buffers = SimpleNamespace(
            input_ids=self.input_ids,
            positions=self.positions,
            req_pool_indices=self.req_pool_indices,
            seq_lens=self.seq_lens,
            seq_lens_cpu=self.seq_lens_cpu,
            encoder_lens=None,
            mamba_track_indices=None,
        )
        self.batch = SimpleNamespace(
            batch_size=num_rows,
            forward_mode=ForwardMode.DECODE,
            seq_lens=self.seq_lens,
            seq_lens_cpu=self.seq_lens_cpu,
            req_pool_indices=self.req_pool_indices,
            out_cache_loc=self.out_cache_loc,
            positions=self.positions,
            extend_seq_lens=None,
            extend_seq_lens_cpu=None,
            extend_prefix_lens=None,
        )

    def step(self):
        """The region the graph records, in the order ``run_once`` records it."""
        self.backend.init_forward_metadata_in_graph(self.batch)
        return self.backend.forward_decode(
            self.q,
            self.k,
            self.v,
            self.layer,
            self.batch,
            dsa_index_q_fp8=self.index_q,
            dsa_index_weights=self.index_w,
            dsa_index_k_fp8=self.index_k.view(torch.float8_e4m3fn),
            dsa_index_k_scale=self.index_scale,
        )

    def capture(self):
        self.backend.init_cuda_graph_state(self.num_rows, self.num_rows)
        self.backend.init_forward_metadata_out_graph(self.batch, in_capture=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):  # kernels loaded, one-time setup paid, pre-capture
                torch.cuda.synchronize()
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        self.dense.capturing = True
        try:
            with torch.cuda.graph(self.graph, stream=stream):
                self.out = self.step()
        finally:
            self.dense.capturing = False
        # Hold the capture-time plan alive. Anything ``_init_dsa_metadata`` builds
        # outside the capture (the int32 copy of ``seq_lens`` the causal bound is
        # read from) is reached at replay through the address it had then, and if
        # that block were free the caching allocator could hand it to the next
        # out-of-graph copy and make a stale read look correct.
        self.captured_plan = self.backend.rows
        torch.cuda.synchronize()

    def load(self, seq_lens, req_pool_indices, out_cache_loc, index_k, index_scale, v):
        """Refresh the static buffers in place, as ``fill_from`` does per replay.

        The write locations go to both the buffer the recorded store reads and the
        runtime tensor the replay-prep view carries, so the step cannot disagree with
        itself about where it wrote.
        """
        self.seq_lens.copy_(seq_lens)
        self.seq_lens_cpu.copy_(seq_lens.detach().cpu())
        self.runtime_seq_lens_cpu.copy_(seq_lens)
        self.runtime_seq_lens_sum = int(seq_lens.sum())
        self.req_pool_indices.copy_(req_pool_indices)
        self.out_cache_loc.copy_(out_cache_loc)
        self.runtime_out_cache_loc.copy_(out_cache_loc)
        self.positions.copy_(seq_lens - 1)
        self.index_k.copy_(index_k)
        self.index_scale.copy_(index_scale)
        self.v.copy_(v)

    def replay_view(self):
        """The production replay view, rebuilt on every call.

        ``build_replay_fb_view`` combines the runner's static buffers — sliced, so
        those fields alias the storage the recorded work reads — with the per-step
        fields of the batch being replayed, which production hands over fresh every
        time: the runtime ``out_cache_loc`` (not the graph's copy of it),
        ``out_cache_loc_dsv4``, the host length mirror and ``spec_info``. A backend
        that translates or inspects write locations out of graph therefore sees this
        step's tensor, and anything it refreshes there is what the replay reads.
        """
        runtime_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            seq_lens_sum=self.runtime_seq_lens_sum,
            seq_lens_cpu=self.runtime_seq_lens_cpu,
            out_cache_loc=self.runtime_out_cache_loc,
            out_cache_loc_dsv4=None,
            spec_info=None,
        )
        return build_replay_fb_view(
            runtime_batch,
            self.buffers,
            self.num_rows,
            self.num_rows,
            self.num_rows,
            self.fill,
            ForwardMode.DECODE,
            False,
        )

    def replay(self):
        # Replay-prep is the same out-of-graph hook on a fresh view, in_capture=False;
        # a backend may refresh the storage the captured work reads right here.
        self.backend.init_forward_metadata_out_graph(self.replay_view())
        self.graph.replay()


@unittest.skipUnless(
    torch.cuda.is_available(), "recording a decode graph needs a CUDA device"
)
class TestRecordedDecodeGraph(unittest.TestCase):
    """Replays of one captured DSA decode step, against a direct reference."""

    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda")
        cls.pool = Mistral5DsaTokenToKVPool(
            size=POOL_SLOTS,
            dtype=torch.bfloat16,
            page_size=INDEX_PAGE,
            head_num=1,
            head_dim=HEAD_DIM,
            full_attention_layer_ids=[DSA_LAYER],
            device=str(cls.device),
            mamba_pool=None,
            mistral5_index_head_dim=INDEX_HEAD_DIM,
        )
        cls.table = _req_to_token(cls.device)
        cls.packed = cls.pool.get_index_k_packed_buffer(DSA_LAYER)
        cls.k_cache, cls.v_cache = cls.pool.get_kv_buffer(DSA_LAYER)
        _fill_caches(cls.packed, cls.k_cache, cls.v_cache)
        cls.pristine = (cls.packed.clone(), cls.k_cache.clone(), cls.v_cache.clone())
        cls.table_at_load = cls.table.clone()
        cls.dense = _StandInDense()
        cls.backend = B.create_mistral5_dsa_backend(
            _runner(cls.pool, cls.table, cls.device), cls.dense
        )
        if not isinstance(cls.backend, B.Mistral5DsaAttnBackend):
            raise AssertionError(f"the DSA factory returned {type(cls.backend)}")
        cls.mirror = _DsaGraphMirror(
            cls.backend, cls.dense, _layer(), cls.device, BATCH
        )
        cls.mirror.capture()

    def setUp(self):
        # No case inherits another's writes, whatever order they ran in.
        packed, k_cache, v_cache = self.pristine
        self.packed.copy_(packed)
        self.k_cache.copy_(k_cache)
        self.v_cache.copy_(v_cache)
        self.table.copy_(self.table_at_load)

    def _load_case(self, lengths, rows=(0, 1), seed=0, preset=False):
        """Point the static buffers at ``lengths``/``rows``; returns the write slots."""
        lens = torch.tensor(lengths, dtype=torch.int64)
        rows = torch.tensor(list(rows), dtype=torch.int64)
        # A decode step writes the token at position seq_len - 1 of its own row.
        locs = self.table.detach().cpu()[rows, lens - 1].to(torch.int64)
        codes, scales = _write_keys(BATCH)
        self.mirror.load(
            lens,
            rows,
            locs.to(self.device),
            codes.to(self.device),
            scales.to(self.device),
            _values(BATCH, seed).to(self.device),
        )
        if preset:
            _preset_slots(
                self.packed, self.k_cache, self.v_cache, locs, self.mirror.v
            )
        return locs

    def _assert_matches_reference(self, lengths, rows=(0, 1)):
        expected, gaps = _direct_reference(
            self.packed,
            self.table,
            self.v_cache,
            self.mirror.req_pool_indices,
            self.mirror.seq_lens,
            self.mirror.index_q,
            self.mirror.index_w,
        )
        self.assertGreaterEqual(
            int(gaps.min()), 1, "the fixture tied at a top-k boundary"
        )
        # forward_decode answers [rows, heads * dim], the way the attention module
        # consumes it; every query head of a row attended the same key set here.
        torch.testing.assert_close(
            self.mirror.out.clone().cpu().view(-1, HEADS, HEAD_DIM),
            expected,
            rtol=8e-3,  # a bf16 ulp of double rounding, not a fuzzy match
            atol=0,
            msg=lambda msg: f"replay of lengths={lengths} rows={rows}:\n{msg}",
        )

    def test_replay_after_lengths_change_in_place(self):
        """64 -> 65 across the index page, 2048 -> 2049 across top-k, a row grown to
        the model context, and one left at the padded dummy fill. No re-capture."""
        for seed, lengths in enumerate(CASES, start=1):
            with self.subTest(lengths=lengths):
                self._load_case(lengths, seed=seed)
                self.mirror.replay()
                self._assert_matches_reference(lengths)

    def test_replay_follows_swapped_requests_and_recycled_pages(self):
        """The gathered window has to come out of the live table, not capture time."""
        lengths = (TOPK + 1, 65)
        self._load_case(lengths, seed=21)
        self.mirror.replay()
        self._assert_matches_reference(lengths, rows=(0, 1))
        # Same lengths, requests re-numbered: row 0 now reads row 1's slots.
        self._load_case(lengths, rows=(1, 0), seed=22)
        self.mirror.replay()
        self._assert_matches_reference(lengths, rows=(1, 0))
        # Request 0's prefix handed over to another row's pages (what a radix hit
        # or a retraction restore looks like from here): whole pages move under a
        # length that did not change.
        _recycle(self.table)
        self._load_case(lengths, rows=(0, 1), seed=23)
        self.mirror.replay()
        self._assert_matches_reference(lengths, rows=(0, 1))

    def test_replay_writes_kv_and_index_keys_at_the_live_slots(self):
        """K, V, key bytes and key scale all move from the preset state to the payload,
        and the step's own attention saw what it wrote.

        The preset is what makes this an observation rather than a tautology: the
        attention key cache is zero and the payload key is zero, and an earlier case
        may have left the same bytes here, so the slots are first parked at the
        opposite of what the step writes (``_preset_slots``). The output check at the
        end is what makes the ordering an observation too: attention that ran before
        the store would have read the preset key and value, and nothing here
        replays a second step to hide that.
        """
        lengths = (65, TOPK + 1)
        locs = self._load_case(lengths, seed=31, preset=True)
        self.assertEqual(len(set(locs.tolist())), 2, "two rows wrote one slot")
        written_v = self.mirror.v.clone()
        written_codes = self.mirror.index_k.clone()
        written_scales = self.mirror.index_scale.clone()
        self.mirror.replay()
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(self.k_cache[locs].cpu(), torch.zeros_like(written_v.cpu())),
            "the recorded KV write did not zero the attention key of this step",
        )
        self.assertTrue(
            torch.equal(self.v_cache[locs].cpu(), written_v.cpu()),
            "the recorded KV write did not land on the slots of this step",
        )
        keys, scales = K.index_key_views(self.packed, index_head_dim=INDEX_HEAD_DIM)
        for row, slot in enumerate(locs.cpu().tolist()):
            page, offset = divmod(int(slot), INDEX_PAGE)
            with self.subTest(slot=slot):
                self.assertTrue(
                    torch.equal(keys[page, offset].cpu(), written_codes[row].cpu()),
                    "the index key was not stored at the slot this step wrote",
                )
                self.assertEqual(
                    float(scales[page, offset].cpu()), float(written_scales[row])
                )
        # Same step, same replay: the attention of this step has to be the one that
        # read the payload it just wrote, not the preset state still on those slots.
        self._assert_matches_reference(lengths)

    def test_replay_ran_recorded_work_after_the_runner_replay_prep(self):
        """The replay path is out-of-graph prep plus the recorded region, nothing else.

        Only the recorded calls are poisoned: a sound implementation may do real
        work in the replay-prep hook (refreshing the storage the graph reads), and
        this test must not reject it for that.
        """

        def prepared():
            return len(
                [c for c in self.dense.calls if c[0] == "out_graph" and not c[1]]
            )

        prep = [c for c in self.dense.calls if c[0] == "out_graph" and c[1] is True]
        self.assertEqual(len(prep), 1, "out-of-graph prep did not run once, at capture")
        self.assertFalse(prep[0][2], "out-of-graph prep ran inside the capture region")
        self.assertTrue(
            any(c[0] == "in_graph" and c[2] for c in self.dense.calls),
            "the in-graph hook was never recorded inside the capture",
        )
        self.assertTrue(
            any(c[0] == "init_cuda_graph_state" for c in self.dense.calls),
            "the backend was never asked for its graph state",
        )
        lengths = (TOPK + 1, 64)
        self._load_case(lengths, seed=41)
        before = prepared()

        def boom(*args, **kwargs):
            raise AssertionError("the replay called Python instead of the graph")

        self.backend.init_forward_metadata_in_graph = boom
        self.backend.forward_decode = boom
        try:
            self.mirror.replay()
        finally:
            del self.backend.init_forward_metadata_in_graph
            del self.backend.forward_decode
        self.assertEqual(
            prepared(),
            before + 1,
            "the replay did not run the out-of-graph prep the runner runs",
        )
        self._assert_matches_reference(lengths)


if __name__ == "__main__":
    unittest.main()
