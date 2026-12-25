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
"""CPU-only dispatch and page-mapping tests for the new b12x DSA indexer.

The peer patch owns the donor-side ``select``; these tests own the *contract the
backend keeps around it*: what it builds the page map out of, how it turns the
logical positions the indexer returns into physical KV slots, the per-row valid
counts and the ``-1`` tail, and -- the point of the whole exercise -- that a
replayed graph decode reads the *live* request table and lengths rather than the
dummy the capture saw. A deterministic fake indexer stands in for the donor (the
backend imports the real factory lazily in ``__init__``, so on CPU the peer
module is never imported); the fake scores the cache it is handed *through the
physical page table* and returns the causal top-k of that score, so the
assertions are about the mapping, not about the selection.

A request's physical layout is built the way the KV allocator actually hands out
memory: every 64-token page is one contiguous run of physical slots, but the
pages of one request can sit anywhere in the pool and arrive in any order (a
radix-cached prefix, a retraction restore, a re-numbered batch). So the tests
permute pages and check the transform follows the table, never an assumed flat
run -- and, cross-checked against the stock gathered selection, that the paged
addressing reaches exactly the bytes the flat gather does.
"""

import sys
import types
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import mistral5_dsa_backend as B
from sglang.srt.layers.attention import mistral5_dsa_kernels as K
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import MISTRAL5_DSA_INDEX_PAGE as PAGE
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import Mistral5DsaTokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

TOPK = 2048
HEAD_DIM = 128
N_HEADS = 4
DSA_LAYERS = [1, 3]
FIRST_SLOT = PAGE  # slots [0, page) are the pool's reserved padding page
TABLE_ROWS = 4
NPAGES = 8  # pages per request row
TABLE_WIDTH = NPAGES * PAGE
POOL_SIZE = FIRST_SLOT + TABLE_ROWS * TABLE_WIDTH + NPAGES * PAGE
# The permutation every mapping test uses: logical page ``c`` sits at physical
# page ``PERM[c]`` of its request's run, so no two consecutive logical pages are
# contiguous in slot space.
PERM = [5, 0, 3, 7, 1, 6, 2, 4]


def _text_config(topk=TOPK, head_dim=HEAD_DIM, n_heads=N_HEADS):
    return SimpleNamespace(
        model_type="mistral5_text",
        hidden_size=1024,
        head_dim=256,
        num_attention_heads=16,
        num_key_value_heads=1,
        index_n_heads=n_heads,
        index_head_dim=head_dim,
        index_topk=topk,
        indexer_norm_eps=1e-6,
    )


def _nano_config(text=None):
    text = _text_config() if text is None else text
    return SimpleNamespace(
        architectures=["Mistral5ForCausalLM"],
        model_type="mistral5",
        text_config=text,
        get_text_config=lambda: text,
    )


def _pool(layers=None, head_dim=HEAD_DIM, size=POOL_SIZE):
    return Mistral5DsaTokenToKVPool(
        size=size,
        dtype=torch.bfloat16,
        page_size=PAGE,
        head_num=1,
        head_dim=256,
        full_attention_layer_ids=layers if layers is not None else DSA_LAYERS,
        device="cpu",
        mamba_pool=None,
        mistral5_index_head_dim=head_dim,
    )


def _permuted_table(rows=TABLE_ROWS, perm=None):
    """Request ``r`` owns ``TABLE_WIDTH`` slots whose pages sit in ``perm`` order.

    Within a page the slots are contiguous (the allocator's page granularity);
    consecutive *logical* pages are not, which is the non-flat map the transform
    must follow rather than assume a flat run.
    """
    perm = PERM if perm is None else perm
    assert sorted(perm) == list(range(NPAGES))
    table = torch.zeros(rows, TABLE_WIDTH, dtype=torch.int64)
    for r in range(rows):
        run_low = FIRST_SLOT + r * TABLE_WIDTH
        for c in range(NPAGES):
            base = run_low + perm[c] * PAGE
            table[r, c * PAGE : (c + 1) * PAGE] = torch.arange(PAGE) + base
    return table


def _runner(pool, table, context_len=1 << 20, text=None, device="cpu"):
    text = _text_config() if text is None else text
    model_config = SimpleNamespace(
        hf_config=_nano_config(text=text),
        hf_text_config=text,
        dtype=torch.bfloat16,
        context_len=context_len,
        get_num_kv_heads=lambda tp: 1,
    )
    return SimpleNamespace(
        device=device,
        model_config=model_config,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str="auto",
        page_size=PAGE,
        token_to_kv_pool=pool,
        req_to_token_pool=SimpleNamespace(req_to_token=table),
        prefill_attention_backend_str="flashinfer",
    )


class _FakeDense:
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

    def shared_read_ends(self, forward_mode):
        return SharedReadEnds.IN_REPLAY

    @property
    def verify_mask(self):
        return None

    @property
    def data_type(self):
        return torch.bfloat16

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self.extends += 1
        return torch.zeros(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        self.decodes += 1
        return torch.zeros(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)


def _mode(extend, decode, verify=False):
    return SimpleNamespace(
        is_target_verify=lambda: verify,
        is_extend=lambda: extend,
        is_decode=lambda: decode,
    )


def _extend_batch(table, prefix_lens, extend_lens, req_rows=None):
    """An EXTEND batch: request ``r`` extends ``extend_lens[r]`` tokens."""
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    req_rows = list(range(len(prefix_lens))) if req_rows is None else req_rows
    positions, out = [], []
    for r, (p, e) in zip(req_rows, zip(prefix_lens, extend_lens)):
        positions.extend(range(p, p + e))
        out.extend(table[r, p : p + e].tolist())
    n = len(prefix_lens)
    return SimpleNamespace(
        batch_size=n,
        req_pool_indices=torch.tensor(req_rows, dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32),
        extend_seq_lens_cpu=list(extend_lens),
        extend_prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32),
        positions=torch.tensor(positions, dtype=torch.int64),
        out_cache_loc=torch.tensor(out, dtype=torch.int64),
        forward_mode=_mode(extend=True, decode=False),
    )


def _decode_batch(table, seq_lens, req_rows=None):
    """A DECODE batch: one row per request, reading the runner's live buffers."""
    n = len(seq_lens)
    req_rows = list(range(n)) if req_rows is None else req_rows
    return SimpleNamespace(
        batch_size=n,
        req_pool_indices=torch.tensor(req_rows, dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        extend_seq_lens=None,
        extend_seq_lens_cpu=None,
        extend_prefix_lens=None,
        positions=torch.tensor([s - 1 for s in seq_lens], dtype=torch.int64),
        out_cache_loc=torch.tensor(
            [table[req_rows[r], seq_lens[r] - 1] for r in range(n)], dtype=torch.int64
        ),
        forward_mode=_mode(extend=False, decode=True),
    )


def _layer(layer_id=DSA_LAYERS[0], head_dim=256):
    return SimpleNamespace(
        layer_id=layer_id,
        tp_q_head_num=16,
        tp_k_head_num=1,
        tp_v_head_num=1,
        head_dim=head_dim,
        qk_head_dim=head_dim,
        v_head_dim=head_dim,
        scaling=head_dim**-0.5,
        sliding_window_size=-1,
    )


def _q(num_rows):
    # A real FP8 query (1.0 in each head's first byte) and unit weights, so the
    # fake ranks on the cache it is handed rather than on a constant, and a
    # position's score is that key's first byte -- which the fixture makes unique.
    q = torch.zeros(num_rows, N_HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn)
    q.view(torch.uint8)[..., 0] = 0x38  # e4m3 1.0
    weights = torch.ones(num_rows, N_HEADS)
    return q, weights


class _FakeIndexer:
    """A deterministic stand-in for the donor ``select``.

    It scores the packed cache *through the physical page table* -- the exact
    bytes the backend will map its positions back through -- and returns the
    causal top-k of that score. That makes it a faithful oracle: the backend's
    slot mapping has to agree with the flat gather the stock selection performs
    on the same table, whatever permutation the pages arrived in.
    """

    def __init__(self, topk=TOPK, head_dim=HEAD_DIM):
        self.topk = topk
        self.head_dim = head_dim
        self.seen = []  # one dict per call, for inspection by the tests

    def _slots(self, page_table, rows):
        # Physical slot of every logical column of each row. A prefill page table
        # is a single stride-zero row; expand it to the query-row count, the same
        # expansion the interface says the adapter performs.
        if page_table.shape[0] == 1 and rows != 1:
            page_table = page_table.expand(rows, -1)
        cols = torch.arange(page_table.shape[1] * PAGE, dtype=torch.long)
        pages = page_table.to(torch.long)[:, cols // PAGE]
        return (pages * PAGE + (cols % PAGE)[None, :]).to(torch.int64)

    def select(
        self, *, q_fp8, weights, packed, page_table, lengths, mode, request_ids=None
    ):
        call = {
            "mode": mode,
            "shape": tuple(q_fp8.shape),
            "page_table": page_table.clone(),
            "lengths": lengths.clone(),
            "request_ids": None if request_ids is None else request_ids.clone(),
        }
        rows = q_fp8.shape[0]
        if mode == "prefill":
            assert page_table.shape[0] == 1 and rows >= 1, call
        elif mode == "decode":
            assert page_table.shape[0] == rows, call
        elif mode == "grouped":
            assert request_ids is not None and request_ids.shape[0] == rows, call
            page_table = page_table[request_ids.to(torch.long)]
        else:
            raise AssertionError(f"unexpected mode {mode!r}")
        self.seen.append(call)

        slots = self._slots(page_table, rows)
        out = torch.full((rows, self.topk), -1, dtype=torch.int32)
        for r in range(rows):
            width = min(int(lengths[r]), slots.shape[1])
            if width <= 0:
                continue
            keys, scales = K.gather_index_k(
                packed, slots[r, :width], index_head_dim=self.head_dim
            )
            scores = K.index_key_scores(
                q_fp8[r : r + 1], weights[r : r + 1], keys, scales
            )
            out[r] = K.causal_topk(scores, lengths[r : r + 1], self.topk)[0]
        return out


def _write_cache(pool, table, seed):
    """Store one distinct key per physical slot so any two slots differ in score."""
    packed = pool.get_index_k_packed_buffer(DSA_LAYERS[0])
    torch.manual_seed(seed)
    keys = torch.rand(TABLE_ROWS * TABLE_WIDTH, HEAD_DIM)
    keys += torch.arange(keys.shape[0]).view(-1, 1) / (keys.shape[0] * 8.0)
    for r in range(TABLE_ROWS):
        q_fp8, scale = K.quantize_fp8_pow2(
            keys[r * TABLE_WIDTH : (r + 1) * TABLE_WIDTH]
        )
        K.store_index_k(packed, table[r], q_fp8, scale, index_head_dim=HEAD_DIM)
    return packed


_PARALLEL = None


def setUpModule():
    global _PARALLEL
    _PARALLEL = patch.object(
        B, "get_parallel", new=lambda: SimpleNamespace(attn_tp_size=1, attn_tp_rank=0)
    )
    _PARALLEL.start()


def tearDownModule():
    _PARALLEL.stop()


class TestEligibility(unittest.TestCase):
    """``_new_b12x_indexer`` gates the donor by shape and device, and never calls
    the peer factory unless it will actually use it.

    The backend reaches the donor with ``from <package> import mistral5_b12x_index``,
    which resolves the *package attribute* -- so the stub is installed there, with
    ``patch.object(..., create=True)``. Manipulating ``sys.modules`` alone is not
    enough: a real adapter preloaded before these tests keeps the package
    attribute, and deleting the submodule entry would also make the CPU case pass
    for the wrong reason (an absent module rather than a refused device).
    """

    PACKAGE = "sglang.srt.layers.attention"
    NAME = "mistral5_b12x_index"

    def _stubbed(self, made=None, raiser=None):
        """Context manager: the package attribute is a stub, whatever was there."""
        stub = types.ModuleType(f"{self.PACKAGE}.{self.NAME}")
        stub.create_indexer = raiser or (lambda device: made)
        return patch.object(sys.modules[self.PACKAGE], self.NAME, stub, create=True)

    def test_cpu_device_is_not_eligible_and_never_calls_the_factory(self):
        def boom(device):
            raise AssertionError(f"factory called for {device}")

        runner = _runner(_pool(), _permuted_table(), device="cpu")
        # A real-looking adapter IS in place here; the device gate (untouched,
        # really asked) still refuses it, so a CPU build keeps the stock
        # selection without calling the factory at all.
        with self._stubbed(raiser=boom):
            self.assertIsNone(B._new_b12x_indexer(runner, _text_config()))

    def _cuda_runner(self, text=None, page_size=PAGE):
        runner = _runner(_pool(), _permuted_table(), device="cuda:0", text=text)
        runner.page_size = page_size
        return runner

    def _sm120(self):
        """Pretend the cuda device this box lacks is an SM120 one."""
        return patch.object(B, "_sm120_device", new=lambda d: str(d) == "cuda:0")

    def test_eligible_shape_builds_donor_once(self):
        sentinel = object()
        with self._stubbed(made=sentinel), self._sm120():
            self.assertIs(
                B._new_b12x_indexer(self._cuda_runner(), _text_config()), sentinel
            )

    def test_factory_returning_none_keeps_baseline(self):
        with self._stubbed(made=None), self._sm120():
            self.assertIsNone(B._new_b12x_indexer(self._cuda_runner(), _text_config()))

    def test_factory_error_is_not_swallowed(self):
        def boom(device):
            raise RuntimeError("donor too old")

        with self._stubbed(raiser=boom), self._sm120():
            with self.assertRaisesRegex(RuntimeError, "donor too old"):
                B._new_b12x_indexer(self._cuda_runner(), _text_config())

    def _refused(self, text=None, page_size=PAGE, tp=1, device="cuda:0"):
        runner = self._cuda_runner(text=text, page_size=page_size)
        runner.device = device
        with (
            self._stubbed(made=object()),
            self._sm120(),
            patch.object(
                B,
                "get_parallel",
                new=lambda: SimpleNamespace(attn_tp_size=tp, attn_tp_rank=0),
            ),
        ):
            return B._new_b12x_indexer(runner, text or _text_config())

    def test_off_shape_configs_keep_baseline(self):
        for label, kwargs in {
            "topk": {"text": _text_config(topk=1024)},
            "head_dim": {"text": _text_config(head_dim=64)},
            "heads": {"text": _text_config(n_heads=8)},
            "page": {"page_size": 32},
            "tp2": {"tp": 2},
            "cpu": {"device": "cpu"},
        }.items():
            with self.subTest(label):
                self.assertIsNone(self._refused(**kwargs))


class _MappingBase(unittest.TestCase):
    """Shared fixture + slot/valid assertions for the mapping tests."""

    seed = 1

    def setUp(self):
        self.pool = _pool()
        self.table = _permuted_table()
        self.runner = _runner(self.pool, self.table)
        self.backend = B.Mistral5DsaAttnBackend(self.runner, _FakeDense())
        self.layer = _layer()
        self.packed = _write_cache(self.pool, self.table, self.seed)
        self.fake = _FakeIndexer()
        self.backend._b12x = self.fake

    def _stock_slots(self, batch, rows, width, num_rows):
        """The gathered FP32 selection -- the reference the b12x map is held to."""
        self.backend._b12x = None
        try:
            q, w = _q(num_rows)
            return self.backend._select_slots(self.layer, batch, q, w, rows, width)
        finally:
            self.backend._b12x = self.fake

    def _slots_in_own_run(self, batch, slots, valid, flat_rows=None):
        """Every kept slot is a physical slot of *its own* request's live run."""
        if flat_rows is None:
            flat_rows = batch.req_pool_indices.to(torch.long)
        for r in range(slots.shape[0]):
            req = int(flat_rows[r])
            n = int(valid[r])
            for pos in slots[r, :n].tolist():
                self.assertTrue(
                    bool((self.table[req] == pos).any()),
                    f"row {r} (request {req}) selected a foreign slot {pos}",
                )
            self.assertTrue(bool((slots[r, n:] == -1).all()), "tail not -1")

    def _compare_to_stock(self, batch, slots, valid):
        stock_slots, stock_valid = self._stock_slots(
            batch, self.backend.rows, self.backend.score_width_step, slots.shape[0]
        )
        self.assertTrue(torch.equal(valid, stock_valid), "valid counts moved")
        for r in range(slots.shape[0]):
            n = int(valid[r])
            # Physical-slot *set* per row: the paged addressing and the flat gather
            # must reach the same bytes, or the b12x map has drifted off the table.
            self.assertEqual(
                sorted(slots[r, :n].tolist()),
                sorted(stock_slots[r, :n].tolist()),
                f"row {r}: paged and flat selections disagree on physical slots",
            )


class TestEagerMapping(_MappingBase):
    def test_mapping_needs_no_host_length_mirror(self):
        """Without ``seq_lens_cpu`` the page bound still comes from the device.

        The host mirror only ever *narrows* the page map; the live bound is the
        causal length itself, so dropping the mirror after the plan must not move
        the selection -- and must not cost a scalar read per group, which on CUDA
        would be a sync per DSA layer.
        """
        batch = _extend_batch(self.table, [0, 130], [70, 20])
        self.backend._init_dsa_metadata(batch)
        q, w = _q(batch.positions.numel())
        with_host = self.backend._select_slots(
            self.layer,
            batch,
            q,
            w,
            self.backend.rows,
            self.backend.score_width_step,
        )
        batch.seq_lens_cpu = None  # an eager pass that only has GPU state
        self.fake.seen.clear()

        def _no_sync(self_tensor):
            raise AssertionError("read a device scalar while planning the page map")

        with patch.object(torch.Tensor, "item", _no_sync):
            without_host = self.backend._select_slots(
                self.layer,
                batch,
                q,
                w,
                self.backend.rows,
                self.backend.score_width_step,
            )
        self.assertTrue(torch.equal(with_host[0], without_host[0]), "mapping moved")
        self.assertTrue(torch.equal(with_host[1], without_host[1]), "valids moved")

    def test_extend_grouped_uses_prefill_mode_per_request(self):
        batch = _extend_batch(self.table, [0, 130], [70, 20])
        self.backend._init_dsa_metadata(batch)
        q, w = _q(batch.positions.numel())
        slots, valid = self.backend._select_slots(
            self.layer, batch, q, w, self.backend.rows, self.backend.score_width_step
        )
        # One prefill call per request, each with its own [1,N] page table narrowed
        # to that request's page-rounded active length (no full query x context).
        self.assertEqual([c["mode"] for c in self.fake.seen], ["prefill", "prefill"])
        for call, seq_len in zip(self.fake.seen, [70, 150]):
            self.assertEqual(tuple(call["page_table"].shape), (1, -(-seq_len // PAGE)))
            self.assertTrue(bool((call["page_table"] != 0).all()))
        # valid is per query row (causal length clipped to topk); all rows here are
        # under topk, so each keeps its own causal length and the tail is -1.
        self.assertEqual(tuple(valid.shape), (90,))
        self.assertTrue(
            torch.equal(valid, self.backend.rows.context_lens.to(torch.int32))
        )
        flat_rows = self.backend.rows.requests.to(torch.long)
        self._slots_in_own_run(batch, slots, valid, flat_rows=flat_rows)
        self._compare_to_stock(batch, slots, valid)

    def test_decode_uses_decode_mode_with_live_page_map(self):
        batch = _decode_batch(self.table, [200, 300, 512])
        self.backend._init_dsa_metadata(batch)
        q, w = _q(3)
        slots, valid = self.backend._select_slots(
            self.layer, batch, q, w, self.backend.rows, self.backend.score_width_step
        )
        self.assertEqual(self.fake.seen[0]["mode"], "decode")
        # The [R,N] page map is the physical pages of each request's own table row.
        pt = self.fake.seen[0]["page_table"]
        self.assertEqual(pt.shape[0], 3)
        for r, length in enumerate([200, 300, 512]):
            expect = (self.table[r, : pt.shape[1] * PAGE : PAGE] // PAGE).to(
                torch.int32
            )
            n = -(-length // PAGE)
            self.assertTrue(bool((pt[r, :n] == expect[:n]).all()))
        self.assertEqual(valid.tolist(), [200, 300, 512])
        self._slots_in_own_run(batch, slots, valid)
        self._compare_to_stock(batch, slots, valid)

    def test_selection_above_topk_sheds_to_index_topk(self):
        """A row past top-k keeps exactly ``index_topk`` keys, -1-padded, mapped
        through the live page table. Nano's real rows exceed 2048, which this
        fixture cannot reach, so top-k is lowered to a width it can exceed; the
        mapping under test is identical."""
        self.backend.index_topk = 4
        self.fake.topk = 4
        batch = _decode_batch(self.table, [200, 300, 512])
        self.backend._init_dsa_metadata(batch)
        q, w = _q(3)
        slots, valid = self.backend._select_slots(
            self.layer, batch, q, w, self.backend.rows, self.backend.score_width_step
        )
        self.assertEqual(valid.tolist(), [4, 4, 4])
        self.assertTrue(bool((slots[:, :4] >= 0).all()), "fewer than top-k kept")
        self.assertTrue(bool((slots[:, 4:] == -1).all()), "tail not -1 after the shed")
        # The shed survivors still come from each row's own live slot run.
        self._slots_in_own_run(batch, slots, valid)


class TestCapturedDecodeLiveState(_MappingBase):
    """A captured decode reads the runner's buffers at replay, not a snapshot."""

    def setUp(self):
        super().setUp()
        # The captured plan prices the whole table and goes paged; on CPU the
        # in-capture flag drives that branch (no CUDA stream is being captured).
        self.batch = _decode_batch(self.table, [50, 60, 70])
        self.backend._init_dsa_metadata(self.batch, in_capture=True)

    def test_captured_plan_skips_legacy_scratch(self):
        self.assertTrue(self.backend._paged_decode_step)
        # b12x ranks inside the indexer, so the FP32 score scratch is never built.
        self.assertIsNone(self.backend._index_scratch)

    def test_select_follows_a_length_written_in_place(self):
        q, w = _q(3)
        self.backend._select_slots(
            self.layer,
            self.batch,
            q,
            w,
            self.backend.rows,
            self.backend.score_width_step,
        )
        # Replaying updates seq_lens in the same buffer; the next select must see
        # the new length, not the value the capture baked.
        self.batch.seq_lens[1] = 400
        self.backend._init_dsa_metadata(self.batch, in_capture=True)
        # The plan's causal lengths must still alias the runner's own buffer.
        self.assertIs(self.backend.rows.context_lens, self.batch.seq_lens)
        self.backend._select_slots(
            self.layer,
            self.batch,
            q,
            w,
            self.backend.rows,
            self.backend.score_width_step,
        )
        self.assertEqual(self.fake.seen[-1]["lengths"].tolist(), [50, 400, 70])

    def test_select_follows_a_permuted_or_moved_request_row(self):
        q, w = _q(3)
        # The runner re-points the batch at other table rows (a re-numbered batch,
        # a restored request) by writing req_pool_indices in place.
        self.batch.req_pool_indices.copy_(torch.tensor([2, 0, 1], dtype=torch.int64))
        self.backend._init_dsa_metadata(self.batch, in_capture=True)
        self.backend._select_slots(
            self.layer,
            self.batch,
            q,
            w,
            self.backend.rows,
            self.backend.score_width_step,
        )
        pt = self.fake.seen[-1]["page_table"]
        for r, table_row in enumerate([2, 0, 1]):
            live = -(-int(self.batch.seq_lens[r]) // PAGE)
            expect = (self.table[table_row, : pt.shape[1] * PAGE : PAGE] // PAGE).to(
                torch.int32
            )
            self.assertTrue(
                bool((pt[r, :live] == expect[:live]).all()),
                f"row {r} did not follow the live request mapping",
            )
            self.assertTrue(
                bool((pt[r, live:] == 0).all()),
                f"row {r} left past-length pages unsanitized",
            )

    def test_partial_and_short_rows_sanitize_unused_pages(self):
        # A row whose length is not a page multiple keeps its (partial) pages up to
        # the bound and zeroes the rest; a short row zeroes everything past page 0.
        self.batch.seq_lens.copy_(torch.tensor([64, 65, 1], dtype=torch.int32))
        self.backend._init_dsa_metadata(self.batch, in_capture=True)
        q, w = _q(3)
        self.backend._select_slots(
            self.layer,
            self.batch,
            q,
            w,
            self.backend.rows,
            self.backend.score_width_step,
        )
        pt = self.fake.seen[-1]["page_table"]
        # lengths [64,65,1] -> live pages [1,2,1]; the rest is the reserved page.
        self.assertEqual(
            [int((pt[r] != 0).sum()) for r in range(3)],
            [1, 2, 1],
            f"unused page entries not sanitized: {pt.tolist()}",
        )

    def test_eager_decode_selects_through_b12x_without_writing_kv(self):
        # Dispatch at the top of ``_select_slots`` routes a decode step to b12x, and
        # selection is read-only -- it never re-writes KV or the index cache.
        calls = {"kv": 0, "idx": 0}
        real_kv, real_idx = self.pool.set_kv_buffer, self.pool.set_index_k
        self.pool.set_kv_buffer = lambda *a, **k: calls.__setitem__(
            "kv", calls["kv"] + 1
        )
        self.pool.set_index_k = lambda *a, **k: calls.__setitem__(
            "idx", calls["idx"] + 1
        )
        try:
            batch = _decode_batch(self.table, [300, 200, 512])
            self.backend._init_dsa_metadata(batch)
            q, w = _q(3)
            slots, valid = self.backend._select_slots(
                self.layer,
                batch,
                q,
                w,
                self.backend.rows,
                self.backend.score_width_step,
            )
        finally:
            self.pool.set_kv_buffer, self.pool.set_index_k = real_kv, real_idx
        self.assertEqual(self.fake.seen[-1]["mode"], "decode")
        self.assertEqual(calls, {"kv": 0, "idx": 0})
        self.assertEqual(valid.tolist(), [300, 200, 512])
        self._slots_in_own_run(batch, slots, valid)

    def test_captured_extend_keeps_the_gathered_path(self):
        # An EXTEND step *inside a graph capture* must not switch to b12x (the donor
        # prefill kernel is not built for a piecewise segment); the plan stays on
        # the existing gathered path. Decode is unaffected by capture.
        batch = _extend_batch(self.table, [0, 130], [70, 20])
        with (
            patch.object(torch.cuda, "is_available", lambda: True),
            patch.object(torch.cuda, "is_current_stream_capturing", lambda: True),
        ):
            self.backend._init_dsa_metadata(batch)
            q, w = _q(batch.positions.numel())
            self.backend._select_slots(
                self.layer,
                batch,
                q,
                w,
                self.backend.rows,
                self.backend.score_width_step,
            )
        self.assertEqual(self.fake.seen, [], "captured extend wrongly used b12x")


class TestPartialFinalPageRegression(unittest.TestCase):
    """A row's last PARTIAL page survives a request table that is not page-wide.

    The review's reproduction: a configured context of 2080 (so the step's
    page-rounded width is 2112) against a ``req_to_token`` 2084 columns wide --
    base context + 4, itself not a page multiple -- and one request at
    ``seq_len=2066``: a 2065-token cached prefix plus one new token, so the step
    is above top-2048 and must select. The window clamps to 2084, giving 33 page
    columns whose last covers logical 2048..2083, live only through 2065. Bound
    that by *flooring* the width and the final page becomes the reserved page 0,
    so the row's 18 best keys vanish; bound it by *ceiling* the live length and
    all 18 survive. The physical pages are permuted (and shared with a second
    row), so what is asserted is membership of the real table's slots, not of an
    assumed flat run.
    """

    CONTEXT = 2080
    WIDTH = 2084
    SEQ_LEN = 2066
    PREFIX = 2065
    ROW = 1
    HOT = 18  # the live keys of the final partial page
    SHORT = 1400  # the other request: below top-k, so it keeps every causal key
    SHARED = 8  # physical pages the two requests share (a radix prefix)

    def _table(self, perm):
        """Two requests over ``perm``uted physical pages, sharing their first pages.

        Row ``ROW`` is the reproducing request: 33 logical pages, the last one
        partial. Row ``1 - ROW`` shares its first ``SHARED`` physical pages (the
        prefix a radix cache handed over) and then continues onto pages of its
        own, so neither row's page map is a flat run and neither is the other's.
        """
        table = torch.zeros(2, self.WIDTH, dtype=torch.int64)
        npages = -(-self.WIDTH // PAGE)
        spare = [p for p in range(npages, npages + npages) if p not in perm]
        for r in (0, 1):
            for c in range(npages):
                stop = min((c + 1) * PAGE, self.WIDTH)
                phys = perm[c] if (r == self.ROW or c < self.SHARED) else spare[c]
                table[r, c * PAGE : stop] = (
                    torch.arange(stop - c * PAGE) + FIRST_SLOT + phys * PAGE
                )
        return table

    def _select(self, perm):
        table = self._table(perm)
        pool = _pool(size=4288)
        packed = pool.get_index_k_packed_buffer(DSA_LAYERS[0])
        # Every stored key scores 1 except this request's final partial page, which
        # scores 8 -- so top-2048 must keep all of those and may shed only plain
        # keys, and any key that vanishes was read from the wrong page.
        keys = torch.ones(packed.shape[0] * PAGE, HEAD_DIM)
        hot = table[self.ROW, self.SEQ_LEN - self.HOT : self.SEQ_LEN]
        keys[hot] = 8.0
        q_fp8, scale = K.quantize_fp8_pow2(keys)
        K.store_index_k(
            packed,
            torch.arange(packed.shape[0] * PAGE, dtype=torch.int64),
            q_fp8,
            scale,
            index_head_dim=HEAD_DIM,
        )
        backend = B.Mistral5DsaAttnBackend(
            _runner(pool, table, context_len=self.CONTEXT), _FakeDense()
        )
        backend._b12x = _FakeIndexer()
        batch = _extend_batch(
            table,
            [self.PREFIX, self.SHORT - 1],
            [1, 1],
            req_rows=[self.ROW, 1 - self.ROW],
        )
        backend._init_dsa_metadata(batch)
        self.assertTrue(backend.is_sparse, "fixture is not above the top-k threshold")
        q, w = _q(2)
        slots, valid = backend._select_slots(
            _layer(), batch, q, w, backend.rows, backend.score_width_step
        )
        # The long row kept top-k and every hot key; the short one kept exactly its
        # own causal set -- independent per-row lengths through one shared table.
        self.assertEqual(valid.tolist(), [TOPK, self.SHORT])
        expect = set(hot.tolist())
        long_row = 0  # the batch lists the reproducing request first
        got = set(int(v) for v in slots[long_row, : int(valid[long_row])] if v >= 0)
        self.assertEqual(
            expect - got,
            set(),
            "the last partial page's keys vanished from the selection",
        )
        # And the page map said so: one row per request, 33 columns for the long one
        # and ceil(short/64) for the short one, the long one's last column the
        # physical page the table really points at (33 for a flat run).
        longs = [c for c in backend._b12x.seen if c["lengths"][0] == self.SEQ_LEN]
        self.assertEqual(len(longs), 1, "the long request did not get its own call")
        pt = longs[0]["page_table"]
        npages = -(-self.WIDTH // PAGE)
        self.assertEqual(tuple(pt.shape), (1, npages))
        self.assertEqual(int(pt[0, -1]), (FIRST_SLOT + perm[npages - 1] * PAGE) // PAGE)
        self.assertTrue(
            bool((pt != 0).all()), "a live (or partial) page was sanitized away"
        )
        # The short request's map shares the long one's prefix pages and is bounded
        # by its own length, not the batch's.
        short_pt = [
            c["page_table"]
            for c in backend._b12x.seen
            if c["lengths"][0] != self.SEQ_LEN
        ][0]
        self.assertEqual(tuple(short_pt.shape), (1, -(-self.SHORT // PAGE)))
        self.assertTrue(
            bool((short_pt[0, : self.SHARED] == pt[0, : self.SHARED]).all()),
            "a shared prefix page did not map to the same physical page",
        )
        # The stock gathered selection agrees (it never had a page boundary to get
        # wrong), which is what makes this a mapping regression and not a different
        # rule.
        backend._b12x = None
        stock_slots, stock_valid = backend._select_slots(
            _layer(), batch, q, w, backend.rows, backend.score_width_step
        )
        self.assertTrue(torch.equal(valid, stock_valid))
        self.assertEqual(
            expect - set(int(v) for v in stock_slots[long_row] if v >= 0), set()
        )

    def test_flat_run_keeps_the_partial_final_page(self):
        self._select(list(range(-(-self.WIDTH // PAGE))))

    def test_permuted_pages_keep_the_partial_final_page(self):
        npages = -(-self.WIDTH // PAGE)
        perm = list(range(1, npages)) + [0]  # the flat case's last page moves first
        self._select(perm)

    def test_scrambled_pages_keep_the_partial_final_page(self):
        npages = -(-self.WIDTH // PAGE)
        perm = list(reversed(range(npages)))
        self._select(perm)


class TestBackendWiring(unittest.TestCase):
    def test_cpu_build_initializes_no_indexer(self):
        # Device is CPU, so the constructor's eligibility probe returns None and
        # every stock selection path stays in force -- the peer patch is optional.
        backend = B.Mistral5DsaAttnBackend(
            _runner(_pool(), _permuted_table()), _FakeDense()
        )
        self.assertIsNone(backend._b12x)


class TestTargetVerifyRefusalUnchanged(unittest.TestCase):
    def test_target_verify_still_raises(self):
        backend = B.Mistral5DsaAttnBackend(
            _runner(_pool(), _permuted_table()), _FakeDense()
        )
        backend._b12x = _FakeIndexer()  # eligibility would not gate the refusal
        batch = _decode_batch(_permuted_table(), [10])
        batch.forward_mode = _mode(extend=False, decode=False, verify=True)
        with self.assertRaisesRegex(NotImplementedError, "target-verify"):
            backend._init_dsa_metadata(batch)


class TestBundledW4Verify(_MappingBase):
    """The native bundled W4 route reads live verify rows at capture and replay."""

    def setUp(self):
        super().setUp()
        # Supply only the launch facts unavailable on this CPU fixture. The
        # planner itself must establish the successful W4 route below.
        self.backend._b12x_bundled = True
        self.backend._dense_verify_prep_is_dead = True
        self.backend.is_fp8_kv = True
        self.assertEqual(self.backend.page_size, PAGE)

    def _verify_batch(self, req_rows=(2, 0, 3), seq_lens=(0, 60, 62), positions=None):
        if positions is None:
            positions = (0, 1, 2, 3, 60, 61, 62, 63, 62, 63, 64, 65)
        batch = _decode_batch(self.table, seq_lens, req_rows)
        batch.positions = torch.tensor(positions, dtype=torch.int64)
        query_rows = torch.tensor(req_rows, dtype=torch.long).repeat_interleave(4)
        batch.out_cache_loc = self.table[query_rows, batch.positions].to(torch.int64)
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.spec_info = SimpleNamespace(
            draft_token_num=4, topk=1, ragged_verify_layout=None
        )
        return batch

    def _plan_verify(
        self, batch, in_capture, draft_revision=None, target_revision=None
    ):
        spec = SimpleNamespace(speculative_draft_model_revision=draft_revision)
        model = SimpleNamespace(revision=target_revision)
        with (
            patch.object(B, "get_spec", return_value=spec),
            patch.object(B, "get_model", return_value=model),
        ):
            self.backend.init_forward_metadata_out_graph(batch, in_capture=in_capture)

    def _expected_bounds(self, batch, width):
        bounds = (batch.positions + 1).to(torch.int32)
        bounds.masked_fill_(batch.req_pool_indices.repeat_interleave(4) == 0, 0)
        physical_width = min(width, self.table.shape[1], self.packed.shape[0] * PAGE)
        return bounds.clamp(max=physical_width)

    def _check_selection(self, batch, slots, valid, bounds, width):
        """Check the call and physical slots without backend mapping helpers."""
        self.assertEqual(len(self.fake.seen), 1)
        call = self.fake.seen[0]
        num_requests = batch.req_pool_indices.shape[0]
        expected_ids = torch.arange(num_requests, dtype=torch.int32).repeat_interleave(
            4
        )
        self.assertEqual(call["mode"], "grouped")
        self.assertEqual(call["shape"], (bounds.shape[0], 4, HEAD_DIM))
        self.assertTrue(torch.equal(call["request_ids"], expected_ids))
        self.assertTrue(torch.equal(call["lengths"], bounds))

        page_width = min(width, self.table.shape[1], self.packed.shape[0] * PAGE)
        expected_pages = torch.zeros(
            (num_requests, page_width // PAGE), dtype=torch.int32
        )
        for request, pool in enumerate(batch.req_pool_indices.tolist()):
            max_bound = int(bounds[request * 4 : (request + 1) * 4].max())
            for page in range((max_bound + PAGE - 1) // PAGE):
                expected_pages[request, page] = (
                    int(self.table[pool, page * PAGE]) // PAGE
                )
        self.assertTrue(
            torch.equal(call["page_table"], expected_pages),
            f"page map != live table: {call['page_table']} != {expected_pages}",
        )

        # Every bound in this fixture is below top-k, so every causal slot must
        # survive. Compare sets directly with the original request-table rows.
        self.assertEqual(valid.tolist(), bounds.tolist())
        for row, bound in enumerate(bounds.tolist()):
            pool = int(batch.req_pool_indices[row // 4])
            expected = set(self.table[pool, :bound].tolist())
            actual = {int(slot) for slot in slots[row, :bound].tolist() if slot >= 0}
            self.assertEqual(actual, expected, f"row {row} physical slot membership")
            self.assertEqual(len(actual), bound)
            self.assertTrue(bool((slots[row, :bound] >= 0).all()))
            self.assertTrue(bool((slots[row, bound:] == -1).all()))
            if bound == 1:
                # Position zero is a real key, not a padding sentinel.
                self.assertEqual(int(slots[row, 0]), int(self.table[pool, 0]))

    def test_grouped_w4_live_mapping_and_replay(self):
        for revision in (None, "native-rev"):
            with self.subTest(revision=revision):
                batch = self._verify_batch()
                self._plan_verify(batch, True, revision, revision)
                self.assertTrue(self.backend._verify_plan)
                self.assertTrue(self.backend._verify_b12x_w4)
                recorded_rows = self.backend.rows
                recorded_lengths = recorded_rows.context_lens
                recorded_length_ptr = recorded_lengths.data_ptr()
                recorded_request_ptr = recorded_rows.requests.data_ptr()
                recorded_width = self.backend.score_width_step
                bounds = self._expected_bounds(batch, recorded_width)
                self.assertEqual(recorded_rows.context_lens.tolist(), bounds.tolist())
                q, w = _q(bounds.shape[0])

                self.fake.seen.clear()
                slots, valid = self.backend._select_slots(
                    self.layer, batch, q, w, recorded_rows, recorded_width
                )
                # Use the full fixture table as the page-map oracle; the
                # planner's recorded width must not narrow this assertion.
                self._check_selection(batch, slots, valid, bounds, self.table.shape[1])

                # Keep the growing chain at 126..129. Move padding from compact
                # row 1 to row 2: the former padding row is live with the
                # shortened remapped chain, and the former live row is padded.
                batch.req_pool_indices.copy_(torch.tensor([3, 2, 0], dtype=torch.int64))
                batch.seq_lens.copy_(torch.tensor([126, 20, 60], dtype=torch.int32))
                batch.seq_lens_cpu.copy_(batch.seq_lens)
                batch.positions.copy_(
                    torch.tensor(
                        [126, 127, 128, 129, 20, 21, 22, 23, 60, 61, 62, 63],
                        dtype=torch.int64,
                    )
                )
                query_rows = torch.tensor(
                    [3, 2, 0], dtype=torch.long
                ).repeat_interleave(4)
                batch.out_cache_loc.copy_(
                    self.table[query_rows, batch.positions].to(torch.int64)
                )
                self._plan_verify(batch, False, revision, revision)
                replay_bounds = self._expected_bounds(
                    batch, self.backend.score_width_step
                )
                # Recorded kernels retain these rows; replan must refresh their
                # length storage in place, not replace it with a fresh tensor.
                self.assertIs(self.backend.rows.context_lens, recorded_lengths)
                self.assertIs(recorded_rows.context_lens, recorded_lengths)
                self.assertEqual(
                    self.backend.rows.context_lens.data_ptr(), recorded_length_ptr
                )
                self.assertEqual(
                    recorded_rows.context_lens.data_ptr(), recorded_length_ptr
                )
                self.assertEqual(
                    recorded_rows.requests.data_ptr(), recorded_request_ptr
                )
                self.assertEqual(
                    self.backend.rows.requests.data_ptr(), recorded_request_ptr
                )
                self.assertEqual(
                    recorded_rows.context_lens.tolist(), replay_bounds.tolist()
                )
                self.fake.seen.clear()
                slots, valid = self.backend._select_slots(
                    self.layer, batch, q, w, recorded_rows, recorded_width
                )
                self._check_selection(
                    batch, slots, valid, replay_bounds, recorded_width
                )
                # Row 1 was padded at capture and is live now; row 2 was live
                # at capture and is padding now with nonzero positions.
                self.assertEqual(valid[4:8].tolist(), [21, 22, 23, 24])
                self.assertEqual(valid[8:].tolist(), [0, 0, 0, 0])
                self.assertTrue(bool((slots[8:] == -1).all()))
                growing_pool = int(batch.req_pool_indices[0])
                for row in range(4):
                    self.assertIn(
                        int(self.table[growing_pool, 126 + row]),
                        set(slots[row, : int(replay_bounds[row])].tolist()),
                    )

    def test_refusals_do_not_fall_back_to_stock(self):
        self._plan_verify(self._verify_batch(), True)
        rows = self.backend.rows
        width = self.backend.score_width_step
        q, w = _q(12)
        cases = [
            ("pins", None),
            ("tree", None),
            ("ragged", None),
            ("row-product", None),
            ("width", None),
            ("dense-prep", "_dense_verify_prep_is_dead"),
            ("bf16-kv", "is_fp8_kv"),
        ]
        for label, attr in cases:
            with (
                self.subTest(label=label),
                patch.object(self.backend, attr, False) if attr else nullcontext(),
            ):
                batch = self._verify_batch()
                draft_revision = target_revision = None
                if label == "pins":
                    draft_revision, target_revision = "draft", "target"
                elif label == "tree":
                    batch.spec_info.topk = 2
                elif label == "ragged":
                    batch.spec_info.ragged_verify_layout = object()
                elif label == "row-product":
                    batch.positions = batch.positions[:-1]
                    batch.out_cache_loc = batch.out_cache_loc[:-1]
                elif label == "width":
                    batch.spec_info.draft_token_num = 3
                    batch.positions = batch.positions[:9]
                    batch.out_cache_loc = batch.out_cache_loc[:-3]
                self.fake.seen.clear()
                with self.assertRaises(NotImplementedError):
                    self._plan_verify(batch, False, draft_revision, target_revision)
                self.assertFalse(self.backend._verify_b12x_w4)
                with self.assertRaisesRegex(
                    NotImplementedError, "no eligible bundled W4 b12x route"
                ):
                    self.backend._select_slots(self.layer, batch, q, w, rows, width)
                self.assertEqual(self.fake.seen, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
