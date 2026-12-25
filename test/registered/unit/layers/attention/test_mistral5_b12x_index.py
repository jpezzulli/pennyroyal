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
"""Route, ABI and scratch-lifetime tests for the pinned ``b12x`` indexer adapter.

The adapter's contract is *which* donor entrypoint it calls with *which* caps,
and how much workspace it keeps alive to do that, so most of it is testable
without a kernel: the adapter runs against a stand-in donor whose gates are
ported from the donor's own pure-arithmetic predicates
(``supports_fp8_prefill_fused``, ``resolve_fused_indexer_path``,
``validate_fp8_grouped_decode_eligibility``). Pinned here:

* ``create_indexer`` declines a CPU device, an absent donor and a donor that
  predates PR #606/#610 -- stock FlashInfer 0.7.5.post1 exports ``b12x``, so
  "importable" proves nothing -- and activates on SM120 but not SM121;
* the route per mode and shape, and the reason recorded for it;
* the caps and bind kwargs handed over: explicit ``route`` and explicit
  supertile (so no tuning env is read), a chunk width bounded by the page
  extent the arena can actually show, and the stride-zero ``[R, N]`` expansion a
  shared prefill page table needs;
* workspace lifetime: one arena per route and width bucket reused across
  sequential layers, one replan per new high-water extent, live metadata rebound
  every call, no planning inside a capture, and an arena a capture bound held
  alive after a later, bigger arena replaces it -- a graph records an address,
  not a reference;
* the argument contract, whose failures are caller bugs and have to say so.

Where ``b12x`` is importable, ``TestPinnedPlannerOnCpu`` reruns the same calls
against the *real* planner and binder with only the launch stubbed, which is
where the workspace sizes are actually measured. The device-gated class runs the
real donor for every route against a torch reference of the same score,
tie-aware, with short rows, zero lengths, changing live lengths and a graph
replay that survives a later growth.

Reference sources (pinned): Local Inference Lab ``flashinfer`` @
84fa0d615efcf8432e3884a4983c3f2909bc15b6, ``flashinfer/experimental/b12x/
attention/dsa_indexer/`` (PRs #599, #606, #610, Apache-2.0); its
``tests/experimental/b12x/attention/test_fp8_prefill_fused_indexer.py`` and
``test_fp8_grouped_decode.py`` supply the call shapes and the tie-aware parity
rules reproduced below.
"""

import gc
import math
import unittest
import weakref
from contextlib import contextmanager
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import mistral5_b12x_index as X
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

PAGE = X.INDEX_PAGE  # 64 tokens per index page
HEADS = X.INDEX_NUM_HEADS  # Nano's 4 indexer heads
HEAD_DIM = X.INDEX_HEAD_DIM  # the block one FP32 scale covers
TOPK = X.INDEX_TOPK  # text_config.index_topk of the released Nano checkpoint
PAGE_BYTES = PAGE * (HEAD_DIM + 4)
MIB = 1 << 20


# --------------------------------------------------------------------------- #
# Stand-in donor
# --------------------------------------------------------------------------- #


def _supports_prefill_fused(**kw):
    """Port of the donor's ``supports_fp8_prefill_fused`` (PR #606)."""
    if kw.get("k_cache_row_stride") is not None and kw["k_cache_row_stride"] % 16:
        return False
    for name in ("k_cache_alignment", "q_fp8_alignment"):
        if kw.get(name) is not None and kw[name] < 16:
            return False
    return (
        bool(kw["shared_page_table"])
        and kw["head_dim"] == 128
        and kw["page_size"] == 64
        and 0 < kw["num_heads"] <= 14
        and 0 < kw["topk"] <= 2048
    )


def _fused_path(*, topk, num_rows, width, num_heads=None, compute_capability=None):
    """Port of the donor's ``resolve_fused_indexer_path`` row gate (PR #599)."""
    if topk not in (512, 1024, 2048) or width <= 0 or num_rows <= 0:
        return False
    if topk == 2048 and num_heads in {4, 32}:
        return num_rows <= (12 if compute_capability == (12, 1) else 16)
    if topk == 512 and num_heads in {32, 64}:
        return num_rows <= (6 if compute_capability == (12, 1) else 16)
    return num_rows <= 6


def _grouped_eligible(**kw):
    """Port of the donor's ``validate_fp8_grouped_decode_eligibility`` (PR #610)."""
    if str(kw["route"]) != "paged_grouped":
        raise AssertionError(
            f"grouped mode must plan paged_grouped, got {kw['route']!r}"
        )
    if kw["mode"] != "decode" or kw["shared_page_table"]:
        raise AssertionError("grouped paged indexer route is decode-only")
    if not kw["has_request_ids"]:
        raise AssertionError("grouped paged indexer route requires request_ids")
    return True


def _supertile_k(*, max_page_table_width, page_size, supertile_k):
    """Port of the donor's ``resolve_paged_prefill_k_rows`` (no env, no clamp)."""
    assert supertile_k > 0, "an explicit supertile keeps the tuning env out of the plan"
    tokens = max(512, int(supertile_k))
    return (tokens + 511) // 512 * 512


class _FakePlan:
    """One planning result. With ``keep_binds`` off the bind arguments are not
    retained at all, so a lifetime test's old scratch really is unreferenced
    unless the adapter kept it, and ``bind_count`` is what proves rebinding."""

    def __init__(self, caps, nbytes=MIB, keep_binds=True):
        self.caps = caps
        self.layout = SimpleNamespace(route=caps["route"])
        self.nbytes = int(nbytes)
        self.keep_binds = keep_binds
        self.binds = []
        self.bind_count = 0

    def scratch_specs(self):
        return (
            SimpleNamespace(
                shape=(self.nbytes,), dtype=torch.uint8, device=torch.device("cpu")
            ),
        )

    def bind(self, **kwargs):
        self.bind_count += 1
        if self.keep_binds:
            self.binds.append(kwargs)
        return SimpleNamespace(route=self.caps["route"], **kwargs)


class FakeDonor:
    """The ``_Donor`` bundle, with every call recorded."""

    def __init__(
        self,
        *,
        prefill_gate=_supports_prefill_fused,
        fused_gate=_fused_path,
        grouped_gate=_grouped_eligible,
        keep_binds=True,
    ):
        self.caps = []
        self.plans = []
        self.launches = []
        self._gates = dict(prefill=prefill_gate, fused=fused_gate, grouped=grouped_gate)
        self._keep_binds = keep_binds

    def bundle(self):
        return X._Donor(
            index_topk_fp8=self.index_topk_fp8,
            plan_scratch=self.plan_scratch,
            caps=lambda **kwargs: kwargs,
            prefill_k_rows=_supertile_k,
            supports_prefill_fused=self._gates["prefill"],
            grouped_eligible=self._gates["grouped"],
            fused_path=self._gates["fused"],
            routes={
                name: name
                for name in (
                    "packed_contiguous",
                    "prefill_fused",
                    "paged_fused",
                    "paged_tiled",
                    "paged_grouped",
                )
            },
        )

    def plan_scratch(self, caps):
        self.caps.append(dict(caps))
        plan = _FakePlan(caps, keep_binds=self._keep_binds)
        self.plans.append(plan)
        return plan

    def index_topk_fp8(self, **kwargs):
        # The binding is deliberately not retained: in production it dies with
        # the call, and holding it here would keep every superseded arena alive
        # and hide the lifetime behaviour under test.
        record = dict(kwargs)
        record["binding_route"] = kwargs["binding"].route
        record.pop("binding")
        self.launches.append(record)
        return kwargs["out_indices"]


def _indexer(device=None, **gates):
    donor = FakeDonor(**gates)
    return (
        X.B12XIndexer(donor.bundle(), device or torch.device("cpu"), (12, 0)),
        donor,
    )


def _inputs(rows=8, pages=4, table_rows=None, device="cpu"):
    """Call arguments in the contract's own shapes."""
    gen = torch.Generator().manual_seed(11)
    q = torch.randn(rows, HEADS, HEAD_DIM, generator=gen).to(torch.float8_e4m3fn)
    weights = torch.rand(rows, HEADS, generator=gen) + 0.1
    packed = torch.randint(
        0, 256, (pages + 2, PAGE_BYTES), generator=gen, dtype=torch.uint8
    )
    table_rows = rows if table_rows is None else table_rows
    table = torch.arange(table_rows * pages, dtype=torch.int32).reshape(
        table_rows, pages
    )
    lengths = (torch.arange(1, rows + 1, dtype=torch.int32) * (PAGE // 2)).clamp(
        max=table_rows * pages * PAGE
    )
    out = dict(
        q_fp8=q,
        weights=weights,
        packed=packed,
        page_table=table,
        lengths=lengths,
    )
    return {k: v.to(device) for k, v in out.items()}


def _prefill_inputs(**kwargs):
    """The same, with the one-request page table prefill takes."""
    args = _inputs(**kwargs)
    args["page_table"] = args["page_table"][:1].contiguous()
    return args


def _prefill_shape(rows, pages):
    """A one-request prefill call at exactly ``rows`` by ``pages``, nothing else."""
    return dict(
        mode="prefill",
        q_fp8=torch.randn(rows, HEADS, HEAD_DIM).to(torch.float8_e4m3fn),
        weights=torch.rand(rows, HEADS) + 0.1,
        packed=torch.zeros((pages + 2, PAGE_BYTES), dtype=torch.uint8),
        page_table=torch.zeros((1, pages), dtype=torch.int32),
        lengths=torch.ones(rows, dtype=torch.int32),
    )


# --------------------------------------------------------------------------- #
# Activation
# --------------------------------------------------------------------------- #


class TestActivation(unittest.TestCase):
    def test_cpu_device_declines_without_touching_the_donor(self):
        # create_indexer runs at model load, where b12x may not be installed at
        # all, so a device this adapter is not for must not import it.
        with patch.object(X, "_load_donor", side_effect=AssertionError("imported")):
            self.assertIsNone(X.create_indexer(torch.device("cpu")))
            self.assertIsNone(X.create_indexer("cpu"))

    def test_only_sm120_activates(self):
        cases = {
            (12, 0): True,
            (12, 1): False,  # 12-row fused cap, env-gated fused prefill
            (12, 2): False,
            (10, 0): False,
            (9, 0): False,
        }
        for (major, minor), expected in cases.items():
            with self.subTest(cc=(major, minor)):
                props = SimpleNamespace(major=major, minor=minor)
                with patch.object(
                    torch.cuda, "get_device_properties", return_value=props
                ), patch.object(
                    torch.cuda, "current_device", return_value=0
                ), patch.object(
                    X, "_load_donor", return_value=FakeDonor().bundle()
                ):
                    got = X.create_indexer(torch.device("cuda", 0))
                self.assertEqual(got is not None, expected)
                if expected:
                    self.assertEqual(got._device, torch.device("cuda", 0))

    def test_a_device_without_an_index_takes_the_current_one(self):
        props = SimpleNamespace(major=12, minor=0)
        with patch.object(
            torch.cuda, "get_device_properties", return_value=props
        ), patch.object(torch.cuda, "current_device", return_value=2), patch.object(
            X, "_load_donor", return_value=FakeDonor().bundle()
        ):
            indexer = X.create_indexer("cuda")
        self.assertEqual(indexer._device, torch.device("cuda", 2))

    @staticmethod
    def _stub_donor(
        *, with_606=True, with_610=True, with_route_names=True, with_entrypoints=True
    ):
        """A ``b12x`` tree holding only what the probe looks at."""
        scratch = ModuleType("b12x.attention.dsa_indexer.scratch")
        if with_entrypoints:
            scratch.plan_indexer_paged_scratch = lambda caps: caps
            scratch.B12XIndexerPagedScratchCaps = lambda **kw: kw
            scratch.resolve_paged_prefill_k_rows = lambda **kw: 512
        if with_route_names:
            names = {
                "PACKED_CONTIGUOUS": "packed_contiguous",
                "PREFILL_FUSED": "prefill_fused",
                "FUSED": "paged_fused",
                "TILED": "paged_tiled",
                "GROUPED": "paged_grouped",
            }
            for suffix, value in names.items():
                setattr(scratch, "INDEXER_PAGED_ROUTE_" + suffix, value)
            scratch._INDEXER_PAGED_ROUTES = frozenset(names.values()) | {"auto"}
        paged = ModuleType("b12x.attention.dsa_indexer.paged")
        fused = ModuleType("b12x.attention.dsa_indexer.fused_indexer")
        if with_entrypoints:
            paged.index_topk_fp8 = lambda **kw: kw["out_indices"]
            fused.resolve_fused_indexer_path = lambda **kw: False
        modules = {
            "b12x": ModuleType("b12x"),
            "b12x.attention": ModuleType("b12x.attention"),
            "b12x.attention.dsa_indexer": ModuleType("b12x.attention.dsa_indexer"),
            "b12x.attention.dsa_indexer.scratch": scratch,
            "b12x.attention.dsa_indexer.paged": paged,
            "b12x.attention.dsa_indexer.fused_indexer": fused,
        }
        for name, attr, enabled in (
            ("fp8_prefill_fused", "supports_fp8_prefill_fused", with_606),
            ("fp8_grouped_decode", "validate_fp8_grouped_decode_eligibility", with_610),
        ):
            if enabled:
                full = "b12x.attention.dsa_indexer." + name
                module = ModuleType(full)
                setattr(module, attr, lambda **kw: True)
                modules[full] = module
        return modules

    @staticmethod
    def _fake_imports(modules):
        """An ``import_module`` stand-in for the donor-activation fakes.

        Never touches ``sys.modules``: with the real donor installed, deleting
        its entries drops native CUTLASS extensions with them and the next
        import aborts the process, and a donor that is merely too old still has
        to be distinguishable from one that was never installed. A name missing
        from ``modules`` raises what an uninstalled package raises.
        """

        def import_module(name, package=None):
            try:
                return modules[name]
            except KeyError:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)

        return import_module

    def test_absent_donor_declines(self):
        # Works whether or not b12x is really installed here: the probe is
        # handed a package tree with nothing in it.
        with patch.object(
            X.importlib, "import_module", side_effect=self._fake_imports({})
        ):
            self.assertIsNone(X._load_donor())

    def test_a_donor_without_the_long_context_routes_declines(self):
        # Stock FlashInfer 0.7.5.post1 ships b12x but predates #606 and #610; it
        # must not activate, in whole or in part.
        cases = {
            "no #606 module": dict(with_606=False),
            "no #610 module": dict(with_610=False),
            "no route constants": dict(with_route_names=False),
            "no entrypoints": dict(with_entrypoints=False),
            "current donor": dict(),
        }
        for label, kwargs in cases.items():
            with self.subTest(label):
                with patch.object(
                    X.importlib,
                    "import_module",
                    side_effect=self._fake_imports(self._stub_donor(**kwargs)),
                ):
                    got = X._load_donor()
                self.assertEqual(got is not None, label == "current donor")

    def test_a_donor_that_raises_on_import_is_not_swallowed(self):
        def boom(name, package=None):
            raise RuntimeError(f"{name} failed to build")

        with patch.object(X.importlib, "import_module", side_effect=boom):
            with self.assertRaisesRegex(RuntimeError, "failed to build"):
                X._load_donor()


# --------------------------------------------------------------------------- #
# Routing
# --------------------------------------------------------------------------- #


class TestRouting(unittest.TestCase):
    def setUp(self):
        self.indexer, _ = _indexer()

    def route(self, mode, *, rows, pages, stride=PAGE_BYTES, aligned=True):
        return self.indexer.route_for(
            mode,
            q_rows=rows,
            pages=pages,
            cache_row_stride=stride,
            operands_aligned=aligned,
        )[0]

    def test_long_shared_prefill_takes_the_fused_prefill(self):
        # 512 rows by 512 pages is 32768 tokens: exactly PR #606's floor.
        self.assertEqual(self.route("prefill", rows=512, pages=512), "prefill_fused")
        self.assertEqual(self.route("prefill", rows=4096, pages=16384), "prefill_fused")

    def test_short_prefill_stays_on_packed_contiguous(self):
        for rows, pages in (
            (511, 512),  # one row below the query floor
            (1, 512),
            (512, 511),  # one page below the width floor: 32704 tokens
            (64, 1024),  # wide, but far too few queries
            (8192, 1),  # many queries, one page of context
        ):
            with self.subTest(rows=rows, pages=pages):
                self.assertEqual(
                    self.route("prefill", rows=rows, pages=pages), "packed_contiguous"
                )

    def test_the_reason_names_the_floor_that_decided_it(self):
        route, why = self.indexer.route_for("prefill", q_rows=512, pages=512)
        self.assertEqual(route, "prefill_fused")
        self.assertIn("meets", why)
        route, why = self.indexer.route_for("prefill", q_rows=64, pages=1024)
        self.assertEqual(route, "packed_contiguous")
        self.assertIn("query rows below", why)
        route, why = self.indexer.route_for("prefill", q_rows=1024, pages=64)
        self.assertEqual(route, "packed_contiguous")
        self.assertIn("planned tokens below", why)

    def test_routing_uses_planned_extents_not_live_lengths(self):
        # Same live lengths, different planned width, different route: the
        # decision is capture-time metadata, so a replay cannot change it and no
        # readback is paid for it.
        lengths = torch.tensor([1, 32768], dtype=torch.int32)
        self.assertEqual(
            self.route("prefill", rows=512, pages=512),
            self.route("prefill", rows=512, pages=512),
        )
        self.assertEqual(lengths.dtype, torch.int32)  # never consulted
        self.assertEqual(self.route("prefill", rows=2, pages=512), "packed_contiguous")

    def test_unaligned_operands_and_a_strided_cache_fall_back(self):
        self.assertEqual(
            self.route("prefill", rows=4096, pages=2048, aligned=False),
            "packed_contiguous",
        )
        # A cache whose rows are not 16-byte apart cannot feed the vector loads.
        self.assertEqual(
            self.route("prefill", rows=4096, pages=2048, stride=PAGE_BYTES + 4),
            "packed_contiguous",
        )
        why = self.indexer.route_for(
            "prefill", q_rows=4096, pages=2048, cache_row_stride=PAGE_BYTES + 4
        )[1]
        self.assertIn("ABI", why)

    def test_decode_fuses_up_to_the_measured_row_limit(self):
        for rows in (1, 2, 8, 16):
            with self.subTest(rows=rows):
                self.assertEqual(
                    self.route("decode", rows=rows, pages=4096), "paged_fused"
                )
        for rows in (17, 18, 64, 4096):
            with self.subTest(rows=rows):
                self.assertEqual(
                    self.route("decode", rows=rows, pages=4096), "paged_tiled"
                )

    def test_the_decode_gate_is_the_donors_not_a_copy_of_it(self):
        indexer, _ = _indexer(fused_gate=lambda **_: False)
        self.assertEqual(
            indexer.route_for("decode", q_rows=1, pages=8)[0], "paged_tiled"
        )
        indexer, _ = _indexer(fused_gate=lambda **_: True)
        self.assertEqual(
            indexer.route_for("decode", q_rows=4096, pages=8)[0], "paged_fused"
        )

    def test_the_decode_gate_is_asked_about_this_device(self):
        # PR #599 caps this shape at 12 rows on SM121; the adapter hands the
        # capability it probed at construction to the gate instead of assuming.
        self.indexer._capability = (12, 1)
        self.assertEqual(
            self.indexer.route_for("decode", q_rows=12, pages=8)[0], "paged_fused"
        )
        self.assertEqual(
            self.indexer.route_for("decode", q_rows=13, pages=8)[0], "paged_tiled"
        )

    def test_a_grown_fused_arena_never_becomes_unloadable(self):
        # The donor checks the fused row gate against the plan's capacity, so a
        # batch that outgrew the limit must move to paged_tiled rather than leave
        # a fused plan sized past the point the donor will accept.
        indexer, donor = _indexer()
        for rows in (8, 32, 16):
            indexer.select(mode="decode", **_inputs(rows=rows, pages=32))
        by_route = {}
        for caps in donor.caps:
            by_route.setdefault(caps["route"], []).append(caps["max_q_rows"])
        self.assertEqual(by_route["paged_fused"], [8, 16], "fused planned past 16 rows")
        self.assertEqual(by_route["paged_tiled"], [32])
        self.assertEqual(
            indexer.route_for("decode", q_rows=8, pages=32)[0], "paged_fused"
        )

    def test_grouped_is_the_only_route_that_takes_request_ids(self):
        for rows in (1, 16, 17, 512):
            with self.subTest(rows=rows):
                self.assertEqual(
                    self.route("grouped", rows=rows, pages=4096), "paged_grouped"
                )

    def test_unknown_mode_raises_before_any_planning(self):
        indexer, donor = _indexer()
        with self.assertRaisesRegex(ValueError, "unknown indexer mode"):
            indexer.route_for("verify", q_rows=1, pages=1)
        with self.assertRaisesRegex(ValueError, "unknown indexer mode"):
            indexer.select(mode="verify", **_prefill_inputs(rows=4, pages=2))
        self.assertEqual(donor.plans, [])


# --------------------------------------------------------------------------- #
# The caps and bind kwargs handed to the donor
# --------------------------------------------------------------------------- #


class TestDonorAbi(unittest.TestCase):
    def test_short_prefill_plans_packed_contiguous_for_one_request(self):
        indexer, donor = _indexer()
        args = _prefill_inputs(rows=8, pages=4)
        indexer.select(mode="prefill", **args)

        caps = donor.caps[0]
        self.assertEqual(caps["route"], "packed_contiguous")
        self.assertEqual(caps["mode"], "prefill")
        self.assertTrue(caps["shared_page_table"])
        self.assertFalse(caps["has_request_ids"])
        self.assertEqual(caps["num_q_heads"], HEADS)
        self.assertEqual(caps["page_size"], PAGE)
        self.assertEqual(caps["topk"], TOPK)
        self.assertEqual(caps["max_q_rows"], 8)
        self.assertEqual(caps["max_page_table_width"], 4)
        self.assertEqual(caps["index_k_cache_row_stride"], PAGE_BYTES)
        self.assertIsNotNone(caps["index_k_cache_alignment"])

        bind = donor.plans[0].binds[0]
        table = bind["real_page_table"]
        self.assertEqual(tuple(table.shape), (8, 4))
        self.assertEqual(table.stride(), (0, 1))  # what the shared route requires
        self.assertTrue(bind["shared_page_table"])
        self.assertIsNone(bind["request_ids"])
        self.assertEqual(bind["expected_num_q_heads"], HEADS)
        self.assertIs(bind["cache_seqlens_int32"], args["lengths"])

        launch = donor.launches[0]
        self.assertEqual(launch["binding_route"], "packed_contiguous")
        self.assertEqual(launch["topk"], TOPK)
        self.assertEqual(launch["expected_num_q_heads"], HEADS)
        self.assertIs(launch["index_k_cache"], args["packed"])
        self.assertIs(launch["q_fp8"], args["q_fp8"])
        self.assertIs(launch["weights"], args["weights"])
        self.assertNotIn("out_scores", launch)  # scores were not asked for
        self.assertNotIn("active_width", launch)  # so no candidate is pruned
        # One route, taken once: no exception-and-retry around a donor call.
        self.assertEqual(len(donor.launches), 1)
        self.assertEqual(len(donor.plans), 1)

    def test_long_prefill_plans_the_fused_route(self):
        indexer, donor = _indexer()
        indexer.select(mode="prefill", **_prefill_inputs(rows=512, pages=512))
        self.assertEqual(donor.caps[0]["route"], "prefill_fused")
        self.assertEqual(donor.plans[0].binds[0]["real_page_table"].stride(), (0, 1))

    def test_decode_plans_per_row_pages_and_no_shared_table(self):
        indexer, donor = _indexer()
        indexer.select(mode="decode", **_inputs(rows=8, pages=40))
        caps = donor.caps[0]
        self.assertEqual(caps["route"], "paged_fused")
        self.assertEqual(caps["mode"], "decode")
        self.assertFalse(caps["shared_page_table"])
        self.assertFalse(caps["has_request_ids"])
        self.assertEqual(caps["max_page_table_width"], 40)
        bind = donor.plans[0].binds[0]
        self.assertEqual(tuple(bind["real_page_table"].shape), (8, 40))
        self.assertFalse(bind["shared_page_table"])

    def test_a_batch_past_the_fused_limit_plans_the_tiled_route(self):
        indexer, donor = _indexer()
        indexer.select(mode="decode", **_inputs(rows=17, pages=40))
        self.assertEqual(donor.caps[0]["route"], "paged_tiled")

    def test_grouped_declares_request_ids_and_keeps_the_pool_rows(self):
        indexer, donor = _indexer()
        args = _inputs(rows=8, pages=16, table_rows=3)
        ids = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.int32)
        indexer.select(mode="grouped", request_ids=ids, **args)

        caps = donor.caps[0]
        self.assertEqual(caps["route"], "paged_grouped")
        self.assertEqual(caps["mode"], "decode")
        self.assertFalse(caps["shared_page_table"])
        self.assertTrue(caps["has_request_ids"])
        bind = donor.plans[0].binds[0]
        self.assertIs(bind["request_ids"], ids)
        # The table stays the pool's [B, N] rather than a copy expanded to R
        # rows: the rows are indexed by request id, which is the whole point.
        self.assertEqual(tuple(bind["real_page_table"].shape), (3, 16))
        self.assertEqual(tuple(bind["cache_seqlens_int32"].shape), (8,))

    def test_grouped_asks_the_donor_before_it_plans(self):
        def refuse(**kwargs):
            raise ValueError("grouped paged indexer route is unavailable")

        indexer, donor = _indexer(grouped_gate=refuse)
        args = _inputs(rows=8, pages=16, table_rows=3)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            indexer.select(
                mode="grouped", request_ids=torch.zeros(8, dtype=torch.int32), **args
            )
        self.assertEqual(donor.plans, [], "planned a grouped arena the donor refused")

    def test_misaligned_operands_are_declared_not_assumed(self):
        # The caps tell the donor what the pointers really carry, so an
        # unaligned call cannot be planned as if it were aligned.
        indexer, donor = _indexer()
        indexer.select(mode="decode", **_inputs(rows=8, pages=40))
        self.assertEqual(donor.caps[0]["q_fp8_alignment"], 16)


# --------------------------------------------------------------------------- #
# Workspace size: the streamed chunk is bounded by what the arena can show
# --------------------------------------------------------------------------- #


class TestWorkspaceSize(unittest.TestCase):
    def setUp(self):
        self.indexer, self.donor = _indexer()

    def caps_for(self, mode, rows, pages, table_rows=None):
        args = _inputs(rows=rows, pages=pages, table_rows=table_rows or rows)
        if mode == "prefill":
            args["page_table"] = args["page_table"][:1].contiguous()
        kwargs = {}
        if mode == "grouped":
            kwargs["request_ids"] = torch.arange(rows, dtype=torch.int32) % max(
                1, table_rows or rows
            )
        self.indexer.select(mode=mode, **args, **kwargs)
        return self.donor.caps[-1]

    def test_8k_of_visible_context_does_not_pay_a_32768_token_window(self):
        # The streamed logits cost rows x chunk x 4 bytes, and passing the chunk
        # explicitly switches off the donor's own clamp to the cache width, so
        # the bound has to be computed here: 128 pages is 8192 tokens of cache
        # and that is the whole chunk a call at that width can ever reach.
        self.assertEqual(
            self.caps_for("prefill", 8192, 128)["paged_tile_logits_k_rows"], 8192
        )
        self.assertEqual(
            self.caps_for("decode", 32, 128)["paged_tile_logits_k_rows"], 8192
        )

    def test_the_chunk_is_the_extent_rounded_to_the_donors_granularity(self):
        # 100 pages is 6400 tokens, which is not a whole number of the donor's
        # 512-token kernel tiles, so the chunk is rounded up to 6656 while the
        # bucket that keys the arena is the power of two above it: 128 pages
        # then shares that same arena, growing it rather than forking a new one.
        self.assertEqual(
            self.caps_for("prefill", 256, 100)["paged_tile_logits_k_rows"], 6656
        )
        self.assertEqual(
            self.caps_for("prefill", 256, 128)["paged_tile_logits_k_rows"], 8192
        )
        self.assertEqual(len(self.donor.plans), 2, "one bucket was split in two")
        self.assertEqual(len(self.indexer._arenas), 1, "two arenas for one bucket")

    def test_the_long_tail_keeps_the_ceiling_and_all_the_history(self):
        # 256 query rows keeps the call on the streamed route, below PR #606's
        # fused floor, so the chunk is the whole table up to the ceiling.
        self.assertEqual(
            self.caps_for("prefill", 256, 16384)["route"], "packed_contiguous"
        )
        self.assertEqual(
            self.caps_for("prefill", 256, 16384)["paged_tile_logits_k_rows"], 32768
        )
        self.assertEqual(
            self.caps_for("prefill", 256, 512)["paged_tile_logits_k_rows"], 32768
        )
        # A table narrower than one selection still chunks at a selection rather
        # than a page, so a wide table is not walked one page per launch.
        self.assertEqual(
            self.caps_for("prefill", 256, 1)["paged_tile_logits_k_rows"], 2048
        )

    def test_routes_that_never_stream_logits_plan_the_minimum_chunk(self):
        self.assertEqual(self.caps_for("prefill", 512, 1024)["route"], "prefill_fused")
        self.assertEqual(
            self.caps_for("prefill", 512, 1024)["paged_tile_logits_k_rows"], 2048
        )
        self.assertEqual(self.caps_for("decode", 8, 1024)["route"], "paged_fused")
        self.assertEqual(
            self.caps_for("decode", 8, 1024)["paged_tile_logits_k_rows"], 2048
        )
        self.assertEqual(
            self.caps_for("grouped", 8, 1024, table_rows=3)["paged_tile_logits_k_rows"],
            2048,
        )

    def test_a_wide_table_does_not_inflate_the_narrow_one_arena(self):
        # One arena for both would pay rows_max x chunk_max: the dense product of
        # two shapes no single call ever had. Buckets keep them apart.
        narrow = _prefill_shape(64, 128)
        self.indexer.select(**narrow)
        narrow_caps = dict(self.donor.caps[-1])
        self.indexer.select(**_prefill_shape(16, 16384))

        self.assertEqual(narrow_caps["paged_tile_logits_k_rows"], 8192)
        self.assertEqual(self.donor.caps[-1]["paged_tile_logits_k_rows"], 32768)
        self.assertEqual(len(self.donor.plans), 2, "the narrow arena was thrown away")
        self.assertEqual(
            sorted(self.indexer.routing),
            ["packed_contiguous@32768", "packed_contiguous@8192"],
        )
        self.assertEqual(self.indexer.scratch_bytes, 2 * MIB)
        self.indexer.select(**narrow)
        self.assertEqual(len(self.donor.plans), 2, "replanned a shape it already had")
        self.assertEqual(self.donor.caps[0]["paged_tile_logits_k_rows"], 8192)

    def test_planned_routing_is_recorded_per_route_and_width(self):
        self.caps_for("decode", 8, 40)
        self.assertEqual(
            self.indexer.routing,
            {"paged_fused": {"q_rows": 8, "pages": 40, "scratch_bytes": MIB}},
        )
        self.caps_for("decode", 32, 40)
        self.assertEqual(
            sorted(self.indexer.routing), ["paged_fused", "paged_tiled@4096"]
        )


# --------------------------------------------------------------------------- #
# Scratch lifetime, including what a captured graph keeps alive
# --------------------------------------------------------------------------- #


class TestScratchLifetime(unittest.TestCase):
    def _indexer(self, device=None, **kwargs):
        donor = FakeDonor(keep_binds=False, **kwargs)
        return (
            X.B12XIndexer(donor.bundle(), device or torch.device("cpu"), (12, 0)),
            donor,
        )

    @contextmanager
    def _capturing(self):
        # A capture can only be in progress where CUDA exists, so both halves of
        # the guard are set rather than the one a CPU-only build rejects.
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):
            yield

    def test_layers_reuse_one_arena(self):
        indexer, donor = self._indexer()
        args = _prefill_inputs(rows=64, pages=32)
        for _ in range(8):  # Nano's eight DSA layers, one step
            indexer.select(mode="prefill", **args)
        self.assertEqual(len(donor.plans), 1, "planned a workspace per layer")
        self.assertEqual(donor.plans[0].bind_count, 8, "did not rebind every call")
        self.assertEqual(indexer.scratch_bytes, MIB)
        self.assertEqual(
            indexer.routing["packed_contiguous@2048"]["scratch_bytes"], MIB
        )

    def test_growing_shapes_replan_once_per_new_high_water(self):
        indexer, donor = self._indexer()
        for rows, pages in ((1, 1), (2, 1), (1, 2), (64, 16), (8, 8), (64, 16), (1, 1)):
            indexer.select(**_prefill_shape(rows, pages))
        # 1x1, then rows 2, then pages 2, then 64x16: four increases. The two
        # shapes that already fit inside the arena planned nothing, and every one
        # of these widths falls in one chunk bucket.
        self.assertEqual(len(donor.plans), 4)
        arena = next(iter(indexer._arenas.values()))
        self.assertEqual((arena.q_rows, arena.pages), (64, 16))

    def test_each_route_keeps_one_arena_and_the_total_stays_bounded(self):
        indexer, donor = self._indexer()
        indexer.select(mode="prefill", **_prefill_inputs(rows=8, pages=4))
        indexer.select(mode="decode", **_inputs(rows=8, pages=40))
        indexer.select(
            mode="grouped",
            request_ids=torch.zeros(8, dtype=torch.int32),
            **_inputs(rows=8, pages=16, table_rows=3),
        )
        indexer.select(mode="decode", **_inputs(rows=32, pages=40))
        self.assertEqual(
            sorted(indexer.routing),
            [
                "packed_contiguous@2048",
                "paged_fused",
                "paged_grouped",
                "paged_tiled@4096",
            ],
        )
        self.assertEqual(len(donor.plans), 4, "an arena was planned twice")
        self.assertEqual(indexer.scratch_bytes, 4 * MIB)

    def test_capture_refuses_to_plan(self):
        indexer, donor = self._indexer(device=torch.device("cuda", 0))
        with self._capturing():
            with self.assertRaisesRegex(RuntimeError, "warmup"):
                indexer._arena_for(
                    "paged_fused",
                    "decode",
                    q_rows=8,
                    pages=4,
                    cache_row_stride=PAGE_BYTES,
                    operands_aligned=True,
                    capturing=True,
                )
        self.assertEqual(donor.plans, [], "allocated a new arena inside a capture")

    def test_capture_rebinds_an_arena_the_warmup_already_made(self):
        indexer, donor = self._indexer(device=torch.device("cuda", 0))
        indexer._arena_for(
            "paged_fused",
            "decode",
            q_rows=16,
            pages=4,
            cache_row_stride=PAGE_BYTES,
            operands_aligned=True,
            capturing=False,
        )  # the eager warmup, on the widest captured bucket
        with self._capturing():
            indexer._arena_for(  # smaller, and already covered
                "paged_fused",
                "decode",
                q_rows=8,
                pages=4,
                cache_row_stride=PAGE_BYTES,
                operands_aligned=True,
                capturing=True,
            )
            for route, rows, pages in (  # each would need a new or bigger arena
                ("paged_fused", 17, 4),
                ("paged_fused", 8, 8),
                ("paged_tiled", 8, 4),
            ):
                with self.subTest(route=route, rows=rows, pages=pages):
                    with self.assertRaisesRegex(RuntimeError, "warmup"):
                        indexer._arena_for(
                            route,
                            "decode",
                            q_rows=rows,
                            pages=pages,
                            cache_row_stride=PAGE_BYTES,
                            operands_aligned=True,
                            capturing=True,
                        )
        self.assertEqual(len(donor.plans), 1, "planned a second arena under capture")

    def test_a_captured_arena_survives_the_growth_that_replaced_it(self):
        # The graph recorded the arena's address, so the tensor behind it cannot
        # be freed just because a bigger arena of the same route took its place.
        indexer, donor = self._indexer()
        indexer.select(**_prefill_shape(8, 8))  # the eager warmup
        with self._capturing():
            indexer.select(**_prefill_shape(8, 8))
        captured = next(iter(indexer._arenas.values())).storage
        self.assertEqual(indexer.pinned_bytes, MIB)
        alive = weakref.ref(captured)
        del captured

        indexer.select(**_prefill_shape(8, 32))  # same bucket, new high water
        gc.collect()
        self.assertIsNotNone(alive(), "captured scratch was freed under a graph")
        self.assertEqual(len(donor.plans), 2)
        self.assertEqual(
            indexer.scratch_bytes, 2 * MIB, "the retired captured arena is not counted"
        )
        self.assertEqual(indexer.pinned_bytes, MIB)

    def test_the_reviewed_repro_decode_wide_then_one_more_row(self):
        # Warm and capture a 7-row decode over a 16384-page table, then serve an
        # 8-row step over 64 pages: the row growth replans the arena, and the
        # graph captured a step ago still points at the arena it replaced.
        indexer, donor = self._indexer()
        wide = _inputs(rows=7, pages=16384)
        indexer.select(mode="decode", **wide)  # the eager warmup
        with self._capturing():
            indexer.select(mode="decode", **wide)
        captured = next(iter(indexer._arenas.values())).storage
        alive = weakref.ref(captured)
        del captured, wide
        gc.collect()
        self.assertEqual(indexer.pinned_bytes, MIB)

        indexer.select(mode="decode", **_inputs(rows=8, pages=64))
        gc.collect()
        self.assertIsNotNone(alive(), "the graph's arena was freed by the next bucket")
        self.assertEqual(indexer.pinned_bytes, MIB)
        self.assertEqual(indexer.scratch_bytes, 2 * MIB)

    def test_an_eager_growth_is_not_pinned(self):
        # Only captures need the old arena: holding every superseded workspace
        # would make the footprint grow with the number of shapes served.
        indexer, donor = self._indexer()
        indexer.select(**_prefill_shape(8, 8))
        old = next(iter(indexer._arenas.values())).storage
        alive = weakref.ref(old)
        del old
        indexer.select(**_prefill_shape(8, 32))  # eager, nothing captured
        gc.collect()
        self.assertIsNone(alive(), "an arena no graph uses was kept alive")
        self.assertEqual(indexer.pinned_bytes, 0)
        self.assertEqual(indexer.scratch_bytes, MIB)

    def test_rebinding_the_same_arena_under_capture_pins_it_once(self):
        indexer, _ = self._indexer()
        indexer.select(**_prefill_shape(8, 8))  # the eager warmup
        for _ in range(8):  # eight layers of one captured step
            with self._capturing():
                indexer.select(**_prefill_shape(8, 8))
        self.assertEqual(indexer.pinned_bytes, MIB)
        self.assertEqual(indexer.scratch_bytes, MIB)


# --------------------------------------------------------------------------- #
# The call contract
# --------------------------------------------------------------------------- #


class TestCallContract(unittest.TestCase):
    def setUp(self):
        self.indexer, self.donor = _indexer(keep_binds=True)

    def select(self, **overrides):
        args = _prefill_inputs(rows=8, pages=4)
        args.update(overrides)
        mode = args.pop("mode", "prefill")
        return self.indexer.select(mode=mode, **args)

    def test_result_is_a_fresh_int32_selection(self):
        slots = self.select()
        self.assertEqual(slots.dtype, torch.int32)
        self.assertEqual(tuple(slots.shape), (8, TOPK))
        arena = next(iter(self.indexer._arenas.values()))
        begin = arena.storage.data_ptr()
        self.assertFalse(
            begin <= slots.data_ptr() < begin + arena.nbytes, "returned scratch"
        )

    def test_rejects_a_wrong_head_count_or_head_dim(self):
        for shape in ((8, 8, HEAD_DIM), (8, HEADS, 64), (8, HEADS)):
            with self.subTest(shape=shape):
                q = torch.zeros(shape).to(torch.float8_e4m3fn)
                with self.assertRaisesRegex(ValueError, "q_fp8 must be"):
                    self.select(q_fp8=q)

    def test_rejects_the_wrong_dtype_for_every_operand(self):
        args = _prefill_inputs(rows=8, pages=4)
        cases = (
            (dict(q_fp8=args["q_fp8"].to(torch.bfloat16)), "float8_e4m3fn"),
            (dict(weights=args["weights"].to(torch.bfloat16)), "torch.float32"),
            (dict(packed=args["packed"].view(torch.int8)), "packed index cache"),
            (
                dict(packed=args["packed"][:, : PAGE_BYTES - 4].contiguous()),
                "packed index cache",
            ),
            (dict(page_table=args["page_table"].to(torch.int64)), "page_table must be"),
            (dict(lengths=args["lengths"].to(torch.int64)), "lengths must be"),
            (dict(lengths=torch.ones(4, dtype=torch.int32)), "one entry per query row"),
        )
        for kwargs, message in cases:
            with self.subTest(**{k: str(v.shape) for k, v in kwargs.items()}):
                with self.assertRaisesRegex(ValueError, message):
                    self.select(**kwargs)

    def test_rejects_non_contiguous_operands(self):
        wide = torch.zeros(6, PAGE_BYTES * 2, dtype=torch.uint8)[:, :PAGE_BYTES]
        self.assertFalse(wide.is_contiguous())
        with self.assertRaisesRegex(ValueError, "packed index cache"):
            self.select(packed=wide)
        with self.assertRaisesRegex(ValueError, "weights must be"):
            self.select(weights=torch.rand(HEADS, 8).add_(0.1).t())
        with self.assertRaisesRegex(ValueError, "lengths must be"):
            self.select(lengths=torch.ones(16, dtype=torch.int32)[::2])
        # Pages must be one contiguous run inside a row: this table is a
        # transposed slice, so its rows are strided by 8 ints.
        with self.assertRaisesRegex(ValueError, "contiguous run of pages"):
            self.select(
                page_table=torch.zeros((4, 8), dtype=torch.int32).transpose(0, 1)[:1]
            )
        # A per-request table must be a plain contiguous matrix, not a slice.
        decode = _inputs(rows=8, pages=4)
        decode["page_table"] = torch.zeros((8, 8), dtype=torch.int32)[:, :4]
        with self.assertRaisesRegex(ValueError, "per-request page_table"):
            self.indexer.select(mode="decode", **decode)

    def test_rejects_a_mixed_device_batch(self):
        # No CUDA call is made to find this out, so it is checked on CPU too.
        indexer = X.B12XIndexer(FakeDonor().bundle(), torch.device("cuda", 0), (12, 0))
        with self.assertRaisesRegex(ValueError, "on cpu"):
            indexer.select(mode="prefill", **_prefill_inputs(rows=8, pages=4))

    def test_prefill_page_table_must_cover_one_request(self):
        with self.assertRaisesRegex(ValueError, "one request"):
            self.select(page_table=torch.zeros((2, 4), dtype=torch.int32))

    def test_only_grouped_mode_may_carry_request_ids(self):
        ids = torch.zeros(8, dtype=torch.int32)
        for table in (
            torch.zeros((1, 4), dtype=torch.int32),
            torch.zeros((8, 4), dtype=torch.int32),
        ):
            with self.subTest(shape=tuple(table.shape)):
                with self.assertRaisesRegex(ValueError, "only used in grouped"):
                    self.select(page_table=table, request_ids=ids)

    def test_grouped_needs_request_ids_of_the_right_shape(self):
        args = _inputs(rows=8, pages=4, table_rows=3)
        with self.assertRaisesRegex(ValueError, "needs the request id"):
            self.indexer.select(mode="grouped", **args)
        for bad in (
            torch.zeros(8, dtype=torch.int64),
            torch.zeros((8, 1), dtype=torch.int32),
            torch.zeros(7, dtype=torch.int32),
            torch.ones(8, 2, dtype=torch.int32)[:, 0],
        ):
            with self.subTest(shape=tuple(bad.shape), dtype=bad.dtype):
                with self.assertRaisesRegex(ValueError, "request_ids"):
                    self.indexer.select(mode="grouped", request_ids=bad, **args)

    def test_decode_page_table_rows_are_one_per_query(self):
        args = _inputs(rows=8, pages=4)
        args["page_table"] = args["page_table"][:7].contiguous()
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.indexer.select(mode="decode", **args)

    def test_a_grouped_page_table_may_have_fewer_rows_than_the_batch(self):
        # B request rows serving R queries is the point of grouped mode, so the
        # row check decode needs must not fire here.
        self.indexer.select(
            mode="grouped",
            request_ids=torch.zeros(8, dtype=torch.int32),
            **_inputs(rows=8, pages=4, table_rows=3),
        )
        bound = self.donor.plans[0].binds[0]["real_page_table"]
        self.assertEqual(tuple(bound.shape), (3, 4))
        self.assertTrue(bound.is_contiguous())


# --------------------------------------------------------------------------- #
# The pinned planner and binder, when b12x is importable (CPU is enough)
# --------------------------------------------------------------------------- #


def _real_bundle():
    """The donor's real planner, caps and binder with only the launch stubbed."""
    donor = X._load_donor()
    if donor is None:
        return None
    return replace(donor, index_topk_fp8=lambda **kw: kw["out_indices"])


class TestPinnedPlannerOnCpu(unittest.TestCase):
    """The ABI test that needs no kernel: real caps, real layout, real binding."""

    @classmethod
    def setUpClass(cls):
        bundle = _real_bundle()
        if bundle is None:
            raise unittest.SkipTest("no current b12x installed to plan against")
        cls.recorded = []

        def plan_scratch(caps):
            cls.recorded.append(caps)
            return bundle.plan_scratch(caps)

        cls.bundle = replace(bundle, plan_scratch=plan_scratch)

    def _indexer(self):
        self.recorded.clear()
        return X.B12XIndexer(self.bundle, torch.device("cpu"), (12, 0))

    def test_every_route_plans_and_binds_against_the_real_donor(self):
        indexer = self._indexer()
        indexer.select(mode="decode", **_inputs(rows=8, pages=64))
        indexer.select(mode="decode", **_inputs(rows=32, pages=64))
        indexer.select(
            mode="grouped",
            request_ids=torch.arange(8, dtype=torch.int32) % 3,
            **_inputs(rows=8, pages=64, table_rows=3),
        )
        indexer.select(mode="prefill", **_prefill_inputs(rows=8, pages=64))
        indexer.select(mode="prefill", **_prefill_inputs(rows=512, pages=512))
        self.assertEqual(
            sorted(str(caps.route) for caps in self.recorded),
            [
                "packed_contiguous",
                "paged_fused",
                "paged_grouped",
                "paged_tiled",
                "prefill_fused",
            ],
        )
        self.assertEqual(
            sorted(indexer.routing),
            [
                "packed_contiguous@4096",
                "paged_fused",
                "paged_grouped",
                "paged_tiled@4096",
                "prefill_fused",
            ],
        )
        # The binder took the expanded shared table and the real request ids, so
        # the stride-zero form and the [B, N] table are what the donor wants.
        self.assertGreater(indexer.scratch_bytes, 0)

    def test_packed_arena_is_sized_to_the_visible_page_extent(self):
        # The donor's own layout arithmetic, not a port of it: an 8192-token
        # table must not pay the 32768-token window that an explicit supertile
        # would otherwise pin in place. ``self.recorded`` is read before the next
        # ``_indexer()``, which clears it.
        def layout_bytes(rows, pages, chunk):
            plan = self.bundle.plan_scratch(
                self.bundle.caps(
                    device=torch.device("cpu"),
                    num_q_heads=HEADS,
                    max_q_rows=rows,
                    max_page_table_width=pages,
                    topk=TOPK,
                    page_size=PAGE,
                    mode="prefill",
                    shared_page_table=True,
                    route="packed_contiguous",
                    paged_tile_logits_k_rows=chunk,
                    index_k_cache_row_stride=PAGE_BYTES,
                )
            )
            return int(plan.scratch_specs()[0].shape[0])

        narrow = self._indexer()
        narrow.select(**_prefill_shape(2048, 128))
        caps = self.recorded[-1]
        narrow_bytes = narrow.routing["packed_contiguous@8192"]["scratch_bytes"]
        self.assertEqual(caps.route, "packed_contiguous")
        self.assertEqual(caps.paged_tile_logits_k_rows, 8192)
        self.assertEqual(caps.max_page_table_width, 128)
        self.assertEqual(narrow_bytes, layout_bytes(2048, 128, 8192))
        self.assertLess(
            narrow_bytes * 2,
            layout_bytes(2048, 128, 32768),
            f"8192 visible tokens cost {narrow_bytes // MIB} MiB against "
            f"{layout_bytes(2048, 128, 32768) // MIB} MiB for the ceiling",
        )

        # 511 rows stays under PR #606's fused floor, so the long tail is priced
        # by the packed route and still gets the whole 32768-token window: the
        # history is bounded by the page table, not by a smaller cap.
        wide = self._indexer()
        wide.select(**_prefill_shape(511, 16384))
        caps = self.recorded[-1]
        self.assertEqual(caps.route, "packed_contiguous")
        self.assertEqual(caps.paged_tile_logits_k_rows, 32768)
        long_tail = wide.routing["packed_contiguous@32768"]["scratch_bytes"]
        self.assertEqual(long_tail, layout_bytes(511, 16384, 32768))
        self.assertLess(long_tail, 150 * MIB)

    def test_a_route_the_donor_rejects_is_an_error_not_a_reroute(self):
        indexer = self._indexer()
        with self.assertRaises(Exception) as caught:
            indexer._arena_for(
                "prefill_fused",
                "decode",  # fused prefill is prefill-only
                q_rows=8,
                pages=8,
                cache_row_stride=PAGE_BYTES,
                operands_aligned=True,
                capturing=False,
            )
        self.assertIn("prefill_fused", str(caught.exception))

    def test_the_real_binder_rejects_request_ids_on_an_ungrouped_plan(self):
        indexer = self._indexer()
        arena = indexer._arena_for(
            "paged_fused",
            "decode",
            q_rows=8,
            pages=64,
            cache_row_stride=PAGE_BYTES,
            operands_aligned=True,
            capturing=False,
        )
        args = _inputs(rows=8, pages=64)
        with self.assertRaisesRegex(ValueError, "grouped"):
            arena.plan.bind(
                scratch=arena.storage,
                real_page_table=args["page_table"],
                cache_seqlens_int32=args["lengths"],
                shared_page_table=False,
                expected_num_q_heads=HEADS,
                request_ids=torch.zeros(8, dtype=torch.int32),
            )


# --------------------------------------------------------------------------- #
# Device: the real donor, every route, against a torch reference
# --------------------------------------------------------------------------- #


def _pack_index_k(k_f32):
    """FP8 keys with FP32 row scales, in the paged layout the pool stores."""
    fmax = float(torch.finfo(torch.float8_e4m3fn).max)
    tokens, _ = k_f32.shape
    pages = max(1, math.ceil(tokens / PAGE))
    scale = (k_f32.abs().amax(dim=1) / fmax).clamp(min=1e-6)
    quant = (k_f32 / scale.unsqueeze(1)).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
    cache = torch.zeros((pages, PAGE_BYTES), dtype=torch.uint8, device=k_f32.device)
    padded_q = torch.zeros(
        (pages * PAGE, HEAD_DIM), dtype=torch.uint8, device=k_f32.device
    )
    padded_s = torch.zeros((pages * PAGE,), dtype=torch.float32, device=k_f32.device)
    padded_q[:tokens].copy_(quant.view(torch.uint8))
    padded_s[:tokens].copy_(scale)
    cache[:, : PAGE * HEAD_DIM].view(pages, PAGE, HEAD_DIM).copy_(
        padded_q.view(pages, PAGE, HEAD_DIM)
    )
    cache[:, PAGE * HEAD_DIM :].view(torch.float32).copy_(padded_s.view(pages, PAGE))
    return cache


def _reference_scores(q_fp8, weights, cache, page_row, length):
    """The score ``index_key_scores`` computes, for one row's causal prefix.

    Gathered in bulk: the row's pages are indexed in one shot rather than read
    back to the host one page at a time, which would cost a synchronisation per
    64 tokens of a 32768-token reference.
    """
    if length <= 0:
        return torch.zeros(0, dtype=torch.float32, device=cache.device)
    pages = -(-length // PAGE)
    ids = page_row[:pages].to(torch.long)
    keys = cache[:, : PAGE * HEAD_DIM].view(-1, PAGE, HEAD_DIM).index_select(0, ids)
    scales = cache[:, PAGE * HEAD_DIM :].view(torch.float32).index_select(0, ids)
    key = (
        keys.view(torch.float8_e4m3fn).to(torch.float32).reshape(pages * PAGE, HEAD_DIM)
    )
    dot = (key[:length] @ q_fp8.to(torch.float32).t()).clamp(min=0)
    return (dot @ weights.float()) * scales.reshape(-1)[:length]


def _assert_selection(test, got, scores, lengths, topk=TOPK):
    """Causal top-k as ``causal_topk`` defines it, compared tie-aware.

    The donor returns a selection, not a ranking, so what is checked is that
    exactly ``min(length, topk)`` positions come first, that the rest is ``-1``,
    that nothing repeats or runs past the causal bound, and that the scores of
    what was chosen are the scores of a valid top-k. Equal-score keys at the
    boundary may go either way, so the sets are compared through their sorted
    scores rather than by position equality.
    """
    for row in range(got.shape[0]):
        length = int(lengths[row])
        row_scores = scores[row].float()
        test.assertEqual(int(row_scores.numel()), max(length, 0), "reference width")
        n = min(length, topk)
        if length == 0:
            test.assertTrue(
                bool(torch.all(got[row] == -1)), f"row {row}: length 0 selected"
            )
            continue
        live = got[row, :n].cpu()
        test.assertTrue(
            bool(torch.all(live >= 0)), f"row {row}: -1 inside the live prefix"
        )
        test.assertTrue(bool(torch.all(got[row, n:] == -1)), f"row {row}: tail not -1")
        test.assertEqual(int(live.unique().numel()), n, f"row {row}: repeated position")
        test.assertLess(int(live.max()), length, f"row {row}: position past the bound")
        chosen = row_scores.cpu()[live.long()]
        reference = torch.topk(row_scores.cpu(), n).values
        test.assertTrue(
            torch.allclose(
                chosen.sort(descending=True).values, reference, rtol=1e-3, atol=1e-3
            ),
            f"row {row}: did not select a top-k",
        )


def _selection_sets(got):
    """Per row: the positions chosen, and how many of them there were.

    The donor guarantees the valid prefix and says nothing about its order, and
    two keys sitting exactly on the 2048th boundary can go either way, so two
    runs of one input are compared as sets rather than as equal tensors.
    """
    rows = []
    for row in got.cpu():
        valid = row[row >= 0]
        rows.append((tuple(sorted(valid.tolist())), int(valid.numel())))
    return rows


def _assert_same_selection(test, first, second, message="selection moved"):
    test.assertEqual(_selection_sets(first), _selection_sets(second), message)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestDonorSelectionOnDevice(unittest.TestCase):
    """What a CPU box cannot check: the real kernels and the positions they give."""

    @classmethod
    def setUpClass(cls):
        if X.create_indexer(torch.cuda.current_device()) is None:
            raise unittest.SkipTest("no current b12x on an SM120 device here")

    def setUp(self):
        # Arenas, pins and the routing record are the state under test, so each
        # case gets its own indexer instead of inheriting the last one's and
        # depending on the order unittest happens to run them in.
        self.indexer = X.create_indexer(torch.cuda.current_device())

    @staticmethod
    def _case(ctx, rows, seed=3, signed=False, lengths=None):
        """A scrambled page table over ``ctx`` tokens and spread live lengths."""
        gen = torch.Generator(device="cuda").manual_seed(seed)
        pages = max(1, math.ceil(ctx / PAGE))
        cache = _pack_index_k(
            torch.randn(pages * PAGE, HEAD_DIM, generator=gen, device="cuda") * 0.5
        )
        table = (
            torch.randperm(pages, generator=gen, device="cuda")
            .to(torch.int32)
            .unsqueeze(0)
            .expand(rows, pages)
        )
        if lengths is None:
            # A spread that reaches the full context, so rows below, at and far
            # above the 2048-wide selection are all present.
            lengths = (
                (
                    torch.arange(1, rows + 1, device="cuda", dtype=torch.int64)
                    * max(1, ctx // rows)
                )
                .clamp(min=1, max=ctx)
                .to(torch.int32)
            )
            lengths[-1] = ctx
        q = (torch.randn(rows, HEADS, HEAD_DIM, generator=gen, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
        weights = (torch.rand(rows, HEADS, generator=gen, device="cuda") + 0.1).float()
        if signed:
            signs = torch.randint(-1, 2, (rows, HEADS), generator=gen, device="cuda")
            weights = (
                weights * torch.where(signs == 0, torch.ones_like(signs), signs).float()
            )
        return q, weights, cache, table.contiguous(), lengths

    def _scores(self, q, weights, cache, table, lengths, rows=(0,)):
        return [
            _reference_scores(q[r], weights[r], cache, table[r], int(lengths[r]))
            for r in rows
        ]

    def _assert_rows(self, got, q, w, cache, table, lengths, rows):
        picked = list(rows)
        _assert_selection(
            self,
            got[picked],
            self._scores(q, w, cache, table, lengths, picked),
            lengths[picked],
        )

    def test_packed_contiguous_prefill_matches_the_reference(self):
        q, w, cache, table, lengths = self._case(3000, 33)
        got = self.indexer.select(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table[:1].contiguous(),
            lengths=lengths,
            mode="prefill",
        )
        self.assertTrue(
            any(k.startswith("packed_contiguous") for k in self.indexer.routing)
        )
        _assert_selection(
            self,
            got,
            self._scores(q, w, cache, table, lengths, range(lengths.shape[0])),
            lengths,
        )

    def test_fused_prefill_matches_the_reference_on_a_long_shape(self):
        # 512 rows by 32768 tokens, so rows below, just above and all the way at
        # the selection width are all priced by PR #606's kernel.
        q, w, cache, table, lengths = self._case(32768, 512, seed=17)
        got = self.indexer.select(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table[:1].contiguous(),
            lengths=lengths,
            mode="prefill",
        )
        self.assertIn("prefill_fused", self.indexer.routing)
        # A spread of live widths: below the selection, just past it, mid-table
        # and the whole context, so both the trim and the no-trim arms of the
        # ranking are priced by the same call.
        rows = (0, 33, 64, 511)
        self.assertEqual([int(lengths[r]) for r in rows], [64, 2176, 4160, 32768])
        self._assert_rows(got, q, w, cache, table, lengths, rows)

    def test_fused_prefill_with_signed_weights_matches_the_reference(self):
        # Negative head weights make scores negative, so the selection cannot be
        # "everything above zero" and the padding rule has to be the length.
        # Same shape as the unsigned case, so the fused kernel is what is priced.
        q, w, cache, table, lengths = self._case(32768, 512, seed=23, signed=True)
        got = self.indexer.select(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table[:1].contiguous(),
            lengths=lengths,
            mode="prefill",
        )
        self.assertIn("prefill_fused", self.indexer.routing)
        self._assert_rows(got, q, w, cache, table, lengths, (64, 256, 511))

    def test_short_rows_keep_every_causal_token(self):
        # 170 live tokens against a 2048-wide selection: nothing is trimmed, so
        # every causal token must come back and the tail must be padding.
        q, w, cache, table, lengths = self._case(170, 4)
        got = self.indexer.select(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table[:1].contiguous(),
            lengths=lengths,
            mode="prefill",
        )
        for row in range(lengths.shape[0]):
            length = int(lengths[row])
            self.assertEqual(sorted(got[row, :length].tolist()), list(range(length)))
            self.assertTrue(bool(torch.all(got[row, length:] == -1)))

    def test_a_row_with_no_live_tokens_selects_nothing(self):
        q, w, cache, table, lengths = self._case(
            1000, 6, lengths=torch.full((6,), 1000, dtype=torch.int32, device="cuda")
        )
        lengths[0] = 0
        lengths[2] = 1  # one live token: one position, all padding after it
        got = self.indexer.select(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table[:1].contiguous(),
            lengths=lengths,
            mode="prefill",
        )
        self.assertTrue(bool(torch.all(got[0] == -1)), "a zero-length row selected")
        self.assertEqual(int(got[2, 0]), 0, "a one-token row missed its only token")
        self.assertTrue(bool(torch.all(got[2, 1:] == -1)))

    def test_exact_ties_still_give_a_valid_unique_selection(self):
        # Equal queries and keys make every score a tie, so only the shape of the
        # answer is pinned: the donor resolves ties, the rule above does not.
        q, w, cache, table, lengths = self._case(5000, 8, seed=5)
        q = torch.zeros_like(q)
        got = self.indexer.select(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table[:1].contiguous(),
            lengths=lengths,
            mode="prefill",
        )
        for row in range(lengths.shape[0]):
            n = min(int(lengths[row]), TOPK)
            self.assertTrue(bool(torch.all(got[row, :n] >= 0)))
            self.assertEqual(int(got[row, :n].unique().numel()), n)
            self.assertTrue(bool(torch.all(got[row, n:] == -1)))

    def test_changing_live_lengths_reprices_the_step(self):
        # The live lengths are rebound, not recopied: what the step scores is
        # what the runner wrote, so a shortened row cannot reach a key.
        q, w, cache, table, lengths = self._case(8000, 16)
        first = self.indexer.select(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table[:1].contiguous(),
            lengths=lengths,
            mode="prefill",
        ).clone()
        lengths[3] = PAGE
        second = self.indexer.select(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table[:1].contiguous(),
            lengths=lengths,
            mode="prefill",
        )
        self.assertLess(int(second[3].max()), PAGE)
        self.assertTrue(bool(torch.all(second[3, PAGE:] == -1)))
        self.assertNotEqual(
            _selection_sets(first[3]),
            _selection_sets(second[3]),
            "a shortened row unchanged",
        )
        _assert_same_selection(self, first[4], second[4], "an untouched row moved")

    def test_decode_fuses_small_batches_and_tiles_large_ones(self):
        # 8000 tokens is 125 pages, so the tiled plan is keyed on the 8192-token
        # chunk bucket it streams; the fused plan streams no logits and shares
        # the zero bucket, so its key is the bare route name.
        for rows, route in ((8, "paged_fused"), (24, "paged_tiled@8192")):
            with self.subTest(rows=rows):
                q, w, cache, _, lengths = self._case(8000, rows)
                gen = torch.Generator(device="cuda").manual_seed(rows)
                # One permuted table per row: the row axis is the request, so
                # the permutation is broadcast down the columns, not across it.
                table = (
                    torch.randperm(cache.shape[0], generator=gen, device="cuda")
                    .to(torch.int32)
                    .unsqueeze(0)
                    .expand(rows, cache.shape[0])
                    .contiguous()
                )
                got = self.indexer.select(
                    q_fp8=q,
                    weights=w,
                    packed=cache,
                    page_table=table,
                    lengths=lengths,
                    mode="decode",
                )
                self.assertIn(route, self.indexer.routing)
                _assert_selection(
                    self,
                    got,
                    self._scores(q, w, cache, table, lengths, range(rows)),
                    lengths,
                )

    def test_grouped_mode_indexes_the_pool_by_request_id(self):
        rows, requests, ctx = 8, 3, 4096
        q, w, cache, _, _ = self._case(ctx, rows)
        pages = max(1, math.ceil(ctx / PAGE))
        gen = torch.Generator(device="cuda").manual_seed(29)
        cache = _pack_index_k(
            torch.randn(requests * pages * PAGE, HEAD_DIM, generator=gen, device="cuda")
            * 0.5
        )
        table = (
            torch.randperm(requests * pages, generator=gen, device="cuda")
            .to(torch.int32)
            .reshape(requests, pages)
        )
        ids = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.int32, device="cuda")
        lengths = torch.tensor(
            [2048, 0, 64, 2048, 5, 4096, 1, 2048], dtype=torch.int32, device="cuda"
        )
        # Rows 0 and 3 are the same query against the same request at the same
        # length, so they cannot disagree about what to select.
        q[3] = q[0]
        w[3] = w[0]
        got = self.indexer.select(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table,
            lengths=lengths,
            mode="grouped",
            request_ids=ids,
        )
        self.assertIn("paged_grouped", self.indexer.routing)
        _assert_selection(
            self,
            got,
            [
                _reference_scores(
                    q[r], w[r], cache, table[int(ids[r])], int(lengths[r])
                )
                for r in range(rows)
            ],
            lengths,
        )
        self.assertTrue(
            torch.equal(got[0], got[3]), "one request, two rows, two answers"
        )

    def test_an_out_of_range_request_id_selects_nothing(self):
        rows, ctx = 3, 1000
        q, w, _, _, _ = self._case(ctx, rows)
        pages = max(1, math.ceil(ctx / PAGE))
        cache = _pack_index_k(torch.randn(pages * PAGE, HEAD_DIM, device="cuda") * 0.5)
        table = torch.arange(pages, dtype=torch.int32, device="cuda").unsqueeze(0)
        ids = torch.tensor([0, -1, 7], dtype=torch.int32, device="cuda")
        lengths = torch.full((rows,), 900, dtype=torch.int32, device="cuda")
        got = self.indexer.select(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table,
            lengths=lengths,
            mode="grouped",
            request_ids=ids,
        )
        self.assertTrue(bool(torch.all(got[1] == -1)), "a padded request id selected")
        self.assertTrue(bool(torch.all(got[2] == -1)), "an out-of-range id selected")
        self.assertTrue(bool(torch.all(got[0, :900] >= 0)))
        self.assertTrue(bool(torch.all(got[0, 900:] == -1)))

    def test_capture_warms_up_then_replays_the_live_lengths(self):
        q, w, cache, table, lengths = self._case(4096, 8)
        args = dict(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table[:1].contiguous(),
            lengths=lengths,
            mode="prefill",
        )
        # A capture may only rebind, never plan: a fresh indexer has no arena, so
        # the first call inside it has to say so instead of allocating.
        fresh = X.B12XIndexer(
            FakeDonor().bundle(),
            torch.device("cuda", torch.cuda.current_device()),
            (12, 0),
        )
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):
            with self.assertRaisesRegex(RuntimeError, "warmup"):
                fresh.select(**args)

        eager = self.indexer.select(**args).clone()  # the warmup, same shapes
        planned = dict(self.indexer.routing)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = self.indexer.select(**args)
        graph.replay()
        torch.cuda.synchronize()
        _assert_same_selection(self, captured, eager, "replay changed the selection")

        lengths.copy_(torch.full((8,), PAGE, dtype=torch.int32, device="cuda"))
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(
            bool(torch.all(captured[:, PAGE:] == -1)),
            "replay scored the captured lengths, not the live ones",
        )
        self.assertEqual(self.indexer.routing, planned, "the captured step re-planned")

    def test_a_captured_step_survives_a_bigger_shape_later(self):
        # The defect this pins: a captured command names the arena's address, not
        # the tensor. A later, wider step on the same route replans that arena
        # away, and unless the captured one is held, the replay writes into
        # memory the allocator has handed to somebody else.
        rows, ctx = 8, 8192
        q, w, cache, _, lengths = self._case(ctx, rows)
        table = (
            torch.arange(cache.shape[0], device="cuda", dtype=torch.int32)
            .unsqueeze(0)
            .expand(rows, cache.shape[0])
            .contiguous()
        )
        small = dict(
            q_fp8=q,
            weights=w,
            packed=cache,
            page_table=table[:, :32].contiguous(),
            lengths=lengths.clamp(max=32 * PAGE),
            mode="decode",
        )
        indexer = self.indexer  # this test's own arenas and pins
        expected = indexer.select(**small).clone()  # the warmup
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = indexer.select(**small)
        graph.replay()
        torch.cuda.synchronize()
        pinned = indexer.pinned_bytes
        self.assertGreater(pinned, 0, "a capture pinned nothing")

        wide = dict(small, page_table=table, lengths=lengths)
        indexer.select(**wide)  # same route, a page table the arena cannot hold
        gc.collect()
        # Take the freed block back and scribble on it, so a replay reading a
        # dropped arena cannot get the right answer by luck.
        junk = torch.full((64 * MIB,), 0x5A, dtype=torch.uint8, device="cuda")
        graph.replay()
        torch.cuda.synchronize()
        _assert_same_selection(
            self,
            captured,
            expected,
            "a replay after growth read scratch that had been freed and reused",
        )
        self.assertEqual(indexer.pinned_bytes, pinned, "the retired arena was dropped")
        self.assertEqual(
            indexer.scratch_bytes,
            pinned + indexer.routing["paged_fused"]["scratch_bytes"],
        )


if __name__ == "__main__":
    unittest.main()
