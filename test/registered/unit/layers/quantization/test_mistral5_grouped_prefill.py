"""CPU and opt-in SM120 checks for the Nano grouped-prefill candidate:
BF16 tensor-core operands on the resident packed banks (exact E2M1 x UE8M0
unpack, FP32 accumulate, unchanged epilogue) plus BLOCK_M chosen by routing
density. The gate is a live, positively identified ordinary EXTEND -- the
proof the model block already records through ``nano_gemv_decode_step`` --
so grouped decode (including rows past the packed fast path's cap),
speculative verify, MIXED chunks and unscoped calls keep the shipped
FP32-operand control, which stays reachable on any shape through the
``block_m``/``bf16_dot`` overrides of ``_m5_grouped_moe_forward`` for
side-by-side device comparison.

What is proven where it runs:

* torch CPU (always): representability of the operand cast -- ALL 256
  UE8M0 bytes x all 16 E2M1 payloads: finite products are bit-identical
  under the f32->bf16 cast (signed zeros included); inf and NaN classes
  match across both dtypes. This is the analysis that lets the gate skip
  any data scan of the resident scale bytes.
* CPU with stubbed kernels (always): dispatch through the real
  ``nano_gemv_decode_step`` scope at identical shapes -- ordinary EXTEND on
  the exact Nano geometry (512 x 768 x 4096, top-10) with BF16 activations
  gets the BF16 operand dot and density tiles (16/32/64 by average
  routes/expert); every other ForwardMode member, a missing mode, no scope
  at all, a nested restore, an exception-unwound scope, any other geometry
  or dtype, keeps the shipped 32/64 control exactly; and the pair-count
  launch bound still covers every populated tile at the new BLOCK_M=16.
* Triton's CPU interpreter (subprocess, TRITON_INTERPRET=1): the real
  kernel helper's unpack + f32->bf16 cast over all 256 scale bytes, and the
  FP32 control at BLOCK_M=16 on seeded data -- skewed and discontiguous
  routes, the reserved invalid bucket's zero stores (negative padding
  contract), and the exact clamped squared-ReLU boundaries -- with
  non-degenerate guards so an all-zero result cannot pass. The interpreter
  miscompiles bf16 ``tl.dot`` (it returns garbage for any bf16 dot; see the
  shipped test's documented caveats), so the BF16 operand kernel itself is
  exercised only by the opt-in device class below.
* SM120 (opt-in): correctness of the new path -- entered through the
  production EXTEND gate, verified as such by a spy on the aligner --
  against the torch oracle and the forced control at Nano's real geometry
  for ordinary 128/512/2048 rows and the boundary row band, skewed routes,
  discontiguous valid/invalid mixes, FP32 clamp-sensitive probes whose
  independent reference is computed from the actual packed inputs (full
  [1, N] oracle shape, zero tail included), run through both operand forms,
  and endpoint subnormal handling at scale bytes 0/1 measured through FC2's
  FP32 output: subnormal WEIGHTS are asserted exact for both operand forms
  (verified on a PRO 6000), subnormal activations to the exact-or-honest-
  zero class. The aligner spy on the gate matrix expects the ONE call per
  forward (shared by both projections; the per-launch kwargs are pinned by
  the CPU policy tests). Tolerances are measured bounds at the named
  shapes; no universal ulp bound is claimed and nothing here asserts that
  the device class already ran.

On an SM120 box::

    SGLANG_RUN_MISTRAL5_GROUPED_PREFILL=1 python -m pytest \
        test/registered/unit/layers/quantization/test_mistral5_grouped_prefill.py -v

For timing (reviewer-run, nothing here fabricates a benchmark): wrap
``nano_gemv_decode_step(ForwardMode.EXTEND)`` around
``_m5_grouped_moe_forward(layer, x, ids, wts, 16.0, 3.16)`` (new policy) and
compare against ``_m5_grouped_moe_forward(layer, x, ids, wts, 16.0, 3.16,
block_m=32 if m <= 256 else 64, bf16_dot=False)`` (as-shipped control) with
``torch.cuda.Event`` pairs at the shapes above.
"""

import importlib.util
import math
import os
import subprocess
import sys
import unittest
from unittest import mock

import torch

from sglang.srt.layers.quantization import mistral5_quant
from sglang.srt.layers.quantization.mistral5_quant import (
    _m5_align_block_size,
    _m5_grouped_moe_forward,
    dequant_mxfp4_tensor,
    mxfp4_moe_reference,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

# Nano's exact routed geometry (experts, latent, intermediate, top-k) -- the
# same tuple the decode gate pins; the policy must key on it and nothing
# else.
_E, _K, _N, _TOPK = 512, 768, 4096, 10

_NO_SCOPE = object()  # "never enter nano_gemv_decode_step at all"


def _density_block_m(m):
    d = -(-(m * _TOPK) // _E)
    return 16 if d <= 16 else 32 if d <= 32 else 64


class _MetaBank:
    """Shape/stride-only view of a resident bank; the stubbed forward may
    read geometry (and only geometry) from the layer."""

    def __init__(self, shape):
        self.shape = torch.Size(shape)

    def stride(self, i):
        return math.prod(self.shape[i + 1 :])


class _StubLayer:
    """The four banks at a chosen geometry, nothing else."""

    def __init__(self, e, k, n):
        self.w13_weight = _MetaBank((e, n, k // 2))
        self.w13_weight_scale = _MetaBank((e, n, k // 32))
        self.w2_weight = _MetaBank((e, k, n // 2))
        self.w2_weight_scale = _MetaBank((e, k, n // 32))


class TestM5PrefillOperands(CustomTestCase):
    """The f32 -> bf16 weight cast inside BF16_DOT kernels is exact for the
    whole OCP value set (or inf/NaN for both dtypes), which is why the gate
    needs no scan of the resident scale bytes."""

    @staticmethod
    def _deq_at(byte):
        # 256 packed bytes -> every one of the 16 E2M1 payloads appears in
        # the even (low-nibble) and the odd (high-nibble) slot four times,
        # all under one scale byte.
        packed = torch.arange(256, dtype=torch.uint8).view(1, 16, 16)
        scale = torch.full((1, 16, 1), byte, dtype=torch.uint8)
        return dequant_mxfp4_tensor(packed, scale)[0].to(torch.float32)

    def test_all_256_bytes_x_16_payloads(self):
        for byte in range(256):
            w = self._deq_at(byte)
            wb = w.to(torch.bfloat16).to(torch.float32)
            with self.subTest(byte=byte):
                self.assertTrue(bool((torch.isnan(w) == torch.isnan(wb)).all()))
                self.assertTrue(bool((torch.isinf(w) == torch.isinf(wb)).all()))
                finite = torch.isfinite(w) & ~torch.isnan(w)
                self.assertTrue(
                    torch.equal(
                        w[finite].view(torch.int32), wb[finite].view(torch.int32)
                    ),
                    f"f32->bf16 must be bit-identity (signed zeros included) "
                    f"at scale byte {byte}",
                )

    def test_byte_domain_is_actually_exercised(self):
        # The sweep must really see all 16 payloads per byte (each packed
        # row spans bytes 0..255, so every nibble value lands in both slot
        # parities), and the class extremes must be what the proof names.
        w0 = self._deq_at(0)
        self.assertTrue(bool(torch.isfinite(w0).all()))
        self.assertEqual(w0.abs().max().item(), 6.0 * 2.0**-127)  # byte-0 side
        # signed zeros: byte 0x08 is -0 at even element 16 of dequant row 0
        self.assertEqual(w0[0, 16].item(), 0.0)
        self.assertTrue(bool(torch.signbit(w0).any()))
        w253 = self._deq_at(253)
        self.assertTrue(bool(torch.isinf(w253).any()))  # 4 and 6 x 2^126
        self.assertEqual(
            w253[torch.isfinite(w253)].abs().max().item(), 3.0 * 2.0**126
        )  # top finite = 1.5 * 2^127, exact in BF16
        w254 = self._deq_at(254)
        self.assertTrue(bool(torch.isinf(w254).any()))  # >= 2 x 2^127: inf for BOTH
        self.assertTrue(bool(torch.isfinite(w254).any()))  # 1 and 1.5 x 2^127 exact
        w255 = self._deq_at(255)
        self.assertTrue(bool(torch.isnan(w255).all()))
        # No product is finite in FP32 yet inf in BF16 -- {1, 1.5}
        # significands skip BF16's overflow window (bf16max, fp32max]
        # entirely -- proven per value by the loop above; there is no
        # universal ulp bound claimed for the reductions themselves.


class TestM5PrefillPolicy(CustomTestCase):
    """Dispatch of _m5_grouped_moe_forward through the real forward-mode
    scope with the kernels stubbed: pins which BLOCK_M and which BF16_DOT
    both projection launches receive."""

    class _StubKernel:
        def __init__(self, name, launches):
            self.name = name
            self.launches = launches

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                self.launches.append((self.name, tuple(grid), kwargs))

            return launch

    def _forward(
        self,
        m,
        mode=_NO_SCOPE,
        e=_E,
        k=_K,
        n=_N,
        top_k=_TOPK,
        x_dtype=torch.bfloat16,
        **kw,
    ):
        ids = torch.arange(m * top_k, dtype=torch.int32).remainder(e).view(m, top_k)
        x = torch.zeros(m, k, dtype=x_dtype)
        wts = torch.ones(m, top_k, dtype=torch.float32)
        launches = []
        stubs = (
            self._StubKernel("fc1", launches),
            self._StubKernel("fc2", launches),
            None,
            None,
        )
        ctx = mock.patch.object(
            mistral5_quant, "_get_triton_kernels", return_value=stubs
        )
        with ctx:
            if mode is _NO_SCOPE:
                out = _m5_grouped_moe_forward(
                    _StubLayer(e, k, n), x, ids, wts, 16.0, 3.16, **kw
                )
            else:
                with mistral5_quant.nano_gemv_decode_step(mode):
                    out = _m5_grouped_moe_forward(
                        _StubLayer(e, k, n), x, ids, wts, 16.0, 3.16, **kw
                    )
        self.assertEqual([name for name, _, _ in launches], ["fc1", "fc2"])
        self.assertEqual(out.shape, (m, k))
        return ids, launches

    def _assert_knobs(self, launches, want_block_m, want_bf16, pairs, ids, e):
        for _, grid, kwargs in launches:
            self.assertEqual(kwargs["BLOCK_M"], want_block_m)
            self.assertIs(kwargs["BF16_DOT"], want_bf16)
            sorted_ids, _, num_post = _m5_align_block_size(ids, want_block_m, e)
            self.assertEqual(grid[0], min(sorted_ids.numel() // want_block_m, pairs))
            self.assertGreaterEqual(grid[0], int(num_post.item()) // want_block_m)
        self.assertEqual(launches[0][1][0], launches[1][1][0], "projections disagree")

    def _assert_control(self, launches, m, ids, e, top_k=_TOPK):
        want = 32 if m <= 256 else 64
        self._assert_knobs(launches, want, False, m * top_k, ids, e)

    def test_extend_scope_gets_bf16_operands_and_density_tiles(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        # (m, expected BLOCK_M): the band entry at one row, the ordinary
        # shapes, and both policy boundaries d=16/32.
        for m, want in (
            (1, 16),
            (8, 16),
            (52, 16),  # d=2
            (128, 16),  # d=3
            (513, 16),  # d=11 -- the timeline shape
            (820, 32),  # d=17
            (1638, 32),  # d=32
            (1639, 64),  # d=33
            (2048, 64),  # d=40 -- the 2049-prompt shape
        ):
            with self.subTest(m=m):
                self.assertEqual(_density_block_m(m), want, "policy drift")
                ids, launches = self._forward(m, mode=ForwardMode.EXTEND)
                self._assert_knobs(launches, want, True, m * _TOPK, ids, _E)

    def test_every_other_mode_keeps_the_control_at_identical_shapes(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        # Every mode except ordinary EXTEND, plus a missing mode, plus no
        # scope at all -- the same shapes the EXTEND test just took on the
        # new path (a 513-row grouped decode is exactly what the row count
        # alone could not exclude).
        negatives = [mode for mode in ForwardMode if mode is not ForwardMode.EXTEND]
        negatives.append(None)
        for m in (8, 513):
            for mode in negatives:
                with self.subTest(m=m, mode=mode):
                    ids, launches = self._forward(m, mode=mode)
                    self._assert_control(launches, m, ids, _E)
            with self.subTest(m=m, mode="no scope"):
                ids, launches = self._forward(m)
                self._assert_control(launches, m, ids, _E)
        # The proof neither leaks nor sticks: decode -> extend -> decode.
        for m, mode, want_new in (
            (8, ForwardMode.DECODE, False),
            (8, ForwardMode.EXTEND, True),
            (8, ForwardMode.DECODE, False),
        ):
            with self.subTest(seq=str(mode)):
                _, launches = self._forward(m, mode=mode)
                self.assertIs(launches[0][2]["BF16_DOT"], want_new)
        # Nesting restores the weaker outer proof; an exception unwinds.
        with self.assertRaises(RuntimeError):
            with mistral5_quant.nano_gemv_decode_step(ForwardMode.EXTEND):
                self._forward(8, mode=ForwardMode.DECODE)  # inner overrides
                raise RuntimeError("mid-forward failure")
        _, launches = self._forward(8)  # unwound -> unproven
        self._assert_control(
            launches,
            8,
            torch.arange(80, dtype=torch.int32).remainder(_E).view(8, _TOPK),
            _E,
        )
        with mistral5_quant.nano_gemv_decode_step(ForwardMode.EXTEND):
            with mistral5_quant.nano_gemv_decode_step(ForwardMode.DECODE):
                _, launches = self._forward(
                    8
                )  # explicit control kwarg? no: inner DECODE
                self.assertIs(launches[0][2]["BF16_DOT"], False)
            _, launches = self._forward(8)
            self.assertIs(launches[0][2]["BF16_DOT"], True)  # outer restored

    def test_geometry_and_dtype_exclusions_under_the_extend_scope(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        cases = (
            # (kwargs, expected control BLOCK_M) -- every one runs inside a
            # proven EXTEND, so only the geometry/dtype can exclude it.
            ("fp16 acts", dict(m=513, x_dtype=torch.float16), 64),
            ("fp32 acts", dict(m=513, x_dtype=torch.float32), 64),
            ("inter 4096->2048 (TP2)", dict(m=513, n=2048), 64),
            ("top_k=6", dict(m=513, top_k=6), 64),
            ("e=64 model", dict(m=513, e=64), 64),
            ("toy geometry", dict(m=513, e=16, k=64, n=128), 64),
            ("small m off-geometry", dict(m=8, e=16, k=64, n=128), 32),
        )
        for name, kw, want in cases:
            with self.subTest(name):
                ids, launches = self._forward(mode=ForwardMode.EXTEND, **kw)
                self._assert_control(
                    launches, kw["m"], ids, kw.get("e", _E), kw.get("top_k", _TOPK)
                )

    def test_overrides_pass_through_on_any_geometry(self):
        # The device-comparison hook: force either implementation anywhere,
        # with or without a live scope (the overrides outrank the policy).
        ids, launches = self._forward(513, e=16, k=64, n=128, block_m=16, bf16_dot=True)
        self._assert_knobs(launches, 16, True, 513 * _TOPK, ids, 16)
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        ids, launches = self._forward(
            513, mode=ForwardMode.EXTEND, block_m=64, bf16_dot=False
        )
        self._assert_knobs(launches, 64, False, 513 * _TOPK, ids, _E)

    def test_skew_launch_bound_holds_at_block_16(self):
        # All routes onto one expert: ceil(80/16)=5 populated tiles. (ids
        # here are all == 3, unlike the sweep's spread.)
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        m = 8
        ids = torch.full((m, _TOPK), 3, dtype=torch.int32)
        launches = []
        stubs = (
            self._StubKernel("fc1", launches),
            self._StubKernel("fc2", launches),
            None,
            None,
        )
        with mock.patch.object(
            mistral5_quant, "_get_triton_kernels", return_value=stubs
        ), mistral5_quant.nano_gemv_decode_step(ForwardMode.EXTEND):
            _m5_grouped_moe_forward(
                _StubLayer(_E, _K, _N),
                torch.zeros(m, _K, dtype=torch.bfloat16),
                ids,
                torch.ones(m, _TOPK),
                16.0,
                3.16,
            )
        _, grid, kwargs = launches[0]
        self.assertTrue(kwargs["BF16_DOT"])
        self.assertEqual(kwargs["BLOCK_M"], 16)
        _, _, num_post = _m5_align_block_size(ids, 16, _E)
        self.assertGreaterEqual(grid[0], int(num_post.item()) // 16)
        # all 80 routes on one expert -> exactly 5 populated tiles; the
        # host bound is the tighter of capacity and the pair count (80).
        self.assertEqual(int(num_post.item()) // 16, 5)
        self.assertEqual(grid[0], 80)


_KERNEL_CHECK = r"""
import torch
import triton
import triton.language as tl

from sglang.srt.layers.quantization import mistral5_quant as mq
from sglang.srt.layers.quantization import mistral5_moe_kernels as mk

torch.manual_seed(7)
E, K, N, BM = 3, 128, 64, 16
fc1, fc2 = mq._get_triton_kernels()[:2]

# ---- the kernel-side unpack + f32->bf16 cast: ALL 256 scale bytes x all
# 16 payloads (row r carries scale byte r; its bytes hold every payload in
# the even slot (low nibble) and the odd slot (high nibble)) ----
wC = torch.zeros(256, 32, dtype=torch.uint8)
cols = torch.arange(16, dtype=torch.uint8)
wC[:, :16] = cols                       # low nibbles 0..15
wC[:, 16:] = (cols.to(torch.int32) << 4).to(torch.uint8)  # high nibbles 0..15
sC = torch.arange(256, dtype=torch.uint8).view(256, 1).expand(256, 2).contiguous()


@triton.jit
def _probe(W, S, OUT, swe, swn, sse, ssn, KE: tl.constexpr, NE: tl.constexpr):
    n = tl.arange(0, NE)
    k = tl.arange(0, KE)
    w = mk._m5_dequant_fp4_tile(W, S, 0, n, k, swe, swn, sse, ssn)
    tl.store(OUT + n[:, None] * KE + k[None, :], w.to(tl.bfloat16))


cast = torch.zeros(256, 64, dtype=torch.bfloat16)
_probe[(1,)](
    wC, sC, cast, 0, wC.stride(0), 0, sC.stride(0), KE=64, NE=256, num_warps=1,
)
want = mq.dequant_mxfp4_tensor(wC.view(256, 1, 32), sC.view(256, 1, 2)).to(torch.float32)[:, 0]
got = cast.to(torch.float32)
nan_ok = torch.isnan(want) == torch.isnan(got)
inf_ok = torch.isinf(want) == torch.isinf(got)
fin = torch.isfinite(want) & ~torch.isnan(want)
sub = want.abs() < 2.0**-126          # BF16-subnormal products (scale bytes 0/1)
zero = got == 0
same = want.view(torch.int32) == got.view(torch.int32)
sign = torch.signbit(want) == torch.signbit(got)
# Below the BF16 min normal the interpreter's cast truncates/flushes (got is
# then a sign-kept toward-zero rounding of want, worst case zero); at and
# above it the cast must be bit-exact. Only scale bytes 0/1 can produce
# subnormal weights, so the escape hatch cannot mask anything real.
below_ok = (got.abs() <= want.abs()) & sign
ok_fin = same | (sub & below_ok)
assert bool(nan_ok.all()) and bool(inf_ok.all()) and bool((~fin | ok_fin).all()), (
    "kernel bf16 operand not bit-exact over all 256 scale bytes"
)
# The one tolerated deviation is the interpreter's own f32->bf16 cast on
# BF16-subnormal inputs (truncation/flush, the documented family with the
# shipped test's fp8 cast caveat) and only at scale bytes 0/1; on hardware
# cvt.rn.bf16.f32 is exact (the torch sweep proves the values) and the
# tensor core's subnormal handling is measured by the device class below.
# The checkpoint's scan ([61, 125]) excludes those bytes entirely.
dev_rows = sorted(set(((~same) & fin).nonzero()[:, 0].tolist()))
assert all(r in (0, 1) for r in dev_rows), f"unexpected cast deviations at rows {dev_rows}"
print("SUBNORMAL_CAST_DEVIATIONS:", dev_rows)

w13 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8)
s13 = torch.randint(121, 131, (E, N, K // 32), dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8)
s2 = torch.randint(121, 131, (E, K, N // 32), dtype=torch.uint8)

# ---- the FP32 control at the new tile height: skew + discontiguous ids +
# negative padding, through the aligner and both kernels ----
ids = torch.tensor([[0, 2], [2, -1], [1, 1], [5, 0]], dtype=torch.int32)  # 5 == E out of range
wts = torch.tensor([[0.5, 0.25], [1.0, 3.0], [0.75, 0.75], [2.0, 0.125]], dtype=torch.float32)
x = torch.randn(4, K, dtype=torch.bfloat16)
srt, exp_tab, npad = mq._m5_align_block_size(ids, BM, E)
inter = torch.full((8, N), 7.0, dtype=torch.bfloat16)
fc1[(srt.numel() // BM, N // 64)](
    x, w13, s13, inter, srt, exp_tab, npad, 8, E,
    x.stride(0), w13.stride(0), w13.stride(1),
    s13.stride(0), s13.stride(1), inter.stride(0),
    K=K, TOP_K=2, CLAMP=16.0, BLOCK_M=BM, BLOCK_N=64, BLOCK_K=64,
    BF16_DOT=False, num_warps=1,
)
# pair 3 slot 0 (id 5, invalid) must be a hard zero despite its fat weight
assert inter[6].abs().max().item() == 0.0, "invalid bucket left inter unset"
deq1 = mq.dequant_mxfp4_tensor(w13, s13)
for t in range(4):
    for j in range(2):
        eid = int(ids[t, j])
        if not 0 <= eid < E:
            continue
        ref = mq.clamped_relu2_from_fp32(x[t].float() @ deq1[eid].t(), 16.0, x.dtype)
        rspan = ref.abs().max().item()
        assert rspan > 1e-3, "degenerate fc1 oracle row"
        d = (inter[t * 2 + j].float() - ref.float()).abs().max().item()
        # interpreter f32->bf16 truncation, as documented in the shipped test
        assert d <= 0.04 * rspan + 1e-3, f"fc1 bm16 diff {d} on span {rspan}"

part = torch.full((4, 2, K), 7.0, dtype=torch.float32)
fc2[(srt.numel() // BM, K // 64)](
    inter, w2, s2, wts, part, srt, exp_tab, npad, 8, E,
    inter.stride(0), w2.stride(0), w2.stride(1),
    s2.stride(0), s2.stride(1), K,
    K=N, SCALE_MUL=3.16, BLOCK_M=BM, BLOCK_N=64, BLOCK_K=64,
    BF16_DOT=False, num_warps=1,
)
assert part[3, 0].abs().max().item() == 0.0, "invalid route contributed"
got = part.sum(dim=1).to(x.dtype)
ref = mq.mxfp4_moe_reference(x, w13, s13, w2, s2, ids, wts, 16.0, 3.16)
rspan = ref.abs().max().item()
assert rspan > 1.0, "degenerate combined oracle"
gspan = got.float().abs().max().item()
assert gspan >= 0.5 * rspan, "zero/missing grouped output"
dmax = (got.float() - ref.float()).abs().max().item()
assert dmax <= 0.06 * rspan + 0.5, f"grouped bm16 diff {dmax} on span {rspan}"

# ---- exact epilogue boundaries still exact at BLOCK_M=16 (no rounding
# slack on these inputs: single-term pre-activation, identity clamp) ----
xE = torch.zeros(1, K, dtype=torch.bfloat16)
xE[0, 0] = 0.5
xE[0, 1] = 0.0019683837890625
wE = torch.zeros(1, N, K // 2, dtype=torch.uint8)
wE[0, 0, 0] = 0x22
sE = torch.full((1, N, K // 32), 127, dtype=torch.uint8)
interE = torch.zeros(1, N, dtype=torch.bfloat16)
fc1[(1, N // 64)](
    xE, wE, sE, interE,
    torch.tensor([0] + [1] * (BM - 1), dtype=torch.int32),
    torch.tensor([0], dtype=torch.int32),
    torch.tensor([BM], dtype=torch.int32), 1, 1,
    xE.stride(0), wE.stride(0), wE.stride(1),
    sE.stride(0), sE.stride(1), interE.stride(0),
    K=K, TOP_K=1, CLAMP=16.0, BLOCK_M=BM, BLOCK_N=64, BLOCK_K=64,
    BF16_DOT=False, num_warps=1,
)
assert interE[0, 0].item() == 0.25, interE[0, 0].item()  # pre-round -> 0.25390625
assert interE[0, 1:].abs().max().item() == 0.0, "zero tail"
interE2 = torch.zeros(1, N, dtype=torch.bfloat16)
xE[0, 0] = 0.0
xE[0, 1] = 2.0 ** -22
fc1[(1, N // 64)](
    xE, wE, sE, interE2,
    torch.tensor([0] + [1] * (BM - 1), dtype=torch.int32),
    torch.tensor([0], dtype=torch.int32),
    torch.tensor([BM], dtype=torch.int32), 1, 1,
    xE.stride(0), wE.stride(0), wE.stride(1),
    sE.stride(0), sE.stride(1), interE2.stride(0),
    K=K, TOP_K=1, CLAMP=16.0, BLOCK_M=BM, BLOCK_N=64, BLOCK_K=64,
    BF16_DOT=False, num_warps=1,
)
assert interE2[0, 0].item() == 2.0 ** -44, interE2[0, 0].item()
assert interE2[0, 1:].abs().max().item() == 0.0, "zero tail"

# ---- the real forward, control mode, block_m=16 override end to end, and
# the same call with no overrides at all (off-geometry -> shipped rule,
# even under a live EXTEND scope: the mode alone must not flip it) ----
from sglang.srt.model_executor.forward_batch_info import ForwardMode


class _L:
    pass


lay = _L()
lay.w13_weight, lay.w13_weight_scale = w13, s13
lay.w2_weight, lay.w2_weight_scale = w2, s2
got_f = mq._m5_grouped_moe_forward(
    lay, x, ids, wts, 16.0, 3.16, block_m=BM, bf16_dot=False
)
assert not torch.isnan(got_f.float()).any(), "bounded grid unset a pair row"
assert (got_f.float() - ref.float()).abs().max().item() <= 0.06 * rspan + 0.5
with mq.nano_gemv_decode_step(ForwardMode.EXTEND):
    got_p = mq._m5_grouped_moe_forward(lay, x, ids, wts, 16.0, 3.16)
assert torch.equal(got_p, got_f), "off-geometry EXTEND must run the shipped control"
print("PREFILL_CHECK_OK")
"""


@unittest.skipUnless(
    importlib.util.find_spec("triton") is not None,
    "triton required to interpret the SM120 kernels",
)
class TestM5GroupedPrefillInterpreted(CustomTestCase):
    """Run the new BLOCK_M=16 bookkeeping and the kernel-side BF16 operand
    cast over all 256 scale bytes under Triton's CPU interpreter in a
    subprocess (the flag must precede the triton import). The BF16 tl.dot
    itself is NOT interpreted -- Triton's interpreter mislowers it -- so the
    BF16 operand kernel is exercised only by the opt-in device class below."""

    def test_kernels_under_interpreter(self):
        env = dict(os.environ, TRITON_INTERPRET="1")
        proc = subprocess.run(
            [sys.executable, "-c", _KERNEL_CHECK],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertIn("PREFILL_CHECK_OK", proc.stdout, msg=proc.stderr[-2000:])


_NANO_DEVICE_OK = bool(
    os.environ.get("SGLANG_RUN_MISTRAL5_GROUPED_PREFILL") == "1"
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (12, 0)
)


@unittest.skipUnless(
    _NANO_DEVICE_OK,
    "needs a real SM120 GPU and SGLANG_RUN_MISTRAL5_GROUPED_PREFILL=1 (opt-in "
    "device correctness; no timing, no benchmark)",
)
class TestM5GroupedPrefillDevice(CustomTestCase):
    """On-device correctness of the new prefill path at Nano's real
    geometry, beside the forced control and the torch oracle. The default
    calls run inside a live EXTEND scope -- the production gate -- and the
    aligner spy proves the tiles actually came from that gate."""

    CLAMP, SCALE = 16.0, 3.16

    @classmethod
    def setUpClass(cls):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        cls._EXTEND = ForwardMode.EXTEND
        cls._DECODE = ForwardMode.DECODE
        torch.manual_seed(11)
        dev = torch.device("cuda")
        # Realistic scale bytes (the checkpoint scan saw [61, 125]) and
        # fully random payloads, so all 16 nibbles are live everywhere.
        cls.w13 = torch.randint(
            0, 256, (_E, _N, _K // 2), dtype=torch.uint8, device=dev
        )
        cls.s13 = torch.randint(
            61, 126, (_E, _N, _K // 32), dtype=torch.uint8, device=dev
        )
        cls.w2 = torch.randint(0, 256, (_E, _K, _N // 2), dtype=torch.uint8, device=dev)
        cls.s2 = torch.randint(
            61, 126, (_E, _K, _N // 32), dtype=torch.uint8, device=dev
        )
        layer = _StubLayer(_E, _K, _N)
        for name, bank in (
            ("w13_weight", cls.w13),
            ("w13_weight_scale", cls.s13),
            ("w2_weight", cls.w2),
            ("w2_weight_scale", cls.s2),
        ):
            setattr(layer, name, bank)
        cls.layer = layer

    def _reference(self, x, ids, wts):
        return mxfp4_moe_reference(
            x, self.w13, self.s13, self.w2, self.s2, ids, wts, self.CLAMP, self.SCALE
        )

    @staticmethod
    def _close(got, ref, msg):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        span = ref.abs().max().float().item()
        assert span > 0.0, f"degenerate oracle on {msg}"
        # Non-degenerate guard: an all-zero (or missing) output fails here,
        # not inside the tolerance.
        assert (
            got.float().abs().max().item() >= 0.5 * span
        ), f"zero/missing output on {msg}"
        # A measured bound at the named shapes, not a universal ulp claim:
        # FP32 accumulation order differs between the two dots and the
        # oracle's own reductions; every store boundary is shared.
        assert torch.allclose(
            got.float(), ref.float(), rtol=2e-2, atol=2e-2 * span
        ), f"{msg}: max diff {(got.float() - ref.float()).abs().max().item()} on span {span}"

    def _new_path(self, x, ids, wts, spy=None):
        """The grouped forward with no overrides, inside the production
        EXTEND proof; optionally capture the aligner's tile height."""
        real = mistral5_quant._m5_align_block_size
        seen = spy if spy is not None else []

        def wrapper(topk_ids, block_size, num_experts):
            seen.append(block_size)
            return real(topk_ids, block_size, num_experts)

        with mock.patch.object(mistral5_quant, "_m5_align_block_size", wrapper):
            with mistral5_quant.nano_gemv_decode_step(self._EXTEND):
                out = _m5_grouped_moe_forward(
                    self.layer, x, ids, wts, self.CLAMP, self.SCALE
                )
        return out, seen

    def _run_pair(self, ids):
        m = ids.shape[0]
        x = torch.randn(
            m,
            _K,
            dtype=torch.bfloat16,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(m),
        )
        wts = (
            torch.rand(
                m, ids.shape[1], generator=torch.Generator().manual_seed(1000 + m)
            )
            .to(torch.float32)
            .cuda()
        )
        got, tiles = self._new_path(x, ids, wts)
        ctrl = _m5_grouped_moe_forward(
            self.layer,
            x,
            ids,
            wts,
            self.CLAMP,
            self.SCALE,
            block_m=32 if m <= 256 else 64,
            bf16_dot=False,
        )
        return x, wts, got, ctrl, tiles

    def test_ordinary_shapes_and_band_entry(self):
        for m in (8, 128, 512, 2048):
            ids = (
                torch.randint(
                    0, _E, (m, _TOPK), generator=torch.Generator().manual_seed(m)
                )
                .to(torch.int32)
                .cuda()
            )
            # sprinkle the EP/DP sentinels into every shape
            ids.reshape(-1)[::97] = -1
            ids.reshape(-1)[1::97] = _E
            x, wts, got, ctrl, tiles = self._run_pair(ids)
            self.assertEqual(set(tiles), {_density_block_m(m)}, "aligner spy")
            ref = self._reference(x, ids, wts)
            self._close(got, ref, f"m={m} new vs oracle")
            self._close(ctrl, ref, f"m={m} control vs oracle")
            self._close(got, ctrl, f"m={m} new vs control")

    def test_gate_is_the_mode_not_the_shape_on_device(self):
        # The same 8-row call: unproven and proven-decode scopes must run
        # the shipped control bit-for-bit (spy sees BLOCK_M=32); the EXTEND
        # scope must not (spy sees 16).
        m = 8
        ids = (
            torch.randint(
                0, _E, (m, _TOPK), generator=torch.Generator().manual_seed(77)
            )
            .to(torch.int32)
            .cuda()
        )
        x, wts, got, ctrl, tiles = self._run_pair(ids)
        real = mistral5_quant._m5_align_block_size

        def spy(topk_ids, block_size, num_experts):
            tiles2.append(block_size)
            return real(topk_ids, block_size, num_experts)

        for mode in (None, self._DECODE):
            tiles2 = []
            with mock.patch.object(mistral5_quant, "_m5_align_block_size", spy):
                with mistral5_quant.nano_gemv_decode_step(mode):
                    plain = _m5_grouped_moe_forward(
                        self.layer, x, ids, wts, self.CLAMP, self.SCALE
                    )
            # One aligner call feeds both projections; the identical
            # shipped-tile BLOCK_M of both launches is pinned on CPU.
            self.assertEqual(tiles2, [32], "one aligner call, shipped tile")
            self.assertTrue(torch.equal(plain, ctrl), f"mode={mode} not the control")

    def test_skewed_routing_onto_one_expert(self):
        # 129 tokens x top-10 all to expert 7: BLOCK_M=16 turns this into
        # ~81 m-tiles on one bank -- full multi-tile coverage of one expert.
        ids = torch.full((129, _TOPK), 7, dtype=torch.int32).cuda()
        x, wts, got, ctrl, tiles = self._run_pair(ids)
        self.assertEqual(set(tiles), {16})
        ref = self._reference(x, ids, wts)
        self._close(got, ref, "skewed new vs oracle")
        self._close(got, ctrl, "skewed new vs control")

    def test_discontiguous_valid_and_invalid_mix(self):
        base = (
            [0, -1, 511, 512, -1],
            [600, 600, 2, -1, 5],
            [-1, -1, -1, -1, -1],
            [7, -1, 7, 513, 0],
        )
        # m=9: rows on the new gate, so the invalid-bucket zero stores
        # below run through the BF16 operand kernels, plus one fully
        # padded (EP/DP) row.
        rows = (
            [b + [4, 9, 11, 125, -1] for b in base]
            + [b + [3, 9, 11, 125, 7] for b in base]
            + [[-1] * _TOPK]
        )
        ids = torch.tensor(rows, dtype=torch.int32).cuda()
        x, wts, got, ctrl, _ = self._run_pair(ids)
        ref = self._reference(x, ids, wts)
        self._close(got, ref, "discontiguous vs oracle")
        self._close(got, ctrl, "discontiguous new vs control")
        # the fully-padded row contributes EXACTLY zero (negative padding
        # contract), while its fat router weights are live on other rows
        assert bool((got[8].float() == 0).all())
        assert bool(torch.isfinite(got.float()).all())

    def test_fp32_clamp_boundaries_through_both_operand_forms(self):
        # Single-term pre-activations: the dot has no ordering freedom, so
        # FP32 and BF16 operand forms must agree bit-for-bit with each
        # other and with an oracle computed FROM THE ACTUAL PACKED INPUTS
        # -- including the 2^-22 probe whose squared output vanishes if the
        # pre-round is lost, the rounding-sensitive 0.5 + 0.001968... pair,
        # and the zero tail behind the single live weight row.
        from sglang.srt.layers.quantization.mistral5_quant import (
            clamped_relu2_from_fp32,
        )

        wE = torch.zeros(1, _N, _K // 2, dtype=torch.uint8, device="cuda")
        wE[0, 0, 0] = 0x22  # two exact 1.0 weights in row 0, else zero
        sE = torch.full((1, _N, _K // 32), 127, dtype=torch.uint8, device="cuda")
        fc1 = mistral5_quant._get_triton_kernels()[0]
        deqE = dequant_mxfp4_tensor(wE, sE)[0]  # [_N, _K] fp32
        for slot0, slot1, exact in (
            (0.0, 2.0**-22, 2.0**-44),
            (0.5, 0.0019683837890625, None),
        ):
            xE = torch.zeros(1, _K, dtype=torch.bfloat16, device="cuda")
            xE[0, 0] = slot0
            xE[0, 1] = slot1
            # independent reference from the real packed row geometry: only
            # column 0 sees weights; the rest of the row is exactly zero.
            pre = xE.float() @ deqE.t()  # [1, _K] @ [_K, _N] -> [1, _N];
            # xE[0] would reduce the rank and poison the oracle shape
            ref = clamped_relu2_from_fp32(pre, self.CLAMP, torch.bfloat16)
            self.assertEqual(ref.shape, (1, _N))
            assert bool((ref[0, 1:].float() == 0).all()), "oracle zero tail"
            if exact is not None:
                self.assertEqual(ref[0, 0].item(), exact)
            outs = []
            for bf16 in (False, True):
                inter = torch.full(
                    (1, _N), float("nan"), dtype=torch.bfloat16, device="cuda"
                )
                fc1[(1, _N // 64)](
                    xE,
                    wE,
                    sE,
                    inter,
                    torch.tensor([0] + [1] * 15, dtype=torch.int32, device="cuda"),
                    torch.tensor([0], dtype=torch.int32, device="cuda"),
                    torch.tensor([16], dtype=torch.int32, device="cuda"),
                    1,
                    1,
                    xE.stride(0),
                    wE.stride(0),
                    wE.stride(1),
                    sE.stride(0),
                    sE.stride(1),
                    inter.stride(0),
                    K=_K,
                    TOP_K=1,
                    CLAMP=self.CLAMP,
                    BLOCK_M=16,
                    BLOCK_N=64,
                    BLOCK_K=64,
                    BF16_DOT=bf16,
                    num_warps=1,
                )
                assert bool((inter[0, 1:].float() == 0).all()), "kernel zero tail"
                outs.append(inter)
            assert torch.equal(outs[0], outs[1]), "operand forms disagree"
            assert torch.equal(outs[0], ref), "kernel vs packed-input oracle"

    def _fc2_part(self, aE, wE, sE):
        """Run FC2 over one pair row through both operand forms and return
        the FP32 partials (the grid covers every latent column, so nothing
        is left unset)."""
        fc2 = mistral5_quant._get_triton_kernels()[1]
        outs = {}
        for bf16 in (False, True):
            part = torch.full(
                (1, 1, _K), float("nan"), dtype=torch.float32, device="cuda"
            )
            fc2[(1, _K // 64)](
                aE,
                wE,
                sE,
                torch.ones(1, dtype=torch.float32, device="cuda"),
                part,
                torch.tensor([0] + [1] * 15, dtype=torch.int32, device="cuda"),
                torch.tensor([0], dtype=torch.int32, device="cuda"),
                torch.tensor([16], dtype=torch.int32, device="cuda"),
                1,
                1,
                aE.stride(0),
                wE.stride(0),
                wE.stride(1),
                sE.stride(0),
                sE.stride(1),
                _K,
                K=_N,
                SCALE_MUL=1.0,
                BLOCK_M=16,
                BLOCK_N=64,
                BLOCK_K=64,
                BF16_DOT=bf16,
                num_warps=1,
            )
            outs[bf16] = part
        return outs

    def test_bf16_subnormals_at_endpoint_bytes_exact_or_honest_zero(self):
        # The representability edges the CPU sweep cannot pin remotely, run
        # through FC2's FP32 output -- whose epilogue, unlike FC1's
        # squaring, leaves the evidence. WEIGHT subnormals (scale bytes 0/1
        # under a normal activation make the WEIGHT operand a BF16
        # subnormal): measured on the PRO 6000 SM120, BOTH operand forms
        # keep the exact product, so that is asserted -- any flush or wrong
        # in-between on a future card reports loudly, and is harmless
        # anyway since no such byte exists in the checkpoint's [61, 125]
        # range. ACTIVATION subnormals (the A operand) keep the looser
        # class: exact or an honest zero for the BF16 form, exact for the
        # FP32 control.
        wE = torch.zeros(1, _K, _N // 2, dtype=torch.uint8, device="cuda")
        sE = torch.zeros(1, _K, _N // 32, dtype=torch.uint8, device="cuda")
        for nibble, scale_byte, why in (
            (0x02, 0, "payload 1.0 x 2^-127 (scale byte 0, exact denormal)"),
            (0x01, 1, "payload 0.5 x 2^-126 (scale byte 1)"),
        ):
            with self.subTest(weight=why):
                aE = torch.zeros(1, _N, dtype=torch.bfloat16, device="cuda")
                aE[0, 0] = 1.0  # normal activation; the weight is subnormal
                wE[0, 0, 0] = nibble
                sE[:, :, :] = scale_byte
                outs = self._fc2_part(aE, wE, sE)
                for bf16, tag in ((False, "fp32"), (True, "bf16")):
                    self.assertEqual(
                        outs[bf16][0, 0, 0].item(),
                        2.0**-127,
                        f"{tag} form must keep the subnormal weight: {why}",
                    )
                    assert bool((outs[bf16][0, 0, 1:] == 0).all()), f"{tag} zero tail"
        with self.subTest("subnormal activation against a unit weight"):
            aE = torch.zeros(1, _N, dtype=torch.bfloat16, device="cuda")
            aE[0, 0] = torch.tensor(2.0**-127, dtype=torch.bfloat16)
            wE[0, 0, 0] = 0x02
            sE[:, :, :] = 127
            outs = self._fc2_part(aE, wE, sE)
            self.assertEqual(outs[False][0, 0, 0].item(), 2.0**-127)  # control
            assert bool((outs[False][0, 0, 1:] == 0).all())
            self.assertIn(outs[True][0, 0, 0].item(), (2.0**-127, 0.0))
            assert bool((outs[True][0, 0, 1:] == 0).all())


if __name__ == "__main__":
    unittest.main()
