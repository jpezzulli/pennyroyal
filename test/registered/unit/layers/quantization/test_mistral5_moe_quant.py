"""CPU unit tests for the Mistral 5 (NemoChonk) packed-MXFP4 experts and
paired-MXFP8 dense linears (W2 scope: layers/mistral5_moe.py +
layers/quantization/mistral5_quant.py + mistral5_moe_kernels.py + registry).

Everything here runs on plain torch CPU: the OCP MX helpers are the same
functions the SM120 Triton kernels reproduce per tile (the kernels are also
executed through Triton's CPU interpreter in a subprocess — interpreter
semantics caveat: its f32->fp8 cast truncates, so fp8 payload bytes are
cross-checked only through the torch oracle, while the scale bytes, tile
dequant, grouped bookkeeping and the clamped squared-ReLU epilogue are
checked directly), the FusedMoE weight loader exercises the exact checkpoint
tensor contract (w13_weight, w13_weight_scale, w2_weight, w2_weight_scale via
``weight_loader(param, loaded, target, shard_id=..., expert_id=...)``), and
the end-to-end block test checks the TP1 routing/latent/shared math against
a naive fp32 reference. The one exception is TestMistral5NanoGemvDevice, the
opt-in SM120 correctness class for the packed-MXFP4 decode fast path, which
skips itself unless SGLANG_RUN_MISTRAL5_NANO_GEMV=1 is set on a real (12,0)
card (it is a correctness check against the grouped kernels and the reference,
not a timing harness).
"""

import importlib
import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

import torch
from packaging.version import Version

from sglang.srt.layers.mistral5_moe import (
    Mistral5MLP,
    Mistral5MoE,
    route_logit_space,
    route_score_space,
)
from sglang.srt.layers.quantization import mistral5_quant
from sglang.srt.layers.quantization.mistral5_quant import (
    _NANO_GEMV_GEOMETRY,
    FP8_E4M3_MAX,
    Mistral5Mxfp4MoEMethod,
    Mistral5Mxfp8LinearMethod,
    Mistral5QuantConfig,
    _m5_align_block_size,
    _m5_grouped_moe_forward,
    _nano_gemv_bank_facts,
    _nano_gemv_decode,
    _nano_gemv_supported,
    b12x_gate_ok,
    clamped_relu2_from_fp32,
    clamped_relu2_torch,
    dequant_mxfp4_tensor,
    dequant_mxfp8_weight,
    f32_pow2_to_ue8m0,
    mxfp4_moe_reference,
    mxfp8_group_quantize_torch,
    mxfp8_scale_swizzle_128x4,
    ue8m0_packed_to_f32,
    ue8m0_to_f32,
    unpack_mxfp4,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


def _pow2_u8(exps):
    return torch.tensor([e + 127 for e in exps], dtype=torch.uint8)


def _pow2_f32(exps):
    return ((torch.tensor(exps, dtype=torch.int32) + 127) << 23).view(torch.float32)


class TestMistral5QuantMath(CustomTestCase):
    def test_f32_pow2_to_ue8m0_roundtrip(self):
        exps = [-126, -40, -1, 0, 5, 100, 127]
        scales = _pow2_f32(exps)
        packed = f32_pow2_to_ue8m0(scales)
        self.assertTrue(torch.equal(packed, _pow2_u8(exps)))
        self.assertTrue(
            torch.equal(ue8m0_to_f32(packed), scales),
            "ue8m0 -> f32 roundtrip must be exact",
        )
        zero = f32_pow2_to_ue8m0(torch.zeros(4))
        self.assertTrue(torch.equal(zero, torch.zeros(4, dtype=torch.uint8)))
        # Non-pow-2 inputs (mantissa set) round the exponent UP so a block is
        # never under-scaled past +-448.  3*2^3 = 24 has biased exp 131 -> 132.
        up = f32_pow2_to_ue8m0(_pow2_f32([3]) * 3.0)
        self.assertEqual(int(up.item()), 3 + 127 + 2)

    def test_unpack_mxfp4_all_nibbles(self):
        # byte 0x21 -> low nibble 1 (=0.5, even slot), high nibble 2 (=1.0)
        # byte 0x7F -> low nibble 0xF (=-6.0), high nibble 7 (=+6.0)
        packed = torch.tensor([[0x21, 0x7F]], dtype=torch.uint8)
        vals = unpack_mxfp4(packed)
        self.assertTrue(
            torch.allclose(
                vals, torch.tensor([[0.5, 1.0, -6.0, 6.0]], dtype=torch.float32)
            )
        )
        every = unpack_mxfp4(torch.arange(256, dtype=torch.uint8).view(1, 256))
        self.assertTrue(torch.isfinite(every).all())

    def test_dequant_mxfp4_tensor_scales(self):
        packed = torch.full((4, 16), 0x77, dtype=torch.uint8)  # all +6
        scale = f32_pow2_to_ue8m0(_pow2_f32([0, -2, 1, 3]).view(4, 1))
        out = dequant_mxfp4_tensor(packed, scale)
        self.assertEqual(out.shape, (4, 32))
        ref = torch.full((4, 32), 6.0) * _pow2_f32([0, -2, 1, 3]).view(4, 1)
        self.assertTrue(torch.equal(out, ref))

    def test_ue8m0_packed_expert_endpoints(self):
        """OCP e8m0 contract for PACKED expert bytes vs the dense sentinel."""
        b = torch.tensor([0, 1, 61, 125, 254, 255], dtype=torch.uint8)
        got = ue8m0_packed_to_f32(b)
        self.assertEqual(got[1:].tolist()[:4], [2.0**-126, 2.0**-66, 0.25, 2.0**127])
        self.assertEqual(got[1].item(), 2.0**-126)
        self.assertEqual(got[2].item(), 2.0**-66)
        self.assertEqual(got[3].item(), 2.0**-2)
        self.assertEqual(got[4].item(), 2.0**127)
        self.assertEqual(got[0].item(), 2.0**-127)  # NOT zero
        self.assertTrue(torch.isnan(got[5]))
        # The dense paired path keeps its explicit zero-sentinel decode.
        dense = ue8m0_to_f32(b)
        self.assertEqual(dense[0].item(), 0.0)
        self.assertTrue(torch.isinf(dense[5]) and dense[5] > 0)
        # A packed expert row with a byte-0 scale dequantizes to an exact
        # fp32 denormal (never a silent zero), and the routed reference
        # stays finite.
        w13 = torch.full((1, 32, 32), 0x77, dtype=torch.uint8)
        s13 = torch.zeros(1, 32, 1, dtype=torch.uint8)
        out = dequant_mxfp4_tensor(w13[0], s13[0])
        self.assertTrue(torch.equal(out, torch.full((32, 64), 6.0 * 2.0**-127)))
        x = torch.ones(1, 64, dtype=torch.bfloat16)
        ref = mxfp4_moe_reference(
            x,
            w13,
            s13,
            torch.ones(1, 64, 16, dtype=torch.uint8) * 0x22,
            torch.full((1, 64, 1), 127, dtype=torch.uint8),
            torch.tensor([[0]], dtype=torch.int32),
            torch.ones(1, 1),
            16.0,
            1.0,
        )
        self.assertTrue(torch.isfinite(ref.float()).all())

    def test_clamped_relu2_small_positive_no_cancellation(self):
        """FP32 tanh must not cancel tiny positives (review R3 item 2):
        acc=2^-22 must produce (2^-22)^2 = 2^-44 after the clamp/square,
        while the naive exp quotient collapsed it to exactly 0."""
        acc = torch.tensor([2.0**-22, -(2.0**-22), 0.49609375])
        got = clamped_relu2_from_fp32(acc, 16.0, torch.bfloat16)
        self.assertEqual(got[0].item(), 2.0**-44)
        self.assertEqual(got[1].item(), 0.0)  # negative clamps to zero
        # u=0.031000823 is above the 0.05/16 series boundary?? no: u=acc/16
        # for the third value is 0.031 < 0.05 -> series; verify against
        # double-precision math.
        ref = (16.0 * torch.tanh(acc.double() / 16.0)).float()
        self.assertTrue(
            torch.allclose(
                got[2:].float(),
                torch.square(ref[2:]).to(torch.bfloat16).float(),
                rtol=0.02,
            )
        )
        naive_quot = (
            lambda u: 16.0 * (torch.exp(2.0 * u) - 1.0) / (torch.exp(2.0 * u) + 1.0)
        )(acc / 16.0)
        self.assertEqual(naive_quot[0].item(), 0.0)  # the R3-corrected bug

    def test_mxfp8_group_quantize_pow2_ceil(self):
        rows = [
            torch.full((32,), 448.0),  # exact pow2 scale 2^0
            torch.full((32,), 448.0 * 2),  # 2^1
            torch.full((32,), 447.0),  # not pow2 -> ceil to 2^0
            torch.zeros(32),  # zero block -> scale 1.0
        ]
        x = torch.stack(rows)
        q, s = mxfp8_group_quantize_torch(x)
        self.assertEqual(q.dtype, torch.float8_e4m3fn)
        self.assertEqual(s.shape, (4, 1))
        self.assertEqual([int(v) for v in s.view(-1)], [127, 128, 127, 127])
        self.assertLessEqual(q.to(torch.float32).abs().max().item(), FP8_E4M3_MAX)
        deq = q.to(torch.float32)
        self.assertTrue(torch.equal(deq[3], torch.zeros(32)))

    def test_clamped_relu2_non_gated(self):
        x = torch.tensor([-1e3, -16.0, -1.0, 0.0, 0.5, 16.0, 1e3], dtype=torch.bfloat16)
        y = clamped_relu2_torch(x, 16.0)
        self.assertEqual(y[0].item(), 0.0)
        self.assertEqual(y[2].item(), 0.0)
        c = (16.0 * torch.tanh(x.float() / 16.0)).to(torch.bfloat16)
        ref = torch.relu(c).square()
        self.assertTrue(torch.equal(y, ref))
        # positive saturation bound: y <= bf16(16*tanh) ^2 <= 16^2
        self.assertLessEqual(y[-1].item(), 16.0 * 16.0)

    def test_clamped_relu2_sequence_is_discriminating(self):
        """The expert epilogue must clamp BEFORE any BF16 round.

        Pre-activation 0.5019683837890625 (exact FP32 sum of the BF16 taps
        0.5 + 0.0019683837890625, reachable by a two-1.0 weight row) is a
        BF16 grid midpoint: the specified sequence (FP32 tanh -> BF16 round
        -> squared ReLU) yields bf16(0.5018037558) = 0.5 and final 0.25,
        while pre-rounding the FP32 accumulator first lands on
        bf16(0.50390625) and yields 0.25390625 — the sequences are NOT
        interchangeable and the R1 oracle got this wrong.
        """
        pre = torch.tensor([0.5019683837890625])  # fp32
        right = clamped_relu2_from_fp32(pre, 16.0, torch.bfloat16)
        wrong = torch.square(
            torch.relu(
                (16.0 * torch.tanh(pre.to(torch.bfloat16).float() / 16.0)).to(
                    torch.bfloat16
                )
            )
        )
        self.assertEqual(right.item(), 0.25)
        self.assertEqual(wrong.item(), 0.25390625)
        self.assertNotEqual(right.item(), wrong.item())

    def test_moe_reference_matches_post_round_sequence(self):
        """mxfp4_moe_reference must follow the kernel order end to end."""
        k = 64
        e = 1
        n = 64
        x = torch.zeros(1, k, dtype=torch.bfloat16)
        x[0, 0] = 0.5
        x[0, 1] = 0.0019683837890625
        w13 = torch.zeros(e, n, k // 2, dtype=torch.uint8)
        w13[0, 0, 0] = 0x22  # two exact 1.0 nibbles -> pre = a + b
        s13 = torch.full((e, n, k // 32), 127, dtype=torch.uint8)
        w2 = torch.zeros(e, k, n // 2, dtype=torch.uint8)
        w2[0, 0, 0] = 0x02  # identity readout of activation column 0
        s2 = torch.full((e, k, n // 32), 127, dtype=torch.uint8)
        ids = torch.tensor([[0]], dtype=torch.int32)
        wts = torch.ones(1, 1)
        out = mxfp4_moe_reference(
            x, w13, s13, w2, s2, ids, wts, 16.0, routed_scaling_factor=1.0
        )
        self.assertEqual(out[0, 0].item(), 0.25)  # pre-round oracle => 0.25390625
        self.assertEqual(out[0, 1].item(), 0.0)

    def test_route_score_space_normalized_and_scaled_once(self):
        torch.manual_seed(0)
        e = 32
        logits = torch.randn(4, e) * 4
        bias = torch.zeros(e)
        bias[3] = 10.0  # force expert 3 into every top-k regardless of logits
        weights, ids = route_score_space(
            hidden_states=None,
            gating_output=logits,
            topk=10,
            renormalize=True,
            bias=bias,
            routed_scale=3.16,
        )
        self.assertEqual(ids.dtype, torch.int32)
        scores = logits.sigmoid()
        selected = scores.gather(1, ids.long())
        # selection happens in score+bias space and the *unbiased* sigmoid
        # scores (not the biased ones) are the weights
        self.assertTrue((ids == 3).any(dim=1).all())
        biased_ok = torch.topk(scores + bias, k=10, dim=-1, sorted=False)[1]
        for r, b in zip(ids.long(), biased_ok):
            self.assertEqual(set(r.tolist()), set(b.tolist()))
        ref = selected / (selected.sum(-1, keepdim=True) + 1e-20) * 3.16
        self.assertTrue(torch.allclose(weights.float(), ref, atol=1e-5))
        self.assertTrue(
            torch.allclose(weights.sum(-1), torch.full((4,), 3.16), atol=1e-3)
        )

    def test_route_logit_space(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        bias = torch.tensor([0.0, 0.0, 0.0, -100.0])
        weights, ids = route_logit_space(
            hidden_states=None,
            gating_output=logits,
            topk=3,
            renormalize=True,
            bias=bias,
        )
        self.assertEqual(set(ids[0].tolist()), {0, 1, 2})
        sig_full = logits.sigmoid()
        sig = sig_full.gather(1, ids.long())
        self.assertTrue(
            torch.allclose(weights.float(), sig / sig.sum(-1, keepdim=True), atol=1e-5)
        )


class _FakeLayer(torch.nn.Module):
    """Minimal stand-in exercising the create_weights contract."""

    def __init__(self, moe_runner_config=None):
        super().__init__()
        self.moe_runner_config = moe_runner_config


class TestMistral5QuantMethods(CustomTestCase):
    @staticmethod
    def _cfg():
        return Mistral5QuantConfig(has_mxfp8_linears=True)

    def test_mxfp8_linear_pack_and_apply(self):
        torch.manual_seed(3)
        n, k = 128, 64
        method = Mistral5Mxfp8LinearMethod(self._cfg()._mxfp8_fp8_config)
        self.assertFalse(method._native)  # CPU host -> bundled exact kernel
        layer = _FakeLayer()
        method.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
        )
        self.assertEqual(
            {name for name, _ in layer.named_parameters()},
            {"weight", "weight_scale_inv"},
        )
        w = torch.randn(n, k, dtype=torch.bfloat16)
        s = _pow2_f32([0, -3]).repeat(n, 1)
        layer.weight.data.copy_(w)
        layer.weight_scale_inv.data.copy_(s)
        weight_param = layer.weight
        scale_param = layer.weight_scale_inv
        method.process_weights_after_loading(layer)
        # Rebound in place: the sharded (QKV / row-parallel) loader attrs
        # survive the dtype switch (updates themselves are refused).
        self.assertIs(layer.weight, weight_param)
        self.assertIs(layer.weight_scale_inv, scale_param)
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.weight_scale_inv.dtype, torch.uint8)
        self.assertEqual(tuple(layer.weight_scale_inv.shape), (n, k // 32))
        # packing divides by the checkpoint pow-2 scale (no requantization):
        # dequant(pack(w)) reproduces w within e4m3 rounding (7-bit payload
        # mantissa -> <= ~6% relative), never a requantized scale.
        deq = dequant_mxfp8_weight(layer.weight.data, layer.weight_scale_inv.data)
        self.assertTrue(torch.allclose(deq, w.float(), rtol=0.13, atol=0.02))

        x = torch.randn(6, k, dtype=torch.bfloat16)
        out = method.apply(layer, x)
        q, xs = mxfp8_group_quantize_torch(x)
        manual = (
            q.to(torch.float32) * ue8m0_to_f32(xs).repeat_interleave(32, dim=1)
        ) @ deq.t()
        # CPU reference must round at the SAME BF16 store boundary as the
        # CUDA kernel (acc -> BF16 -> bias), bit-for-bit.
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, manual.to(torch.bfloat16)))
        # Transposed 2-D activation (M=24 rows, K-major view): the pack/quant
        # buffers must still be row-major; R1's empty_like-on-a-transpose
        # produced stride-(1,M) fp8 storage with overlapping writes.
        xt = torch.randn(k, 24, dtype=torch.bfloat16).t()
        self.assertNotEqual(xt.stride(1), 1)
        out_t = method.apply(layer, xt)
        self.assertEqual(out_t.shape, (24, n))
        self.assertEqual(out_t.dtype, torch.bfloat16)
        q_t, xs_t = mxfp8_group_quantize_torch(xt.contiguous())
        manual_t = (
            q_t.to(torch.float32) * ue8m0_to_f32(xs_t).repeat_interleave(32, dim=1)
        ) @ deq.t()
        self.assertTrue(torch.equal(out_t, manual_t.to(torch.bfloat16)))
        out_b = method.apply(layer, x.view(2, 3, k), bias=torch.randn(n))
        self.assertEqual(out_b.shape, (2, 3, n))

        # Repeat post-load is a no-op (startup-only packing), not a requant
        # of packed storage:
        before = layer.weight.data.view(torch.uint8).clone()
        method.process_weights_after_loading(layer)
        self.assertTrue(torch.equal(layer.weight.data.view(torch.uint8), before))

    def test_mxfp8_packed_layers_reject_hot_update(self):
        import sglang.srt.model_executor.model_runner_components.weight_updater as wu

        n, k = 64, 64
        method = Mistral5Mxfp8LinearMethod(self._cfg()._mxfp8_fp8_config)
        layer = _FakeLayer()
        method.quant_method = method  # weight_updater walks module.quant_method
        method.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
        )
        self.assertIsNone(method.rejects_weight_update(layer, "update_from_x"))
        layer.weight.data.copy_(torch.randn(n, k, dtype=torch.bfloat16))
        layer.weight_scale_inv.data.copy_(_pow2_f32([0, -3]).repeat(n, 1))
        method.process_weights_after_loading(layer)
        reason = method.rejects_weight_update(layer, "update_weights_from_disk")
        self.assertIsInstance(reason, str)
        self.assertIn("packed", reason.lower())
        # A BF16 A/B-parity launch (no packing performed) stays reloadable.
        plain = _FakeLayer()
        self.assertIsNone(method.rejects_weight_update(plain, "any"))
        del wu

    def test_mxfp8_pack_refuses_wrong_dtypes(self):
        method = Mistral5Mxfp8LinearMethod(self._cfg()._mxfp8_fp8_config)
        layer = _FakeLayer()
        method.create_weights(
            layer,
            input_size_per_partition=64,
            output_partition_sizes=[64],
            input_size=64,
            output_size=64,
            params_dtype=torch.bfloat16,
        )
        # A naive reload would drop an FP32 2^-13 scale into uint8 storage;
        # without the packed marker the post-load must refuse, not silently
        # treat the layer as already packed.
        layer.weight.data = torch.zeros(64, 64, dtype=torch.float8_e4m3fn)
        layer.weight_scale_inv.data = torch.zeros(64, 2, dtype=torch.uint8)
        with self.assertRaises(ValueError):
            method.process_weights_after_loading(layer)

    def test_mxfp4_moe_create_weights_shapes(self):
        cfg = self._cfg()
        e, k, n = 4, 64, 128
        method = Mistral5Mxfp4MoEMethod(cfg, prefix="x.experts")
        layer = _FakeLayer(moe_runner_config=types.SimpleNamespace(is_gated=False))
        loader = object()
        method.create_weights(
            layer,
            num_experts=e,
            hidden_size=k,
            intermediate_size_per_partition=n,
            params_dtype=torch.bfloat16,
            weight_loader=loader,
        )
        shapes = {
            "w13_weight": (e, n, k // 2),
            "w13_weight_scale": (e, n, k // 32),
            "w2_weight": (e, k, n // 2),
            "w2_weight_scale": (e, k, n // 32),
        }
        for name, shape in shapes.items():
            param = dict(layer.named_parameters())[name]
            self.assertEqual(tuple(param.shape), shape, name)
            self.assertEqual(param.dtype, torch.uint8, name)
            self.assertIs(getattr(param, "weight_loader", None), loader, name)
        self.assertEqual(layer.w13_weight_scale.quant_method, "block")
        self.assertIsNone(method.runner)
        # Packed residency: post-load processing must not expand anything.
        method.process_weights_after_loading(layer)
        for name in shapes:
            self.assertEqual(getattr(layer, name).dtype, torch.uint8, name)

    def _grouped_fixture(self, e, k, n, m, topk, seed):
        g = torch.Generator().manual_seed(seed)
        w13 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, generator=g)
        s13 = torch.randint(120, 132, (e, n, k // 32), dtype=torch.uint8, generator=g)
        w2 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, generator=g)
        s2 = torch.randint(120, 132, (e, k, n // 32), dtype=torch.uint8, generator=g)
        ids = torch.stack([torch.randperm(e, generator=g)[:topk] for _ in range(m)]).to(
            torch.int32
        )
        weights = torch.rand(m, topk, generator=g)
        x = torch.randn(m, k, generator=g, dtype=torch.float32).to(torch.bfloat16)
        return w13, s13, w2, s2, ids, weights, x

    def test_mxfp4_moe_reference_matches_naive_dequant(self):
        """Multi-expert grouped fixture == per-slot naive walk (fp32)."""
        e, k, n, m, topk = 8, 64, 128, 6, 3
        w13, s13, w2, s2, ids, weights, x = self._grouped_fixture(
            e, k, n, m, topk, seed=11
        )
        got = mxfp4_moe_reference(x, w13, s13, w2, s2, ids, weights, 16.0, 3.16)
        deq1 = dequant_mxfp4_tensor(w13, s13)
        deq2 = dequant_mxfp4_tensor(w2, s2)
        ref = torch.zeros(m, k, dtype=torch.float32)
        for t in range(m):
            for j in range(topk):
                eid = int(ids[t, j])
                h = x[t].float() @ deq1[eid].t()
                act = clamped_relu2_from_fp32(h, 16.0, x.dtype)
                ref[t] += (act.float() @ deq2[eid].t()) * weights[t, j]
        ref *= 3.16
        self.assertTrue(
            torch.allclose(got.float(), ref, rtol=2e-2, atol=0.35),
            f"max diff {(got.float() - ref).abs().max().item()}",
        )

    def test_mxfp4_moe_reference_skips_invalid_routes(self):
        """-1 routes (DP padding) must contribute exactly zero — and must
        not wrap to the last expert through Python negative indexing."""
        e, k, n = 4, 64, 128
        w13, s13, w2, s2, _, _, x = self._grouped_fixture(e, k, n, 2, 2, seed=31)
        ids = torch.tensor([[0, -1], [1, -1]], dtype=torch.int32)
        weights = torch.tensor([[0.5, 9.0], [0.5, 9.0]])  # fat weight on -1
        base = mxfp4_moe_reference(
            x[:2, :],
            w13,
            s13,
            w2,
            s2,
            ids[:, :1].contiguous(),
            weights[:, :1].contiguous(),
            16.0,
            3.16,
        )
        with_invalid = mxfp4_moe_reference(
            x[:2, :], w13, s13, w2, s2, ids, weights, 16.0, 3.16
        )
        self.assertTrue(
            torch.equal(base, with_invalid),
            f"invalid route leaked: {(base - with_invalid).abs().max()}",
        )
        # out-of-range positive ids likewise skipped, not crashed
        ids2 = torch.tensor([[0, 99], [2, 99]], dtype=torch.int32)
        with_oor = mxfp4_moe_reference(
            x[:2, :], w13, s13, w2, s2, ids2, weights, 16.0, 3.16
        )
        self.assertTrue(
            torch.equal(
                with_oor,
                mxfp4_moe_reference(
                    x[:2, :],
                    w13,
                    s13,
                    w2,
                    s2,
                    ids2[:, :1].contiguous(),
                    weights[:, :1].contiguous(),
                    16.0,
                    3.16,
                ),
            )
        )
        self.assertTrue(torch.isfinite(with_oor.float()).all())


class TestMistral5B12xSelection(CustomTestCase):
    """SM120 paired-MXFP8 -> FlashInfer b12x: the selection gate (every
    exclusion, including the version probes FlashInfer itself enforces), the
    load-time scale layout and the apply-time dispatch boundary. All CPU: the
    gate is driven with facts, the serving-time backend initialization is run for
    real, and the GEMM wrapper and Triton packer are stubbed."""

    @staticmethod
    def _facts(**over):
        """An eligible host: actual SM120, auto policy, FlashInfer that claims
        b12x for cc 120, a CUDA 13 toolkit and CuTe DSL 4.8."""
        facts = dict(
            capability=(12, 0),
            policy_is_auto=True,
            api_supports_b12x=True,
            cuda_version="13.0",
            dsl_version="4.8.0",
        )
        facts.update(over)
        return facts

    def test_gate_takes_every_eligible_projection(self):
        for n, k in ((128, 128), (3072, 4096), (4096, 3072), (1024, 16384)):
            with self.subTest(n=n, k=k):
                self.assertTrue(b12x_gate_ok(n, k, **self._facts()))

    def test_gate_exclusions(self):
        ok, f = self._facts(), self._facts
        cases = [
            ("no cuda", f(capability=(-1, -1)), 4096, 3072),
            ("sm100 keeps the handoff path", f(capability=(10, 0)), 4096, 3072),
            ("sm121/GB10 is out of auto", f(capability=(12, 1)), 4096, 3072),
            ("explicit --fp8-gemm-backend", f(policy_is_auto=False), 4096, 3072),
            ("flashinfer without b12x", f(api_supports_b12x=False), 4096, 3072),
            ("nvcc 12.8 under a cu13 wheel", f(cuda_version="12.8"), 4096, 3072),
            ("no cuda toolkit found", f(cuda_version=None), 4096, 3072),
            ("cute-dsl 4.6.0rc1 is below 4.6.0", f(dsl_version="4.6.0rc1"), 4096, 3072),
            ("no cute-dsl wheel", f(dsl_version=None), 4096, 3072),
            ("unparsable version", f(dsl_version="not-a-version"), 4096, 3072),
            ("K is not a BK128 tile", ok, 4096, 3008),
            ("K below the floor", ok, 4096, 64),
            ("N below the floor", ok, 64, 4096),
            ("N not 128-aligned (TP shard)", ok, 296, 4096),
        ]
        for label, facts, n, k in cases:
            with self.subTest(case=label):
                self.assertFalse(b12x_gate_ok(n, k, **facts))

    @unittest.skipUnless(
        importlib.util.find_spec("flashinfer") is not None,
        "drives FlashInfer's real version probe and backend table",
    )
    def test_probes_match_flashinfer_own_checks(self):
        """The gate must decline what FlashInfer would refuse at call time, and
        a probe that cannot answer must decline rather than raise."""
        import importlib.metadata as md

        import flashinfer.jit.cpp_ext as cpp_ext

        probe = mistral5_quant._b12x_host_versions
        # FlashInfer's own backend table: b12x is claimed for SM12x, not SM100.
        self.assertTrue(mistral5_quant._b12x_api_supports_b12x(120))
        self.assertFalse(mistral5_quant._b12x_api_supports_b12x(100))
        try:
            for nvcc, want in (
                (Version("13.5"), "13.5"),
                (Version("12.8"), "12.8"),
                (RuntimeError("nvcc not found"), None),
            ):
                probe.cache_clear()
                spec = (
                    {"side_effect": nvcc}
                    if isinstance(nvcc, Exception)
                    else {"return_value": nvcc}
                )
                with mock.patch.object(cpp_ext, "get_cuda_version", **spec):
                    cuda, _ = probe()
                self.assertEqual(cuda, want, f"nvcc={nvcc}")
            probe.cache_clear()
            with mock.patch.object(
                cpp_ext, "get_cuda_version", return_value=Version("13.0")
            ), mock.patch.object(
                md, "version", side_effect=md.PackageNotFoundError("nope")
            ):
                self.assertEqual(probe(), ("13.0", None))  # missing wheel declines
            # A cu13 torch wheel on a CUDA 12.8 toolkit: everything else is
            # eligible, and the real probe still refuses the GEMM.
            probe.cache_clear()
            with mock.patch.object(
                cpp_ext, "get_cuda_version", return_value=Version("12.8")
            ), mock.patch.object(
                mistral5_quant, "_b12x_policy_is_auto", return_value=True
            ), mock.patch.object(
                mistral5_quant, "is_flashinfer_available", return_value=True
            ), mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(12, 0)
            ):
                self.assertFalse(
                    mistral5_quant._b12x_supported(4096, 3072, torch.device("cuda:0"))
                )
        finally:
            probe.cache_clear()

    @unittest.skipUnless(
        importlib.util.find_spec("flashinfer") is not None,
        "the gate reads FlashInfer's real b12x backend table",
    )
    def test_serving_initializer_rewrites_auto_but_b12x_still_takes_it(self):
        """The default SM120 serving path: scheduler.py initializes the FP8 GEMM
        config before the model loads, and that rewrites the resolved global
        auto -> cutlass on SM120. The gate must read the CONFIGURED policy, so
        auto keeps b12x and every explicit preference does not."""
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.runtime_context import get_context

        saved = fp8_utils.FP8_GEMM_RUNNER_BACKEND
        # A direct call with no published context keeps the ServerArgs default.
        self.assertTrue(mistral5_quant._b12x_policy_is_auto())
        try:
            for preference, want in (
                ("auto", True),
                ("cutlass", False),
                ("flashinfer_cutlass", False),
                ("triton", False),
            ):
                with self.subTest(
                    preference=preference
                ), get_context().override_server_args(
                    model_path="dummy", fp8_gemm_runner_backend=preference
                ), mock.patch.object(
                    fp8_utils, "is_sm120_supported", return_value=True
                ), mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(12, 0)
                ), mock.patch.object(
                    mistral5_quant, "is_flashinfer_available", return_value=True
                ), mock.patch.object(
                    mistral5_quant,
                    "_b12x_host_versions",
                    return_value=("13.0", "4.8.0"),
                ):
                    fp8_utils.initialize_fp8_gemm_config()
                    self.assertFalse(
                        fp8_utils.get_fp8_gemm_runner_backend().is_auto(),
                        "SM120 initialization must have rewritten the global",
                    )
                    self.assertEqual(
                        mistral5_quant._b12x_supported(
                            4096, 3072, torch.device("cuda:0")
                        ),
                        want,
                    )
        finally:
            fp8_utils.FP8_GEMM_RUNNER_BACKEND = saved

    def _loaded(self, method, n, k):
        layer = _FakeLayer()
        method.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
        )
        g = torch.Generator().manual_seed(7)
        layer.weight.data.copy_(torch.randn(n, k, generator=g) * 0.1)
        # Distinct power-of-2 exponent per scale column, so a wrong scale
        # layout cannot pass by symmetry.
        layer.weight_scale_inv.data.copy_(
            _pow2_f32(list(range(-3, -3 + k // 32))).repeat(n).view(n, k // 32)
        )
        return layer

    def test_prep_falls_back_off_sm120(self):
        """This host (no CUDA, and the gate is device-checked) must keep the
        released packing exactly: row-major UE8M0 scales, no b12x parameter."""
        method = Mistral5Mxfp8LinearMethod(
            Mistral5QuantConfig(has_mxfp8_linears=True)._mxfp8_fp8_config
        )
        layer = self._loaded(method, 256, 128)
        method.process_weights_after_loading(layer)
        self.assertFalse(getattr(layer, "_mistral5_mxfp8_b12x", True))
        self.assertFalse(hasattr(layer, "weight_scale_inv_b12x"))
        self.assertEqual(tuple(layer.weight_scale_inv.shape), (256, 4))

    def test_prep_swizzles_once_and_still_refuses_hot_updates(self):
        n, k = 256, 128
        method = Mistral5Mxfp8LinearMethod(
            Mistral5QuantConfig(has_mxfp8_linears=True)._mxfp8_fp8_config
        )
        layer = self._loaded(method, n, k)
        with mock.patch(
            "sglang.srt.layers.quantization.mistral5_quant._b12x_supported",
            return_value=True,
        ) as gate:
            method.process_weights_after_loading(layer)
        self.assertTrue(layer._mistral5_mxfp8_b12x)
        self.assertEqual(gate.call_args[0][:2], (n, k))
        scale_u8 = layer.weight_scale_inv.data
        self.assertEqual(scale_u8.dtype, torch.uint8)
        self.assertEqual(tuple(scale_u8.shape), (n, k // 32))
        swizzled = layer.weight_scale_inv_b12x
        self.assertEqual(tuple(swizzled.shape), (n * (k // 32),))
        self.assertTrue(
            torch.equal(swizzled, mxfp8_scale_swizzle_128x4(scale_u8)),
            "weight scale was not re-laid once into the 128x4 layout",
        )
        # A permutation of the same bytes, not a requantization.
        self.assertTrue(
            torch.equal(swizzled.sort().values, scale_u8.reshape(-1).sort().values)
        )
        reason = method.rejects_weight_update(layer, "update_weights_from_disk")
        self.assertIsInstance(reason, str)
        # Repeat post-load stays a no-op (no second swizzle of swizzled bytes).
        before = swizzled.clone()
        method.process_weights_after_loading(layer)
        self.assertTrue(torch.equal(layer.weight_scale_inv_b12x, before))

    class _StubActQuant:
        """Stand-in for ``_m5_act_quant_kernel``: records the launch contract
        and writes row 0 only, so the test can see the padded zero tail."""

        def __init__(self):
            self.launches = []

        def __getitem__(self, grid):
            def launch(x, q, sf, m, **kw):
                self.launches.append({"grid": tuple(grid), "m": m, "kw": kw})
                q.view(torch.uint8).fill_(0)
                sf[:] = 0
                sf[: kw["GROUPS"]] = 127

            return launch

    def _dispatch(self, n, k, bias, x_builder):
        method = Mistral5Mxfp8LinearMethod(
            Mistral5QuantConfig(has_mxfp8_linears=True)._mxfp8_fp8_config
        )
        layer = self._loaded(method, n, k)
        with mock.patch(
            "sglang.srt.layers.quantization.mistral5_quant._b12x_supported",
            return_value=True,
        ):
            method.process_weights_after_loading(layer)
        stub, calls = self._StubActQuant(), []

        def fake_mm(q_input, weight_t, x_scale, weight_scale, **kw):
            calls.append((q_input, weight_t, x_scale, weight_scale, kw))
            return torch.full(
                (q_input.shape[0], weight_t.shape[1]), 3.0, dtype=kw["out_dtype"]
            )

        with mock.patch(
            "sglang.srt.layers.quantization.mistral5_quant._get_triton_kernels",
            return_value=(None, None, stub, None),
        ), mock.patch(
            "sglang.srt.layers.quantization.fp8_utils.flashinfer_mm_mxfp8",
            fake_mm,
            create=True,
        ):
            out = method.apply(layer, x_builder(k), bias)
        return out, stub, calls, layer

    def test_apply_dispatches_the_b12x_contract(self):
        n, k, m = 256, 128, 6
        bias = torch.ones(n, dtype=torch.bfloat16)
        out, stub, calls, layer = self._dispatch(
            n, k, bias, lambda k: torch.randn(m, k, dtype=torch.bfloat16)
        )
        self.assertEqual(len(calls), 1)
        q_input, weight_t, x_scale, weight_scale, kw = calls[0]
        # b12x operands: e4m3 A row-major, W[N,K] passed transposed (no copy),
        # both scales flat 128x4 uint8, BF16 out, 8x4 layout off, b12x pinned.
        self.assertEqual(q_input.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(q_input.shape), (m, k))
        self.assertEqual(q_input.stride(1), 1)
        self.assertEqual(tuple(weight_t.shape), (k, n))
        self.assertEqual(weight_t.stride(), (1, k))
        self.assertIs(weight_scale, layer.weight_scale_inv_b12x)
        self.assertEqual(x_scale.dtype, torch.uint8)
        self.assertEqual(x_scale.ndim, 1)
        self.assertEqual(x_scale.numel(), 128 * (k // 32))  # rows padded to 128
        self.assertEqual(int((x_scale == 0).sum()), x_scale.numel() - (k // 32))
        self.assertEqual(kw["backend"], "b12x")
        self.assertFalse(kw["use_8x4_sf_layout"])
        self.assertIs(kw["out_dtype"], torch.bfloat16)
        launch = stub.launches[0]
        self.assertEqual(launch["grid"], (m, 1))
        self.assertTrue(launch["kw"]["SF_SWIZZLE"])
        self.assertEqual(launch["kw"]["GROUPS"], k // 32)
        self.assertEqual(launch["kw"]["K"], k)
        # The stubbed GEMM returns BF16 3.0; the bias must be added after that
        # store boundary and keep the row/feature shape and dtype.
        self.assertEqual(out.shape, (m, n))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, torch.full((m, n), 4.0, dtype=torch.bfloat16)))

    def test_apply_keeps_batch_dims_transposed_input_and_empty_batch(self):
        n, k = 128, 128
        out, _, calls, _ = self._dispatch(
            n, k, None, lambda k: torch.randn(2, 3, k, dtype=torch.bfloat16)
        )
        self.assertEqual(out.shape, (2, 3, n))
        self.assertEqual(out.dtype, torch.bfloat16)
        # A transposed activation must not reach the packer stride-(1, M).
        out_t, _, calls_t, _ = self._dispatch(
            n, k, None, lambda k: torch.randn(k, 24, dtype=torch.bfloat16).t()
        )
        self.assertEqual(out_t.shape, (24, n))
        self.assertEqual(calls_t[0][0].stride(1), 1)
        # Empty batch: no GEMM at all, just the zero-row result (b12x needs a
        # non-empty M).
        out_e, stub_e, calls_e, _ = self._dispatch(
            n, k, torch.randn(n), lambda k: torch.randn(0, k, dtype=torch.bfloat16)
        )
        self.assertEqual(out_e.shape, (0, n))
        self.assertEqual(calls_e, [])
        self.assertEqual(stub_e.launches, [])

    def test_scale_swizzle_matches_the_interleave_offset_formula(self):
        for r, c in ((128, 4), (256, 8), (192, 3), (40, 1), (128, 96)):
            with self.subTest(r=r, c=c):
                scale = (
                    ((torch.arange(r * c) + 1).remainder(250) + 1)
                    .to(torch.uint8)
                    .view(r, c)
                )
                r_pad, c_pad = ((r + 127) // 128) * 128, ((c + 3) // 4) * 4
                flat = mxfp8_scale_swizzle_128x4(scale)
                self.assertEqual(flat.numel(), r_pad * c_pad)
                written = set()
                for rr in range(r):
                    for cc in range(c):
                        off = (
                            ((rr // 128) * (c_pad // 4) + cc // 4) * 512
                            + (rr % 32) * 16
                            + ((rr % 128) // 32) * 4
                            + cc % 4
                        )
                        written.add(off)
                        self.assertEqual(int(flat[off]), int(scale[rr, cc]))
                self.assertEqual(len(written), r * c)
                for off in set(range(r_pad * c_pad)) - written:
                    self.assertEqual(int(flat[off]), 0, "padding is not zeroed")


class TestMistral5Align(CustomTestCase):
    """Property checks for the Nano-local torch grouping (R3 item 1): the
    generic sgl-kernel AOT align lacks the publish barrier on SM120, so
    Nano must never route through it."""

    def _configs(self):
        g = torch.Generator().manual_seed(7)
        cases = []
        for m, topk, bm, e in (
            (1, 2, 32, 8),
            (6, 2, 32, 8),
            (6, 3, 64, 8),
            (24, 10, 32, 512),  # decode M=24 with real expert count (240 pairs)
            (28, 10, 64, 512),  # decode M=28 (280 pairs)
            (2048, 4, 64, 512),  # full prefill (8192 pairs)
            (2048, 10, 32, 512),
        ):
            ids = torch.stack(
                [torch.randperm(e, generator=g)[:topk] for _ in range(m)]
            ).to(torch.int32)
            cases.append((ids, bm, e))
        skew = torch.tensor(
            [[0, 0, 511], [-1, 3, 3], [2, -1, 511], [5, 5, 5]], dtype=torch.int32
        )
        cases.append((skew, 32, 8))
        return cases

    def test_alignment_properties(self):
        for ids, bm, e in self._configs():
            with self.subTest(m=ids.shape[0], topk=ids.shape[1], bm=bm, e=e):
                self._check(ids, bm, e)

    def _check(self, ids, bm, e):
        numel = ids.numel()
        flat = ids.reshape(-1).tolist()
        sorted_ids, expert_ids, npad = _m5_align_block_size(ids, bm, e)
        cap = ((numel + (e + 1) * (bm - 1) + bm - 1) // bm) * bm
        self.assertEqual(sorted_ids.shape, (cap,))
        self.assertEqual(expert_ids.shape, (cap // bm,))
        self.assertEqual(sorted_ids.dtype, torch.int32)
        np = int(npad.item())
        self.assertEqual(np % bm, 0)

        counts = [0] * (e + 1)
        for eid in flat:
            counts[eid if 0 <= eid < e else e] += 1
        self.assertEqual(np, sum(((c + bm - 1) // bm) * bm for c in counts))

        head = sorted_ids[:np].tolist()
        real = sorted(p for p in head if p != numel)
        # every routed pair exactly once; the rest is padding sentinel
        self.assertEqual(real, list(range(numel)))
        table = expert_ids.tolist()
        for bi in range(np // bm):
            ex = table[bi]
            for p in head[bi * bm : (bi + 1) * bm]:
                if p == numel:
                    continue  # padding slot
                bucket = flat[p] if 0 <= flat[p] < e else e
                if ex == -1:
                    self.assertEqual(bucket, e, "invalid-row block mislabeled")
                else:
                    self.assertEqual(bucket, ex, "foreign expert row in block")
        # tail past the padded count is inert
        self.assertTrue(all(v == numel for v in sorted_ids[np:].tolist()))
        self.assertTrue(all(v == -1 for v in expert_ids[np // bm :].tolist()))
        # deterministic: the stable intra-expert order is pair order
        again = _m5_align_block_size(ids, bm, e)
        self.assertTrue(torch.equal(sorted_ids, again[0]))
        self.assertTrue(torch.equal(expert_ids, again[1]))
        # invalid (-1) routes must be covered by sentinel-bucket blocks so
        # the grouped kernels can zero their contribution
        self.assertGreaterEqual(counts[e], 0)


@unittest.skipUnless(
    __import__("importlib").util.find_spec("triton") is not None,
    "triton required to launch the grouped MoE forward",
)
class TestMistral5GroupedGrid(CustomTestCase):
    """FC1/FC2 launch bound of the grouped forward, with the kernels stubbed
    so this pins the grid handed to both projections (not their arithmetic).

    The aligner reserves a partial tile per bucket -- ``(E + 1) * (block_m -
    1)`` padding slots -- so a capacity-sized launch is ~(E + 1) tiles however
    small the batch: at top-10 / E=512 / block_m=32 / M=1 that is 498 tiles
    per projection while at most 10 can hold a route. A bucket of ``c`` routes
    occupies ``ceil(c / block_m) <= c`` tiles, the padded invalid-route bucket
    included (out-of-range ids all land there, and ``ceil(c / block_m) <= c``
    holds for every ``c >= 1``), and the aligner packs the buckets with no
    gaps, so the tiles that can do work are exactly ``num_post / block_m`` of
    them -- at most the token/expert pair count, all below it. Clamping the
    launch to ``min(capacity, m * top_k)`` therefore drops only tiles that
    would exit on the padded-count check, and both bounds come from shapes
    (``num_post`` is never read back), so cuda-graph capture still sees a grid
    that does not depend on where the router put its routes.
    """

    class _StubKernel:
        """Stand-in for a triton kernel: records ``fc1[(grid)](...)``."""

        def __init__(self, name, launches):
            self.name = name
            self.launches = launches

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                self.launches.append((self.name, tuple(grid)))

            return launch

    def _launch_bounds(self, ids, e, k=64, n=128):
        """Grid of each projection launch, plus the aligner's tile counts."""
        m, top_k = ids.shape
        layer = _FakeLayer()
        layer.w13_weight = torch.zeros(e, n, k // 2, dtype=torch.uint8)
        layer.w13_weight_scale = torch.zeros(e, n, k // 32, dtype=torch.uint8)
        layer.w2_weight = torch.zeros(e, k, n // 2, dtype=torch.uint8)
        layer.w2_weight_scale = torch.zeros(e, k, n // 32, dtype=torch.uint8)
        launches = []
        stubs = (
            self._StubKernel("fc1", launches),
            self._StubKernel("fc2", launches),
            None,
            None,
        )
        with mock.patch(
            "sglang.srt.layers.quantization.mistral5_quant" "._get_triton_kernels",
            return_value=stubs,
        ):
            _m5_grouped_moe_forward(
                layer,
                torch.zeros(m, k, dtype=torch.bfloat16),
                ids,
                torch.full((m, top_k), 0.1),
                16.0,
                1.0,
            )
        # same rule the forward uses to pick the tile height
        block_m = 32 if m <= 256 else 64
        sorted_ids, _, num_post = _m5_align_block_size(ids, block_m, e)
        self.assertEqual([name for name, _ in launches], ["fc1", "fc2"])
        return {
            "fc1_m": launches[0][1][0],
            "fc2_m": launches[1][1][0],
            "fc1_n": launches[0][1][1],
            "fc2_k": launches[1][1][1],
            "capacity": sorted_ids.numel() // block_m,
            "populated": int(num_post.item()) // block_m,
            "pairs": m * top_k,
        }

    def _check(self, ids, e):
        b = self._launch_bounds(ids, e)
        self.assertEqual(b["fc1_m"], b["fc2_m"], "projections disagree")
        self.assertEqual((b["fc1_n"], b["fc2_k"]), (2, 1))
        self.assertEqual(
            b["fc1_m"],
            min(b["capacity"], b["pairs"]) if b["pairs"] else b["capacity"],
        )
        self.assertGreaterEqual(b["fc1_m"], b["populated"], "populated tile lost")
        return b

    def _sentinels(self, ids, e):
        """In-place mix of -1, ==E and >E invalid ids plus repeated ids."""
        flat = ids.reshape(-1)
        self.assertGreaterEqual(flat.numel(), 6)
        flat[0] = -1
        flat[1] = e
        flat[2] = e + 7
        flat[3] = flat[0]  # repeated invalid id
        flat[4] = flat[5]  # repeated valid id
        return ids

    def test_one_token_decode_grid(self):
        rows = (
            (3, 3, 7, -1, 512, 3, 100, -5, 511, 511),  # repeats + 3 sentinels
            (-1,) * 10,  # nothing valid: only the padded bucket is populated
            (4,) * 10,  # every route to one expert
            tuple(range(10)),  # ten distinct experts -> bound is exactly tight
        )
        for row in rows:
            ids = torch.tensor([row], dtype=torch.int32)
            with self.subTest(ids=row):
                b = self._check(ids, 512)
                self.assertEqual(b["capacity"], 498)  # the original launch
                self.assertEqual(b["fc1_m"], 10)  # 50x fewer, no tile lost
                self.assertLessEqual(b["populated"], 10)

    def test_two_token_decode_grid(self):
        ids = torch.tensor(
            (
                (0, 0, 0, 511, -1, 2, 2, -3, 512, 3),
                (1, 1, 5, -1, 5, 5, 7, 7, 9, 9),
            ),
            dtype=torch.int32,
        )
        b = self._check(ids, 512)
        self.assertEqual(b["capacity"], 498)
        self.assertEqual(b["fc1_m"], 20)
        # 8 distinct valid experts + the invalid bucket, each its own tile
        self.assertEqual(b["populated"], 9)

    def test_decode_and_prefill_grids_are_unchanged_or_tighter(self):
        g = torch.Generator().manual_seed(5)
        for m, topk, e in (
            (1, 10, 512),
            (2, 10, 512),
            (24, 10, 512),
            (28, 10, 512),
            (52, 10, 512),  # first top-10 batch limited by capacity (514 < 520)
            (53, 10, 512),
            (256, 10, 512),  # last shape on block_m=32
            (257, 10, 512),  # first shape on block_m=64
            (2048, 4, 512),
            (2048, 10, 512),
        ):
            ids = torch.randint(0, e, (m, topk), generator=g, dtype=torch.int32)
            self._sentinels(ids, e)
            with self.subTest(m=m, topk=topk):
                b = self._check(ids, e)
                self.assertLessEqual(b["populated"], b["pairs"])
                if m * topk >= b["capacity"]:
                    # large prefill keeps the exact old capacity-sized grid
                    self.assertEqual(b["fc1_m"], b["capacity"])

    def test_populated_tiles_never_reach_the_pair_count(self):
        """Exhaustive over every split of ``pairs`` routes between the two
        real experts and the reserved invalid bucket, at both tile heights:
        the buckets are packed with no gaps and cost ``ceil(c / block_m) <= c``
        tiles each, so no distribution -- however skewed, however many
        invalid ids -- can push a populated tile to or past the pair count.
        If this ever fails, the pair-count launch bound loses a tile."""
        for block_m in (32, 64):
            for pairs in range(1, 10):
                for first in range(pairs + 1):
                    for second in range(pairs + 1 - first):
                        row = (
                            [0] * first + [1] * second + [-1] * (pairs - first - second)
                        )
                        ids = torch.tensor([row], dtype=torch.int32)
                        sorted_ids, _, num_post = _m5_align_block_size(ids, block_m, 2)
                        populated = int(num_post.item()) // block_m
                        capacity = sorted_ids.numel() // block_m
                        self.assertLessEqual(
                            populated,
                            min(capacity, pairs),
                            f"bm={block_m} split={first}/{second}"
                            f"/{pairs - first - second}",
                        )

    def test_empty_batch_keeps_the_capacity_grid(self):
        b = self._check(torch.zeros(0, 10, dtype=torch.int32), 512)
        self.assertEqual(b["fc1_m"], b["capacity"])
        self.assertEqual(b["populated"], 0)


class TestMistral5MoEBlock(CustomTestCase):
    """End-to-end TP1 Mistral5MoE forward vs a naive reference."""

    @classmethod
    def setUpClass(cls):
        from sglang.test.layer_ut_utils import init_single_process_dist

        init_single_process_dist(master_port=29713)
        # ModelRunner instantiates models under the checkpoint compute dtype.
        cls._prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)

    @classmethod
    def tearDownClass(cls):
        torch.set_default_dtype(cls._prev_dtype)

    def _config(self):
        return types.SimpleNamespace(
            hidden_size=64,
            activation_clamp_value=16.0,
            n_routed_experts=8,
            num_experts_per_tok=2,
            moe_latent_size=64,
            moe_intermediate_size=128,
            moe_shared_expert_intermediate_size=128,
            routed_scaling_factor=3.16,
            rms_norm_eps=1e-5,
            expert_latent_rms_norm=True,
            moe_router_bias_space="score",
        )

    def test_paired_mlp_honours_bf16_store_boundaries(self):
        """Composed paired MLP: both projections must cross BF16 at the GEMM
        store boundary (review R2 item 1: the CPU branch returned FP32, so
        the FP32 clamp + squared ReLU chain skipped a rounding point that
        the SM120 kernel performs; seed 4, H=64, inter=128, M=24, weights
        N(0, .12), qscale 2^-10 per the reproduced probe)."""
        from sglang.srt.runtime_context import get_context, get_parallel

        cfg = self._config()
        quant_config = Mistral5QuantConfig(has_mxfp8_linears=True)
        with get_context().override_server_args(
            model_path="dummy"
        ), get_parallel().override(tp_size=1, tp_rank=0):
            mlp = Mistral5MLP(
                cfg,
                intermediate_size=cfg.moe_shared_expert_intermediate_size,
                quant_config=quant_config,
                prefix="model.layers.0.mlp",
            )
        self.assertIsInstance(mlp.up_proj.quant_method, Mistral5Mxfp8LinearMethod)
        self.assertIsInstance(mlp.down_proj.quant_method, Mistral5Mxfp8LinearMethod)
        torch.manual_seed(4)
        with torch.no_grad():
            mlp.up_proj.weight.copy_(
                torch.randn(cfg.moe_shared_expert_intermediate_size, cfg.hidden_size)
                * 0.12
            )
            mlp.down_proj.weight.copy_(
                torch.randn(cfg.hidden_size, cfg.moe_shared_expert_intermediate_size)
                * 0.12
            )
            mlp.up_proj.weight_scale_inv.data.fill_(2.0**-10)
            mlp.down_proj.weight_scale_inv.data.fill_(2.0**-10)
        for lin in (mlp.up_proj, mlp.down_proj):
            lin.quant_method.process_weights_after_loading(lin)
            self.assertEqual(lin.weight.dtype, torch.float8_e4m3fn)

        def boundary_ref(inp, lin):
            q, xs = mxfp8_group_quantize_torch(inp)
            a = q.float() * ue8m0_to_f32(xs).repeat_interleave(32, dim=1)
            deq = dequant_mxfp8_weight(lin.weight.data, lin.weight_scale_inv.data)
            return (a @ deq.t()).to(torch.bfloat16)

        x = torch.randn(24, cfg.hidden_size, dtype=torch.bfloat16)
        up = mlp(x)
        ref_up = boundary_ref(x, mlp.up_proj)
        ref_act = clamped_relu2_torch(ref_up, cfg.activation_clamp_value)
        ref = boundary_ref(ref_act, mlp.down_proj)
        self.assertEqual(up.dtype, torch.bfloat16)
        self.assertTrue(
            torch.equal(up, ref),
            f"max diff {(up.float() - ref.float()).abs().max().item()}",
        )

        # The R2 behaviour (FP32 all the way) is a DIFFERENT function on
        # this fixture — the assert below fails if the boundaries ever
        # regress, because the naive chain was built from the FP32 up
        # output and an unrounded FP32 clamp.
        import torch.nn.functional as F

        q0, xs0 = mxfp8_group_quantize_torch(x)
        up_fp32 = (
            q0.float() * ue8m0_to_f32(xs0).repeat_interleave(32, dim=1)
        ) @ dequant_mxfp8_weight(
            mlp.up_proj.weight.data, mlp.up_proj.weight_scale_inv.data
        ).t()
        act_fp32 = torch.square(
            F.relu(
                cfg.activation_clamp_value
                * torch.tanh(up_fp32 / cfg.activation_clamp_value)
            )
        )
        q1, xs1 = mxfp8_group_quantize_torch(act_fp32)
        naive = (
            q1.float() * ue8m0_to_f32(xs1).repeat_interleave(32, dim=1)
        ) @ dequant_mxfp8_weight(
            mlp.down_proj.weight.data, mlp.down_proj.weight_scale_inv.data
        ).t()
        self.assertFalse(
            torch.equal(up, naive.to(torch.bfloat16)),
            "fixture lost its discriminating power for the BF16 store boundary",
        )

    def test_paired_scales_cannot_be_disabled(self):
        with self.assertRaises(ValueError):
            Mistral5QuantConfig(has_mxfp8_linears=True, use_mxfp8_linears=False)
        # Genuinely unpaired (Flash) stays valid.
        flash = Mistral5QuantConfig(has_mxfp8_linears=False)
        self.assertFalse(flash.use_mxfp8_linears)

    def test_moe_block_forward(self):
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        from sglang.srt.layers.moe.utils import MoeRunnerBackend
        from sglang.srt.runtime_context import get_context, get_flags, get_parallel

        cfg = self._config()
        quant_config = Mistral5QuantConfig(has_mxfp8_linears=False)
        with get_context().override_server_args(
            model_path="dummy"
        ), get_flags().moe.override(
            runner_backend=MoeRunnerBackend.TRITON
        ), get_parallel().override(
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_tp_size=1,
            moe_tp_rank=0,
            tp_size=1,
            tp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
        ):
            moe = Mistral5MoE(
                cfg,
                layer_id=0,
                quant_config=quant_config,
                prefix="model.layers.0.moe",
            )
            self.assertFalse(moe.gather_tokens)
            self.assertFalse(moe.reduce_routed)

            torch.manual_seed(5)
            e = cfg.n_routed_experts
            k = cfg.moe_latent_size
            n = cfg.moe_intermediate_size
            w13 = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8)
            s13 = torch.randint(123, 130, (e, n, k // 32), dtype=torch.uint8)
            w2 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8)
            s2 = torch.randint(123, 130, (e, k, n // 32), dtype=torch.uint8)
            params = dict(moe.experts.named_parameters())
            self.assertTrue(
                {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"}
                <= set(params),
                f"expert parameter names mismatch: {sorted(params)}",
            )
            # Load through the real FusedMoE loader exactly like the D
            # model-side loader does (shard_id w1/w2 + expert_id).
            for eid in range(e):
                for dst, src in (
                    ("w13_weight", w13[eid]),
                    ("w13_weight_scale", s13[eid]),
                ):
                    moe.experts.weight_loader(
                        params[dst],
                        src,
                        f"model.layers.0.moe.experts.{dst}",
                        shard_id="w1",
                        expert_id=eid,
                    )
                for dst, src in (
                    ("w2_weight", w2[eid]),
                    ("w2_weight_scale", s2[eid]),
                ):
                    moe.experts.weight_loader(
                        params[dst],
                        src,
                        f"model.layers.0.moe.experts.{dst}",
                        shard_id="w2",
                        expert_id=eid,
                    )
            self.assertTrue(torch.equal(params["w13_weight"], w13))
            self.assertTrue(torch.equal(params["w2_weight_scale"], s2))

            with torch.no_grad():
                moe.gate.weight.copy_(
                    torch.randn(cfg.n_routed_experts, cfg.hidden_size) * 0.1
                )
                moe.gate.e_score_correction_bias.copy_(
                    torch.linspace(-0.4, 0.4, cfg.n_routed_experts)
                )
                moe.fc1_latent_proj.weight.copy_(
                    torch.randn(cfg.moe_latent_size, cfg.hidden_size) * 0.1
                )
                moe.fc2_latent_proj.weight.copy_(
                    torch.randn(cfg.hidden_size, cfg.moe_latent_size) * 0.1
                )
                moe.fc2_norm.weight.fill_(1.0)
                moe.shared_experts.up_proj.weight.copy_(
                    torch.randn(
                        cfg.moe_shared_expert_intermediate_size, cfg.hidden_size
                    )
                    * 0.05
                )
                moe.shared_experts.down_proj.weight.copy_(
                    torch.randn(
                        cfg.hidden_size, cfg.moe_shared_expert_intermediate_size
                    )
                    * 0.05
                )

                x = torch.randn(4, cfg.hidden_size, dtype=torch.bfloat16)
                routed_local = moe.forward_routed_local(x)
                self.assertEqual(tuple(routed_local.shape), (4, cfg.moe_latent_size))
                out = moe.finish_routed(routed_local) + moe.shared_experts(x)

                # --- naive reference in fp32 (score-space biased top-k) ---
                logits = x.float() @ moe.gate.weight.float().t()
                scores = logits.sigmoid()
                biased = scores + moe.gate.e_score_correction_bias
                ids = torch.topk(
                    biased, k=cfg.num_experts_per_tok, dim=-1, sorted=False
                )[1]
                weights = scores.gather(1, ids.long())
                weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
                latent = (x.float() @ moe.fc1_latent_proj.weight.float().t()).to(
                    torch.bfloat16
                )
                routed = mxfp4_moe_reference(
                    latent,
                    w13,
                    s13,
                    w2,
                    s2,
                    ids,
                    weights,
                    cfg.activation_clamp_value,
                    cfg.routed_scaling_factor,
                )
                # fc2_norm is reused from the module (not under test here);
                # the block feeds it the bf16 latent sum, mirror that.
                normed = moe.fc2_norm(routed).float()
                routed_out = normed @ moe.fc2_latent_proj.weight.float().t()
                shared = moe.shared_experts(x).float()
                self.assertTrue(
                    torch.allclose(
                        out.float(), routed_out + shared, rtol=5e-2, atol=0.5
                    ),
                    f"max diff {(out.float() - routed_out - shared).abs().max()}",
                )

                # top-k contract: weights are normalized unbiased sigmoid
                # scores; the 3.16 scale must NOT be pre-applied by TopK
                # (the MoE combine applies it exactly once)
                topk_out = moe.topk(x, logits)
                self.assertIsInstance(topk_out, StandardTopKOutput)
                self.assertTrue(
                    torch.allclose(topk_out.topk_weights.float(), weights, atol=1e-4)
                )
                # full-layer entry point agrees too
                full = moe.forward(x, x, forward_batch=None)
                self.assertTrue(
                    torch.allclose(full.float(), out.float(), rtol=5e-2, atol=0.5)
                )

    def test_standalone_mlp_activation(self):
        from sglang.srt.runtime_context import get_context, get_parallel

        cfg = self._config()
        quant_config = Mistral5QuantConfig(has_mxfp8_linears=False)
        with get_context().override_server_args(
            model_path="dummy"
        ), get_parallel().override(tp_size=1, tp_rank=0):
            mlp = Mistral5MLP(
                cfg,
                intermediate_size=cfg.moe_shared_expert_intermediate_size,
                quant_config=quant_config,
                prefix="model.layers.0.mlp",
            )
            with torch.no_grad():
                mlp.up_proj.weight.copy_(
                    torch.randn(
                        cfg.moe_shared_expert_intermediate_size, cfg.hidden_size
                    )
                    * 0.05
                )
                mlp.down_proj.weight.copy_(
                    torch.randn(
                        cfg.hidden_size, cfg.moe_shared_expert_intermediate_size
                    )
                    * 0.05
                )
            x = torch.randn(3, cfg.hidden_size, dtype=torch.bfloat16)
            out = mlp(x)
            pre = x @ mlp.up_proj.weight.t()
            ref = (
                clamped_relu2_torch(pre, cfg.activation_clamp_value)
                @ mlp.down_proj.weight.t()
            )
            self.assertTrue(
                torch.allclose(out.float(), ref.float(), rtol=0.05, atol=0.25)
            )

    def test_backend_guard_requires_explicit_triton(self):
        from sglang.srt.layers.mistral5_moe import _check_clamped_relu2_backend
        from sglang.srt.layers.moe.utils import MoeRunnerBackend
        from sglang.srt.runtime_context import get_flags

        for backend in (
            MoeRunnerBackend.AUTO,
            MoeRunnerBackend.DEEP_GEMM,
            MoeRunnerBackend.MARLIN,
            MoeRunnerBackend.TRITON_KERNELS,
        ):
            with get_flags().moe.override(runner_backend=backend):
                with self.assertRaises(ValueError) as cm:
                    _check_clamped_relu2_backend()
                msg = str(cm.exception)
                self.assertIn("triton", msg)
                for excluded in ("deep_gemm", "marlin", "triton_kernels"):
                    self.assertIn(excluded, msg)


class TestImportHygiene(CustomTestCase):
    """QFN boots import the quantization registry; that must not pull the
    Nano Triton module or define any Nano kernel."""

    _CHECK = r"""
import sys
import sglang.srt.layers.quantization as q
mod = sys.modules["sglang.srt.layers.quantization.mistral5_quant"]
assert q.get_quantization_config("mistral5_mxfp4") is mod.Mistral5QuantConfig
assert "sglang.srt.layers.quantization.mistral5_moe_kernels" not in sys.modules, \
    "Nano kernels defined at registry discovery"
# the SM120 decode fast path must stay behind its gate too (no JIT plumbing,
# no nvcc, at registry discovery -- a QFN boot never reaches either)
assert "sglang.kernels.ops.gemm.mistral5_nano_mxfp4_gemv" not in sys.modules, \
    "Nano decode fast path imported at registry discovery"
assert getattr(mod, "_m5_fc1_kernel", None) is None
assert getattr(mod, "_m5_fc2_kernel", None) is None
mod._get_triton_kernels()  # first use imports them
assert "sglang.srt.layers.quantization.mistral5_moe_kernels" in sys.modules
# second call must not re-resolve the import machinery
mod._get_triton_kernels()
print("IMPORT_HYGIENE_OK")
"""

    def test_registry_import_defers_kernels(self):
        import os
        import subprocess
        import sys

        env = dict(os.environ)
        env.pop("TRITON_INTERPRET", None)
        proc = subprocess.run(
            [sys.executable, "-c", self._CHECK],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertIn("IMPORT_HYGIENE_OK", proc.stdout, msg=proc.stderr[-2000:])


_KERNEL_CHECK = r"""
import torch
import sglang.srt.layers.quantization.mistral5_quant as mq
import sglang.srt.layers.quantization.mistral5_moe_kernels as mk

fc1, fc2 = mk._m5_fc1_kernel, mk._m5_fc2_kernel
E, N, K, BM = 2, 64, 64, 32
torch.manual_seed(2)
x = torch.randn(2, K, dtype=torch.bfloat16)
w13 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8)
s13 = torch.randint(120, 132, (E, N, K // 32), dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8)
s2 = torch.randint(120, 132, (E, K, N // 32), dtype=torch.uint8)

# Grouped rows (3 pairs, non-identity expert assignment):
#   block0: expert 0 -> pair 1;  block1: expert 1 -> pair 0;
#   block2: reserved invalid bucket (expert id == E) -> real pair row 2,
#           which must be zeroed (never read the bank, never left unset).
x = torch.randn(3, K, dtype=torch.bfloat16)
inter = torch.full((3, N), 7.0, dtype=torch.bfloat16)
# A real moe_align_block_size table is sized to the full padded capacity
# (num_padded slots); build 4 fully padded BM-row blocks.
pad_blk = [3] * (BM - 1)
sorted_ids = torch.tensor([1] + pad_blk + [0] + pad_blk + [2] + pad_blk + [3] * BM,
                          dtype=torch.int32)
expert_ids = torch.tensor([0, 1, E, E], dtype=torch.int32)
npad = torch.tensor([4 * BM], dtype=torch.int32)
fc1[(4, N // 64)](
    x, w13, s13, inter, sorted_ids, expert_ids, npad, 3, E,
    x.stride(0), w13.stride(0), w13.stride(1),
    s13.stride(0), s13.stride(1), inter.stride(0),
    K=K, TOP_K=1, CLAMP=16.0, BLOCK_M=BM, BLOCK_N=64, BLOCK_K=64,
    num_warps=1,
)
deq1 = mq.dequant_mxfp4_tensor(w13, s13)
for t, eid in ((1, 0), (0, 1)):
    ref1 = mq.clamped_relu2_from_fp32(
        x[t].float() @ deq1[eid].t(), 16.0, x.dtype
    )
    d1 = (inter[t].float() - ref1.float()).abs().max().item()
    # Triton's CPU interpreter truncates f32->bf16 (hardware/torch round
    # to nearest even), so off-grid clamp results differ by ~1 pre-act ulp
    # before the squaring; the identity-valued and invalid-bucket asserts
    # below are exact.
    assert d1 <= 0.04 * ref1.abs().max().item() + 2.0, f"fc1 diff {d1}"
assert inter[2].abs().max().item() == 0.0, "invalid bucket left inter unset"

wts = torch.tensor([[0.75], [0.25], [5.0]])
part = torch.full((3, 1, K), 7.0, dtype=torch.float32)
fc2[(4, K // 64)](
    inter, w2, s2, wts, part, sorted_ids,
    expert_ids, npad, 3, E,
    inter.stride(0), w2.stride(0), w2.stride(1),
    s2.stride(0), s2.stride(1), K,
    K=N, SCALE_MUL=3.16, BLOCK_M=BM, BLOCK_N=64, BLOCK_K=64, num_warps=1,
)
# same per-block table: pair 1 through expert 0, pair 0 through expert 1;
# the invalid pair must be a hard zero despite its fat router weight.
for t, eid, rw in ((0, 1, 0.75), (1, 0, 0.25)):
    ref2 = inter[t].float() @ mq.dequant_mxfp4_tensor(w2[eid], s2[eid]).t()
    ref2 = ref2 * rw * 3.16
    d2 = (part[t, 0] - ref2).abs().max().item()
    # bf16 truncation slop from the FC1 intermediate, plus exact fp32 FC2
    assert d2 <= 0.05 * ref2.abs().max().item() + 0.25, f"fc2 diff {d2}"
assert part[2].abs().max().item() == 0.0, "invalid route contributed"

# Discriminating epilogue order (clamped squared ReLU before BF16 round of
# the accumulator): row0 of expert 0 sees x = [0.5, b, 0...] and a row of
# two exact 1.0 nibbles -> FP32 pre-activation 0.5019683837890625.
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
    num_warps=1,
)
assert interE[0, 0].item() == 0.25, interE[0, 0].item()  # pre-round -> 0.25390625

# Dense MXFP8 act quant + GEMM on a TRANSPOSED activation (M=24, K=64
# viewed from [K, M]): the launcher must hand the kernel a row-major q.
M, KG = 24, 64
base = torch.randn(KG, M, dtype=torch.bfloat16)
xT = base.t()
assert xT.stride(1) != 1
xc = xT.contiguous()
q = torch.empty((M, KG), dtype=torch.float8_e4m3fn)
xs = torch.empty((M, KG // 32), dtype=torch.uint8)
mk._m5_act_quant_kernel[(M, 1)](
    xc, q, xs, M, K=KG, GROUPS=KG // 32,
    stride_xm=xc.stride(0), stride_qm=q.stride(0), BG=2, num_warps=1,
)
assert q.stride(0) == KG and q.stride(1) == 1  # row-major by construction
rq, rxs = mq.mxfp8_group_quantize_torch(xc)
assert torch.equal(xs, rxs), "act scale mismatch"
# Same launch in FlashInfer's 128x4 layout (the b12x path): the packer must
# emit byte-for-byte what the load-time weight swizzle produces, padding rows
# to 128 with zeros. K2 = 256 so GROUPS % 4 == 0 and M2 = 200 so the row
# padding spans two 128-row blocks, as every b12x gate condition requires.
M2, K2 = 200, 256
x2 = torch.randn(M2, K2, dtype=torch.bfloat16)
q2 = torch.empty((M2, K2), dtype=torch.float8_e4m3fn)
sw = torch.zeros(((M2 + 127) // 128 * 128) * (K2 // 32), dtype=torch.uint8)
mk._m5_act_quant_kernel[(M2, 2)](
    x2, q2, sw, M2, K=K2, GROUPS=K2 // 32,
    stride_xm=x2.stride(0), stride_qm=q2.stride(0), BG=4, SF_SWIZZLE=True,
    num_warps=1,
)
_rq2, _rxs2 = mq.mxfp8_group_quantize_torch(x2)
# The oracle's real rows are never byte 0, so equality also proves the kernel
# covered every row it was launched for and left only the 128-padding at 0.
assert torch.equal(sw, mq.mxfp8_scale_swizzle_128x4(_rxs2)), "b12x act swizzle mismatch"
# NOTE: Triton's CPU interpreter implements the f32->fp8e4nv cast with
# truncation instead of RTNE, so fp8 payload bytes are not compared here;
# the exponent bytes pin the scale math and the GEMM below runs on the
# torch-quantized operands (identical pointer/stride contract). On-device
# the cast is cvt.rn.satfinite (RTNE, saturating).
w = torch.empty(64, KG).normal_(0, 1).clamp(-1.5, 1.5).to(torch.float8_e4m3fn)
ws = rq.new_empty(64, KG // 32).view(torch.uint8).random_(120, 135)
out = torch.zeros(M, 64, dtype=torch.bfloat16)
mk._m5_mxfp8_gemm_kernel[(1,)](
    rq, rxs, w, ws, out, M, 64, K=KG, GROUPS=KG // 32,
    stride_am=KG, stride_bn=KG, stride_om=out.stride(0),
    BLOCK_M=32, BLOCK_N=64, BLOCK_K=64, GROUP_M=1, num_warps=1,
)
a = rq.float() * mq.ue8m0_to_f32(rxs).repeat_interleave(32, dim=1)
refg = a @ mq.dequant_mxfp8_weight(w, ws).t()
dg = (out.float() - refg).abs().max().item()
assert dg <= 0.05 * refg.abs().max().item() + 8.0, f"mxfp8 gemm diff {dg}"
# ---- R3 item 2: stable small-argument tanh through the real kernel ----
xE2 = torch.zeros(1, K, dtype=torch.bfloat16)
xE2[0, 0] = 2.0**-22
interE2 = torch.zeros(1, N, dtype=torch.bfloat16)
fc1[(1, 1)](
    xE2, wE, sE, interE2,
    torch.tensor([0] + [1] * (BM - 1), dtype=torch.int32),
    torch.tensor([0], dtype=torch.int32),
    torch.tensor([BM], dtype=torch.int32), 1, 1,
    xE2.stride(0), wE.stride(0), wE.stride(1),
    sE.stride(0), sE.stride(1), interE2.stride(0),
    K=K, TOP_K=1, CLAMP=16.0, BLOCK_M=BM, BLOCK_N=64, BLOCK_K=64, num_warps=1,
)
assert interE2[0, 0].item() == 2.0**-44, interE2[0, 0].item()

# ---- R3 item 1: torch-grouped mapping drives the grouped kernels ----
import triton as _tr
import triton.language as tl
import triton as _tr2
x4 = torch.randn(4, K, dtype=torch.bfloat16)
idsM = torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=torch.int32)
wtsM = torch.rand(4, 2)
srt, exp_tab, npadM = mq._m5_align_block_size(idsM, BM, E)
intermediate = torch.full((8, N), 7.0, dtype=torch.bfloat16)
fc1[(srt.numel() // BM, N // 64)](
    x4, w13, s13, intermediate, srt, exp_tab, npadM, 8, E,
    x4.stride(0), w13.stride(0), w13.stride(1),
    s13.stride(0), s13.stride(1), intermediate.stride(0),
    K=K, TOP_K=2, CLAMP=16.0, BLOCK_M=BM, BLOCK_N=64, BLOCK_K=64, num_warps=1,
)
deq1b = mq.dequant_mxfp4_tensor(w13, s13)
for t in range(4):
    for j in range(2):
        eid = int(idsM[t, j])
        ref = mq.clamped_relu2_from_fp32(
            x4[t].float() @ deq1b[eid].t(), 16.0, x4.dtype
        )
        d = (intermediate[t * 2 + j].float() - ref.float()).abs().max().item()
        assert d <= 0.04 * ref.abs().max().item() + 2.0, f"aligned fc1 diff {d}"
partM = torch.full((4, 2, K), 7.0, dtype=torch.float32)
fc2[(srt.numel() // BM, K // 64)](
    intermediate, w2, s2, wtsM, partM, srt, exp_tab, npadM, 8, E,
    intermediate.stride(0), w2.stride(0), w2.stride(1),
    s2.stride(0), s2.stride(1), K,
    K=N, SCALE_MUL=3.16, BLOCK_M=BM, BLOCK_N=64, BLOCK_K=64, num_warps=1,
)
gotM = partM.sum(dim=1).to(x4.dtype)
refM = mq.mxfp4_moe_reference(x4, w13, s13, w2, s2, idsM, wtsM, 16.0, 3.16)
# The interpreter truncates the bf16 intermediate (~0.4% per element,
# one-sided), so the combined FP32 partials carry absolute noise scaling
# with the TERM magnitude, not the possibly-cancelling output; on hardware
# the intermediate is RTNE-rounded (exact-oracle coverage lives in the CPU
# reference tests).
assert torch.allclose(gotM.float(), refM.float(), rtol=0.1, atol=4096.0), (
    (gotM.float() - refM.float()).abs().max().item()
)

# ---- R3 item 3: UE8M0 endpoints, expert vs dense decode (kernel side) ----
@_tr.jit
def _probe(B, EXP, DENSE, n):
    o = tl.arange(0, 8)
    b = tl.load(B + o)
    tl.store(EXP + o, mk._ue8m0_expert_f32(b))
    tl.store(DENSE + o, mk._ue8m0_f32(b))

bb = torch.tensor([0, 1, 61, 125, 254, 255, 7, 200], dtype=torch.uint8)
ex = torch.empty(8, dtype=torch.float32)
dn = torch.empty(8, dtype=torch.float32)
_probe[(1,)](bb, ex, dn, 8, num_warps=1)
assert ex[0].item() == 2.0**-127 and dn[0].item() == 0.0
assert ex[1].item() == 2.0**-126 and ex[2].item() == 2.0**-66
assert ex[3].item() == 2.0**-2 and ex[4].item() == 2.0**127
assert ex[5] != ex[5]  # NaN at byte 255 for packed experts
assert dn[5].item() == float("inf")  # dense decode keeps the raw bitcast

# ---- launch bound: the real forward on the pair-count-bounded grid ----
# E=16 / BLOCK_M=32 / M=1 / top-6 leaves capacity 17 tiles but only 6 can
# hold a route, so this drives the reduced launch through the kernels.
EB = 16
wB = torch.randint(0, 256, (EB, N, K // 2), dtype=torch.uint8)
sB = torch.randint(120, 132, (EB, N, K // 32), dtype=torch.uint8)
w2B = torch.randint(0, 256, (EB, K, N // 2), dtype=torch.uint8)
s2B = torch.randint(120, 132, (EB, K, N // 32), dtype=torch.uint8)


class _Layer:
    pass


_empty = torch.empty


def _poison(*shape, **kw):
    # inter/part arrive as torch.empty: poison them so a pair row the bounded
    # grid failed to cover surfaces as NaN instead of a lucky zero.
    t = _empty(*shape, **kw)
    return t.fill_(float("nan")) if t.dtype.is_floating_point else t


for idsB in (
    torch.tensor([[3, 3, EB, -1, 7, -1]], dtype=torch.int32),
    torch.tensor([[0, 1], [1, EB], [-1, 2]], dtype=torch.int32),
):
    mB, topk_B = idsB.shape
    xB = torch.randn(mB, K, dtype=torch.bfloat16)
    wtsB = torch.rand(mB, topk_B)
    lay = _Layer()
    lay.w13_weight, lay.w13_weight_scale = wB, sB
    lay.w2_weight, lay.w2_weight_scale = w2B, s2B
    torch.empty = _poison
    try:
        gotB = mq._m5_grouped_moe_forward(lay, xB, idsB, wtsB, 16.0, 3.16)
    finally:
        torch.empty = _empty
    assert not torch.isnan(gotB.float()).any(), "bounded grid unset a pair row"
    refB = mq.mxfp4_moe_reference(xB, wB, sB, w2B, s2B, idsB, wtsB, 16.0, 3.16)
    dB = (gotB.float() - refB.float()).abs().max().item()
    # interpreter bf16 truncation slop, as in the grouped check above
    assert torch.allclose(gotB.float(), refB.float(), rtol=0.1, atol=4096.0), dB
print("KERNEL_CHECK_OK")

"""


@unittest.skipUnless(
    __import__("importlib").util.find_spec("triton") is not None,
    "triton required to interpret the SM120 kernels",
)
class TestTritonKernelsInterpreted(CustomTestCase):
    """Run the SM120 Triton kernels under Triton's CPU interpreter in a
    subprocess (the flag must precede the triton import): proves the
    nibble/UE8M0 wiring, the FP32-then-BF16 clamped squared-ReLU order, the
    invalid-bucket zeroing, the grouped multi-expert bookkeeping and the
    dense MXFP8 GEMM on this CPU box. The same sources compile for CUDA at
    launch time on the SM120 host; on-device validation beyond compilation
    still needs the real GPU."""

    def test_kernels_under_interpreter(self):
        import os
        import subprocess
        import sys

        env = dict(os.environ, TRITON_INTERPRET="1")
        proc = subprocess.run(
            [sys.executable, "-c", _KERNEL_CHECK],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertIn("KERNEL_CHECK_OK", proc.stdout, msg=proc.stderr[-2000:])


class TestRegistration(CustomTestCase):
    def test_registry_entry(self):
        from sglang.srt.layers.quantization import get_quantization_config
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config

        self.assertIs(
            get_quantization_config("mistral5_mxfp4"), Mistral5QuantConfig
        )  # Mxfp4Config imported once above
        self.assertEqual(Mistral5QuantConfig.get_name(), "mistral5_mxfp4")
        from sglang.srt.server_args import QUANTIZATION_CHOICES

        self.assertIn("mistral5_mxfp4", QUANTIZATION_CHOICES)
        cfg = Mistral5QuantConfig.from_config({"has_mxfp8_linears": True})
        self.assertTrue(cfg.use_mxfp8_linears)
        self.assertEqual(cfg.weight_block_size, [1, 32])
        # QFN (Flash-Next / GPT-OSS stack) registrations are untouched:
        # the stock `mxfp4` key is only registered on CUDA/ROCm/CPU-serving
        # builds (device-gated at import in the base), so assert the mapping
        # itself rather than its presence on this host.
        from sglang.srt.layers.quantization import QUANTIZATION_METHODS

        self.assertIsNot(QUANTIZATION_METHODS["mistral5_mxfp4"], Mxfp4Config)
        if "mxfp4" in QUANTIZATION_METHODS:
            self.assertIs(get_quantization_config("mxfp4"), Mxfp4Config)
        self.assertEqual(Mxfp4Config.get_name(), "mxfp4")
        from sglang.srt.layers.quantization.humming import HummingConfig

        self.assertIs(get_quantization_config("humming"), HummingConfig)

    def test_mxfp8_prefix_table(self):
        cfg = Mistral5QuantConfig(has_mxfp8_linears=True)
        pos = [
            "model.layers.3.mlp.up_proj",
            "model.layers.3.mlp.down_proj",
            "model.layers.6.moe.shared_experts.up_proj",
            "model.layers.6.moe.shared_experts.down_proj",
            "model.layers.6.self_attn.qkv_proj",
            "model.layers.6.self_attn.o_proj",
            "model.layers.0.indexer.wq_b",
            "model.mtp.eh_proj",
        ]
        neg = [
            "model.layers.6.moe.gate",
            "model.layers.6.moe.fc1_latent_proj",
            "model.layers.6.moe.fc2_latent_proj",
            "model.layers.6.attn.indexer.wk",
            "model.layers.2.mixer.conv1d",
            "model.language_model.embed_tokens",
            "lm_head",
            "model.visual.patch_merger.fc1",
        ]
        for p in pos:
            self.assertTrue(cfg.is_mxfp8_linear_prefix(p), p)
        for p in neg:
            self.assertFalse(cfg.is_mxfp8_linear_prefix(p), p)
        flash = Mistral5QuantConfig(has_mxfp8_linears=False)
        self.assertFalse(flash.is_mxfp8_linear_prefix("model.layers.3.mlp.up_proj"))
        no_attn = Mistral5QuantConfig(
            has_mxfp8_linears=True, quantize_attn_projections=False
        )
        self.assertFalse(no_attn.is_mxfp8_linear_prefix("a.self_attn.o_proj"))
        self.assertEqual(flash.get_min_capability(), 80)
        self.assertEqual(cfg.get_min_capability(), 100)

    def test_quant_method_routing(self):
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        cfg = Mistral5QuantConfig(has_mxfp8_linears=True)

        class _FM(FusedMoE):
            def __init__(self):
                pass

        m = cfg.get_quant_method(_FM(), "model.layers.6.moe.experts")
        self.assertIsInstance(m, Mistral5Mxfp4MoEMethod)

        plain = ReplicatedLinear(
            64, 64, bias=False, quant_config=None, prefix="model.layers.0.moe.gate"
        )
        self.assertIsNone(cfg.get_quant_method(object(), "whatever"))
        bf16_cfg = Mistral5QuantConfig(has_mxfp8_linears=False)
        self.assertIsInstance(
            bf16_cfg.get_quant_method(plain, "model.layers.0.mlp.up_proj"),
            UnquantizedLinearMethod,
        )
        self.assertIsInstance(
            cfg.get_quant_method(plain, "model.layers.0.mlp.up_proj"),
            Mistral5Mxfp8LinearMethod,
        )


_GEMV_MODULE = "sglang.kernels.ops.gemm.mistral5_nano_mxfp4_gemv"


class _ExplodingModule(types.ModuleType):
    """``sys.modules`` stand-in for "this module must never be reached": any
    attribute use (i.e. any import of a name from it) fails the test, and it
    works whether or not an earlier test already imported the real wrapper."""

    def __getattr__(self, name):
        raise AssertionError(f"{self.__name__}.{name} reached on a CPU fallback")


class _CudaBank:
    """Metadata-only view of one resident expert bank (no storage, no device).
    ``.data`` is itself, like a Parameter's view of its own tensor."""

    def __init__(self, shape, dtype=torch.uint8, contiguous=True, ptr=1 << 20):
        self.shape = shape
        self.dtype = dtype
        self.is_cuda = True
        self.device = torch.device("cuda", 0)
        self._contiguous = contiguous
        self._ptr = ptr

    @property
    def data(self):
        return self

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._ptr


def _prmt_b32(a, b, sel):
    """Model PTX ``prmt.b32`` (default mode): nibble ``i`` of ``sel`` builds result
    byte ``i`` from the 8 bytes of ``{a,b}`` -- 0-3 pick a, 4-7 pick b, 8-B and
    C-F replicate the MSB of the corresponding byte."""
    pool = [(a >> (8 * i)) & 0xFF for i in range(4)] + [
        (b >> (8 * i)) & 0xFF for i in range(4)
    ]
    out = 0
    for i in range(4):
        d = (sel >> (4 * i)) & 0xF
        byte = pool[d & 7]
        if d >= 8:
            byte = 0xFF if (byte >> 7) & 1 else 0x00
        out |= byte << (8 * i)
    return out


def _byte_perm(lo, hi, sel):
    return _prmt_b32(lo, hi, sel)


def _gemv_header_source():
    from sglang.kernels.jit.utils.compile.spec import resolve_sources
    from sglang.kernels.ops.gemm.mistral5_nano_mxfp4_gemv import CUDA_HEADER

    with open(resolve_sources([CUDA_HEADER])[0]) as f:
        return f.read()


class TestMistral5NanoGemvGate(CustomTestCase):
    """CPU-only coverage of the SM120 M=1..128 packed-MXFP4 fast path. Rows
    1/2 are mode-free; rows 3..128 require a live DECODE, TARGET_VERIFY, or
    MTP-only DRAFT_EXTEND_V2.
    The two pure predicates carry every exclusion (no device call, no import),
    the lazy-JIT wiring is checked statically against the header, and the
    adapted register-unpack decode is simulated exactly here -- the kernels
    themselves can only be validated on the card (see
    TestMistral5NanoGemvDevice)."""

    _SM120 = (12, 0)

    @staticmethod
    def _banks(
        e=512, latent=768, inter=4096, blocks=32, dtype=torch.uint8, gated=False
    ):
        """``(shapes, dtypes)`` of the four resident banks (non-gated: one
        matrix per expert, so w13 has ``inter`` rows, not ``2 * inter``)."""
        rows = 2 * inter if gated else inter
        return (
            (
                (e, rows, latent // 2),
                (e, rows, latent // blocks),
                (e, latent, inter // 2),
                (e, latent, inter // blocks),
            ),
            (dtype,) * 4,
        )

    def _layer(self, tp_size=1, *, inter=None, partition=None):
        """Metadata-only Nano layer with selectable topology and bank width."""
        inter = 4096 // tp_size if inter is None else inter
        partition = inter if partition is None else partition
        shapes, _ = self._banks(inter=inter)
        layer = types.SimpleNamespace(
            moe_tp_size=tp_size,
            intermediate_size_per_partition=partition,
        )
        for name, shape in zip(
            ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
            shapes,
        ):
            setattr(layer, name, _CudaBank(shape))
        return layer

    def test_exact_nanobanks_on_sm120_pass(self):
        shapes, dtypes = self._banks()
        self.assertTrue(
            mistral5_quant.nano_gemv_banks_ok(self._SM120, shapes, dtypes, True, True)
        )

    def test_banks_reject_every_other_environment(self):
        shapes, dtypes = self._banks()
        ok = mistral5_quant.nano_gemv_banks_ok
        tp2_shapes, tp2_dtypes = self._banks(inter=2048)
        self.assertTrue(ok(self._SM120, tp2_shapes, tp2_dtypes, True, True, inter=2048))
        self.assertFalse(
            ok(self._SM120, tp2_shapes, tp2_dtypes, True, True, inter=4096),
            "TP2 banks cannot reuse the TP1 specialization",
        )
        self.assertFalse(
            ok(self._SM120, shapes, dtypes, True, True, inter=2048),
            "TP1 banks cannot reuse the TP2 specialization",
        )
        # SM120 only: not GB10 (12,1), not SM100/SM89/SM80.
        for cap in [(12, 1), (10, 0), (12, 8), (9, 0)]:
            self.assertFalse(ok(cap, shapes, dtypes, True, True), cap)
        for bad, why in (
            (self._banks(inter=2048), "TP-sharded intermediate"),
            (self._banks(latent=1024), "another latent size"),
            (self._banks(e=128), "another expert count"),
            (self._banks(gated=True), "gated w13"),
            (self._banks(blocks=64), "not block-32 scales"),
            (self._banks(dtype=torch.float32), "FP32 bank"),
            (self._banks(dtype=torch.bfloat16), "BF16 bank"),
        ):
            self.assertFalse(ok(self._SM120, bad[0], bad[1], True, True), why)
        self.assertFalse(
            ok(self._SM120, shapes, (torch.int8,) * 4, True, True), "int8 payload"
        )
        self.assertFalse(ok(self._SM120, shapes, dtypes, False, True), "strided bank")
        self.assertFalse(
            ok(self._SM120, shapes, dtypes, True, False), "misaligned bank"
        )

    def test_call_gate(self):
        ok = mistral5_quant.nano_gemv_call_ok
        f32 = (torch.bfloat16, torch.int32, torch.float32)
        # Rows 1/2 are row-count-only, exactly as the original path: eligible
        # whether or not either mode is proven (a narrow extend stays fast).
        modes = (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        )
        for m in (1, 2):
            for decode, verify in modes:
                self.assertTrue(
                    ok(m, 10, f32, True, True, decode, verify),
                    (m, decode, verify),
                )
        # Every physical row 3..128 needs either proof.  The expected values
        # are literal and independent of the gate's constants; this includes
        # the old 3..7 cases, W4's 24 rows, 8, and the 128-row boundary.
        for m in range(3, 129):
            for decode, verify, expected in (
                (False, False, False),
                (True, False, True),
                (False, True, True),
                (True, True, True),
            ):
                self.assertEqual(
                    ok(m, 10, f32, True, True, decode, verify),
                    expected,
                    (m, decode, verify),
                )
        # Empty and rows past the ceiling are rejected for every proof.
        for m in (0, 129, 256):
            for decode, verify in modes:
                self.assertFalse(
                    ok(m, 10, f32, True, True, decode, verify),
                    (m, decode, verify),
                )
        # Incompatible inputs stay rejected on baseline and wide rows even
        # when both proofs are present.
        for m in (1, 24):
            for top_k in (1, 8, 9, 11):
                self.assertFalse(ok(m, top_k, f32, True, True, True, True), (m, top_k))
            for dtypes, why in (
                ((torch.float16, torch.int32, torch.float32), "non-BF16 activation"),
                ((torch.bfloat16, torch.int64, torch.float32), "I64 route ids"),
                (
                    (torch.bfloat16, torch.int32, torch.bfloat16),
                    "non-FP32 route weights",
                ),
            ):
                self.assertFalse(ok(m, 10, dtypes, True, True, True, True), (m, why))
            self.assertFalse(ok(m, 10, f32, False, True, True, True), (m, "strided"))
            self.assertFalse(ok(m, 10, f32, True, False, True, True), (m, "misaligned"))

    def test_wide_rows_need_the_live_decode_mode(self):
        """The real decision path, CPU: rows 1/2 are mode-free, while rows
        3..128 need a live DECODE, TARGET_VERIFY, or MTP-only DRAFT_EXTEND_V2.
        Other modes, an absent mode, and unwound scopes keep the grouped path."""
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        layer = self._layer()
        layer._mistral5_nano_gemv = True
        layer._mistral5_nano_gemv_inter = 4096
        fake = types.ModuleType(_GEMV_MODULE)
        fake.prepare = lambda: None

        def fake_gemv(
            x,
            w13,
            s13,
            w2,
            s2,
            ids,
            wts,
            clamp,
            scaling,
            group_w2=False,
            group_w1=False,
            *,
            inter,
        ):
            self.assertEqual(inter, 4096)
            if group_w1 and not group_w2:
                raise AssertionError("group_w1 requires an explicit group_w2")
            if group_w1:
                return "GROUPED_W1_W2"
            return "GROUPED_W2" if group_w2 else "STUB"

        fake.nano_mxfp4_moe_gemv = fake_gemv

        def decide(m, clamp=16.0, scaling=1.0):
            # Allocate exactly the requested physical rows.  In particular,
            # do not slice an 8-row fixture for the 24/128/129 cases.
            x = torch.zeros(m, 768, dtype=torch.bfloat16)
            ids = torch.zeros(m, 10, dtype=torch.int32)
            wts = torch.ones(m, 10, dtype=torch.float32)
            return _nano_gemv_decode(layer, x, ids, wts, clamp, scaling)

        step = mistral5_quant.nano_gemv_decode_step
        # One to five W4 requests fill these physical rows below the wide band.
        narrow_w4 = range(4, 24, 4)
        # These expected packed flavors are independent literals, not values
        # derived from the production gates or row constants under test.
        proven_modes = (
            (ForwardMode.DECODE, "STUB"),
            (ForwardMode.TARGET_VERIFY, "GROUPED_W1_W2"),
        )
        rejected_modes = (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
            ForwardMode.DRAFT_EXTEND_V2,
            ForwardMode.IDLE,
            None,
        )
        from sglang.kernels.ops.gemm import mistral5_nano_mxfp4_gemv as gemv

        x = torch.zeros(24, 768, dtype=torch.bfloat16)
        ids = torch.zeros(24, 10, dtype=torch.int32)
        wts = torch.ones(24, 10, dtype=torch.float32)
        bank = torch.zeros(1, dtype=torch.uint8)
        wrapper_args = (x, bank, bank, bank, bank, ids, wts, 16.0, 1.0)
        with mock.patch.object(gemv, "_jit_mistral5_nano_gemv_module") as jit:
            native = jit.return_value
            for inter in (4096, 2048):
                for flags, expected in (
                    ({}, "run"),
                    ({"group_w2": True}, "run_grouped_w2"),
                    ({"group_w2": True, "group_w1": True}, "run_grouped_w1w2"),
                    ({"group_w1": True}, "run_grouped_w1w2"),
                ):
                    native.reset_mock()
                    jit.reset_mock()
                    if inter == 4096:
                        # Keep the original default-argument direct calls.
                        gemv.nano_mxfp4_moe_gemv(*wrapper_args, **flags)
                    else:
                        gemv.nano_mxfp4_moe_gemv(*wrapper_args, inter=inter, **flags)
                    jit.assert_called_once_with(inter)
                    self.assertEqual(
                        [call[0] for call in native.mock_calls], [expected]
                    )
                    self.assertEqual(
                        tuple(native.mock_calls[0][1][7].shape),
                        (x.shape[0] * ids.shape[1], inter),
                        f"{expected} scratch must be rows * top_k by local width",
                    )

        with mock.patch.dict(sys.modules, {_GEMV_MODULE: fake}):
            self.assertIsNone(decide(3), "wide row with no live mode at all")
            for mode, expected in proven_modes:
                with step(mode):
                    for m in range(1, 24):
                        route = expected if m in narrow_w4 else "STUB"
                        self.assertEqual(decide(m), route, f"{mode} M={m}")
                    for m in range(24, 129):
                        self.assertEqual(decide(m), expected, f"{mode} M={m}")
            with step(ForwardMode.TARGET_VERIFY):
                self.assertEqual(decide(23), "STUB", "TARGET_VERIFY M=23")
                self.assertEqual(decide(28), "GROUPED_W1_W2", "TARGET_VERIFY M=28")
            for mode in rejected_modes:
                with step(mode):
                    for m in (3, *narrow_w4, 23, 24, 128):
                        self.assertIsNone(decide(m), f"{mode} M={m}")
                    # The baseline rows never consult the mode, including a
                    # narrow ordinary prefill or an absent mode.
                    self.assertEqual(decide(1), "STUB", f"{mode} M=1")
                    self.assertEqual(decide(2), "STUB", f"{mode} M=2")
            self.assertEqual(decide(1), "STUB", "narrow without any scope")
            self.assertEqual(decide(2), "STUB", "narrow without any scope")
            # The built-in MTP draft alone proves the wide band, and only
            # while that exact scope is live.
            with step(ForwardMode.DRAFT_EXTEND_V2, mtp=True):
                for m in (3, *narrow_w4, 23, 24, 128):
                    self.assertEqual(decide(m), "STUB", f"MTP draft M={m}")
                self.assertIsNone(decide(129), "MTP draft M=129")
                with step(ForwardMode.EXTEND):
                    self.assertIsNone(decide(24))
                self.assertEqual(decide(24), "STUB", "outer MTP draft restored")
            self.assertIsNone(decide(24), "MTP draft scope unwound")
            with step(ForwardMode.EXTEND, mtp=True):
                self.assertIsNone(decide(24), "ordinary EXTEND with MTP")
                with self.assertRaises(RuntimeError):
                    with step(ForwardMode.DRAFT_EXTEND_V2, mtp=True):
                        self.assertEqual(decide(24), "STUB")
                        raise RuntimeError("mid-forward failure")
                self.assertIsNone(decide(24), "outer unproven scope restored")
            self.assertIsNone(decide(24), "MTP draft scope unwound on exception")
            # Empty and rows past the ceiling stay grouped even with either
            # proven mode.
            for mode, _ in proven_modes:
                with step(mode):
                    for m in (0, 129, 256):
                        self.assertIsNone(decide(m), f"{mode} M={m}")
            # Nesting restores the outer proof on exit, in both directions:
            # a proven inner scope must not leak into an unproven outer one,
            # and a weaker inner scope must not erase the outer proof.
            for mode, expected in proven_modes:
                with step(ForwardMode.EXTEND):
                    self.assertIsNone(decide(24))
                    with step(mode):
                        self.assertEqual(decide(24), expected)
                    self.assertIsNone(decide(24), "outer unproven scope restored")
                with step(mode):
                    with step(ForwardMode.EXTEND):
                        self.assertIsNone(decide(24))
                    self.assertEqual(
                        decide(24), expected, "outer proven scope restored"
                    )
            # Inner DECODE/MTP must not inherit the outer TARGET_VERIFY flags.
            with step(ForwardMode.TARGET_VERIFY):
                for inner_mode, mtp in (
                    (ForwardMode.DECODE, False),
                    (ForwardMode.DRAFT_EXTEND_V2, True),
                ):
                    with step(inner_mode, mtp=mtp):
                        self.assertEqual(decide(24), "STUB", f"{inner_mode} inner")
                    self.assertEqual(
                        decide(24), "GROUPED_W1_W2", "outer verify restored"
                    )
                    with self.assertRaises(RuntimeError):
                        with step(inner_mode, mtp=mtp):
                            self.assertEqual(
                                decide(24), "STUB", f"{inner_mode} exceptional inner"
                            )
                            raise RuntimeError("mid-forward failure")
                    self.assertEqual(
                        decide(24), "GROUPED_W1_W2", "outer verify restored"
                    )
            # Exception mid-forward unwinds each proven mode's token, so the
            # very next call is unproven again without manual state cleanup.
            for mode, expected in proven_modes:
                with self.assertRaises(RuntimeError):
                    with step(mode):
                        self.assertEqual(decide(24), expected)
                        raise RuntimeError("mid-forward failure")
                self.assertIsNone(decide(24), f"{mode} scope unwound")
            self.assertFalse(mistral5_quant._NANO_GEMV_DECODE.get())
            self.assertFalse(mistral5_quant._NANO_GEMV_VERIFY.get())
            self.assertFalse(mistral5_quant._NANO_GEMV_DRAFT_EXTEND.get())

    def test_jit_wiring_and_attribution(self):
        """The wrapper must ask the existing JIT layer to build the header that
        is actually in the tree, specializing on the gate's geometry in the
        header's template-parameter order -- and carry the donor's full MIT
        notice, credits and pinned revision."""
        from sglang.kernels.ops.gemm import mistral5_nano_mxfp4_gemv as gemv

        self.assertEqual(
            (gemv.NANO_EXPERTS, gemv.NANO_LATENT, gemv.NANO_INTER, gemv.NANO_TOP_K),
            _NANO_GEMV_GEOMETRY,
        )
        self.assertEqual(gemv.NANO_MAX_M, 128)
        self.assertEqual(mistral5_quant._NANO_GEMV_MAX_M, 128)
        self.assertEqual(
            mistral5_quant._NANO_GEMV_MODE_FREE_M,
            2,
            "raising the baseline band changes the narrow-extend dispatch too",
        )
        # The CUDA host guard carries the same ceiling as a literal, and the
        # model-side fork gate opens on exactly the same rows: all four
        # dispatch layers must move together or not at all.
        import re

        from sglang.srt.models import mistral5 as mistral5_model

        header_cap = re.search(r"kMaxDecodeRows = (\d+)", _gemv_header_source())
        self.assertIsNotNone(
            header_cap, "the CUDA host guard must carry the row ceiling"
        )
        self.assertEqual(
            int(header_cap.group(1)),
            128,
            "CUDA host guard must carry the literal row ceiling",
        )
        self.assertEqual(
            mistral5_quant._NANO_GEMV_MAX_M,
            int(header_cap.group(1)),
            "CUDA host guard and Python gate disagree on the row ceiling",
        )
        self.assertEqual(mistral5_model._ROUTED_OVERLAP_MAX_TOKENS, 128)
        self.assertEqual(
            mistral5_model._ROUTED_OVERLAP_MAX_TOKENS,
            mistral5_quant._NANO_GEMV_MAX_M,
            "the side-stream overlap must widen exactly with the fast path",
        )
        mod = importlib.reload(gemv)  # a fresh cache_once closure for the stub
        calls, real = [], mod.load_jit
        mod.load_jit = lambda *a, **kw: calls.append((a, kw)) or "stub"
        try:
            mod._jit_mistral5_nano_gemv_module()
            mod._jit_mistral5_nano_gemv_module(2048)
        finally:
            mod.load_jit = real
            importlib.reload(mod)  # do not leave the stub memoized
        self.assertEqual(len(calls), 2)
        args, kwargs = calls[0]
        self.assertEqual(
            args,
            ("mistral5_nano_mxfp4_gemv", "512", "768", "4096", "10"),
            "module marker / template arguments",
        )
        self.assertEqual(kwargs["cuda_files"], [gemv.CUDA_HEADER])
        export, target = kwargs["cuda_wrappers"][0]
        self.assertEqual(export, "run")
        self.assertEqual(
            target, "sglang::NanoMxfp4DecodeKernel<512, 768, 4096, 10>::run"
        )
        args2048, kwargs2048 = calls[1]
        self.assertEqual(
            args2048,
            ("mistral5_nano_mxfp4_gemv", "512", "768", "2048", "10"),
            "TP2 module marker / template arguments",
        )
        self.assertEqual(kwargs2048["cuda_files"], [gemv.CUDA_HEADER])
        export2048, target2048 = kwargs2048["cuda_wrappers"][0]
        self.assertEqual(export2048, "run")
        self.assertEqual(
            target2048,
            "sglang::NanoMxfp4DecodeKernel<512, 768, 2048, 10>::run",
        )
        src = _gemv_header_source()
        self.assertIn("struct NanoMxfp4DecodeKernel", src)
        # ... in this order, or the geometry lands on the wrong dimensions.
        self.assertIn(
            "template <uint32_t kExperts, uint32_t kLatent, uint32_t kInter, uint32_t kTopK>",
            src,
        )
        self.assertIn("low nibble = even element", src)
        for needle in (
            "Copyright (c) 2026 Niko1221 and the Strata contributors",
            "Permission is hereby granted, free of charge",
            'THE SOFTWARE IS PROVIDED "AS IS"',
            "RubenTorney/Strata/blob/d50d1cb290b4fb4a21dc987c75245852d7915d4f",
        ):
            self.assertIn(needle, src)
        # Our UE8M0 endpoint decode (Strata decodes both endpoints to 0.0).
        self.assertIn("0x00400000u", src)  # byte 0 -> 2^-127
        self.assertIn("0x7FC00000u", src)  # byte 255 -> NaN
        # A NaN block scale must survive the epilogue exactly as the torch
        # reference's square(relu(clamped)) does, so the clamp cannot be
        # written as `c > 0 ? c*c : 0` (that maps NaN to zero).
        self.assertIn("(c <= 0.0f) ? 0.0f : (c * c)", src)
        # OCP layout: the low nibble is the even element (as in unpack_mxfp4).
        self.assertIn("low nibble = even element", src)

    def test_adapted_prmt_decode_is_exact(self):
        """Drive the header's four LUT constants through a model of prmt.b32 and
        require the OCP E2M1 table, doubled (the kernel folds the 0.5 back into
        the block scale). Bit-exact, including -0.0 and the lane pairing."""
        import re

        body = _gemv_header_source()
        body = body[body.index("dot8_e2m1_bf16") :]
        body = body[: body.index("return s;")]
        lo_a, lo_b, hi_a, hi_b = (
            int(c, 16) for c in re.findall(r"0x([0-9a-f]{8})u", body)[:4]
        )

        def bf16_bits(nib):
            k = nib & 0x07  # selector with only result byte 0 populated
            lo = _prmt_b32(lo_a, lo_b, k) & 0xFF
            hi = _prmt_b32(hi_a, hi_b, k) & 0xFF
            sign = _prmt_b32(0x80808080, 0x80808080, nib)
            return ((hi | ((sign << 1) & 0x80)) << 8) | lo

        want = torch.tensor(
            [2.0 * v for v in mistral5_quant._FP4_E2M1_VALUES], dtype=torch.bfloat16
        ).view(torch.int16)
        for nib in range(16):
            got = bf16_bits(nib) & 0xFFFF
            if mistral5_quant._FP4_E2M1_VALUES[nib] == 0.0:
                self.assertEqual(got & 0x7FFF, 0, hex(nib))  # +-0: sign only
            else:
                self.assertEqual(got, int(want[nib]) & 0xFFFF, hex(nib))

        # Lane pairing: selector 0x5140 yields (nibble 0, nibble 1), 0x7362
        # yields (nibble 2, nibble 3) -- so the low nibble pairs with the even
        # activation, and the two uint32s of the weight word cover 0..3/4..7.
        lo, hi = 0x03020100, 0x47464544
        for sel, lanes in ((0x5140, (0, 1)), (0x7362, (2, 3))):
            p = _byte_perm(lo, hi, sel)
            for i, lane in enumerate(lanes):
                self.assertEqual(
                    (p >> (16 * i)) & 0xFFFF,
                    (((hi >> (8 * lane)) & 0xFF) << 8) | ((lo >> (8 * lane)) & 0xFF),
                    hex(sel),
                )

    def test_cpu_layer_declines_without_importing_anything(self):
        """Import isolation + fallback: on a CPU-resident layer the gate declines
        from the bank facts alone, so the JIT wrapper is neither imported nor
        called and no compiler is reachable (the QFN boot case, in miniature).
        Checked through an exploding ``sys.modules`` stand-in, so the result
        cannot depend on which earlier test imported the real wrapper."""
        layer = _FakeLayer(moe_runner_config=types.SimpleNamespace(is_gated=False))
        e, k, n = 4, 64, 128
        Mistral5Mxfp4MoEMethod(Mistral5QuantConfig(), prefix="x").create_weights(
            layer,
            num_experts=e,
            hidden_size=k,
            intermediate_size_per_partition=n,
            params_dtype=torch.bfloat16,
        )
        self.assertEqual(
            _nano_gemv_bank_facts(layer)[0], self._banks(e=e, latent=k, inter=n)[0]
        )
        x = torch.zeros(1, k, dtype=torch.bfloat16)
        ids = torch.zeros(1, 10, dtype=torch.int32)
        wts = torch.ones(1, 10, dtype=torch.float32)
        strided = torch.zeros(2, 2 * k, dtype=torch.bfloat16)[:, :k]
        ids9 = torch.zeros(1, 9, dtype=torch.int32)  # contiguous, 9 columns
        wts9 = torch.ones(1, 9, dtype=torch.float32)

        # Wide rows without a scoped mode and rows past the ceiling stay on
        # the grouped path here -- this layer is CPU-resident, so the flag and
        # a valid selected width are forced on by hand and no decode/verify
        # scope is entered.
        def wide(m):
            return dict(
                x=x.repeat(m, 1),
                ids=torch.zeros(m, 10, dtype=torch.int32),
                wts=wts.repeat(m, 1),
            )

        with mock.patch.dict(
            sys.modules, {_GEMV_MODULE: _ExplodingModule(_GEMV_MODULE)}
        ), mock.patch.dict(mistral5_quant._NANO_GEMV_BUILDS, {}, clear=True):
            self.assertFalse(_nano_gemv_supported(layer))  # CPU-resident
            self.assertEqual(mistral5_quant._NANO_GEMV_BUILDS, {}, "no compiler probe")
            # no flag yet -> the grouped kernels
            self.assertIsNone(_nano_gemv_decode(layer, x, ids, wts, 16.0, 1.0))
            layer._mistral5_nano_gemv = True
            layer._mistral5_nano_gemv_inter = 4096
            # flagged on, but every one of these must fall back rather than reach
            # the extension (a real call would raise through the stand-in)
            for bad, why in (
                (dict(x=x.float()), "non-BF16 activation"),
                (dict(ids=ids.long()), "I64 route ids"),
                (dict(ids=ids9, wts=wts9), "top-9"),
                (wide(3), "M=3, no proven mode"),
                (wide(8), "M=8, no proven mode"),
                (wide(24), "W4 M=24, no proven mode"),
                (wide(128), "M=128, no proven mode"),
                (wide(129), "M=129, beyond the ceiling"),
                (
                    dict(
                        x=strided,
                        ids=torch.zeros(2, 10, dtype=torch.int32),
                        wts=torch.ones(2, 10, dtype=torch.float32),
                    ),
                    "strided activation",
                ),
                (
                    dict(wts=torch.ones(1, 10, dtype=torch.bfloat16)),
                    "BF16 route weights",
                ),
            ):
                t = dict(x=x, ids=ids, wts=wts)
                t.update(bad)
                self.assertIsNone(
                    _nano_gemv_decode(layer, t["x"], t["ids"], t["wts"], 16.0, 1.0), why
                )
            self.assertEqual(mistral5_quant._NANO_GEMV_BUILDS, {}, "no compiler probe")
            layer._mistral5_nano_gemv = False

    def test_accepted_call_reaches_the_extension_once_per_target(self):
        """The other side of the gate, CPU-runnable: an accepted call does reach
        the extension with the banks, ids, weights, local width and both scalars,
        and the build is attempted -- and warned about -- once per compute
        capability and local width whether it succeeds or fails: 28 Nano expert
        layers must not become 28 nvcc probes at startup when the compiler is
        missing. TP1 (4096) and TP2 (2048) have isolated build decisions."""
        method = Mistral5Mxfp4MoEMethod(Mistral5QuantConfig(), prefix="x")
        x = torch.zeros(2, 768, dtype=torch.bfloat16)
        ids = torch.zeros(2, 10, dtype=torch.int32)
        wts = torch.ones(2, 10, dtype=torch.float32)
        with mock.patch.dict(
            mistral5_quant._NANO_GEMV_BUILDS, {}, clear=True
        ), mock.patch.object(
            mistral5_quant, "_cuda_available", lambda: True
        ), mock.patch.object(
            torch.cuda, "get_device_capability", lambda device=None: (12, 0)
        ):
            for tp_size, inter in ((1, 4096), (2, 2048)):
                with self.subTest(tp_size=tp_size, inter=inter):
                    layer = self._layer(tp_size)
                    attempts = []
                    reached = []

                    def failing_prepare(width):
                        attempts.append(("prepare", width))
                        raise RuntimeError("no compiler on this host")

                    def fake_gemv(
                        x, w13, s13, w2, s2, ids, wts, clamp, scaling, *, inter
                    ):
                        reached.append(
                            (tuple(w13.shape), tuple(ids.shape), inter, clamp, scaling)
                        )
                        return "STUB"

                    fake = types.ModuleType(_GEMV_MODULE)
                    fake.prepare = failing_prepare
                    fake.nano_mxfp4_moe_gemv = fake_gemv
                    other_inter = 2048 if inter == 4096 else 4096
                    mismatches = (
                        (
                            self._layer(tp_size, inter=other_inter, partition=inter),
                            "swapped banks",
                        ),
                        (
                            self._layer(tp_size, partition=other_inter),
                            "swapped local partition",
                        ),
                        (
                            self._layer(
                                tp_size, inter=other_inter, partition=other_inter
                            ),
                            "wrong topology with coherent banks/partition",
                        ),
                    )
                    with mock.patch.dict(
                        sys.modules, {_GEMV_MODULE: fake}
                    ), self.assertLogs(level="WARNING") as logged:
                        for bad, why in mismatches:
                            self.assertFalse(_nano_gemv_supported(bad), why)
                            self.assertIsNone(bad._mistral5_nano_gemv_inter, why)
                        self.assertEqual(
                            attempts, [], "mismatches refused before any build"
                        )
                        if tp_size == 2:
                            self.assertTrue(
                                mistral5_quant._NANO_GEMV_BUILDS[((12, 0), 4096)],
                                "TP1 build remains cached while TP2 is probed",
                            )
                        # 28 expert layers, one unavailable compiler, one warning
                        # for this target/width -- a list comprehension, not all():
                        # the call is expected to return False, and all() would
                        # short-circuit on the first one and prove nothing.
                        decisions = [_nano_gemv_supported(layer) for _ in range(28)]
                        self.assertEqual(
                            decisions, [False] * 28, "all 28 layers fall back"
                        )
                        self.assertEqual(
                            attempts, [("prepare", inter)], "one build for 28 layers"
                        )
                        self.assertEqual(
                            sum(
                                "Mistral 5 Nano MXFP4 decode fast path" in m
                                for m in logged.output
                            ),
                            1,
                            "warned once, not per layer",
                        )
                        # The failed build leaves the layer on the grouped fallback ...
                        method.process_weights_after_loading(layer)
                        self.assertFalse(layer._mistral5_nano_gemv)
                        self.assertIsNone(layer._mistral5_nano_gemv_inter)
                        self.assertIsNone(
                            _nano_gemv_decode(layer, x, ids, wts, 16.0, 3.16)
                        )
                        # ... and a different target is decided on its own merits
                        self.assertFalse(
                            mistral5_quant._nano_gemv_build((12, 1), inter)
                        )
                        self.assertEqual(
                            attempts,
                            [("prepare", inter), ("prepare", inter)],
                            "one build for the other target",
                        )

                        # A build that succeeds is remembered the same way.
                        def succeeding_prepare(width):
                            attempts.append(("built", width))

                        fake.prepare = succeeding_prepare
                        mistral5_quant._NANO_GEMV_BUILDS.clear()
                        method.process_weights_after_loading(layer)
                        self.assertTrue(layer._mistral5_nano_gemv)
                        self.assertEqual(layer._mistral5_nano_gemv_inter, inter)
                        method.process_weights_after_loading(layer)
                        self.assertEqual(
                            attempts[2:],
                            [("built", inter)],
                            "one build per target/width",
                        )
                        self.assertEqual(
                            _nano_gemv_decode(layer, x, ids, wts, 16.0, 3.16), "STUB"
                        )
                    self.assertEqual(
                        reached,
                        [((512, inter, 384), (2, 10), inter, 16.0, 3.16)],
                        "the accepted call went to the fast path at its local width",
                    )

    def test_apply_still_routes_to_the_reference_on_cpu(self):
        """The edited ``apply`` must keep the existing CPU behaviour (grouped
        kernels are CUDA-only, so the torch reference) bit-for-bit."""
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        e, k, n = 4, 64, 128
        layer = _FakeLayer(
            moe_runner_config=types.SimpleNamespace(
                is_gated=False, gemm1_clamp_limit=16.0, routed_scaling_factor=3.16
            )
        )
        method = Mistral5Mxfp4MoEMethod(Mistral5QuantConfig(), prefix="x")
        method.create_weights(
            layer,
            num_experts=e,
            hidden_size=k,
            intermediate_size_per_partition=n,
            params_dtype=torch.bfloat16,
        )
        method.process_weights_after_loading(layer)
        self.assertFalse(layer._mistral5_nano_gemv)
        torch.manual_seed(3)
        layer.w13_weight.data.copy_(
            torch.randint(0, 256, layer.w13_weight.shape, dtype=torch.uint8)
        )
        layer.w13_weight_scale.data.copy_(
            torch.randint(121, 128, layer.w13_weight_scale.shape, dtype=torch.uint8)
        )
        layer.w2_weight.data.copy_(
            torch.randint(0, 256, layer.w2_weight.shape, dtype=torch.uint8)
        )
        layer.w2_weight_scale.data.copy_(
            torch.randint(121, 128, layer.w2_weight_scale.shape, dtype=torch.uint8)
        )
        x = torch.randn(2, k, dtype=torch.bfloat16)
        ids = torch.tensor([[0, 3], [1, 3]], dtype=torch.int32)
        wts = torch.tensor([[0.7, 0.3], [0.9, 0.1]])
        out = method.apply(
            layer,
            types.SimpleNamespace(
                hidden_states=x,
                topk_output=StandardTopKOutput(wts, ids, torch.zeros(2, e)),
            ),
        ).hidden_states
        ref = mxfp4_moe_reference(
            x,
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
            ids,
            wts,
            16.0,
            3.16,
        )
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, ref))


_NANO_GEMV_DEVICE_OK = bool(
    os.environ.get("SGLANG_RUN_MISTRAL5_NANO_GEMV") == "1"
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (12, 0)
)


@unittest.skipUnless(
    _NANO_GEMV_DEVICE_OK,
    "needs a real SM120 GPU and SGLANG_RUN_MISTRAL5_NANO_GEMV=1 (opt-in device "
    "correctness; no timing, no benchmark)",
)
class TestMistral5NanoGemvDevice(CustomTestCase):
    """Opt-in on-device correctness of the fast path against the existing grouped
    kernels and the torch reference, at Nano's exact 512 x 768 x 4096 / top-10
    geometry: selection through the real preparation path and through ``apply``
    at representative physical row counts through 128 in live DECODE and
    TARGET_VERIFY scopes, with M=129 as the grouped control.  Also covers
    overlapping/repeated/invalid routing over padded batches and CUDA graph
    replay over reused buffers with changed routes at narrow and wide batches."""

    E, L, I, TOP_K, CLAMP, SCALE = 512, 768, 4096, 10, 16.0, 3.16

    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        cls._topk_output = StandardTopKOutput
        torch.manual_seed(11)
        dev = torch.device("cuda")
        # Realistic scale bytes only (the checkpoint scan saw [61, 125]), so no
        # UE8M0 endpoint is exercised here; those are checked on CPU.
        cls.w13 = torch.randint(
            0, 256, (cls.E, cls.I, cls.L // 2), dtype=torch.uint8, device=dev
        )
        cls.s13 = torch.randint(
            61, 126, (cls.E, cls.I, cls.L // 32), dtype=torch.uint8, device=dev
        )
        cls.w2 = torch.randint(
            0, 256, (cls.E, cls.L, cls.I // 2), dtype=torch.uint8, device=dev
        )
        cls.s2 = torch.randint(
            61, 126, (cls.E, cls.L, cls.I // 32), dtype=torch.uint8, device=dev
        )
        cls.layer = _FakeLayer(
            moe_runner_config=types.SimpleNamespace(
                is_gated=False,
                gemm1_clamp_limit=cls.CLAMP,
                routed_scaling_factor=cls.SCALE,
            )
        )
        cls.layer.moe_tp_size = 1
        cls.layer.intermediate_size_per_partition = cls.I
        for name, bank in (
            ("w13_weight", cls.w13),
            ("w13_weight_scale", cls.s13),
            ("w2_weight", cls.w2),
            ("w2_weight_scale", cls.s2),
        ):
            setattr(cls.layer, name, torch.nn.Parameter(bank, requires_grad=False))
        cls.method = Mistral5Mxfp4MoEMethod(Mistral5QuantConfig(), prefix="x")
        cls.method.create_moe_runner(cls.layer, cls.layer.moe_runner_config)
        # Selection is decided by weight preparation on this device, not by the
        # test setting a flag.
        cls.method.process_weights_after_loading(cls.layer)
        assert bool(
            cls.layer._mistral5_nano_gemv
        ), "an SM120 layer at Nano's exact geometry must select the fast path"
        assert (
            cls.layer._mistral5_nano_gemv_inter == cls.I
        ), "TP1 preparation must retain the 4096-wide specialization"

    def _reference(self, x, ids, wts):
        return mxfp4_moe_reference(
            x, self.w13, self.s13, self.w2, self.s2, ids, wts, self.CLAMP, self.SCALE
        )

    def _fast(self, x, ids, wts):
        from sglang.kernels.ops.gemm.mistral5_nano_mxfp4_gemv import nano_mxfp4_moe_gemv

        return nano_mxfp4_moe_gemv(
            x, self.w13, self.s13, self.w2, self.s2, ids, wts, self.CLAMP, self.SCALE
        )

    def _apply(self, x, ids, wts):
        return self.method.apply(
            self.layer,
            types.SimpleNamespace(
                hidden_states=x,
                topk_output=self._topk_output(
                    wts, ids, torch.zeros(x.shape[0], self.E)
                ),
            ),
        ).hidden_states

    def _apply_decode(self, x, ids, wts, mode=None):
        """``apply`` inside a live forward-mode scope.  Wide rows run the fast
        kernels only for a proven ordinary DECODE or TARGET_VERIFY; rows 1/2
        remain mode-free (see the EXTEND cases)."""
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        with mistral5_quant.nano_gemv_decode_step(
            ForwardMode.DECODE if mode is None else mode
        ):
            return self._apply(x, ids, wts)

    def _routing(self, m, seed, pool=24):
        """``m`` rows of DISTINCT expert ids, every row drawn from the same small
        pool, so the tokens overlap each other's experts."""
        gen = torch.Generator().manual_seed(seed)
        ids = torch.stack(
            [torch.randperm(pool, generator=gen)[: self.TOP_K] for _ in range(m)]
        ).to(torch.int32)
        wts = torch.rand(m, self.TOP_K, generator=gen).to(torch.float32)
        return ids.cuda(), wts.cuda()

    def _assert_close(self, got, ref, msg=""):
        self.assertEqual(got.shape, ref.shape)
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertTrue(bool(torch.isfinite(got).all()), f"unset scratch: {msg}")
        span = ref.abs().max().float().item()
        # Both paths accumulate in FP32 in a different order; the clamp/round/
        # square and store boundaries are shared, so this is order slop, not an
        # approximation of the checkpoint math.
        self.assertTrue(
            torch.allclose(got.float(), ref.float(), rtol=2e-2, atol=2e-2 * span),
            f"max diff {(got.float() - ref.float()).abs().max().item()} on {span}: {msg}",
        )

    def test_apply_selects_by_row_count(self):
        """Dispatch is proven by which kernel ran, not by output agreement."""
        from sglang.kernels.ops.gemm import mistral5_nano_mxfp4_gemv as gemv
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        grouped_seen = []
        fast_seen = []
        real_grouped = mistral5_quant._m5_grouped_moe_forward
        real_fast = gemv.nano_mxfp4_moe_gemv

        def grouped_spy(layer, x, ids, wts, clamp, scaling):
            grouped_seen.append(tuple(x.shape))
            return real_grouped(layer, x, ids, wts, clamp, scaling)

        def fast_spy(
            x,
            w13,
            s13,
            w2,
            s2,
            ids,
            wts,
            clamp,
            scaling,
            group_w2=False,
            group_w1=False,
            *,
            inter,
        ):
            if group_w1 and not group_w2:
                raise AssertionError("group_w1 requires an explicit group_w2")
            fast_seen.append((tuple(x.shape), group_w2, group_w1, inter))
            return real_fast(
                x,
                w13,
                s13,
                w2,
                s2,
                ids,
                wts,
                clamp,
                scaling,
                group_w2=group_w2,
                group_w1=group_w1,
                inter=inter,
            )

        def check_fast(m, mode, seed, group_w2=False, group_w1=False):
            grouped_seen.clear()
            fast_seen.clear()
            x = torch.randn(m, self.L, dtype=torch.bfloat16, device="cuda")
            ids, wts = self._routing(m, seed=seed)
            fast = self._apply_decode(x, ids, wts, mode=mode)
            self.assertEqual(
                fast_seen,
                [((m, self.L), group_w2, group_w1, self.I)],
                f"M={m} must use packed experts with the requested flags",
            )
            self.assertEqual(grouped_seen, [], f"M={m} must not use grouped kernels")
            self._assert_close(
                fast, self._reference(x, ids, wts), f"M={m} vs reference"
            )
            # The same tensors through the real grouped forward: this is the
            # fast-path-vs-grouped comparison, not a fallback check.
            self._assert_close(
                fast,
                real_grouped(self.layer, x, ids, wts, self.CLAMP, self.SCALE),
                f"M={m} vs grouped",
            )

        def check_grouped(m, mode, seed):
            grouped_seen.clear()
            fast_seen.clear()
            x = torch.randn(m, self.L, dtype=torch.bfloat16, device="cuda")
            ids, wts = self._routing(m, seed=seed)
            got = self._apply_decode(x, ids, wts, mode=mode)
            self.assertEqual(fast_seen, [], f"M={m} must not use packed experts")
            self.assertEqual(
                grouped_seen, [(m, self.L)], f"M={m} must use grouped kernels"
            )
            grouped = real_grouped(self.layer, x, ids, wts, self.CLAMP, self.SCALE)
            self.assertTrue(torch.equal(got, grouped), f"M={m} grouped mismatch")
            self._assert_close(
                got, self._reference(x, ids, wts), f"M={m} grouped vs reference"
            )

        with mock.patch.object(
            mistral5_quant, "_m5_grouped_moe_forward", grouped_spy
        ), mock.patch.object(gemv, "nano_mxfp4_moe_gemv", fast_spy):
            # Keep this a representative device sweep, not all 128 rows: retain
            # the old narrow cases and add M=8 and W4's 24-row positive case.
            for m in (1, 2, 3, 4, 5, 6, 7, 8, 24):
                check_fast(m, ForwardMode.DECODE, seed=m)
            # Sample both ends of the narrow W4 range and its plain neighbor.
            check_fast(23, ForwardMode.TARGET_VERIFY, seed=23)
            for m in (4, 20, 24, 28, 128):
                check_fast(
                    m,
                    ForwardMode.TARGET_VERIFY,
                    seed=m,
                    group_w2=True,
                    group_w1=True,
                )
            # Narrow EXTEND remains mode-free; a wide ordinary EXTEND falls
            # back to grouped even though its row count is otherwise eligible.
            check_fast(2, ForwardMode.EXTEND, seed=65)
            check_grouped(4, ForwardMode.EXTEND, seed=64)
            # M=129 is the first grouped fallback under either proven mode.
            # Each call and both references use the same full-size tensors.
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                check_grouped(
                    129, mode, seed=129 if mode is ForwardMode.DECODE else 130
                )

        # Direct wrapper controls: ungrouped and W2-only remain valid even
        # though scoped target verification now requests both flags.
        for group_w2 in (False, True):
            x = torch.randn(24, self.L, dtype=torch.bfloat16, device="cuda")
            ids, wts = self._routing(24, seed=700 + group_w2)
            got = real_fast(
                x,
                self.w13,
                self.s13,
                self.w2,
                self.s2,
                ids,
                wts,
                self.CLAMP,
                self.SCALE,
                group_w2=group_w2,
                group_w1=False,
                inter=self.I,
            )
            self._assert_close(
                got, self._reference(x, ids, wts), f"direct group_w2={group_w2}"
            )

    def test_overlapping_distinct_and_invalid_routes(self):
        # distinct within a token, overlapping across tokens
        x = torch.randn(2, self.L, dtype=torch.bfloat16, device="cuda")
        ids, wts = self._routing(2, seed=31, pool=12)
        self._assert_close(
            self._fast(x, ids, wts), self._reference(x, ids, wts), "overlap"
        )
        # -1 and out-of-range slots against a fat router weight: only a hard
        # zero stays out of the sum, and the invalid slots must not fold onto
        # expert 0 (the last assert proves they were really dropped).
        ids = torch.tensor(
            [[0, -1, 5, 511, -1, 512, 7, 3, -1, 0], [1, 2, -1, 4, 5, 6, 7, 8, 9, 10]],
            dtype=torch.int32,
            device="cuda",
        )
        wts = torch.full((2, self.TOP_K), 1024.0, device="cuda")
        fast = self._fast(x, ids, wts)
        self._assert_close(fast, self._reference(x, ids, wts), "invalid ids")
        dropped = ids.clone()
        dropped[dropped < 0] = 0
        self.assertFalse(torch.equal(fast, self._reference(x, dropped, wts)))

        # A wider eligible batch with the control beside it: repeated experts
        # inside a row (each slot recomputes and is summed in slot order),
        # overlap across rows, and one fully padded (EP/DP) row of -1 ids.
        gen = torch.Generator().manual_seed(53)
        ids6 = torch.randint(
            0, self.E, (6, self.TOP_K), generator=gen, dtype=torch.int32
        )
        ids6[0, 1] = ids6[0, 0]  # the same expert twice in one token
        ids6[3, 4] = ids6[3, 2]
        ids6[5] = -1  # a padded row contributes exactly zero
        ids6, wts6 = ids6.cuda(), torch.rand(6, self.TOP_K, generator=gen).cuda()
        x6 = torch.randn(6, self.L, dtype=torch.bfloat16, device="cuda")
        self._assert_close(
            self._fast(x6, ids6, wts6),
            self._reference(x6, ids6, wts6),
            "M=6: repeats, overlap, padded row",
        )
        self._assert_close(
            self._fast(x6, ids6, wts6),
            mistral5_quant._m5_grouped_moe_forward(
                self.layer, x6, ids6, wts6, self.CLAMP, self.SCALE
            ),
            "M=6: fast vs grouped",
        )

    def test_graph_replay_follows_changed_routes(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        for m, mode in (
            (2, ForwardMode.DECODE),
            (6, ForwardMode.DECODE),
            (24, ForwardMode.TARGET_VERIFY),
        ):
            with self.subTest(m=m, mode=mode):
                self._replay_follows_changed_routes(m, mode)

    def _replay_follows_changed_routes(self, m, mode):
        # Captured inside the same live mode scope the model uses, so the graph
        # holds the fast kernels; replay never re-reads the (host-side) proof.

        x = torch.randn(m, self.L, dtype=torch.bfloat16, device="cuda")
        ids, wts = self._routing(m, seed=41)
        ids_b, wts_b = self._routing(m, seed=42)
        self.assertFalse(torch.equal(ids, ids_b), "the fixture must change routes")
        ref_a = self._reference(x, ids, wts)
        ref_b = self._reference(x, ids_b, wts_b)
        self.assertFalse(
            torch.equal(ref_a, ref_b), "fixture: both routings are meaningful"
        )
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):  # eager warmup: nothing may be compiled on first capture
                self._apply_decode(x, ids, wts, mode=mode)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g), mistral5_quant.nano_gemv_decode_step(mode):
            out = self._apply(x, ids, wts)
        g.replay()
        torch.cuda.synchronize()
        self._assert_close(out, ref_a, "captured routing")
        # in place: same buffers, no host plan, the device ids are the only input
        ids.copy_(ids_b)
        wts.copy_(wts_b)
        g.replay()
        torch.cuda.synchronize()
        self._assert_close(out, ref_b, "replayed with changed routing")
        self.assertFalse(torch.equal(out, ref_a), "replay kept the stale routing")
        g.replay()
        torch.cuda.synchronize()
        self._assert_close(out, ref_b, "second replay")


if __name__ == "__main__":
    unittest.main()
