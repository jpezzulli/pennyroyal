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
"""Quantization config, linear method and packed-MXFP4 expert method for
Mistral 5 Nano & Flash ("NemoChonk").

Ported from sglang PR 59465 (JustinTong0323/sglang@3ea0f99,
``layers/quantization/mistral5_quant.py``), with the routed-expert and
SM120 execution paths ported from 05yuki/sglang-pr@eb21c3d
(``modelopt_quant.Mxfp4NonGatedMoEMethod``, PR 59277) and the
vLLM Humming dequant pattern (vllm-project/vllm#75682), adapted to the
Penny Royal 3.3.1 interfaces. The Triton kernels themselves live in
``mistral5_moe_kernels`` and are imported lazily so that booting a QFN
(Flash-Next) server — which imports this module through the quantization
registry — never imports triton or defines a single Nano kernel.

Both checkpoints store routed MoE experts as packed OCP MXFP4 (``U8`` E2M1
weights + ``U8`` UE8M0 block-32 scales, non-gated ``clamped_relu2``).
Unlike the GPT-OSS ``Mxfp4MoEMethod`` (whose plain-Triton path dequantizes
the whole expert bank to BF16 at load), this file keeps the experts in
native packed residency and dequantizes only per-tile inside the grouped
GEMMs -- the 512-expert Nano bank does not fit expanded on a 96 GB SM120
card.

Non-expert linears differ between Nano and Flash:
- **Flash** has no ``quantization`` block: all non-expert linears are BF16.
- **Nano** ships full-scale ``BF16`` weights alongside ``F32`` power-of-2 UE8M0
  ``[out, in // 32]`` ``*.qscale_weight`` tensors on selected linears (dense
  FFN, DSA attention projections, DSA indexer ``wq_b``, shared experts, and
  ``mtp_linear``), while GDP, router, latent projections, embeddings, LM head,
  indexer ``wk``/``weights_proj``, and vision weights are pure BF16.

``Mistral5Mxfp8LinearMethod`` loads the BF16 weight and F32 ``weight_scale_inv``
(preserving standard TP sharding) and packs them into E4M3FN + UE8M0 ``uint8``
once in ``process_weights_after_loading``. On SM100 with a native MXFP8 dense
backend (FlashInfer TRT-LLM/CUTLASS or DeepGEMM) it hands off to
``Fp8LinearMethod``'s GEMMs; on SM120 it runs the real FlashInfer ``b12x``
MXFP8 GEMM when the installed FlashInfer supports it (see
``_b12x_supported``), and otherwise -- including CPU and every other
architecture -- the bundled Triton MXFP8 kernel, which is bit-equivalent to
MXFP8 and covers full prefill and decode batch sizes alike (the CPU reference
applies the same BF16 output-store boundary).
The activation is dynamically quantized to e4m3 + UE8M0 block-32 scales as
the checkpoint prescribes (``qformat_act=fp8_e4m3, qscheme_act=BLOCK,
qdynamic_act=true``). Packing is startup-only: any hot weight mutation of a
packed layer is refused through the standard ``rejects_weight_update`` hook
(the checkpoint pairs BF16 + F32 power-of-2 scales and re-packing cannot be
replayed in place), so the packed parameters deliberately do not keep
working sharded loaders. Nano's paired ``*.qscale_weight`` tensors have no
BF16 fallback: ``has_mxfp8_linears=True`` always packs (disabling is
rejected -- an unquantized paired module has no ``weight_scale_inv``
parameter and the loader would half-load the checkpoint); genuinely
unpaired checkpoints (Flash) set ``has_mxfp8_linears=False``.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib.metadata
import json
import logging
import math
import os
from functools import lru_cache
from typing import Any, Callable, List, Optional, Tuple

import torch
from packaging.version import InvalidVersion, Version
from torch.nn import Module

from sglang.srt.layers.parameter import (
    BlockQuantScaleParameter,
    ModelWeightParameter,
)
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.utils.common import copy_or_rebind_param
from sglang.srt.runtime_context import get_context, get_exec, get_server_args
from sglang.srt.utils import is_flashinfer_available, set_weight_attrs

logger = logging.getLogger(__name__)

FP8_E4M3_MAX = 448.0
MXFP8_BLOCK_K = 32
MXFP4_BLOCK_K = 32

# Module suffixes that carry ``.qscale_weight`` in Mistral 5 Nano checkpoints
# (covers both SGLang model module names and native checkpoint names).
_ALWAYS_MXFP8_SUFFIXES = (
    ".mlp.up_proj",
    ".mlp.down_proj",
    ".ffn.ffn.w1",
    ".ffn.ffn.w2",
    ".shared_experts.up_proj",
    ".shared_experts.down_proj",
    ".shared_experts.w1",
    ".shared_experts.w2",
    ".eh_proj",
    "eh_proj",
    ".mtp_linear",
    "mtp_linear",
)
_ATTN_MXFP8_SUFFIXES = (
    ".self_attn.qkv_proj",
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".attention.wq",
    ".attention.wk",
    ".attention.wv",
    ".attention.wo",
)
_INDEXER_Q_MXFP8_SUFFIXES = (".indexer.wq_b",)
_NEVER_MXFP8_FRAGMENTS = (
    ".mixer.",
    "vision_tower",
    "vision_encoder",
    "multi_modal_projector",
    "patch_merger",
    "vision_language_adapter",
    "embed_tokens",
    "tok_embeddings",
    "lm_head",
    ".indexer.wk",
    ".indexer.weights_proj",
    ".gate",
    "fc1_latent_proj",
    "fc2_latent_proj",
    "routed_expert_down_proj",
    "routed_expert_up_proj",
)


# ---------------------------------------------------------------------------
# OCP MX numeric helpers (exact, device-agnostic; also the unit-test oracle)
# ---------------------------------------------------------------------------


def f32_pow2_to_ue8m0(scale: torch.Tensor) -> torch.Tensor:
    """Convert positive F32 power-of-2 block scales to OCP UE8M0 ``uint8``.

    For normal IEEE-754 float32 powers of two ``2^e`` (``e in [-126, 127]``),
    the exponent bits ``(bits >> 23) & 0xFF`` equal ``e + 127`` exactly. Non-
    positive entries (zero blocks) map to 0.
    """
    scale_f32 = scale.to(torch.float32).contiguous()
    positive = scale_f32 > 0
    # IEEE-754 exponent extraction matches exact powers of 2; round up any
    # non-zero mantissa so the UE8M0 scale never under-scales a block.
    bits = scale_f32.view(torch.int32)
    exp_bits = (bits >> 23) & 0xFF
    has_mantissa = (bits & 0x7FFFFF) != 0
    exp_bits = torch.where(has_mantissa, (exp_bits + 1).clamp(max=254), exp_bits)
    return torch.where(positive, exp_bits, torch.zeros_like(exp_bits)).to(torch.uint8)


def ue8m0_to_f32(scale_u8: torch.Tensor) -> torch.Tensor:
    """DENSE paired-scale decode: UE8M0 byte -> float32 power of two.

    This is the decode for the paired-MXFP8 linear path, where byte ``0`` is
    the intentional ``zero block`` sentinel emitted by :func:`f32_pow2_to_ue8m0`
    for non-positive checkpoint scales (the packed payload is 0 as well, so
    any finite decode would be equivalent); ``0 -> 0`` keeps that contract
    explicit. Packed OCP expert scales use :func:`ue8m0_packed_to_f32`
    instead. Byte 255 (+inf) is outside every checkpoint's observed range.
    """
    return torch.where(
        scale_u8 > 0,
        (scale_u8.to(torch.int32) << 23).view(torch.float32),
        torch.zeros(scale_u8.shape, dtype=torch.float32, device=scale_u8.device),
    )


# OCP e8m0 byte 0 decodes to 2^-127 (NOT zero); byte 255 is NaN.
_UE8M0_MIN_POW2 = 2.0**-127


def ue8m0_packed_to_f32(scale_u8: torch.Tensor) -> torch.Tensor:
    """OCP-correct UE8M0 decode for PACKED MXFP4 expert scale bytes.

    ``b in [1, 254] -> 2^(b-127)`` exactly (fp32 bit-relabel), ``0 -> 2^-127``
    (fp32 denormal, exact) and ``255 -> NaN`` per the OCP MX spec -- unlike
    the dense sentinel decode above. The Heretic/scan of all 28,672 target
    expert scale tensors showed bytes only in ``[61, 125]``, so this changes
    nothing for the real checkpoint and removes the silent 0/inf misdecode
    at the spec endpoints without any hot-path validation.
    """
    b = scale_u8.to(torch.int32)
    val = (b << 23).view(torch.float32)
    val = torch.where(b == 0, torch.full_like(val, _UE8M0_MIN_POW2), val)
    return torch.where(b == 255, torch.full_like(val, float("nan")), val)


_FP4_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def unpack_mxfp4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack OCP MXFP4 bytes (low nibble = even element) to float32 values."""
    lut = torch.tensor(_FP4_E2M1_VALUES, dtype=torch.float32, device=packed.device)
    lo = lut[(packed.to(torch.int32) & 0x0F).long()]
    hi = lut[((packed.to(torch.int32) >> 4) & 0x0F).long()]
    return torch.stack((lo, hi), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )


def dequant_mxfp4_tensor(
    packed_u8: torch.Tensor, scale_u8: torch.Tensor
) -> torch.Tensor:
    """Dequantize packed MXFP4 ``[..., N, K//2]`` + UE8M0 ``[..., N, K//32]``
    (OCP expert endpoints: byte 0 = 2^-127, byte 255 = NaN)."""
    vals = unpack_mxfp4(packed_u8)
    sc = ue8m0_packed_to_f32(scale_u8)
    k = vals.shape[-1]
    return (
        vals.view(*vals.shape[:-1], k // MXFP4_BLOCK_K, MXFP4_BLOCK_K)
        * sc.unsqueeze(-1)
    ).view(*vals.shape[:-1], k)


def pow2_ceil_scale_u8(amax: torch.Tensor) -> torch.Tensor:
    """OCP UE8M0 dynamic-activation scale: ceil-to-pow2 of ``amax / 448``.

    Returns unbiased-exponent bytes; ``amax == 0`` maps to ``127`` (scale 1.0).
    """
    s = amax.to(torch.float32) / FP8_E4M3_MAX
    bits = s.view(torch.int32)
    biased = (bits >> 23) & 0xFF
    mant = (bits & 0x7FFFFF) != 0
    # Round up to the next exponent whenever the mantissa is nonzero (s is not
    # an exact power of two). s == 0 has biased == 0 and stays 0 below.
    exp = torch.where(mant & (biased > 0), biased + 1, biased).clamp_(1, 254)
    exp = torch.where(amax > 0, exp, torch.full_like(exp, 127))
    return exp.to(torch.uint8)


def mxfp8_group_quantize_torch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic MXFP8 activation quantization reference for ``[M, K]`` rows.

    Returns ``(q fp8_e4m3fn [M, K], scale UE8M0 uint8 [M, K//32])``, matching
    the ``ceil(amax/448)`` UE8M0 scales the OCP spec and FlashInfer
    ``mxfp8_quantize`` produce.
    """
    x = x.to(torch.float32)
    m, k = x.shape
    blocks = x.view(m, k // MXFP8_BLOCK_K, MXFP8_BLOCK_K)
    amax = blocks.abs().amax(dim=-1)
    scale_u8 = pow2_ceil_scale_u8(amax)
    scale = ue8m0_to_f32(scale_u8)
    q = (blocks / scale.unsqueeze(-1)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    return q.view(m, k).to(torch.float8_e4m3fn), scale_u8


def dequant_mxfp8_weight(weight: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize ``[..., N, K]`` e4m3 + UE8M0 ``[..., N, K//32]`` to float32."""
    k = weight.shape[-1]
    sc = ue8m0_to_f32(scale_u8)
    w = weight.to(torch.float32).view(
        *weight.shape[:-1], k // MXFP8_BLOCK_K, MXFP8_BLOCK_K
    )
    return (w * sc.unsqueeze(-1)).view(*weight.shape[:-1], k)


def clamped_relu2_from_fp32(
    preactivation: torch.Tensor, clamp_value: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """Soft-clamped squared ReLU exactly as the checkpoint and kernels do it.

    FP32 pre-activation (NOT pre-rounded to the storage dtype) -> FP32
    ``c * tanh(pre / c)`` -> one round to ``out_dtype`` -> squared ReLU in
    ``out_dtype``. Rounding the pre-activation before the tanh is a
    different function (it moves the clamp by up to a full BF16 ulp near
    grid midpoints) and must not be used as the oracle.
    """
    import torch.nn.functional as F

    clamped = (clamp_value * torch.tanh(preactivation.float() / clamp_value)).to(
        out_dtype
    )
    return torch.square(F.relu(clamped))


def clamped_relu2_torch(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    """Storage-dtype entry point (matches D's ``models/mistral5.py`` CPU
    reference for a BF16 input, which is how the dense MLP calls it: the
    up-projection GEMM already rounded its output to the compute dtype)."""
    return clamped_relu2_from_fp32(x, clamp_value, out_dtype=x.dtype)


def mxfp4_moe_reference(
    x: torch.Tensor,
    w13_packed: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_value: float,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Device-agnostic grouped reference for one Mistral 5 non-gated MXFP4 MoE.

    Dequantizes only experts selected by this call (bounded; never expands the
    full bank) and applies the routed scaling factor exactly once in the
    combine. Doubles as the Triton kernel's unit-test oracle. Invalid routes
    (``-1`` under EP/DP padding, or any id outside ``[0, E)``) contribute
    exactly zero and never index the bank (Python would happily wrap
    negatives to the last expert).
    """
    m, k = x.shape
    out = torch.zeros(m, k, dtype=torch.float32, device=x.device)
    ids = topk_ids.long()
    for eid in ids.unique().tolist():
        if not (0 <= eid < w13_packed.shape[0]):
            continue
        tok_idx, k_idx = (ids == eid).nonzero(as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        w1 = dequant_mxfp4_tensor(w13_packed[eid], w13_scale[eid])
        w2 = dequant_mxfp4_tensor(w2_packed[eid], w2_scale[eid])
        # Kernel-faithful sequence: FP32 accumulate -> FP32 tanh clamp ->
        # BF16 round -> squared ReLU -> BF16 intermediate -> FP32 FC2.
        h = x[tok_idx].float() @ w1.t()
        act = clamped_relu2_from_fp32(h, clamp_value, x.dtype)
        y = act.float() @ w2.t()
        wgt = topk_weights[tok_idx, k_idx].to(torch.float32).unsqueeze(-1)
        out.index_add_(0, tok_idx, y * wgt)
    return (out * float(routed_scaling_factor)).to(x.dtype)


# ---------------------------------------------------------------------------
# Triton kernels: lazy, once (importing this module must not load triton)
# ---------------------------------------------------------------------------

_KERNELS: Optional[tuple] = None
_KERNELS_IMPORT_ERROR: Optional[BaseException] = None


def _get_triton_kernels():
    """Return ``(fc1, fc2, act_quant, mxfp8_gemm)`` after the first Nano
    kernel use. The kernel module is imported exactly once (success or
    failure cached); registry discovery and QFN boots never reach it."""
    global _KERNELS, _KERNELS_IMPORT_ERROR
    if _KERNELS is None and _KERNELS_IMPORT_ERROR is None:
        try:
            from sglang.srt.layers.quantization import mistral5_moe_kernels as _mk

            _KERNELS = (
                _mk._m5_fc1_kernel,
                _mk._m5_fc2_kernel,
                _mk._m5_act_quant_kernel,
                _mk._m5_mxfp8_gemm_kernel,
            )
        except ImportError as err:  # triton missing on this host
            _KERNELS_IMPORT_ERROR = err
    if _KERNELS is None:
        raise RuntimeError(
            "Mistral 5 packed-MXFP4 / MXFP8 kernels require triton "
            f"(import failed: {_KERNELS_IMPORT_ERROR})"
        ) from _KERNELS_IMPORT_ERROR
    return _KERNELS


def _moe_align(topk_ids: torch.Tensor, block_m: int, num_experts: int):
    return _m5_align_block_size(topk_ids, block_m, num_experts)


def _m5_align_block_size(
    topk_ids: torch.Tensor, block_size: int, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic, device-resident MoE alignment for the Mistral 5 grouped
    kernels.

    The generic 3.3.1 ``moe_align_block_size`` dispatches to the
    ``sgl-kernel`` AOT CUDA path above the 64-bucket threshold (and to the
    small-numel JIT twin below it); that kernel publishes the histogram
    prefix without a block barrier before the binary-search phase (no
    ``bar.sync`` between ``STS prefix`` and ``LDS prefix`` in the shipped
    sm_120a cubin), which can misassign blocks. Rather than touching shared
    kernel code, Nano uses this eager torch grouping adapted from
    ``sglang.kernels.ops.moe.virtual_experts._align_block_size_torch``
    (Apache-2.0, SGLang project) -- argsort/searchsorted/cumsum/scatter, no
    host sync, no compile dependency, fixed-shape buffers bounded by
    ``numel + (E+1) * (block-1)``.

    Out-of-range ids (EP/DP ``-1`` sentinels or anything outside ``[0, E)``)
    land in a reserved trailing bucket whose blocks surface to the caller as
    expert id ``-1``; the Mistral 5 grouped kernels zero-store those rows so
    invalid routes contribute exactly nothing. Same output contract as
    ``moe_align_block_size``: ``(sorted_token_ids int32 [capacity],
    expert_ids int32 [capacity // block_size], num_tokens_post_padded
    int32 [1])`` with padding slots = ``topk_ids.numel()``.
    """
    device = topk_ids.device
    flat_topk_ids = topk_ids.reshape(-1).to(torch.int64)
    num_total_tokens = flat_topk_ids.numel()

    sentinel = num_experts
    valid_mask = (flat_topk_ids >= 0) & (flat_topk_ids < num_experts)
    safe_topk_ids = torch.where(
        valid_mask, flat_topk_ids, torch.full_like(flat_topk_ids, sentinel)
    )

    bucket_count = num_experts + 1
    max_total_padded_tokens = (
        (num_total_tokens + bucket_count * (block_size - 1) + block_size - 1)
        // block_size
    ) * block_size
    max_num_blocks = max_total_padded_tokens // block_size

    sorted_token_ids = torch.full(
        (max_total_padded_tokens,),
        num_total_tokens,
        dtype=torch.int32,
        device=device,
    )
    expert_ids = torch.full((max_num_blocks,), -1, dtype=torch.int32, device=device)

    num_tokens_post_padded = torch.zeros((1,), dtype=torch.int32, device=device)
    if num_total_tokens == 0:
        return sorted_token_ids, expert_ids, num_tokens_post_padded

    # stable=True keeps intra-expert row order = pair order run to run
    # (the kernel treats rows independently, but the mapping is
    # reproducible for tests and debugging).
    sorted_order = torch.argsort(safe_topk_ids, stable=True)
    sorted_expert_ids = safe_topk_ids[sorted_order]
    expert_range = torch.arange(bucket_count, device=device, dtype=torch.int64)
    counts_offsets = torch.searchsorted(sorted_expert_ids, expert_range, right=False)
    counts_end = torch.searchsorted(sorted_expert_ids, expert_range, right=True)
    counts = counts_end - counts_offsets
    padded_counts = ((counts + block_size - 1) // block_size) * block_size
    total_padded = padded_counts.sum().to(torch.int32)
    num_tokens_post_padded = total_padded.reshape(1)
    padded_offsets = torch.cumsum(padded_counts, dim=0) - padded_counts

    token_ranks = (
        torch.arange(num_total_tokens, device=device, dtype=torch.int64)
        - counts_offsets[sorted_expert_ids]
    )
    output_positions = padded_offsets[sorted_expert_ids] + token_ranks
    sorted_token_ids.scatter_(
        0, output_positions.to(torch.int64), sorted_order.to(torch.int32)
    )

    block_counts = padded_counts // block_size
    # Device-native zeroing of the sentinel bucket: ``real_block_counts[sentinel]
    # = 0`` wraps the scalar as a CPU tensor and fails CUDA graph capture
    # ("Cannot copy between CPU and CUDA tensors during CUDA graph capture").
    real_block_counts = block_counts.masked_fill(expert_range == sentinel, 0)
    actual_num_blocks = real_block_counts.sum()

    block_offsets = torch.cumsum(real_block_counts, dim=0)
    all_block_positions = torch.arange(max_num_blocks, device=device, dtype=torch.int64)
    assigned_experts = torch.searchsorted(
        block_offsets, all_block_positions, right=True
    ).to(torch.int32)
    expert_ids.copy_(
        torch.where(
            all_block_positions < actual_num_blocks,
            assigned_experts,
            torch.full_like(assigned_experts, -1),
        )
    )
    return sorted_token_ids, expert_ids, num_tokens_post_padded


def mistral5_mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MXFP8 linear: dynamic e4m3/UE8M0-block32 activation x packed MXFP8
    weight, UE8M0 block-32 dense (row-major) scales. Exact on any device:
    e4m3 values and UE8M0 powers of two are exact in fp32, accumulation
    fp32, and the GEMM result crosses the BF16 store boundary on every
    device (same rounding point as the kernel epilogue) before any bias."""
    origin_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)
    n, k = weight.shape
    assert k % MXFP8_BLOCK_K == 0
    if not x_2d.is_cuda:
        q, xs = mxfp8_group_quantize_torch(x_2d.contiguous())
        a = q.to(torch.float32) * ue8m0_to_f32(xs).repeat_interleave(
            MXFP8_BLOCK_K, dim=1
        )
        # Round at the same boundary as the CUDA store (acc -> BF16 -> bias),
        # so a paired Mistral5MLP sees the identical BF16 -> FP32 clamp ->
        # BF16 -> squared-ReLU chain on CPU as on the SM120 device.
        out = (a @ dequant_mxfp8_weight(weight, weight_scale_inv).t()).to(x_2d.dtype)
    else:
        import triton

        _, _, act_quant, gemm = _get_triton_kernels()
        # Contiguous FIRST, then allocate: empty_like on a transposed
        # activation (e.g. [M=24, K=3072] viewing [K, M]) would inherit the
        # (1, M) stride and the kernels' row-major K-contiguous addressing
        # would overlap writes.
        x_2d = x_2d.contiguous()
        m = x_2d.shape[0]
        groups = k // MXFP8_BLOCK_K
        q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x_2d.device)
        xs = torch.empty((m, groups), dtype=torch.uint8, device=x_2d.device)
        bg = min(16, triton.next_power_of_2(groups))
        act_quant[(m, triton.cdiv(groups, bg))](
            x_2d,
            q,
            xs,
            m,
            K=k,
            GROUPS=groups,
            stride_xm=x_2d.stride(0),
            stride_qm=q.stride(0),
            BG=bg,
            num_warps=4,
        )
        out = torch.empty((m, n), dtype=x_2d.dtype, device=x_2d.device)
        block_m, block_n = 64, 64
        block_k = 128 if k % 128 == 0 else (64 if k % 64 == 0 else 32)
        grid_m, grid_n = triton.cdiv(m, block_m), triton.cdiv(n, block_n)
        gemm[(grid_m * grid_n,)](  # ponytail: fixed tiles; autotune when profiled
            q,
            xs,
            weight,
            weight_scale_inv,
            out,
            m,
            n,
            K=k,
            GROUPS=groups,
            stride_am=q.stride(0),
            stride_bn=weight.stride(0),
            stride_om=out.stride(0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=8,
            num_warps=4,
            num_stages=3,
        )
    out = out.view(*origin_shape[:-1], n)
    if bias is not None:
        out = out + bias
    return out


# ---------------------------------------------------------------------------
# SM120 native dense MXFP8 GEMM: FlashInfer mm_mxfp8(backend="b12x")
# ---------------------------------------------------------------------------
#
# The SM12x auto-selection rule is adapted (this file only) from SGLang PR
# #59476 (Apache-2.0), JustinTong0323/sglang @
# 6ec737b7f11b41047d54a44678959ddb7d793334,
# python/sglang/srt/layers/quantization/fp8_utils.py:1121-1129 and 1212-1225:
# under the ``auto`` FP8 GEMM policy, prefer FlashInfer's ``b12x`` ``mm_mxfp8``
# backend over CUTLASS on SM120 whenever ``K % 128 == 0`` (the donor measures it
# faster there at every M; it needs one full BK128 tile). We claim no speedup of
# our own -- no GPU ran here. The donor makes that choice inside the shared
# ``dispatch_w8a8_mxfp8_linear``; here it is made per paired linear at weight
# preparation instead, so the shared selection, the released quantization and
# every other architecture keep behaving exactly as before -- and it reads the
# CONFIGURED backend policy, because ``initialize_fp8_gemm_config()`` has already
# rewritten ``auto`` to ``cutlass`` on this device by the time weights load.
# FlashInfer's own ``mxfp8_quantize`` is deliberately NOT used: its
# zero/tiny-block scales differ from the checkpoint's UE8M0 packer, so the
# activation stays on ``_m5_act_quant_kernel`` and only the layout that kernel
# writes changes.

_B12X_CAPABILITY = (12, 0)
_B12X_MIN_CUDA = "13"  # flashinfer gemm_mm_mxfp8_cute_dsl._b12x_gemm_mxfp8_requirement
_B12X_MIN_DSL = "4.6.0"  # nvidia-cutlass-dsl (cute.nvgpu.warp.MmaMXF8Op)
_B12X_MIN_DIM = 128  # flashinfer _check_mm_mxfp8_problem_size (N and K floors)

# Private Nano W4 shared-expert trial. The environment is read once so graph
# capture and replay use the same dispatch decision.
_NANO_SHARED_ACTPACK = os.environ.get("SGLANG_NANO_SHARED_ACTPACK") == "1"
_NANO_SHARED_ACT_LOCAL_K = (2048, 4096)  # TP2 / TP1 down-projection widths
_NANO_SHARED_ACT_ROWS = frozenset(range(4, 65, 4))  # W4 x C1..C16
_NANO_SHARED_ACT_BUILDS: dict[int, bool] = {}


def b12x_gate_ok(
    n: int,
    k: int,
    *,
    capability: Tuple[int, int],
    policy_is_auto: bool,
    api_supports_b12x: bool,
    cuda_version: Optional[str],
    dsl_version: Optional[str],
) -> bool:
    """Pure SM120 b12x eligibility decision (the facts come from
    :func:`_b12x_supported`); no imports or device calls, so the CPU tests can
    drive every branch.

    Versions are compared the way FlashInfer compares them -- PEP 440, so a
    ``4.6.0rc1`` DSL and a CUDA 12.8 toolkit both decline here rather than
    raising inside the first forward, and an unreadable version declines.
    ``K % 128 == 0`` is FlashInfer's requirement (one full BK128 tile);
    ``N % 128 == 0`` is Nano's own tightening -- it is what lets the
    checkpoint's scale grid be re-laid into the swizzled layout without
    zero-padding, and every Nano TP1 projection satisfies it.
    """
    # SM120 only: FlashInfer's API also claims SM121, but its own auto selection
    # (and the donor's) skips GB10, where cutlass/cudnn are faster in most cases.
    if not (policy_is_auto and api_supports_b12x) or capability != _B12X_CAPABILITY:
        return False
    if cuda_version is None or dsl_version is None:
        return False
    try:
        cuda_ok = Version(cuda_version) >= Version(_B12X_MIN_CUDA)
        dsl_ok = Version(dsl_version) >= Version(_B12X_MIN_DSL)
    except InvalidVersion:
        return False
    if not (cuda_ok and dsl_ok):
        return False
    return n >= _B12X_MIN_DIM and k >= _B12X_MIN_DIM and n % 128 == 0 and k % 128 == 0


def _b12x_policy_is_auto() -> bool:
    """Whether the user left ``--fp8-gemm-backend`` at ``auto``, read from the
    CONFIGURED server arg rather than from ``get_fp8_gemm_runner_backend()``:
    the scheduler calls ``initialize_fp8_gemm_config()`` before the model is
    loaded, and on SM120 that already rewrote the resolved global ``auto`` ->
    ``cutlass``, so the resolved value is false for the default config on the
    very device this path exists for. An unpublished context keeps the server
    default (a direct call, as the CPU tests make)."""
    ctx = get_context()
    if not ctx.is_config_namespace_published("exec"):
        return True
    return get_exec().kernel.fp8_gemm_runner_backend == "auto"


@lru_cache(maxsize=1)
def _b12x_host_versions() -> Tuple[Optional[str], Optional[str]]:
    """``(cuda, dsl)`` read the way FlashInfer's b12x checker reads them: its own
    ``get_cuda_version()`` -- the selected nvcc, with torch's build-time value
    only as its fallback -- instead of SGLang's ``torch.version.cuda`` helper,
    plus the installed DSL wheel. ``None`` on either side means "unknown", which
    the gate declines; a missing toolkit or wheel is not an error here, and no
    CUDA failure at forward time can be masked by it."""
    try:
        from flashinfer.jit.cpp_ext import get_cuda_version

        try:
            cuda = str(get_cuda_version())
        except (RuntimeError, ValueError):  # no nvcc and torch is not CUDA-built
            cuda = None
    except ImportError:  # FlashInfer went away since the availability check
        cuda = None
    try:
        dsl = importlib.metadata.version("nvidia-cutlass-dsl")
    except importlib.metadata.PackageNotFoundError:
        dsl = None
    return cuda, dsl


def _b12x_api_supports_b12x(cc: int) -> bool:
    """FlashInfer's own claim that a ``b12x`` MXFP8 backend exists for compute
    capability ``cc``. Only that: FlashInfer enforces the CUDA/DSL floors and the
    problem size at call time, which the gate re-checks."""
    try:
        from flashinfer import mm_mxfp8
    except ImportError:  # disappeared since the availability check
        return False
    check = getattr(mm_mxfp8, "is_backend_supported", None)
    return bool(check is not None and check("b12x", cc))


def _b12x_supported(n: int, k: int, device: torch.device) -> bool:
    """Collect the b12x facts and gate on them. Called once per paired linear
    while its weights are prepared -- never during registry discovery (a QFN boot
    imports neither FlashInfer nor the CuTe DSL), never per token, and with no
    kernel launch or host sync: the configured policy, the device capability, the
    toolkit probe and the wheel metadata are the only queries, the last two
    cached."""
    # Shape and policy first: an ineligible layer, a non-auto backend or a
    # FlashInfer-less host must not pay for the toolkit probe or the import.
    if device.type != "cuda" or n % 128 != 0 or k % 128 != 0:
        return False
    if not _b12x_policy_is_auto() or not is_flashinfer_available():
        return False
    capability = torch.cuda.get_device_capability(device)
    api_supports_b12x = capability == _B12X_CAPABILITY and _b12x_api_supports_b12x(
        capability[0] * 10 + capability[1]
    )
    cuda_version, dsl_version = _b12x_host_versions()
    return b12x_gate_ok(
        n,
        k,
        capability=capability,
        policy_is_auto=True,
        api_supports_b12x=api_supports_b12x,
        cuda_version=cuda_version,
        dsl_version=dsl_version,
    )


def _nano_shared_actpack_build(capability: Tuple[int, int], k: int) -> bool:
    """Build once per TP local width; failure keeps the ordinary path."""
    if capability != _B12X_CAPABILITY or k not in _NANO_SHARED_ACT_LOCAL_K:
        return False
    decided = _NANO_SHARED_ACT_BUILDS.get(k)
    if decided is not None:
        return decided
    try:
        from sglang.kernels.ops.gemm.mistral5_nano_shared_actpack import prepare

        prepare(k)
    except Exception as err:
        logger.warning(
            "Mistral 5 Nano shared activation packing disabled for local "
            "width %d: %s",
            k,
            err,
        )
        _NANO_SHARED_ACT_BUILDS[k] = False
        return False
    _NANO_SHARED_ACT_BUILDS[k] = True
    return True


def mxfp8_scale_swizzle_128x4(scale_u8: torch.Tensor) -> torch.Tensor:
    """Row-major UE8M0 bytes ``[R, C]`` -> FlashInfer's flat 128x4-swizzled scale
    layout, i.e. the bytes ``flashinfer.block_scale_interleave`` writes: rows
    padded to 128 and columns to 4, then the offset
    ``((r // 128) * (C_pad // 4) + c // 4) * 512 + (r % 32) * 16
      + ((r % 128) // 32) * 4 + c % 4``.

    Reimplemented rather than called, because that op is a FlashInfer CUDA
    kernel with no CPU path: this way the weight re-layout and the layout the
    activation kernel stores share one definition that the CPU tests can pin
    against the formula (device-side b12x output is the remaining check).
    """
    r, c = scale_u8.shape
    r_pad, c_pad = ((r + 127) // 128) * 128, ((c + 3) // 4) * 4
    padded = scale_u8
    if (r_pad, c_pad) != (r, c):
        padded = torch.zeros(
            (r_pad, c_pad), dtype=scale_u8.dtype, device=scale_u8.device
        )
        padded[:r, :c] = scale_u8
    return (
        padded.view(r_pad // 128, 4, 32, c_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(-1)
        .contiguous()
    )


def mistral5_mxfp8_linear_b12x(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_swizzled: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    clamp_value: Optional[float] = None,
) -> torch.Tensor:
    """Paired-MXFP8 linear on the real SM120 MXFP8 GEMM: the same e4m3/UE8M0
    block-32 activation the Triton path produces (written straight into the
    128x4 layout b12x reads), the packed weight passed transposed, BF16 store,
    bias after the store boundary -- so only the GEMM differs from
    :func:`mistral5_mxfp8_linear`.
    """
    origin_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)
    # Contiguous FIRST, then allocate (a transposed activation would otherwise
    # hand the packer a stride-(1, M) buffer).
    x_2d = x_2d.contiguous()
    m, k = x_2d.shape
    n = weight.shape[0]
    groups = k // MXFP8_BLOCK_K
    if m == 0:
        # b12x needs a non-empty M; an empty batch has nothing to multiply, so
        # return the (undefined) zero-row result the Triton path's empty grid
        # would have produced.
        out = torch.empty(
            (*origin_shape[:-1], n), dtype=torch.bfloat16, device=x_2d.device
        )
        return out if bias is None else out + bias

    if clamp_value is not None:
        from sglang.kernels.ops.gemm.mistral5_nano_shared_actpack import (
            fused_clamped_relu2_mxfp8_pack,
        )

        q, xs = fused_clamped_relu2_mxfp8_pack(x_2d, clamp_value)
    else:
        import triton

        _, _, act_quant, _ = _get_triton_kernels()
        q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x_2d.device)
        # Rows past M are never multiplied but must not be garbage: UE8M0 byte
        # 255 decodes to NaN under OCP, which would poison an accumulator lane.
        xs = torch.zeros(
            ((m + 127) // 128) * 128 * groups,
            dtype=torch.uint8,
            device=x_2d.device,
        )
        bg = min(16, triton.next_power_of_2(groups))
        act_quant[(m, triton.cdiv(groups, bg))](
            x_2d,
            q,
            xs,
            m,
            K=k,
            GROUPS=groups,
            stride_xm=x_2d.stride(0),
            stride_qm=q.stride(0),
            BG=bg,
            SF_SWIZZLE=True,
            num_warps=4,
        )
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mm_mxfp8

    out = flashinfer_mm_mxfp8(
        q,
        weight.t(),
        xs,
        weight_scale_swizzled,
        out_dtype=torch.bfloat16,
        use_8x4_sf_layout=False,
        backend="b12x",
    )
    out = out.view(*origin_shape[:-1], n)
    if bias is not None:
        out = out + bias
    return out


class Mistral5Mxfp8LinearMethod(Fp8LinearMethod):
    """MXFP8 linear method accepting Nano's BF16 weights + F32 UE8M0 scales.

    Weights and scales load in their checkpoint dtypes (BF16 + F32) so
    ``ColumnParallelLinear`` / ``RowParallelLinear`` / ``QKVParallelLinear``
    shard them across TP ranks without custom sharding code. Once loaded,
    ``process_weights_after_loading`` quantizes ``weight`` to ``float8_e4m3fn``
    with the checkpoint's ``qscale_weight`` (packed to UE8M0 ``uint8``).
    On SM100+ with a native MXFP8 dense backend the layer hands off to
    ``Fp8LinearMethod``; on SM120 it runs the real FlashInfer ``b12x`` MXFP8
    GEMM when the installed FlashInfer supports it (see ``_b12x_supported``);
    on SM120 without that support and on CPU it runs the bundled exact
    Triton/torch MXFP8 linear, so Nano never depends on an SM100-only kernel.
    Packing is startup-only; hot weight mutation of a packed layer is refused by
    :meth:`rejects_weight_update` before any write (the checkpoint would
    re-stream BF16 + F32 while the parameters now hold FP8 + UE8M0, and a raw
    cast of a fractional F32 scale into uint8 would silently become zero).
    """

    def __init__(self, fp8_config: Fp8Config):
        super().__init__(fp8_config)
        major = torch.cuda.get_device_capability()[0] if _cuda_available() else -1
        # SM100/SM103/SM110 keep the native FlashInfer/DeepGEMM MXFP8 path;
        # SM12x and everything else use the bundled exact Triton kernel.
        self._native = (
            major != -1
            and major < 12
            and not (
                self.mxfp8_dense_backend is not None
                and self.mxfp8_dense_backend.is_unsupported()
            )
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        skip_block_quant_check: bool = False,
        **extra_weight_attrs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        if not skip_block_quant_check and input_size_per_partition % MXFP8_BLOCK_K != 0:
            raise ValueError(
                f"Mistral 5 MXFP8 linear requires input_size_per_partition "
                f"({input_size_per_partition}) divisible by {MXFP8_BLOCK_K}."
            )
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype
        layer.weight_block_size = [1, MXFP8_BLOCK_K]

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition, input_size_per_partition, dtype=params_dtype
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        # Initialize to 1.0 (neutral scale) so dummy loads stay finite.
        scale = BlockQuantScaleParameter(
            data=torch.ones(
                output_size_per_partition,
                (input_size_per_partition + MXFP8_BLOCK_K - 1) // MXFP8_BLOCK_K,
                dtype=torch.float32,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale_inv", scale)
        layer.register_parameter("input_scale", None)

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_mistral5_mxfp8_packed", False):
            # Startup-only packing; hot updates are refused before reaching
            # here (see rejects_weight_update), so a repeat call is a no-op
            # rather than a requantization on already-packed storage.
            return
        shared_actpack = getattr(layer, "_mistral5_shared_actpack_target", False)
        if shared_actpack:
            layer._mistral5_shared_actpack = False
        w = layer.weight.data
        s = layer.weight_scale_inv.data
        if w.dtype != torch.bfloat16 or s.dtype != torch.float32:
            raise ValueError(
                "Mistral 5 MXFP8 linear expects the checkpoint pair BF16 "
                f"weight + F32 power-of-2 scale, got {w.dtype} / {s.dtype}"
            )
        n, k = w.shape
        if k % MXFP8_BLOCK_K != 0:
            raise ValueError(
                f"Mistral 5 MXFP8 weight K={k} is not a multiple of {MXFP8_BLOCK_K}."
            )
        scale_u8 = f32_pow2_to_ue8m0(s)
        # Reconstruct exact UE8M0 float32 multiplier so quantization matches
        # what the MXFP8 kernels read from scale_u8.
        scale_pow2 = ue8m0_to_f32(scale_u8)
        safe_scale = torch.where(
            scale_pow2 > 0, scale_pow2, torch.ones_like(scale_pow2)
        )
        w_blocks = w.to(torch.float32).view(n, k // MXFP8_BLOCK_K, MXFP8_BLOCK_K)
        scaled = torch.where(
            scale_pow2.unsqueeze(-1) > 0,
            w_blocks / safe_scale.unsqueeze(-1),
            torch.zeros_like(w_blocks),
        )
        w_fp8 = scaled.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        w_fp8 = w_fp8.view(n, k).contiguous()

        # Rebind in place so the sharded (QKV / row-parallel) loader attrs
        # survive the dtype switch; the loader itself is then refused below.
        copy_or_rebind_param(layer, "weight", w_fp8)
        copy_or_rebind_param(layer, "weight_scale_inv", scale_u8.contiguous())
        layer.weight_scale_inv.requires_grad_(False)
        layer.weight_scale_inv.format_ue8m0 = True
        layer._mistral5_mxfp8_packed = True
        if self._native:
            # Hand off to the native backend's scale swizzle (SM100 path).
            self._process_mxfp8_linear_weight_scale(layer)
        layer._mistral5_mxfp8_native = self._native
        # SM120: re-lay the packed scales ONCE into the flat 128x4 layout
        # mm_mxfp8(backend="b12x") reads (the row-major copy above stays as the
        # fallback / reference layout), and only for the shapes b12x can take.
        layer._mistral5_mxfp8_b12x = not self._native and _b12x_supported(
            n, k, layer.weight.device
        )
        if layer._mistral5_mxfp8_b12x:
            copy_or_rebind_param(
                layer,
                "weight_scale_inv_b12x",
                mxfp8_scale_swizzle_128x4(layer.weight_scale_inv.data),
            )
        if (
            _NANO_SHARED_ACTPACK
            and shared_actpack
            and layer._mistral5_mxfp8_b12x
            and layer.weight.is_cuda
            and k in _NANO_SHARED_ACT_LOCAL_K
        ):
            capability = torch.cuda.get_device_capability(layer.weight.device)
            layer._mistral5_shared_actpack = _nano_shared_actpack_build(capability, k)

    def rejects_weight_update(self, layer: torch.nn.Module, op: str) -> Optional[str]:
        """No hot mutation on a packed paired-MXFP8 layer (any layout)."""
        if not getattr(layer, "_mistral5_mxfp8_packed", False):
            return None
        return (
            f"{op} cannot run on a Mistral 5 paired-MXFP8 linear: the BF16 "
            "weight and F32 power-of-2 qscale were packed into FP8 + UE8M0 "
            "once at load time, so re-streaming checkpoint BF16/F32 tensors "
            "could not re-apply that packing in place (a fractional F32 "
            "scale cast to uint8 is zero). Restart to re-pack."
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        clamp_value = _M5_SHARED_ACT_CLAMP.get()
        if clamp_value is not None:
            if getattr(
                layer, "_mistral5_mxfp8_b12x", False
            ) and nano_shared_actpack_call_ok(layer, x):
                return mistral5_mxfp8_linear_b12x(
                    x,
                    layer.weight,
                    layer.weight_scale_inv_b12x,
                    bias,
                    clamp_value=clamp_value,
                )
            # The MLP scope normally guarantees the fused gate above. Keep the
            # raw-input contract correct if a direct caller enters it elsewhere.
            x = clamped_relu2_torch(x, clamp_value)
        if getattr(layer, "_mistral5_mxfp8_native", False):
            return super().apply(layer, x, bias)
        if getattr(layer, "_mistral5_mxfp8_b12x", False):
            return mistral5_mxfp8_linear_b12x(
                x, layer.weight, layer.weight_scale_inv_b12x, bias
            )
        return mistral5_mxfp8_linear(x, layer.weight, layer.weight_scale_inv, bias)


def _cuda_available() -> bool:
    return torch.cuda.is_available() and torch.cuda.device_count() > 0


# Preparation and successful dispatch reports are process-wide, keyed by the
# actual route rather than by the repeated expert layers that share it.
_M5_PREPARATION_LOGGED: set = set()
_M5_DISPATCH_LOGGED: set = set()


def _log_m5_dispatch(route: str, rows: int) -> None:
    """Report the first successful CUDA expert call outside graph capture."""
    if route in _M5_DISPATCH_LOGGED or torch.cuda.is_current_stream_capturing():
        return
    _M5_DISPATCH_LOGGED.add(route)
    logger.info(
        "Mistral 5 MXFP4 experts: first successful %s call (rows=%d); "
        "later calls of this route are silent",
        route,
        rows,
    )


def _m5_grouped_moe_forward(
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_value: float,
    routed_scaling_factor: float,
    *,
    block_m: Optional[int] = None,
    bf16_dot: Optional[bool] = None,
) -> torch.Tensor:
    """Grouped FC1/FC2 over the resident packed banks.

    ``block_m``/``bf16_dot`` pin the two prefill knobs (a device comparison
    runs both implementations through these overrides); left unset, the
    Nano-gated policy below picks them from the resident geometry and the
    activation dtype.
    """
    import triton

    fc1, fc2, _, _ = _get_triton_kernels()
    m, top_k = topk_ids.shape
    e, n, _ = layer.w13_weight.shape
    k = layer.w2_weight.shape[1]
    if bf16_dot is None:
        # Prefill-only and Nano-only: only a live, positively identified
        # ordinary EXTEND (recorded by nano_gemv_decode_step, which the
        # model block already enters per forward) counts as prefill --
        # grouped decode past the packed fast path's row cap, speculative
        # verify, MIXED chunks, IDLE, an absent mode, a call outside any
        # proof scope, and any other geometry or activation dtype all keep
        # the shipped FP32-operand control. No data scan: an E2M1 x UE8M0
        # product has a significand of 1 or 1.5, so no finite FP32 weight
        # lands in BF16's overflow window -- the f32->bf16 operand cast
        # inside the kernel is bit-exact, or inf for both paths, across the
        # whole UE8M0 byte domain (all 256 bytes x 16 payloads are checked
        # in test_mistral5_grouped_prefill; scale bytes 0/1 additionally
        # hit the tensor core's BF16-subnormal rule -- exact or flushed,
        # never wrong, measured by the device probe, and absent from the
        # checkpoint's [61, 125] scale range).
        bf16_dot = (
            x.dtype == torch.bfloat16
            and (e, k, n, top_k) == _NANO_GEMV_GEOMETRY
            and _M5_GROUPED_EXTEND.get()
        )
    if block_m is None:
        if bf16_dot:
            # Tile by routing density: Nano prefill spreads m * top_k pairs
            # over 512 experts (a 513-token prompt averages ~10 routes per
            # expert), so the shipped 64-row tile mostly computes padding --
            # an E-route expert needs ceil(c / block_m) tiles however small
            # the tile, and every tile costs a full weight read. Average
            # routes/expert picks 16/32/64; every unproven shape keeps the
            # shipped 32/64 rule exactly.
            d = -(-(m * top_k) // e)
            block_m = 16 if d <= 16 else 32 if d <= 32 else 64
        else:
            block_m = 32 if m <= 256 else 64
    sorted_ids, expert_ids, num_post = _moe_align(topk_ids, block_m, e)
    inter = torch.empty((m * top_k, n), dtype=x.dtype, device=x.device)
    part = torch.empty((m, top_k, k), dtype=torch.float32, device=x.device)
    # Host-side launch bound; tiles past the device-side padded count exit on
    # the num_tokens_post_padded check and the reserved invalid-route bucket
    # zero-stores, so no host sync is needed (keeps this cuda-graph
    # capturable later). Capacity alone is ~E tiles for any decode batch, as
    # the aligner reserves a partial tile per bucket ((E + 1) * (block_m - 1)
    # slots): top-10 / E=512 / block_m=32 / M=1 asks for 498 tiles per
    # projection while at most 10 can hold a route. A bucket of c routes
    # occupies ceil(c / block_m) <= c tiles -- the padded invalid-route
    # bucket is a bucket too -- and buckets are packed without gaps, so every
    # tile that can do work sits below num_post / block_m <= m * top_k, which
    # is why the tighter bound loses no populated tile. Both bounds are shape
    # derived (num_post is never read back), so the grid stays capturable and
    # independent of how the router spreads routes; empty batches keep the
    # full capacity grid, where every tile exits on the padded-count check.
    grid_m = triton.cdiv(sorted_ids.numel(), block_m)
    if m * top_k:
        grid_m = min(grid_m, m * top_k)
    assert (
        n % 64 == 0 and k % 64 == 0
    ), "Mistral 5 packed experts need 64-aligned intermediate/hidden sizes"
    block_k = 128 if k % 128 == 0 else 64
    fc1[(grid_m, n // 64)](
        x,
        layer.w13_weight,
        layer.w13_weight_scale,
        inter,
        sorted_ids,
        expert_ids,
        num_post,
        m * top_k,
        e,
        x.stride(0),
        layer.w13_weight.stride(0),
        layer.w13_weight.stride(1),
        layer.w13_weight_scale.stride(0),
        layer.w13_weight_scale.stride(1),
        inter.stride(0),
        K=k,
        TOP_K=top_k,
        CLAMP=float(clamp_value),
        BLOCK_M=block_m,
        BLOCK_N=64,
        BLOCK_K=block_k,
        BF16_DOT=bf16_dot,
        num_warps=4,
        num_stages=3,
    )
    block_k2 = 128 if n % 128 == 0 else 64
    fc2[(grid_m, k // 64)](
        inter,
        layer.w2_weight,
        layer.w2_weight_scale,
        topk_weights,
        part,
        sorted_ids,
        expert_ids,
        num_post,
        m * top_k,
        e,
        inter.stride(0),
        layer.w2_weight.stride(0),
        layer.w2_weight.stride(1),
        layer.w2_weight_scale.stride(0),
        layer.w2_weight_scale.stride(1),
        part.stride(1),
        K=n,
        SCALE_MUL=float(routed_scaling_factor),
        BLOCK_M=block_m,
        BLOCK_N=64,
        BLOCK_K=block_k2,
        BF16_DOT=bf16_dot,
        num_warps=4,
        num_stages=3,
    )
    return part.sum(dim=1).to(x.dtype)


# ---------------------------------------------------------------------------
# SM120 packed-MXFP4 routed-expert decode fast path (Nano / "LeChonk" only)
#
# Adapted from Strata's BF16-input batched MXFP4 expert kernels; the CUDA
# header carries the MIT notice and every modification made for this tree.
# ---------------------------------------------------------------------------

# Nano's routed geometry: experts, latent, TP1 intermediate, top-k. TP2 keeps
# the same experts/latent/top-k but resides with a 2048-wide local intermediate;
# the native paths accept exactly those two local widths and exact bank shapes.
_NANO_GEMV_GEOMETRY = (512, 768, 4096, 10)
_NANO_GEMV_LOCAL_INTERMEDIATES = (_NANO_GEMV_GEOMETRY[2], 2048)
_NANO_GEMV_CAPABILITY = (12, 0)
# One row ceiling for the whole path, restated (never derived) at every
# dispatch layer: here, NANO_MAX_M in the JIT wrapper, kMaxDecodeRows in the
# CUDA host guard and _ROUTED_OVERLAP_MAX_TOKENS in models/mistral5.py.
# Count physical rows, including graph padding. At C16 the verifier sends
# 64 rows at width four and 128 at width eight. The limit describes capacity.
# A lower performance crossover needs measurements at each batch size.
_NANO_GEMV_MAX_M = 128
_NANO_GEMV_MODE_FREE_M = 2
_NANO_GEMV_ALIGN = 16  # the kernels load the banks and rows as uint4
# Only these modes may use the packed path above two rows. Verify also
# satisfies is_extend(), so keep it separate from ordinary grouped prefill.
# The draft extension is the third, separate fact and needs the MTP caller too
# (``nano_gemv_decode_step(mtp=True)``), so it covers the built-in draft's own
# replay and no other block's extend-shaped batch.
_NANO_GEMV_WIDE_MODES = {
    "DECODE": "is_decode",
    "TARGET_VERIFY": "is_target_verify",
    "DRAFT_EXTEND_V2": "is_draft_extend_v2",
}

_NANO_GEMV_DECODE = contextvars.ContextVar("mistral5_nano_gemv_decode", default=False)
_NANO_GEMV_VERIFY = contextvars.ContextVar("mistral5_nano_gemv_verify", default=False)
_NANO_GEMV_DRAFT_EXTEND = contextvars.ContextVar(
    "mistral5_nano_gemv_draft_extend", default=False
)
_NANO_GEMV_MTP = contextvars.ContextVar("mistral5_nano_gemv_mtp", default=False)
_M5_GROUPED_EXTEND = contextvars.ContextVar("mistral5_grouped_extend", default=False)
_M5_SHARED_ACT_CLAMP = contextvars.ContextVar("mistral5_shared_act_clamp", default=None)
_NANO_SHARED_ACT_W4 = contextvars.ContextVar(
    "mistral5_nano_shared_act_w4", default=False
)


def nano_shared_actpack_call_ok(layer: torch.nn.Module, x: torch.Tensor) -> bool:
    """Private target-verify W4 gate; all other calls keep the old path."""
    return bool(
        _NANO_SHARED_ACTPACK
        and _NANO_GEMV_VERIFY.get()
        and _NANO_SHARED_ACT_W4.get()
        and not _NANO_GEMV_MTP.get()
        and getattr(layer, "_mistral5_shared_actpack", False)
        and getattr(layer, "_mistral5_mxfp8_b12x", False)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] in _NANO_SHARED_ACT_ROWS
        and x.shape[1] in _NANO_SHARED_ACT_LOCAL_K
        and x.is_contiguous()
    )


@contextlib.contextmanager
def nano_shared_actpack_scope(clamp_value: float):
    """Pass the raw up-projection clamp to this down projection only."""
    token = _M5_SHARED_ACT_CLAMP.set(clamp_value)
    try:
        yield
    finally:
        _M5_SHARED_ACT_CLAMP.reset(token)


@contextlib.contextmanager
def nano_shared_actpack_w4_scope(enabled: bool):
    """Prove the model's exact W4 verify geometry for this shared MLP call."""
    token = _NANO_SHARED_ACT_W4.set(bool(enabled))
    try:
        yield
    finally:
        _NANO_SHARED_ACT_W4.reset(token)


def _nano_gemv_proven_mode(forward_mode) -> Optional[str]:
    """The wide-band proof carried by a live ``forward_mode``, as its name, or
    ``None`` when the mode is unproven. The name picks the predicate and the
    predicate has to agree, so an object that merely claims a proven name stays
    unproven and defaults to the grouped path."""
    name = getattr(forward_mode, "name", None) if forward_mode is not None else None
    predicate = _NANO_GEMV_WIDE_MODES.get(name) if name is not None else None
    if predicate is None:
        return None
    return name if bool(getattr(forward_mode, predicate, lambda: False)()) else None


@contextlib.contextmanager
def nano_gemv_decode_step(forward_mode, *, mtp: bool = False):
    """Prove a live ``forward_batch.forward_mode`` (or ``None``) to this call's
    routed-expert dispatch, for rows past the baseline band.

    Per-invocation, never stale: the ContextVar tokens are reset in a finally,
    so an exception mid-forward unwinds them, nesting restores the outer
    scope, and concurrent worker contexts never share the proof. CUDA graph
    capture evaluates the gate host-side, so the decision is baked into what
    is captured and replay never re-reads this. The mode object is duck-typed
    on purpose -- nothing scheduler-side may enter the quantization module's
    imports -- and an absent mode is simply unproven, which keeps the grouped
    path.

    Ordinary decode, live target verify and the MTP block's live draft
    extension are recorded as the three separate facts they are
    (``_NANO_GEMV_DECODE`` / ``_NANO_GEMV_VERIFY`` / ``_NANO_GEMV_DRAFT_EXTEND``):
    the wide-row gate needs any one of them, and nothing has to pretend a verify
    step is a decode step -- or a draft extend is either -- to get it. The draft
    extension needs the caller too: only ``mtp=True``, which only the built-in
    draft's own block passes, pairs with the proven ``DRAFT_EXTEND_V2`` mode to
    record it, so every other block's extend-shaped batch stays grouped.

    The same scope also records the grouped prefill proof, without changing
    the decode decision it was built for: ``_M5_GROUPED_EXTEND`` is true only
    for a positively identified ordinary EXTEND (``is_extend`` alone admits
    MIXED, TARGET_VERIFY, SPLIT_PREFILL and DLLM_EXTEND, and a row count is
    no proof of prefill -- grouped decode lives past the packed fast path's
    row cap and the CLI allows wider concurrency), so ordinary prefill, mixed,
    idle, draft-extension, verify and every other step keep the shipped grouped
    mode; the draft-extension proof above is a separate decision and does not
    hand this flag to a draft extend."""
    proven = _nano_gemv_proven_mode(forward_mode)
    extend = (
        forward_mode is not None
        and getattr(forward_mode, "name", None) == "EXTEND"
        and bool(forward_mode.is_extend())
    )
    token = _NANO_GEMV_DECODE.set(proven == "DECODE")
    vtoken = _NANO_GEMV_VERIFY.set(proven == "TARGET_VERIFY")
    dtoken = _NANO_GEMV_DRAFT_EXTEND.set(bool(mtp) and proven == "DRAFT_EXTEND_V2")
    mtoken = _NANO_GEMV_MTP.set(bool(mtp))
    etoken = _M5_GROUPED_EXTEND.set(extend)
    try:
        yield
    finally:
        _M5_GROUPED_EXTEND.reset(etoken)
        _NANO_GEMV_MTP.reset(mtoken)
        _NANO_GEMV_DRAFT_EXTEND.reset(dtoken)
        _NANO_GEMV_VERIFY.reset(vtoken)
        _NANO_GEMV_DECODE.reset(token)


def _nano_gemv_topology_intermediate(layer: torch.nn.Module) -> Optional[int]:
    """Return the shipped local width for the layer's actual TP layout."""
    tp_size = getattr(layer, "moe_tp_size", None)
    if tp_size not in (1, 2):
        return None
    inter = _NANO_GEMV_GEOMETRY[2] // tp_size
    if getattr(layer, "intermediate_size_per_partition", None) != inter:
        return None
    return inter


def nano_gemv_banks_ok(
    capability: Tuple[int, int],
    shapes: Tuple[Tuple[int, ...], ...],
    dtypes: Tuple[torch.dtype, ...],
    contiguous: bool,
    aligned: bool,
    inter: int = _NANO_GEMV_GEOMETRY[2],
) -> bool:
    """Pure resident-bank/device half of the fast-path decision (the facts come
    from :func:`_nano_gemv_bank_facts`). No device call, no import, so the CPU
    tests can drive every exclusion.

    ``shapes``/``dtypes`` are ``(w13, w13_scale, w2, w2_scale)``: the exact-shape
    equality also pins the separately stored U8 payload + UE8M0 block-32 scale
    layout and the non-gated one-matrix-per-expert form. ``inter`` defaults to
    the original TP1 width, 4096; TP2 callers must supply the topology-proven
    local width, 2048. Topology is checked separately during weight preparation.
    """
    if inter not in _NANO_GEMV_LOCAL_INTERMEDIATES:
        return False
    e, latent, _, _ = _NANO_GEMV_GEOMETRY
    return (
        capability == _NANO_GEMV_CAPABILITY
        and contiguous
        and aligned
        and dtypes == (torch.uint8, torch.uint8, torch.uint8, torch.uint8)
        and shapes
        == (
            (e, inter, latent // 2),
            (e, inter, latent // MXFP4_BLOCK_K),
            (e, latent, inter // 2),
            (e, latent, inter // MXFP4_BLOCK_K),
        )
    )


def nano_gemv_call_ok(
    m: int,
    top_k: int,
    dtypes: Tuple[torch.dtype, torch.dtype, torch.dtype],
    contiguous: bool,
    aligned: bool,
    decode: bool = False,
    verify: bool = False,
    draft_extend: bool = False,
) -> bool:
    """Pure per-call half of the decision: rows up to ``_NANO_GEMV_MODE_FREE_M``
    go by row count only -- the baseline dispatch, narrow extends included --
    while wider rows up to ``_NANO_GEMV_MAX_M`` additionally need a live proven
    mode: ``decode`` (ordinary decode), ``verify`` (target verify) or
    ``draft_extend`` (the MTP block's draft extension), the three separate
    proofs of :func:`nano_gemv_decode_step`. Any one opens the wide band, none
    is assumed, and an unproven wide row -- ordinary prefill, mixed, idle, a
    draft extension from a caller that did not name one, an unknown mode, no
    scope at all, or a nesting/exception that already unwound the proof -- falls
    back to grouped exactly as it did when the band stopped at seven. In both
    bands: Nano's top-10, BF16 activations, I32 device ids and FP32 route
    weights, contiguous and with the 16B alignment the vector loads need.
    Cheaper than the grouped launch's own bookkeeping, so it stays on the hot
    path; the device capability and the banks are checked once, at weight
    preparation."""
    if not (
        1 <= m <= _NANO_GEMV_MAX_M
        and top_k == _NANO_GEMV_GEOMETRY[3]
        and dtypes == (torch.bfloat16, torch.int32, torch.float32)
        and contiguous
        and aligned
    ):
        return False
    return m <= _NANO_GEMV_MODE_FREE_M or decode or verify or draft_extend


def _nano_gemv_bank_facts(layer: torch.nn.Module) -> tuple:
    """Return ``(shapes, dtypes, all_contiguous, all_16B_aligned)`` of the four
    expert banks, read without touching their contents."""
    banks = (
        layer.w13_weight,
        layer.w13_weight_scale,
        layer.w2_weight,
        layer.w2_weight_scale,
    )
    return (
        tuple(tuple(int(s) for s in b.shape) for b in banks),
        tuple(b.dtype for b in banks),
        all(b.is_contiguous() for b in banks),
        all(b.data_ptr() % _NANO_GEMV_ALIGN == 0 for b in banks),
    )


# One build decision per compute capability and local width, failures included:
# the JIT layer's own cache remembers successes only, so without this an
# unavailable compiler would re-run -- and re-fail -- the same build once per
# expert layer and turn every startup into repeated nvcc probes.
_NANO_GEMV_BUILDS: dict[Tuple[Tuple[int, int], int], bool] = {}


def _nano_gemv_build(
    capability: Tuple[int, int], inter: int = _NANO_GEMV_GEOMETRY[2]
) -> bool:
    """Build once for this worker/target/local width and remember the outcome.

    A build failure is warned about once and degrades to the grouped kernels;
    it is never retried per layer, and nothing is caught around the kernels
    themselves -- only around the build, so a real execution error still
    propagates.
    """
    if inter not in _NANO_GEMV_LOCAL_INTERMEDIATES:
        return False
    key = (capability, inter)
    decided = _NANO_GEMV_BUILDS.get(key)
    if decided is not None:
        return decided
    try:
        from sglang.kernels.ops.gemm.mistral5_nano_mxfp4_gemv import prepare

        # Name the local width for both geometries so neither the JIT nor this
        # failure cache can reuse a TP1 module for TP2 (or vice versa).
        prepare(inter)
    except Exception as err:  # no toolkit/tvm-ffi on a CUDA host: keep Triton
        logger.warning(
            "Mistral 5 Nano MXFP4 decode fast path disabled for SM%d%d local "
            "intermediate %d (the grouped Triton kernels remain): %s",
            capability[0],
            capability[1],
            inter,
            err,
        )
        _NANO_GEMV_BUILDS[key] = False
        return False
    _NANO_GEMV_BUILDS[key] = True
    return True


def _nano_gemv_supported(layer: torch.nn.Module) -> bool:
    """Resolve the fast path once per layer, while its weights are prepared --
    never during registry discovery (a QFN boot imports neither this module's
    JIT wrapper nor nvcc plumbing), never per token, and never on a
    CPU-resident layer.

    Building the extension here rather than on the first decode is deliberate:
    the first capture of a decode graph must not be the thing that asks for a
    compile, and ``_nano_gemv_build`` makes that one attempt per worker,
    target and local width rather than one per expert layer.
    """
    layer._mistral5_nano_gemv_inter = None
    if not _cuda_available() or not layer.w13_weight.is_cuda:
        return False
    capability = torch.cuda.get_device_capability(layer.w13_weight.device)
    shapes, dtypes, contiguous, aligned = _nano_gemv_bank_facts(layer)
    inter = _nano_gemv_topology_intermediate(layer)
    if inter is None or not nano_gemv_banks_ok(
        capability, shapes, dtypes, contiguous, aligned, inter=inter
    ):
        return False
    if not _nano_gemv_build(capability, inter):
        return False
    layer._mistral5_nano_gemv_inter = inter
    return True


def _nano_gemv_decode(
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_value: float,
    routed_scaling_factor: float,
) -> Optional[torch.Tensor]:
    """The fast path, or ``None`` when this call must take the grouped kernels
    (batch/top-k/dtype/layout miss, an unproven mode on wide rows, or a layer
    prepared without the flag). The three wide-row proofs are read separately;
    no mode is inferred from another."""
    if not getattr(layer, "_mistral5_nano_gemv", False):
        return None
    inter = getattr(layer, "_mistral5_nano_gemv_inter", None)
    if inter not in _NANO_GEMV_LOCAL_INTERMEDIATES:
        return None
    verify = _NANO_GEMV_VERIFY.get()
    if not nano_gemv_call_ok(
        x.shape[0],
        topk_ids.shape[1],
        (x.dtype, topk_ids.dtype, topk_weights.dtype),
        x.is_contiguous() and topk_ids.is_contiguous() and topk_weights.is_contiguous(),
        x.data_ptr() % _NANO_GEMV_ALIGN == 0,
        _NANO_GEMV_DECODE.get(),
        verify,
        draft_extend=_NANO_GEMV_DRAFT_EXTEND.get(),
    ):
        return None
    from sglang.kernels.ops.gemm.mistral5_nano_mxfp4_gemv import nano_mxfp4_moe_gemv

    args = (
        x,
        layer.w13_weight.data,
        layer.w13_weight_scale.data,
        layer.w2_weight.data,
        layer.w2_weight_scale.data,
        topk_ids,
        topk_weights,
        clamp_value,
        routed_scaling_factor,
    )
    # W1 and W2 share one expert map. Below 24 physical rows, group only
    # the measured W4 verify shapes. Graph capture includes any padding.
    rows = x.shape[0]
    if verify and (rows >= 24 or rows in (4, 8, 12, 16, 20)):
        out = nano_mxfp4_moe_gemv(*args, inter=inter, group_w2=True, group_w1=True)
        route = "Nano GEMV grouped W1/W2"
    else:
        out = nano_mxfp4_moe_gemv(*args, inter=inter)
        route = "Nano GEMV plain"
    if out is not None and x.is_cuda:
        _log_m5_dispatch(route, x.shape[0])
    return out


# ---------------------------------------------------------------------------
# Opt-in MXFP8-activation expert prefill (temporary SM120 Nano experiment)
#
# The grouped Triton kernels stay the control. This route exists only because
# the operator named it at launch, so the selector is one launch-time request
# plus the two halves of the decision, each evaluated exactly once: the device
# and resident-bank half while the weights are prepared (the same place the
# decode fast path decides), the mode and dtype half per call, from facts the
# call already carries. Nothing here parses a string, asks the device or
# synchronizes inside a forward.
# ---------------------------------------------------------------------------

# The launcher's expert-prefill override channel: ``pennyroyal_moe_prefill``
# inside ``json_model_override_args``, the existing "a dictionary in JSON string
# format used to override default model configurations" launch field (the LeChonk
# recipe already carries ``language_model_only`` and ``pennyroyal_dsa_indexer``
# there). The bag is read off the resolved launch record alone -- not off
# ``hf_config``, which the same bag is applied to, and not through
# ``get_model_config()``, because a quantization config is built *by* that
# construction.
_M5_MOE_PREFILL_JSON = "json_model_override_args"
_M5_MOE_PREFILL_FIELD = "pennyroyal_moe_prefill"
_M5_MOE_PREFILL_TRITON = "triton"
_M5_MOE_PREFILL_MXFP8 = "mxfp8"
_M5_MOE_PREFILL_CHOICES = (_M5_MOE_PREFILL_TRITON, _M5_MOE_PREFILL_MXFP8)
_MXFP8_PREFILL_MODULE = "sglang.srt.layers.quantization.mistral5_mxfp8_prefill"


def parse_moe_prefill_override(raw: Any) -> str:
    """The expert-prefill request inside the launch record's model-override bag.

    The only place that value is parsed, called once per method rather than once
    per token. Of the bag -- a JSON string on the record, or the object a bag
    override carries, the same rule ``modelexpress_transport_of`` uses -- only
    ``pennyroyal_moe_prefill`` is read, and only the two exact values are
    honoured: a bag without the key (or a null value, which is how this config
    layer spells "not supplied") is the grouped control, and anything else the
    operator put there raises rather than silently becoming the control on a
    knob they named on purpose.
    """
    if raw is None:
        return _M5_MOE_PREFILL_TRITON
    if isinstance(raw, str):
        try:
            bag = json.loads(raw)
        except ValueError as err:
            raise ValueError(
                f"{_M5_MOE_PREFILL_JSON}={raw!r} is not a JSON object ({err}), so "
                f"the {_M5_MOE_PREFILL_FIELD} request cannot be read."
            ) from err
    else:
        bag = raw
    if not isinstance(bag, dict):
        raise ValueError(
            f"{_M5_MOE_PREFILL_JSON}={raw!r} is not a JSON object, so the "
            f"{_M5_MOE_PREFILL_FIELD} request cannot be read."
        )
    value = bag.get(_M5_MOE_PREFILL_FIELD)
    if value is None:
        return _M5_MOE_PREFILL_TRITON
    if value in _M5_MOE_PREFILL_CHOICES:
        return value
    raise ValueError(
        f"{_M5_MOE_PREFILL_JSON}[{_M5_MOE_PREFILL_FIELD}]={value!r} is not "
        f"supported; the only values are {_M5_MOE_PREFILL_TRITON!r} (the grouped "
        f"BF16 control) and {_M5_MOE_PREFILL_MXFP8!r} (the SM120 Nano "
        "expert-prefill experiment)."
    )


def mxfp8_prefill_request() -> str:
    """What this process was launched with for expert prefill.

    ``resolution_result`` is the sanctioned read of a resolved launch field: it
    answers with a declaration when a resolver declared one and with what the
    caller supplied otherwise. A record that was never published (a tool that
    builds the model without a server config) is the control.
    """
    from sglang.srt.arg_groups.overrides import resolution_result

    try:
        server_args = get_server_args()
    except ValueError:  # "Global server args is not set yet!"
        return _M5_MOE_PREFILL_TRITON
    return parse_moe_prefill_override(
        resolution_result(server_args, _M5_MOE_PREFILL_JSON, "{}")
    )


def mxfp8_prefill_call_ok(
    top_k: int, dtypes: Tuple[torch.dtype, ...], extend: bool
) -> bool:
    """Pure per-call half of the route: a positively identified ordinary
    EXTEND -- the same proof :func:`nano_gemv_decode_step` records for the
    BF16 grouped dot, so MIXED chunks, TARGET_VERIFY, DRAFT_EXTEND_V2,
    SPLIT_PREFILL, IDLE, decode and an unscoped call all miss it -- Nano's
    top-10, and the BF16 activation / I32 route ids / FP32 route weights the
    kernel is written for. No device call, no host sync.
    """
    if not extend or top_k != _NANO_GEMV_GEOMETRY[3]:
        return False
    return dtypes == (torch.bfloat16, torch.int32, torch.float32)


def _mxfp8_expert_prefill() -> Callable[..., torch.Tensor]:
    """Import the experiment kernel, the only place that module is reached."""
    try:
        from sglang.srt.layers.quantization.mistral5_mxfp8_prefill import (
            mxfp8_expert_prefill,
        )
    except ImportError as err:
        raise ImportError(
            f"{_M5_MOE_PREFILL_FIELD}={_M5_MOE_PREFILL_MXFP8} needs the Mistral 5 "
            f"MXFP8 expert-prefill kernel, which is not importable as "
            f"{_MXFP8_PREFILL_MODULE}.mxfp8_expert_prefill "
            f"(the grouped control is {_M5_MOE_PREFILL_TRITON}): {err}"
        ) from err
    return mxfp8_expert_prefill


def _mxfp8_prefill_supported(layer: torch.nn.Module) -> Callable[..., torch.Tensor]:
    """Resolve the opted-in kernel for this layer, or refuse the request.

    The resident-bank half is the decode path's own :func:`nano_gemv_banks_ok`:
    SM120 plus Nano's exact non-gated bank shapes (512 experts, 768 latent,
    local intermediate 4096 at TP1 or 2048 at TP2) confines the route to the
    matching Nano topology. A gated w13 pair, another expert count, a wrong
    local width or another card all miss it, so no second shape table is needed.

    A request this layer cannot serve raises instead of quietly taking the
    control: an experiment that never ran must not report numbers as if it
    had, and weight preparation is where a missing kernel patch or an
    unsupported target is still cheap to say no to.
    """
    refused = (
        f"{_M5_MOE_PREFILL_FIELD}={_M5_MOE_PREFILL_MXFP8} "
        f"(grouped control: {_M5_MOE_PREFILL_TRITON})"
    )
    layer._mistral5_mxfp8_prefill_inter = None
    if not _cuda_available() or not layer.w13_weight.is_cuda:
        raise ValueError(
            f"{refused} runs on CUDA only; this layer is CPU-resident, where "
            "the torch reference stays in charge."
        )
    capability = torch.cuda.get_device_capability(layer.w13_weight.device)
    shapes, dtypes, contiguous, aligned = _nano_gemv_bank_facts(layer)
    inter = _nano_gemv_topology_intermediate(layer)
    if inter is None or not nano_gemv_banks_ok(
        capability, shapes, dtypes, contiguous, aligned, inter=inter
    ):
        raise ValueError(
            f"{refused} needs SM120 with Nano's exact packed banks (non-gated "
            f"uint8 + UE8M0 block-32 at experts/latent=512/768 and local "
            f"intermediate in {_NANO_GEMV_LOCAL_INTERMEDIATES}, contiguous and "
            f"{_NANO_GEMV_ALIGN}B aligned); this layer is "
            f"SM{capability[0]}{capability[1]} with w13 {tuple(shapes[0])}. "
            "Grouped Triton covers every other shape."
        )
    kernel = _mxfp8_expert_prefill()
    layer._mistral5_mxfp8_prefill_inter = inter
    return kernel


class Mistral5Mxfp4MoEMethod(FusedMoEMethodBase):
    """Packed-MXFP4 non-gated experts for Mistral 5 (Nano & Flash).

    Keeps the native checkpoint residency (E2M1 nibbles + UE8M0 block-32
    scales, row-major dense layout) for the whole bank; only per-K-tile
    dequantization happens inside the grouped GEMMs, so the 512-expert bank
    never expands (the BF16 expansion would be 4x the packed bytes and does
    not fit a 96 GB SM120 card). The Triton grouped kernels implement the
    checkpoint's exact activation — FP32 accumulator, tanh soft clamp (16),
    BF16 round, squared ReLU — for full prefill and small decode batches
    (M=24,28) alike; unlike 05yuki's narrow M<=8 port, this implementation
    has no batch-size ceiling, and the torch fallback (identical formulas,
    per-active-expert bounded dequant) runs anywhere, including CPU.

    Backend scope: on SM120 only ``--moe-runner-backend triton`` (the
    bundled kernels) is wired. ``deep_gemm`` (SM100 MXF8F6F4 UMMA),
    ``flashinfer_cutedsl``/``flashinfer_mxfp4`` (SM100 trtllm-gen; the
    SM120 cutlass path is GPT-OSS swiglu-shaped) and ``marlin`` (plain
    ``square(relu(x))`` epilogue, no tanh clamp) are not implemented for
    this model; ``triton_kernels`` expands the bank to BF16 at load.

    On top of that, an SM120 TP1/TP2 Nano gets a packed fast path on the resident
    banks with the adapted Strata kernels in
    ``kernels/ops/gemm/mistral5_nano_mxfp4_gemv.py``. Weight preparation checks
    the device and expert banks once. At runtime, one or two physical rows
    remain eligible in any mode. For 3 to 128 rows, including padding, the
    caller must prove decode, target verification or the built-in MTP layer's
    DRAFT_EXTEND_V2 step. Other calls keep the grouped Triton kernels.

    A third, opt-in route serves the SM120 Nano expert-prefill experiment:
    ``pennyroyal_moe_prefill: "mxfp8"`` inside ``json_model_override_args``
    hands a proven ordinary EXTEND at either supported local geometry to the
    MXFP8-activation kernel of ``mistral5_mxfp8_prefill`` (a separate patch).
    The request is read once, at method construction, from the launch record;
    unset, the grouped kernels above are the control on every shape and that
    module is never imported.
    """

    def __init__(self, quant_config: Mistral5QuantConfig, prefix: str = ""):
        self.quant_config = quant_config
        self.prefix = prefix
        self.moe_runner_config = None
        self.runner = None
        self.topk_indices_dtype = None
        # One launch-time read, before any weight exists, so a value the
        # selector cannot honour fails at model construction.
        self.moe_prefill = mxfp8_prefill_request()

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config) -> None:
        self.moe_runner_config = moe_runner_config
        # The Mistral 5 grouped kernels are self-contained; the generic
        # MoeRunner fused-op dispatch (plain SwiGLU epilogues) is bypassed.
        self.runner = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        if with_bias:
            raise NotImplementedError(
                "Mistral 5 packed MXFP4 experts do not support bias"
            )
        if hidden_size % MXFP4_BLOCK_K != 0 or (
            intermediate_size_per_partition % MXFP4_BLOCK_K != 0
        ):
            raise ValueError(
                "Mistral 5 MXFP4 experts require block-32-aligned hidden "
                f"({hidden_size}) and intermediate "
                f"({intermediate_size_per_partition}) sizes."
            )
        if not getattr(layer.moe_runner_config, "is_gated", False):
            # Non-gated clamped squared ReLU: one matrix per expert.
            w13_rows = intermediate_size_per_partition
        else:
            w13_rows = 2 * intermediate_size_per_partition
        weight_dtype = torch.uint8
        w13_weight = torch.nn.Parameter(
            torch.zeros(num_experts, w13_rows, hidden_size // 2, dtype=weight_dtype),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w13_weight_scale = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                w13_rows,
                hidden_size // MXFP4_BLOCK_K,
                dtype=weight_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        w13_weight_scale.quant_method = "block"

        w2_weight = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // 2,
                dtype=weight_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w2_weight_scale = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // MXFP4_BLOCK_K,
                dtype=weight_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)
        w2_weight_scale.quant_method = "block"

    def process_weights_after_loading(self, layer: Module) -> None:
        # Native packed residency: nothing to swizzle or expand, and the
        # checkpoint dtypes are the resident dtypes, so hot reload through
        # the original uint8 loaders stays semantically correct here (only
        # the paired dense linears refuse updates).
        # SM120: the one and only place the decode fast path asks about the
        # device or reaches nvcc (the copy_ based reload cannot change a shape,
        # a stride or an alignment, so this decision cannot go stale).
        nanogemv = _nano_gemv_supported(layer)
        prefill_requested = self.moe_prefill == _M5_MOE_PREFILL_MXFP8
        prefill = _mxfp8_prefill_supported(layer) if prefill_requested else False
        layer._mistral5_nano_gemv = nanogemv
        layer._mistral5_mxfp8_prefill = prefill

        device = layer.w13_weight.device
        prefill_enabled = prefill is not False
        preparation = (
            device,
            layer.w13_weight.is_cuda,
            nanogemv,
            prefill_requested,
            prefill_enabled,
        )
        if preparation not in _M5_PREPARATION_LOGGED:
            _M5_PREPARATION_LOGGED.add(preparation)
            if prefill_requested:
                prefill_status = (
                    "requested and selected"
                    if prefill_enabled
                    else "requested but unavailable"
                )
            else:
                prefill_status = "not requested"
            logger.info(
                "Mistral 5 MXFP4 preparation on %s: Nano GEMV %s; "
                "MXFP8 prefill %s; %s",
                device,
                "available" if nanogemv else "unavailable",
                prefill_status,
                (
                    "grouped Triton control"
                    if layer.w13_weight.is_cuda
                    else "CPU reference"
                ),
            )
        return None

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output,
    ):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        assert TopKOutputChecker.format_is_standard(topk_output)
        topk_weights, topk_ids, _ = topk_output
        config = layer.moe_runner_config
        clamp_value = config.gemm1_clamp_limit
        if clamp_value is None or not (math.isfinite(clamp_value) and clamp_value > 0):
            raise ValueError(
                "Mistral 5 experts require a positive activation_clamp_value"
            )
        # The router weights are already renormalized; the routed scaling
        # factor is applied exactly once here (TopK was configured with
        # should_fuse_routed_scaling_factor_in_topk == False).
        scaling = (
            float(config.routed_scaling_factor)
            if config.routed_scaling_factor is not None
            else 1.0
        )
        if x.is_cuda:
            xc = x.contiguous()
            out = _nano_gemv_decode(
                layer,
                xc,
                topk_ids,
                topk_weights,
                float(clamp_value),
                scaling,
            )
            if out is None:
                # The packed decode kernels keep precedence on the small
                # shapes they are proven for; only the grouped prefill they
                # leave behind can be opted into the MXFP8 route.
                kernel = getattr(layer, "_mistral5_mxfp8_prefill", False)
                if kernel and mxfp8_prefill_call_ok(
                    topk_ids.shape[1],
                    (xc.dtype, topk_ids.dtype, topk_weights.dtype),
                    _M5_GROUPED_EXTEND.get(),
                ):
                    out = kernel(
                        layer,
                        xc,
                        topk_ids,
                        topk_weights,
                        float(clamp_value),
                        scaling,
                    )
                    if out is not None:
                        _log_m5_dispatch("MXFP8 expert prefill", xc.shape[0])
                else:
                    out = _m5_grouped_moe_forward(
                        layer,
                        xc,
                        topk_ids,
                        topk_weights,
                        float(clamp_value),
                        scaling,
                    )
                    if out is not None:
                        _log_m5_dispatch("grouped Triton", xc.shape[0])
        else:
            out = mxfp4_moe_reference(
                x,
                layer.w13_weight,
                layer.w13_weight_scale,
                layer.w2_weight,
                layer.w2_weight_scale,
                topk_ids,
                topk_weights,
                float(clamp_value),
                scaling,
            )
        return StandardCombineInput(hidden_states=out)


class Mistral5QuantConfig(Mxfp4Config):
    """Mixed quantization config for Mistral 5 Nano (MXFP8/BF16 + MXFP4 MoE)
    and Flash (BF16 + MXFP4 MoE)."""

    def __init__(
        self,
        *,
        has_mxfp8_linears: bool = False,
        pack_mxfp4_routed_experts: bool = True,
        activation_scheme: str = "dynamic",
        weight_block_size: Optional[list[int]] = None,
        quantize_attn_projections: bool = True,
        quantize_indexer_q_projection: bool = True,
        use_mxfp8_linears: Optional[bool] = None,
    ):
        super().__init__(is_checkpoint_mxfp4_serialized=True)
        self.has_mxfp8_linears = bool(has_mxfp8_linears)
        self.pack_mxfp4_routed_experts = bool(pack_mxfp4_routed_experts)
        self.activation_scheme = activation_scheme
        self.weight_block_size = weight_block_size or [1, MXFP8_BLOCK_K]
        self.quantize_attn_projections = bool(quantize_attn_projections)
        self.quantize_indexer_q_projection = bool(quantize_indexer_q_projection)
        if use_mxfp8_linears is None:
            self.use_mxfp8_linears = self.has_mxfp8_linears
        else:
            self.use_mxfp8_linears = bool(use_mxfp8_linears)
        if self.has_mxfp8_linears and not self.use_mxfp8_linears:
            # Paired checkpoints cannot half-load: the unquantized method has
            # no weight_scale_inv parameter, so the D loader raises on the
            # first *.qscale_weight tensor. Genuinely unpaired checkpoints
            # (Flash) must set has_mxfp8_linears=False instead.
            raise ValueError(
                "Mistral 5 Nano pairs BF16 weights with F32 power-of-2 "
                "qscale_weight tensors; use_mxfp8_linears=False would load "
                "them without a destination (no BF16 dense fallback is "
                "implemented for paired scales)."
            )

        self._mxfp8_fp8_config: Optional[Fp8Config] = (
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme=self.activation_scheme,
                weight_block_size=self.weight_block_size,
                use_mxfp8=True,
            )
            if self.use_mxfp8_linears
            else None
        )

    @classmethod
    def get_name(cls) -> str:
        return "mistral5_mxfp4"

    def get_min_capability(self) -> int:
        return 100 if self.use_mxfp8_linears else 80

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Mistral5QuantConfig:
        return cls(
            has_mxfp8_linears=bool(config.get("has_mxfp8_linears", False)),
            pack_mxfp4_routed_experts=bool(
                config.get("pack_mxfp4_routed_experts", True)
            ),
            activation_scheme=config.get("activation_scheme", "dynamic"),
            weight_block_size=config.get("weight_block_size"),
            quantize_attn_projections=bool(
                config.get("quantize_attn_projections", True)
            ),
            quantize_indexer_q_projection=bool(
                config.get("quantize_indexer_q_projection", True)
            ),
        )

    def is_mxfp8_linear_prefix(self, prefix: str) -> bool:
        """True iff *prefix* is one of Nano's paired ``.qscale_weight`` linears
        and MXFP8 dense execution is active."""
        if not self.use_mxfp8_linears or not prefix:
            return False
        if any(frag in prefix for frag in _NEVER_MXFP8_FRAGMENTS):
            return False
        if prefix.endswith(_ALWAYS_MXFP8_SUFFIXES):
            return True
        if self.quantize_attn_projections and prefix.endswith(_ATTN_MXFP8_SUFFIXES):
            return True
        if self.quantize_indexer_q_projection and prefix.endswith(
            _INDEXER_Q_MXFP8_SUFFIXES
        ):
            return True
        return False

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, FusedMoE):
            if not self.pack_mxfp4_routed_experts:
                raise ValueError(
                    "Mistral 5 requires packed MXFP4 routed experts "
                    "(pack_mxfp4_routed_experts=False is unsupported)"
                )
            return Mistral5Mxfp4MoEMethod(self, prefix=prefix)
        if isinstance(layer, LinearBase):
            if self.ignored_layers and is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedLinearMethod()
            if self.is_mxfp8_linear_prefix(prefix):
                assert self._mxfp8_fp8_config is not None
                return Mistral5Mxfp8LinearMethod(self._mxfp8_fp8_config)
            return UnquantizedLinearMethod()
        return None
