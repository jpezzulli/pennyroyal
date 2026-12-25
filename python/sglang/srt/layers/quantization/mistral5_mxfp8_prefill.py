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
"""Native MXFP8 routed expert prefill for Mistral 5 Nano on SM120 (TP1/TP2).

The two projections use block-scaled E4M3 activations and the checkpoint's
packed E2M1 weights, with UE8M0 scales per 32 elements. The input packer is
shared with the dense linears. The first projection applies the clamped
squared ReLU with the model's BF16 rounding points before computing the
intermediate scales and packing the second projection's inputs.

The aligner groups token and slot pairs by expert. Its padding sentinel equals
the number of real pairs. Invalid routes use the reserved expert bucket and
contribute zero. Three launches on one stream order the two projections and
the final reduction. Each intermediate tile has one writer. Routing weights
and the routed scaling factor are applied once, before the ordered FP32 sum
and final BF16 conversion.

The model selector in ``mistral5_quant`` keeps the grouped Triton path as the
default. The CUDA header credits the upstream b12x primitives and describes
the adaptations to Nano's resident weight layout.
"""

from __future__ import annotations

import logging
import math
import os
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.srt.layers.quantization.mistral5_quant import (
    _NANO_GEMV_LOCAL_INTERMEDIATES,
    MXFP8_BLOCK_K,
    _m5_align_block_size,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# Nano's routed geometry. TP1 retains the global 4096 intermediate; TP2 uses
# the actual 2048-wide local banks. Exact shapes keep gated banks and other
# expert/latent geometries on the grouped Triton control.
PREFILL_EXPERTS = 512
PREFILL_LATENT = 768
PREFILL_INTER = 4096  # default/TP1; preparation selects the local width
PREFILL_LOCAL_INTERMEDIATES = _NANO_GEMV_LOCAL_INTERMEDIATES
PREFILL_TOP_K = 10
PREFILL_CAPABILITY = (12, 0)

# Match the kernel tiling so each warp owns the intended UE8M0 group. One
# CTA is PREFILL_BLOCK_M = 32 sorted pairs by 256 columns: exactly one aligner
# block (so one expert id and one set of weight fragments per CTA), split into two
# 16-row MMA subtiles. One warp is 32 columns == exactly one scale group of the
# FC1 output, which is what lets the epilogue requantize with a 4-lane butterfly
# and no cross-warp reduction. The K group is 128 == four block-scaled MMAs == one
# UE8M0 scale word.
PREFILL_BLOCK_M = 32
PREFILL_WARPS = 8
PREFILL_WARP_N = 32
PREFILL_TILE_N = PREFILL_WARPS * PREFILL_WARP_N
PREFILL_K_GROUP = 128

CUDA_HEADER = "gemm/mistral5_nano_mxfp8_prefill.cuh"
_KERNEL_SOURCE = os.path.normpath(
    os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        ),
        "kernels",
        "jit",
        "csrc",
        "gemm",
        "mistral5_nano_mxfp8_prefill.cuh",
    )
)

# The two projections require the architecture-specific SM120a or SM120f target.
BLOCK_SCALE_MMA_PTX = (
    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32"
    ".row.col.f32.e4m3.e2m1.f32.ue8m0"
)

# ---------------------------------------------------------------------------
# Device gate: pure, so the CPU tests can drive every exclusion
# ---------------------------------------------------------------------------


def mxfp8_expert_prefill_ok(
    capability: Tuple[int, int],
    shapes: Tuple[Tuple[int, ...], ...],
    dtypes: Tuple[torch.dtype, ...],
    contiguous: bool,
    aligned: bool,
    m: int,
    top_k: int,
    activation_dtype: torch.dtype,
    clamp_value: float,
    inter: int = PREFILL_INTER,
) -> bool:
    """Whether a layer/call may take the native W4A8 MX expert prefill path.

    ``shapes``/``dtypes`` are ``(w13, w13_scale, w2, w2_scale)``: the exact
    equality is what proves the resident banks need no requantization, no
    repacking and no layout change, and it also pins the non-gated
    one-matrix-per-expert form, the block-32 scale grid and the 16B alignment the
    vector loads need. ``m`` only has to be launchable -- one CTA per
    (32 sorted pairs, 256 columns) tile, over an aligner capacity that fits the
    grid bound -- because the number of populated tiles is a device-side fact.
    ``inter`` defaults to TP1's 4096; TP2 callers supply the width proven at
    weight preparation.
    """
    if inter not in PREFILL_LOCAL_INTERMEDIATES:
        return False
    e, latent, k = PREFILL_EXPERTS, PREFILL_LATENT, PREFILL_TOP_K
    if capability != PREFILL_CAPABILITY or top_k != k or m < 1:
        return False
    if activation_dtype is not torch.bfloat16 or not contiguous or not aligned:
        return False
    if not (math.isfinite(clamp_value) and clamp_value > 0):
        return False
    if mxfp8_prefill_capacity_bound(m) <= 0:
        return False
    return dtypes == (torch.uint8,) * 4 and shapes == (
        (e, inter, latent // 2),
        (e, inter, latent // MXFP8_BLOCK_K),
        (e, latent, inter // 2),
        (e, latent, inter // MXFP8_BLOCK_K),
    )


def _bank_facts(layer: torch.nn.Module) -> tuple:
    """``(shapes, dtypes, all_contiguous, all_16B_aligned)`` of the four expert
    banks, read without touching their contents and without any device call."""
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
        all(b.data_ptr() % 16 == 0 for b in banks),
    )


def aligner_capacity(m: int) -> int:
    """The aligner capacity for ``m`` rows at this path's block size.

    ``_m5_align_block_size`` reserves ``block_m - 1`` padding slots per bucket
    (the ``E`` real experts plus the reserved invalid-route bucket) and rounds the
    total up to a whole block, so with ``block_m = 32`` the capacity is a function
    of ``m`` alone. One block is one kernel tile, so the aligner's expert-id table
    has exactly ``capacity // 32`` entries and every row of a tile belongs to the
    bucket that table names. Shared by the launcher's grid bound, the scratch
    bound and the CPU tests, which compare it against the real aligner's output.
    """
    pairs = m * PREFILL_TOP_K
    return (
        (pairs + (PREFILL_EXPERTS + 1) * (PREFILL_BLOCK_M - 1) + PREFILL_BLOCK_M - 1)
        // PREFILL_BLOCK_M
        * PREFILL_BLOCK_M
    )


# Kept as a separate name because the gate and the kernel launcher both ask.
mxfp8_prefill_capacity_bound = aligner_capacity


def prefill_scratch_bytes(
    m: int, inter: int = PREFILL_INTER
) -> Tuple[int, int, int, int]:
    """``(sorted_ids, intermediate, partial, output)`` scratch bytes for a call.

    Pure integer math, so the 8192-token memory bound is checkable on CPU without
    allocating it. The intermediate is MXFP8 -- one byte per element plus one
    UE8M0 byte per 32 -- which is what keeps this path's prefill scratch smaller
    than the BF16 intermediate the grouped control materializes; ``part`` is the
    FP32 per-slot partial buffer the combine reduces in order. ``inter`` is the
    actual local reduction width (4096 at TP1, 2048 at TP2).
    """
    if inter not in PREFILL_LOCAL_INTERMEDIATES:
        raise ValueError(f"Unsupported Nano prefill local width: {inter}")
    pairs = m * PREFILL_TOP_K
    return (
        aligner_capacity(m) * 4,
        pairs * (inter + inter // MXFP8_BLOCK_K),
        pairs * PREFILL_LATENT * 4,
        m * PREFILL_LATENT * 2,
    )


# ---------------------------------------------------------------------------
# JIT modules: one success/failure entry per local width, never a TP1 singleton
# ---------------------------------------------------------------------------

_MODULES: dict[int, Module] = {}
_BUILD_FAILED: set[int] = set()


def _load_jit_module(inter: int = PREFILL_INTER) -> Module:
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    if inter not in PREFILL_LOCAL_INTERMEDIATES:
        raise ValueError(f"Unsupported Nano prefill local width: {inter}")
    args = make_cpp_args(PREFILL_EXPERTS, PREFILL_LATENT, inter, PREFILL_TOP_K)
    return load_jit(
        "mistral5_nano_mxfp8_prefill",
        *args,
        cuda_files=[CUDA_HEADER],
        cuda_wrappers=[("run", f"sglang::Mxfp8ExpertPrefillKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def _jit_module(inter: int = PREFILL_INTER) -> Optional[Module]:
    """Compile-or-reuse one local-width extension and remember its outcome.

    A build failure (no toolkit, no tvm-ffi, an nvcc too old for the block-scaled
    instruction) is warned about once per width and disables only that geometry,
    so an unavailable compiler costs one attempt per width rather than one per
    expert layer.
    Nothing is caught around the kernels themselves: a real execution error still
    propagates.
    """
    if inter not in PREFILL_LOCAL_INTERMEDIATES:
        raise ValueError(f"Unsupported Nano prefill local width: {inter}")
    if inter in _BUILD_FAILED:
        return None
    if inter in _MODULES:
        return _MODULES[inter]
    try:
        _MODULES[inter] = _load_jit_module(inter)
    except Exception as err:  # no toolkit / no tvm-ffi on this host
        _BUILD_FAILED.add(inter)
        logger.warning(
            "Mistral 5 Nano MXFP8 expert prefill disabled for local intermediate "
            "%d (the grouped Triton kernels remain): %s",
            inter,
            err,
        )
    return _MODULES.get(inter)


def prepare(inter: int = PREFILL_INTER) -> None:
    """Build one local-width extension eagerly, or raise."""
    if _jit_module(inter) is None:
        raise RuntimeError(
            f"Mistral 5 Nano MXFP8 expert prefill kernel for local intermediate "
            f"{inter} could not be built; see the warning"
        )


# ---------------------------------------------------------------------------
# Input MXFP8 packer: the shipped Triton kernel, so the activation layout and the
# UE8M0 rounding rule are the ones the paired dense linears already use.
# ---------------------------------------------------------------------------


def quantize_mxfp8_acts(x_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``[M, K]`` BF16 -> ``(q e4m3 [M, K], scale UE8M0 uint8 [M, K//32])``.

    Row-major scales, no b12x swizzle: the grouped kernels read the scale bank as
    aligned 32-bit words, which is exactly this layout. Contiguous first, then
    allocate -- an ``empty_like`` of a transposed activation would inherit the
    (1, M) stride and the packer's row-major K-contiguous addressing would
    overlap writes.
    """
    import triton

    from sglang.srt.layers.quantization import mistral5_moe_kernels as mk

    x_2d = x_2d.contiguous()
    m, k = x_2d.shape
    groups = k // MXFP8_BLOCK_K
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x_2d.device)
    sf = torch.empty((m, groups), dtype=torch.uint8, device=x_2d.device)
    bg = min(16, triton.next_power_of_2(groups))
    mk._m5_act_quant_kernel[(m, triton.cdiv(groups, bg))](
        x_2d,
        q,
        sf,
        m,
        K=k,
        GROUPS=groups,
        stride_xm=x_2d.stride(0),
        stride_qm=q.stride(0),
        BG=bg,
        num_warps=4,
    )
    return q, sf


# ---------------------------------------------------------------------------
# The entry point
# ---------------------------------------------------------------------------


def mxfp8_expert_prefill(
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_value: float,
    routed_scaling_factor: float,
) -> torch.Tensor:
    """Native W4A8 MX routed-expert prefill: BF16 ``[M, 768]`` in, BF16
    ``[M, 768]`` out, with the routed scaling factor applied exactly once.

    ``layer`` is a resident Mistral 5 expert layer (``w13_weight``,
    ``w13_weight_scale``, ``w2_weight``, ``w2_weight_scale``), used exactly as it
    stands; ``topk_ids`` is ``I32 [M, 10]`` and ``topk_weights`` ``FP32 [M, 10]``,
    both read on the device. Routes outside ``[0, 512)`` (EP/DP padding uses
    ``-1``) contribute exactly zero and never address a bank. No host sync and no
    host-side plan: the grid bound is computed from shapes alone and the padded
    pair count stays on the device, so the whole sequence is CUDA-graph capturable
    and replay-safe with changed ids over reused buffers.

    Raises rather than substituting another implementation -- if this path is not
    available, the caller has to decide what to do instead.
    """
    if x.dtype is not torch.bfloat16 or not x.is_cuda:
        raise ValueError(
            "Mistral 5 MXFP8 expert prefill needs CUDA BF16 activations, got "
            f"{x.dtype} on {x.device}"
        )
    if x.shape[-1] != PREFILL_LATENT:
        raise ValueError(
            f"Mistral 5 MXFP8 expert prefill is latent {PREFILL_LATENT} only, got {tuple(x.shape)}"
        )
    x_2d = x.reshape(-1, PREFILL_LATENT)
    m = x_2d.shape[0]
    if topk_ids.shape != (m, PREFILL_TOP_K) or topk_weights.shape != (m, PREFILL_TOP_K):
        raise ValueError(
            f"Mistral 5 MXFP8 expert prefill needs top-k {PREFILL_TOP_K} over {m} rows, got "
            f"{tuple(topk_ids.shape)}/{tuple(topk_weights.shape)}"
        )
    capability = torch.cuda.get_device_capability(x.device)
    shapes, dtypes, contiguous, aligned = _bank_facts(layer)
    inter = getattr(layer, "_mistral5_mxfp8_prefill_inter", None)
    if inter is None or not mxfp8_expert_prefill_ok(
        capability,
        shapes,
        dtypes,
        contiguous,
        aligned,
        m,
        topk_ids.shape[1],
        x.dtype,
        float(clamp_value),
        inter=inter,
    ):
        raise ValueError(
            "Mistral 5 MXFP8 expert prefill does not support this layer/call: "
            f"SM{capability[0]}{capability[1]}, banks {shapes} {dtypes}, "
            f"M={m}, top_k={topk_ids.shape[1]}, clamp_value={clamp_value} "
            "(the grouped Triton path is the control for everything else)"
        )

    # No dtype narrowing: the aligner reads the ids on the device as int32 or
    # int64, and narrowing an int64 route id first can wrap one that must count as
    # invalid into a legal expert (2**32 becomes 0).
    wts = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
    xq, xs = quantize_mxfp8_acts(x_2d)

    # One aligner block per kernel tile, so the whole CTA shares an expert id; the
    # reserved invalid-route bucket and the padding slots (pair id == M * top_k)
    # are what the kernels mask on. The capacity is a function of the shapes only,
    # which is what keeps the grid bound free of a device read.
    sorted_ids, expert_ids, num_post = _m5_align_block_size(
        topk_ids, PREFILL_BLOCK_M, PREFILL_EXPERTS
    )
    if sorted_ids.numel() != aligner_capacity(m):
        raise ValueError(
            "Mistral 5 MXFP8 expert prefill: aligner capacity "
            f"{sorted_ids.numel()} != the bound the kernel was compiled for "
            f"({aligner_capacity(m)})"
        )

    pairs = m * PREFILL_TOP_K
    inter_q = torch.empty((pairs, inter), dtype=torch.uint8, device=x.device)
    inter_sf = torch.empty(
        (pairs, inter // MXFP8_BLOCK_K), dtype=torch.uint8, device=x.device
    )
    part = torch.empty((pairs, PREFILL_LATENT), dtype=torch.float32, device=x.device)
    out = torch.empty((m, PREFILL_LATENT), dtype=torch.bfloat16, device=x.device)

    module = _jit_module(inter)
    if module is None:
        raise RuntimeError(
            "Mistral 5 MXFP8 expert prefill was requested but its SM120 kernel is "
            "unavailable (see the build warning); the caller must use the grouped "
            "Triton path."
        )
    module.run(
        xq.view(torch.uint8),
        xs,
        layer.w13_weight.data,
        layer.w13_weight_scale.data,
        layer.w2_weight.data,
        layer.w2_weight_scale.data,
        wts,
        sorted_ids,
        expert_ids,
        num_post,
        inter_q,
        inter_sf,
        part,
        out,
        float(clamp_value),
        float(routed_scaling_factor),
    )
    return out
