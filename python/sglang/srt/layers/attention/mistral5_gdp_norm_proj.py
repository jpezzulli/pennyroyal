# Adapted, with attribution, from two in-repo ground truths (both Apache-2.0):
#   * the gated RMSNorm math, gate-first order and fp32->bf16 rounding point of
#     ``sglang/kernels/ops/attention/fla/layernorm_gated.py`` (adapted from
#     fla-org/flash-linear-attention, (c) 2024 Tri Dao), which is exactly what
#     ``Mistral5GDPMixer.norm`` runs (``RMSNorm(group_size=64,
#     norm_before_gate=False, activation="swish")``); and
#   * the skinny bf16 GEMV half of the fused-norm prologue of
#     ``sglang/srt/layers/quantization/w8a16_gemv.py`` (donor
#     aiueo52/sglang-rtxpro6000 @5105985116eb, whose split-K parts trace to
#     aiueo52/flash-next-rtxpro6000 @524af49; see that file's header).
# This kernel takes neither the Qwen fused-norm order (that one is
# ``norm-then-gate`` with a head-shared norm weight) nor the donor's split-K
# machinery: the GDP mixer gates first and the Nano norm weight is one distinct
# value per channel.
"""LeChonk fused gated RMSNorm + GDP out_proj for Mistral 5 Nano (SM120, TP1).

One Triton launch of ``y = bf16(gated_rmsnorm(core, z)) @ W.T``, following the
operation order and rounding points of what :class:`Mistral5GDPMixer` does
today when :meth:`Mistral5GDPMixer._forward_projected` runs ``self.norm(core,
z)`` immediately followed by ``bf16_gemv(core, out_proj.weight)``:

  1. FP32 from BF16 inputs: ``u = core * (z * sigmoid(z))`` (silu/swish gate
     applied BEFORE the norm, the mixer's ``norm_before_gate=False``),
  2. grouped RMS over 64-channel groups -- 24 of them at the Nano TP1 geometry
     -- ``(u * rsqrt(mean(u*u) + eps)) * norm_weight`` with one distinct weight
     per channel (the norm weight may be BF16 or FP32 and is widened to FP32
     here, as the standalone kernel does),
  3. the normalized value rounded to BF16 (RTNE, the norm kernel's store), then
     multiplied against the resident BF16 [3072, 1536] projection weight
     (``tl.dot`` over bf16 operands: exact products, FP32 accumulation), and
  4. the FP32 accumulator rounded to BF16 on store. No bias and no algebraic
     folding: nothing is scaled into the weight, no partial crosses a group
     boundary, and the normalized A operand is rounded to BF16 before, not
     inside, the GEMM. The FP32 tl.sum/tl.dot reduction trees here are not the
     standalone norm kernel's or the split-K GEMV's, so FP32 associativity can
     change the result at any ulp; numerical parity against that pair is
     pending SM120 validation, not claimed here.

Purpose: a future direct parity/timing replacement for the norm launch +
``bf16_gemv`` pair on an eligible step. A caller reaching for this MUST apply
the same eligibility screen as ``mistral5_gdp_backend._gdp_gemv_supported``
(positively identified Nano config, exact TP1 physical shapes, ordinary decode
or target verify only, 1..16 physical rows incl. CUDA-graph padding) plus the
layout screen in :func:`try_gdp_norm_proj` below; this module intentionally
imports nothing from the model/backend so it stays independently callable and
importable on a CPU-only box. Nothing here is registered or called yet.

Inputs (physical rows 1..16, all dense ``torch.strided``, all on one CUDA
SM120 device):
  * ``core``: contiguous BF16 ``[M, 1536]`` -- the mixer's
    ``core.reshape(-1, value_dim)``,
  * ``z``: BF16 ``[M, 1536]`` gate with unit inner stride and row stride
    exactly 1536 (contiguous) or 18528 (the ``projected.split(...)[0]`` view at
    the Nano TP1 in_proj local row count) -- other row strides are declined
    rather than widened address math added, and the whitelist keeps every
    int32 element offset (max 15 * 18528 + 1535) far inside range,
  * ``norm_weight``: contiguous ``[1536]`` BF16 or FP32,
  * ``weight``: contiguous resident BF16 ``[3072, 1536]`` (``out_proj.weight``),
  * ``eps``: the config's ``gdp_norm_eps`` as a plain Python float; anything
    else (a tensor included, reading one on the host is exactly the sync this
    wrapper promises not to take) is declined.

Anything else -- a sparse, nested or otherwise non-strided layout, wrong
dtype/shape/stride, a CPU or non-SM120 device, tensors on different devices, M
outside 1..16 -- returns ``None`` *before launch*, with the inputs untouched
(no ``.contiguous()`` anywhere, so no hidden copies); the caller keeps its
original ``self.norm`` + linear/GEMV calls. Inputs are never mutated; the
result is a fresh BF16 ``[M, 3072]`` tensor. There is no global intermediate,
no split-K scratch, no per-device cached state and no data dependent host
sync: the grid depends only on the fixed output width, and the launch is
capturable like the standalone kernels it replaces -- but Triton compiles one
binary per argument specialization (the BF16 vs FP32 norm weight, and the
M==1 vs other row-count classes, are different binaries), so every
specialization that will reach a capture must be warmed up first, as the
graph runner does per shape; capture/replay proof on SM120 is pending.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

# The fixed Nano TP1 out_proj contract (mirrors _GEMV_SHAPES["out_proj"] and
# the mixer's value_dim/head_v_dim; K % GROUP == 0 and N % BLOCK_N == 0 by
# construction, so the kernel needs no k/n masks -- only the M edge).
_K = 1536  # GDP value_dim at TP1 (24 heads x 64)
_N = 3072  # hidden_size
_GROUP = 64  # config.gdp_head_dim: one group per BLOCK_K tile
_MAX_ROWS = 16  # donor GEMV row limit, same as _GEMV_MAX_ROWS
_Z_SPLIT_STRIDE = 18528  # Nano TP1 in_proj local rows, z's split view stride

# One gate/norm recompute per (row, channel) per *output* block: the normalized
# A tile lives in registers only, so every n-block redoes its K slice of the
# gate math (the donor fused-norm prologue makes the same trade). Wider
# BLOCK_N halves that redundancy; 64 keeps 48 CTAs on the skinny step.
# UNMEASURED: pick from a CUPTI sweep of this shape before trusting it.
_BLOCK_N = 64
_NUM_WARPS = 4
_NUM_STAGES = 3


@triton.jit
def _gdp_norm_bf16_proj_kernel(
    x_ptr,  # core   [M, K] bf16, contiguous
    z_ptr,  # gate   [M, K] bf16, stride (stride_zm, 1), stride_zm in (K, 18528)
    nw_ptr,  # norm weight [K] bf16|fp32, contiguous
    w_ptr,  # proj weight [N, K] bf16, contiguous ([N, K]-contig: K is the fast axis)
    y_ptr,  # out    [M, N] bf16, contiguous
    M,
    stride_zm,
    norm_eps,
    K: tl.constexpr,
    N: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,  # == GROUP: the row statistics stay tile-local
    BLOCK_M: tl.constexpr,  # 16; physical rows 1..16, non-powers included by mask
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        # Distinct per-channel norm weight, one slice per k tile (not the Qwen
        # prologue's head-shared scalar group); widened to fp32 as the
        # standalone kernel's `.to(tl.float32)` does.
        nw = tl.load(nw_ptr + kk).to(tl.float32)
        # Load as (bf16 ->) fp32 and gate first: u = core * (z * sigmoid(z)),
        # the norm kernel's HAS_Z-and-not-NORM_BEFORE_GATE line verbatim.
        x = tl.load(
            x_ptr + offs_m[:, None] * K + kk[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        z = tl.load(
            z_ptr + offs_m[:, None] * stride_zm + kk[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        u = x * (z * tl.sigmoid(z))
        # Grouped RMS over this tile (one group exactly): tl.sum(u*u) / GROUP,
        # the mean over the group's 64 channels, then rsqrt(var + eps) -- the
        # reference's IS_RMS_NORM lines (rows past M load 0 and contribute 0).
        var = tl.sum(u * u, axis=1) / GROUP
        rstd = tl.rsqrt(var + norm_eps)
        # (u * rstd) * w in fp32, rounded to bf16 -- the reference's x_hat * w
        # plus its bf16 store, fused into the dot operand.
        a = (u * rstd[:, None] * nw[None, :]).to(tl.bfloat16)
        # [BLOCK_N, BLOCK_K] keeps the weight's contiguous (K) axis contiguous;
        # bf16 operands, fp32 accumulator -- the donor GEMV's accumulation.
        wtile = tl.load(w_ptr + offs_n[:, None] * K + kk[None, :])
        acc += tl.dot(a, tl.trans(wtile), out_dtype=tl.float32)
    # The donor's epilogue: the fp32 sum rounded to bf16, rows past M dropped.
    tl.store(
        y_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None],
    )


def try_gdp_norm_proj(
    core: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Optional[torch.Tensor]:
    """Fused ``bf16(gated_rmsnorm(core, z)) @ weight.T`` in one launch, or ``None``.

    ``None`` is returned by decisions taken on host metadata *before* anything
    launches, so the caller's ``self.norm(core, z)`` +
    ``bf16_gemv(core, weight)`` pair (or plain linear) remains the fallback;
    see the module docstring for the accepted shapes and layouts. Never
    mutates an input and never copies one: strided ``z`` views are passed to
    the kernel as they are.
    """
    # Host-side only, cheapest checks first. eps must already be a plain
    # float: a tensor would sync the host and a huge int would overflow the
    # float conversion after the output allocation.
    if not isinstance(eps, float):
        return None
    # Sparse or jagged tensors have no strides/contiguity to inspect, and a
    # nested tensor -- even one constructed with layout=torch.strided --
    # refuses .shape; decline all three before any shape/stride metadata.
    if (
        core.layout is not torch.strided
        or z.layout is not torch.strided
        or norm_weight.layout is not torch.strided
        or weight.layout is not torch.strided
        or core.is_nested
        or z.is_nested
        or norm_weight.is_nested
        or weight.is_nested
    ):
        return None
    if core.dtype is not torch.bfloat16 or z.dtype is not torch.bfloat16:
        return None
    if core.dim() != 2 or core.shape[1] != _K or not 1 <= core.shape[0] <= _MAX_ROWS:
        return None
    if tuple(z.shape) != tuple(core.shape):
        return None
    if tuple(weight.shape) != (_N, _K) or weight.dtype is not torch.bfloat16:
        return None
    if (
        norm_weight.dim() != 1
        or norm_weight.shape[0] != _K
        or norm_weight.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    # Layouts: contiguous core / weights / norm weight (no hidden copies).
    # z is the unit-inner-stride row view: contiguous or the in_proj split
    # (row stride 18528) -- the two layouts that actually occur, whitelisted
    # so int32 kernel offsets cannot wrap on an exotic stride.
    if (
        not core.is_contiguous()
        or not norm_weight.is_contiguous()
        or not weight.is_contiguous()
    ):
        return None
    if z.stride(1) != 1 or z.stride(0) not in (_K, _Z_SPLIT_STRIDE):
        return None
    # One colocated CUDA device, exact SM120 (the only arch this is written
    # and tuned for); mirrors _gdp_gemv_device_ok minus the scratch prealloc.
    device = core.device
    if (
        device.type != "cuda"
        or z.device != device
        or weight.device != device
        or norm_weight.device != device
    ):
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    if torch.cuda.current_device() != index:
        return None  # launch stream would not be this device's
    if torch.cuda.get_device_capability(index) != (12, 0):
        return None
    y = torch.empty((core.shape[0], _N), dtype=torch.bfloat16, device=device)
    _gdp_norm_bf16_proj_kernel[(_N // _BLOCK_N,)](
        core,
        z,
        norm_weight,
        weight,
        y,
        core.shape[0],
        z.stride(0),
        eps,
        K=_K,
        N=_N,
        GROUP=_GROUP,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_GROUP,
        BLOCK_M=16,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    return y
