"""SM120 fused GDP decode step (Mistral 5 / LeChonk 95B, TP1/TP2, one token per row).

One kernel replaces the FP32 gate math and the ``n*T`` expanded FLA recurrence of
``Mistral5GDPAttnBackend.forward_decode``: ``gdp_gates`` + ``gdp_expand_to_gdn`` +
``fused_recurrent_gated_delta_rule_update``. The convolution and the radix-track
hook are unchanged; the q/k/v blocks and the ``a`` / ``b`` gate slices go to the
kernel exactly as the conv output and ``in_proj`` lay them out (real strides, no
``.contiguous()`` copies), and the FP32 recurrent state is updated in place.

Kernel body: ``csrc/attention/gdp_sm120_decode.cuh``, adapted with credit from the
published vLLM-Moet SM120 GDP decode kernel (Apache-2.0; provenance, pinned
revision and the list of modifications are in that file). It is compiled for two
shapes -- 24 heads at TP1 and 12 local heads at Nano TP2, both with K=128, V=64,
rank 3 and ``W = 1`` -- so ``covered()`` (here) and the
``TensorMatcher`` (there) hold the line and everything else keeps the portable FLA
path.

Availability is resolved independently for each head specialization on the first
decode step and cached, failure included:
no build is attempted while a CUDA graph capture is in progress, and the launch
itself is never retried on the fallback path (it may already have advanced the
state pool). Nothing here costs a process that never runs a GDP decode.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# The compiled geometries (see csrc/attention/gdp_sm120_decode.cuh).
HEADS = 24  # TP1 default: all 24 heads
TP2_HEADS = 12  # Nano TP2: 12 local of 24 heads
HEAD_K = 128
HEAD_V = 64
RANK = 3

# Byte widths the kernel's vectorised loads need: one float4 per lane for the
# FP32 state row, one uint2 per lane for the bf16 q/k rows.
_STATE_BYTES = 16
_BF16_ROW_BYTES = 8

_kernel_run = None  # TP1: None = not tried, False = unavailable, callable = ready
_kernel_run_tp2 = None  # TP2 has an independent build/launch cache


@cache_once
def _jit_gdp_sm120_decode_module() -> Module:
    # No --use_fast_math: the gates are FP32 and must stay close to the torch
    # gate math of the unfused path, and the kernel is bandwidth-bound anyway.
    return load_jit(
        "gdp_sm120_decode",
        cuda_files=["attention/gdp_sm120_decode.cuh"],
        cuda_wrappers=[("run", "gdp_sm120::GdpSm120DecodeKernel::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_gdp_sm120_decode_tp2_module() -> Module:
    # The same body with kHeads fixed to 12; a separate identity and cache key
    # keep TP1 and TP2 builds (and their failures) independent.
    return load_jit(
        "gdp_sm120_decode_tp2",
        cuda_files=["attention/gdp_sm120_decode.cuh"],
        cuda_wrappers=[("run", "gdp_sm120::GdpSm120DecodeKernel::run")],
        extra_cuda_cflags=["-O3", "-DSGLANG_GDP_TP2"],
    )


def _rows_stay_aligned(tensor: torch.Tensor, dims: tuple[int, ...]) -> bool:
    """Every element offset the kernel adds to a row base is a multiple of the
    vector width: the row strides alone decide whether a vector load stays
    aligned, since the within-row offsets are fixed multiples."""
    width = _BF16_ROW_BYTES
    return all(tensor.stride(d) * tensor.element_size() % width == 0 for d in dims)


def covered(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> bool:
    """Do these tensors describe one compiled decode geometry: rank 3, K=128 /
    V=64, one token per sequence, at 24 heads (TP1) or 12 local heads (Nano TP2),
    on an FP32 ``[slots, heads, 64, 128]`` state pool it can update in place,
    addressed by an int32 slot table?

    Host-side metadata only -- shapes, strides, dtypes, devices -- so this never
    reads a device tensor and never syncs. The slot table's *values* are not checked
    here (that would be a device read); the kernel bounds them against the pool."""
    if query.ndim != 3 or query.shape[1] not in (HEADS, TP2_HEADS):
        return False
    rows = query.shape[0]
    heads = query.shape[1]

    def as_expected(t: torch.Tensor, shape, dtype, contiguous: bool) -> bool:
        if t.dtype is not dtype or t.device != query.device or tuple(t.shape) != shape:
            return False
        # ``contiguous=False`` allows any row-major layout (the blocks are slices
        # of the conv output / in_proj); the kernel indexes them by stride.
        return t.is_contiguous() if contiguous else t.stride(-1) == 1

    if not (
        as_expected(query, (rows, heads, HEAD_K), torch.bfloat16, False)
        and as_expected(key, (rows, RANK, heads, HEAD_K), torch.bfloat16, False)
        and as_expected(value, (rows, RANK, heads, HEAD_V), torch.bfloat16, False)
        and as_expected(a, (rows, heads), torch.bfloat16, False)
        and as_expected(beta_logits, (rows, RANK * heads), torch.bfloat16, False)
        and as_expected(A_log, (heads,), torch.float32, True)
        and as_expected(dt_bias, (heads,), torch.float32, True)
    ):
        return False
    # int32 ONLY, and contiguous: the kernel reads the slot table itself, so
    # narrowing an int64 table here would truncate pool ids before the device ever
    # bounds-checked them (4294967297 -> 1, -4294967295 -> 1). Every table decode
    # can hand this path is int32 already -- the pool's
    # ``req_index_to_mamba_index_mapping`` and both cuda-graph
    # ``state_indices_list`` buffers -- so anything else keeps the FLA path, which
    # does the cast under its own rules.
    if (
        cache_indices.device != query.device
        or cache_indices.ndim != 1
        or cache_indices.shape[0] != rows
        or cache_indices.dtype is not torch.int32
        or not cache_indices.is_contiguous()
    ):
        return False
    # Inner [heads, V, K] contiguous, any slot pitch (read as int64 by the
    # kernel) — the same contract the FLA update kernel is handed for a pool it
    # updates in place.
    if not (
        ssm_states.dtype is torch.float32
        and ssm_states.device == query.device
        and ssm_states.ndim == 4
        and tuple(ssm_states.shape[1:]) == (heads, HEAD_V, HEAD_K)
        and ssm_states.stride(-3) == HEAD_V * HEAD_K
        and ssm_states.stride(-2) == HEAD_K
        and ssm_states.stride(-1) == 1
        # float4 state loads: the pool base and every slot offset must be 16B.
        and ssm_states.data_ptr() % _STATE_BYTES == 0
        and ssm_states.stride(0) * ssm_states.element_size() % _STATE_BYTES == 0
    ):
        return False
    # q / k rows are one uint2 per lane, so their row strides must keep every
    # row start 8-byte aligned.
    return (
        query.data_ptr() % _BF16_ROW_BYTES == 0
        and _rows_stay_aligned(query, (0, 1))
        and key.data_ptr() % _BF16_ROW_BYTES == 0
        and _rows_stay_aligned(key, (0, 1, 2))
    )


def fused_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> Optional[torch.Tensor]:
    """The fused step, or ``None`` when it cannot serve this call (unsupported
    tensors, no kernel, no build during capture, build failed) — decided before
    anything is mutated, so the caller may still take the FLA path.

    Returns the BF16 ``[rows, 24 or 12, 64]`` core-attention output; ``ssm_states``
    is updated in place at ``cache_indices``: a slot outside the pool -- a negative
    cuda-graph padding index, or one past its end -- computes its output from the
    zero state and reads and writes no state.
    """
    global _kernel_run, _kernel_run_tp2
    if not query.is_cuda or not covered(
        query, key, value, a, beta_logits, A_log, dt_bias, ssm_states, cache_indices
    ):
        # ``query.is_cuda`` first: the capture probe below needs a CUDA build, and
        # the gate is structural, so a CPU caller just does not get here.
        return None
    heads = query.shape[1]
    if heads == HEADS:
        if _kernel_run is False:
            return None
        if _kernel_run is None:
            if torch.cuda.is_current_stream_capturing():
                return None  # never record a first compile
            try:
                _kernel_run = _jit_gdp_sm120_decode_module().run
            except Exception:
                _kernel_run = False
                logger.warning(
                    "SM120 fused GDP decode is unavailable; using the FLA path.",
                    exc_info=True,
                )
                return None
    else:
        if _kernel_run_tp2 is False:
            return None
        if _kernel_run_tp2 is None:
            if torch.cuda.is_current_stream_capturing():
                return None  # never record a first compile
            try:
                _kernel_run_tp2 = _jit_gdp_sm120_decode_tp2_module().run
            except Exception:
                _kernel_run_tp2 = False
                logger.warning(
                    "SM120 fused GDP decode TP2 is unavailable; using the FLA path.",
                    exc_info=True,
                )
                return None
    out = torch.empty(
        (query.shape[0], heads, HEAD_V), dtype=torch.bfloat16, device=query.device
    )
    # A launch error propagates: the kernel may have advanced the pool already, so
    # re-running the step on the FLA path would double-apply the recurrence.
    if heads == HEADS:
        _kernel_run(
            query,
            key,
            value,
            a,
            beta_logits,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,  # int32 and contiguous, guaranteed by covered()
            out,
        )
    else:
        _kernel_run_tp2(
            query,
            key,
            value,
            a,
            beta_logits,
            A_log,
            dt_bias,
            ssm_states,
            cache_indices,  # int32 and contiguous, guaranteed by covered()
            out,
        )
    return out
