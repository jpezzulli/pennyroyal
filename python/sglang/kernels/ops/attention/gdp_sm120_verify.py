"""SM120 fused GDP target-verify chain (Mistral 5 / LeChonk 95B, TP1/TP2, four
draft tokens per row).

One kernel replaces the whole per-token loop of
``Mistral5GDPAttnBackend._forward_target_verify``: the ``gdp_expand_to_gdn`` +
``fused_recurrent_gated_delta_rule`` launch, the returned-state handoff and the
snapshot copy of every draft token become a single launch that walks all four
tokens of a sequence's draft chain in registers. The convolution and the draft
commit are unchanged; the q/k/v blocks and the ``a`` / ``b`` gate slices go to the
kernel exactly as the conv output and ``in_proj`` lay them out (real strides, no
``.contiguous()`` copies).

The live state is READ-ONLY here, which is what makes verify cheap and safe: the
FP32 recurrent pool row of a sequence is read once at the start, the chain is
carried in registers, and the state after each token is written to the pool's own
per-draft ``intermediate_ssm`` scratch at ``scratch[scratch_rows[b], token]`` --
the positional rows the shared MTP commit
(``scatter_mamba_states_after_mtp_verify``) reads back. Rejecting a suffix costs
nothing, an inactive row keeps both halves of its state, and no live row moves.

Kernel body: ``csrc/attention/gdp_sm120_verify.cuh``, adapted with credit from the
published vLLM-Moet SM120 GDP speculative-verify kernel (Apache-2.0; provenance,
pinned revision and the list of modifications are in that file), with the live /
scratch split cross-checked against upstream SGLang PR 59418's ``_gdp_verify_kernel``.
It is compiled for two local-head shapes -- 24 at TP1 and 12 local of 24 at TP2 --
with K=128, V=64, rank 3 and FOUR tokens (three draft tokens plus the token already
decoded), which are the Nano GDP geometry and MTP width (the 95B target this path
exists for) -- so ``covered()`` (here) and the ``TensorMatcher`` (there) hold the
line and everything else keeps the FLA loop: any other draft width, any other local
head count, a non-FP32 state or scratch, a layout the vector loads cannot take, and
every machine without the kernel.

Availability is resolved independently for TP1 and TP2 on the first verify step and
cached, failure included: no build is attempted while a CUDA graph capture is in
progress, and the launch itself is never retried on the fallback path (it may already
have written snapshots).
Nothing here costs a process that never runs a GDP verify step.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# The compiled geometry (see csrc/attention/gdp_sm120_verify.cuh).
HEADS = 24
TP2_HEADS = 12  # TP2 local heads
HEAD_K = 128
HEAD_V = 64
RANK = 3
TOKENS = 4  # three draft tokens plus the token already decoded

# Byte widths the kernel's vectorised loads and stores need: one float4 per lane for
# an FP32 state row / snapshot, one uint2 per lane for a bf16 q/k row.
_STATE_BYTES = 16
_BF16_ROW_BYTES = 8

_kernel_run = None  # None = not tried, False = unavailable, callable = ready
_kernel_run_tp2 = None  # TP2 has an independent build and availability cache


@cache_once
def _jit_gdp_sm120_verify_module(tp2: bool = False) -> Module:
    # No --use_fast_math: the gates are FP32 and must stay close to the torch gate
    # math of the unfused path, and the kernel is bandwidth-bound anyway.
    return load_jit(
        "gdp_sm120_verify_tp2" if tp2 else "gdp_sm120_verify",
        cuda_files=["attention/gdp_sm120_verify.cuh"],
        cuda_wrappers=[("run", "gdp_sm120_verify::GdpSm120VerifyKernel::run")],
        extra_cuda_cflags=["-O3"] + (["-DSGLANG_GDP_TP2"] if tp2 else []),
    )


def _rows_stay_aligned(tensor: torch.Tensor, dims: tuple[int, ...]) -> bool:
    """Every element offset the kernel adds to a row base is a multiple of the
    vector width: the row strides alone decide whether a vector load stays aligned,
    since the within-row offsets are fixed multiples. The batch pitch the kernel
    computes for itself is ``TOKENS`` times the token-row pitch, so a stride that
    passes here passes multiplied as well."""
    width = _BF16_ROW_BYTES
    return all(tensor.stride(d) * tensor.element_size() % width == 0 for d in dims)


def _float4_row(tensor: torch.Tensor, dims: tuple[int, ...]) -> bool:
    """The same rule for the 16-byte state / snapshot rows."""
    return tensor.data_ptr() % _STATE_BYTES == 0 and all(
        tensor.stride(d) * tensor.element_size() % _STATE_BYTES == 0 for d in dims
    )


def covered(
    num_draft_tokens: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scratch_rows: torch.Tensor,
    scratch: torch.Tensor,
) -> bool:
    """Do these tensors describe the one thing the kernel is compiled for: a rank-3
    GDP verify chain of four tokens at 24 (TP1) or 12 (TP2) local heads of K=128 /
    V=64 on an FP32 ``[slots, heads, 64, 128]`` state pool it may only READ,
    snapshotting into an FP32 ``[rows, steps, heads, 64, 128]`` scratch at the
    positional rows of an int32 table?

    ``num_draft_tokens`` is the caller's own draft width, and must be the four tokens
    this kernel walks: the token blocks are flat and row-major, so a batch of two
    chains of two tokens has the same shape as one chain of four and cannot be told
    apart from the tensors alone.

    Host-side metadata only -- shapes, strides, dtypes, devices -- so this never
    reads a device tensor and never syncs. Neither index table's *values* are
    checked here (that would be a device read); the kernel bounds the pool slot
    against the pool and the scratch row against the scratch."""
    if query.ndim != 3 or query.shape[1] not in (HEADS, TP2_HEADS):
        return False
    rows = query.shape[0]
    if num_draft_tokens != TOKENS or rows == 0 or rows % TOKENS != 0:
        return False
    batch = rows // TOKENS
    heads = query.shape[1]

    def as_expected(t: torch.Tensor, shape, dtype, contiguous: bool) -> bool:
        if t.dtype is not dtype or t.device != query.device or tuple(t.shape) != shape:
            return False
        # ``contiguous=False`` allows any row-major layout (the blocks are slices of
        # the conv output / in_proj); the kernel indexes them by stride.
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
    # The scratch is ``layer_cache.intermediate_ssm``: [rows, steps, heads, 64, 128]
    # FP32 with the inner [heads, V, K] contiguous (float4 snapshot stores) and any
    # row / step pitch, and at least one step per token of the chain.
    if not (
        scratch.dtype is torch.float32
        and scratch.device == query.device
        and scratch.ndim == 5
        and tuple(scratch.shape[2:]) == (heads, HEAD_V, HEAD_K)
        and scratch.shape[1] >= TOKENS
        and scratch.stride(-3) == HEAD_V * HEAD_K
        and scratch.stride(-2) == HEAD_K
        and scratch.stride(-1) == 1
        and _float4_row(scratch, (0, 1))
    ):
        return False
    # int32 ONLY, and contiguous: the kernel reads both tables itself, so narrowing
    # an int64 table here would truncate pool ids before the device ever bounds-checks
    # them (4294967297 -> 1, -4294967295 -> 1). Both tables verify hands this path are
    # int32 already -- the pool's ``req_index_to_mamba_index_mapping`` (or a cuda-graph
    # ``state_indices_list`` buffer, with padding rows set to -1 by the base) and
    # ``build_verify_intermediate_state_indices`` -- so anything else keeps the FLA
    # loop, which does the cast under its own rules.
    if (
        cache_indices.device != query.device
        or scratch_rows.device != query.device
        or cache_indices.ndim != 1
        or scratch_rows.ndim != 1
        or cache_indices.shape[0] != batch
        or scratch_rows.shape[0] != batch
        or cache_indices.dtype is not torch.int32
        or scratch_rows.dtype is not torch.int32
        or not cache_indices.is_contiguous()
        or not scratch_rows.is_contiguous()
    ):
        return False
    # Inner [heads, V, K] contiguous, any slot pitch (read as int64 by the kernel) --
    # the same contract the FLA update kernel is handed for a pool it updates in
    # place, except that this one is read-only.
    if not (
        ssm_states.dtype is torch.float32
        and ssm_states.device == query.device
        and ssm_states.ndim == 4
        and tuple(ssm_states.shape[1:]) == (heads, HEAD_V, HEAD_K)
        and ssm_states.stride(-3) == HEAD_V * HEAD_K
        and ssm_states.stride(-2) == HEAD_K
        and ssm_states.stride(-1) == 1
        and _float4_row(ssm_states, (0,))
    ):
        return False
    # q / k rows are one uint2 per lane, so their row strides must keep every row
    # start 8-byte aligned.
    return (
        query.data_ptr() % _BF16_ROW_BYTES == 0
        and _rows_stay_aligned(query, (0, 1))
        and key.data_ptr() % _BF16_ROW_BYTES == 0
        and _rows_stay_aligned(key, (0, 1, 2))
    )


def fused_verify(
    num_draft_tokens: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scratch_rows: torch.Tensor,
    scratch: torch.Tensor,
) -> Optional[torch.Tensor]:
    """The whole four-token chain, or ``None`` when it cannot serve this call
    (unsupported tensors, no kernel, no build during capture, build failed) --
    decided before anything is mutated, so the caller may still run its loop.

    Returns the BF16 ``[batch, 4, heads, 64]`` core-attention output, one row per
    (request, draft token) in the order the verify batch lays its rows out. The
    ``ssm_states`` pool is NOT touched; ``scratch`` is written at
    ``scratch[scratch_rows[b], token]``: a pool slot outside the pool -- a negative
    cuda-graph padding index, or one past its end -- computes its outputs from the
    zero state, reads no state, and writes no snapshot."""
    global _kernel_run, _kernel_run_tp2
    if not query.is_cuda or not covered(
        num_draft_tokens,
        query,
        key,
        value,
        a,
        beta_logits,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        scratch_rows,
        scratch,
    ):
        # ``query.is_cuda`` first: the capture probe below needs a CUDA build, and
        # the gate is structural, so a CPU caller just does not get here.
        return None
    tp2 = query.shape[1] == TP2_HEADS
    kernel_run = _kernel_run_tp2 if tp2 else _kernel_run
    if kernel_run is False:
        return None
    if kernel_run is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # never record a first compile
        try:
            if tp2:
                kernel_run = _jit_gdp_sm120_verify_module(True).run
                _kernel_run_tp2 = kernel_run
            else:
                kernel_run = _jit_gdp_sm120_verify_module().run
                _kernel_run = kernel_run
        except Exception:
            if tp2:
                _kernel_run_tp2 = False
            else:
                _kernel_run = False
            logger.warning(
                "SM120 fused GDP verify is unavailable; using the FLA verify path.",
                exc_info=True,
            )
            return None
    out = torch.empty(
        (query.shape[0] // TOKENS, TOKENS, query.shape[1], HEAD_V),
        dtype=torch.bfloat16,
        device=query.device,
    )
    # A launch error propagates: the kernel may already have written snapshots, so
    # re-running the step on the FLA path would mix the two.
    kernel_run(
        query,
        key,
        value,
        a,
        beta_logits,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,  # int32 and contiguous, guaranteed by covered()
        scratch_rows,  # idem
        scratch,
        out,
    )
    return out
