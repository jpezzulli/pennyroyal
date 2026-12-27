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
"""Mistral 5 Gated Delta Product (GDP) mixer + linear-attention backend.

GDP is delta-rule attention with ``n`` Householder rewrites of the recurrent
state per token (Mistral 5 uses ``n = 3``): a token applies ONE per-head decay
and then ``n`` beta-gated Householder updates to an FP32 ``[H, V, K]`` state,
and its query reads the state AFTER the last update. Upstream sglang runs it on
FlashInfer's Cake/cuDNN GDP kernels (PR 59465); those are SM90/SM100-only, so
this module is self-contained for SM120 (RTX PRO 6000) and reduces GDP to the
repo's own Triton FLA gated-delta-rule kernels with an exact ``n*T`` step
expansion (see :func:`gdp_expand_to_gdn`). On eligible SM120 decode steps the
backend automatically selects the fused CUDA recurrence described under MODES.

STATE / PACKING CONTRACT (identical to upstream PR 59465; the pool is allocated
by ``Mistral5TextConfig.mamba2_cache_params``, which W1 owns):

* conv input row, Householder-major, ``conv_dim`` wide::

      [V_0..V_{n-1}, K_0..K_{n-1}, Q]        n*V_dim + n*K_dim + K_dim

  Each block is laid out head-major inside itself, so
  :func:`gdp_split_conv_output` views it as ``v [T, n, H, V]``,
  ``k [T, n, H, K]``, ``q [T, H, K]`` with ``b`` (``[T, n, H]``, flattened to
  ``[T*n, H]``) carrying the ``n`` per-update gates in the same order.
* conv state ``[slots, conv_dim, gdp_conv_kernel - 1]`` (same window as GDN),
  written by the causal conv on prefill and rolled forward on decode.
* recurrent state ``temporal``: ``[slots, H, head_v_dim, head_k_dim]``, FP32
  under the default ``--mamba-ssm-dtype``; read and written IN PLACE at
  ``mamba_cache_indices[slot]`` by both kernels, so a chunked prefill or a
  decode step continues exactly where the previous one stopped.
* gates are FP32: ``g = -exp(A_log) * softplus(a + dt_bias)`` (unbounded softplus
  decay in Nano: ``gdp_decay_lower_bound is None``) and ``beta = sigmoid(b)``.
* the delta-rule kernels take varlen offsets of the EXPANDED sequence
  (``query_start_loc * n``); those are built once per extend batch (and once per
  split pass, carried by the track plan) and shared by every GDP layer, because
  FLA's index helper caches by tensor identity and syncs on a miss. The causal
  conv keeps the unexpanded ``ForwardBatch`` offsets.

TP1 sizes for the Nano/Flash GDP geometry (24 heads, K=128, V=64, n=3, conv 4)
are ``conv_dim = 3*1536 + 4*3072 = 16896`` (33792 B of bf16 per token, 101376 B
of conv state per slot), one ``24 x 64 x 128`` FP32 recurrent state
(786432 B per slot per GDP layer) and an ``in_proj`` of
``1536 + 16896 + 72 + 24 = 18528`` local rows -- already a multiple of 32, so the
block padding :meth:`Mistral5GDPMixer.__init__` applies is a no-op at this
geometry. The exact native TP2 launch keeps that global geometry but shards it
to 12 local heads: logical rows are ``768 + 8448 + 36 + 12 = 9264``, padded to
9280 physical rows, and ``out_proj`` is ``[3072, 768]``. ``gdp_num_heads`` must
be divisible by ``attn_tp_size``; every block above shards head-wise with it.

MODES BOUNDED HERE (serial forward on TP1 and the exact native TP2 launch):

* prefill / chunked continuation / decode on the default contiguous state pool:
  implemented, exact.
* target verify (MTP): implemented for **chain** drafts (``topk == 1``) and a
  uniform draft count only. It steps the recurrent update once per draft token
  into the pool's existing per-token ``intermediate_ssm`` scratch, keyed by
  BATCH POSITION (the shared commit reads ``src_idx = pid_req``, see
  ``scatter_mamba_states_after_mtp_verify``), and leaves BOTH live state rows
  untouched -- the recurrent state is read in place (fused chain, below) or walked
  on a gathered copy (FLA loop) and never written, and the conv
  windows are rolled in a private gathered batch with the kernels' own
  ``PAD_SLOT_ID`` skip -- so rejecting a suffix costs nothing and an inactive
  row keeps both halves of its state. Tree drafts, a ragged verify layout, and
  pools without the per-draft snapshots (``gdn_mtp_cache_mode=none`` / ReplaySSM)
  raise
  (``self.topk > 1`` or the parent-link buffer, because the base leaves that
  buffer None on a dummy warmup) raise :class:`NotImplementedError` before
  anything is mutated; where the fused chain kernel does not apply, the per-token
  FLA loop is a
  correctness-first path, not a fast one (see the ``ponytail`` note there).
* a strided (page-major / unified-memory envelope) conv or recurrent pool is
  rejected up front by prefill and decode: both FLA entry points used here are
  ``@input_guard``-wrapped, which ``.contiguous()``-es its tensor arguments, so
  the kernels' in-place state write would land in a copy and be silently lost.
  Target verify is unaffected (the fused chain kernel takes any slot / row pitch it
  can address, and the loop it falls back to works on a gathered copy by
  construction).
  Upgrade path: call the kernels' ``*_fwd`` entry points, which take the real
  per-slot pitch (``stride_h0_source``), or gather/scatter like
  ``GDNAttnBackend``'s ``needs_state_gather`` does.
* the fused PDL decode/verify prep of upstream (``forward_decode_fused`` /
  ``forward_verify_fused`` + ``fused_gdp_decode_prep``) is NOT implemented:
  ``supports_mistral5_fused_gdp`` stays False, so :class:`Mistral5GDPMixer`
  takes the unfused path. A fused SM120 prep kernel can opt in later by
  advertising that flag; no model-side change is needed.
* the decode *recurrence* does have an SM120 fused kernel
  (``kernels/ops/attention/gdp_sm120_decode``, adapted with credit from the
  published vLLM-Moet SM120 GDP decode kernel): one launch replaces
  ``gdp_gates`` + ``gdp_expand_to_gdn`` + the FLA update on an eligible step --
  TP1's 24 local heads or exact native TP2's 12 local heads, K=128, V=64,
  rank 3, one token per sequence, FP32 pool it can update in place -- and
  nothing else about decode changes: the conv, the radix-track hook and the
  output shape are the
  same. Availability is resolved lazily on the first decode step and refused
  (once, cached) for a machine or a batch it was not compiled for, so every other
  configuration, and a box without the JIT toolchain, keeps the FLA path above.
  Prefill and chunked continuation always use FLA.
* the verify *recurrence* has its own SM120 fused chain kernel
  (``kernels/ops/attention/gdp_sm120_verify``, adapted with credit from the same
  vLLM-Moet tooling's parallel-W verify kernel, with the live / scratch split
  cross-checked against upstream PR 59418's Triton verify kernel): ONE launch walks
  all four tokens of a request's draft chain (three draft tokens plus the token
  already decoded -- the Nano MTP width) and writes the state after each token
  straight into the positional ``intermediate_ssm`` rows the shared commit reads,
  so the per-token ``gdp_gates`` / ``gdp_expand_to_gdn`` / FLA launch / snapshot
  copy quartet collapses to one kernel. It never writes the live pool row: the
  snapshot semantics, the commit and the rejection of a suffix are exactly the
  loop's. Same rules as the decode kernel -- TP1 or exact native TP2, K=128,
  V=64, rank 3, an FP32 pool and an FP32 scratch it can address at their real
  pitches, resolved lazily and
  refused once, so any other draft width, layout or machine keeps the per-token FLA
  loop (one launch and one snapshot copy per token, on a gathered state copy).
* both mixer projections run through the resident donor BF16 skinny GEMV
  (``layers/quantization/w8a16_gemv.bf16_gemv``, the helper the draft MTP entry
  fusion already uses) on an eligible step instead of their linear. See
  :func:`_gdp_gemv_supported` for the eligibility (a positively identified Nano
  config, the exact TP1 or native TP2 physical shapes, a plain unquantized
  bias-free BF16 linear, rows the helper supports, ordinary decode and target
  verify only; TP2 output is reduced once after its local GEMV) and
  :func:`_gdp_gemv_device_ok` for the graph-capture and shared-scratch lifetime.
  Every rejection keeps the original linear call untouched, and packing, the
  local-row padding, the FP32 gate math, the conv, the recurrence, the output gate,
  weight storage and projection order are the same on both paths.
* for decode and target verification with 1–64 physical rows, eligible Nano
  TP1/TP2 calls can use ``mistral5_gdp_fp8_in_proj``. TP1 uses 18,432 bulk FP8
  rows and 96 BF16 gate rows; TP2 uses 9,216 bulk FP8 rows and 64 BF16 gate rows
  (including its 16 zero padding rows). Activations stay BF16.
  :meth:`Mistral5GDPMixer.refresh_cached_weights` prepares the weights
  outside graph capture after all six ``in_proj`` components load.
  Ineligible calls retain the original input projection. The output
  always uses the existing gated normalization and separate projection.
* :meth:`Mistral5GDPMixer.forward_sp` (sequence parallel) needs the
  wide-residual collectives module, which is not part of this serial-forward
  scope; it raises rather than half-working.
* EAGLE/draft-worker GDP layers and HiCache/HiCSM state transfer are outside
  this module's scope (the track plan below covers the extra-buffer radix path).

IMPORT LAZINESS: nothing but torch, the stdlib and the hybrid-linear base is
imported at module scope -- the FLA kernels, causal conv, layer modules and the
Mistral 5 config helpers are resolved where they are used. Importing this file
(a model file imports it) therefore cannot pull a kernel graph or a vendor
library into a process that never runs a GDP layer, and it stays importable on
a CPU-only box for static/unit inspection.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


# ==============================================================================
# GDP math (conv-output packing, gates, n*T reduction to the GDN kernels)
# ==============================================================================


def gdp_split_conv_output(
    mixed: torch.Tensor,
    *,
    num_householder: int,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Views of a ``[T, conv_dim]`` conv output as q ``[T, H, K]``,
    k ``[T, n, H, K]`` and v ``[T, n, H, V]``. Ported from upstream PR 59465."""
    num_tokens = mixed.shape[0]
    value_dim = num_householder * num_heads * head_v_dim
    key_dim = num_householder * num_heads * head_k_dim
    value = mixed[:, :value_dim].view(
        num_tokens, num_householder, num_heads, head_v_dim
    )
    key = mixed[:, value_dim : value_dim + key_dim].view(
        num_tokens, num_householder, num_heads, head_k_dim
    )
    query = mixed[:, value_dim + key_dim :].view(num_tokens, num_heads, head_k_dim)
    return query, key, value


def gdp_gates(
    *,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    num_householder: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear-space decay alpha ``[T, H]`` and post-sigmoid beta ``[T * n, H]``,
    both FP32, matching the HF reference's FP32 gate math. Ported from upstream
    PR 59465 (``linear/gdp_backend.py``)."""
    log_alpha = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    beta = b.float().sigmoid().reshape(-1, A_log.shape[0])
    assert beta.shape[0] == a.shape[0] * num_householder
    return log_alpha.exp(), beta


def gdp_expand_to_gdn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce ``n`` Householder updates per token to ``n`` delta-rule STEPS.

    The gated delta rule is the ``n = 1`` special case of GDP, so a GDP token is
    exactly ``n`` delta-rule steps with the decay attached to the first one::

        step j == 0 : g = log(alpha_t)   q = 0 for j < n-1   read at j == n-1
        step j > 0  : g = 0   (no decay)

    i.e. decay once before the first update, every Householder vector used in
    order, and the query reads the state after the last one. Zero queries make
    the kernel's output for the intermediate steps vanish without touching the
    state recurrence, so the token's answer is step ``n-1``.

    Returns ``(q, k, v, g, beta)`` in the flat ``[1, T*n, H, D]`` varlen layout
    the FLA kernels consume; ``cu_seqlens`` must be scaled by ``n`` to match. A
    ``[B, n, H, D]`` (one token per row) decode batch is the same memory: view
    it as ``[B, n, ...]`` and pass no ``cu_seqlens``.
    """
    num_tokens, n, num_heads, head_k_dim = key.shape
    head_v_dim = value.shape[-1]
    query_exp = query.new_zeros((1, num_tokens, n, num_heads, head_k_dim))
    query_exp[0, :, n - 1] = query
    # Log-space decay: alpha is linear-space FP32; clamped at the FP32 denormal
    # floor so an already-underflowed alpha stays a (large negative) finite g.
    log_alpha = alpha.float().clamp_min(1e-38).log()
    gate_exp = torch.zeros(
        (1, num_tokens, n, num_heads), dtype=torch.float32, device=query.device
    )
    gate_exp[0, :, 0] = log_alpha
    return (
        query_exp.view(1, num_tokens * n, num_heads, head_k_dim),
        key.reshape(1, num_tokens * n, num_heads, head_k_dim),
        value.reshape(1, num_tokens * n, num_heads, head_v_dim),
        gate_exp.view(1, num_tokens * n, num_heads),
        beta.float().reshape(1, num_tokens * n, num_heads),
    )


def _fla_kernels() -> tuple[Callable, Callable, Callable]:
    """The FLA gated-delta-rule kernels GDP runs on, resolved lazily: the chunk
    prefill kernel, the in-place recurrent update, and the recurrent variant that
    returns the final state instead of writing it back.

    Lazy so importing this module (which the model file does) does not pull the
    GPU kernel graph, and so the CPU checks can substitute their own.
    """
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule,
        fused_recurrent_gated_delta_rule_update,
    )

    return (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule_update,
        fused_recurrent_gated_delta_rule,
    )


def _conv_kernels() -> tuple[Callable, Callable]:
    """Triton causal conv1d (prefill + decode roll), resolved lazily."""
    from sglang.kernels.ops.mamba.causal_conv1d_triton import (
        causal_conv1d_fn,
        causal_conv1d_update,
    )

    return causal_conv1d_fn, causal_conv1d_update


def gdp_expand_cu_seqlens(
    cu_seqlens: torch.Tensor, num_householder: int
) -> torch.Tensor:
    """Contiguous int64 varlen offsets of the ``n*T`` reduction.

    Build this ONCE per extend batch (and once per split pass) and hand the same
    tensor to every GDP layer: FLA's ``prepare_chunk_indices`` is
    ``@tensor_cache``-wrapped (identity comparison) and ``.tolist()``s its
    argument, so re-deriving ``query_start_loc * n`` inside the prefill of each
    of the model's GDP layers costs a device sync per layer. The conv keeps the
    unexpanded ``ForwardBatch`` offsets; only the delta-rule kernels see this.
    Recomputed (never reused) from the metadata on every forward, so a
    cuda-graph replay -- whose ``query_start_loc`` is a refreshed static buffer --
    cannot be served a stale batch's offsets.
    """
    # Out of place: ``Tensor.to`` returns the SAME tensor when the dtype already
    # matches (a caller holding int64 offsets, e.g. from cumsum), and an in-place
    # ``mul_`` would then scale the caller's storage -- and scale it again on the
    # next call, silently corrupting the first result.
    return (cu_seqlens.to(torch.int64) * num_householder).contiguous()


def gdp_prefill_fla_3t(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Exact ``n``-Householder GDP prefill of a varlen extend batch.

    Runs the ``n*T`` reduction through Triton FLA ``chunk_gated_delta_rule``,
    which updates ``ssm_states[cache_indices]`` in place (the repo kernel always
    writes the final state back into ``initial_state``; see the
    ``INPLACE_UPDATE`` in ``kernels/ops/attention/fla/chunk_delta_h.py``).
    ``cu_seqlens`` are the expanded offsets of :func:`gdp_expand_cu_seqlens`
    (already scaled by ``n``), shared by every layer of the batch.
    Returns ``[T, H, V]``.
    """
    num_tokens, n, num_heads, head_k_dim = key.shape
    head_v_dim = value.shape[-1]
    if num_tokens == 0:
        return value.new_empty((0, num_heads, head_v_dim))
    assert cu_seqlens.dtype == torch.int64 and cu_seqlens.is_contiguous(), (
        "pass gdp_expand_cu_seqlens(cu, n): the expanded offsets are built once"
        " per batch so every layer can share one tensor"
    )
    chunk_gated_delta_rule, _, _ = _fla_kernels()
    q_exp, k_exp, v_exp, g_exp, b_exp = gdp_expand_to_gdn(
        query, key, value, alpha, beta
    )
    o_exp, _, _ = chunk_gated_delta_rule(
        q=q_exp,
        k=k_exp,
        v=v_exp,
        g=g_exp,
        beta=b_exp,
        scale=head_k_dim**-0.5,
        initial_state=ssm_states,
        initial_state_indices=cache_indices.to(torch.int32).contiguous(),
        cu_seqlens=cu_seqlens,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
    )
    return o_exp[0, n - 1 :: n].contiguous()


def gdp_recurrent_step(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> torch.Tensor:
    """One recurrent GDP pass over ``[rows, n, H, D]`` inputs (one token per row:
    decode, or one draft token at a time during verify) through Triton FLA's
    fused recurrent update, which writes the new state back into the pool slot
    and skips rows whose ``cache_indices`` entry is negative (graph padding).

    Returns ``[rows, H, V]`` -- the state read after the last Householder update.
    """
    rows, n, num_heads, head_k_dim = key.shape
    head_v_dim = value.shape[-1]
    _, fused_recurrent_update, _ = _fla_kernels()
    q_exp, k_exp, v_exp, g_exp, b_exp = gdp_expand_to_gdn(
        query, key, value, alpha, beta
    )
    o = fused_recurrent_update(
        q=q_exp.view(rows, n, num_heads, head_k_dim),
        k=k_exp.view(rows, n, num_heads, head_k_dim),
        v=v_exp.view(rows, n, num_heads, head_v_dim),
        g=g_exp.view(rows, n, num_heads),
        beta=b_exp.view(rows, n, num_heads),
        scale=head_k_dim**-0.5,
        initial_state_source=ssm_states,
        initial_state_indices=cache_indices.to(torch.int32).contiguous(),
        use_qk_l2norm_in_kernel=True,
    )
    return o[:, n - 1].contiguous()


# ==============================================================================
# SM120 fused decode / verify recurrences (automatic dispatch to
# kernels/ops/attention/gdp_sm120_decode and .../gdp_sm120_verify)
# ==============================================================================

# TP1 admits 24 local heads; exact native TP2 admits 12. The wrappers still
# validate the actual local shape (12 or 24), K/V, rank and state layout.
_FUSED_DECODE_HEADS = 24  # TP1 local-head count; TP2 is admitted by the backend gate
# Tri-state availability cache: None = not resolved yet, False = unavailable
# (wrong arch, no kernel module, no JIT toolchain), module = usable. Resolved on
# the first decode step, so a process that never runs one pays nothing, and a
# refusal is remembered rather than retried every layer of every step.
_fused_decode_module: object = None


def _fused_gdp_decode(
    num_householder: int,
    heads_are_local: bool,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> Optional[torch.Tensor]:
    """One rank-3 GDP decode step on the SM120 fused kernel, or ``None`` to run
    the FLA ``n*T`` reduction instead.

    Only the gates and the recurrence move into the kernel; the caller has run
    the conv and runs the radix-track hook either way. ``None`` is returned by
    decisions taken *before* anything is mutated -- wrong geometry, wrong arch,
    an unbuilt kernel, or a first compile that would be recorded inside a CUDA
    graph capture -- so the FLA path is still exact. An error from the launch
    itself propagates: the kernel may already have advanced the state pool, and
    re-running the step on FLA would apply the recurrence twice.
    """
    global _fused_decode_module
    if _fused_decode_module is False or num_householder != 3 or not heads_are_local:
        return None
    if _fused_decode_module is None:
        _fused_decode_module = False
        try:
            from sglang.kernels.ops.attention import gdp_sm120_decode
            from sglang.srt.utils.common import is_sm120

            if is_sm120():
                _fused_decode_module = gdp_sm120_decode
        except Exception:  # no CUDA / no kernel module / no build toolchain
            logger.warning(
                "Mistral 5 GDP: SM120 fused decode step unavailable; decode runs "
                "on the FLA n*T reduction.",
                exc_info=True,
            )
    if _fused_decode_module is False:
        return None
    return _fused_decode_module.fused_decode(
        query,
        key,
        value,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
    )


# Tri-state availability cache for the verify chain, same rules and same reasons as
# the decode cache above (the two build independently, so one can be unavailable on a
# box where the other built).
_fused_verify_module: object = None


def _fused_gdp_verify(
    num_householder: int,
    num_draft_tokens: int,
    heads_are_local: bool,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scratch_rows: torch.Tensor,
    scratch: torch.Tensor,
) -> Optional[torch.Tensor]:
    """A whole rank-3 GDP draft chain on the SM120 fused kernel, or ``None`` to run
    the FLA ``n*T`` reduction once per draft token instead.

    Same contract as :func:`_fused_gdp_decode`, and the same answers to the same
    questions: the caller has run the conv either way, ``None`` comes from decisions
    taken before anything is mutated, and an error from the launch propagates
    because the kernel may already have written snapshots. Unlike decode, the live
    pool row is not written at all -- ``scratch`` gets the per-token states, and a
    row whose pool slot is not live gets neither a state read nor a snapshot.
    """
    global _fused_verify_module
    if _fused_verify_module is False or num_householder != 3 or not heads_are_local:
        return None
    if _fused_verify_module is None:
        _fused_verify_module = False
        try:
            from sglang.kernels.ops.attention import gdp_sm120_verify
            from sglang.srt.utils.common import is_sm120

            if is_sm120():
                _fused_verify_module = gdp_sm120_verify
        except Exception:  # no CUDA / no kernel module / no build toolchain
            logger.warning(
                "Mistral 5 GDP: SM120 fused verify chain unavailable; target verify "
                "runs on the FLA n*T reduction.",
                exc_info=True,
            )
    if _fused_verify_module is False:
        return None
    return _fused_verify_module.fused_verify(
        num_draft_tokens,
        query,
        key,
        value,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        scratch_rows,
        scratch,
    )


# ==============================================================================
# Extra-buffer radix-cache state snapshots
# ==============================================================================


def gdp_track_aligned_len(track_seqlen: int, prefix_len: int, chunk_size: int) -> int:
    """Extend tokens covered by a tracked snapshot. Same expression as
    ``ForwardBatch.mamba_track_aligned_lens`` (kept as a scalar helper because
    the plan below is built from host-side lists)."""
    return ((track_seqlen - prefix_len) // chunk_size) * chunk_size


@dataclass(frozen=True)
class GDPTrackPlan:
    """Extend-time state snapshots for the extra_buffer radix cache. Each tracked
    row snapshots its state after ``T`` extend tokens; a row with 0 < T < len
    runs as two prefill passes split at T, with the snapshot copied in between.
    Slot tensors are pool indices; token tensors index the flattened extend.

    Upstream PR 59465 keeps this in ``linear/gdp_backend.py`` as a msgspec
    struct; the layout is unchanged (the conv destination is not carried here --
    ``ForwardMetadata.conv_states_mask_indices`` already holds it).
    """

    pre_src: Optional[torch.Tensor]  # T == 0: snapshot is the incoming state
    pre_dst: Optional[torch.Tensor]
    post_src: Optional[torch.Tensor]  # T == len: snapshot is the final state
    post_dst: Optional[torch.Tensor]
    first_tokens: Optional[torch.Tensor]  # None: no split row, one pass
    first_cu_seqlens: Optional[torch.Tensor]  # expanded, see gdp_expand_cu_seqlens
    split_src: Optional[torch.Tensor]
    split_dst: Optional[torch.Tensor]
    second_tokens: Optional[torch.Tensor]
    second_cu_seqlens: Optional[torch.Tensor]


def build_gdp_track_plan(
    *,
    track_rows: list[int],
    track_seqlens: list[int],
    extend_lens: list[int],
    prefix_lens: list[int],
    chunk_size: int,
    num_householder: int,
    cache_indices: torch.Tensor,
    track_dst: torch.Tensor,
) -> GDPTrackPlan:
    """Ported from upstream PR 59465 ``build_gdp_track_plan``; the two split-pass
    ``cu_seqlens`` tables carry the expanded (``* n``) offsets the prefill needs,
    so a split extend still builds one tensor per pass instead of one per layer."""
    device = cache_indices.device

    def rows_tensor(rows: list[int]) -> Optional[torch.Tensor]:
        return torch.tensor(rows, dtype=torch.int64).to(device) if rows else None

    def slots(rows):
        idx = rows_tensor(rows)
        if idx is None:
            return None, None
        return cache_indices.index_select(0, idx), track_dst.index_select(0, idx)

    starts = [0]
    for length in extend_lens:
        starts.append(starts[-1] + length)
    pre, post, split = [], [], {}
    for row in track_rows:
        cut = gdp_track_aligned_len(track_seqlens[row], prefix_lens[row], chunk_size)
        if cut <= 0:
            pre.append(row)
        elif cut >= extend_lens[row]:
            post.append(row)
        else:
            split[row] = cut

    first_tokens = first_cu = second_tokens = second_cu = None
    if split:
        first, first_lens, second, second_lens = [], [], [], []
        for row, length in enumerate(extend_lens):
            cut = split.get(row, length)
            first.append(torch.arange(starts[row], starts[row] + cut))
            first_lens.append(cut)
            if row in split:
                second.append(torch.arange(starts[row] + cut, starts[row + 1]))
                second_lens.append(length - cut)

        def cu(lens):
            return torch.tensor([0] + lens, dtype=torch.int32).cumsum(0).to(device)

        first_tokens = torch.cat(first).to(device)
        # Kernel-ready: one expanded tensor per split pass, reused by every layer.
        first_cu = gdp_expand_cu_seqlens(cu(first_lens), num_householder)
        second_tokens = torch.cat(second).to(device)
        second_cu = gdp_expand_cu_seqlens(cu(second_lens), num_householder)
    split_rows = list(split)
    pre_src, pre_dst = slots(pre)
    post_src, post_dst = slots(post)
    split_src, split_dst = slots(split_rows)
    return GDPTrackPlan(
        pre_src=pre_src,
        pre_dst=pre_dst,
        post_src=post_src,
        post_dst=post_dst,
        first_tokens=first_tokens,
        first_cu_seqlens=first_cu,
        split_src=split_src,
        split_dst=split_dst,
        second_tokens=second_tokens,
        second_cu_seqlens=second_cu,
    )


# ==============================================================================
# Backend
# ==============================================================================


def _reject_irregular_verify(forward_batch: ForwardBatch) -> None:
    """Refuse verify trees that cannot use the fixed-chain recurrence plan."""
    if not forward_batch.forward_mode.is_target_verify():
        return
    spec = getattr(forward_batch, "spec_info", None)
    # Older compatible inputs have only topk (or no tree metadata).  Their
    # existing topk/shape guards still apply; an explicit tree_topk is authoritative.
    tree_topk = getattr(spec, "tree_topk", 1)
    if tree_topk != 1:
        raise NotImplementedError(
            "Mistral 5 GDP target-verify supports fixed chain drafts only; "
            f"irregular NGRAM/tree metadata has tree_topk={tree_topk!r}."
        )


class Mistral5GDPAttnBackend(MambaAttnBackendBase):
    """Attention backend for Mistral 5's Gated Delta Product layers.

    Constructor, attribute names and the ``forward_decode`` / ``forward_extend``
    shapes follow upstream PR 59465's ``GDPAttnBackend`` so the model file and
    the registry see one contract; only the kernels underneath differ (FLA
    ``n*T`` reduction instead of FlashInfer Cake / cuDNN, which are SM90/SM100
    parts). Upstream's ``forward_extend(linear_attn_output=...)`` out-param is
    not part of this base's API -- ``unified_linear_attention_with_output``
    copies the returned tensor -- so it is dropped here.
    """

    needs_cpu_seq_lens: bool = False
    # No fused PDL decode-prep kernel in this module; see the module docstring.
    supports_mistral5_fused_gdp: bool = False
    # The mixer clamps `a` for bounded decay (Mistral5GDPMixer._clamp_decay_input)
    # because no prefill kernel here fuses the clamp.
    handles_extend_decay_clamp: bool = False

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        text_config = model_runner.model_config.hf_text_config
        self.num_householder = int(text_config.gdp_num_householder)
        # Resolve the launch topology once, outside capture. CPU/unit runners
        # may not have a distributed context; retaining the old TP1 gate there
        # keeps their FLA path unchanged. A real TP2 launch must prove the
        # complete native topology before it can use the local-head kernels.
        fallback_parallel = getattr(model_runner, "ps", None)
        parallel = fallback_parallel
        try:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            attn_tp_size = int(parallel.attn_tp_size)
        except Exception:
            parallel = fallback_parallel
            try:
                attn_tp_size = int(getattr(parallel, "attn_tp_size", 1))
            except Exception:
                attn_tp_size = 1
        self.native_tp2 = (
            attn_tp_size == 2
            and _native_tp2_topology(parallel)
            and _native_tp2_config(text_config)
        )
        self.fused_decode_heads_are_local = int(
            text_config.gdp_num_heads
        ) == _FUSED_DECODE_HEADS and (attn_tp_size == 1 or self.native_tp2)
        self.gdp_num_global_heads = int(text_config.gdp_num_heads)
        self.gdp_num_local_heads = self.gdp_num_global_heads // attn_tp_size
        self.conv_states_shape = (
            model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape
        )
        # Scratch row of each verify batch row (request slot i owns row i).
        from sglang.srt.layers.attention.linear.utils import (
            build_verify_intermediate_state_indices,
        )

        self.verify_intermediate_state_indices = (
            build_verify_intermediate_state_indices(
                self.req_to_token_pool.size, model_runner.device
            )
        )
        # Leaner target-verify conv staging (below) is proven only on the
        # positively identified Nano config -- the same discriminator the BF16
        # GEMV screens with -- at the admitted local head count, with
        # an int32 scratch-row table, on CUDA row state sitting on an SM120
        # device. All of it is static: it resolves once here, off the hot path,
        # through the cached is_sm120 query and the row tensor's own device --
        # NOT _gdp_gemv_device_ok, whose scratch prealloc belongs to that GEMV
        # alone, and not model_runner.device, which is the server-args STRING.
        # The draft width, rank (a sharded head layout declines), input layout
        # and dtype are cheap per-forward facts.
        from sglang.srt.utils.common import is_sm120

        self.verify_lean_staging = (
            _nano_bf16_gemv_config(text_config)
            and self.fused_decode_heads_are_local
            and self.verify_intermediate_state_indices.dtype is torch.int32
            and model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].is_cuda
            and is_sm120()
        )
        self.track_plan: Optional[GDPTrackPlan] = None
        # Per-forward expanded varlen offsets (see gdp_expand_cu_seqlens).
        self.prefill_cu: Optional[torch.Tensor] = None

    # -- metadata -------------------------------------------------------------

    def _layer_dims(self, layer: RadixLinearAttention) -> dict:
        return dict(
            num_householder=self.num_householder,
            num_heads=layer.num_v_heads,
            head_k_dim=layer.head_k_dim,
            head_v_dim=layer.head_v_dim,
        )

    def _state_rows(
        self, layer: RadixLinearAttention
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """This layer's conv / recurrent pool rows, in the layout prefill and
        decode can update in place (see the module docstring). Checked before the
        conv runs, so an unsupported layout never mutates half of the state."""
        layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states, ssm_states = layer_cache.conv[0], layer_cache.temporal
        if not conv_states.is_contiguous() or not ssm_states.is_contiguous():
            raise NotImplementedError(
                "Mistral5GDPAttnBackend prefill/decode need a contiguous mamba state "
                "pool: chunk_gated_delta_rule and fused_recurrent_gated_delta_rule_"
                "update are @input_guard-wrapped and .contiguous() their arguments, "
                "so a page-major / unified-memory envelope would take the in-place "
                "state update into a copy. Call the kernels' *_fwd entry points "
                "(they take stride_h0_source), or gather/scatter as GDNAttnBackend "
                "does. Target verify is unaffected."
            )
        return conv_states, ssm_states

    def _refresh_prefill_state(self, forward_batch: ForwardBatch) -> bool:
        """Drop last forward's per-forward state and, for an extend batch, rebuild
        the expanded offsets from THIS forward's metadata (a replay refreshes the
        static ``query_start_loc`` in place, so the value is re-read every time).
        Returns whether an extend track plan may be built."""
        self.track_plan = None
        self.prefill_cu = None
        mode = forward_batch.forward_mode
        extend = mode.is_extend() and not mode.is_target_verify()
        if extend:
            self.prefill_cu = gdp_expand_cu_seqlens(
                self.forward_metadata.query_start_loc, self.num_householder
            )
        return extend

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        _reject_irregular_verify(forward_batch)
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        self._refresh_prefill_state(forward_batch)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        _reject_irregular_verify(forward_batch)
        super().init_forward_metadata(forward_batch)
        if not self._refresh_prefill_state(forward_batch):
            return
        metadata = self.forward_metadata
        if metadata.has_mamba_track_mask:
            # Same destination table the GDN backend builds (the physical track
            # slots of the tracked rows) -- the conv window snapshot writes it.
            metadata.mamba_track_mask_indices = forward_batch.mamba_track_mask.nonzero(
                as_tuple=True
            )[0]
            metadata.conv_states_mask_indices = forward_batch.mamba_track_indices[
                metadata.mamba_track_mask_indices
            ]
        if self.is_draft_worker or not metadata.has_mamba_track_mask:
            return
        # The base's chunk-boundary tracking (track_ssm_h_*) indexes the FLA
        # chunk grid of an *unexpanded* sequence and so cannot be used here;
        # the plan below snapshots at any aligned offset instead.
        mask = forward_batch.mamba_track_mask.tolist()
        self.track_plan = build_gdp_track_plan(
            track_rows=[i for i, tracked in enumerate(mask) if tracked],
            track_seqlens=forward_batch.mamba_track_seqlens.tolist(),
            extend_lens=forward_batch.extend_seq_lens_cpu,
            prefix_lens=forward_batch.extend_prefix_lens_cpu,
            chunk_size=_mamba_cache_chunk_size(),
            num_householder=self.num_householder,
            cache_indices=metadata.mamba_cache_indices,
            track_dst=forward_batch.mamba_track_indices,
        )

    # -- decode ---------------------------------------------------------------

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        _, causal_conv1d_update = _conv_kernels()
        conv_states, ssm_states = self._state_rows(layer)
        cache_indices = self.forward_metadata.mamba_cache_indices

        mixed = causal_conv1d_update(
            mixed_qkv,
            conv_states,
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=cache_indices,
        )
        query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))
        out = _fused_gdp_decode(
            self.num_householder,
            self.fused_decode_heads_are_local
            and (not self.native_tp2 or layer.num_v_heads == self.gdp_num_local_heads),
            query,
            key,
            value,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            ssm_states,
            cache_indices,
        )
        if out is None:
            alpha, beta = gdp_gates(
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                a=a,
                b=b,
                num_householder=self.num_householder,
            )
            out = gdp_recurrent_step(
                query=query,
                key=key,
                value=value,
                alpha=alpha,
                beta=beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
            )
        self._track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
        )
        return out.unsqueeze(0)

    # -- prefill / chunked continuation ---------------------------------------

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_target_verify():
            return self._forward_target_verify(
                layer, forward_batch, mixed_qkv, a, b
            ).unsqueeze(0)
        if mixed_qkv.shape[0] == 0:
            return mixed_qkv.new_empty((1, 0, layer.num_v_heads, layer.head_v_dim))
        causal_conv1d_fn, _ = _conv_kernels()
        metadata = self.forward_metadata
        plan = self.track_plan
        conv_states, ssm_states = self._state_rows(layer)
        cache_indices = metadata.mamba_cache_indices
        query_start_loc = metadata.query_start_loc

        if plan is not None:
            # The conv window ending at each snapshot point, from raw inputs,
            # taken BEFORE causal_conv1d_fn rolls the live windows forward.
            conv_states[metadata.conv_states_mask_indices] = mixed_qkv[
                metadata.track_conv_indices
            ].transpose(1, 2)
            if plan.pre_src is not None:
                # T == 0: no extend token precedes the snapshot, so the window is
                # the incoming one, read before causal_conv1d_fn updates it.
                conv_states[plan.pre_dst] = conv_states[plan.pre_src]
        mixed = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            layer.conv_weights,
            layer.bias,
            activation=layer.activation,
            conv_states=conv_states,
            has_initial_state=forward_batch.extend_prefix_lens > 0,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
        ).transpose(0, 1)[: mixed_qkv.shape[0]]
        query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))
        alpha, beta = gdp_gates(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            a=a,
            b=b,
            num_householder=self.num_householder,
        )
        if plan is not None and plan.pre_src is not None:
            # T == 0: the snapshot is the incoming state.
            ssm_states[plan.pre_dst] = ssm_states[plan.pre_src]
        if plan is None or plan.first_tokens is None:
            out = self._prefill(
                query,
                key,
                value,
                alpha,
                beta,
                ssm_states,
                cache_indices,
                # One tensor for every GDP layer of this batch; fall back to
                # building it here if the metadata hook did not run.
                (
                    self.prefill_cu
                    if self.prefill_cu is not None
                    else gdp_expand_cu_seqlens(query_start_loc, self.num_householder)
                ),
            )
        else:
            out = self._prefill_split(
                query, key, value, alpha, beta, ssm_states, cache_indices, plan
            )
        if plan is not None and plan.post_src is not None:
            # T == len: the snapshot is the final state.
            ssm_states[plan.post_dst] = ssm_states[plan.post_src]
        return out.unsqueeze(0)

    def _prefill(
        self, query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens
    ) -> torch.Tensor:
        return gdp_prefill_fla_3t(
            query=query,
            key=key,
            value=value,
            alpha=alpha,
            beta=beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            cu_seqlens=cu_seqlens,
        )

    def _prefill_split(
        self, query, key, value, alpha, beta, ssm_states, cache_indices, plan
    ) -> torch.Tensor:
        """Two prefill passes so the state at an unaligned track boundary is the
        live slot's state at the end of pass 1 (upstream PR 59465 layout, with
        its single-request slice fast path folded into the general one)."""
        beta = beta.view(query.shape[0], self.num_householder, -1)

        def run(tokens, slots, cu_seqlens):
            return self._prefill(
                query.index_select(0, tokens),
                key.index_select(0, tokens),
                value.index_select(0, tokens),
                alpha.index_select(0, tokens),
                beta.index_select(0, tokens).flatten(0, 1),
                ssm_states,
                slots,
                cu_seqlens,
            )

        out = query.new_empty(query.shape[0], value.shape[2], value.shape[3])
        out[plan.first_tokens] = run(
            plan.first_tokens, cache_indices, plan.first_cu_seqlens
        )
        ssm_states[plan.split_dst] = ssm_states[plan.split_src]
        out[plan.second_tokens] = run(
            plan.second_tokens, plan.split_src, plan.second_cu_seqlens
        )
        return out

    # -- target verify (MTP, chain drafts only) --------------------------------

    def _forward_target_verify(self, layer, forward_batch, mixed_qkv, a, b):
        _reject_irregular_verify(forward_batch)
        _, _, fused_recurrent = _fla_kernels()
        _, causal_conv1d_update = _conv_kernels()
        metadata = self.forward_metadata
        spec = forward_batch.spec_info
        if self.topk > 1 or metadata.retrieve_parent_token is not None:
            # The parent-link buffer is the tree signal once verify runs, but the
            # base leaves it None on a dummy warmup with topk > 1
            # (hybrid_linear_attn_backend.py:214-221), so trust the config too.
            raise NotImplementedError(
                "Mistral5GDPAttnBackend verify supports chain drafts (topk=1) only."
            )
        if getattr(spec, "ragged_verify_layout", None) is not None:
            raise NotImplementedError(
                "Mistral5GDPAttnBackend verify needs a uniform draft_token_num; the "
                "ragged verify layout gives each request its own verify length."
            )
        layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        intermediate = layer_cache.intermediate_ssm
        if intermediate is None:
            raise NotImplementedError(
                "GDP target verify needs the pool's per-draft-token intermediate_ssm "
                "cache (gdn_mtp_cache_mode=full); ReplaySSM and none-mode protocols "
                "allocate no per-token snapshots for GDP to write."
            )
        num_draft_tokens = spec.draft_token_num
        batch = mixed_qkv.shape[0] // num_draft_tokens
        slots = metadata.mamba_cache_indices[:batch]
        # Scratch row == batch position: the shared commit
        # (scatter_mamba_states_after_mtp_verify -> _fused_mamba_state_scatter_
        # with_mask_kernel) reads src_idx = pid_req. The positional table is the
        # identity up to the pool and clamps rows past it onto the pool's extra
        # discard row, so cuda-graph padding past the pool cannot collide with a
        # live request's scratch row. Fixed-shape indexing only: no nonzero, so
        # this stays capturable.
        rows_i32 = self.verify_intermediate_state_indices[:batch]
        # Same for the conv history: _causal_conv1d_update_kernel stores the
        # rolled window unconditionally once it is past its PAD_SLOT_ID early
        # return (causal_conv1d_triton STEP 2), so handing it the live pool row
        # would advance every request's window by the whole draft -- and the
        # shared commit skips rows whose accepted step is < 0, which would leave
        # that request with a rolled window on top of an old recurrent state.
        # Gather the batch's windows into compact local rows instead; rows with
        # no live slot keep the kernel's own PAD_SLOT_ID skip, so neither the
        # window nor its snapshot is written. Fixed shapes throughout, and the
        # sentinel comes from the base (``self.pad_slot_id``).
        # The lean staging is only taken on the eligible path: the proven
        # uniform W4 chain (ragged layouts and trees were refused above), the
        # local head layout (24 at TP1, 12 at exact native TP2), int32 indices
        # and a BF16 CUDA row block of unit channel stride. TP2 also proves the
        # 8,448-channel conv view and its 9,280-row parent (or an already packed
        # contiguous handoff). Every other step keeps the original gather,
        # table-built conv rows and empty_like(x) output.
        tp2_lean_layout = self.native_tp2 and (
            layer.num_v_heads == 12
            and layer.head_v_dim == 64
            and layer.head_k_dim == 128
            and layer.conv_weights.shape[0] == 8448
            and layer.conv_weights.shape[-1] == 4
            and mixed_qkv.dim() == 2
            and mixed_qkv.shape[1] == 8448
            and mixed_qkv.stride(1) == 1
            and mixed_qkv.stride(0) in (9280, 8448)
        )
        lean = (
            self.verify_lean_staging
            and num_draft_tokens == 4
            and layer.num_v_heads == self.gdp_num_local_heads
            and slots.dtype is torch.int32
            and mixed_qkv.is_cuda
            and mixed_qkv.dtype is torch.bfloat16
            and mixed_qkv.stride(1) == 1
            and (not self.native_tp2 or tp2_lean_layout)
        )
        if lean:
            # Advanced indexing takes int32 directly: gather the batch's
            # windows with one clamp, no int64 round-trip, and the gather
            # copy keeps the live pool rows untouched either way.
            conv_windows = layer_cache.conv[0][slots.clamp_min(0)]
        else:
            # A strided handoff that finds an ineligible backend (the slot
            # table's dtype, say) still gets the ordinary packed verify
            # input: .contiguous() on the packed block the mixer hands out
            # by default returns that tensor itself.
            mixed_qkv = mixed_qkv.contiguous()
            conv_windows = layer_cache.conv[0][slots.to(torch.long).clamp(min=0)]
        # conv_state_indices are rows of THAT gathered copy (compact batch
        # position, PAD_SLOT_ID where the slot is not live) -- never the
        # physical pool slot. While the batch fits inside the pool the
        # positional table is exactly that range; past the pool its rows
        # collapse onto the shared discard row, so the compact rows are
        # built from the batch instead -- as they are for every non-lean step.
        if lean and batch <= self.req_to_token_pool.size:
            conv_local = torch.where(slots >= 0, rows_i32, self.pad_slot_id)
        else:
            conv_local = torch.where(
                slots >= 0,
                torch.arange(batch, device=slots.device, dtype=slots.dtype),
                torch.full_like(slots, self.pad_slot_id),
            )
        # The conv reads x through explicit strides and writes through out's,
        # so the lean handoff may feed it the strided in_proj row view
        # directly, and a fresh token-major out= keeps the result's layout
        # (contiguous [batch * draft, conv_dim] once transposed back) equal
        # for x contiguous or strided. Non-lean steps pass out=None, i.e.
        # the kernel's original empty_like(x).
        conv_out = (
            mixed_qkv.new_empty(batch, num_draft_tokens, mixed_qkv.shape[-1])
            if lean
            else None
        )
        mixed = causal_conv1d_update(
            mixed_qkv.view(batch, num_draft_tokens, -1).transpose(1, 2),
            conv_windows,
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=conv_local,
            intermediate_conv_window=layer_cache.intermediate_conv_window[0],
            intermediate_state_indices=rows_i32.to(torch.int32),
            out=None if conv_out is None else conv_out.transpose(1, 2),
        ).transpose(1, 2)
        dims = self._layer_dims(layer)
        num_heads, head_v_dim = dims["num_heads"], dims["head_v_dim"]
        n = self.num_householder
        query, key, value = gdp_split_conv_output(
            mixed.reshape(mixed_qkv.shape[0], -1), **dims
        )
        # One SM120 launch walks the whole draft chain, gates included, and writes
        # the per-token states straight into the positional scratch below. What it
        # declines -- any other draft width, block layout, pool or scratch dtype,
        # a sharded head layout, a machine without the kernel -- runs the FLA loop
        # after this, which is the correctness-first path of every other shape.
        fused = _fused_gdp_verify(
            n,
            num_draft_tokens,
            self.fused_decode_heads_are_local
            and (not self.native_tp2 or layer.num_v_heads == self.gdp_num_local_heads),
            query,
            key,
            value,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            layer_cache.temporal,
            slots,
            rows_i32,
            intermediate,
        )
        if fused is not None:
            return fused.reshape(mixed_qkv.shape[0], num_heads, head_v_dim)
        # Only the FLA fallback's snapshot write needs int64 rows; convert here,
        # after the conv fed the kernel the int32 table as-is (a no-op on the
        # int32 scratch table, the original tensor on any other).
        rows = rows_i32.to(torch.int64)
        alpha, beta = gdp_gates(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            a=a,
            b=b,
            num_householder=n,
        )
        # (batch-major, draft-minor) token order, same as mixed_qkv's rows.
        query = query.view(batch, num_draft_tokens, num_heads, -1)
        key = key.view(batch, num_draft_tokens, *key.shape[1:])
        value = value.view(batch, num_draft_tokens, *value.shape[1:])
        alpha = alpha.view(batch, num_draft_tokens, num_heads)
        beta = beta.view(batch, num_draft_tokens, n, num_heads)
        out = torch.empty(
            (batch, num_draft_tokens, num_heads, head_v_dim),
            dtype=mixed_qkv.dtype,
            device=mixed_qkv.device,
        )
        # Verify reads the live state and snapshots every draft token instead of
        # updating the live pool row: whatever the commit does not accept simply
        # never happens, an inactive row (negative slot) keeps its own state, and
        # a strided envelope pool is fine because nothing is written in place.
        state = layer_cache.temporal[slots.to(torch.long).clamp(min=0)].float()
        # ponytail: one recurrent launch + one snapshot copy per draft token, on a
        # gathered state copy. Upgrade path: the SM120 fused chain kernel above, one
        # launch for a four-token chain; anything wider (or any other geometry) is
        # what this loop is for.
        for step in range(num_draft_tokens):
            q_exp, k_exp, v_exp, g_exp, b_exp = gdp_expand_to_gdn(
                query[:, step],
                key[:, step],
                value[:, step],
                alpha[:, step],
                beta[:, step].reshape(batch * n, num_heads),
            )
            o, state = fused_recurrent(
                q=q_exp.view(batch, n, num_heads, -1),
                k=k_exp.view(batch, n, num_heads, -1),
                v=v_exp.view(batch, n, num_heads, head_v_dim),
                g=g_exp.view(batch, n, num_heads),
                beta=b_exp.view(batch, n, num_heads),
                scale=dims["head_k_dim"] ** -0.5,
                initial_state=state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            out[:, step] = o[:, n - 1]
            intermediate[rows, step] = state.to(intermediate.dtype)
        return out.reshape(mixed_qkv.shape[0], num_heads, head_v_dim)


# ==============================================================================
# Mixer (model side): imported by sglang.srt.models.mistral5
# ==============================================================================


def _mamba_cache_chunk_size() -> int:
    from sglang.srt.runtime_context import mamba_cache_chunk_size

    return mamba_cache_chunk_size()


class _Conv1dWeight(nn.Module):
    """Holds the packed depthwise conv weight [V_0..V_{n-1}, K_0..K_{n-1}, Q]."""

    def __init__(self, conv_dim: int, kernel: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(conv_dim, 1, kernel))


def _gdp_dims(config: PretrainedConfig) -> tuple[int, int, int]:
    """(value_dim, key_dim, conv_dim) at full (unsharded) width. The helpers live
    in the Mistral 5 config module (W1); imported lazily so this module can be
    loaded without the model/config graph."""
    from sglang.srt.configs.mistral5 import (
        mistral5_gdp_conv_dim,
        mistral5_gdp_key_dim,
        mistral5_gdp_value_dim,
    )

    return (
        mistral5_gdp_value_dim(config),
        mistral5_gdp_key_dim(config),
        mistral5_gdp_conv_dim(config),
    )


def gdp_in_proj_blocks(config: PretrainedConfig) -> list[tuple[int, int]]:
    """Packed in_proj full-size row blocks as (rows, num_householder)."""
    n = config.gdp_num_householder
    heads = config.gdp_num_heads
    value_dim, key_dim, _ = _gdp_dims(config)
    return [
        (value_dim, 1),  # wo_gate (z)
        (n * value_dim, n),  # wv (V_0..V_{n-1})
        (n * key_dim, n),  # wk (K_0..K_{n-1})
        (key_dim, 1),  # wq (Q)
        (n * heads, n),  # w_beta (b_0..b_{n-1})
        (heads, 1),  # w_decay (a)
    ]


# ==============================================================================
# The mixer projections on the resident BF16 skinny GEMV
# ==============================================================================

#: Row limit of the resident donor GEMV (its own ``assert M <= 16``; the draft MTP
#: entry fusion names the same number ``_GEMV_DONOR_MAX_M``). Wider steps keep the
#: original linear, so the batch stays correct through all 128 physical rows a
#: decode or verify step can carry.
_GEMV_MAX_ROWS = 16

#: The projections the accelerator may take. Screening one out is an edit here, so
#: the two GEMMs are measured independently; nothing below assumes which one pays.
_GEMV_PROJECTIONS = frozenset(("in_proj", "out_proj"))

#: The fixed [N, K] contracts: Nano TP1 and the separately audited native TP2
#: physical shapes. TP2 has 9,264 logical local rows plus 16 padding rows;
#: its output weight is row-parallel [3072, 768]. These literals, rather than
#: dimensions derived from a config, keep partial and unrelated variants out.
_GEMV_SHAPES = {"in_proj": (18528, 3072), "out_proj": (3072, 1536)}
_GEMV_TP2_SHAPES = {"in_proj": (9280, 3072), "out_proj": (3072, 768)}

#: Per-device answer to "exact SM120, and the donor's shared split-K scratch and
#: scale of one exist", resolved once per device outside a stream capture (see
#: :func:`_gdp_gemv_device_ok`). Nothing looks at the GPU at import.
_GEMV_DEVICE_READY: dict = {}


def _nano_bf16_gemv_config(config) -> bool:
    """Whether *config* is positively Mistral 5 Nano.

    The score-space router is what separates Nano from Flash's logit-space routing
    (``models/mistral5.py``'s ``_routed_side_stream`` keys the same field) and the
    unbounded decay is the Nano-only gate math this module already assumes. A config
    that does not carry both fields -- a fake, or an export that is not Mistral 5 --
    is not identified, so it keeps its original linear.
    """
    return (
        getattr(config, "moe_router_bias_space", None) == "score"
        and getattr(config, "gdp_decay_lower_bound", 0.0) is None
    )


def _native_tp2_topology(parallel) -> bool:
    """Whether attention TP2 is the world's plain two-rank TP2 launch.

    RowParallelLinear reduces on the world TP group, while the GDP weights are
    sharded on the attention group. Those groups are interchangeable only when
    their ranks and every other parallel mode match the native TP2 launch.
    """
    try:
        parallel_config = parallel.config
        split_sizes = (
            parallel.pp_size,
            parallel.moe_ep_size,
            parallel.attn_cp_size,
            parallel.attn_dcp_size,
            parallel.attn_dp_size,
            parallel.moe_dp_size,
            parallel_config.dp_size,
            parallel_config.dwdp_size,
            parallel_config.pp_size,
            parallel_config.ep_size,
            parallel_config.moe_dp_size,
            parallel_config.attn_cp_size,
            parallel_config.dcp_size,
        )
        return (
            parallel.world_size == 2
            and parallel.tp_size == 2
            and parallel.attn_tp_size == 2
            and parallel.world_rank == parallel.tp_rank
            and parallel.tp_rank in (0, 1)
            and parallel.attn_tp_rank == parallel.tp_rank
            and all(size == 1 for size in split_sizes)
            and parallel_config.enable_dp_attention is False
        )
    except Exception:
        return False


def _native_tp2_config(config) -> bool:
    """The exact Nano global geometry admitted for the TP2 fast paths."""
    return (
        _nano_bf16_gemv_config(config)
        and getattr(config, "hidden_size", None) == 3072
        and getattr(config, "gdp_num_heads", None) == 24
        and getattr(config, "gdp_num_groups", None) == 24
        and getattr(config, "gdp_num_householder", None) == 3
        and getattr(config, "gdp_key_head_dim", None) == 128
        and getattr(config, "gdp_head_dim", None) == 64
        and getattr(config, "gdp_conv_kernel", None) == 4
    )


def _gdp_gemv_device_ok(device: torch.device) -> bool:
    """Whether the donor GEMV may launch on *device* without allocating shared state.

    ``bf16_gemv`` needs the donor's split-K scratch and a device-resident scale of
    one, and it allocates both lazily. Neither may come from a graph's private pool:
    the scratch has to outlive every graph that replays into it, and the scale of one
    has no capture guard of its own, so it would be captured into the first graph and
    dereferenced by every later one -- which matters even when a previous revision
    already left the workspace here. So decline while this stream is capturing
    (instead of trusting ``prealloc``'s narrower guard, which only fires for a missing
    workspace) and resolve the rest on the current device, whose stream is the one
    being asked about. Any other failure of the donor's own ``prealloc`` is a real
    CUDA failure and propagates rather than being swallowed into a silent fallback; a
    decline is not cached, so the next eager step resolves it. The graph runner warms
    every shape before capturing it, so the scratch exists before any GDP graph can
    bake the kernel in, and an answer costs one dict lookup per call after that.
    """
    ready = _GEMV_DEVICE_READY.get(device)
    if ready is not None:
        return ready
    index = device.index if device.index is not None else torch.cuda.current_device()
    if torch.cuda.current_device() != index:
        return False
    if torch.cuda.get_device_capability(index) != (12, 0):
        _GEMV_DEVICE_READY[device] = False  # an architecture refusal is permanent
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    from sglang.srt.layers.quantization.w8a16_gemv import prealloc

    prealloc(device)
    _GEMV_DEVICE_READY[device] = True
    return True


def _gdp_gemv_supported(
    projection: str,
    shapes: dict[str, tuple[int, int]],
    linear: nn.Module,
    x: torch.Tensor,
    forward_mode,
    *,
    skip_all_reduce: bool = False,
) -> bool:
    """Whether *projection* may run ``bf16_gemv(x, linear.weight)`` on this step.

    Checks, all before anything launches and none of them on the GPU:

    * the projection is screened in *and* this mixer's geometry is one of the
      fixed :data:`_GEMV_SHAPES` (TP1) or :data:`_GEMV_TP2_SHAPES` (exact native
      TP2) contracts, so any other variant, partial or fake config -- which leaves
      the dict empty -- stops on this first line without even reading the batch,
      with both original linear calls untouched; the weight is then matched
      against the same literals.
    * the physical row count, ``x.shape[0]``, CUDA-graph padding included (the helper
      has no row skip: padded rows are computed into the fresh output and discarded,
      exactly as the linear computes them today) is inside :data:`_GEMV_MAX_ROWS`, and
      the live forward mode is one of the two proven skinny steps -- ordinary decode or
      target verify. That excludes prefill and any short chunked continuation, mixed
      chunks, an idle worker and draft extend; ``skip_all_reduce`` excludes the
      sequence-parallel entry point, where the caller reduces this partial itself.
    * BF16 activations whose width is that shape's K, against a bias-free BF16
      [N, K]-contiguous weight, on a linear still carrying the plain
      ``UnquantizedLinearMethod`` *class* (resolved lazily, after the cheap checks
      above and before any device query): an altered or quantized method can keep
      BF16 weights of these shapes and still change what the module's forward
      returns, and this bypass skips that forward. TP1 has no collective. Native
      TP2 permits only the plain row-parallel output case: the local GEMV result
      is allocated in RowParallelLinear's symmetric-memory context and reduced
      once on the world TP group; gather, alternate reduction and caller-owned
      partial cases keep the original linear.
    * one colocated CUDA device, exact SM120, with the donor's shared scratch present
      (:func:`_gdp_gemv_device_ok`). Nothing else on this box can be inside a split-K
      launch of that scratch: the split-K GEMVs are forward-stream only, because the
      shortcut-MoE routed branch that overlaps on the side stream deliberately carries
      no shared scratch (``models/mistral5.py``, ``_fork_routed``) and GDP layers have
      no other concurrent linear.
    """
    if projection not in _GEMV_PROJECTIONS or projection not in shapes:
        return False
    if not (forward_mode.is_decode() or forward_mode.is_target_verify()):
        return False
    if len(x.shape) != 2 or not 1 <= x.shape[0] <= _GEMV_MAX_ROWS:
        return False
    rows, k = shapes[projection]
    if x.dtype is not torch.bfloat16 or x.shape[1] != k or x.stride(1) != 1:
        return False
    weight = getattr(linear, "weight", None)
    if (
        weight is None
        or len(weight.shape) != 2
        or tuple(weight.shape) != (rows, k)
        or weight.dtype is not torch.bfloat16
        or weight.stride(0) != k
        or weight.stride(1) != 1
    ):
        return False
    device = x.device
    if device.type != "cuda" or getattr(weight, "device", None) != device:
        return False
    tp_size = getattr(linear, "tp_size", 0)
    if shapes == _GEMV_SHAPES:
        if tp_size != 1:
            return False
    elif shapes == _GEMV_TP2_SHAPES:
        if tp_size != 2:
            return False
    else:
        return False
    # A column-parallel gather is part of the original forward. In particular,
    # do not replace it with a rank-local GEMV/FP8 result and lose that gather.
    if (
        getattr(linear, "gather_output", False)
        or not getattr(linear, "input_is_parallel", True)
        or getattr(linear, "bias", None) is not None
    ):
        return False
    if projection == "out_proj":
        if skip_all_reduce or getattr(linear, "use_decode_attn_tp", False):
            return False
        if tp_size == 2:
            if not getattr(linear, "reduce_results", True) or getattr(
                linear, "use_dp_attention_reduce", False
            ):
                return False
            try:
                from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce

                if should_skip_mlp_all_reduce():
                    return False
                if forward_mode.is_target_verify():
                    from sglang.srt.runtime_context import get_exec

                    if get_exec().comm.enable_quant_communications:
                        return False
            except Exception:
                # Without the published reduction flags, keep the linear's own
                # semantics rather than guessing whether it should reduce.
                return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(getattr(linear, "quant_method", None), UnquantizedLinearMethod):
        return False
    return _gdp_gemv_device_ok(device)


def _gdp_fp8_source_weight_ok(weight: torch.Tensor) -> bool:
    """Whether ``prepare_in_proj`` may take this source weight at all.

    The dense strided / non-nested / BF16 / exact TP1 [18528, 3072] or TP2
    [9280, 3072] / row-major (3072, 1) screen that ``split_in_proj_weight``
    enforces, run here on the
    ACTUAL weight before any quantizing is attempted, so a Nano run in another
    dtype (``--dtype float16``) or a transposed/sliced source declines to the
    untouched BF16 path instead of hitting that helper's load-time ValueError.
    What passes and then fails inside the quantizer is a real error and stays
    visible -- nothing here is wrapped in try/except.
    """
    return (
        weight.layout is torch.strided
        and not weight.is_nested
        and weight.dtype is torch.bfloat16
        and weight.dim() == 2
        and tuple(weight.shape) in ((18528, 3072), (9280, 3072))
        and weight.stride() == (3072, 1)
    )


#: Routes whose successful dispatch has already been evidenced once this boot
#: (see :func:`_log_gdp_dispatch`). A plain set: no counters, no state machine.
_DISPATCH_LOGGED: set = set()


def _log_gdp_dispatch(route: str, rows: int) -> None:
    """Log the first successful FP8 input dispatch outside graph capture.

    The narrow FP8 bulk shares the ``_w8a16_gemv_kernel`` profiler name
    with the BF16 path, so the name alone cannot distinguish the two.
    """
    if route in _DISPATCH_LOGGED or torch.cuda.is_current_stream_capturing():
        return  # in capture: say nothing and do not mark; the next eager step tells
    _DISPATCH_LOGGED.add(route)
    logger.info(
        "Mistral 5 GDP: first successful %s dispatch (rows=%d); "
        "later dispatches of this route are silent",
        route,
        rows,
    )


class Mistral5GDPMixer(nn.Module):
    """Gated Delta Product (num_householder=3) mixer for Mistral5GDPAttnBackend.

    Attribute names, the packed ``in_proj`` layout and the weight-loading slice
    tables are upstream PR 59465's; the differences are the ones the 3.3.1 layer
    API forces (explicit ``tp_rank``/``tp_size`` instead of ``parallel_group``,
    ``lower_bound`` set on the attention module after construction) plus lazy
    kernel imports.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[object],
        prefix: str,
    ):
        super().__init__()
        # Lazy: keeps this module importable (and the mixer constructible)
        # without pulling the kernel graph at import time.
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled
        from sglang.srt.layers.linear import (
            ColumnParallelLinear,
            RowParallelLinear,
        )
        from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.utils import add_prefix

        del quant_config  # All GDP projections are pure BF16 in Nano and Flash.
        n = config.gdp_num_householder
        parallel = get_parallel()
        tp_size = parallel.attn_tp_size
        tp_rank = parallel.attn_tp_rank
        self.native_tp2 = (
            tp_size == 2
            and _native_tp2_topology(parallel)
            and _native_tp2_config(config)
        )
        if config.gdp_num_heads % tp_size != 0:
            raise ValueError(
                f"Mistral 5 GDP heads ({config.gdp_num_heads}) must be divisible by "
                f"attn_tp_size ({tp_size})."
            )
        value_dim, key_dim, conv_dim = _gdp_dims(config)
        self.num_householder = n
        self.global_num_heads = config.gdp_num_heads
        self.num_heads = config.gdp_num_heads // tp_size
        self.key_head_dim = config.gdp_key_head_dim
        self.value_head_dim = config.gdp_head_dim
        self.key_dim = key_dim // tp_size
        self.value_dim = value_dim // tp_size
        self.conv_dim = conv_dim // tp_size
        self.decay_lower_bound: Optional[float] = config.gdp_decay_lower_bound

        # in_proj local rows: [z, V_0..V_{n-1}, K_0..K_{n-1}, Q, b_0..b_{n-1}, a].
        self.split_sizes = [
            self.value_dim,
            self.conv_dim,
            n * self.num_heads,
            self.num_heads,
        ]
        self._in_proj_local_size = sum(self.split_sizes)
        # Pad local rows to a multiple of 32 so FlashInfer's CuTe-DSL
        # WarpSplitK BF16 GEMM (output tiles 16/32) activates on SM103 decode.
        in_proj_padded_local = ((self._in_proj_local_size + 31) // 32) * 32
        self.in_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=in_proj_padded_local * tp_size,
            bias=False,
            quant_config=None,
            tp_rank=tp_rank,
            tp_size=tp_size,
            prefix=add_prefix("in_proj", prefix),
        )
        self.conv1d = _Conv1dWeight(self.conv_dim, config.gdp_conv_kernel)
        # FP32 so the decode kernel reads them in place.
        self.A_log = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        from sglang.kernels.ops.attention.fla.layernorm_gated import (
            RMSNorm as RMSNormGated,
        )

        self.norm = RMSNormGated(
            self.value_dim,
            eps=config.gdp_norm_eps,
            group_size=config.gdp_head_dim,
            norm_before_gate=False,
            activation="swish",
        )
        self.out_proj = RowParallelLinear(
            input_size=value_dim,
            output_size=config.hidden_size,
            bias=False,
            quant_config=None,
            tp_rank=tp_rank,
            tp_size=tp_size,
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("out_proj", prefix),
        )
        self.attn = RadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=self.num_heads,
            num_k_heads=self.num_heads,
            num_v_heads=self.num_heads,
            head_q_dim=config.gdp_key_head_dim,
            head_k_dim=config.gdp_key_head_dim,
            head_v_dim=config.gdp_head_dim,
            conv_weights=self.conv1d.weight.view(self.conv_dim, -1),
            bias=None,
            activation="silu",
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )
        # This base's RadixLinearAttention has no lower_bound argument (it
        # defaults the attribute to None); set it so the backend and the mixer
        # see upstream's contract either way.
        self.attn.lower_bound = self.decay_lower_bound

        # Local row slices inside in_proj.weight and conv1d.weight for loading
        # Mistral 5's separate GDP checkpoint projections.
        v_all = n * self.value_dim
        k_all = n * self.key_dim
        b_all = n * self.num_heads
        o0 = 0
        o1 = o0 + self.value_dim
        o2 = o1 + v_all
        o3 = o2 + k_all
        o4 = o3 + self.key_dim
        o5 = o4 + b_all
        o6 = o5 + self.num_heads
        self._in_proj_slices: dict[str, tuple[int, int, int]] = {
            "wo_gate": (o0, o1, 1),
            "wv": (o1, o2, n),
            "wk": (o2, o3, n),
            "wq": (o3, o4, 1),
            "w_beta": (o4, o5, n),
            "w_decay": (o5, o6, 1),
        }
        self._conv_slices: dict[str, tuple[int, int, int]] = {
            "v_conv1d": (0, v_all, n),
            "k_conv1d": (v_all, v_all + k_all, n),
            "q_conv1d": (v_all + k_all, v_all + k_all + self.key_dim, 1),
        }
        self.register_buffer("_a_upper", None, persistent=False)
        # Match the selected projection contract. TP1 keeps its existing
        # logical-row screen; TP2 checks padded physical rows and additionally
        # needs the exact global config and native topology checked above.
        # Anything else leaves both original linear calls in place.
        this_geometry = {
            "in_proj": (self._in_proj_local_size, config.hidden_size),
            "out_proj": (config.hidden_size, self.value_dim),
        }
        tp2_geometry = dict(
            this_geometry, in_proj=(in_proj_padded_local, config.hidden_size)
        )
        self._gemv_shapes: dict[str, tuple[int, int]] = (
            _GEMV_SHAPES
            if tp_size == 1
            and _nano_bf16_gemv_config(config)
            and this_geometry == _GEMV_SHAPES
            else (
                _GEMV_TP2_SHAPES
                if self.native_tp2 and tp2_geometry == _GEMV_TP2_SHAPES
                else {}
            )
        )
        self._gdp_fp8_in_proj = None
        # The strided verify handoff below (see _forward_projected) is only
        # made once refresh_cached_weights has seen real weights on the selected
        # TP1 or exact native TP2 geometry, on an SM120 device. Until then (meta,
        # or a variant) the handoff stays packed.
        self._verify_lean_staging = False

    def refresh_cached_weights(self) -> None:
        if (
            not self.in_proj.weight.is_meta
            and self.in_proj.weight.shape[0] > self._in_proj_local_size
        ):
            self.in_proj.weight.data[self._in_proj_local_size :].zero_()
        self._prepare_gdp_fp8_in_proj()
        # Cached SM120 query on the loaded projection's own CUDA device, off
        # the hot path; deliberately not _gdp_gemv_device_ok, whose split-K
        # scratch prealloc is that GEMV path's own resource.
        from sglang.srt.utils.common import is_sm120

        self._verify_lean_staging = (
            bool(self._gemv_shapes) and self.in_proj.weight.is_cuda and is_sm120()
        )
        if self.decay_lower_bound is None:
            self._a_upper = None
            return
        clamp_c = -self.decay_lower_bound
        bound = torch.expm1(clamp_c * torch.exp(-self.A_log.detach()))
        upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
        self._a_upper = (upper - self.dt_bias.detach()).to(torch.float32)

    def _in_proj_linear_ok(self) -> bool:
        """The ``in_proj`` source linear's semantics the fast paths bypass.

        Bias-free, plain unquantized, and without a column-output gather. TP2
        also requires the exact native topology selected above; otherwise the
        original linear remains responsible for its gather and rank semantics.
        """
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        tp_size = getattr(self.in_proj, "tp_size", 0)
        return (
            getattr(self.in_proj, "bias", None) is None
            and not getattr(self.in_proj, "gather_output", False)
            and getattr(self.in_proj, "input_is_parallel", True)
            and (tp_size == 1 or (tp_size == 2 and self.native_tp2))
            and isinstance(
                getattr(self.in_proj, "quant_method", None), UnquantizedLinearMethod
            )
        )

    def _prepare_gdp_fp8_in_proj(self) -> None:
        """Build or refresh the FP8 input-projection cache, off any graph capture.

        Run from the model's weight finalization once all six ``in_proj``
        components are loaded and on every later finalize/refresh. Graphs that
        replay an FP8 dispatch hold the addresses of the FIRST prepared
        buffers, so a valid same-device re-finalize quantizes fresh and
        ``copy_`` s into the existing cache instead of reallocating, and a
        refresh that cannot be honored -- inside a capture, another thread's
        current device, a non-SM120 device checked BEFORE any quantizing work
        -- keeps the existing cache rather than silently freeing captured
        storage (the per-call ``supported()`` screen still refuses a device or
        architecture that no longer matches, so a kept cache cannot misdispatch
        across devices; only meta, CPU, screened-out, semantically-changed or
        ineligible-source (dtype/layout/shape, screened HERE before any
        quantizing, so the helper's own ValueError cannot become a finalization
        crash on a merely ineligible weight) sources clear it, and a moved
        weight whose refresh lands on its new current device replaces it rather
        than dispatching stale addresses). Quantizer failures on a weight that
        passes the source screen stay visible: nothing is wrapped in try/except.
        """
        weight = self.in_proj.weight
        if weight.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return  # never pack, and never free captured storage, inside a capture
        if (
            not self._gemv_shapes
            or tuple(weight.shape) != self._gemv_shapes["in_proj"]
            or weight.is_meta
            or weight.device.type != "cuda"
            or not self._in_proj_linear_ok()
            or not _gdp_fp8_source_weight_ok(weight)
        ):
            self._gdp_fp8_in_proj = None
            return
        index = weight.device.index
        if index is None:
            index = torch.cuda.current_device()
        if index != torch.cuda.current_device():
            return  # quantizing would land on another thread's device; keep
        if torch.cuda.get_device_capability(index) != (12, 0):
            return  # SM120-only, and no 114 MB of work for a device that declines
        from sglang.srt.layers.attention.mistral5_gdp_fp8_in_proj import (
            prepare_in_proj,
        )

        fresh = prepare_in_proj(weight)
        prepared = self._gdp_fp8_in_proj
        if prepared is None or prepared.weight.device != weight.device:
            self._gdp_fp8_in_proj = fresh
        else:
            # Same-device re-finalize: fresh bytes into the resident buffers, so
            # every graph replay keeps dereferencing the pointers it captured
            # (the transient duplicate is the quantizer's own allocation).
            prepared.weight.copy_(fresh.weight)
            prepared.scale.copy_(fresh.scale)
            prepared.gates.copy_(fresh.gates)

    def _in_proj_fp8_eligible(self, x: torch.Tensor, forward_mode) -> bool:
        """Caller-side screen for using the FP8 input-projection cache.

        The same positively identified Nano TP1 or exact native TP2 geometry the
        BF16 GEMV path requires (the selected physical input shape is the one the
        preparation quantized and the mixer checked in ``__init__``), the same
        two proven forward modes, the source linear's own semantics (bias,
        rank, quantization method -- the cache does not re-earn them per call
        beyond this check), and the row-major [M, 3072] BF16 activation
        contract up to the 64 rows the wide trial accepts -- deliberately NOT
        :func:`_gdp_gemv_supported`, which caps at the donor's 16. Everything
        else -- layouts, the prepared tensors, colocated current SM120 device
        -- is the helper's own ``supported()`` check inside :func:`in_proj_fp8`.
        """
        in_proj_shape = self._gemv_shapes.get("in_proj")
        if in_proj_shape not in (
            _GEMV_SHAPES["in_proj"],
            _GEMV_TP2_SHAPES["in_proj"],
        ):
            return False
        if not (forward_mode.is_decode() or forward_mode.is_target_verify()):
            return False
        if not self._in_proj_linear_ok():
            return False
        return (
            len(x.shape) == 2
            and x.dtype is torch.bfloat16
            and x.shape[1] == in_proj_shape[1]
            and x.stride(0) == in_proj_shape[1]
            and x.stride(1) == 1
            and 1 <= x.shape[0] <= 64
            and tuple(self.in_proj.weight.shape) == in_proj_shape
        )

    def _get_fused_gdp_backend(self):
        backend = _current_attn_backend()
        linear_backend = getattr(backend, "linear_attn_backend", backend)
        if self.native_tp2 and (
            not getattr(linear_backend, "native_tp2", True)
            or getattr(self.attn, "num_v_heads", None) != self.num_heads
        ):
            return None
        if getattr(linear_backend, "supports_mistral5_fused_gdp", False):
            return linear_backend
        return None

    def _get_a_upper(self) -> Optional[torch.Tensor]:
        if self.decay_lower_bound is None:
            return None
        if self._a_upper is None:
            self.refresh_cached_weights()
        return self._a_upper

    def _gemv_projection(
        self,
        projection: str,
        linear: nn.Module,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_all_reduce: bool = False,
    ) -> Optional[torch.Tensor]:
        """One mixer projection through the resident BF16 skinny GEMV, or ``None``.

        ``None`` means *linear*'s own call stays exactly as it was; see
        :func:`_gdp_gemv_supported` for what decides between them.
        """
        if not _gdp_gemv_supported(
            projection,
            self._gemv_shapes,
            linear,
            x,
            forward_batch.forward_mode,
            skip_all_reduce=skip_all_reduce,
        ):
            return None
        from sglang.srt.layers.quantization.w8a16_gemv import bf16_gemv

        if projection == "out_proj" and getattr(linear, "tp_size", 0) == 2:
            # Match RowParallelLinear.forward: allocate the local GEMV result in
            # the same symmetric-memory context, then reduce that partial once
            # on the world TP group. The caller-owned skip paths returned None
            # above and therefore still use this linear's original forward.
            from sglang.srt.distributed import (
                get_tp_group,
                tensor_model_parallel_all_reduce,
            )
            from sglang.srt.distributed.device_communicators.pynccl_allocator import (
                use_symmetric_memory,
            )
            from sglang.srt.layers.dp_attention import is_allocation_symmetric

            group = get_tp_group()
            with use_symmetric_memory(group, disabled=not is_allocation_symmetric()):
                partial = bf16_gemv(x, linear.weight)
            return tensor_model_parallel_all_reduce(partial)
        return bf16_gemv(x, linear.weight)

    def _forward_projected(
        self,
        projected: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_all_reduce: bool = False,
    ) -> torch.Tensor:
        if projected.shape[-1] != self._in_proj_local_size:
            projected = projected[..., : self._in_proj_local_size]
        fused_backend = self._get_fused_gdp_backend() if projected.is_cuda else None
        if fused_backend is not None and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        ):  # pragma: no cover - no fused kernel on this backend yet
            a_upper = self._get_a_upper()
            if forward_batch.forward_mode.is_decode():
                core, z = fused_backend.forward_decode_fused(
                    self.attn, forward_batch, projected, a_upper
                )
            else:  # pragma: no cover
                core, z = fused_backend.forward_verify_fused(
                    self.attn, forward_batch, projected, a_upper
                )
            core = self.norm(core.reshape(-1, self.value_dim), z)
            out = self._gemv_projection(
                "out_proj",
                self.out_proj,
                core,
                forward_batch,
                skip_all_reduce=skip_all_reduce,
            )
            if out is None:
                out, _ = self.out_proj(core, skip_all_reduce=skip_all_reduce)
            return out
        z, mixed_vkq, b, a = projected.split(self.split_sizes, dim=-1)
        if self.decay_lower_bound is not None and not (
            fused_backend is not None and fused_backend.handles_extend_decay_clamp
        ):
            a = self._clamp_decay_input(a)
        # The fused backend takes the strided in_proj row view directly; so
        # does the lean target-verify handoff, once this mixer has cached the
        # selected Nano geometry and the SM120 device fact and this step is a
        # uniform W4 verify (W3 / NEXTN steps=2 and ragged layouts keep the
        # packed block) on a BF16 CUDA projection at unit channel stride. TP2
        # additionally proves the trimmed logical view and its physical row
        # stride. A strided view that finds an ineligible backend is re-packed
        # by the verify conv itself, so no consumer sees an unexpected layout.
        spec_info = forward_batch.spec_info
        tp2_handoff_layout = self.native_tp2 and (
            getattr(self.attn, "num_v_heads", None) == self.num_heads
            and projected.dim() == 2
            and projected.shape[1] == 9264
            and projected.stride() == (9280, 1)
            and mixed_vkq.dim() == 2
            and mixed_vkq.shape[1] == 8448
            and mixed_vkq.stride() == (9280, 1)
        )
        lean_verify_handoff = (
            self._verify_lean_staging
            and forward_batch.forward_mode.is_target_verify()
            and projected.is_cuda
            and projected.dtype is torch.bfloat16
            and mixed_vkq.stride(1) == 1
            and (not self.native_tp2 or tp2_handoff_layout)
            and getattr(spec_info, "draft_token_num", 0) == 4
            and getattr(spec_info, "ragged_verify_layout", None) is None
        )
        # Ordinary EXTEND can use this read-only view with the native local
        # consumer: forward_extend only reads the raw tracking window, and
        # causal_conv1d_fn uses explicit strides on the transpose; empty_like
        # gives the dense token-major result after transpose. projected is not
        # mutated, and the exact layout gates keep all other paths packed.
        if self.native_tp2:
            extend_handoff_layout = tp2_handoff_layout
        else:
            extend_handoff_layout = (
                projected.dim() == 2
                and projected.shape[1] == 18528
                and projected.stride() == (18528, 1)
                and mixed_vkq.shape[1] == 16896
                and mixed_vkq.stride() == (18528, 1)
            )
        lean_extend_handoff = False
        if (
            self._verify_lean_staging
            and forward_batch.forward_mode == forward_batch.forward_mode.EXTEND
            and projected.is_cuda
            and projected.dtype is torch.bfloat16
            and extend_handoff_layout
        ):
            backend = _current_attn_backend()
            linear_backend = getattr(backend, "linear_attn_backend", backend)
            lean_extend_handoff = (
                isinstance(linear_backend, Mistral5GDPAttnBackend)
                and not linear_backend.is_draft_worker
                and (
                    not self.native_tp2 or getattr(linear_backend, "native_tp2", False)
                )
            )
        core = self.attn(
            forward_batch,
            mixed_qkv=(
                mixed_vkq
                if (
                    fused_backend is not None
                    or lean_verify_handoff
                    or lean_extend_handoff
                )
                else mixed_vkq.contiguous()
            ),
            a=a,
            b=b,
        )
        core = core.reshape(-1, self.value_dim)
        core = self.norm(core, z if projected.is_cuda else z.contiguous())
        out = self._gemv_projection(
            "out_proj",
            self.out_proj,
            core,
            forward_batch,
            skip_all_reduce=skip_all_reduce,
        )
        if out is None:
            out, _ = self.out_proj(core, skip_all_reduce=skip_all_reduce)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_all_reduce: bool = False,
    ) -> torch.Tensor:
        projected = None
        prepared = self._gdp_fp8_in_proj
        if prepared is not None and self._in_proj_fp8_eligible(
            hidden_states, forward_batch.forward_mode
        ):
            from sglang.srt.layers.attention.mistral5_gdp_fp8_in_proj import (
                in_proj_fp8,
            )

            projected = in_proj_fp8(hidden_states, prepared)
            if projected is not None and "in_proj_fp8" not in _DISPATCH_LOGGED:
                _log_gdp_dispatch("in_proj_fp8", hidden_states.shape[0])
        if projected is None:
            projected = self._gemv_projection(
                "in_proj", self.in_proj, hidden_states, forward_batch
            )
        if projected is None:
            projected, _ = self.in_proj(hidden_states)
        return self._forward_projected(
            projected, forward_batch, skip_all_reduce=skip_all_reduce
        )

    def forward_sp(
        self,
        local_hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        num_tokens: int,
        padded_tokens: int,
        tp_group,
        return_partial: bool = False,
    ) -> torch.Tensor:
        """Sequence-parallel entry point, kept for the wide-residual stack.

        The serial path calls :meth:`forward`; if the Mistral 5 collectives are
        not in the build this raises instead of half-working.
        """
        try:
            from sglang.srt.layers.mistral5_sp_collectives import (
                sp_fused_all_gather_linear,
            )
            from sglang.srt.models.mistral5 import _sp_reduce_scatter
        except ImportError as exc:
            raise NotImplementedError(
                "Mistral5GDPMixer.forward_sp needs the Mistral 5 sequence-parallel "
                "collectives (layers/mistral5_sp_collectives and models/mistral5's "
                "_sp_reduce_scatter); this scope uses the serial forward path."
            ) from exc

        _, projected = sp_fused_all_gather_linear(
            local_hidden_states, self.in_proj, num_tokens, tp_group
        )
        partial = self._forward_projected(
            projected, forward_batch, skip_all_reduce=True
        )
        if return_partial:
            return partial
        return _sp_reduce_scatter(partial, padded_tokens, tp_group)

    def _clamp_decay_input(self, a: torch.Tensor) -> torch.Tensor:
        """Apply g >= lower_bound (< 0) through a: g = -exp(A_log) * softplus(a + dt_bias),
        so g >= -c iff a <= log(expm1(c * exp(-A_log))) - dt_bias."""
        return torch.minimum(a.float(), self._get_a_upper()).to(a.dtype)


def _slice_gdp_head_major(
    loaded_weight: torch.Tensor,
    *,
    global_heads: int,
    num_householder: int,
    tp_rank: int,
    tp_size: int,
    checkpoint_is_head_major: bool = True,
) -> torch.Tensor:
    """Shard a GDP weight along heads and convert to Householder-major (n, h, d, ...).

    Mistral 5 checkpoints store multi-householder GDP tensors (wv, wk, w_beta,
    v_conv1d, k_conv1d) in head-major (H, n, d, ...) layout, whereas the GDP
    conv/pack layout is Householder-major. Ported from upstream PR 59465.
    """
    local_heads = global_heads // tp_size
    start_h = tp_rank * local_heads
    end_h = start_h + local_heads
    tail = loaded_weight.shape[1:]
    if num_householder == 1:
        per_head = loaded_weight.shape[0] // global_heads
        return loaded_weight[start_h * per_head : end_h * per_head].contiguous()
    per_slot_head = loaded_weight.shape[0] // (global_heads * num_householder)
    if checkpoint_is_head_major:
        # [H, n, d, *tail] -> slice H -> transpose to [n, h, d, *tail]
        reshaped = loaded_weight.view(
            global_heads, num_householder, per_slot_head, *tail
        )
        sliced = reshaped[start_h:end_h].transpose(0, 1).contiguous()
    else:
        # [n, H, d, *tail] -> slice H -> [n, h, d, *tail]
        reshaped = loaded_weight.view(
            num_householder, global_heads, per_slot_head, *tail
        )
        sliced = reshaped[:, start_h:end_h].contiguous()
    return sliced.view(num_householder * local_heads * per_slot_head, *tail)


def _current_attn_backend():
    from sglang.srt.model_executor.forward_context import get_attn_backend

    return get_attn_backend()
