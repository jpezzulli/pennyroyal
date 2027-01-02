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
"""Mistral 5 Nano & Flash ("NemoChonk"): hybrid GDP / DSA-MQA / Latent Shortcut
MoE text backbone with 3-stream Wide Residual and 30L Pixtral VLM tower.

This is the model/assembly + checkpoint-mapping half of the port. The branches
themselves live in their own modules:

- ``sglang.srt.layers.mistral5_moe``           -> ``Mistral5MLP``, ``Mistral5MoE``
  (resolved through ``_lane()`` on first use, never at import time)
- ``sglang.srt.layers.attention.mistral5_gdp_backend``
    -> ``Mistral5GDPMixer``, ``gdp_in_proj_blocks``, ``_slice_gdp_head_major``
- ``sglang.srt.layers.attention.mistral5_dsa_backend`` -> ``Mistral5Attention``

Wide-residual read/write here is the plain PyTorch form of the fused
``wide_residual_write_read_rmsnorm`` kernel math, so the whole backbone runs on
CPU/TP1 with no JIT dependency. The fused single-AR/SP variants (upstream's
``forward_fused`` / ``forward_fused_sp``) are deliberately not ported: this
launch target is TP1 without attention DP, where they only save launch overhead.

``_WeightLoadCoverage`` makes the mapping fail closed: both entry points refuse a
checkpoint that does not cover every component (QKV shard, expert slice, GDP
projection) of every parameter they read, before any derived buffer is built.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import re
from collections.abc import Iterable
from dataclasses import fields
from typing import TYPE_CHECKING, List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.mistral5 import (
    GDP_LAYER_TYPES,
    MOE_LAYER_TYPES,
    Mistral5TextConfig,
    mistral5_gdp_value_dim,
)
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    general_mm_embed_routine,
)
from sglang.srt.managers.schedule_batch import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import (
    get_exec,
    get_model,
    get_parallel,
    get_spec,
    get_stream,
)
from sglang.srt.utils import add_prefix, is_sm120

if TYPE_CHECKING:
    from sglang.srt.layers.attention.mistral5_gdp_backend import Mistral5GDPMixer
    from sglang.srt.layers.quantization import QuantizationConfig

logger = logging.getLogger(__name__)

# The branch lanes host the Nano CUDA/JIT kernels, and ``models/registry.py``
# imports every ``models.*`` module at discovery time. Resolve them on first use
# instead of at file scope so a non-Nano launch (QFN) neither imports nor
# initializes them.
_LANE_MEMBERS = {
    "Mistral5MLP": "sglang.srt.layers.mistral5_moe",
    "Mistral5MoE": "sglang.srt.layers.mistral5_moe",
    "Mistral5GDPMixer": "sglang.srt.layers.attention.mistral5_gdp_backend",
    "_slice_gdp_head_major": "sglang.srt.layers.attention.mistral5_gdp_backend",
    "Mistral5Attention": "sglang.srt.layers.attention.mistral5_dsa_backend",
}


def _lane(member: str):
    """Lane class/function, imported when a Mistral 5 module is actually built."""
    return getattr(importlib.import_module(_LANE_MEMBERS[member]), member)


_LAYER_KEY_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_KEY_RE = re.compile(r"^experts\.(\d+)\.(w[12])\.(weight|weight_scale)$")

# Checkpoint key namespaces that do not belong to the text target. The built-in
# MTP draft (``models/mistral5_mtp.py``) and the Pixtral vision tower load these
# separately, so the text loader skips them instead of reporting them missing.
MISTRAL5_DRAFT_PREFIXES = ("mtp_layers.", "mtp_linear.", "mtp_norm")
MISTRAL5_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)
# Namespaces the text loader never claims (draft + vision load separately).
_TEXT_SKIP_PREFIXES = MISTRAL5_DRAFT_PREFIXES + MISTRAL5_VISION_PREFIXES


# ---------------------------------------------------------------------------
# Wide (multi-stream) residual
# ---------------------------------------------------------------------------


def _split_streams(streams: torch.Tensor, num_streams: int) -> torch.Tensor:
    return streams.view(streams.shape[0], num_streams, streams.shape[1] // num_streams)


class Mistral5WideResidualRead(nn.Module):
    """sum_k sigmoid(logit_k) * stream_k; used for shortcut MoE read & readout."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.logit = nn.Parameter(torch.empty(self.num_streams, dtype=torch.float32))
        self.out_dtype = torch.get_default_dtype()
        self.register_buffer("_read_weight", None, persistent=False)

    def refresh_cached_weights(self) -> None:
        self._read_weight = torch.sigmoid(self.logit.detach()).to(torch.float32)

    @property
    def read_weight(self) -> torch.Tensor:
        if self._read_weight is None:
            self.refresh_cached_weights()
        return self._read_weight

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        factors = self.read_weight.to(streams.dtype)
        read = torch.matmul(factors, _split_streams(streams, self.num_streams))
        return read.to(self.out_dtype)


class Mistral5WideResidualConnection(nn.Module):
    """Wide residual read/write: Y_k = gamma_k * X_k + 2 * sigmoid(w_k) * U.

    Verified against official Mistral 5 ref-code (wide_residual.py:181,478):
    gamma_k = 1 - max_forget * sigmoid(-retention_logit).
    """

    write_scale: float = 2.0

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.max_forget = config.wide_residual_retention_max_forget
        shape = (self.num_streams,)
        self.read_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.write_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.retention_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.out_dtype = torch.get_default_dtype()
        self.register_buffer("_read_weight", None, persistent=False)
        self.register_buffer("_write_weight", None, persistent=False)
        self.register_buffer("_retention", None, persistent=False)

    def refresh_cached_weights(self) -> None:
        self._read_weight = torch.sigmoid(self.read_logit.detach()).to(torch.float32)
        self._write_weight = (
            self.write_scale * torch.sigmoid(self.write_logit.detach())
        ).to(torch.float32)
        self._retention = (
            1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.detach())
        ).to(torch.float32)

    @property
    def read_weight(self) -> torch.Tensor:
        if self._read_weight is None:
            self.refresh_cached_weights()
        return self._read_weight

    @property
    def write_weight(self) -> torch.Tensor:
        if self._write_weight is None:
            self.refresh_cached_weights()
        return self._write_weight

    @property
    def retention(self) -> torch.Tensor:
        if self._retention is None:
            self.refresh_cached_weights()
        return self._retention

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        factors = self.read_weight.to(streams.dtype)
        read = torch.matmul(factors, _split_streams(streams, self.num_streams))
        return read.to(self.out_dtype)

    def write(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        extra_update: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        split = _split_streams(streams, self.num_streams)
        write = self.write_weight.to(streams.dtype)
        retention = self.retention.to(streams.dtype)
        split = split * retention.view(1, -1, 1)
        if extra_update is not None:
            update = update + extra_update
        out = torch.addcmul(
            split, update.to(streams.dtype).unsqueeze(1), write.view(1, -1, 1)
        )
        return out.view(streams.shape)


# ---------------------------------------------------------------------------
# Decoder blocks
# ---------------------------------------------------------------------------


def _build_mixer(
    config: PretrainedConfig,
    layer_type: str,
    layer_id: int,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> nn.Module:
    if layer_type in GDP_LAYER_TYPES:
        return _lane("Mistral5GDPMixer")(
            config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
        )
    return _lane("Mistral5Attention")(
        config, layer_id, quant_config, prefix=add_prefix("self_attn", prefix)
    )


def _wide_residual_prefill_eligible(
    prefill_device: Optional[torch.device],
    forward_batch: ForwardBatch,
    streams: torch.Tensor,
) -> bool:
    """Whether an ordinary target EXTEND can use the fused residual passes."""
    if prefill_device is None:
        return False
    mode = forward_batch.forward_mode
    if getattr(mode, "name", None) != "EXTEND":
        return False
    # Import only on this path, not during model discovery or for CPU/unit
    # stand-ins outside ordinary prefill.
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    if mode is not ForwardMode.EXTEND:
        return False
    spec_info = getattr(forward_batch, "spec_info", None)
    if spec_info is not None:
        is_draft_input = getattr(spec_info, "is_draft_input", None)
        if not callable(is_draft_input) or is_draft_input():
            return False
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        get_tc_piecewise_forward_context,
    )

    if get_tc_piecewise_forward_context() is not None:
        return False
    rows = streams.shape[0]
    if not 64 <= rows <= 16384:
        return False
    device = streams.device
    if device.type != "cuda" or device.index != getattr(prefill_device, "index", None):
        return False
    return True


class Mistral5SingleBranchLayer(nn.Module):
    """Standalone GDP ('M'), dense MLP ('-'), or full attention ('*') block."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_type: str,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        prefill_device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.layer_type = layer_type
        # Nano SM120 TP1/exact-native-TP2 metadata; None keeps the original ops.
        self.prefill_device = prefill_device
        # Resolve the bundled-draft proof once, not on every verify call.
        self._wide_native_draft = _wide_native_draft(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_connection = Mistral5WideResidualConnection(config)
        self.is_mlp = layer_type == "mlp"
        if self.is_mlp:
            self.mlp = _lane("Mistral5MLP")(
                config,
                intermediate_size=config.intermediate_size,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                parallel_group="attn_tp",
            )
        elif layer_type == "linear_attention":
            self.mixer = _lane("Mistral5GDPMixer")(
                config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
            )
        elif layer_type == "full_attention":
            self.self_attn = _lane("Mistral5Attention")(
                config, layer_id, quant_config, prefix=add_prefix("self_attn", prefix)
            )
        else:
            raise ValueError(f"Unsupported single-branch layer_type={layer_type!r}.")

    def read_spec(self) -> tuple[tuple[torch.Tensor, torch.Tensor, float], ...]:
        """(read_weight, norm_weight, eps) this block's successor reads through.

        Consumed by the fused wide-residual pass (upstream ``forward_fused``),
        which is not ported here; the serial ``forward`` below is equivalent.
        """
        return (
            (
                self.residual_connection.read_weight,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
            ),
        )

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return streams
        branch_input = self.input_layernorm(self.residual_connection.read(streams))
        if self.is_mlp:
            update = self.mlp(branch_input)
        elif self.layer_type == "linear_attention":
            update = self.mixer(branch_input, forward_batch)
        else:
            update = self.self_attn(branch_input, forward_batch)
        wide = self._wide_residual_prefill_lane(forward_batch, streams)
        wide_kwargs = {"prefill": True}
        if wide is None:
            wide = self._wide_residual_lane(forward_batch, streams.shape[0])
            wide_kwargs = {}
            if wide is not None:
                draft_width = forward_batch.spec_info.draft_token_num
                if draft_width != 4:
                    wide_kwargs["draft_width"] = draft_width
        if wide is None:
            return self.residual_connection.write(streams, update)
        return wide.write_wide_residual(
            streams, update, self.residual_connection, **wide_kwargs
        )

    def _wide_residual_prefill_lane(
        self, forward_batch: ForwardBatch, streams: torch.Tensor
    ):
        """The fused helper for an eligible single-branch prefill, or ``None``."""
        if not _wide_residual_prefill_eligible(
            getattr(self, "prefill_device", None), forward_batch, streams
        ):
            return None
        connection = self.residual_connection
        if connection.num_streams != 3 or connection.out_dtype is not torch.bfloat16:
            return None
        # Local import: registry discovery must not import the Triton module.
        from sglang.srt.layers.attention import mistral5_wide_residual

        return mistral5_wide_residual

    def _native_verify_width(
        self, forward_batch: ForwardBatch, rows: int, max_rows: int = 64
    ) -> Optional[int]:
        """The single connection's native verify width, capped at 64 rows."""
        return _native_verify_width(
            forward_batch,
            rows,
            max_rows=max_rows,
            residual_device=getattr(self, "prefill_device", None),
            wide_native_draft=self._wide_native_draft,
            connections=(self.residual_connection,),
        )

    def _wide_residual_lane(self, forward_batch: ForwardBatch, rows: int):
        """The fused write helper for an eligible native verify, or ``None``."""
        if self._native_verify_width(forward_batch, rows, max_rows=64) is None:
            return None
        # Keep Triton out of registry-time model discovery.
        from sglang.srt.layers.attention import mistral5_wide_residual

        return mistral5_wide_residual


# ---------------------------------------------------------------------------
# Overlapped routed experts
# ---------------------------------------------------------------------------
#
# The fork/join below is the PyTorch form of NInfer-all's ``fork_experts``,
# ``join_experts`` and ``forks`` (iamwavecut/ninfer-all @
# b26ce83f2e76a72fb63f945f216838cb67e92064, src/models/mistral5/executor.cpp
# lines 1671-1693): for a narrow call the routed branch runs on a side stream
# beside the block's mixer and shared MLP -- both read the block input, neither
# reads the other -- and the main stream joins before the residual write. The
# donor's narrow call is its decode batch; here it is this block's routed rows,
# and the eligibility gate is ``_routed_side_stream`` plus the per-call check in
# ``Mistral5ShortcutMoELayer._routed_overlap_stream``.

# Match the packed expert capacity in physical rows, including graph padding.
# The stream fences cover the whole tensor. The expert bank and layout checks
# can still select grouped kernels on the side stream.
_ROUTED_OVERLAP_MAX_TOKENS = 128
# Row ceiling kept in sync with nano_gemv_decode_step, and the mode table kept
# deliberately narrower than that gate's: the overlapped steps are still an
# ordinary decode or a live target verify, so a draft extension stays serial.
_ROUTED_OVERLAP_MODES = {"DECODE": "is_decode", "TARGET_VERIFY": "is_target_verify"}


def _routed_overlap_mode(forward_mode) -> bool:
    """Whether this live forward mode is one of the two overlapped steps. The
    name picks the predicate, and the predicate has to agree, so a mode object
    that merely claims a proven name stays serial."""
    name = getattr(forward_mode, "name", None) if forward_mode is not None else None
    predicate = _ROUTED_OVERLAP_MODES.get(name) if name is not None else None
    if predicate is None:
        return False
    return bool(getattr(forward_mode, predicate, lambda: False)())


def _routed_side_stream(config: PretrainedConfig) -> Optional[torch.cuda.Stream]:
    """The side stream this model's shortcut-MoE blocks share, or ``None`` to keep
    them serial.

    Registry discovery imports this file for every model. Lease the named stream
    only when constructing the Nano model, before graph capture. Mistral Flash
    uses logit-space routing and exits before the SM120 capability check.

    Ordinary data-parallel replicas have separate distributed worlds. A single
    rank in the current world rules out tensor and pipeline sharding, but another
    replica may still exist. Check the configured replica count separately.
    """
    if not (
        config.moe_router_bias_space == "score"
        and is_sm120()
        and get_parallel().world_size == 1
        and get_parallel().config.dp_size == 1
    ):
        return None
    return get_stream("alt")


def _tp2_residual_device(
    config: PretrainedConfig,
) -> Optional[torch.device]:
    """Current device for residual fusion on the exact native TP2 launch.

    TP2 has no routed side stream. Prove its native topology and Nano geometry
    once at construction; TP1 callers supply the device from their alt stream.
    """
    if not (config.moe_router_bias_space == "score" and is_sm120()):
        return None
    parallel = get_parallel()
    if parallel.world_size != 2:
        return None
    from sglang.srt.layers.attention.mistral5_gdp_backend import (
        _native_tp2_config,
        _native_tp2_topology,
    )

    if not (_native_tp2_topology(parallel) and _native_tp2_config(config)):
        return None
    return torch.cuda.current_stream().device


def _establish_routed_fork(
    routed_input: torch.Tensor, side_stream: torch.cuda.Stream
) -> torch.cuda.Stream:
    """Fence the pre-mixer input and return the current main stream."""
    main_stream = torch.cuda.current_stream(routed_input.device)
    side_stream.wait_stream(main_stream)
    routed_input.record_stream(side_stream)
    return main_stream


def _run_routed(
    moe: nn.Module,
    routed_input: torch.Tensor,
    side_stream: torch.cuda.Stream,
    finish: bool = False,
) -> torch.Tensor:
    """Run the routed local experts, and optionally finish, on the side stream."""
    with torch.cuda.stream(side_stream):
        routed_local = moe.forward_routed_local(routed_input)
        if finish:
            routed_local = moe.finish_routed(routed_local)
        return routed_local


def _fork_routed(
    moe: nn.Module, routed_input: torch.Tensor, side_stream: torch.cuda.Stream
) -> tuple[torch.Tensor, torch.cuda.Stream]:
    """This block's routed branch on *side_stream*; returns ``(local partial, main
    stream)`` for :func:`_join_routed`.

    ``forward_routed_local`` runs on the side stream. This configuration
    needs no collectives. The expert kernels use per-call scratch and PyTorch
    manages the router and latent projection workspaces by stream. Keep shared
    scratch out of this branch unless its use is ordered across both streams.

    The fork wait makes the pre-mixer input available to the routed experts.
    Recording the side stream keeps the allocator from recycling that input
    while the experts still use it. :func:`_join_routed` protects the result.
    """
    main_stream = _establish_routed_fork(routed_input, side_stream)
    return _run_routed(moe, routed_input, side_stream), main_stream


def _join_routed(
    routed_local: torch.Tensor,
    main_stream: torch.cuda.Stream,
    side_stream: torch.cuda.Stream,
) -> None:
    """Wait for the routed branch on the main stream, and tell the allocator the
    actual side-stream result (local partial or finished output) is consumed here.
    Everything after this point -- any remaining ``finish_routed``, the shared-expert
    add, the single residual write -- runs on the main stream with the serial path's
    order.

    Reuse across calls needs no extra fence: the next block's fork makes the side
    stream wait on this one, so it cannot re-allocate -- and so cannot rewrite --
    this result while the main stream still reads it."""
    routed_local.record_stream(main_stream)
    main_stream.wait_stream(side_stream)


@contextlib.contextmanager
def _nano_gemv_decode_scope(forward_batch: Optional[ForwardBatch], mtp: bool = False):
    """Prove this call's live ``forward_batch.forward_mode`` to the packed-
    MXFP4 wide-row gate (rows 3..128, which accept an ordinary decode step, a
    live target-verify step or -- for the MTP block alone -- a live draft
    extension) around a block's routed branch; rows 1/2 keep the baseline
    row-count-only dispatch either way. Per-invocation and host-side: the
    quantization module resets the proof on exit (also when the body raises),
    and graph capture bakes the decision in rather than re-reading it on replay
    -- which is what keeps a captured verify graph replaying through the same
    kernels it was captured with. ``mtp=True`` is what lets the draft-extension
    mode count, and only ``Mistral5MTPDecoderLayer`` passes it; every other
    block asks with the argument list it always used. The quantization module is
    imported here, not at file scope: registry discovery imports every
    models.* module.
    """
    from sglang.srt.layers.quantization.mistral5_quant import (
        nano_gemv_decode_step,
    )

    mode = forward_batch.forward_mode if forward_batch is not None else None
    if mtp:
        with nano_gemv_decode_step(mode, mtp=True):
            yield
    else:
        with nano_gemv_decode_step(mode):
            yield


def _wide_native_draft(config: PretrainedConfig) -> bool:
    """Static proof that this target's draft is the MTP block bundled in its own
    checkpoint, resolved once at layer construction.

    The step's shape cannot say: STANDALONE defaults to the same
    ``(steps, topk, width)`` as the native draft, EAGLE3 can match it, and a
    width-4 DFLASH verify reaches the same ``EagleVerifyInput``, so width and
    topk do not identify the bundled draft. Read what resolution published
    instead, following ``configs/model_config.py`` and the
    ``mistral5_dsa_backend`` bundled-draft precedent without importing either:
    a nonempty draft path that IS the target's own, and a draft revision pin
    equal to the target's -- equality, never truthiness, so the un-pinned
    native launch passes on ``None`` on both sides and a separately pinned
    draft declines. The config half is the checkpoint's own ``mtp`` section:
    a params.json without ``mtp`` yields 0 here and cannot be the native
    draft. Missing or unpublished metadata declines.
    """
    try:
        spec, model = get_spec(), get_model()
        return (
            int(getattr(config, "mtp_n_layers", 0) or 0) > 0
            and bool(spec.speculative_draft_model_path)
            and spec.speculative_draft_model_path == model.model_path
            and spec.speculative_draft_model_revision == model.revision
        )
    except (AssertionError, AttributeError, ValueError):
        return False


def _native_verify_width(
    forward_batch: ForwardBatch,
    rows: int,
    max_rows: int,
    residual_device: Optional[torch.device],
    wide_native_draft: bool,
    connections: Iterable,
    alt_stream: Optional[torch.cuda.Stream] = None,
) -> Optional[int]:
    """Return the uniform native verify width admitted for these connections.

    The caller supplies construction-time device and bundled-draft proofs plus
    its BF16 three-stream connections. The live batch must be a contiguous,
    top-k-1 EAGLE TARGET_VERIFY with W2--W8 and a 1--16 row product within
    ``max_rows``. Batch-invariant execution keeps the ordinary operations.
    """
    mode = forward_batch.forward_mode
    name = getattr(mode, "name", None)
    if (
        name != "TARGET_VERIFY"
        or not getattr(mode, "is_target_verify", lambda: False)()
    ):
        return None
    if (alt_stream is None and residual_device is None) or not 2 <= rows <= max_rows:
        return None
    if not wide_native_draft:
        return None
    # Exact identity admits EAGLE only, not EAGLE3 or FROZEN_KV_MTP.
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    if getattr(forward_batch, "spec_algorithm", None) is not SpeculativeAlgorithm.EAGLE:
        return None
    spec = getattr(forward_batch, "spec_info", None)
    draft_width = getattr(spec, "draft_token_num", None)
    batch_size = getattr(forward_batch, "batch_size", 0)
    if (
        spec is None
        or getattr(spec, "ragged_verify_layout", None) is not None
        or getattr(spec, "topk", None) != 1
        or draft_width not in range(2, 9)
        or batch_size not in range(1, 17)
        or rows != batch_size * draft_width
    ):
        return None
    connections = tuple(connections)
    if any(connection.num_streams != 3 for connection in connections):
        return None
    if any(connection.out_dtype is not torch.bfloat16 for connection in connections):
        return None
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if is_batch_invariant_mode_enabled():
        # Keep the ordinary invariant reads' rounding independent of batch size.
        return None
    return draft_width


class Mistral5ShortcutMoELayer(nn.Module):
    """Fused mixer (GDP or DSA-MQA) + Latent Shortcut MoE block.

    Routed experts read the pre-mixer wide residual streams via
    ``shortcut_read`` + ``shortcut_input_layernorm``; the shared expert reads the
    post-mixer wide residual streams via ``moe_residual_connection.read`` +
    ``pre_moe_layernorm``.

    Because the routed input comes from before the mixer, that branch is independent
    of it and of the shared expert, and on an eligible launch runs on the model's
    side stream beside both (:func:`_routed_side_stream`,
    :meth:`Mistral5ShortcutMoELayer.forward`). Anywhere else, and for any batch the
    block does not consider narrow, the block stays serial and computes the same
    expressions in the same order.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        layer_type: str,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        alt_stream: Optional[torch.cuda.Stream] = None,
        residual_device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.layer_type = layer_type
        # The model's side stream for the overlapped routed branch, or None to
        # keep this block serial. See ``_routed_side_stream``.
        self.alt_stream = alt_stream
        # Residual fusion is independent of routed side-stream ownership.
        self.residual_device = (
            residual_device
            if residual_device is not None
            else getattr(alt_stream, "device", None)
        )
        # Static half of the fused wide-residual gate: host metadata only, so
        # per-call dispatch never re-reads the config or the published bags
        # (see ``_wide_native_draft``).
        self._wide_native_draft = _wide_native_draft(config)
        self.uses_gdp = layer_type == "shortcut_moe_gdp"
        self.shortcut_read = Mistral5WideResidualRead(config)
        self.shortcut_input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer_residual_connection = Mistral5WideResidualConnection(config)
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = _lane("Mistral5MoE")(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )
        self.moe_residual_connection = Mistral5WideResidualConnection(config)
        mixer = _build_mixer(config, layer_type, layer_id, quant_config, prefix)
        if self.uses_gdp:
            self.mixer = mixer
        else:
            self.self_attn = mixer

    def read_spec(self) -> tuple[tuple[torch.Tensor, torch.Tensor, float], ...]:
        """Both reads this block performs: pre-mixer (routed experts) then
        post-mixer (shared expert). See ``Mistral5SingleBranchLayer.read_spec``."""
        return (
            (
                self.shortcut_read.read_weight,
                self.shortcut_input_layernorm.weight,
                self.shortcut_input_layernorm.variance_epsilon,
            ),
            (
                self.mixer_residual_connection.read_weight,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
            ),
        )

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        # The whole routed branch of this call -- serial or side-streamed,
        # either way it runs in this thread -- carries the live decode proof
        # for the wide fast-path band; see _nano_gemv_decode_scope.
        with _nano_gemv_decode_scope(forward_batch):
            prefill = getattr(forward_batch.forward_mode, "name", None) == "EXTEND"
            if prefill:
                wide = self._wide_residual_prefill_lane(forward_batch, streams)
                wide_kwargs = {"prefill": True}
            else:
                wide = self._wide_residual_lane(forward_batch, streams.shape[0])
                # W4 keeps the original wrapper calls; other proved widths
                # carry their width into the helper's tensor screen.
                wide_kwargs = {}
                if wide is not None:
                    draft_width = forward_batch.spec_info.draft_token_num
                    if draft_width != 4:
                        wide_kwargs["draft_width"] = draft_width
            # Pre-mixer read: routed experts see the residual as it was before
            # this block's mixer ran, which is what makes the shortcut MoE
            # "shortcut". On an eligible step both reads share one pass over
            # the FP32 streams; the helper declines operands it was not screened
            # on, before any launch, and then this block reads the eager way.
            reads = (
                wide.wide_residual_double_read(
                    streams,
                    self.shortcut_read.read_weight,
                    self.mixer_residual_connection.read_weight,
                    **wide_kwargs,
                )
                if wide is not None
                else None
            )
            if reads is None:
                routed_input = self.shortcut_input_layernorm(
                    self.shortcut_read(streams)
                )
                mixer_input = self.input_layernorm(
                    self.mixer_residual_connection.read(streams)
                )
            else:
                routed_read, mixer_read = reads
                routed_input = self.shortcut_input_layernorm(routed_read)
                mixer_input = self.input_layernorm(mixer_read)
            mixer = self.mixer if self.uses_gdp else self.self_attn
            side_stream = self._routed_overlap_stream(routed_input, forward_batch)
            overlapped = side_stream is not None
            batch_size = getattr(forward_batch, "batch_size", 0)
            early_routed_verify = (
                overlapped
                and wide is not None
                and not prefill
                and forward_batch.forward_mode.is_target_verify()
                and torch.cuda.is_current_stream_capturing()
                and isinstance(batch_size, int)
                and 5 <= batch_size <= 8
                and forward_batch.spec_info.draft_token_num == 4
            )
            if early_routed_verify:
                # Establish the fork now, but defer both routed calls until the
                # shared MLP has been submitted on main. The wide-lane and side
                # stream proofs limit this ordering to native TP1 W4 verify.
                main_stream = _establish_routed_fork(routed_input, side_stream)
            elif overlapped:
                routed_local, main_stream = _fork_routed(
                    self.moe, routed_input, side_stream
                )
                if wide is not None:
                    # Re-enter the same stream for the selected W4 verify lane;
                    # no new stream or fence is needed before the join.
                    with torch.cuda.stream(side_stream):
                        routed_local = self.moe.finish_routed(routed_local)
            if not forward_batch.forward_mode.is_idle():
                mixer_update = mixer(mixer_input, forward_batch)
                # Mixer write + the shared expert's read of the new streams in
                # one pass; None (an operand outside the screened geometry,
                # layout or factor set) keeps the eager pair -- same order,
                # write then read.
                written = (
                    wide.write_wide_residual_read(
                        streams,
                        mixer_update,
                        self.mixer_residual_connection,
                        self.moe_residual_connection,
                        **wide_kwargs,
                    )
                    if wide is not None
                    else None
                )
                if written is None:
                    streams = self.mixer_residual_connection.write(
                        streams, mixer_update
                    )
                    shared_read = self.moe_residual_connection.read(streams)
                else:
                    streams, shared_read = written
            else:
                shared_read = self.moe_residual_connection.read(streams)
            shared_input = self.pre_moe_layernorm(shared_read)
            shared_actpack = not prefill and (
                self._native_verify_width(forward_batch, streams.shape[0]) is not None
            )
            from sglang.srt.layers.quantization.mistral5_quant import (
                nano_shared_actpack_w4_scope,
            )

            if not overlapped:
                routed_out = self.moe.finish_routed(
                    self.moe.forward_routed_local(routed_input)
                )
                with nano_shared_actpack_w4_scope(shared_actpack):
                    shared_out = self.moe.shared_experts(shared_input)
                update = routed_out + shared_out
            else:
                # Launch the shared MLP before joining, so it runs while the
                # routed experts do; the two are independent by construction.
                with nano_shared_actpack_w4_scope(shared_actpack):
                    shared_partial = self.moe.shared_experts(shared_input)
                if early_routed_verify:
                    routed_local = _run_routed(
                        self.moe, routed_input, side_stream, finish=True
                    )
                _join_routed(routed_local, main_stream, side_stream)
                if wide is None:
                    routed_local = self.moe.finish_routed(routed_local)
                update = routed_local + shared_partial
            if wide is None:
                return self.moe_residual_connection.write(streams, update)
            # Write-only fast path for the terminal residual write; the helper
            # itself falls back to the connection's write on any operand it
            # was not screened against.
            return wide.write_wide_residual(
                streams,
                update,
                self.moe_residual_connection,
                **wide_kwargs,
            )

    def _native_verify_width(
        self, forward_batch: ForwardBatch, rows: int, max_rows: int = 128
    ) -> Optional[int]:
        """The native uniform verify width for this call, or ``None``.

        The positive gate only: a Nano launch verified on SM120 TP1 or the
        exact native TP2 topology (proven at construction as ``residual_device``)
        whose draft is the MTP block bundled in the target's own checkpoint --
        the static half proven once at construction (``_wide_native_draft``) and
        the step's algorithm read as the exact resolved
        ``SpeculativeAlgorithm.EAGLE`` (NEXTN is EAGLE by now; the broad
        ``is_eagle`` also admits EAGLE3 and FROZEN_KV_MTP, and shape proves
        nothing: STANDALONE, EAGLE3 and a width-4 DFLASH reach the same verify
        input) -- carrying a live uniform W2–W8 chain TARGET_VERIFY: an explicit
        ``topk`` of exactly 1 (a real EAGLE-family chain verify input carries
        it, an ngram verify input has no topk at all and a tree carries more
        than one), ``draft_token_num`` 2..8, batch size 1..16, no ragged verify
        layout, and ``rows == batch_size * draft_token_num`` within physical
        rows 2..``max_rows``. Callers use 64 for residual fusion and 128 for
        shared activation packing. This block's own modules must say BF16 out
        and three streams. Ordinary target EXTEND uses the separate prefill lane; MIXED
        chunks, draft and decode steps, idle workers, tree,
        ragged or ngram verifies, non-native drafts, multi-replica launches
        and CPU keep the PyTorch ops, which stay the unsupported path and the
        control. The dtype proof is never the ambient default: the model loader
        restores the FP32 default right after construction, so at forward time
        ``torch.get_default_dtype`` is not the answer. What the live operands
        are is the helper's own metadata check, per call.
        """
        return _native_verify_width(
            forward_batch,
            rows,
            max_rows,
            self.residual_device,
            self._wide_native_draft,
            (
                self.shortcut_read,
                self.mixer_residual_connection,
                self.moe_residual_connection,
            ),
            self.alt_stream,
        )

    def _wide_residual_lane(self, forward_batch: ForwardBatch, rows: int):
        """The fused wide-residual helper, limited to 64 rows for its arithmetic.

        Shared activation packing uses :meth:`_native_verify_width` directly so
        its independent 128-row capacity does not activate residual fusion.
        """
        if self._native_verify_width(forward_batch, rows, max_rows=64) is None:
            return None
        # Local import, like the other lane resolutions in this file: registry
        # discovery imports every models.* module, and this one pulls in Triton.
        from sglang.srt.layers.attention import mistral5_wide_residual

        return mistral5_wide_residual

    def _wide_residual_prefill_lane(
        self, forward_batch: ForwardBatch, streams: torch.Tensor
    ):
        """The fused helper for ordinary target EXTEND, or ``None``.

        The construction-time residual device is the established Nano SM120
        TP1/exact-native-TP2 eligibility proof. This path additionally requires
        exact ``ForwardMode.EXTEND`` identity, matching stream/tensor CUDA
        devices, and physical rows 64..16384; it does not require a draft or a
        speculative algorithm. Draft ``spec_info`` inputs are declined, while
        missing/None ``spec_info`` remains eligible for ordinary target
        prefill. Non-None spec objects without a callable ``is_draft_input()``
        are declined without raising. Graph-managed prefill also declines:
        capture/replay can bake this dispatch without re-running Python, so
        those paths retain the existing operations. The shared module check
        and lazy helper import are the same as for verify, and unsupported
        operands retain the original eager fallback. Prefill routing stays
        serial.
        """
        if not _wide_residual_prefill_eligible(
            self.residual_device, forward_batch, streams
        ):
            return None
        read = self.shortcut_read
        mixer_connection = self.mixer_residual_connection
        moe_connection = self.moe_residual_connection
        if (
            read.num_streams != 3
            or mixer_connection.num_streams != 3
            or moe_connection.num_streams != 3
            or read.out_dtype is not torch.bfloat16
            or mixer_connection.out_dtype is not torch.bfloat16
            or moe_connection.out_dtype is not torch.bfloat16
        ):
            return None
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        if is_batch_invariant_mode_enabled():
            # Preserve the ordinary residual reads' invariant rounding.
            return None
        # Local import, like the other lane resolutions in this file: registry
        # discovery imports every models.* module, and this one pulls in Triton.
        from sglang.srt.layers.attention import mistral5_wide_residual

        return mistral5_wide_residual

    def _routed_overlap_stream(
        self, routed_input: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.cuda.Stream]:
        """The stream to run this call's routed branch on, or ``None`` to run it
        serially.

        The model already decided the launch is eligible by handing this block a
        stream; what is left is per-call: one of the two proven steps in
        ``_ROUTED_OVERLAP_MODES`` (an ordinary decode or a live target verify --
        not an ordinary prefill, mixed chunk, idle worker or draft extension) of
        at most ``_ROUTED_OVERLAP_MAX_TOKENS`` physical rows, on the stream's own
        device. Everything else keeps the serial path, which is also the control
        for the overlapped one.
        """
        if self.alt_stream is None or not _routed_overlap_mode(
            forward_batch.forward_mode
        ):
            return None
        if not 0 < routed_input.shape[0] <= _ROUTED_OVERLAP_MAX_TOKENS:
            return None
        device = routed_input.device
        if device.type != "cuda" or device.index != self.alt_stream.device.index:
            return None
        return self.alt_stream


class Mistral5MTPDecoderLayer(nn.Module):
    """Single-residual DSA-MQA + Latent MoE layer for the built-in MTP draft.

    When ``shortcut_moe=True`` (Nano), routed experts read pre-attention state
    via ``shortcut_input_layernorm`` while the shared expert reads post-attention
    state via ``pre_moe_layernorm``. When ``shortcut_moe=False`` (Flash), both
    branches read the post-attention state.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        *,
        shortcut_moe: bool = False,
        use_dsa: bool = False,
    ):
        super().__init__()
        self.shortcut_moe = shortcut_moe
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _lane("Mistral5Attention")(
            config,
            layer_id,
            quant_config,
            prefix=add_prefix("self_attn", prefix),
            use_dsa=use_dsa,
        )
        if shortcut_moe:
            self.shortcut_input_layernorm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = _lane("Mistral5MoE")(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        select_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Same per-call proof as the shortcut block's routed branch, plus the
        # MTP-caller half of the draft-extension proof: this block's own
        # DRAFT_EXTEND_V2 replay (the draft-extend graph's captured width, or
        # the eager extend when no graph covers it) takes the packed experts at
        # up to 128 physical rows instead of the grouped pair. See
        # _nano_gemv_decode_scope.
        with _nano_gemv_decode_scope(forward_batch, mtp=True):
            routed_input = (
                self.shortcut_input_layernorm(hidden_states)
                if self.shortcut_moe
                else None
            )
            if not forward_batch.forward_mode.is_idle():
                hidden_states = hidden_states + self.self_attn(
                    self.input_layernorm(hidden_states), forward_batch
                )
            if select_index is not None:
                # Attention and its KV writes above still cover every physical
                # row. Only the consumed tail needs the post-attention work.
                if routed_input is not None:
                    routed_input = routed_input[select_index]
                hidden_states = hidden_states[select_index]
            shared_input = self.pre_moe_layernorm(hidden_states)
            if routed_input is None:
                routed_input = shared_input
            # Grouped the way this file's own shortcut block groups it (see
            # ``Mistral5ShortcutMoELayer.forward``) and the way donor #59465 does:
            # its MTP layer adds ``self.moe(...)``, whose ``_forward`` returns
            # ``routed_out + shared_out``. Adding the residual first rounds the
            # routed branch away in BF16 when the shared expert cancels it.
            update = self.moe.finish_routed(
                self.moe.forward_routed_local(routed_input)
            ) + self.moe.shared_experts(shared_input)
            return hidden_states + update


# ---------------------------------------------------------------------------
# Text backbone & VLM adapter
# ---------------------------------------------------------------------------


class Mistral5TextModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.config = config
        self.num_streams = config.wide_residual_num_streams
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            use_attn_tp_group=is_dp_attention_enabled(),
            prefix=add_prefix("embed_tokens", prefix),
        )
        layers = []
        # TP1 shares one side stream across shortcut-MoE blocks. TP2 has no
        # side stream; its residual device proof is independent of that stream.
        alt_stream = _routed_side_stream(config)
        residual_device = getattr(alt_stream, "device", None)
        if residual_device is None and alt_stream is None:
            residual_device = _tp2_residual_device(config)
        for layer_id, layer_type in enumerate(config.layer_types):
            if layer_type in MOE_LAYER_TYPES:
                layers.append(
                    Mistral5ShortcutMoELayer(
                        config,
                        layer_type,
                        layer_id,
                        quant_config,
                        prefix=add_prefix(f"layers.{layer_id}", prefix),
                        alt_stream=alt_stream,
                        residual_device=residual_device,
                    )
                )
            else:
                layers.append(
                    Mistral5SingleBranchLayer(
                        config,
                        layer_type,
                        layer_id,
                        quant_config,
                        prefix=add_prefix(f"layers.{layer_id}", prefix),
                        prefill_device=residual_device,
                    )
                )
        self.layers = nn.ModuleList(layers)
        self.residual_readout = Mistral5WideResidualRead(config)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def finalize_weights(self) -> None:
        """Refresh precomputed wide-residual buffers after weight load."""
        for module in self.modules():
            if hasattr(module, "refresh_cached_weights"):
                module.refresh_cached_weights()

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        streams = input_embeds.repeat(1, self.num_streams).float()
        for layer in self.layers:
            streams = layer(streams, forward_batch)
        return self.norm(self.residual_readout(streams))


class Mistral5VisionLanguageAdapter(nn.Module):
    """2-layer MLP projector matching checkpoint keys ``w_in.weight`` / ``w_out.weight``
    with optional tanh-approximated GELU (``projector_gelu_tanh_approximate``)."""

    def __init__(
        self,
        vision_hidden_size: int,
        text_hidden_size: int,
        *,
        bias: bool = False,
        gelu_tanh_approximate: bool = True,
    ):
        super().__init__()
        self.w_in = nn.Linear(vision_hidden_size, text_hidden_size, bias=bias)
        self.w_out = nn.Linear(text_hidden_size, text_hidden_size, bias=bias)
        self.gelu_approximate = "tanh" if gelu_tanh_approximate else "none"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(F.gelu(self.w_in(x), approximate=self.gelu_approximate))


def _check_parallel_layout() -> None:
    parallel = get_parallel()
    unsupported = []
    if parallel.attn_cp_size != 1:
        unsupported.append("context-parallel attention")
    if parallel.attn_dcp_size != 1:
        unsupported.append("decode context parallel")
    if parallel.moe_dp_size != 1:
        unsupported.append("MoE data parallel")
    if unsupported:
        raise NotImplementedError(
            f"Mistral 5 does not support {', '.join(unsupported)}."
        )


def _extract_vision_args(config: PretrainedConfig):
    # Vision-only imports stay local so a text-only launch does not need the ViT
    # dependency chain (models/mistral5.py must import for the text arch to register).
    from sglang.srt.models.pixtral import PATCH_MERGE, VisionEncoderArgs

    vc_dict = config.vision_config.to_dict()
    if vc_dict.get("rope_parameters"):
        vc_dict["rope_theta"] = vc_dict["rope_parameters"].get("rope_theta")
    vc_dict.setdefault("image_token_id", getattr(config, "image_token_id", 10))
    vc_dict.setdefault("spatial_merge_size", getattr(config, "spatial_merge_size", 2))
    vc_dict.setdefault("add_pre_mm_projector_layer_norm", True)
    vc_dict.setdefault("mm_projector_id", PATCH_MERGE)
    vc_dict.setdefault("adapter_bias", False)
    allowed = {f.name for f in fields(VisionEncoderArgs)}
    return VisionEncoderArgs(**{k: v for k, v in vc_dict.items() if k in allowed})


# ---------------------------------------------------------------------------
# Weight loading shared across CausalLM, ConditionalGeneration, and MTP
# ---------------------------------------------------------------------------

# Native FFN/shared-expert projections. Only w1 (up) and w2 (down) exist; w3 and
# anything else is a mapping bug, not something to alias onto down_proj.
_FFN_PROJ_MAP = {"w1": "up_proj", "w2": "down_proj"}

# Checkpoint keys that live outside ``layers.<id>.*`` and therefore skip the block
# mapper (and with it the shape gate) unless the entry point checks them.
_TOP_LEVEL_TEXT_KEYS = (
    "tok_embeddings.weight",
    "norm.weight",
    "wide_residual_readout.read_logit",
    "output.weight",
)

_WIDE_CONN_MAP = {
    "reader.read_logit": "read_logit",
    "writer.write_logit": "write_logit",
    "writer.discount.retention_logit": "retention_logit",
}

# Params the native checkpoint genuinely does not carry: Mxfp4MoEMethod
# zero-initializes expert biases even when no bias tensors ship.
_OPTIONAL_PARAMS = (".w13_weight_bias", ".w2_weight_bias")


class _WeightLoadCoverage:
    """Exact per-target component coverage for the native checkpoint mapping.

    A target is complete only when every component the checkpoint ships for it —
    each QKV shard, each expert slice, each GDP projection — has been routed to
    it exactly once, its packed scale counterpart covers the same components, and
    each tensor arrived with the shape the config implies
    (:func:`_require_native_shape`). Checked before ``finalize_weights()`` so a
    partially mapped or malformed checkpoint can never boot silently.
    """

    def require_native_shape(
        self, where: str, subkey: str, tensor, *, gdp_attention: bool = False
    ) -> None:
        """Reject a malformed tensor before the destination's weight loader runs."""
        _require_native_shape(
            self.config, where, subkey, tensor, gdp_attention=gdp_attention
        )

    def __init__(self, config: Mistral5TextConfig):
        self.config = config
        self.num_routed_experts = config.n_routed_experts
        self._components: dict[str, set[tuple]] = {}
        self._expected: dict[str, set[tuple]] = {}

    def add(self, target: str, key: tuple, *, expected: set[tuple]) -> None:
        seen = self._components.setdefault(target, set())
        if key in seen:
            raise KeyError(f"duplicate Mistral 5 weight for {target}: {key}")
        if key not in expected:
            raise KeyError(f"unexpected Mistral 5 component {key} for {target}")
        seen.add(key)
        self._expected.setdefault(target, set()).update(expected)

    def add_shards(self, target: str, shard_id: str) -> None:
        self.add(target, (shard_id,), expected={(s,) for s in ("q", "k", "v")})

    def add_experts(self, target: str, expert_id: int, shard_id: str) -> None:
        if not 0 <= int(expert_id) < self.num_routed_experts:
            raise KeyError(
                f"Mistral 5 expert id {expert_id} out of range for {target} "
                f"(n_routed_experts={self.num_routed_experts})"
            )
        self.add(
            target,
            (int(expert_id), shard_id),
            expected={(e, shard_id) for e in range(self.num_routed_experts)},
        )

    def add_projections(self, target: str, proj: str, names: Iterable[str]) -> None:
        self.add(target, (proj,), expected={(name,) for name in names})

    def problems(self, params_dict: dict[str, nn.Parameter]) -> list[str]:
        problems = [
            f"{target}: missing {sorted(map(str, self._expected[target] - seen))}"
            for target, seen in sorted(self._components.items())
            if self._expected.get(target, set()) - seen
        ]
        # Weight and packed-scale components of one module must match: a target
        # may not be half-quantized (scales silently lost or silently invented).
        for target in sorted(self._components):
            for suffix in (".weight", ".weight_scale"):
                if not target.endswith(suffix):
                    continue
                pair = target.removesuffix(suffix) + (
                    ".weight_scale_inv" if suffix == ".weight" else ".weight"
                )
                if pair not in self._components:
                    continue
                delta = self._components[target] ^ self._components[pair]
                if delta:
                    problems.append(
                        f"{target} / {pair}: scale and weight components differ "
                        f"({sorted(map(str, delta))})"
                    )
        problems += [
            f"{name}: no checkpoint tensor mapped to it"
            for name in sorted(set(params_dict) - set(self._components))
            if not name.endswith(_OPTIONAL_PARAMS)
        ]
        return problems

    def report(self, params_dict: dict[str, nn.Parameter]) -> None:
        problems = self.problems(params_dict)
        if problems:
            raise ValueError(
                "Mistral 5 checkpoint is incompletely mapped "
                f"({len(problems)} targets), e.g. {problems[:6]}"
            )


# OCP MXFP4 packs two 4-bit values per byte and ships one UE8M0 scale per 1x32
# block of the input dimension, so expert and 1x32-scaled linear widths follow
# from the same geometry as their BF16 partners.
_MXFP4_PACK = 2
_MXFP4_BLOCK = 32


def _expected_native_shape(
    config: Mistral5TextConfig, subkey: str, *, gdp_attention: bool = False
) -> Optional[tuple[int, ...]]:
    """Unsharded checkpoint shape every non-GDP Mistral 5 tensor must have.

    Computed from the text config alone (the checkpoint always stores full,
    unsharded tensors), so the mapper can reject a malformed tensor *before* it
    reaches a general weight loader and before coverage is credited: this base's
    loaders narrow an overlong QKV row block (``layers/linear.py``), copy a short
    expert matrix into a leading slice and leave the rest zero
    (``layers/moe/fused_moe_triton/layer.py``), and broadcast a ``[vocab, 1]``
    embedding against the padded destination
    (``layers/vocab_parallel_embedding.py``).

    ``None`` means "not this function's business": the GDP mixer tensors, whose
    rows are head-sharded and householder-permuted, are checked against the
    mixer's own slices in :func:`_load_gdp_attention_weight`.
    """
    hidden = config.hidden_size
    latent = config.moe_latent_size
    inter = config.moe_intermediate_size
    shared = config.moe_shared_expert_intermediate_size
    scale = subkey.endswith(".qscale_weight")
    body = subkey.removesuffix(".qscale_weight")
    # Projection comparisons ignore the tensor suffix; both ``attention.wk.weight``
    # and ``attention.wk.qscale_weight`` describe the same projection.
    stem = body.removesuffix(".weight")
    # 1x32 scales cover the input dimension of the projection they belong to.
    in_cols = hidden // _MXFP4_BLOCK if scale else hidden

    if body.startswith("experts.") and (m := _EXPERT_KEY_RE.fullmatch(body)):
        # Expert scales are named ``weight_scale`` (MXFP4 blocks), unlike the
        # 1x32 ``qscale_weight`` of the BF16+UE8M0 linears.
        block = _MXFP4_BLOCK if m.group(3) == "weight_scale" else _MXFP4_PACK
        if m.group(2) == "w1":
            return (inter, latent // block)
        return (latent, inter // block)
    if gdp_attention and stem == "attention.wo":
        # The mixer's output projection is a RowParallelLinear over the value dim,
        # and this base narrows or pads ``input_dim=1`` even at TP1
        # (``layers/linear.py`` ``weight_loader``), so a GDP ``attention.wo`` with a
        # stray column, a missing column or a singleton trailing dim would be
        # credited instead of rejected: it needs the same exact native shape as any
        # other tensor, and it is *not* the DSA width.
        return (hidden, mistral5_gdp_value_dim(config)) if not scale else None
    if gdp_attention and (
        stem.startswith("attention.w") or stem.startswith("attention.indexer")
    ):
        # The rest of the mixer's projections are head-major and validated against
        # its own slices in :func:`_load_gdp_attention_weight`, and a DSA-style
        # attention name on a GDP block is not that block's business.
        return None
    if stem in ("attention.wq", "attention.wk", "attention.wv"):
        rows = (
            config.num_attention_heads * config.head_dim
            if stem == "attention.wq"
            else max(1, config.num_key_value_heads) * config.head_dim
        )
        return (rows, in_cols)
    if stem == "attention.wo":
        cols = config.num_attention_heads * config.head_dim
        return (hidden, cols // _MXFP4_BLOCK if scale else cols)
    if stem == "attention.indexer.wq_b":
        return (config.index_n_heads * config.index_head_dim, in_cols)
    if stem == "attention.indexer.wk":
        return (config.index_head_dim, hidden)
    if stem == "attention.indexer.weights_proj":
        return (config.index_n_heads, hidden)
    if body.startswith("attention.indexer.q_input_norm"):
        return (hidden,)
    if body.startswith("attention.indexer.k_norm"):
        return (config.index_head_dim,)
    if body.startswith("shared_experts.") or body.startswith("ffn.ffn."):
        # w1/w3 project hidden -> FFN width and w2 projects back; the 1x32 scales
        # cover the projection's *input* dimension only.
        width = (
            shared if body.startswith("shared_experts.") else config.intermediate_size
        )
        # "shared_experts.w1.weight" / "ffn.ffn.w1.qscale_weight" -> "w1" (the
        # subkey still ends in the tensor suffix here, the stripped body does not).
        if stem.split(".")[-1] in ("w1", "w3"):
            return (width, hidden // _MXFP4_BLOCK if scale else hidden)
        return (hidden, width // _MXFP4_BLOCK if scale else width)
    if body == "gate.weight":
        return (config.n_routed_experts, hidden)
    if body in ("router_biases", "moe_e_score_correction_bias", "moe_latent_bias"):
        # The two router biases the checkpoint ships for MoE / shortcut-MoE blocks
        # (``moe_latent_bias`` only when latent_step_moe_weight_rescale is False).
        return (config.n_routed_experts,)
    if stem == "routed_expert_down_proj":
        return (latent, hidden)
    if stem == "routed_expert_up_proj":
        return (hidden, latent)
    if stem == "routed_expert_norm":
        return (latent,)
    if body in (
        "shortcut_moe_pre_norm.weight",
        "attention_norm.weight",
        "ffn_norm.weight",
    ):
        return (hidden,)
    if body in (
        "shortcut_moe_reader.read_logit",
        "attention_connection.reader.read_logit",
        "attention_connection.writer.write_logit",
        "attention_connection.writer.discount.retention_logit",
        "ffn_connection.reader.read_logit",
        "ffn_connection.writer.write_logit",
        "ffn_connection.writer.discount.retention_logit",
    ):
        return (config.wide_residual_num_streams,)
    if body in ("tok_embeddings.weight", "output.weight"):
        # Unpadded vocab: the destination is padded, and [vocab, 1] would broadcast.
        return (config.vocab_size, hidden)
    if body == "norm.weight":
        return (hidden,)
    if body == "wide_residual_readout.read_logit":
        return (config.wide_residual_num_streams,)
    if body in (
        "attention.v_conv1d",
        "attention.k_conv1d",
        "attention.q_conv1d",
    ):
        # GDP conv/projection tensors are validated against the mixer's slices.
        return None
    return None


def _require_native_shape(
    config: Mistral5TextConfig,
    where: str,
    subkey: str,
    loaded_weight: torch.Tensor,
    *,
    gdp_attention: bool = False,
) -> None:
    expected = _expected_native_shape(config, subkey, gdp_attention=gdp_attention)
    if expected is not None and tuple(loaded_weight.shape) != tuple(expected):
        raise KeyError(
            f"Mistral 5 {where}.{subkey} must be {tuple(expected)} in the checkpoint, "
            f"got {tuple(loaded_weight.shape)}"
        )


def _load_linear_tensor(
    params_dict: dict[str, nn.Parameter],
    loaded: set[str],
    module_prefix: str,
    tensor_suffix: str,
    loaded_weight: torch.Tensor,
    shard_id: Optional[str] = None,
    coverage: Optional[_WeightLoadCoverage] = None,
) -> None:
    """Load a linear weight or Nano ``qscale_weight`` into *module_prefix*."""
    if tensor_suffix == "qscale_weight":
        target = f"{module_prefix}.weight_scale_inv"
    elif tensor_suffix == "weight":
        target = f"{module_prefix}.weight"
    else:
        # A native Mistral 5 linear ships exactly two tensors: the BF16 weight and its
        # 1x32 ``qscale_weight`` partner. Anything else is a module-internal name that
        # happens to exist on the destination (renaming a checkpoint key to
        # ``attention.wo.weight_scale_inv``, say) and would otherwise be looked up,
        # narrowed by the generic loader and credited as if it had been mapped: the
        # suffix is closed here, before the lookup, not by the shape gate.
        raise KeyError(
            f"Unexpected Mistral 5 linear tensor suffix: {module_prefix}.{tensor_suffix}"
        )

    if target not in params_dict:
        raise KeyError(f"Unexpected Mistral 5 linear weight target: {target}")
    param = params_dict[target]
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    if shard_id is not None:
        weight_loader(param, loaded_weight, shard_id)
        if coverage is not None:
            coverage.add_shards(target, shard_id)
    else:
        weight_loader(param, loaded_weight)
        if coverage is not None:
            coverage.add(target, (), expected={()})
    loaded.add(target)


def _load_simple_param(
    params_dict: dict[str, nn.Parameter],
    loaded: set[str],
    target: str,
    loaded_weight: torch.Tensor,
    coverage: Optional[_WeightLoadCoverage] = None,
) -> None:
    if target not in params_dict:
        raise KeyError(f"Unexpected Mistral 5 parameter target: {target}")
    param = params_dict[target]
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, loaded_weight)
    if coverage is not None:
        coverage.add(target, (), expected={()})
    loaded.add(target)


def _require_gdp_native_shape(
    what: str,
    loaded_weight: torch.Tensor,
    rows: int,
    tail: tuple[int, ...],
    tp_size: int,
) -> None:
    """Reject a malformed GDP tensor *before* W3 slices it.

    The expected native shape is derived from the destination the mixer allocated
    (head-sharded rows times the attention-TP size, plus the unsharded trailing
    dims), so a checkpoint tensor with oversize/short rows or a singleton trailing
    dimension cannot be broadcast or silently truncated into place.
    """
    expected = (rows * tp_size, *tail)
    if tuple(loaded_weight.shape) != expected:
        raise KeyError(
            f"Mistral 5 GDP {what} must be {expected} in the checkpoint, got "
            f"{tuple(loaded_weight.shape)}"
        )


def _copy_gdp_shard(destination: torch.Tensor, shard: torch.Tensor, what: str) -> None:
    """Exact-shape copy: ``copy_`` would otherwise broadcast a 1-column shard."""
    if tuple(destination.shape) != tuple(shard.shape):
        raise KeyError(
            f"Mistral 5 GDP {what} sliced to {tuple(shard.shape)} for destination "
            f"{tuple(destination.shape)}"
        )
    destination.copy_(shard.to(destination.dtype))


def _load_gdp_attention_weight(
    mixer: Mistral5GDPMixer,
    mixer_prefix: str,
    subkey: str,
    loaded_weight: torch.Tensor,
    params_dict: dict[str, nn.Parameter],
    loaded: set[str],
    partial_tracker: dict[str, set[str]],
    coverage: Optional[_WeightLoadCoverage] = None,
) -> None:
    tp_rank = get_parallel().attn_tp_rank
    tp_size = get_parallel().attn_tp_size
    H = mixer.global_num_heads

    if subkey == "wo.weight":
        # Belt and braces for the caller of the generic loader: the mapper gate
        # above derives this from the config, and the output projection's own
        # geometry says the same thing with attention-TP on the *input* axis, so a
        # wrong-rank or wrong-row tensor cannot reach ``_load_linear_tensor`` from
        # the draft path either (which runs without a coverage object).
        destination = params_dict[f"{mixer_prefix}.out_proj.weight"]
        expected = (destination.shape[0], destination.shape[1] * tp_size)
        if tuple(loaded_weight.shape) != expected:
            raise KeyError(
                f"Mistral 5 GDP {mixer_prefix}.out_proj must be {expected} in the "
                f"checkpoint, got {tuple(loaded_weight.shape)}"
            )
        _load_linear_tensor(
            params_dict,
            loaded,
            f"{mixer_prefix}.out_proj",
            "weight",
            loaded_weight,
            coverage=coverage,
        )
        return

    if subkey in ("decay.A_log", "decay.dt_bias"):
        attr = subkey.split(".", 1)[1]
        target = f"{mixer_prefix}.{attr}"
        destination = params_dict[target]
        _require_gdp_native_shape(
            subkey, loaded_weight, destination.shape[0], (), tp_size
        )
        shard = _lane("_slice_gdp_head_major")(
            loaded_weight,
            global_heads=H,
            num_householder=1,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        _copy_gdp_shard(destination.data, shard, subkey)
        if coverage is not None:
            coverage.add(target, (), expected={()})
        loaded.add(target)
        return

    if subkey == "o_norm.weight":
        target = f"{mixer_prefix}.norm.weight"
        destination = params_dict[target]
        _require_gdp_native_shape(
            subkey, loaded_weight, destination.shape[0], (), tp_size
        )
        shard = _lane("_slice_gdp_head_major")(
            loaded_weight,
            global_heads=H,
            num_householder=1,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        _copy_gdp_shard(destination.data, shard, subkey)
        if coverage is not None:
            coverage.add(target, (), expected={()})
        loaded.add(target)
        return

    if subkey.endswith(".weight"):
        proj = subkey.removesuffix(".weight")
        if proj in mixer._in_proj_slices:
            start, end, n_h = mixer._in_proj_slices[proj]
            target = f"{mixer_prefix}.in_proj.weight"
            param = params_dict[target]
            _require_gdp_native_shape(
                proj, loaded_weight, end - start, tuple(param.shape[1:]), tp_size
            )
            shard = _lane("_slice_gdp_head_major")(
                loaded_weight,
                global_heads=H,
                num_householder=n_h,
                tp_rank=tp_rank,
                tp_size=tp_size,
                checkpoint_is_head_major=True,
            )
            _copy_gdp_shard(param.data[start:end], shard, proj)
            if coverage is not None:
                coverage.add_projections(target, proj, mixer._in_proj_slices)
            seen = partial_tracker.setdefault(target, set())
            seen.add(proj)
            if len(seen) == len(mixer._in_proj_slices):
                if param.shape[0] > mixer._in_proj_local_size:
                    param.data[mixer._in_proj_local_size :].zero_()
                loaded.add(target)
            return
        if proj in mixer._conv_slices:
            start, end, n_h = mixer._conv_slices[proj]
            target = f"{mixer_prefix}.conv1d.weight"
            param = params_dict[target]
            _require_gdp_native_shape(
                proj, loaded_weight, end - start, (param.shape[2],), tp_size
            )
            shard = _lane("_slice_gdp_head_major")(
                loaded_weight,
                global_heads=H,
                num_householder=n_h,
                tp_rank=tp_rank,
                tp_size=tp_size,
                checkpoint_is_head_major=True,
            )
            _copy_gdp_shard(param.data[start:end], shard.unsqueeze(1), proj)
            if coverage is not None:
                coverage.add_projections(target, proj, mixer._conv_slices)
            seen = partial_tracker.setdefault(target, set())
            seen.add(proj)
            if len(seen) == len(mixer._conv_slices):
                loaded.add(target)
            return

    raise KeyError(f"Unrecognized Mistral 5 GDP weight: {mixer_prefix} / {subkey}")


def load_mistral5_block_weight(
    *,
    block: nn.Module,
    block_prefix: str,
    subkey: str,
    loaded_weight: torch.Tensor,
    params_dict: dict[str, nn.Parameter],
    loaded: set[str],
    partial_tracker: dict[str, set[str]],
    is_mtp: bool = False,
    coverage: Optional[_WeightLoadCoverage] = None,
) -> None:
    """Route a single ``layers.<ckpt>.<subkey>`` or ``mtp_layers.0.<subkey>``
    tensor into its SGLang module parameter.

    Public so the MTP draft (``models/mistral5_mtp.py``) can reuse the exact
    same mapping for its ``mtp_layers.0`` block. Pass *coverage* to require every
    component of every target (QKV shard, expert slice, GDP projection) exactly
    once; ``coverage.report()`` then turns an incomplete mapping into an error
    instead of a warning.
    """
    if coverage is not None:
        # Shapes first: the general loaders below narrow, slice or broadcast, and
        # would accept a malformed tensor and let coverage credit the target.
        coverage.require_native_shape(
            block_prefix,
            subkey,
            loaded_weight,
            # The block records its own layer type; a GDP block's ``attention.*``
            # tensors are head-major and guarded by the mixer's slices instead.
            gdp_attention=getattr(block, "layer_type", "") in GDP_LAYER_TYPES,
        )

    # 1. Routed experts (~98% of all checkpoint tensors — match first).
    if subkey.startswith("experts."):
        m = _EXPERT_KEY_RE.fullmatch(subkey)
        if m is None:
            raise KeyError(
                f"Unrecognized Mistral 5 expert weight: {block_prefix}.{subkey}"
            )
        expert_id = int(m.group(1))
        proj = m.group(2)  # "w1" or "w2"
        suffix = m.group(3)  # "weight" or "weight_scale"
        param_prefix = "w13" if proj == "w1" else "w2"
        target = f"{block_prefix}.moe.experts.{param_prefix}_{suffix}"
        param = params_dict[target]
        if coverage is not None:
            # Range-checked before the parameter is touched, so a bogus id cannot
            # write an arbitrary expert slice on the way to the error.
            coverage.add_experts(target, expert_id, proj)
        param.weight_loader(
            param,
            loaded_weight,
            target,
            shard_id=proj,
            expert_id=expert_id,
        )
        loaded.add(target)
        return

    # 2. Shared experts.
    if subkey.startswith("shared_experts."):
        rest = subkey.removeprefix("shared_experts.")
        proj, suffix = rest.split(".", 1)
        _load_linear_tensor(
            params_dict,
            loaded,
            f"{block_prefix}.moe.shared_experts.{_FFN_PROJ_MAP[proj]}",
            suffix,
            loaded_weight,
            coverage=coverage,
        )
        return

    # 3. MoE router + latent projections.
    if subkey == "gate.weight":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.moe.gate.weight",
            loaded_weight,
            coverage=coverage,
        )
        return
    if subkey == "router_biases":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.moe.gate.e_score_correction_bias",
            loaded_weight,
            coverage=coverage,
        )
        return
    if subkey == "routed_expert_down_proj.weight":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.moe.fc1_latent_proj.weight",
            loaded_weight,
            coverage=coverage,
        )
        return
    if subkey == "routed_expert_norm.weight":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.moe.fc2_norm.weight",
            loaded_weight,
            coverage=coverage,
        )
        return
    if subkey == "routed_expert_up_proj.weight":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.moe.fc2_latent_proj.weight",
            loaded_weight,
            coverage=coverage,
        )
        return

    # 4. Shortcut MoE reader / pre-norm.
    if subkey == "shortcut_moe_reader.read_logit":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.shortcut_read.logit",
            loaded_weight,
            coverage=coverage,
        )
        return
    if subkey == "shortcut_moe_pre_norm.weight":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.shortcut_input_layernorm.weight",
            loaded_weight,
            coverage=coverage,
        )
        return

    # 5. Norms and wide residual connections.
    if subkey == "attention_norm.weight":
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.input_layernorm.weight",
            loaded_weight,
            coverage=coverage,
        )
        return
    if subkey == "ffn_norm.weight":
        is_standalone_mlp = (
            isinstance(block, Mistral5SingleBranchLayer) and block.is_mlp
        )
        norm_name = "input_layernorm" if is_standalone_mlp else "pre_moe_layernorm"
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.{norm_name}.weight",
            loaded_weight,
            coverage=coverage,
        )
        return
    if subkey.startswith("attention_connection."):
        tail = subkey.removeprefix("attention_connection.")
        conn_attr = (
            "residual_connection"
            if isinstance(block, Mistral5SingleBranchLayer)
            else "mixer_residual_connection"
        )
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.{conn_attr}.{_WIDE_CONN_MAP[tail]}",
            loaded_weight,
            coverage=coverage,
        )
        return
    if subkey.startswith("ffn_connection."):
        tail = subkey.removeprefix("ffn_connection.")
        conn_attr = (
            "residual_connection"
            if isinstance(block, Mistral5SingleBranchLayer)
            else "moe_residual_connection"
        )
        _load_simple_param(
            params_dict,
            loaded,
            f"{block_prefix}.{conn_attr}.{_WIDE_CONN_MAP[tail]}",
            loaded_weight,
            coverage=coverage,
        )
        return

    # 6. Standalone dense FFN ('-').
    if subkey.startswith("ffn.ffn."):
        rest = subkey.removeprefix("ffn.ffn.")
        proj, suffix = rest.split(".", 1)
        _load_linear_tensor(
            params_dict,
            loaded,
            f"{block_prefix}.mlp.{_FFN_PROJ_MAP[proj]}",
            suffix,
            loaded_weight,
            coverage=coverage,
        )
        return

    # 7. Mixer / Attention (`attention.*`).
    if subkey.startswith("attention."):
        attn_sub = subkey.removeprefix("attention.")
        if hasattr(block, "mixer"):
            _load_gdp_attention_weight(
                block.mixer,
                f"{block_prefix}.mixer",
                attn_sub,
                loaded_weight,
                params_dict,
                loaded,
                partial_tracker,
                coverage=coverage,
            )
            return
        # DSA-MQA attention (main model or MTP).
        if attn_sub.startswith("indexer."):
            if getattr(block.self_attn, "indexer", None) is None:
                # MTP draft runs dense attention and skips indexer weights.
                return
            idx_sub = attn_sub.removeprefix("indexer.")
            mod_name, suffix = idx_sub.split(".", 1)
            if mod_name == "wq_b":
                _load_linear_tensor(
                    params_dict,
                    loaded,
                    f"{block_prefix}.self_attn.indexer.wq_b",
                    suffix,
                    loaded_weight,
                    coverage=coverage,
                )
            else:
                _load_simple_param(
                    params_dict,
                    loaded,
                    f"{block_prefix}.self_attn.indexer.{mod_name}.{suffix}",
                    loaded_weight,
                    coverage=coverage,
                )
            return
        proj, suffix = attn_sub.split(".", 1)
        if proj in ("wq", "wk", "wv"):
            shard_id = proj[1]  # "q", "k", "v"
            _load_linear_tensor(
                params_dict,
                loaded,
                f"{block_prefix}.self_attn.qkv_proj",
                suffix,
                loaded_weight,
                shard_id=shard_id,
                coverage=coverage,
            )
            return
        if proj == "wo":
            _load_linear_tensor(
                params_dict,
                loaded,
                f"{block_prefix}.self_attn.o_proj",
                suffix,
                loaded_weight,
                coverage=coverage,
            )
            return

    raise KeyError(
        f"Unexpected Mistral 5 {'MTP ' if is_mtp else ''}layer weight: "
        f"{block_prefix}.{subkey}"
    )


def warn_unloaded_params(
    params_dict: dict[str, nn.Parameter], loaded: set[str]
) -> list[str]:
    """Warn about model parameters the checkpoint did not supply.

    Only for information: ``_WeightLoadCoverage.report`` already failed closed on
    the same gaps for both entry points, and the draft lane calls this on its own
    behalf. Returns them so callers (and tests) can assert on completeness; the
    Mxfp4MoEMethod zero-initialised expert bias buffers are expected misses.
    """
    missing = sorted(
        name
        for name in (set(params_dict) - loaded)
        if not name.endswith((".w13_weight_bias", ".w2_weight_bias"))
    )
    if missing:
        logger.warning(
            "Mistral 5: %d parameters not loaded from checkpoint, e.g. %s",
            len(missing),
            missing[:8],
        )
    return missing


# ---------------------------------------------------------------------------
# Entry classes: Text-only CausalLM and Multimodal ConditionalGeneration
# ---------------------------------------------------------------------------


class _Mistral5LanguageWrapper(nn.Module):
    """Holds ``language_model`` under ``self.model.language_model``."""

    def __init__(
        self,
        text_config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.language_model = Mistral5TextModel(
            text_config, quant_config, prefix=add_prefix("language_model", prefix)
        )


class _Mistral5TargetLogitsProcessor(LogitsProcessor):
    """The target's logits processor, with the opt-in FP8 output head in front.

    ``LogitsProcessor._compute_lm_head`` refuses a rowwise-FP8 head under
    ``--enable-fp32-lm-head`` (it would round to BF16 and cast), so the LeChonk
    target opt-in keeps the FP8 value OFF the shared Parameter and this one
    override is what routes its own logits through it: the derived buffer hangs
    off the ``lm_head`` module (``mistral5_lm_head.PREPARED_ATTR``) and the head
    it was handed is how it is found. On TP2 the allocation is rank-local FP32;
    the inherited ``_get_logits`` then performs the one existing TP gather.
    Pruning, the DP scatter, the FP32 logits buffer, softcap, sampling and
    logprobs all stay the shared class's; a head with no derived buffer, a
    LoRA-wrapped head (the shared precedence, kept), a call with an embedding
    bias and any row count above this kernel's ceiling fall straight through to
    the operator this path replaced. Unmapped draft sharing keeps the shared
    processor and BF16 rows; the mapped Nano draft uses its own processor for
    its packed hot head.
    """

    def _compute_lm_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.srt.layers.quantization.mistral5_lm_head import (
            PREPARED_ATTR,
            lm_head_fp32_logits,
        )

        # The shared precedence, kept: a LoRA-wrapped head answers for itself,
        # and a bias or a row count over the kernel's ceiling falls through.
        if embedding_bias is None and not (
            hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora")
        ):
            logits = lm_head_fp32_logits(
                hidden_states, getattr(lm_head, PREPARED_ATTR, None)
            )
            if logits is not None:
                return logits
        return super()._compute_lm_head(hidden_states, lm_head, embedding_bias)


class Mistral5ForCausalLM(nn.Module):
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        text_config = (
            config.get_text_config() if hasattr(config, "get_text_config") else config
        )
        _check_parallel_layout()
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.model = _Mistral5LanguageWrapper(
            text_config, quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=None,
            use_attn_tp_group=get_parallel().config.enable_dp_lm_head,
            prefix=add_prefix("lm_head", prefix),
        )
        # One launch-time read, before any weight exists, so a value the
        # selector cannot honour fails at model construction; with no key the
        # processor and the head are exactly what this launch builds today.
        from sglang.srt.layers.quantization.mistral5_lm_head import (
            fp8_lm_head_requested,
        )

        self._fp8_lm_head_opt_in = fp8_lm_head_requested()
        self.logits_processor = (
            _Mistral5TargetLogitsProcessor(text_config)
            if self._fp8_lm_head_opt_in
            else LogitsProcessor(text_config)
        )

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.model.language_model.embed_tokens

    def get_embed_and_head(self):
        return self.model.language_model.embed_tokens.weight, self.lm_head.weight

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        del positions, kwargs
        hidden_states = self.model.language_model(
            input_ids, forward_batch, input_embeds
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def _load_text_weight(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        *,
        params_dict: dict[str, nn.Parameter],
        loaded: set[str],
        ckpt_to_block: dict[int, int],
        partial_tracker: dict[str, set[str]],
        coverage: Optional[_WeightLoadCoverage] = None,
    ) -> None:
        if coverage is not None and name in _TOP_LEVEL_TEXT_KEYS:
            coverage.require_native_shape("checkpoint", name, loaded_weight)

        if name == "tok_embeddings.weight":
            _load_simple_param(
                params_dict,
                loaded,
                "model.language_model.embed_tokens.weight",
                loaded_weight,
                coverage=coverage,
            )
            return
        if name == "norm.weight":
            _load_simple_param(
                params_dict,
                loaded,
                "model.language_model.norm.weight",
                loaded_weight,
                coverage=coverage,
            )
            return
        if name == "wide_residual_readout.read_logit":
            _load_simple_param(
                params_dict,
                loaded,
                "model.language_model.residual_readout.logit",
                loaded_weight,
                coverage=coverage,
            )
            return
        if name == "output.weight":
            _load_simple_param(
                params_dict,
                loaded,
                "lm_head.weight",
                loaded_weight,
                coverage=coverage,
            )
            return

        m = _LAYER_KEY_RE.fullmatch(name)
        if m is None:
            raise KeyError(f"Unexpected Mistral 5 checkpoint weight: {name}")
        ckpt_id = int(m.group(1))
        subkey = m.group(2)
        if ckpt_id not in ckpt_to_block:
            raise KeyError(
                f"Checkpoint layer index {ckpt_id} not in ckpt_layer_ids "
                f"({self.text_config.ckpt_layer_ids}) for weight {name}"
            )
        block_id = ckpt_to_block[ckpt_id]
        block = self.model.language_model.layers[block_id]
        load_mistral5_block_weight(
            block=block,
            block_prefix=f"model.language_model.layers.{block_id}",
            subkey=subkey,
            loaded_weight=loaded_weight,
            params_dict=params_dict,
            loaded=loaded,
            partial_tracker=partial_tracker,
            is_mtp=False,
            coverage=coverage,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()
        partial_tracker: dict[str, set[str]] = {}
        coverage = _WeightLoadCoverage(self.text_config)
        ckpt_to_block = {
            ckpt_id: block_id
            for block_id, ckpt_id in enumerate(self.text_config.ckpt_layer_ids)
        }
        for name, loaded_weight in weights:
            if name.startswith(_TEXT_SKIP_PREFIXES):
                continue
            self._load_text_weight(
                name,
                loaded_weight,
                params_dict=params_dict,
                loaded=loaded,
                ckpt_to_block=ckpt_to_block,
                partial_tracker=partial_tracker,
                coverage=coverage,
            )
        # Fail closed on an incomplete mapping before any derived buffer is built.
        coverage.report(params_dict)
        self.model.language_model.finalize_weights()
        self._prepare_fp8_lm_head()
        warn_unloaded_params(params_dict, loaded)

    def _fp8_lm_head_refusal(self, weight: torch.Tensor) -> Optional[str]:
        """Why this launch may not pack its target head, or ``None`` when it may.

        One ordered gate over the whole launch, evaluated on an explicit request
        only: the approved untied Nano target geometry (full TP1 or rank-local
        TP2), the matched TP1/TP2 topology, the FP32-logit flag this kernel
        exists for, a paired-MXFP8 Nano checkpoint that actually
        selects a paired linear, and exact SM120. The last requirement is not
        decoration. What keeps this derived buffer from outliving a hot weight
        update is ``_packed_scale_rejection``
        (model_runner_components/weight_updater.py), asked by every update op --
        disk, distributed, tensor, IPC -- before any allocation, collective or
        write; it refuses because some module's method answers, and
        ``_model_load_weights_direct`` (:570, reached from :487) writes
        ``param`` straight, with no post-load hook to re-pack. A configuration
        can declare paired scales and select no paired module at all (a
        full-attention pattern with both ``quantize_attn_projections`` and
        ``quantize_indexer_q_projection`` off), and then nothing blocks a direct
        write to ``lm_head.weight`` -- so the guard asks the constructed model,
        not just the config. The ``_mistral5_mxfp8_packed`` marker is deliberately
        NOT what it asks: ``loader.py`` runs ``load_weights`` (:1475) before
        ``process_weights_after_loading`` (:1496), which is what packs and sets
        the marker, so requiring it here would reject a perfectly good first
        load. Every miss is a refusal rather than a silent fallback: the control
        path stays available by removing the key.
        """
        from sglang.srt.layers.quantization import mistral5_lm_head as fp8
        from sglang.srt.layers.quantization.mistral5_quant import (
            Mistral5Mxfp8LinearMethod,
            Mistral5QuantConfig,
        )

        request = f"{fp8.OVERRIDE_KEY}=true"
        remove = " Remove the key to run the BF16 head this launch runs today."
        if not fp8.source_weight_ok(weight):
            return (
                f"{request} packs the resident target head at load, which needs a "
                f"contiguous strided BF16 CUDA Parameter; lm_head.weight is "
                f"{weight.dtype} {tuple(weight.shape)} on {weight.device} with "
                f"layout {weight.layout}.{remove}"
            )
        parallel = get_parallel()
        tp2 = parallel.tp_size == 2 and parallel.attn_tp_size == 2
        full_vocab, hidden = fp8.APPROVED_HEAD_SHAPE
        expected_shape = (full_vocab // 2, hidden) if tp2 else fp8.APPROVED_HEAD_SHAPE
        if tuple(weight.shape) != expected_shape:
            return (
                f"{request} is priced for the untied Nano target head "
                f"{expected_shape}, not {tuple(weight.shape)}.{remove}"
            )
        if (
            any(
                getattr(config, "tie_word_embeddings", False)
                for config in (self.config, self.text_config)
            )
            or weight is self.model.language_model.embed_tokens.weight
        ):
            return (
                f"{request} packs a copy of the output head only, so a tied "
                "embedding/head (tok_embeddings == output.weight) would keep "
                "scoring rows the checkpoint no longer has."
            )
        if tp2:
            if not (
                parallel.world_size == 2
                and parallel.attn_dp_size == 1
                and parallel.moe_dp_size == 1
                and parallel.pp_size == 1
                and parallel.moe_ep_size == 1
                and parallel.attn_cp_size == 1
                and parallel.attn_dcp_size == 1
                and parallel.config.nnodes == 1
                and parallel.config.dp_size == 1
                and parallel.config.ep_size == 1
                and parallel.tp_rank in (0, 1)
                and parallel.attn_tp_rank == parallel.tp_rank
            ):
                return (
                    f"{request} needs one node with tp/attn_tp=2 and dp/pp/ep=1, "
                    "no context splitting, and matching TP ranks; got "
                    f"world/tp/attn_tp={parallel.world_size}/{parallel.tp_size}/"
                    f"{parallel.attn_tp_size}, dp/pp/ep="
                    f"{parallel.attn_dp_size}/{parallel.pp_size}/"
                    f"{parallel.moe_ep_size}, ranks={parallel.tp_rank}/"
                    f"{parallel.attn_tp_rank}.{remove}"
                )
            head = self.lm_head
            local_vocab = full_vocab // 2
            start = parallel.tp_rank * local_vocab
            end = start + local_vocab
            shard = getattr(head, "shard_indices", None)
            if (
                getattr(head, "tp_size", None) != 2
                or getattr(head, "use_attn_tp_group", True) is not False
                or getattr(head, "org_vocab_size", None) != full_vocab
                or getattr(head, "num_embeddings", None) != full_vocab
                or getattr(head, "num_embeddings_padded", None) != full_vocab
                or getattr(head, "num_embeddings_per_partition", None) != local_vocab
                or getattr(head, "embedding_dim", None) != hidden
                or getattr(self.text_config, "vocab_size", None) != full_vocab
                or getattr(self.text_config, "hidden_size", None) != hidden
                or (
                    getattr(shard, "padded_org_vocab_start_index", None),
                    getattr(shard, "padded_org_vocab_end_index", None),
                    getattr(shard, "org_vocab_start_index", None),
                    getattr(shard, "org_vocab_end_index", None),
                )
                != (start, end, start, end)
            ):
                return (
                    f"{request} needs the rank {parallel.tp_rank} local half "
                    f"[{local_vocab}, {hidden}] of the untied {full_vocab} x "
                    f"{hidden} Nano head, with matching ParallelLMHead shard "
                    f"metadata; got {tuple(weight.shape)} and shard {shard}.{remove}"
                )
        elif (
            parallel.tp_size != 1
            or parallel.attn_tp_size != 1
            or parallel.attn_dp_size != 1
        ):
            return (
                f"{request} needs one rank; this launch is tp/attn_tp/attn_dp = "
                f"{parallel.tp_size}/{parallel.attn_tp_size}/"
                f"{parallel.attn_dp_size}, and a sharded head has not been run "
                f"with this store.{remove}"
            )
        if not get_exec().features.enable_fp32_lm_head:
            return (
                f"{request} exists to hand the target FP32 logits from an FP32 "
                "store, so it requires --enable-fp32-lm-head (the shared "
                "rowwise-FP8 refusal under that flag stays in force for "
                f"Flash-Next).{remove}"
            )
        quant_config = self.quant_config
        if not (
            isinstance(quant_config, Mistral5QuantConfig)
            and quant_config.has_mxfp8_linears
            and quant_config.use_mxfp8_linears
            and any(
                isinstance(
                    getattr(module, "quant_method", None), Mistral5Mxfp8LinearMethod
                )
                for module in self.model.language_model.modules()
            )
        ):
            return (
                f"{request} needs a paired-MXFP8 Nano checkpoint (params.json "
                "quantization block, --quantization mistral5_mxfp4) that selects "
                "at least one paired linear in this target, because that module is "
                "what blocks an online weight update from leaving this packed head "
                "behind, and this model was given none."
            )
        index = weight.device.index
        if index is None:
            index = torch.cuda.current_device()
        capability = torch.cuda.get_device_capability(index)
        if capability != (12, 0):
            return (
                f"{request} is written for exact SM120 and cuda:{index} is "
                f"SM{capability[0]}{capability[1]}.{remove}"
            )
        return None

    def _prepare_fp8_lm_head(self) -> None:
        """Build or refresh the derived FP8 copy of the approved target head.

        Run from every place this model finalizes weights -- the end of both
        ``load_weights`` paths and ``post_load_weights`` -- so the capture-safe
        pass of the startup weight-load overlap, the commit that follows it and
        a repeated post-load all end with a buffer holding the bytes the
        checkpoint has NOW, in the storage a captured graph already points at
        (``mistral5_lm_head.refresh_lm_head``). An opt-in this launch cannot
        honour fails at finalization instead of serving the control silently, a
        finalization that cannot be honoured (inside a capture, or with the head
        on a device another thread owns) fails instead of leaving a pack whose
        source may have moved underneath it, and only a not-yet-materialized
        (meta) head defers -- every load path finalizes again.
        """
        if not self._fp8_lm_head_opt_in:
            return
        weight = getattr(self.lm_head, "weight", None)
        if weight is None or weight.device.type == "meta":
            return  # true deferral: not loaded yet, and every load path ends again
        from sglang.srt.layers.quantization import mistral5_lm_head as fp8

        if weight.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"{fp8.OVERRIDE_KEY}=true was finalized inside a CUDA graph capture, "
                "where it can neither pack (the buffers would come from the graph's "
                "private pool) nor refresh the resident buffers a replay "
                "dereferences. Finalize the weights outside capture."
            )
        refusal = self._fp8_lm_head_refusal(weight)
        if refusal is not None:
            raise ValueError(refusal)
        index = weight.device.index
        if index is not None and index != torch.cuda.current_device():
            raise ValueError(
                f"{fp8.OVERRIDE_KEY}=true packs lm_head.weight where it is resident, "
                f"and {weight.device} is not this thread's current CUDA device "
                f"(cuda:{torch.cuda.current_device()})."
            )
        prepared = getattr(self.lm_head, fp8.PREPARED_ATTR, None)
        derived_bytes = weight.numel() + weight.shape[0] * torch.float32.itemsize
        setattr(self.lm_head, fp8.PREPARED_ATTR, fp8.refresh_lm_head(prepared, weight))
        if prepared is None:
            logger.info(
                "Mistral 5: FP8 target output head prepared for %d vocabulary rows "
                "of %d hidden; %d MiB of FP8 values and row scales resident next to "
                "the full BF16 weight the control and unmapped draft keep reading",
                weight.shape[0],
                weight.shape[1],
                derived_bytes // (1 << 20),
            )

    def post_load_weights(self) -> None:
        self.model.language_model.finalize_weights()
        self._prepare_fp8_lm_head()


class Mistral5ForConditionalGeneration(Mistral5ForCausalLM):
    """Mistral 5 VLM: text backbone + 30L Pixtral ViT + 2x2 patch merger +
    tanh-GELU vision-language adapter."""

    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.has_vision = getattr(
            config, "vision_config", None
        ) is not None and not getattr(config, "language_model_only", False)
        if self.has_vision:
            from sglang.srt.models.pixtral import (
                PATCH_MERGE,
                PatchMerger,
                VisionTransformer,
            )

            self.vision_args = _extract_vision_args(config)
            self.vision_encoder = VisionTransformer(self.vision_args)
            if self.vision_args.add_pre_mm_projector_layer_norm:
                self.pre_mm_projector_norm = RMSNorm(
                    self.vision_args.hidden_size, eps=1e-5
                )
            else:
                self.pre_mm_projector_norm = None
            if self.vision_args.mm_projector_id == PATCH_MERGE:
                self.patch_merger = PatchMerger(
                    vision_encoder_dim=self.vision_args.hidden_size,
                    spatial_merge_size=self.vision_args.spatial_merge_size,
                    use_mlp_bias=False,
                )
            else:
                self.patch_merger = None
            gelu_tanh = bool(
                getattr(
                    config.vision_config,
                    "projector_gelu_tanh_approximate",
                    True,
                )
            )
            self.vision_language_adapter = Mistral5VisionLanguageAdapter(
                self.vision_args.hidden_size,
                self.text_config.hidden_size,
                bias=self.vision_args.adapter_bias,
                gelu_tanh_approximate=gelu_tanh,
            )

    def pad_input_ids(self, input_ids: List[int], mm_inputs: MultimodalInputs):
        return MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(
            input_ids, mm_inputs
        )

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        # Unpack stacked features in item-major order. The complete pipeline is
        # run per image below so attention masks and rotary intermediates are
        # bounded to one image. A padded feature's grid remains ambiguous and is
        # derived from its tensor shape, as in the Pixtral port.
        images = []
        for item in items:
            feature = item.feature
            batch = feature if feature.dim() == 4 else feature.unsqueeze(0)
            images.extend(batch[i : i + 1] for i in range(batch.shape[0]))
        # Run the complete vision pipeline separately so no encoder call sees
        # multiple images and full-width intermediates do not accumulate.
        projected = []
        for image in images:
            image_features = self.vision_encoder([image])
            if self.pre_mm_projector_norm is not None:
                image_features = self.pre_mm_projector_norm(
                    image_features.view(-1, image_features.shape[-1])
                )
            if self.patch_merger is not None:
                # PatchMerger consumes flattened patch rows even when the
                # optional pre-projector norm is absent.
                if image_features.dim() != 2:
                    image_features = image_features.view(-1, image_features.shape[-1])
                patch_size = self.vision_args.patch_size
                image_features = self.patch_merger(
                    image_features,
                    image_sizes=[
                        (
                            image.shape[-2] // patch_size,
                            image.shape[-1] // patch_size,
                        )
                    ],
                )
            projected.append(self.vision_language_adapter(image_features))
            # Release the full-width intermediates before the next encoder call.
            del image_features
        if len(projected) == 1:
            return projected[0]
        # The unnormalized, unmerged path retains the encoder's batch axis.
        concat_dim = 1 if projected[0].dim() == 3 else 0
        return torch.cat(projected, dim=concat_dim)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        del positions, kwargs
        if self.has_vision and input_embeds is None:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model.language_model,
                multimodal_model=self,
            )
        else:
            hidden_states = self.model.language_model(
                input_ids, forward_batch, input_embeds
            )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()
        partial_tracker: dict[str, set[str]] = {}
        coverage = _WeightLoadCoverage(self.text_config)
        ckpt_to_block = {
            ckpt_id: block_id
            for block_id, ckpt_id in enumerate(self.text_config.ckpt_layer_ids)
        }
        for name, loaded_weight in weights:
            if name.startswith(MISTRAL5_DRAFT_PREFIXES):
                continue
            if name.startswith(MISTRAL5_VISION_PREFIXES):
                # language_model_only (e.g. --json-model-override-args
                # '{"language_model_only":true}') builds no tower, so the vision
                # tensors stay in the checkpoint unread and no param is missing.
                if not self.has_vision or "fake_quantizer.qscale_act" in name:
                    continue
                _load_simple_param(
                    params_dict, loaded, name, loaded_weight, coverage=coverage
                )
                continue
            self._load_text_weight(
                name,
                loaded_weight,
                params_dict=params_dict,
                loaded=loaded,
                ckpt_to_block=ckpt_to_block,
                partial_tracker=partial_tracker,
                coverage=coverage,
            )
        coverage.report(params_dict)
        self.model.language_model.finalize_weights()
        self._prepare_fp8_lm_head()
        warn_unloaded_params(params_dict, loaded)


EntryClass = [Mistral5ForCausalLM, Mistral5ForConditionalGeneration]
