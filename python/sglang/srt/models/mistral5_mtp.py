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
"""Mistral 5 built-in Multi-Token Prediction (MTP) draft model.

Adapted from upstream SGLang PR #59465 ("[Model] Add Day-0 support for Mistral 5",
``sgl-project/sglang`` @ 3ea0f99cd82dbb57b98f2470368cc75175ec2aaf,
``python/sglang/srt/models/mistral5_mtp.py``) to this tree's TP1 interfaces.
The draft math is unchanged. Upstream PR #59465 slices after attention, which
still pays full dense attention; this tree instead keeps the optional
sequence-parallel branch out of the TP1 build and, for eligible eager draft
EXTEND batches, writes every K/V but runs dense attention only on
finishing tails. DRAFT_EXTEND_V2 keeps dense attention and KV writes for every
physical row, then computes only consumed rows after attention; other modes
retain the full unsliced path.

One repeated layer (``mtp_layers.0``) serves every speculative step: the previous
step's final-normed hidden state and the next token's embedding are RMS-normed
(``mtp_norm_e``, ``mtp_norm_h``), concatenated and projected via ``mtp_linear``,
run through a single-residual NoPE MQA + MXFP4 Latent MoE block (with the
pre-attention shortcut MoE on Nano, where ``mtp_shortcut_moe=True``), and finally
RMS-normed via ``mtp_norm`` before the target's LM head. The draft reuses the
target's ``embed_tokens`` through the shared EAGLE hooks and shares ``lm_head``
when no hot map is present. With FR-Spec, ``set_embed_and_head`` packs the ordered
BF16 hot rows into a draft-local FP8 head; the target's full head and embedding
remain untouched.

The draft's attention is dense MQA (``use_dsa=False``): its KV pool has one
physical block at layer 0 and no index cache, so the ``attention.indexer.*``
tensors the checkpoint ships for ``mtp_layers.0`` are skipped on purpose (see
:func:`load_weights`). Everything else the draft reads is mapped through
``models/mistral5.py``'s public block mapper with the same fail-closed
:class:`_WeightLoadCoverage` the target uses, so a partially mapped expert bank or
a missing QKV shard cannot boot silently.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from itertools import accumulate
from typing import TYPE_CHECKING, Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.models.mistral5 import (
    _TOP_LEVEL_TEXT_KEYS,
    MISTRAL5_VISION_PREFIXES,
    Mistral5MTPDecoderLayer,
    _check_parallel_layout,
    _load_linear_tensor,
    _load_simple_param,
    _nano_gemv_decode_scope,
    _WeightLoadCoverage,
    _wide_native_draft,
    load_mistral5_block_weight,
    warn_unloaded_params,
)
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.utils import add_prefix, is_sm120

if TYPE_CHECKING:
    from sglang.srt.layers.quantization import QuantizationConfig

# The one physical draft block, at checkpoint layer index 0.
_MTP_BLOCK_PREFIX = "mtp_layers.0."
# Draft-only norms: checkpoint name -> destination parameter.
_DRAFT_NORMS = {
    "mtp_norm_e.weight": "mtp.enorm.weight",
    "mtp_norm_h.weight": "mtp.hnorm.weight",
    "mtp_norm.weight": "mtp.final_layernorm.weight",
}
_EH_PROJ_PREFIX = "mtp_linear."
# Dense draft attention has no indexer, so these draft-block tensors have no
# destination (the target's DSA blocks do). Checked here rather than left to the
# block mapper, because their shapes are validated against the *target's* index
# geometry, which the draft's own ``mtp_dsa_config`` need not agree with.
_SKIPPED_BLOCK_SUBKEY_PREFIX = "attention.indexer."
# Nano's ``mtp_linear.qscale_weight`` carries one F32 UE8M0 scale per 1x32 block
# of the projection's input dimension.
_QSCALE_BLOCK = 32
# Namespaces of the same checkpoint that another entry point loads: the target's
# text blocks, the Pixtral tower, and any draft block beyond the one this model
# is built from (``mtp_n_layers == 1``: one physical block serves every
# prediction step; ``depth`` is separate from the physical layer count).
_TARGET_ONLY_PREFIXES = ("layers.", "mtp_layers.") + MISTRAL5_VISION_PREFIXES
# Draft-local prepared head. The target uses PREPARED_ATTR on its own module;
# keeping a separate attribute leaves unmapped target sharing untouched.
_MTP_FP8_PREPARED_ATTR = "_mistral5_mtp_fp8_head"

logger = logging.getLogger(__name__)
_tail_prefill_logged_paths: set[str] = set()


def _is_native_eagle(algorithm) -> bool:
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    if isinstance(algorithm, str):
        return algorithm.upper() in ("EAGLE", "NEXTN")
    return algorithm is SpeculativeAlgorithm.EAGLE


def _native_tail_prefill_config(
    config: PretrainedConfig, *, allow_tp2: bool = False
) -> bool:
    """Whether this is the bundled Nano draft eligible for tail prefill.

    ``allow_tp2`` admits the native two-rank topology for FR-Spec paths.
    """
    try:
        if not _is_native_eagle(get_spec().speculative_algorithm):
            return False
        if not _wide_native_draft(config):
            return False
        from sglang.srt.layers.attention.mistral5_dsa_backend import (
            _single_rank_without_replicas,
        )

        parallel = get_parallel()
        tp2 = False
        if allow_tp2 and parallel.tp_size == 2:
            from sglang.srt.layers.attention.mistral5_gdp_backend import (
                _native_tp2_topology,
            )

            tp2 = _native_tp2_topology(parallel)
        # Heretic Nano has mtp_n_layers=1 (one physical block); depth=3
        # prediction steps reuse it.
        return (
            int(getattr(config, "mtp_n_layers", 0) or 0) == 1
            and bool(getattr(config, "mtp_shortcut_moe", False))
            and int(getattr(config, "num_key_value_heads", 0) or 0) == 1
            and (
                (
                    parallel.attn_tp_size == 1
                    and parallel.tp_size == 1
                    and _single_rank_without_replicas()
                )
                or tp2
            )
            and is_sm120()
        )
    except (
        AssertionError,
        AttributeError,
        ValueError,
        RuntimeError,
        TypeError,
        ImportError,
        KeyError,
    ):
        return False


def _native_decode_tail_select_index(
    forward_batch: ForwardBatch,
    config: PretrainedConfig,
    lm_head: nn.Module,
    logits_processor: LogitsProcessor,
) -> Optional[torch.Tensor]:
    """Device indices for the consumed row of each fixed-width request."""
    if forward_batch.forward_mode != ForwardMode.DRAFT_EXTEND_V2:
        return None
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if is_batch_invariant_mode_enabled():
        return None
    spec = get_spec()
    if (
        getattr(spec, "enable_multi_layer_eagle", False)
        or spec.speculative_eagle_topk != 1
        or spec.speculative_num_draft_tokens != 4
        or getattr(spec, "speculative_adaptive", False)
        or not _native_tail_prefill_config(config, allow_tp2=True)
    ):
        return None
    weight = getattr(lm_head, "weight", None)
    if (
        weight is None
        or weight.ndim != 2
        or weight.shape[0] != 65536
        or logits_processor.do_tensor_parallel_all_gather
        or logits_processor.do_tensor_parallel_all_gather_dp_attn
    ):
        return None
    spec_info = forward_batch.spec_info
    accept = getattr(spec_info, "num_accept_tokens", None)
    if (
        not isinstance(accept, torch.Tensor)
        or accept.ndim != 1
        or accept.dtype not in (torch.int32, torch.int64)
        or accept.device != forward_batch.input_ids.device
        or getattr(spec_info, "num_tokens_per_req", None) != 4
        or accept.shape[0] * 4 != forward_batch.input_ids.shape[0]
    ):
        return None
    # Zero is the eager padding sentinel; graph padding already uses the
    # physical width. Normalize only that sentinel so both paths gather the
    # same rows. Valid accept lengths are 1..4 and remain unchanged.
    accept = torch.where(accept == 0, 4, accept)
    # All arithmetic stays on device: graph replay updates this same accept
    # buffer, and eager batches never need a host readback to gather rows.
    return (
        torch.arange(accept.shape[0], dtype=torch.long, device=accept.device) * 4
        + accept.to(torch.long)
        - 1
    )


def _cpu_ints(value) -> Optional[list[int]]:
    """Read host metadata without ever synchronizing a device tensor."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            return None
        value = value.detach().tolist()
    elif isinstance(value, (list, tuple)) and all(isinstance(x, int) for x in value):
        value = list(value)
    else:
        return None
    if not isinstance(value, list):
        return None
    try:
        return [int(x) for x in value]
    except (TypeError, ValueError):
        return None


def _device_indices(values: list[int], device: torch.device) -> torch.Tensor:
    """Copy host indices without a blocking host-to-device upload."""
    if not values:
        return torch.empty(0, dtype=torch.long, device=device)
    host = torch.tensor(values, dtype=torch.long, pin_memory=torch.cuda.is_available())
    return host.to(device, non_blocking=True)


def _log_tail_prefill_dispatch(
    path: str, input_rows: int, finishing_queries: int, marker_supplied: bool
) -> None:
    """Log each eligible tail-prefill path exactly once per process."""
    if path in _tail_prefill_logged_paths:
        return
    _tail_prefill_logged_paths.add(path)
    logger.info(
        "LeChonk MTP %s: input_rows=%d finishing_queries=%d nonfinal_marker=%s",
        path,
        input_rows,
        finishing_queries,
        "yes" if marker_supplied else "no",
    )


def _tail_prefill_plan(forward_batch: ForwardBatch, num_tokens: int):
    """Return the private paged-decode plan inputs, or decline the fast path."""
    if num_tokens == 0 or forward_batch.forward_mode != ForwardMode.EXTEND:
        return None
    if not _is_native_eagle(getattr(forward_batch, "spec_algorithm", None)):
        return None
    if (
        forward_batch.return_logprob
        or getattr(forward_batch, "is_prefill_only", False)
        or getattr(forward_batch, "return_hidden_states_before_norm", False)
        or forward_batch.capture_hidden_mode != CaptureHiddenMode.LAST
        or getattr(forward_batch, "num_padding", None) is not None
        or getattr(forward_batch, "can_run_dp_prefill_cuda_graph", False)
    ):
        return None
    if (
        getattr(forward_batch, "extend_num_tokens", None) is not None
        and forward_batch.extend_num_tokens != num_tokens
    ):
        return None
    if getattr(forward_batch, "num_token_non_padded_cpu", None) not in (
        None,
        num_tokens,
    ):
        return None

    hidden_states = getattr(
        getattr(forward_batch, "spec_info", None), "hidden_states", None
    )
    batch_size = forward_batch.batch_size
    if (
        hidden_states is None
        or hidden_states.shape[0] != num_tokens
        or batch_size <= 0
        or forward_batch.input_ids.shape[0] != num_tokens
        or forward_batch.out_cache_loc.shape[0] != num_tokens
        or forward_batch.positions.shape[0] != num_tokens
        or forward_batch.req_pool_indices.shape[0] != batch_size
        or forward_batch.seq_lens.shape[0] != batch_size
    ):
        return None

    extend_lens = _cpu_ints(getattr(forward_batch, "extend_seq_lens_cpu", None))
    seq_lens = _cpu_ints(getattr(forward_batch, "seq_lens_cpu", None))
    if (
        extend_lens is None
        or seq_lens is None
        or len(extend_lens) != batch_size
        or len(seq_lens) != batch_size
        or any(length <= 0 for length in extend_lens)
        or sum(extend_lens) != num_tokens
        or any(seq < extend for seq, extend in zip(seq_lens, extend_lens))
    ):
        return None
    prefix_lens = _cpu_ints(getattr(forward_batch, "extend_prefix_lens_cpu", None))
    if prefix_lens is not None and (
        len(prefix_lens) != batch_size
        or any(
            seq - prefix != extend
            for seq, prefix, extend in zip(seq_lens, prefix_lens, extend_lens)
        )
    ):
        return None

    # A private eager wrapper is valid only outside every graph replay path.
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.attention.mistral5_dsa_backend import (
        _ordinary_eager_step,
    )

    if is_batch_invariant_mode_enabled() or not _ordinary_eager_step():
        return None

    from sglang.srt.model_executor.forward_context import get_attn_backend

    try:
        backend = get_attn_backend()
    except (AssertionError, AttributeError, RuntimeError):
        return None
    dense_backend = getattr(backend, "_dense_backend", None)
    if dense_backend is None:
        dense_backend = getattr(backend, "full_attn_backend", backend)
    try:
        from sglang.srt.layers.attention.flashinfer_backend import (
            FlashInferAttnBackend,
        )
    except ImportError:
        return None
    if not isinstance(dense_backend, FlashInferAttnBackend):
        return None

    spec_info = getattr(forward_batch, "spec_info", None)
    if (
        getattr(backend, "enable_mis", False)
        or getattr(dense_backend, "enable_mis", False)
        or getattr(spec_info, "custom_mask", None) is not None
        or getattr(forward_batch, "cross_attention_custom_mask", None) is not None
    ):
        return None

    metadata = getattr(dense_backend, "forward_metadata", None)
    pool = getattr(dense_backend, "token_to_kv_pool", None)
    if (
        dense_backend.prefill_backend != "fa2"
        or dense_backend.decode_backend != "fa2"
        or dense_backend.flashinfer_kv_cache_dtype != torch.float8_e4m3fn
        or dense_backend.page_size != 64
        or dense_backend.num_wrappers != 1
        or dense_backend.dispatch_reason is not None
        or dense_backend.use_sliding_window_kv_pool
        or dense_backend.prefill_uses_dequant_workspace
        or dense_backend.decode_uses_dequant_workspace
        or dense_backend.skip_prefill
        or metadata is None
        or getattr(metadata, "use_ragged", True)
        or getattr(pool, "dtype", None) != torch.float8_e4m3fn
    ):
        return None

    multi_item_params = getattr(metadata, "multi_item_params", None)
    prefill_wrappers = getattr(metadata, "prefill_wrappers", None)
    if (
        (multi_item_params is not None and multi_item_params.is_enabled())
        or not prefill_wrappers
        or any(
            getattr(wrapper, "_kv_layout", None) != "NHD"
            or getattr(wrapper, "_custom_mask_buf", None) is not None
            or getattr(wrapper, "_mask_indptr_buf", None) is not None
            for wrapper in prefill_wrappers
        )
    ):
        return None

    # None means that the producer has not supplied an unfinished-row identity:
    # conservatively attend one tail for every request instead of guessing.
    nonfinal = getattr(
        getattr(forward_batch, "spec_info", None),
        "prefill_nonfinal_chunk_index",
        None,
    )
    if nonfinal is not None and (
        isinstance(nonfinal, bool)
        or not isinstance(nonfinal, int)
        or not 0 <= nonfinal < batch_size
    ):
        return None
    finish_requests = [index for index in range(batch_size) if index != nonfinal]
    tail_rows = []
    offset = 0
    for index, length in enumerate(extend_lens):
        if index != nonfinal:
            tail_rows.append(offset + length - 1)
        offset += length
    return (
        dense_backend,
        finish_requests,
        tail_rows,
        [seq_lens[index] for index in finish_requests],
        nonfinal is not None,
    )


def _write_tail_kv(
    backend, layer, forward_batch: ForwardBatch, k: torch.Tensor, v: torch.Tensor
) -> None:
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    backend.token_to_kv_pool.set_kv_buffer(
        layer,
        KVWriteLoc(
            forward_batch.out_cache_loc,
            getattr(backend.forward_metadata, "swa_out_cache_loc", None),
        ),
        k,
        v,
        *backend._kv_write_scales(layer),
    )


def _paged_tail_attention(
    backend,
    layer,
    q: torch.Tensor,
    forward_batch: ForwardBatch,
    tail_requests: torch.Tensor,
    seq_lens_host: list[int],
) -> torch.Tensor:
    """One-query decode over each finisher's complete token-index history."""
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper

    from sglang.kernels.ops.attention.utils import (
        create_flashinfer_kv_indices_triton,
    )

    count = len(seq_lens_host)
    device = q.device
    req_pool_indices = forward_batch.req_pool_indices[tail_requests]
    seq_lens = forward_batch.seq_lens[tail_requests]
    kv_indptr = torch.zeros(count + 1, dtype=torch.int32, device=device)
    kv_indptr[1:] = torch.cumsum(seq_lens, dim=0).to(torch.int32)
    kv_indices = torch.empty(sum(seq_lens_host), dtype=torch.int32, device=device)
    create_flashinfer_kv_indices_triton[(count,)](
        backend.req_to_token_pool.req_to_token,
        req_pool_indices,
        seq_lens,
        kv_indptr,
        None,
        kv_indices,
        backend.req_to_token_pool.req_to_token.shape[1],
    )

    # SGLang's FlashInfer indices are token slots, so its paged wrapper uses
    # page_size=1 even though the allocator pages are 64 tokens.
    pin_memory = torch.cuda.is_available()
    kv_indptr_host = torch.tensor(
        [0, *accumulate(seq_lens_host)],
        dtype=torch.int32,
        pin_memory=pin_memory,
    )
    kv_last_page_len_host = torch.ones(count, dtype=torch.int32, pin_memory=pin_memory)
    wrapper = BatchDecodeWithPagedKVCacheWrapper(
        backend.workspace_buffer,
        "NHD",
        backend="fa2",
        use_tensor_cores=True,
    )
    wrapper.begin_forward(
        kv_indptr_host,
        kv_indices,
        kv_last_page_len_host,
        layer.tp_q_head_num,
        layer.tp_k_head_num,
        layer.head_dim,
        1,
        q_data_type=q.dtype,
        kv_data_type=torch.float8_e4m3fn,
        non_blocking=True,
        fixed_split_size=getattr(backend, "decode_split_tile_size", None),
        disable_split_kv=bool(getattr(backend, "disable_cuda_graph_kv_split", False)),
    )
    kv_cache = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    return wrapper.forward(
        q,
        kv_cache,
        sm_scale=layer.scaling,
        logits_soft_cap=layer.logit_cap,
        k_scale=layer.k_scale_float,
        v_scale=layer.v_scale_float,
    ).view(-1, layer.tp_q_head_num * layer.head_dim)


def _effective_logits_width(lm_head, processor_vocab_size: int) -> int:
    weight = getattr(lm_head, "weight", None)
    if weight is not None and weight.ndim > 0 and weight.shape[0] > 0:
        return min(int(weight.shape[0]), int(processor_vocab_size))
    return int(processor_vocab_size)


class _Mistral5MTPLogitsProcessor(LogitsProcessor):
    """Route the draft's packed hot head through the Nano FP32 kernel."""

    def _compute_lm_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        weight = getattr(lm_head, "weight", None)
        prepared = getattr(lm_head, _MTP_FP8_PREPARED_ATTR, None)
        use_lora = hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora")
        if prepared is not None and not use_lora:
            from sglang.kernels.ops.gemm.sm120_online_fp8 import rowwise_scale_of

            if (
                prepared.weight is not weight
                or rowwise_scale_of(weight) is not prepared.scale
            ):
                raise RuntimeError(
                    "Mistral 5 MTP FP8 head has stale weight or row-scale metadata"
                )
        elif (
            not use_lora and weight is not None and weight.dtype is torch.float8_e4m3fn
        ):
            from sglang.kernels.ops.gemm.sm120_online_fp8 import rowwise_scale_of

            if rowwise_scale_of(weight) is None:
                raise RuntimeError(
                    "Mistral 5 MTP FP8 lm_head weight is missing its rowwise scale"
                )

        if not (
            self.use_fp32_lm_head
            and embedding_bias is None
            and not use_lora
            and prepared is not None
        ):
            return super()._compute_lm_head(hidden_states, lm_head, embedding_bias)

        from sglang.srt.layers.quantization.mistral5_lm_head import (
            MAX_ROWS,
            lm_head_fp32_logits,
        )

        # The kernel is a 2-D, row-major BF16 contract. Reshape/contiguous
        # preserves the normal processor's arbitrary leading dimensions; the
        # row chunk bound is only the kernel's launch tile limit, not a new
        # batch restriction. Empty batches still return FP32 logits.
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, shape[-1]).contiguous()
        if x.dtype is not torch.bfloat16:
            x = x.to(torch.bfloat16)
        vocab = prepared.weight.shape[0]
        if x.shape[0] == 0:
            return x.new_empty((0, vocab), dtype=torch.float32).reshape(
                (*shape[:-1], vocab)
            )
        if x.shape[0] <= MAX_ROWS:
            logits = lm_head_fp32_logits(x, prepared)
            if logits is None:
                raise RuntimeError(
                    "Mistral 5 MTP FP8 head could not project "
                    f"{x.shape[0]} rows with shape {tuple(x.shape)}"
                )
        else:
            logits = x.new_empty((x.shape[0], vocab), dtype=torch.float32)
            for start in range(0, x.shape[0], MAX_ROWS):
                stop = min(start + MAX_ROWS, x.shape[0])
                chunk = lm_head_fp32_logits(x[start:stop], prepared)
                if chunk is None:
                    raise RuntimeError(
                        "Mistral 5 MTP FP8 head could not project "
                        f"{x.shape[0]} rows with shape {tuple(x.shape)}"
                    )
                logits[start:stop].copy_(chunk)
        return logits.reshape((*shape[:-1], vocab))


class Mistral5MTPLayer(nn.Module):
    """``[enorm(e) ; hnorm(h)] -> eh_proj -> draft block -> final norm``."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        hidden = config.hidden_size
        self.enorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        # Replicated, not sharded: the draft is one narrow projection and the
        # checkpoint stores it whole (BF16 [hidden, 2*hidden] plus the paired
        # ``qscale_weight``, routed to ``weight_scale_inv`` by the quant method).
        self.eh_proj = ReplicatedLinear(
            2 * hidden,
            hidden,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("eh_proj", prefix),
        )
        # Draft KV pool holds this single attention layer as layer 0, and it is
        # dense MQA: ``use_dsa=False`` leaves ``self_attn.indexer`` unset, which
        # is also what tells the block mapper to skip the indexer tensors.
        self.block = Mistral5MTPDecoderLayer(
            config,
            0,
            quant_config,
            add_prefix("block", prefix),
            shortcut_moe=bool(getattr(config, "mtp_shortcut_moe", False)),
            use_dsa=False,
        )
        self.final_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)

    def forward(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        select_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_embeds.shape[0] == 0:
            # Idle (0-token) batch: the fusion projection has no rows to quantize,
            # so the block runs on the empty hidden states as-is.
            return self.final_layernorm(self.block(input_embeds, forward_batch))
        x, _ = self.eh_proj(
            torch.cat((self.enorm(input_embeds), self.hnorm(hidden_states)), dim=-1)
        )
        x = self.block(x, forward_batch, select_index=select_index)
        return self.final_layernorm(x)


class Mistral5ForCausalLMMTP(nn.Module):
    """Native same-checkpoint MTP draft for Mistral 5 Nano / Flash."""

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
        self.image_token_id = getattr(config, "image_token_id", 10)
        # Same vocab-parallel layout as the target, which is what the shared
        # embedding below relies on.
        self.embed_tokens = VocabParallelEmbedding(
            text_config.vocab_size,
            text_config.hidden_size,
            use_attn_tp_group=is_dp_attention_enabled(),
            prefix=add_prefix("model.language_model.embed_tokens", prefix),
        )
        self.mtp = Mistral5MTPLayer(
            text_config, quant_config, prefix=add_prefix("mtp", prefix)
        )
        self.lm_head: nn.Module = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=None,
            use_attn_tp_group=get_parallel().config.enable_dp_lm_head,
            prefix=add_prefix("lm_head", prefix),
        )
        from sglang.srt.layers.quantization.mistral5_lm_head import (
            fp8_lm_head_requested,
        )

        self._fp8_lm_head_opt_in = fp8_lm_head_requested()
        self.logits_processor = (
            _Mistral5MTPLogitsProcessor(text_config)
            if self._fp8_lm_head_opt_in
            else LogitsProcessor(text_config)
        )
        self._native_tail_prefill: Optional[bool] = None
        self.nano_w4_recorder = None
        capture_dir = os.environ.get("SGLANG_NANO_W4_CAPTURE_DIR")
        if capture_dir:
            try:
                from sglang.srt.models.mistral5_confidence_capture import (
                    create_nano_w4_recorder,
                )

                self.nano_w4_recorder = create_nano_w4_recorder(
                    capture_dir,
                    text_config,
                    quant_config,
                    self.embed_tokens.weight.device,
                )
            except Exception:
                logger.exception("Nano W4 confidence recorder initialization failed")

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.embed_tokens

    def get_embed_and_head(self):
        return self.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        config = self.text_config
        pack = (
            getattr(self, "_fp8_lm_head_opt_in", False)
            and head is not None
            and tuple(head.shape) == (65536, 3072)
            and head.dtype is torch.bfloat16
            and _wide_native_draft(config)
            and int(getattr(config, "mtp_n_layers", 0) or 0) == 1
            and bool(getattr(config, "mtp_shortcut_moe", False))
            and int(getattr(config, "hidden_size", 0)) == 3072
            and int(getattr(config, "vocab_size", 0)) == 262144
            and int(getattr(config, "num_key_value_heads", 0) or 0) == 1
        )
        packed_weight = None
        if pack:
            from sglang.srt.layers.quantization import mistral5_lm_head as fp8

            # The source rows belong to the target/hot selection. Pack once into
            # fresh draft-owned storage and keep their FP32 scales with it.
            if getattr(
                self.logits_processor, "do_tensor_parallel_all_gather", False
            ) or getattr(
                self.logits_processor,
                "do_tensor_parallel_all_gather_dp_attn",
                False,
            ):
                raise RuntimeError(
                    "Mistral 5 MTP's replicated FP8 hot head requires the "
                    "FR-Spec sharing path to disable TP logits gathering"
                )
            prepared = fp8.prepare_lm_head(head)
            from sglang.kernels.ops.gemm.sm120_online_fp8 import _SCALE_ATTR

            packed_weight = nn.Parameter(prepared.weight, requires_grad=False)
            setattr(packed_weight, _SCALE_ATTR, prepared.scale)
            prepared = fp8.Mistral5Fp8Head(packed_weight, prepared.scale)

        del self.embed_tokens.weight
        self.embed_tokens.weight = embed
        if head is not None and hasattr(self.lm_head, "weight"):
            del self.lm_head.weight
            self.lm_head.weight = packed_weight if pack else head
            if hasattr(self.lm_head, _MTP_FP8_PREPARED_ATTR):
                delattr(self.lm_head, _MTP_FP8_PREPARED_ATTR)
            if pack:
                setattr(self.lm_head, _MTP_FP8_PREPARED_ATTR, prepared)
        torch.cuda.empty_cache()

    def set_lm_head_from_target(self, target_lm_head: nn.Module) -> None:
        self.lm_head = target_lm_head
        torch.cuda.empty_cache()

    def prepare_frspec_rejection(self, hot_token_id, target_vocab_size):
        """Prepare the Nano W4 hot-vocabulary probability expansion."""
        try:
            spec = get_spec()
            eligible = (
                _native_tail_prefill_config(self.text_config, allow_tp2=True)
                and int(self.text_config.hidden_size) == 3072
                and int(self.text_config.vocab_size) == 262144
                and int(spec.speculative_num_steps) == 3
                and int(spec.speculative_eagle_topk) == 1
                and int(spec.speculative_num_draft_tokens) == 4
                and not getattr(spec, "speculative_adaptive", False)
                and self.quant_config.get_name() == "mistral5_mxfp4"
            )
        except (
            AssertionError,
            AttributeError,
            ValueError,
            RuntimeError,
            TypeError,
            ImportError,
            KeyError,
        ):
            return None
        if not eligible:
            return None

        target_vocab_size = int(target_vocab_size)
        model_vocab_size = int(self.text_config.vocab_size)
        if (
            target_vocab_size != model_vocab_size
            or int(self.logits_processor.vocab_size) != model_vocab_size
            or int(self.lm_head.num_embeddings) != model_vocab_size
        ):
            raise ValueError(
                "FR-Spec target vocabulary does not match the Mistral 5 model: "
                f"target={target_vocab_size}, model={model_vocab_size}"
            )
        if (
            not isinstance(hot_token_id, torch.Tensor)
            or hot_token_id.dtype != torch.int64
            or hot_token_id.shape != (65536,)
        ):
            raise ValueError(
                "FR-Spec token map must be a 1D 65536-element torch.int64 tensor"
            )
        if torch.unique(hot_token_id).numel() != hot_token_id.numel():
            raise ValueError("FR-Spec token map must not contain duplicate ids")
        if bool(((hot_token_id < 0) | (hot_token_id >= target_vocab_size)).any()):
            raise ValueError(f"FR-Spec token ids must be in [0, {target_vocab_size})")

        def expand(draft_probs):
            expanded = draft_probs.new_zeros(
                (*draft_probs.shape[:-1], target_vocab_size)
            )
            expanded.index_copy_(-1, hot_token_id, draft_probs)
            return expanded

        return expand

    def get_mtp_flashinfer_draft_backends(self):
        if (
            getattr(self.text_config, "moe_router_bias_space", None) == "score"
            and getattr(self.text_config, "mtp_shortcut_moe", None) is True
            and getattr(self.text_config, "mtp_n_layers", None) == 1
            and getattr(get_spec(), "enable_multi_layer_eagle", None) is False
        ):
            from sglang.srt.layers.attention.mistral5_flashinfer_draft import (
                Mistral5FlashInferAttnBackend,
                Mistral5FlashInferMultiStepDraftBackend,
            )

            return (
                Mistral5FlashInferMultiStepDraftBackend,
                Mistral5FlashInferAttnBackend,
            )

        from sglang.srt.layers.attention.flashinfer_backend import (
            FlashInferAttnBackend,
            FlashInferMultiStepDraftBackend,
        )

        return FlashInferMultiStepDraftBackend, FlashInferAttnBackend

    def _forward_tail(self, input_embeds: torch.Tensor, forward_batch: ForwardBatch):
        if (
            input_embeds.shape[0] == 0
            or forward_batch.forward_mode != ForwardMode.EXTEND
        ):
            return None
        if not self._native_tail_prefill:
            self._native_tail_prefill = _native_tail_prefill_config(self.text_config)
        if not self._native_tail_prefill:
            return None
        plan = _tail_prefill_plan(forward_batch, input_embeds.shape[0])
        if plan is None:
            return None
        backend, finish_requests, tail_rows, seq_lens_host, marker_supplied = plan

        mtp = self.mtp
        block = mtp.block
        hidden_states = forward_batch.spec_info.hidden_states
        x, _ = mtp.eh_proj(
            torch.cat((mtp.enorm(input_embeds), mtp.hnorm(hidden_states)), dim=-1)
        )
        # Every real row keeps the existing fused QKV projection and cache
        # write, including rows whose attention and post-attention work is skipped.
        with _nano_gemv_decode_scope(forward_batch, mtp=True):
            norm_x = block.input_layernorm(x)
            qkv, _ = block.self_attn.qkv_proj(norm_x)
            q, k, v = qkv.split(
                [
                    block.self_attn.q_size,
                    block.self_attn.kv_size,
                    block.self_attn.kv_size,
                ],
                dim=-1,
            )
            attn = block.self_attn.attn
            k = k.view(-1, attn.tp_k_head_num, attn.qk_head_dim)
            v = v.view(-1, attn.tp_v_head_num, attn.v_head_dim)
            _write_tail_kv(backend, attn, forward_batch, k, v)

        tail_requests = _device_indices(finish_requests, x.device)
        tail_rows_tensor = _device_indices(tail_rows, x.device)
        if not finish_requests:
            return (
                x.new_empty((0, x.shape[1])),
                tail_requests,
                0,
                marker_supplied,
            )

        tail_x = x[tail_rows_tensor]
        with _nano_gemv_decode_scope(forward_batch, mtp=True):
            # The routed branch reads the pre-attention source; the shared
            # branch reads the residual after the attention projection.
            routed_input = (
                block.shortcut_input_layernorm(tail_x) if block.shortcut_moe else None
            )
            q_tail = (
                q[tail_rows_tensor]
                .view(-1, attn.tp_q_head_num, attn.head_dim)
                .contiguous()
            )
            attn_out = _paged_tail_attention(
                backend,
                attn,
                q_tail,
                forward_batch,
                tail_requests,
                seq_lens_host,
            )
            attn_out, _ = block.self_attn.o_proj(attn_out)
            tail_x = tail_x + attn_out
            shared_input = block.pre_moe_layernorm(tail_x)
            if routed_input is None:
                routed_input = shared_input
            update = block.moe.finish_routed(
                block.moe.forward_routed_local(routed_input)
            ) + block.moe.shared_experts(shared_input)
            tail_x = tail_x + update
        return (
            mtp.final_layernorm(tail_x),
            tail_requests,
            len(finish_requests),
            marker_supplied,
        )

    def _tail_logits_output(
        self,
        forward_batch: ForwardBatch,
        compact_hidden: torch.Tensor,
        tail_requests: torch.Tensor,
    ) -> LogitsProcessorOutput:
        batch_size = forward_batch.batch_size
        compact_hidden = compact_hidden.contiguous()
        hidden = compact_hidden.new_zeros((batch_size, compact_hidden.shape[1]))
        if compact_hidden.shape[0] > 0:
            hidden.index_copy_(0, tail_requests, compact_hidden)
            # Decode-mode metadata makes _get_logits project the compact rows
            # directly; no EXTEND cumsum indices are applied to compact hidden.
            metadata = LogitsMetadata(
                forward_mode=ForwardMode.DECODE,
                capture_hidden_mode=CaptureHiddenMode.LAST,
            )
            compact_logits = self.logits_processor._get_logits(
                compact_hidden, self.lm_head, metadata
            )
            width = compact_logits.shape[-1]
        else:
            compact_logits = None
            width = _effective_logits_width(
                self.lm_head, self.logits_processor.vocab_size
            )
        logits = compact_hidden.new_zeros((batch_size, width), dtype=torch.float32)
        if compact_logits is not None:
            logits.index_copy_(0, tail_requests, compact_logits)
        return LogitsProcessorOutput(
            next_token_logits=logits,
            hidden_states=hidden,
            mm_input_embeds=getattr(forward_batch, "mm_input_embeds", None),
        )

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
        if input_embeds is None:
            # A VLM target can hand the draft an image placeholder id that is
            # outside the text vocab; the draft has no vision tower, so it embeds
            # those positions as the target's image token.
            input_ids = torch.where(
                input_ids >= self.text_config.vocab_size,
                self.image_token_id,
                input_ids,
            )
            input_embeds = self.embed_tokens(input_ids)
        tail = self._forward_tail(input_embeds, forward_batch)
        if tail is not None:
            (
                compact_hidden,
                tail_requests,
                finishing_queries,
                marker_supplied,
            ) = tail
            output = self._tail_logits_output(
                forward_batch, compact_hidden, tail_requests
            )
            _log_tail_prefill_dispatch(
                "kv-only" if finishing_queries == 0 else "tail-read",
                input_embeds.shape[0],
                finishing_queries,
                marker_supplied,
            )
            return output
        select_index = _native_decode_tail_select_index(
            forward_batch,
            self.text_config,
            self.lm_head,
            self.logits_processor,
        )
        if select_index is not None:
            compact_hidden = self.mtp(
                input_embeds,
                forward_batch.spec_info.hidden_states,
                forward_batch,
                select_index=select_index,
            )
            metadata = LogitsMetadata.from_forward_batch(forward_batch)
            # The block and final norm already returned compact rows. Let the
            # processor project them directly instead of indexing them again.
            metadata.draft_extend_select_index = None
            output = self.logits_processor(
                input_ids, compact_hidden, self.lm_head, metadata
            )
            if metadata.capture_hidden_mode.need_capture():
                hidden = compact_hidden.new_zeros(
                    (forward_batch.input_ids.shape[0], compact_hidden.shape[1])
                )
                hidden.index_copy_(0, select_index, compact_hidden)
                output.hidden_states = hidden
            logits = output.next_token_logits
            if logits is not None:
                full_logits = forward_batch.next_token_logits_buffer
                expected_shape = (forward_batch.input_ids.shape[0], logits.shape[-1])
                if (
                    full_logits is None
                    or full_logits.device != logits.device
                    or full_logits.dtype != logits.dtype
                    or tuple(full_logits.shape) != expected_shape
                ):
                    full_logits = logits.new_zeros(expected_shape)
                else:
                    # The graph buffer is full-width; define every unselected
                    # row instead of leaving values from an earlier replay.
                    full_logits.zero_()
                full_logits.index_copy_(0, select_index, logits)
                output.next_token_logits = full_logits
            return output
        hidden_states = self.mtp(
            input_embeds, forward_batch.spec_info.hidden_states, forward_batch
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def _require_draft_shape(
        self, name: str, loaded_weight: torch.Tensor, expected: tuple[int, ...]
    ) -> None:
        """Shape gate for the draft-only tensors the block mapper does not see.

        Same rule as ``mistral5._expected_native_shape`` for the block tensors:
        the checkpoint stores full unsharded tensors, and the general loaders
        narrow, slice or broadcast, so a malformed tensor has to be rejected
        *before* it reaches a destination and coverage credits it.
        """
        if tuple(loaded_weight.shape) != expected:
            raise KeyError(
                f"Mistral 5 draft weight {name} must be {expected} in the checkpoint, "
                f"got {tuple(loaded_weight.shape)}"
            )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        # The draft shares the target's checkpoint, so everything outside the
        # draft namespaces is skipped: ``_TARGET_ONLY_PREFIXES`` /
        # ``_TOP_LEVEL_TEXT_KEYS`` is exactly what ``Mistral5ForCausalLM`` itself
        # loads, and the two vocab tables are handed over by the EAGLE worker
        # instead of being loaded here (see set_embed_and_head).
        params_dict = {
            name: param
            for name, param in self.named_parameters()
            if param is not self.embed_tokens.weight
            and param is not self.lm_head.weight
        }
        hidden = self.text_config.hidden_size
        loaded: set[str] = set()
        partial_tracker: dict[str, set[str]] = {}
        coverage = _WeightLoadCoverage(self.text_config)
        for name, loaded_weight in weights:
            if name in _DRAFT_NORMS:
                self._require_draft_shape(name, loaded_weight, (hidden,))
                _load_simple_param(
                    params_dict, loaded, _DRAFT_NORMS[name], loaded_weight, coverage
                )
            elif name.startswith(_EH_PROJ_PREFIX):
                suffix = name.removeprefix(_EH_PROJ_PREFIX)
                if suffix == "weight":
                    self._require_draft_shape(name, loaded_weight, (hidden, 2 * hidden))
                elif suffix == "qscale_weight":
                    self._require_draft_shape(
                        name, loaded_weight, (hidden, 2 * hidden // _QSCALE_BLOCK)
                    )
                _load_linear_tensor(
                    params_dict,
                    loaded,
                    "mtp.eh_proj",
                    suffix,
                    loaded_weight,
                    coverage=coverage,
                )
            elif name.startswith(_MTP_BLOCK_PREFIX):
                subkey = name.removeprefix(_MTP_BLOCK_PREFIX)
                if subkey.startswith(_SKIPPED_BLOCK_SUBKEY_PREFIX):
                    continue
                load_mistral5_block_weight(
                    block=self.mtp.block,
                    block_prefix="mtp.block",
                    subkey=subkey,
                    loaded_weight=loaded_weight,
                    params_dict=params_dict,
                    loaded=loaded,
                    partial_tracker=partial_tracker,
                    is_mtp=True,
                    coverage=coverage,
                )
            elif name.startswith(_TARGET_ONLY_PREFIXES) or name in _TOP_LEVEL_TEXT_KEYS:
                # Target/vision namespaces load elsewhere; ``mtp_layers.<n>`` for
                # n > 0 has no destination because this draft is one block.
                continue
            else:
                raise KeyError(f"Unexpected Mistral 5 draft checkpoint weight: {name}")
        # Fail closed on an incomplete draft mapping (missing parameter, partial
        # expert bank, half-loaded QKV shard) before the first forward.
        coverage.report(params_dict)
        warn_unloaded_params(params_dict, loaded)


EntryClass = [Mistral5ForCausalLMMTP]
