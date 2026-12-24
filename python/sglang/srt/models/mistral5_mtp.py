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
``python/sglang/srt/models/mistral5_mtp.py``) to this tree's TP1 interfaces. The
draft math is unchanged; what is dropped is the optional sequence-parallel /
sliced-last-token extend branch, which needs
``layers/mistral5_sp_collectives`` (upstream-only, and this build is TP1): the
draft therefore always runs the full unsliced prefill through every module.

One repeated layer (``mtp_layers.0``) serves every speculative step: the previous
step's final-normed hidden state and the next token's embedding are RMS-normed
(``mtp_norm_e``, ``mtp_norm_h``), concatenated and projected via ``mtp_linear``,
run through a single-residual NoPE MQA + MXFP4 Latent MoE block (with the
pre-attention shortcut MoE on Nano, where ``mtp_shortcut_moe=True``), and finally
RMS-normed via ``mtp_norm`` before the target's LM head. The draft reuses the
target's ``embed_tokens`` and ``lm_head`` through the shared EAGLE hooks
(:meth:`set_embed_and_head` / :meth:`set_lm_head_from_target`), so the checkpoint's
``tok_embeddings`` / ``output`` tensors belong to the target and are skipped here.

The draft's attention is dense MQA (``use_dsa=False``): its KV pool has one
physical block at layer 0 and no index cache, so the ``attention.indexer.*``
tensors the checkpoint ships for ``mtp_layers.0`` are skipped on purpose (see
:func:`load_weights`). Everything else the draft reads is mapped through
``models/mistral5.py``'s public block mapper with the same fail-closed
:class:`_WeightLoadCoverage` the target uses, so a partially mapped expert bank or
a missing QKV shard cannot boot silently.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.mistral5 import (
    _TOP_LEVEL_TEXT_KEYS,
    MISTRAL5_VISION_PREFIXES,
    Mistral5MTPDecoderLayer,
    _check_parallel_layout,
    _load_linear_tensor,
    _load_simple_param,
    _WeightLoadCoverage,
    load_mistral5_block_weight,
    warn_unloaded_params,
)
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.utils import add_prefix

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
# is built from (``mtp_n_layers`` > 1: one physical block serves every step).
_TARGET_ONLY_PREFIXES = ("layers.", "mtp_layers.") + MISTRAL5_VISION_PREFIXES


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
    ) -> torch.Tensor:
        if input_embeds.shape[0] == 0:
            # Idle (0-token) batch: the fusion projection has no rows to quantize,
            # so the block runs on the empty hidden states as-is.
            return self.final_layernorm(self.block(input_embeds, forward_batch))
        x, _ = self.eh_proj(
            torch.cat((self.enorm(input_embeds), self.hnorm(hidden_states)), dim=-1)
        )
        x = self.block(x, forward_batch)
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
        self.logits_processor = LogitsProcessor(text_config)

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.embed_tokens

    def get_embed_and_head(self):
        return self.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        del self.embed_tokens.weight
        self.embed_tokens.weight = embed
        if head is not None and hasattr(self.lm_head, "weight"):
            del self.lm_head.weight
            self.lm_head.weight = head
        torch.cuda.empty_cache()

    def set_lm_head_from_target(self, target_lm_head: nn.Module) -> None:
        self.lm_head = target_lm_head
        torch.cuda.empty_cache()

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
