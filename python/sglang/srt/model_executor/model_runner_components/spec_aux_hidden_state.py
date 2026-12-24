from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

import msgspec
import torch

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.runtime_context import (
    get_model,
    get_parallel,
    get_spec,
)

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)

_MUSE_LAYER_OUTPUT_DRAFT_ARCHITECTURES = frozenset(
    {"DFlash2DraftModel", "MuseGlimmerAssistantModel"}
)


def _map_muse_target_layer_ids(*, target_hf_config, draft_hf_config, layer_ids):
    architectures = getattr(draft_hf_config, "architectures", None) or []
    uses_layer_outputs = getattr(
        target_hf_config, "model_type", None
    ) == "muse_glimmer" and bool(
        _MUSE_LAYER_OUTPUT_DRAFT_ARCHITECTURES.intersection(architectures)
    )
    return [i + 1 for i in layer_ids] if uses_layer_outputs else layer_ids


class SpecAuxHiddenStateConfig(msgspec.Struct, kw_only=True):
    eagle_use_aux_hidden_state: bool = False
    eagle_draft_num_layers: Optional[int] = None
    # Draft layers whose KV cache uses the target SWA pool capacity.
    eagle_draft_swa_num_layers: Optional[int] = None
    eagle_aux_hidden_state_layer_ids: Any = None
    dflash_use_aux_hidden_state: bool = False
    dflash_draft_num_layers: Optional[int] = None
    dflash_target_layer_ids: Any = None
    # DFLASH draft KV bytes/token; None when unresolved.
    dflash_draft_cell_size_per_token: int | None = None
    # Draft KV bytes/token and physical KV layer count, resolved off the draft's
    # own geometry for the native Mistral 5 MTP draft, whose attention is not the
    # target's. Both None keeps the layer-count scaling that assumes draft and
    # target share one per-layer KV cost.
    eagle_draft_cell_size_per_token: Optional[int] = None
    eagle_draft_physical_kv_layers: Optional[int] = None


def resolve_spec_aux_hidden_state_config(
    *,
    server_args: ServerArgs,
    model_config: ModelConfig,
    spec_algorithm: SpeculativeAlgorithm,
    is_draft_worker: bool,
) -> SpecAuxHiddenStateConfig:
    config = SpecAuxHiddenStateConfig()
    _resolve_eagle_aux_hidden_state(
        config=config,
        server_args=server_args,
        spec_algorithm=spec_algorithm,
        is_draft_worker=is_draft_worker,
    )
    _resolve_dflash_aux_hidden_state(
        config=config,
        server_args=server_args,
        model_config=model_config,
        spec_algorithm=spec_algorithm,
        is_draft_worker=is_draft_worker,
    )
    return config


def _resolve_eagle_aux_hidden_state(
    *,
    config: SpecAuxHiddenStateConfig,
    server_args: ServerArgs,
    spec_algorithm: SpeculativeAlgorithm,
    is_draft_worker: bool,
) -> None:
    if (
        (spec_algorithm.is_eagle() or spec_algorithm.is_standalone())
        and not is_draft_worker
        and get_spec().speculative_draft_model_path
    ):
        # Load draft config to get layer count for KV cache sizing
        draft_model_config = ModelConfig.from_server_args(
            server_args,
            model_path=get_spec().speculative_draft_model_path,
            model_revision=get_spec().speculative_draft_model_revision,
            is_draft_model=True,
        )
        num_nextn_predict_layers = draft_model_config.num_nextn_predict_layers
        if num_nextn_predict_layers is not None:
            config.eagle_draft_num_layers = int(num_nextn_predict_layers)
        else:
            config.eagle_draft_num_layers = int(
                max(
                    draft_model_config.num_hidden_layers,
                    draft_model_config.num_attention_layers,
                )
            )

        if (
            draft_model_config.is_hybrid_swa
            and not draft_model_config.is_deepseek_v4_arch
        ):
            config.eagle_draft_swa_num_layers = len(
                draft_model_config.swa_attention_layer_ids
            )

        (
            config.eagle_draft_cell_size_per_token,
            config.eagle_draft_physical_kv_layers,
        ) = _resolve_mistral5_mtp_draft_kv_cost(
            draft_model_config=draft_model_config,
            spec_algorithm=spec_algorithm,
            tp_size=get_parallel().config.tp_size,
        )

        if spec_algorithm.is_eagle3():
            config.eagle_use_aux_hidden_state = True
            try:
                eagle_config = getattr(
                    draft_model_config.hf_config, "eagle_config", None
                )
                config.eagle_use_aux_hidden_state = eagle_config.get(
                    "use_aux_hidden_state", True
                )
                config.eagle_aux_hidden_state_layer_ids = eagle_config[
                    "eagle_aux_hidden_state_layer_ids"
                ]
            except:
                # if there is no aux layer, set to None
                config.eagle_aux_hidden_state_layer_ids = None


def _resolve_mistral5_mtp_draft_kv_cost(
    *,
    draft_model_config: ModelConfig,
    spec_algorithm: SpeculativeAlgorithm,
    tp_size: int,
) -> tuple[Optional[int], Optional[int]]:
    """(bytes per token, physical KV layers) of the bundled Mistral 5 MTP draft.

    The native draft is ``mtp_n_layers`` dense MQA blocks -- one physical layer,
    reused for every step of the ``mtp.depth`` of tokens it predicts -- with no
    DSA indexer, so its pool stores K and V rows and nothing else: not the paged
    index keys, not the target's FP8 block scales, and at the draft's own
    resolved storage dtype rather than the target's. The target-shaped ratio
    would price those sidecars onto layers that never allocate them, over a
    layer count that is the MTP depth wherever the draft selection has not
    narrowed ``num_nextn_predict_layers`` to the physical block count.

    Gated on the selection that is that block -- NEXTN resolved to EAGLE and the
    MTP architecture on the draft -- so a STANDALONE or EAGLE3 draft of a
    Mistral 5 target, and every other model, keeps the layer-count scaling it has
    always had; ``(None, None)`` says exactly that. A recognized native draft is
    never priced by guesswork: a KV layout whose pool stores per-token scale bytes
    this row does not describe (FP4, MXFP8) raises rather than let the budget
    grant a pool the allocation cannot fit.

    The bytes are the draft's whole per-token footprint (every physical layer it
    owns), and the layer count comes along because the pool's fixed bytes -- one
    padding page and its pointer tables -- scale with it.
    """
    from sglang.srt.configs.mistral5 import MTP_ARCH
    from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    if spec_algorithm is not SpeculativeAlgorithm.EAGLE:
        return None, None
    architectures = getattr(draft_model_config.hf_config, "architectures", None) or [
        None
    ]
    if architectures[0] != MTP_ARCH:
        return None, None
    num_layers = int(getattr(draft_model_config.hf_text_config, "mtp_n_layers", 0) or 0)
    if num_layers <= 0:
        return None, None

    resolved_kv_cache_dtype_str, draft_kv_cache_dtype = configure_kv_cache_dtype(
        server_args_kv_cache_dtype=get_model().kv_cache_dtype,
        speculative_draft_kv_cache_dtype=get_spec().speculative_draft_kv_cache_dtype,
        model=None,
        model_dtype=draft_model_config.dtype,
        is_draft_worker=True,
        is_dflash=False,
        speculative_draft_attention_backend=(
            get_spec().speculative_draft_attention_backend
        ),
    )
    if resolved_kv_cache_dtype_str in ("mxfp8", "nvfp4", "fp4_mx_block16"):
        raise NotImplementedError(
            "Mistral 5 MTP draft KV is priced off its dense per-token row, which "
            f"does not describe the scale buffers a {resolved_kv_cache_dtype_str} "
            "KV pool also stores: pass --speculative-draft-kv-cache-dtype fp8_e4m3 "
            "(or bf16), or price the draft before launching it."
        )
    return (
        int(
            draft_model_config.get_num_kv_heads(tp_size)
            * (draft_model_config.head_dim + draft_model_config.v_head_dim)
            * num_layers
            * torch._utils._element_size(draft_kv_cache_dtype)
        ),
        num_layers,
    )


def _resolve_dflash_aux_hidden_state(
    *,
    config: SpecAuxHiddenStateConfig,
    server_args: ServerArgs,
    model_config: ModelConfig,
    spec_algorithm: SpeculativeAlgorithm,
    is_draft_worker: bool,
) -> None:
    if spec_algorithm.is_dflash_family() and not is_draft_worker:
        from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config

        # Select target layers to capture for building draft context features.
        draft_model_config = ModelConfig.from_server_args(
            server_args,
            model_path=(get_spec().speculative_draft_model_path),
            model_revision=get_spec().speculative_draft_model_revision,
            is_draft_model=True,
        )
        dflash_draft_config = parse_dflash_draft_config(
            draft_hf_config=draft_model_config.hf_config
        )
        draft_num_layers = dflash_draft_config.require_num_layers()
        trained_target_layers = dflash_draft_config.num_target_layers

        target_num_layers = getattr(
            model_config.hf_text_config, "num_hidden_layers", None
        )
        if target_num_layers is None:
            raise ValueError(
                "Block-draft-with-target-kv spec requires target num_hidden_layers "
                f"in config. Got target={target_num_layers}."
            )
        target_num_layers = int(target_num_layers)

        if (
            trained_target_layers is not None
            and trained_target_layers != target_num_layers
        ):
            logger.warning(
                "Draft config num_target_layers=%s differs from runtime target num_hidden_layers=%s; "
                "selecting capture layers based on the runtime target model.",
                trained_target_layers,
                target_num_layers,
            )

        target_layer_ids = dflash_draft_config.resolve_target_layer_ids(
            target_num_layers=int(target_num_layers),
            draft_num_layers=int(draft_num_layers),
        )

        # These Muse drafts use HF layer-output ids, while the Muse target captures
        # before each layer. Legacy Muse drafts already store layer-input ids.
        target_layer_ids = _map_muse_target_layer_ids(
            target_hf_config=model_config.hf_config,
            draft_hf_config=draft_model_config.hf_config,
            layer_ids=target_layer_ids,
        )

        if spec_algorithm.is_dspark():
            from sglang.srt.speculative.dspark_components.dspark_config import (
                parse_dspark_draft_config,
            )

            dspark_draft_config = parse_dspark_draft_config(
                draft_hf_config=draft_model_config.hf_config
            )
            if not dspark_draft_config.require_markov():
                raise ValueError(
                    "DSPARK requires markov_rank > 0 in the draft config, "
                    f"got markov_rank={dspark_draft_config.markov_rank}."
                )
            if dspark_draft_config.target_layer_ids is not None:
                target_layer_ids = list(dspark_draft_config.target_layer_ids)

        config.dflash_use_aux_hidden_state = True
        config.dflash_draft_num_layers = int(draft_num_layers)
        config.dflash_target_layer_ids = target_layer_ids
        config.dflash_draft_cell_size_per_token = _resolve_dflash_draft_cell_size(
            draft_model_config=draft_model_config,
            draft_num_layers=int(draft_num_layers),
        )


def _resolve_dflash_draft_cell_size(
    *,
    draft_model_config: ModelConfig,
    draft_num_layers: int,
) -> int | None:
    """Bytes/token the DFLASH draft KV pool will cost the target's pool budget.

    Resolved from the draft's own attention geometry and the KV dtype the draft
    worker will actually resolve. Returns None if anything is unresolvable,
    leaving callers on layer-count scaling.
    """
    from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
    from sglang.srt.speculative.dflash_utils import dflash_draft_cell_size_per_token

    try:
        _, draft_kv_cache_dtype = configure_kv_cache_dtype(
            server_args_kv_cache_dtype=get_model().kv_cache_dtype,
            speculative_draft_kv_cache_dtype=(
                get_spec().speculative_draft_kv_cache_dtype
            ),
            model=None,
            model_dtype=draft_model_config.dtype,
            is_draft_worker=True,
            is_dflash=True,
            speculative_draft_attention_backend=(
                get_spec().speculative_draft_attention_backend
            ),
        )
        return dflash_draft_cell_size_per_token(
            draft_model_config=draft_model_config,
            draft_num_layers=draft_num_layers,
            draft_kv_cache_dtype=draft_kv_cache_dtype,
            tp_size=get_parallel().config.tp_size,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "Could not resolve DFLASH draft KV bytes/token (%s); falling back to "
            "layer-count scaling for the KV pool budget.",
            e,
        )
        return None
