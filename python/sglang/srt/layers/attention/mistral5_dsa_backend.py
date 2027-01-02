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
"""Sparse MQA + learned FP8 indexer for Mistral 5 Nano ("NemoChonk") on SM120.

Ported from sgl-project/sglang PR 59465 (JustinTong0323/sglang@3ea0f99,
``python/sglang/srt/layers/attention/mistral5_dsa_backend.py`` and the
``Mistral5Attention`` / ``Mistral5DSAIndexer`` modules of
``python/sglang/srt/models/mistral5.py``) onto Pennyroyal 3.3.1's attention
interfaces. The upstream file is written for Blackwell: it scores with
``deep_gemm.fp8_paged_mqa_logits`` and attends with flashinfer's TRT-LLM sparse
kernels, neither of which ships SM120 (RTX PRO 6000) kernels — the tree itself
notes that "trtllm_mha does not support SM120, which will fall back to
flashinfer". What is ported here is therefore upstream's fallback shape, as
``Mistral5DsaAttnBackend``: it composes the dense full-attention backend the
runner already resolved (which keeps the KV write and the attention that is exact
at or below ``index_topk``), maintains the paged FP8 index cache on every step,
and above the threshold scores the cache, selects top-k causally per request, and
attends the selected slots through the tree's Triton sparse-GQA kernel (its torch
oracle off CUDA). One step plan is built per batch from the host-side sequence
lengths -- causal bound, page-rounded scoring width for the *live* tokens, and the
row groups -- and each request's ``req_to_token`` window is gathered and scored once
for all of its rows, so an 8K-token prefill prices one window rather than 8K copies
and a radix-cached prefix, which arrives as rows of the same table, needs no
re-scoring of tokens already written. Outside a graph the plan is page-rounded to the
live lengths; a captured *decode* plan prices the whole configured request table
instead, so replay — which updates the runner's stable buffers, not the captured
Python objects — sees every causal key, with the live lengths clipping the causal
bound. Reading that table by the row is what the paged selection in
``mistral5_lechonk_index`` is for: the captured width bounds what a step *may*
reach, and the per-request kernel bounds what it does.

SM120 attention support and limits

* Upstream's E4M3 readers. The FP8 K/V cache (``--kv-cache-dtype fp8_e4m3``,
  ``dsa_fp8_kv_cache``) is served, but by this tree: K/V is stored as E4M3 with one
  power-of-two scale per 128 values — Mistral's native 528-byte KV row, split across
  the pool's K, V and ``kv_scales`` buffers — written by the pool and read back by
  ``mistral5_fp8_prefill``, which gathers the selection's raw E4M3 bytes and their
  block exponents inside the attention tile for every step whose geometry it claims —
  decode, prefill and verify alike, since the reader is chosen by that guard and not
  by the forward mode — and otherwise delegates to ``mistral5_fp8_kv``, which
  dequantizes just the selected rows into a bounded BF16 workspace and hands them to
  the sparse-MQA kernel the BF16 cache already uses. Upstream instead reads it through
  DeepGEMM's packed-logit kernel plus a dequant workspace, and the TRT-LLM sparse
  kernels, none of which ship SM120 builds. BF16 (``--kv-cache-dtype auto``) stays
  the default and the control.
* TRT-LLM sparse prefill/decode and the ``<= index_topk`` dense-prefix split:
  optimizations, not semantics.
* Target verify (``is_target_verify``) runs for the fixed top-k=1 chain at its
  uniform width (bonus token included): request-major rows
  ``i // draft_token_num``, a per-row causal bound of ``positions[i] + 1``
  read from the buffers a replay updates, this step's K/V, index keys and
  block scales stored through every spec-V2-mapped location *before*
  selection. Stock captured steps use the paged selection; eligible bundled
  native W1..W8 verifiers use grouped b12x selection; native TP2 uses stable
  ties at every width. Upstream ports this through its
  DeepGEMM/TRT-LLM
  verify readers, which ship no SM120 builds, so the adaptation is to this
  tree's own scoring, selection and cache. A tree (top-k>1) or ragged verify
  layout, metadata that does not describe the uniform chain, and unsupported
  ``b12x`` verifies raise (see ``_init_verify_metadata``). On the
  single-GPU consumer-Blackwell Nano launch this path is built for, over the
  standard FlashInfer dense child and with the MTP block bundled in its own
  checkpoint as its draft, the out-of-graph half of that child's prep is
  left unrun too: the sparse stage attends every layer of the step, so nothing
  reads what it builds, and building it reads device-side layout back to the host
  (see ``init_forward_metadata_out_graph``).
* The plan-stream spec fixup (``update_verify_buffers_to_fill_after_draft``,
  live only under ``SGLANG_ENABLE_OVERLAP_PLAN_STREAM``) keeps the base's
  fail-loud ``NotImplementedError``: the copied verify bounds need a re-copy
  after the draft joins that stream, which this port does not run yet.

The top-k selection itself has two sources, chosen by the launch and not by the
checkpoint (see ``_new_b12x_indexer``): by default the one already in this tree,
which reaches an installed ``b12x`` donor through the ``mistral5_b12x_index``
adapter where one is available and scores in Triton where it is not; and with
``--dsa-indexer b12x`` on ``configs/pennyroyal/serve-lechonk.sh`` (the
``pennyroyal_dsa_indexer`` model override) the indexer bundled in this tree.
Neither is reached at a context length at or below ``index_topk``, where the
dense stage is exact and there is nothing to select: the default says so in a
log line and keeps the dense backend, an explicit choice raises.

``Mistral5Attention`` and ``Mistral5DSAIndexer`` live here (not in
``models/mistral5.py``) so the whole DSA side — module, selection and cache —
is owned and tested as one unit; the model file imports them from this module.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.layers.attention import mistral5_dsa_kernels as dsa_kernels
from sglang.srt.layers.attention import mistral5_fp8_kv
from sglang.srt.layers.attention import mistral5_fp8_prefill as fp8_prefill
from sglang.srt.layers.attention import mistral5_lechonk_index as lechonk
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    SharedReadEnds,
)
from sglang.srt.layers.attention.mistral5_dsa_kernels import (
    MISTRAL5_DSA_INDEX_PAGE,
    causal_topk,
    causal_topk_from_causal_scores,
    extend_is_sparse,
    gather_index_k,
    index_key_scores,
    quantize_fp8_pow2,
    score_row_chunk,
    score_width,
    slots_from_positions,
)
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.mistral5_dsa_kv_pool import Mistral5DsaTokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import get_exec, get_model, get_parallel, get_spec
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.common import add_prefix

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

MTP_ARCH = "Mistral5ForCausalLMMTP"
# Attention backends whose kernels exist on consumer Blackwell. A dense backend
# outside this set is not a reason to refuse DSA, but it is a reason to say what
# ran.
_SM120_DENSE_BACKENDS = ("flashinfer", "fa4", "triton", "torch_native")


def launch_defaults(text_config: PretrainedConfig) -> dict:
    """The explicit launcher flags the Nano DSA path needs.

    The launch recipe (``arg_groups/mistral5_hook.py``) declares these; they are
    published here because the flags are part of the DSA contract: the paged index
    cache pins ``--page-size``, the BF16 bring-up cache pins ``--kv-cache-dtype``,
    and the sparse stage attends through a dense backend whose kernels exist on the
    device. An explicit user flag always wins over the recipe.

    There is deliberately no top-k flag: ``--dsa-index-topk`` is not a ServerArgs
    option in this release, and the selection width is a checkpoint fact
    (``text_config.index_topk``), not a launch choice. ``text_config`` is taken so
    the recipe cannot drift from the model, and is unused while that holds.

    ``kv_cache_dtype`` stays ``auto`` -- BF16 is the control. The E4M3 K/V cache is
    the candidate (``--kv-cache-dtype fp8_e4m3``, see ``_resolve_kv_cache_layout``),
    which an explicit user flag selects over this recipe and nothing else enables.
    """
    del text_config  # see the docstring: top-k comes from the config, not the CLI
    return {
        "page_size": MISTRAL5_DSA_INDEX_PAGE,
        # trtllm_mha is what upstream uses and what the SM100 recipe picks; its
        # kernels do not exist on consumer Blackwell, so this target names the one
        # that does. The DSA stage wraps whatever dense backend was resolved.
        "attention_backend": "flashinfer",
        "kv_cache_dtype": "auto",
        "dtype": "bfloat16",
    }


def _text_config_of(hf_config) -> PretrainedConfig:
    return (
        hf_config.get_text_config()
        if hasattr(hf_config, "get_text_config")
        else hf_config
    )


def _sm120_device(device) -> bool:
    """Whether ``device`` is the consumer-Blackwell (SM120) card this path is for.

    This integration targets SM120, so it is the one device the new
    path may take over; every other device -- a CPU oracle build included --
    keeps the stock selection. A host-side query that never touches torch.cuda on
    a non-CUDA build, and the peer factory re-checks the device it is handed.
    """
    if not str(device).startswith("cuda"):
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except (RuntimeError, ValueError):
        return False
    return (major, minor) == (12, 0)


# The one model-override key this backend reads, and the one value that changes
# what it builds. ``configs/pennyroyal/serve-lechonk.sh --dsa-indexer b12x``
# writes it into the ``--json-model-override-args`` map the launch already
# carries, and it is read from ``model_config.model_override_args`` -- the map
# the operator handed this launch -- never from a checkpoint field, so a
# params.json that happens to mention the name cannot select kernels nobody
# priced for it. With no key (``auto``) nothing here is built and the selection
# stays the one already in this tree.
DSA_INDEXER_OVERRIDE = "pennyroyal_dsa_indexer"
DSA_INDEXER_B12X = "b12x"


def _dsa_indexer_choice(runner: ModelRunner) -> str:
    """The indexer this launch asked for, or ``"auto"`` when it asked for nothing.

    The override map is the only source, so the choice is explicit or absent; a
    value that is neither of the two this build can honor raises rather than
    boots as ``auto`` and leaves the operator reading a report for a selection
    that never ran.
    """
    overrides = getattr(runner.model_config, "model_override_args", None) or {}
    choice = overrides.get(DSA_INDEXER_OVERRIDE, "auto")
    if choice not in ("auto", DSA_INDEXER_B12X):
        raise NotImplementedError(
            f"{DSA_INDEXER_OVERRIDE}={choice!r} names no indexer of this build: "
            f"use {DSA_INDEXER_B12X!r} for the in-tree SM120 selection, or 'auto' "
            "(the default) for the selection already in this tree."
        )
    return choice


def _native_b12x_tp2(runner: ModelRunner, text_config) -> bool:
    """Whether explicit bundled selection is the native TP2 launch."""
    try:
        parallel = get_parallel()
        if parallel.attn_tp_size != 2 or getattr(parallel, "world_size", 1) != 2:
            return False
        config = parallel.config
        split_sizes = (
            parallel.pp_size,
            parallel.moe_ep_size,
            parallel.attn_cp_size,
            parallel.attn_dcp_size,
            parallel.attn_dp_size,
            parallel.moe_dp_size,
            config.dp_size,
            config.dwdp_size,
            config.pp_size,
            config.ep_size,
            config.moe_dp_size,
            config.attn_cp_size,
            config.dcp_size,
        )
        topology = (
            parallel.world_size == 2
            and parallel.tp_size == 2
            and parallel.attn_tp_size == 2
            and parallel.world_rank == parallel.tp_rank
            and parallel.tp_rank in (0, 1)
            and parallel.attn_tp_rank == parallel.tp_rank
            and all(size == 1 for size in split_sizes)
            and config.enable_dp_attention is False
        )
    except (AssertionError, AttributeError, TypeError, ValueError):
        return False
    if not topology:
        return False
    if (
        getattr(text_config, "moe_router_bias_space", None) != "score"
        or int(getattr(text_config, "num_attention_heads", 0)) != 16
        or int(getattr(text_config, "num_key_value_heads", 0)) != 1
        or int(getattr(text_config, "head_dim", 0)) != 256
        or int(getattr(text_config, "index_n_heads", 0)) != 4
        or int(getattr(text_config, "index_head_dim", 0)) != 128
        or int(getattr(text_config, "index_topk", 0)) != 2048
        or int(runner.page_size) != MISTRAL5_DSA_INDEX_PAGE
        or not _resolve_kv_cache_layout(runner)
    ):
        return False

    spec = get_spec()
    if _native_verify_width(runner) == 0:
        return False
    # A missing draft override inherits the target's resolved FP8 choice;
    # any explicit draft override must name the same E4M3 format.
    if spec.speculative_draft_kv_cache_dtype not in (None, "fp8_e4m3"):
        return False
    return _bundled_native_mtp_draft(runner) and _draft_revision_pin_matches()


def _b12x_refusal(
    runner: ModelRunner, text_config, *, native_tp2: bool = False
) -> Optional[str]:
    """Why these shapes cannot run a b12x index, or ``None`` when they can.

    TP1 keeps its original gate. ``native_tp2`` is the separately audited
    explicit-bundled native TP2 proof; auto/external donors never receive it.
    """
    parallel = get_parallel()
    attn_tp_size = parallel.attn_tp_size
    world_size = getattr(parallel, "world_size", 1)
    if not (
        (native_tp2 and attn_tp_size == 2 and world_size == 2)
        or (not native_tp2 and attn_tp_size == 1 and world_size == 1)
    ):
        if native_tp2 or attn_tp_size == 2 or world_size == 2:
            return "not the approved explicit bundled native TP2 Nano launch"
        return "a launch with more than one GPU rank"
    heads = int(getattr(text_config, "index_n_heads", 0))
    head_dim = int(getattr(text_config, "index_head_dim", 0))
    topk = int(getattr(text_config, "index_topk", 0))
    if (heads, head_dim, topk) != (4, 128, 2048):
        return (
            f"an index of {heads} heads x {head_dim} wide selecting top-{topk}, "
            "not Nano's 4 heads x 128 with top-2048"
        )
    sm120 = _sm120_device(runner.device)
    if int(runner.page_size) % MISTRAL5_DSA_INDEX_PAGE or not sm120:
        return (
            f"device={runner.device!r} with page_size={runner.page_size} "
            f"(SM120: {sm120}), not one SM120 device on a page multiple of "
            f"{MISTRAL5_DSA_INDEX_PAGE}"
        )
    return None


def _b12x_ineligible(reason: str) -> NotImplementedError:
    return NotImplementedError(
        f"the {DSA_INDEXER_B12X} index selection cannot run on this launch: it "
        f"found {reason}. The in-tree kernels are written for one shape, and an "
        f"explicit {DSA_INDEXER_OVERRIDE} is never dropped in favor of the "
        "selection already in this tree; remove it (or pass "
        "--dsa-indexer auto to configs/pennyroyal/serve-lechonk.sh) to run that "
        "one here."
    )


def _bundled_native_mtp_draft(model_runner: ModelRunner) -> bool:
    """Whether this target's draft is the MTP block bundled in its own checkpoint.

    The step's shape cannot say: STANDALONE defaults to the same ``(steps, topk,
    width)`` of ``(3, 1, 4)`` and EAGLE3 can match it, and all three reach the same
    captured ``EagleVerifyInput`` (``arg_groups/speculative_hook.py``,
    ``model_executor/runner/decode_cuda_graph_runner.py``). So read what resolution
    already settled. The draft's physical KV layer count is published only for a
    resolved ``SpeculativeAlgorithm.EAGLE`` -- not EAGLE3, not STANDALONE, no string
    compare against the alias -- whose draft config was *selected* into the MTP
    architecture off a real ``mtp_n_layers``, which needs the draft path to be the
    target's own (``model_runner_components/spec_aux_hidden_state.py``,
    ``configs/model_config.py``). Compare those two published paths too -- the pair
    ``ModelConfig.from_server_args`` records as ``draft_same_checkpoint``, not that
    flag on the target's own config, which is true by construction -- because a
    separate draft checkpoint shipping the MTP architecture passes the arch test
    alone. Missing any of it declines.
    """
    try:
        spec, model = get_spec(), get_model()
        draft_path = spec.speculative_draft_model_path
        return (
            getattr(
                getattr(model_runner, "spec_aux_config", None),
                "eagle_draft_physical_kv_layers",
                None,
            )
            is not None
            and bool(draft_path)
            and draft_path == model.model_path
        )
    except (AssertionError, AttributeError, ValueError):
        return False


def _draft_revision_pin_matches() -> bool:
    """Whether the published draft revision pin equals the target's own.

    The bundled-draft fact compares paths, and ``draft_same_checkpoint`` is
    path-only (``configs/model_config.py``): a draft resolved from the same
    model path at an explicitly different revision -- the pin
    ``arg_groups/speculative_hook.py`` preserves and ``managers/tp_worker.py``
    loads -- still passes a path test. So compare the published pair for
    EQUALITY, never for truthiness: the native launch's own pin passes,
    including ``None`` on both sides (no pin), equal explicit revisions pass,
    and a missing config or field declines. Read in the selection only, which
    a graph replay never re-runs, and it never raises.
    """
    try:
        spec, model = get_spec(), get_model()
        return spec.speculative_draft_model_revision == model.revision
    except (AssertionError, AttributeError, ValueError):
        return False


def _native_w4_target_verify_launch(model_runner: ModelRunner) -> bool:
    """Whether this is the target runner for the native uniform W4 chain.

    ``DecodeCudaGraphRunner`` chooses ``TARGET_VERIFY`` for a speculative
    target. Requiring resolved EAGLE and a target (not draft) runner therefore
    supplies the capture-mode evidence; dimensions alone do not. Missing
    runtime state declines.
    """
    try:
        spec = get_spec()
        return (
            not model_runner.is_draft_worker
            and model_runner.spec_algorithm == SpeculativeAlgorithm.EAGLE
            and spec.speculative_eagle_topk == 1
            and spec.speculative_num_draft_tokens == 4
        )
    except (AssertionError, AttributeError, ValueError):
        return False


def _native_verify_width(model_runner: ModelRunner) -> int:
    """The configured width of the native fixed-chain verify, or zero.

    EAGLE's adaptive worker publishes each candidate's steps and width through
    ``get_spec`` while it builds and restores a runtime state. Read that live
    per-state value rather than the launch-max server argument. Adaptive's
    zero-step candidate is the one-row root-only exception to the W2..W8 range.
    """
    try:
        spec = get_spec()
        steps = int(spec.speculative_num_steps)
        width = int(spec.speculative_num_draft_tokens)
        adaptive_w1 = (
            bool(getattr(spec, "speculative_adaptive", False))
            and steps == 0
            and width == 1
        )
        if (
            model_runner.is_draft_worker
            or model_runner.spec_algorithm != SpeculativeAlgorithm.EAGLE
            or int(spec.speculative_eagle_topk) != 1
            or width != steps + 1
            or not (2 <= width <= 8 or adaptive_w1)
        ):
            return 0
        return width
    except (AssertionError, AttributeError, TypeError, ValueError):
        return 0


def _native_chain_metadata_matches(spec_info, width: int) -> bool:
    """Whether a verify input explicitly describes this native W chain."""
    try:
        return (
            int(spec_info.spec_steps) == width - 1
            and int(spec_info.topk) == 1
            and int(getattr(spec_info, "tree_topk", 1)) == 1
            and int(getattr(spec_info, "num_tokens_per_req", width)) == width
        )
    except (AssertionError, AttributeError, TypeError, ValueError):
        return False


def _single_rank_without_replicas() -> bool:
    """One rank, one world, no data-parallel replica; ``False`` if the launch has
    not published what it takes to tell. ``attn_tp_size`` alone is not this: attention
    data parallel divides it out of the TP size (``distributed/parallel_state.py``),
    so a TP2 launch with attention DP reads 1.
    """
    try:
        parallel = get_parallel()
        return parallel.world_size == 1 and parallel.config.dp_size == 1
    except (AssertionError, AttributeError, ValueError):
        return False


def _ordinary_eager_step() -> bool:
    """Whether the forward running right now is an ordinary eager one.

    A pass that launches kernels may not be recorded, recompiled or replayed, and it
    may not be traced either: ``torch.compile`` tracing (the piecewise
    warmup-compile pass is a documented subset of it), the prefill runner's dummy
    forwards -- which that runner wraps in a tc_piecewise forward context precisely
    so scoring code can tell that no live batch is behind it -- a piecewise or
    breakable capture or replay, and a bare stream capture each answer no. The trace
    check comes first because it is the only one a trace may itself answer: every
    check after it reads state a trace must not touch, capture queries included.
    """
    if torch.compiler.is_compiling():
        return False
    if get_tc_piecewise_forward_context() is not None:
        return False
    if is_in_tc_piecewise_cuda_graph() or is_in_breakable_cuda_graph():
        return False
    return not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def _reject_irregular_verify(forward_batch: ForwardBatch) -> None:
    """Refuse verify trees that cannot use the fixed-chain row/recurrence plan."""
    if not forward_batch.forward_mode.is_target_verify():
        return
    spec = getattr(forward_batch, "spec_info", None)
    # Older compatible inputs have only topk (or no tree metadata).  Their
    # existing topk/shape guards still apply; an explicit tree_topk is authoritative.
    tree_topk = getattr(spec, "tree_topk", 1)
    if tree_topk != 1:
        raise NotImplementedError(
            "Mistral 5 DSA target-verify supports fixed chain drafts only; "
            f"irregular NGRAM/tree metadata has tree_topk={tree_topk!r}."
        )


def _new_b12x_indexer(
    runner: ModelRunner, text_config, *, native_tp2: Optional[bool] = None
) -> Optional[object]:
    """The b12x index selection for this build, or ``None`` to keep the baseline.

    Two routes, one shape gate (``_b12x_refusal``):

    * ``auto``, the default: the route already in this tree, the
      ``mistral5_b12x_index`` adapter for an installed donor. A factory that
      returns ``None`` (unsupported device, absent or too-old donor) keeps the
      stock selection, and an ineligible shape is not even asked.
    * ``b12x``, the explicit opt-in (``--dsa-indexer b12x`` on the recipe): the
      indexer bundled in this tree, ``mistral5_b12x.create_indexer(device)``.
      Refused on a shape it cannot run rather than left to the stock selection,
      since an operator who named a selection is not served a different one.

    Both peers are imported lazily here, so neither a build that carries them
    nor a stock boot pays for them: the in-tree package is never imported unless
    it was chosen, and every CPU-only mapping test that injects a fake indexer
    straight into the backend never imports either. Nothing here swallows a
    runtime error from an import or a call.
    """
    explicit = _dsa_indexer_choice(runner) == DSA_INDEXER_B12X
    if native_tp2 is None:
        native_tp2 = explicit and _native_b12x_tp2(runner, text_config)
    else:
        native_tp2 = explicit and native_tp2
    refusal = _b12x_refusal(runner, text_config, native_tp2=native_tp2)
    if refusal is not None:
        if not explicit:
            return None
        raise _b12x_ineligible(refusal)
    if explicit:
        from sglang.srt.layers.attention import mistral5_b12x

        indexer = mistral5_b12x.create_indexer(runner.device)
        if indexer is None:
            raise NotImplementedError(
                f"the bundled {DSA_INDEXER_B12X} indexer declined to build for "
                f"{runner.device}; an explicit {DSA_INDEXER_OVERRIDE} does not "
                "fall back to the selection already in this tree."
            )
        # Only the explicit bundled serving instance opts into shared eager
        # prefill scratch; auto/external and direct construction stay legacy.
        if hasattr(indexer, "_share_eager_prefill"):
            indexer._share_eager_prefill = True
            max_running = getattr(runner, "max_running_requests", None)
            if max_running and hasattr(indexer, "_shared_prefill_plan_limit"):
                indexer._shared_prefill_plan_limit = max(16, int(max_running))
        return indexer
    from sglang.srt.layers.attention import mistral5_b12x_index

    return mistral5_b12x_index.create_indexer(runner.device)


def _resolve_kv_cache_layout(runner: ModelRunner) -> bool:
    """Which attention K/V cache this build can read, by flag name.

    Returns True for the block-scaled E4M3 cache (``--kv-cache-dtype fp8_e4m3``) and
    False for the control (the model dtype, which is what the launch recipe pins).
    Anything else raises: the FP8 index *keys* are unaffected either way, and every
    other KV dtype here is quantized by a contract this reader does not implement,
    so reading it would multiply the cache by an exponent nobody stored.

    E4M3 is refused unless the checkpoint says it was trained with one
    (``text_config.dsa_fp8_kv_cache``): quantizing a cache the model never saw is a
    numerics change, not a memory saving, and it is not this flag's job to make it.
    """
    model_dtype = runner.model_config.dtype
    kv_cache_dtype = getattr(runner, "kv_cache_dtype", model_dtype)
    kv_cache_dtype_str = getattr(runner, "kv_cache_dtype_str", None)
    if kv_cache_dtype == model_dtype and kv_cache_dtype_str != "mxfp8":
        return False
    is_e4m3 = kv_cache_dtype is torch.float8_e4m3fn and kv_cache_dtype_str == "fp8_e4m3"
    if is_e4m3:
        text_config = _text_config_of(runner.model_config.hf_config)
        if not bool(getattr(text_config, "dsa_fp8_kv_cache", True)):
            raise NotImplementedError(
                "--kv-cache-dtype fp8_e4m3 asks this checkpoint for an FP8 KV cache "
                "its config says it does not train with (dsa_fp8_kv_cache=False); "
                "launch with --kv-cache-dtype auto."
            )
        return True
    raise NotImplementedError(
        "Mistral 5 DSA on this build reads a BF16 full-attention cache "
        "(--kv-cache-dtype auto) or an E4M3 one with block-128 power-of-two scales "
        f"(--kv-cache-dtype fp8_e4m3); got kv_cache_dtype={kv_cache_dtype} "
        f"(kv_cache_dtype_str={kv_cache_dtype_str!r})."
    )


def create_mistral5_dsa_backend(runner: ModelRunner, full_attn_backend):
    """Full-attention backend factory for the Mistral 5 hybrid model.

    Wired from ``configs/mistral5.py``'s linear-attention registration (see
    ``attention_registry.attn_backend_wrapper``) for the target model only: the
    MTP draft is dense MQA and keeps the backend it was given.
    """
    hf_config = runner.model_config.hf_config
    arch = (getattr(hf_config, "architectures", None) or [None])[0]
    text_config = _text_config_of(hf_config)
    index_topk = getattr(text_config, "index_topk", None)
    choice = _dsa_indexer_choice(runner)
    if arch == MTP_ARCH or not index_topk:
        if choice == DSA_INDEXER_B12X and arch != MTP_ARCH:
            # No index means nothing to score, and the refusal belongs to whoever
            # asked: the MTP draft is dense MQA by design and carries the target's
            # override map, so it keeps the backend it was given either way.
            raise NotImplementedError(
                f"{DSA_INDEXER_OVERRIDE}={choice!r} asks this target to select "
                f"through an index it does not have (architectures={arch!r}, "
                f"index_topk={index_topk!r}): there is no DSA index here to "
                "score, so there is no selection to opt into. Drop the choice."
            )
        return full_attn_backend
    if isinstance(full_attn_backend, Mistral5DsaAttnBackend):
        # Already wrapped (split prefill/decode backends both pass through the
        # wrapper); wrapping twice would score the same rows twice.
        return full_attn_backend
    is_fp8_kv = _resolve_kv_cache_layout(runner)
    context_len = int(getattr(runner.model_config, "context_len", 0) or 0)
    backend_str = runner.prefill_attention_backend_str or getattr(
        runner, "attn_backend_str", None
    )
    if not extend_is_sparse(context_len, int(index_topk)):
        if choice == DSA_INDEXER_B12X:
            # Below the threshold there is no selection to make: every causal
            # key of a request survives top-k, so the dense backend the runner
            # resolved already attends exactly and the DSA stage never runs.
            # Saying so beats booting an explicit choice that does nothing.
            raise NotImplementedError(
                f"{DSA_INDEXER_OVERRIDE}={choice!r} selects the sparse index "
                f"selection, which never runs at context_len={context_len} <= "
                f"index_topk={index_topk}: every causal key survives top-k there, "
                "so the stage stays dense (exact, with nothing to select). Raise "
                "--context-length past the index top-k, or drop the choice."
            )
        if is_fp8_kv:
            # The whole run would stay in the wrapped dense backend, whose kernels
            # take one descale for a whole tensor at best and would read these E4M3
            # rows against an exponent they never saw.
            raise NotImplementedError(
                "an E4M3 Mistral 5 KV cache is read by the DSA stage, which needs "
                f"to be running: context_len={context_len} <= index_topk={index_topk} "
                "keeps every step dense. Raise --context-length past the threshold "
                "or launch with --kv-cache-dtype auto."
            )
        # Exact, not a substitute: every causal key survives top-k within the
        # whole model context, so there is nothing to select.
        logger.warning(
            "Mistral 5 DSA using dense %s (exact because context_len=%d <= "
            "index_topk=%d); raise --context-length past the threshold to get "
            "sparse attention.",
            type(full_attn_backend).__name__,
            context_len,
            index_topk,
        )
        return full_attn_backend
    if backend_str is not None and backend_str not in _SM120_DENSE_BACKENDS:
        logger.info(
            "Mistral 5 DSA wrapping %s: upstream uses its TRT-LLM sparse kernels, "
            "this build selects top-k itself and attends through Triton.",
            backend_str,
        )
    logger.info(
        "Mistral 5 sparse-MQA DSA over %s (context_len=%d, index_topk=%d, "
        "index_head_dim=%d, index_n_heads=%d, fp8_kv=%s, page_size=%d).",
        type(full_attn_backend).__name__,
        context_len,
        index_topk,
        getattr(text_config, "index_head_dim", 0),
        getattr(text_config, "index_n_heads", 0),
        is_fp8_kv,
        runner.page_size,
    )
    return Mistral5DsaAttnBackend(runner, full_attn_backend)


class Mistral5DSAIndexer(nn.Module):
    """Multi-head NoPE FP8 DSA indexer (J=4 heads on Nano, head_dim=128).

    Parameter names match the checkpoint and upstream: ``q_input_norm``,
    ``wq_b``, ``wk``, ``k_norm``, ``weights_proj``. The indexer is replicated, so
    TP1 needs no sharding; ``wk``/``weights_proj`` stay BF16 in both checkpoints.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.n_heads = int(config.index_n_heads)
        self.head_dim = int(config.index_head_dim)
        if self.head_dim != 128:
            raise ValueError(
                "Mistral 5 DSA index keys are quantized in one 128-wide block "
                f"(the width the UE8M0 scale covers); got "
                f"index_head_dim={self.head_dim}"
            )
        self.apply_hadamard = bool(getattr(config, "index_apply_hadamard", False))
        self.weight_scale = (self.n_heads**-0.5) * (self.head_dim**-0.5)

        self.q_input_norm = LayerNorm(
            config.hidden_size, eps=getattr(config, "indexer_norm_eps", 1e-6)
        )
        self.wq_b = ReplicatedLinear(
            config.hidden_size,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )
        self.wk = ReplicatedLinear(
            config.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=None,
            prefix=add_prefix("wk", prefix),
        )
        self.k_norm = LayerNorm(
            self.head_dim, eps=getattr(config, "indexer_norm_eps", 1e-6)
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.n_heads,
            bias=False,
            quant_config=None,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.register_buffer("_wk_wproj_weight", None, persistent=False)

    def refresh_cached_weights(self) -> None:
        """Concat ``wk``/``weights_proj`` so one GEMM produces both."""
        w = torch.cat(
            [self.wk.weight.detach(), self.weights_proj.weight.detach()], dim=0
        )
        # Pad rows to a multiple of 32 so cuBLAS picks a non-splitK tile on
        # decode-sized batches (upstream pads for the same reason).
        pad = (-w.shape[0]) % 32
        if pad:
            w = F.pad(w, (0, 0, 0, pad))
        self._wk_wproj_weight = w.contiguous()

    def _load_wk_wproj(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._wk_wproj_weight is None:
            self.refresh_cached_weights()
        return F.linear(hidden_states, self._wk_wproj_weight)

    def forward_fused(
        self,
        hidden_states: torch.Tensor,
        *,
        n_heads_padded: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantized query heads + *raw* (un-normed) key, for the fused paged store.

        Returns ``(q_fp8 [rows, n_heads_padded, head_dim], weights [rows,
        n_heads_padded], k_raw [rows, head_dim])``. The key norm + quantization
        happen at the store so the paged cache write reads the key once.
        """
        q = self.wq_b(self.q_input_norm(hidden_states))[0].view(
            -1, self.n_heads, self.head_dim
        )
        wk_wproj = self._load_wk_wproj(hidden_states)
        k_raw = wk_wproj[:, : self.head_dim]
        raw_weights = wk_wproj[:, self.head_dim : self.head_dim + self.n_heads]
        q_fp8, q_scale = quantize_fp8_pow2(q.reshape(-1, self.head_dim))
        q_fp8 = q_fp8.view(-1, self.n_heads, self.head_dim)
        weights = (
            raw_weights.float() * q_scale.view(-1, self.n_heads) * self.weight_scale
        )
        if n_heads_padded > self.n_heads:
            pad = n_heads_padded - self.n_heads
            q_fp8 = F.pad(q_fp8, (0, 0, 0, pad))
            weights = F.pad(weights, (0, pad))
        return q_fp8, weights, k_raw

    def quantize_and_norm_key(
        self, k_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``k_norm`` + block-128 UE8M0 FP8 quantization of the index key."""
        k = self.k_norm(k_raw)
        if self.apply_hadamard:
            from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation

            k = rotate_activation(k)
        return quantize_fp8_pow2(k)

    def forward(
        self, hidden_states: torch.Tensor, *, _fuse_qk: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(q_fp8, weights, k_fp8, k_scale)``, optionally preparing
        index Q/K together for native target verification.
        """
        q = self.wq_b(self.q_input_norm(hidden_states))[0].view(
            -1, self.n_heads, self.head_dim
        )
        k = self.k_norm(self.wk(hidden_states)[0])
        if self.apply_hadamard:
            from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation

            q = rotate_activation(q)
            k = rotate_activation(k)
        qk = None
        if _fuse_qk:
            from sglang.kernels.ops.attention.mistral5_dsa_qk import (
                quantize_qk,
            )

            qk = quantize_qk(q, k)
        if qk is None:
            q_fp8, q_scale = quantize_fp8_pow2(q.reshape(-1, self.head_dim))
            k_fp8, k_scale = quantize_fp8_pow2(k)
        else:
            q_fp8, q_scale, k_fp8, k_scale = qk
        weights = self.weights_proj(hidden_states)[0].float() * self.weight_scale
        weights = weights * q_scale.view(-1, self.n_heads)
        return q_fp8.view(-1, self.n_heads, self.head_dim), weights, k_fp8, k_scale


class Mistral5Attention(nn.Module):
    """NoPE MQA (n_kv_heads=1, head_dim=256) with the optional FP8 DSA indexer.

    Signature/parameter names match upstream's model file so ``models/mistral5.py``
    can import this class unchanged: ``qkv_proj``, ``o_proj``, ``indexer``,
    ``attn``, ``forward(hidden_states, forward_batch, *, skip_all_reduce=False)``,
    ``forward_sp(...)``.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        use_dsa: bool = True,
    ):
        super().__init__()
        tp_size = get_parallel().attn_tp_size
        self.head_dim = int(config.head_dim)
        self.num_heads = int(config.num_attention_heads) // tp_size
        self.num_kv_heads = max(1, int(config.num_key_value_heads) // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        tp_kwargs = {
            "tp_rank": get_parallel().attn_tp_rank,
            "tp_size": tp_size,
        }
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
            **tp_kwargs,
        )
        self.o_proj = RowParallelLinear(
            input_size=config.num_attention_heads * self.head_dim,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("o_proj", prefix),
            **tp_kwargs,
        )
        self.indexer = (
            Mistral5DSAIndexer(
                config, quant_config=quant_config, prefix=add_prefix("indexer", prefix)
            )
            if use_dsa
            else None
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            prefix=add_prefix("attn", prefix),
        )

    def _backend_supports_dsa(self) -> bool:
        backend = get_attn_backend()
        full_backend = getattr(backend, "full_attn_backend", backend)
        return bool(getattr(full_backend, "supports_mistral5_dsa", False))

    def _forward_qkv(
        self,
        hidden_states: torch.Tensor,
        qkv: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.indexer is None or not self._backend_supports_dsa():
            return self.attn(q, k, v, forward_batch)
        backend = get_attn_backend()
        backend = getattr(backend, "full_attn_backend", backend)
        requests = getattr(forward_batch, "batch_size", 0)
        verify_width = getattr(backend, "_verify_row_width", 0)
        fuse_qk = (
            forward_batch.forward_mode.is_target_verify()
            and isinstance(requests, int)
            and getattr(backend, "_verify_fused_w4_store", False)
            and 2 <= verify_width <= 8
            and 1 <= requests <= 16
            and hidden_states.shape[0] == requests * verify_width
        )
        if fuse_qk:
            q_fp8, weights, k_fp8, k_scale = self.indexer(hidden_states, _fuse_qk=True)
        else:
            q_fp8, weights, k_fp8, k_scale = self.indexer(hidden_states)
        return self.attn(
            q,
            k,
            v,
            forward_batch,
            # ``aux_tensors`` is the tree's existing escape hatch for tensors a
            # piecewise-graph segment cannot carry in the op schema; the backend
            # reads the named kwargs and ignores this one.
            dsa_index_q_fp8=q_fp8,
            dsa_index_weights=weights,
            dsa_index_k_fp8=k_fp8,
            dsa_index_k_scale=k_scale,
            aux_tensors=[q_fp8, weights, k_fp8, k_scale],
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_all_reduce: bool = False,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        out = self._forward_qkv(hidden_states, qkv, forward_batch)
        out, _ = self.o_proj(out, skip_all_reduce=skip_all_reduce)
        return out

    def forward_sp(
        self,
        local_hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        num_tokens: int,
        padded_tokens: int,
        tp_group,
        alt_stream: Optional[torch.cuda.Stream] = None,
        return_partial: bool = False,
    ) -> torch.Tensor:
        """Sequence-parallel forward. TP1 has nothing to gather, so the shards
        are the full hidden states; anything wider needs upstream's fused
        all-gather-linear collectives, which the text-only baseline excludes.
        """
        if get_parallel().attn_tp_size != 1:
            raise NotImplementedError(
                "Mistral 5 attention sequence parallel needs "
                "layers/mistral5_sp_collectives (upstream); this build is TP1."
            )
        qkv, _ = self.qkv_proj(local_hidden_states[:num_tokens])
        out = self._forward_qkv(local_hidden_states[:num_tokens], qkv, forward_batch)
        if return_partial:
            partial, _ = self.o_proj(out, skip_all_reduce=True)
            return partial
        out, _ = self.o_proj(out)
        return out


class Mistral5DsaAttnBackend(AttentionBackend):
    """DSA selection over the runner's dense full-attention backend.

    Composition, not subclassing: the wrapped backend owns the KV write, the CUDA
    graph state and every attribute the hybrid wrapper reaches for (via
    ``__getattr__``), and this class only adds index-cache maintenance and the
    > ``index_topk`` selection.
    """

    supports_mistral5_dsa = True
    # The step plan reads the host sequence-length mirror.
    needs_cpu_seq_lens = True

    def __init__(self, model_runner: ModelRunner, dense_backend: AttentionBackend):
        self._dense_backend = dense_backend
        self._model_runner = model_runner
        self.device = model_runner.device
        text_config = model_runner.model_config.hf_text_config
        self.is_fp8_kv = _resolve_kv_cache_layout(model_runner)
        # The checkpoint's own KV quantization floor, handed to the pool that writes
        # the cache: 0.0 is the reference default and what an unquantized cache uses.
        self.kv_scale_floor = float(
            getattr(text_config, "dsa_fp8_kv_cache_scale_floor", 0.0)
        )
        self.index_topk = int(text_config.index_topk)
        if self.index_topk % 4:
            raise ValueError(
                f"Mistral 5 index_topk must be a multiple of 4, got {self.index_topk}"
            )
        self.index_head_dim = int(text_config.index_head_dim)
        self.index_n_heads = int(text_config.index_n_heads)
        self.page_size = int(model_runner.page_size)
        if self.page_size % MISTRAL5_DSA_INDEX_PAGE:
            raise ValueError(
                f"Mistral 5 DSA requires --page-size to be a multiple of "
                f"{MISTRAL5_DSA_INDEX_PAGE} (the paged index cache's block); got "
                f"--page-size {self.page_size}."
            )
        kv_pool = model_runner.token_to_kv_pool
        if not isinstance(kv_pool, Mistral5DsaTokenToKVPool):
            raise TypeError(
                "Mistral 5 DSA requires the Mistral5DsaTokenToKVPool hybrid cache "
                f"(see kv_cache_configurator._build_hybrid_linear_kv_pool); got "
                f"{type(kv_pool).__name__}."
            )
        if model_runner.model_config.get_num_kv_heads(get_parallel().attn_tp_size) != 1:
            raise NotImplementedError(
                "Mistral 5 DSA is MQA: exactly one KV head per rank. TP>1 over "
                "fewer KV heads needs the replicated-KV path upstream uses."
            )
        self._kv_pool = kv_pool
        if self.is_fp8_kv:
            if kv_pool.kv_scales is None:
                raise TypeError(
                    "an E4M3 Mistral 5 KV cache needs the pool that carries its block "
                    "scales; the bound Mistral5DsaTokenToKVPool allocated no "
                    "kv_scales buffer, so nothing could dequantize what it stores."
                )
            kv_pool.kv_scale_floor = self.kv_scale_floor
            # The pool publishes its scale rows as a transfer component
            # (get_kv_scale_state_buf_infos), but the PD registration path today
            # appends block scales only for MHATokenToKVPoolMXFP8 -- so a decoded node
            # would receive the E4M3 payload and none of its exponents. Refuse the pair
            # until that component is registered (see the task's Core interface note).
            mode = getattr(
                getattr(model_runner, "server_args", None),
                "disaggregation_mode",
                "null",
            )
            if mode not in (None, "", "null"):
                raise NotImplementedError(
                    "an E4M3 Mistral 5 KV cache does not survive "
                    f"--disaggregation-mode {mode!r}: the KV scale rows are not a "
                    "registered transfer "
                    "component yet, so the decode node would read quantized rows with "
                    "no exponents. Run without PD disaggregation, or register "
                    "Mistral5DsaTokenToKVPool.get_kv_scale_state_buf_infos() as a "
                    "StateType.BLOCK_SCALE component."
                )
        self.full_layer_to_idx = dict(kv_pool.full_attention_layer_id_mapping)
        # The first DSA layer in model execution order (the mapping's values
        # are positions in the model's layer list). On the measured launch,
        # a captured W4 uniform-verify step resets the score scratch to -inf
        # in this layer's selection, once per replay, before that step's
        # first scoring write -- see ``_select_slots_paged``.
        self._first_dsa_layer = min(
            self.full_layer_to_idx,
            key=self.full_layer_to_idx.get,
            default=None,
        )
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.score_width = score_width(
            model_runner.model_config.context_len, MISTRAL5_DSA_INDEX_PAGE
        )
        self.rows: Optional[_Mistral5DsaRows] = None
        self.is_sparse = False
        self.score_width_step = self.score_width
        self._slot_window: Optional[torch.Tensor] = None
        self._slot_window_width: int = 0
        self._slot_window_batch: Optional[ForwardBatch] = None
        # Captured-decode state: this step scores its rows through the paged
        # kernel, out of a score scratch that outlives every captured graph.
        self._paged_decode_step = False
        self._index_scratch: Optional[torch.Tensor] = None
        self._index_scratch_blocks: List[torch.Tensor] = []
        # Uniform-verify plan state (see ``_init_verify_metadata``): the step
        # flags every plan resets, and the per-bucket persistent tensors a
        # captured verify graph records its reads against -- the row-to-request
        # map (values fixed by the bucket's shape) and the ``positions + 1``
        # causal bounds (refreshed out of the graph at every plan) -- each kept
        # for the backend's life, so no replay indexes storage a later bucket
        # took back.
        self._verify_plan = False
        self._verify_row_width = 0
        self._verify_b12x_w4 = False
        self._verify_fused_w4_store = False
        self._verify_w4_logged = False
        self._verify_request_maps: dict = {}
        self._verify_context_buffers: dict = {}
        # The launch this skip is audited on: the standard FlashInfer child by exact
        # type -- not ``isinstance``, because ``TRTLLMHAAttnBackend`` inherits it and
        # its in-graph half, which this class always calls, reads metadata its
        # out-of-graph half built --, undispatched, no sliding-window buffer to
        # refill, consumer Blackwell, one rank with no replica, Nano not Flash, the
        # bundled MTP draft rather than another checkpoint verifying at the same
        # width, and an index cache behind every full-attention layer this stage
        # holds (the model gives every one of them an indexer, and
        # ``_dense_fallback`` is that backstop). Name-matched so no launch imports
        # flashinfer for it, every read declines on missing information, and the
        # step contributes only its mode.
        dense_cls = type(dense_backend)
        attention_layer_ids = getattr(text_config, "full_attention_layer_ids", None)
        self._dense_verify_prep_is_dead = (
            getattr(text_config, "moe_router_bias_space", None) == "score"
            and (dense_cls.__module__, dense_cls.__qualname__)
            == (
                "sglang.srt.layers.attention.flashinfer_backend",
                "FlashInferAttnBackend",
            )
            and getattr(dense_backend, "dispatch_reason", None) is None
            and not getattr(dense_backend, "use_sliding_window_kv_pool", False)
            and _bundled_native_mtp_draft(model_runner)
            and _sm120_device(model_runner.device)
            and get_parallel().attn_tp_size == 1
            and _single_rank_without_replicas()
            and bool(attention_layer_ids)
            and set(attention_layer_ids) == set(self.full_layer_to_idx)
        )
        # Whether this step ran the dense backend's metadata prep; set only by the
        # skip below and reset by every plan, so ``_dense_fallback`` can refuse a
        # layer that needs the plan rather than attend off the previous step's.
        self._dense_prep_skipped = False
        # The b12x paged index selection, built once for the shapes its kernels
        # are written for (see ``_new_b12x_indexer``); ``None`` keeps every step
        # on the stock selection. Injected directly by the CPU mapping tests, so
        # the dispatch reads this attribute and nothing else decides it.
        self._b12x_bundled = _dsa_indexer_choice(model_runner) == DSA_INDEXER_B12X
        # Audit once at construction; every width of a native TP2 state reuses it.
        self._b12x_stable_ties = self._b12x_bundled and _native_b12x_tp2(
            model_runner, text_config
        )
        self._b12x = _new_b12x_indexer(
            model_runner, text_config, native_tp2=self._b12x_stable_ties
        )
        # Dense FlashInfer graph storage is unused only when the actual native
        # verify plan can take the bundled b12x route. Keep this launch proof
        # separate from _verify_b12x_w4, which metadata planning sets later.
        self._dense_graph_state_width = 0
        if (
            self._dense_verify_prep_is_dead
            and self._b12x_bundled
            and self._b12x is not None
            and self.is_fp8_kv
            and self.page_size == MISTRAL5_DSA_INDEX_PAGE
            and _draft_revision_pin_matches()
            and self.index_n_heads == 4
            and self.index_head_dim == 128
            and self.index_topk == 2048
        ):
            self._dense_graph_state_width = (
                4
                if _native_w4_target_verify_launch(model_runner)
                else _native_verify_width(model_runner)
            )
        self._dense_graph_state_is_dead = self._dense_graph_state_width > 0
        # The fused score-selection pass of ``_select_slots``: the head reduction,
        # the key scale, the -inf padding and the causal mask folded into the one
        # write of the score matrix an eager prefill makes. Decided here, once, so
        # the selection does not pay a device query per layer, and decided for this
        # launch alone. The router-bias stamp is the model identity, because a
        # 4 x 128 indexer scoring top-2048 is a shape and not a model, and
        # ``_single_rank_without_replicas()`` is the rank identity, because attention
        # data parallel divides ``attn_tp_size`` down to 1 without making the launch
        # single-rank. Any other model, card or topology keeps the torch scoring
        # ``_select_slots`` already had.
        self._fused_extend_scores = (
            getattr(text_config, "moe_router_bias_space", None) == "score"
            and _sm120_device(self.device)
            and get_parallel().attn_tp_size == 1
            and _single_rank_without_replicas()
            and self.index_n_heads == 4
            and self.index_head_dim == 128
            and self.index_topk == 2048
        )

    # ---------------------------------------------------------------- delegation

    def __getattr__(self, name: str):
        # Anything the hybrid wrapper or the graph runners ask for that this
        # class does not define belongs to the dense backend being wrapped.
        if name.startswith("__") or name == "_dense_backend":
            raise AttributeError(name)
        return getattr(self._dense_backend, name)

    @property
    def data_type(self):
        return self._dense_backend.data_type

    @property
    def verify_mask(self):
        return self._dense_backend.verify_mask

    def shared_read_ends(self, fm):
        # The wrapped dense backend consumes the shared batch data in its
        # metadata prep, but this backend gathers its req_to_token window in
        # forward -- after the in-graph read-done marker -- so a replayed
        # decode or verification graph can still read a shared request row
        # when the dense backend marks its own reads complete. Take the later
        # of the post-replay fence and the inherited bound. This means
        # UNKNOWN still waits for the whole forward. Other modes keep the
        # dense backend's bound.
        declared = self._dense_backend.shared_read_ends(fm)
        if fm.is_decode() or fm.is_target_verify():
            return SharedReadEnds.max_of([SharedReadEnds.POST_REPLAY, declared])
        return declared

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        _reject_irregular_verify(forward_batch)
        self._dense_backend.init_forward_metadata(forward_batch)
        self._init_dsa_metadata(forward_batch)

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        _reject_irregular_verify(forward_batch)
        if (
            self._dense_verify_prep_is_dead
            and forward_batch.forward_mode.is_target_verify()
        ):
            # Plan the step, and plan it alone: an all-DSA model verifies every
            # full-attention layer through ``_sparse_attention``, so nothing reads
            # the wrapped backend's prefill plan here -- and it is not free, since
            # the verify set is the one cuda-graph wrapper set the dense backend
            # keeps without a sync-free plan (its own note beside ``fast_prefill_plan``
            # calls the plain ``plan`` a blocking D2H on the replay hot path). What
            # share of the lost overlap that is stays a GPU question; it is dead
            # work either way. Planning first keeps the guard honest, because
            # ``_init_verify_metadata`` is what refuses ``b12x``, a tree, a ragged
            # layout and a row count that is not ``requests * draft_token_num``, and
            # a replay view carries the capture mode, so capture and its replays
            # decide alike.
            self._init_dsa_metadata(forward_batch, in_capture=in_capture)
            self._dense_prep_skipped = True
            return
        self._dense_backend.init_forward_metadata_out_graph(
            forward_batch, in_capture=in_capture
        )
        self._init_dsa_metadata(forward_batch, in_capture=in_capture)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        self._dense_backend.init_forward_metadata_in_graph(forward_batch)
        # A captured graph must gather live req_to_token rows, not the window the
        # warmup forward left behind.
        self._reset_slot_window()

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        if (
            self._dense_graph_state_is_dead
            and max_bs > 0
            and max_num_tokens == max_bs * self._dense_graph_state_width
        ):
            # The configured width is fixed for this backend's capture state at
            # every capture bucket. The target EAGLE runner captures TARGET_VERIFY
            # only;
            # eager dense callers use the dense backend's non-graph wrappers.
            return None
        return self._dense_backend.init_cuda_graph_state(max_bs, max_num_tokens)

    def get_cuda_graph_seq_len_fill_value(self):
        return self._dense_backend.get_cuda_graph_seq_len_fill_value()

    def support_triton(self):
        return True

    # ------------------------------------------------------------------ planning

    def _init_dsa_metadata(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        """Plan the step once: causal bound, scoring width, row groups, sparse flag.

        The width is derived from this batch's sequence lengths, not from the model's
        maximum context: a decode step with a handful of live tokens must not gather
        and score a megabyte of index keys per request per layer. ``seq_lens_cpu`` is
        the host copy the batch already carries, so planning costs no device sync
        inside a captured graph; where it is absent (an eager metadata pass that only
        has the GPU tensor) the sync is outside any capture and costs latency, not
        correctness.

        A capture-time plan (``in_capture``) is the exception for graph
        *decode* and graph *target-verify*: the static batch they see carries
        the runner's dummy ``seq_len_fill_value`` lengths, and replay updates
        the *buffers*, not the Python objects the captured kernels read, so
        the captured width is planned for the whole configured request table
        (page-rounded context length, clamped to the table's width in
        :meth:`_request_slot_window`). Correctness at replay comes from the
        live lengths the causal bound reads through the stable buffer, never
        from this width. Extend-mode capture batches keep this plan's
        live-length rule.

        That width is a bound on what the step may reach, not on what it reads:
        the captured decode step takes the paged selection in
        :meth:`_select_slots_paged`, which stops each row at the live length it
        loads from the same stable buffer, and it gets its score scratch here --
        out of the graph, before the warmup forwards run, so no allocation is
        recorded and the address the kernels are captured against stays valid for
        the life of the backend.
        """
        _reject_irregular_verify(forward_batch)
        mode = forward_batch.forward_mode
        self.rows = None
        self.is_sparse = False
        self.score_width_step = self.score_width
        self._paged_decode_step = False
        self._verify_plan = False
        self._verify_row_width = 0
        self._verify_b12x_w4 = False
        self._verify_fused_w4_store = False
        self._dense_prep_skipped = False
        self._reset_slot_window()
        if mode.is_target_verify():
            self._init_verify_metadata(forward_batch, in_capture)
            return
        if in_capture and mode.is_decode():
            # The dummy lengths of a decode-graph capture batch are a
            # placeholder, not a bound: read no host state (none of it is
            # live) and price the full configured table. The prefill graph
            # runner passes the same in_capture flag for EXTEND batches --
            # there the original live-length plan stands.
            max_len = self.score_width
            # The table is the *bound*; it is not what the step has to read. The
            # captured selection goes through the paged kernel, which stops each
            # row at the live length it reads out of the buffers replay updates,
            # so a short request in a megabyte-wide table scores its own keys.
            self._paged_decode_step = True
            # The b12x path ranks inside the indexer and maps the returned
            # positions through the page table, so the FP32 score scratch the
            # paged kernel writes into is never touched -- do not price it.
            if self._b12x is None:
                self._index_score_scratch(
                    forward_batch.batch_size, self._paged_score_width()
                )
        elif forward_batch.seq_lens_cpu is not None:
            max_len = int(forward_batch.seq_lens_cpu.max())
        elif not torch.cuda.is_current_stream_capturing():
            max_len = int(forward_batch.seq_lens.max().item())
        else:
            # In-graph with no host copy: fall back to the static bound, which is
            # correct but prices the whole context. Decode batches carry
            # ``seq_lens_cpu``, so this is the odd path, not the common one.
            max_len = self.score_width
        self.score_width_step = score_width(max_len, MISTRAL5_DSA_INDEX_PAGE)
        self.is_sparse = extend_is_sparse(max_len, self.index_topk)
        if not mode.is_extend():
            # Decode: one row per request, and its causal set is the sequence written
            # so far. Selection is not conditional on the length -- that choice is
            # read from GPU state, so a length-dependent branch would not survive
            # graph replay -- but at or below the threshold it keeps every causal
            # key, which is the set the dense kernel would have read.
            self.rows = _Mistral5DsaRows(
                requests=torch.arange(
                    forward_batch.batch_size,
                    dtype=torch.int32,
                    device=self.device,
                ),
                # The runner's stable seq_lens buffer itself, not a converted
                # snapshot: the captured causal bounds must read the int64
                # lengths replay updates in place (causal_topk and the valid
                # count widen to long internally). A copy made here would hold
                # the capture-time dummy forever, and once the next replan
                # drops its last reference the allocator is free to hand its
                # storage -- still being read by the recorded kernels -- to
                # someone else.
                context_lens=forward_batch.seq_lens,
                spans=[1] * int(forward_batch.batch_size),
                batch_order=True,
            )
            return
        batch = torch.arange(
            forward_batch.batch_size,
            dtype=torch.int32,
            device=forward_batch.seq_lens.device,
        )
        spans = forward_batch.extend_seq_lens_cpu
        if spans is None:
            spans = forward_batch.extend_seq_lens.tolist()
        self.rows = _Mistral5DsaRows(
            requests=torch.repeat_interleave(batch, forward_batch.extend_seq_lens),
            context_lens=(forward_batch.positions + 1).to(torch.int32),
            spans=spans,
        )

    def _init_verify_metadata(
        self, forward_batch: ForwardBatch, in_capture: bool
    ) -> None:
        """Plan one target-verify step of the fixed top-k=1 uniform MTP chain.

        The row mapping is the pinned upstream's (sglang PR 59465,
        JustinTong0323/sglang@3ea0f99, ``_verify_rows``): the verify batch is
        request-major at a uniform width, so query row ``i`` belongs to request
        ``i // draft_token_num`` with causal bound ``positions[i] + 1``; the
        width includes the bonus token (column 0 of every request is the token
        the target sampled last step), so per-query bounds are what hide a
        row's request's later chain columns -- and every other request's slots
        -- from it. The page and top-k boundaries resolve through the same
        ``causal_topk`` the decode and prefill plans use. This step's K/V,
        index keys and block scales are stored through the spec-V2-mapped
        ``out_cache_loc`` -- the locations the request's row actually points
        at, wherever the radix cache put them -- before selection runs (see
        ``forward_extend``), so the columns the plan writes this step are live
        keys for the later rows of the same request.

        Like a captured decode, a captured stock verify step plans for the whole
        clamped table and ranks through the paged selection. An eligible bundled
        native W1..W8 plan uses grouped b12x selection instead; its per-row bounds
        are copied out of the graph, from the batch's ``positions`` buffer into
        this backend's per-bucket buffer, at every plan -- capture, each
        replay's out-of-graph init after the replay refreshed the buffers, and
        eager alike -- so the recorded kernels read the bounds the replay wrote
        rather than the values the warmup computed eagerly. A tree (top-k>1)
        or ragged verify layout, a batch whose rows are not that uniform
        product, missing verify metadata, malformed rows, and unsupported
        ``b12x`` selections raise -- verify is never silently handed to the
        dense backend.
        """
        self._verify_fused_w4_store = False
        if self._b12x is not None or self._b12x_bundled:
            if not self._b12x_bundled:
                raise NotImplementedError(
                    "Mistral 5 DSA target-verify selection does not run through the "
                    f"{DSA_INDEXER_B12X} index on this build: that selection is "
                    "qualified for decode and prefill rows only, and which "
                    "selection a step runs cannot flip between a capture and its "
                    f"replays. Remove the {DSA_INDEXER_OVERRIDE} choice to verify "
                    "with the selection this tree already runs."
                )
            spec = getattr(forward_batch, "spec_info", None)
            draft_token_num = int(getattr(spec, "draft_token_num", 0) or 0)
            if draft_token_num <= 0:
                raise NotImplementedError(
                    "Mistral 5 DSA target-verify selection needs the uniform verify "
                    "width: forward_batch.spec_info carries no draft_token_num. The "
                    "row mapping below is the fixed-chain shape (every request "
                    "verifies the same number of tokens, bonus included); a verify "
                    "step without that metadata is refused, not scored on a "
                    "guessed layout."
                )
            if (
                int(getattr(spec, "topk", 1) or 1) > 1
                or getattr(spec, "ragged_verify_layout", None) is not None
            ):
                raise NotImplementedError(
                    "Mistral 5 DSA target-verify selection is uniform-width only: "
                    "a tree (top-k>1) or ragged verify layout neither row-maps "
                    "through i // draft_token_num nor keeps the chain's contiguous "
                    "per-request positions its causal bounds assume."
                )
            if (
                forward_batch.seq_lens.ndim != 1
                or forward_batch.positions.ndim != 1
                or forward_batch.req_pool_indices.ndim != 1
            ):
                raise NotImplementedError(
                    "Mistral 5 DSA target-verify selection needs rank-1 row metadata."
                )
            num_requests = int(forward_batch.seq_lens.shape[0])
            num_rows = int(forward_batch.positions.shape[0])
            if forward_batch.req_pool_indices.shape[0] < num_requests:
                raise NotImplementedError(
                    "Mistral 5 DSA target-verify selection needs one live pool row "
                    f"per request; got {forward_batch.req_pool_indices.shape[0]} "
                    f"pool rows for {num_requests} requests."
                )
            if num_rows != num_requests * draft_token_num:
                raise NotImplementedError(
                    "Mistral 5 DSA target-verify selection is uniform-width only: "
                    f"{num_rows} query rows over {num_requests} requests at width "
                    f"{draft_token_num} is not that product; a ragged or tree "
                    "verify layout reaches this shape."
                )
            # Fixed W4 keeps its legacy metadata gate; adaptive W4 must still
            # follow the active per-state width published by EAGLE.
            try:
                adaptive = bool(getattr(get_spec(), "speculative_adaptive", False))
            except (AssertionError, AttributeError, TypeError, ValueError):
                adaptive = False
            legacy_w4 = draft_token_num == 4 and not adaptive
            use_b12x_native = (
                self._b12x is not None
                and 1 <= draft_token_num <= 8
                and self.is_fp8_kv
                and self.page_size == MISTRAL5_DSA_INDEX_PAGE
                and (self._dense_verify_prep_is_dead or self._b12x_stable_ties)
                and (
                    legacy_w4
                    or (
                        draft_token_num == _native_verify_width(self._model_runner)
                        and (
                            draft_token_num == 4
                            or _native_chain_metadata_matches(spec, draft_token_num)
                        )
                    )
                )
                and _draft_revision_pin_matches()
                and self.index_n_heads == 4
                and self.index_head_dim == 128
                and self.index_topk == 2048
            )
            if not use_b12x_native:
                raise NotImplementedError(
                    "Mistral 5 DSA target-verify selection does not run through the "
                    f"{DSA_INDEXER_B12X} index on this launch: only the explicitly "
                    "bundled FP8-KV, 64-page native uniform W1..W8 SM120 TP1 or "
                    "native TP2 W1..W8 launch is supported. Another draft, a "
                    "tree, ragged or missing metadata, another width, or malformed "
                    "rows are refused; remove the "
                    f"{DSA_INDEXER_OVERRIDE} choice to use the selection this tree "
                    "already runs."
                )
            self._verify_plan = True
            self._verify_row_width = draft_token_num
            self._verify_b12x_w4 = True
            # ``_verify_b12x_w4`` covers every supported W1..W8 width. Keep
            # fixed W4's original launch proof; other fixed and adaptive widths
            # must match the active native EAGLE state used by the selection.
            # The legacy fused-store attribute also gates Q/K preparation at
            # the active per-state verify width, without broadening the writer.
            self._verify_fused_w4_store = (
                use_b12x_native
                and draft_token_num >= 2
                and (legacy_w4 or _native_chain_metadata_matches(spec, draft_token_num))
                and (
                    _native_w4_target_verify_launch(self._model_runner)
                    or draft_token_num == _native_verify_width(self._model_runner)
                )
                and self._model_runner.model_config.dtype is torch.bfloat16
                and _sm120_device(self.device)
            )
            if self._verify_fused_w4_store:
                from sglang.kernels.ops.attention.mistral5_w4_store import prepare

                prepare(self.device)
                if (
                    1 <= num_requests <= 16
                    and num_rows == num_requests * draft_token_num
                ):
                    from sglang.kernels.ops.attention.mistral5_dsa_qk import (
                        prepare as prepare_qk,
                    )

                    prepare_qk(self.device)
            request_map = self._verify_request_map(num_rows, draft_token_num)
            self.rows = _Mistral5DsaRows(
                requests=request_map,
                context_lens=self._verify_context_bounds(
                    forward_batch, num_rows, draft_token_num
                ),
                spans=[draft_token_num] * num_requests,
            )
            if num_rows == 0:
                self.score_width_step = score_width(0, MISTRAL5_DSA_INDEX_PAGE)
                self.is_sparse = False
                return
            if in_capture:
                # Grouped b12x ranks inside the indexer; do not allocate the
                # stock paged score scratch.
                self._paged_decode_step = False
                max_len = self.score_width
            elif forward_batch.seq_lens_cpu is not None:
                max_len = int(forward_batch.seq_lens_cpu.max()) + draft_token_num
            else:
                # No host mirror: use the conservative bound without a CUDA readback.
                max_len = self.score_width
            self.score_width_step = score_width(max_len, MISTRAL5_DSA_INDEX_PAGE)
            self.is_sparse = extend_is_sparse(max_len, self.index_topk)
            pool_rows = forward_batch.req_pool_indices[request_map.to(torch.long)]
            self.rows.context_lens.masked_fill_(pool_rows == 0, 0)
            physical_width = min(self.score_width_step, self._paged_score_width())
            self.rows.context_lens.clamp_(max=physical_width)
            return

        if self._b12x is not None:
            raise NotImplementedError(
                "Mistral 5 DSA target-verify selection does not run through the "
                f"{DSA_INDEXER_B12X} index on this build: that selection is "
                "qualified for decode and prefill rows only, and which "
                "selection a step runs cannot flip between a capture and its "
                f"replays. Remove the {DSA_INDEXER_OVERRIDE} choice to verify "
                "with the selection this tree already runs."
            )
        spec = getattr(forward_batch, "spec_info", None)
        draft_token_num = int(getattr(spec, "draft_token_num", 0) or 0)
        if draft_token_num <= 0:
            raise NotImplementedError(
                "Mistral 5 DSA target-verify selection needs the uniform verify "
                "width: forward_batch.spec_info carries no draft_token_num. The "
                "row mapping below is the fixed-chain shape (every request "
                "verifies the same number of tokens, bonus included); a verify "
                "step without that metadata is refused, not scored on a "
                "guessed layout."
            )
        if (
            int(getattr(spec, "topk", 1) or 1) > 1
            or getattr(spec, "ragged_verify_layout", None) is not None
        ):
            raise NotImplementedError(
                "Mistral 5 DSA target-verify selection is uniform-width only: "
                "a tree (top-k>1) or ragged verify layout neither row-maps "
                "through i // draft_token_num nor keeps the chain's contiguous "
                "per-request positions its causal bounds assume."
            )
        num_requests = int(forward_batch.seq_lens.shape[0])
        num_rows = int(forward_batch.positions.shape[0])
        if num_rows != num_requests * draft_token_num:
            raise NotImplementedError(
                "Mistral 5 DSA target-verify selection is uniform-width only: "
                f"{num_rows} query rows over {num_requests} requests at width "
                f"{draft_token_num} is not that product; a ragged or tree "
                "verify layout reaches this shape."
            )
        self._verify_plan = True
        self._verify_row_width = draft_token_num
        self.rows = _Mistral5DsaRows(
            requests=self._verify_request_map(num_rows, draft_token_num),
            context_lens=self._verify_context_bounds(
                forward_batch, num_rows, draft_token_num
            ),
            spans=[draft_token_num] * num_requests,
        )
        if in_capture:
            # The captured decode's rule: read no host state (none of it is
            # live at replay), price the whole clamped table, and take the
            # score scratch here -- out of the graph, before the warmup
            # forwards run -- so no allocation is recorded and the kernels
            # capture against the address replay will write.
            self._paged_decode_step = True
            self._index_score_scratch(num_rows, self._paged_score_width())
            max_len = self.score_width
        elif forward_batch.seq_lens_cpu is not None:
            # The committed length plus the width this step writes is the
            # longest causal bound any row of any request can carry.
            max_len = int(forward_batch.seq_lens_cpu.max()) + draft_token_num
        elif not torch.cuda.is_current_stream_capturing():
            max_len = int(forward_batch.positions.max().item()) + 1
        else:
            max_len = self.score_width
        self.score_width_step = score_width(max_len, MISTRAL5_DSA_INDEX_PAGE)
        self.is_sparse = extend_is_sparse(max_len, self.index_topk)

    def _verify_request_map(self, num_rows: int, draft_token_num: int) -> torch.Tensor:
        """The verify plan's ``[num_rows]`` row-to-request map, cached per bucket.

        ``i // draft_token_num`` is a fact of the bucket's shape, so the tensor
        is built once and kept for the backend's life: a captured graph records
        a read through it, where every other plan's ``requests`` is a device
        temporary the next replan replaces.
        """
        cached = self._verify_request_maps.get((num_rows, draft_token_num))
        if cached is None:
            cached = (
                torch.arange(num_rows, dtype=torch.int32, device=self.device)
                // draft_token_num
            )
            self._verify_request_maps[(num_rows, draft_token_num)] = cached
        return cached

    def _verify_context_bounds(
        self, forward_batch: ForwardBatch, num_rows: int, draft_token_num: int
    ) -> torch.Tensor:
        """``positions[i] + 1`` per row, copied into the plan's own buffer.

        The copy is the point: every plan -- capture, replay prep, eager --
        refreshes the *same* storage the recorded kernels read, from the
        batch's positions buffer, which the replay path updated ahead of this
        call. A ``positions + 1`` computed here would hold the capture-time
        dummy forever; an out-of-graph value read from it would be the
        warmup's, not the replay's.
        """
        key = (num_rows, draft_token_num)
        buffer = self._verify_context_buffers.get(key)
        if buffer is None:
            buffer = torch.empty(num_rows, dtype=torch.int32, device=self.device)
            self._verify_context_buffers[key] = buffer
        buffer.copy_(forward_batch.positions[:num_rows].to(torch.int64) + 1)
        return buffer

    def _request_slot_window(
        self, forward_batch: ForwardBatch, width: int
    ) -> torch.Tensor:
        """``[batch, width]`` physical KV slots — one row per *request*.

        Cached for the whole forward: the eight DSA layers of one batch all read
        the same window, so the gather happens once per forward rather than once
        per layer. It is keyed on the request rows rather than the query rows
        because a request's slots do not depend on how many tokens of it this
        step queries — an 8K-token prefill of one request scores against one
        window, not 8K copies of it. Holding the batch itself (not just its
        ``id()``) is what makes the cache sound: a freed ForwardBatch's address
        can be reused by the next one.
        """
        width = min(width, self.req_to_token.shape[1])
        if (
            self._slot_window is None
            or self._slot_window_batch is not forward_batch
            or self._slot_window_width != width
        ):
            req_rows = forward_batch.req_pool_indices.long()
            self._slot_window = self.req_to_token[:, :width][req_rows]
            self._slot_window_batch = forward_batch
            self._slot_window_width = width
        return self._slot_window

    def _reset_slot_window(self) -> None:
        self._slot_window = None
        self._slot_window_batch = None
        self._slot_window_width = 0

    # ------------------------------------------------------------ request window

    def _paged_score_width(self) -> int:
        """Columns a captured decode step can score: the table, clamped to the cache.

        The capture plan's width is the configured request table, but no step can
        have a live token past the index cache: a sequence of L tokens occupies L
        KV slots, the cache spans the whole pool (plus the allocator's reserved
        page), and a slot at or beyond its last page reads back as an empty key
        however the request table labels it (``scratch_addressing``). Nano
        configures 1,048,576 tokens of context; a launch whose cache is smaller
        than that gets a score scratch -- and with it the causal top-k over that
        scratch -- the size of the cache instead of the size of the context.
        """
        layers = sorted(self.full_layer_to_idx)
        if not layers:  # nothing to score against: the row itself is the only bound
            cache_slots = self.req_to_token.shape[1]
        else:
            # Every layer's buffer is the same page count; the pool allocates them
            # as one tensor, so any layer answers the question.
            cache_slots = (
                self._kv_pool.get_index_k_packed_buffer(layers[0]).shape[0]
                * MISTRAL5_DSA_INDEX_PAGE
            )
        return min(self.score_width, self.req_to_token.shape[1], cache_slots)

    def _index_score_scratch(self, rows: int, width: int) -> torch.Tensor:
        """The step's ``[rows, width]`` FP32 score row, out of the persistent scratch.

        Allocated before the capture (the decode-capture plan hook calls it, and so
        does any direct caller) and never freed while the backend lives: a replayed
        graph writes the address it recorded, so growing the scratch for a larger
        bucket leaves the graphs captured against a smaller one holding the block
        they were recorded against. That is the only reason the old blocks are kept
        rather than replaced -- one buffer covers every bucket when the runner
        captures its widest shape first, which ``DecodeCudaGraphRunner`` does.
        """
        scratch = self._index_scratch
        if scratch is None or scratch.shape[0] < rows or scratch.shape[1] < width:
            scratch = torch.empty(
                (rows, width), dtype=torch.float32, device=self.device
            )
            self._index_scratch_blocks.append(scratch)
            self._index_scratch = scratch
        return scratch[:rows, :width]

    # ------------------------------------------------------------------- stores

    def _store_index_k(
        self,
        layer: RadixAttention,
        loc: torch.Tensor,
        index_k_fp8: torch.Tensor,
        index_k_scale: torch.Tensor,
        *,
        index_k_raw: Optional[torch.Tensor] = None,
    ) -> None:
        if index_k_raw is not None:
            raise NotImplementedError(
                "the fused index-K norm-quant-store kernel (upstream "
                "fused_indexer_k_norm_quant_store) is not part of this port; "
                "pass the indexer's quantized k_fp8/k_scale instead"
            )
        if index_k_fp8 is None or index_k_scale is None:
            raise ValueError(
                "Mistral 5 DSA needs quantized index keys to maintain the cache; "
                "got index_k_fp8=None"
            )
        if layer.layer_id not in self.full_layer_to_idx:
            return
        from sglang.srt.mem_cache.memory_pool import unwrap_write_loc

        write_loc, _, full_loc = unwrap_write_loc(loc)
        self._kv_pool.set_index_k(
            layer.layer_id,
            full_loc if full_loc is not None else write_loc,
            index_k_fp8,
            index_k_scale,
        )

    def _dense_fallback(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mode: str,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        """Hand a layer to the dense backend -- but never a DSA layer mid-sparse.

        The model's non-sparse MQA layers legitimately carry no index tensors; a
        DSA layer that reaches here without them would quietly trade selection for
        the whole context, which is the degradation this port refuses to hide.
        """
        if self.is_fp8_kv:
            raise NotImplementedError(
                f"Mistral 5 layer {layer.layer_id} reached the wrapped dense backend "
                f"on an E4M3 KV cache ({mode} step): its kernels take at most one "
                "descale for a whole tensor and would read these rows against an "
                "exponent they never saw. Every full-attention layer of this model "
                "has an indexer; check that the model's "
                f"{mode} passes dsa_index_* for this layer."
            )
        if layer.layer_id in self.full_layer_to_idx and self.is_sparse:
            raise ValueError(
                f"Mistral 5 DSA layer {layer.layer_id} got no index tensors on a "
                f"sparse {mode} step (context beyond index_topk={self.index_topk}); "
                "attending it densely would read the whole context. Check that the "
                f"model's {mode} passes the indexer's dsa_index_* for every sparse "
                "layer."
            )
        if self._dense_prep_skipped:
            raise NotImplementedError(
                f"Mistral 5 layer {layer.layer_id} handed a target-verify step to "
                "the wrapped dense backend, whose prefill plan this backend skips "
                "on this launch (see _dense_verify_prep_is_dead): the dense forward "
                "would attend off the plan the previous step left in the wrappers. "
                "Check that every full-attention layer carries an indexer and "
                f"passes the model's dsa_index_* -- layer {layer.layer_id} did not."
            )
        forward = (
            self._dense_backend.forward_extend
            if mode == "extend"
            else self._dense_backend.forward_decode
        )
        return forward(q, k, v, layer, forward_batch, save_kv_cache)

    def _store_kv(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        self._kv_pool.set_kv_buffer(layer, forward_batch.out_cache_loc, k, v)

    # ----------------------------------------------------------------- selection

    def _select_slots(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        index_q_fp8: torch.Tensor,
        index_weights: torch.Tensor,
        rows: _Mistral5DsaRows,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score the paged index cache and return ``(slots, valid_counts)``.

        Grouped by request, then chunked over query rows, so the dequantized gather and
        the FP32 score matrix stay bounded and a request never scores another request's
        keys. On an eager EXTEND step each group gathers and scores up to its own
        page-rounded sequence length (the host bound this step plan already trusts)
        instead of the batch's, so a batch mixing a short prompt with a long
        continuation does not price the long one's context for every request. The
        selection itself always runs at the baseline width: columns past a group's
        bound are causally masked for that group's rows whatever they hold, so the
        narrowed scores are right-padded with -inf to the width full scoring would
        have ranked at. The selector, ``torch.topk``'s physical resolution of exact
        ties at the top-k boundary, and the position-to-slot mapping are then
        identical to full-width scoring, not merely equivalent; the work that
        shrinks is the dequantized gather and the score GEMM.
        Captured extend, eager decode and steps without a host mirror retain
        the conservative width. Narrowing uses only host metadata.

        Captured decode and captured uniform verify read each request's live
        keys through paged selection. Ranking still spans the captured width
        and resolves physical slots through the live request table.

        On an *eager* EXTEND step of the launch the fused pass is priced for (see
        ``_fused_extend_scores``) the dot product is the same shared-key FP32 call
        and everything after it is one Triton pass: the ReLU of the dots, the head
        weights, the reduction over heads, the keys' own scales, the ``-inf``
        padding past the group's bound and the causal mask all land in the score
        matrix itself, which the ranking then reads as it is
        (``causal_topk_from_causal_scores``) -- same width, same FP32 values, same
        tie resolution, no copy of any of them. Any other step keeps the torch
        scoring below, unchanged: a decode, a verify, a MIXED or SPLIT_PREFILL batch
        that reports ``is_extend()``, a mode DP attention rewrote, a step a graph,
        a warmup or a trace is running, a batch scored on another device, and every
        launch whose checkpoint stamp, indexer, top-k, rank count or card is not the
        one this pass is written for. The pass itself also declines a dot layout it
        does not match exactly (see ``index_scores_from_dots``), and a chunk whose
        dots it declines takes the torch control below.
        """
        if forward_batch.forward_mode.is_target_verify():
            if self._verify_b12x_w4:
                slots, valid = self._select_slots_b12x_w4(
                    self._b12x,
                    layer,
                    forward_batch,
                    index_q_fp8,
                    index_weights,
                    rows,
                    width,
                )
                if not self._verify_w4_logged:
                    logger.info(
                        "Mistral 5 DSA target-verify W%d: bundled b12x grouped "
                        "selection succeeded",
                        self._verify_row_width,
                    )
                    self._verify_w4_logged = True
                return slots, valid
            if self._b12x_bundled or self._b12x is not None:
                raise NotImplementedError(
                    "Mistral 5 DSA target-verify selection has no eligible "
                    "bundled W4 b12x route or supported native W1..W8 route; "
                    "check the verify plan."
                )
        if self._b12x_take_over(forward_batch):
            return self._select_slots_b12x(
                layer, forward_batch, index_q_fp8, index_weights, rows, width
            )
        if self._paged_decode_step:
            return self._select_slots_paged(
                layer, forward_batch, index_q_fp8, index_weights, rows, width
            )
        packed = self._kv_pool.get_index_k_packed_buffer(layer.layer_id)
        window = self._request_slot_window(forward_batch, width)
        num_rows = index_q_fp8.shape[0]
        out = index_q_fp8.new_empty((num_rows, self.index_topk), dtype=torch.int32)
        valid = torch.zeros(num_rows, dtype=torch.int32, device=index_q_fp8.device)
        rows_per_chunk = score_row_chunk(
            num_rows, width, max(self.index_n_heads, 1), self.index_topk
        )
        # The pass launches work, so an EXTEND that is only the shape a graph, a
        # warmup or a trace is running -- or that DP attention fabricated by
        # rewriting ``forward_mode`` over an idle batch -- does not take it. Every
        # check here is host state, and the CUDA one keeps the torch control on the
        # CPU oracle builds that read this selection directly.
        fused = (
            self._fused_extend_scores
            and forward_batch.forward_mode is ForwardMode.EXTEND
            and getattr(forward_batch, "_original_forward_mode", None) is None
            and index_q_fp8.is_cuda
            and _ordinary_eager_step()
        )
        offset = 0
        for b, group_start, group_end in rows.groups:
            # One gathered window per request, shared by that request's rows: two
            # requests share only the table's width, never each other's slots (which
            # is what the width-page of zeroed padding is for).
            key_slots = window[b]
            rank_width = key_slots.shape[0]
            group_width = rank_width
            # No row of this request has a causal set past the request's own
            # length (extend positions run prefix..prefix+extend-1 and seq_lens is
            # prefix+extend; a verify step's rows read past its committed seq_lens
            # by the width this step writes at, which the mirror does not yet
            # include), so a batch that mixes a short prompt with a long
            # continuation is free to gather and score the short group on the
            # host bound the plan already trusts. Eager EXTEND only: a captured
            # width is baked while replay carries the live lengths, a batch
            # without the host mirror cannot prove the bound, and decode belongs
            # to its own step plan -- all three keep the conservative full width.
            # The bound only narrows the scoring; ranking stays at rank_width
            # below, so physical tie resolution cannot move.
            if (
                forward_batch.forward_mode.is_extend()
                and forward_batch.seq_lens_cpu is not None
                and not (
                    torch.cuda.is_available()
                    and torch.cuda.is_current_stream_capturing()
                )
            ):
                group_width = min(
                    rank_width,
                    score_width(
                        # The verify width this step writes at; 0 for an extend
                        # plan. ``_init_verify_metadata`` priced the batch-wide
                        # bound the same way, this one per request.
                        int(forward_batch.seq_lens_cpu[b]) + self._verify_row_width,
                        MISTRAL5_DSA_INDEX_PAGE,
                    ),
                )
            key_slots = key_slots[:group_width]
            keys, key_scales = gather_index_k(
                packed, key_slots, index_head_dim=self.index_head_dim
            )
            for start in range(group_start, group_end, rows_per_chunk):
                end = min(start + rows_per_chunk, group_end)
                context_lens = rows.context_lens[start:end]
                scores = None
                if fused:
                    # The einsum is the shared-key call ``index_key_scores`` makes
                    # for these operands, down to the FP32 conversion of the
                    # query; the pass below is what it does with the result. The
                    # pass reads the layout that einsum actually returned and
                    # scores it only when it is the contiguous row-major form, key
                    # stride 1, page-multiple width it was written against -- any
                    # other strides mean a different FP32 reduction order, so it
                    # declines and this chunk falls through to the control below.
                    scores = lechonk.index_scores_from_dots(
                        torch.einsum(
                            "rhd,kd->rhk",
                            index_q_fp8[start:end].to(torch.float32),
                            keys,
                        ),
                        index_weights[start:end],
                        key_scales,
                        context_lens,
                        torch.empty(
                            (end - start, rank_width),
                            dtype=torch.float32,
                            device=index_q_fp8.device,
                        ),
                    )
                    if scores is not None:
                        positions = causal_topk_from_causal_scores(
                            scores, self.index_topk
                        )
                if scores is None:
                    scores = index_key_scores(
                        index_q_fp8[start:end],
                        index_weights[start:end],
                        keys,
                        key_scales,
                    )
                    if group_width < rank_width:
                        # Every column past the bound sits outside every row's causal
                        # set (the bound is at least the sequence length), where the
                        # baseline's mask leaves -inf too: right-padding to the width
                        # full scoring ranked at hands ``causal_topk`` the same array
                        # it would have ranked, slot for slot and tie for tie. The
                        # chunk budget priced at the full width above covers this
                        # padded matrix exactly as it covered the unpadded baseline;
                        # only the gather and the score GEMM shrank.
                        scores = F.pad(
                            scores, (0, rank_width - group_width), value=-float("inf")
                        )
                    positions = causal_topk(scores, context_lens, self.index_topk)
                selected = (
                    key_slots.unsqueeze(0)
                    .expand(end - start, -1)
                    .gather(1, positions.clamp(min=0).to(torch.long))
                    .to(torch.int32)
                )
                out[start:end] = torch.where(
                    positions < 0, torch.full_like(selected, -1), selected
                )
                # Causal at the boundary: a row whose sequence is shorter than top-k
                # kept every causal key, so it contributes exactly that many rather
                # than the -1 padding of a longer row's list.
                valid[start:end] = context_lens.clamp(max=self.index_topk).to(
                    torch.int32
                )
            offset = group_end
        if offset != num_rows:
            raise ValueError(
                f"row spans cover {offset} rows but {num_rows} were scored"
            )
        return out, valid

    # ---------------------------------------------------- b12x paged selection

    def _b12x_take_over(self, forward_batch: ForwardBatch) -> bool:
        """Whether the b12x indexer runs this step instead of the stock scoring.

        The one rule the captured graph cannot bend is that *which* selection ran
        is decided outside the graph: a step that reached the paged b12x path
        cannot switch to the gathered FP32 path (or back) at replay. Decode --
        eager or captured -- and eager (non-captured) EXTEND go b12x; a captured
        EXTEND keeps the existing gathered path (the donor's prefill kernel is
        not built for a piecewise-graph segment and the gathered window already
        prices it exactly). On the approved TP2 stable-tie launch this
        deliberately does not opt captured EXTEND into fused prefill; that graph
        path remains unsupported. Target verification is handled before this
        helper:
        only an eligible bundled native plan uses grouped selection; unsupported
        b12x verifies are refused by the planner.
        """
        if self._b12x is None:
            return False
        mode = forward_batch.forward_mode
        if mode.is_target_verify():
            return False
        if mode.is_extend():
            return not (
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            )
        return True

    def _b12x_page_table(
        self,
        table_rows: torch.Tensor,
        width: int,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """The ``[rows, ceil(width / page)]`` physical page map of these request rows.

        Read from the *actual* ``req_to_token`` table at every page's first
        logical position (``slots[:, ::page] // page``), so a noncontiguous
        cached prefix, a retracted request restored onto other pages and a
        permuted batch all map through the rows that are live now, page by page
        -- no continuity is assumed across pages, only the within-page run the
        KV allocator's own page granularity guarantees (``--page-size`` is a
        multiple of the index page, checked in ``__init__``).

        A row keeps ``ceil(length / page)`` pages: the final page of a sequence
        that does not end on a page boundary is live and must survive, which is
        why the bound is a ceiling and not a floor -- a request table whose width
        is itself not a page multiple (``context_len`` rounded up by the runner)
        would otherwise lose its last partial page precisely when the sequence is
        long enough for that page to matter. Entries past the bound -- a short
        row's tail, the stale slots a retracted request left behind in the row --
        are zeroed to the reserved padding page, so the indexer can never read a
        page this step does not own. The bound is read from ``lengths`` on the
        device (never a host scalar), so the same code runs eagerly, in a capture
        and at replay, and the caller can pass one row per request (decode) or one
        row per group with the group's longest causal length (prefill, whose
        ``[1,N]`` the interface expands stride-zero).
        """
        width = min(int(width), self.req_to_token.shape[1])
        first = self.req_to_token[
            table_rows.to(torch.long), :width:MISTRAL5_DSA_INDEX_PAGE
        ]
        page_table = (first // MISTRAL5_DSA_INDEX_PAGE).to(torch.int32)
        pages = torch.arange(page_table.shape[1], device=first.device)[None, :]
        live_pages = (
            (lengths.to(torch.int64) + MISTRAL5_DSA_INDEX_PAGE - 1)
            .div(MISTRAL5_DSA_INDEX_PAGE, rounding_mode="floor")
            .reshape(-1, 1)
        )
        return torch.where(pages < live_pages, page_table, torch.zeros_like(page_table))

    def _select_slots_b12x_w4(
        self,
        indexer,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        index_q_fp8: torch.Tensor,
        index_weights: torch.Tensor,
        rows: _Mistral5DsaRows,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select W consecutive query rows per request in one grouped call.

        ``rows.requests`` is a compact request id, whereas the page table and
        the final slot gather use the live pool rows in ``req_pool_indices``.
        The page bound is the maximum of each W-row group's device lengths;
        the indexer still receives every row's own causal length. No full-width
        score matrix or per-query page table is needed.

        The caller owns padding and bounds: padded rows must have length zero,
        and lengths must not exceed the clamped scoring width. In particular,
        position zero is a real first token, not a padding sentinel.
        """
        num_rows = index_q_fp8.shape[0]
        if num_rows == 0:
            return (
                index_q_fp8.new_empty((0, self.index_topk), dtype=torch.int32),
                torch.zeros(0, dtype=torch.int32, device=index_q_fp8.device),
            )
        draft_token_num = rows.spans[0] if rows.spans else 0
        if not 1 <= draft_token_num <= 8 or num_rows % draft_token_num:
            raise ValueError(
                f"grouped b12x selection needs a uniform W1..W8 row width; "
                f"got {num_rows} rows and spans={rows.spans}"
            )
        num_requests = num_rows // draft_token_num
        if (
            len(rows.spans) != num_requests
            or any(span != draft_token_num for span in rows.spans)
            or rows.requests.ndim != 1
            or rows.context_lens.ndim != 1
            or forward_batch.req_pool_indices.ndim != 1
            or rows.requests.shape[0] < num_rows
            or rows.context_lens.shape[0] < num_rows
            or forward_batch.req_pool_indices.shape[0] < num_requests
        ):
            raise ValueError(
                f"W{draft_token_num} b12x selection needs "
                f"[{draft_token_num}]*B rows and matching live row "
                f"metadata; got {num_rows} query rows, spans={rows.spans}, "
                f"requests={tuple(rows.requests.shape)}, "
                f"lengths={tuple(rows.context_lens.shape)}, "
                f"pool_rows={forward_batch.req_pool_indices.shape[0]}"
            )
        lengths = rows.context_lens
        request_ids = rows.requests
        if lengths.shape[0] != num_rows:
            lengths = lengths[:num_rows]
        if request_ids.shape[0] != num_rows:
            request_ids = request_ids[:num_rows]
        lengths = lengths.to(torch.int32).contiguous()
        request_ids = request_ids.to(torch.int32).contiguous()
        table_rows = forward_batch.req_pool_indices[:num_requests]
        page_lengths = lengths.reshape(num_requests, draft_token_num).max(dim=1).values
        width = min(width, self._paged_score_width())
        page_table = self._b12x_page_table(table_rows, width, page_lengths).contiguous()
        packed = self._kv_pool.get_index_k_packed_buffer(layer.layer_id)
        stable = (
            {"stable_ties": True} if getattr(self, "_b12x_stable_ties", False) else {}
        )
        positions = indexer.select(
            q_fp8=index_q_fp8.contiguous(),
            weights=index_weights.contiguous(),
            packed=packed,
            page_table=page_table,
            lengths=lengths,
            mode="grouped",
            request_ids=request_ids,
            **stable,
        )
        # Out-of-range ids are padding for the donor and produce -1 positions;
        # clamp only the lookup so those rows cannot index past the pool slice.
        query_rows = table_rows[
            request_ids.to(torch.long).clamp(min=0, max=num_requests - 1)
        ]
        slots = lechonk.live_slots_for_positions(
            self.req_to_token, query_rows, positions
        )
        valid = lengths.clamp(max=self.index_topk).to(torch.int32)
        return slots, valid

    def _select_slots_b12x(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        index_q_fp8: torch.Tensor,
        index_weights: torch.Tensor,
        rows: _Mistral5DsaRows,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select the step's top-k through the b12x index, then map it to slots.

        The indexer is handed a physical page map and the live causal lengths and
        returns logical token positions -- the same causal, -1-padded, valid-
        first list the stock ``causal_topk`` produces -- so the position-to-slot
        mapping, the per-row valid counts and the attention stage downstream are
        the existing ones. Nothing about the selection is approximated: keys come
        from the real packed cache (``get_index_k_packed_buffer``, no relayout),
        the causal bound is read per row and never widened, and every width here
        is the page-rounded live length of the row (or the clamped captured table),
        not the model context. The page map and the lengths are read from the
        runner's own ``req_to_token`` / ``seq_lens`` buffers, so a replay scores
        the live request mapping rather than the dummy the capture saw. A group's
        rows share one page table (one request, stride-zero across its rows), and
        a decode step carries one row per request. ``index_topk`` short rows keep
        every causal token; a wider row keeps the indexer's top-k of its own
        causal set -- no full query x context window is materialized here.
        """
        num_rows = index_q_fp8.shape[0]
        if num_rows == 0:
            return (
                index_q_fp8.new_empty((0, self.index_topk), dtype=torch.int32),
                torch.zeros(0, dtype=torch.int32, device=index_q_fp8.device),
            )
        packed = self._kv_pool.get_index_k_packed_buffer(layer.layer_id)
        q_fp8 = index_q_fp8.contiguous()
        weights = index_weights.contiguous()
        stable = (
            {"stable_ties": True} if getattr(self, "_b12x_stable_ties", False) else {}
        )
        if not forward_batch.forward_mode.is_extend():
            if (
                not rows.batch_order
                or rows.requests.shape[0] != num_rows
                or forward_batch.req_pool_indices.shape[0] < num_rows
            ):
                raise NotImplementedError(
                    "the b12x decode selection addresses the request-row buffer by "
                    f"row position; this plan has {len(rows.spans)} requests for "
                    f"{num_rows} queries, batch_order={rows.batch_order}, and the "
                    f"batch carries {forward_batch.req_pool_indices.shape[0]} rows"
                )
            table_rows = forward_batch.req_pool_indices[:num_rows]
            lengths = rows.context_lens[:num_rows].to(torch.int32)
            # Clamp like the existing paged path: a captured decode's width is the
            # whole table, but no step reaches past the cache or the table, and the
            # same host-derived width is used at warmup and at capture.
            width = min(width, self._paged_score_width())
            page_table = self._b12x_page_table(table_rows, width, lengths)
            decode = {"mode": "decode"}
            if stable:
                # Batch order makes these compact, unique request-row ids; the
                # page table has one row per id, so no physical slot order is read.
                decode = {
                    "mode": "grouped",
                    "request_ids": rows.requests[:num_rows]
                    .to(torch.int32)
                    .contiguous(),
                    "stable_ties": True,
                }
            positions = self._b12x.select(
                q_fp8=q_fp8,
                weights=weights,
                packed=packed,
                page_table=page_table,
                lengths=lengths,
                **decode,
            )
            return (
                slots_from_positions(page_table, positions),
                lengths.clamp(max=self.index_topk).to(torch.int32),
            )
        # Request-grouped prefill: one [1,N] page table per request, its rows
        # sharing that stride-zero row (the interface's expansion), one call
        # per request; the indexer bounds each row by its own causal length.
        out = index_q_fp8.new_empty((num_rows, self.index_topk), dtype=torch.int32)
        valid = torch.zeros(num_rows, dtype=torch.int32, device=index_q_fp8.device)
        req_rows = forward_batch.req_pool_indices
        # Eager host-bound narrowing (see ``_select_slots``): price a group at its
        # own page-rounded length, not the batch's. A captured width or a batch
        # without the host mirror keeps the conservative bound; either way the
        # live page bound is taken from the lengths on the device, so no group
        # costs a host scalar read per layer.
        host_bound = forward_batch.seq_lens_cpu is not None and not (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        # Only ordinary, unmodified EXTEND opts in. MIXED, SPLIT_PREFILL and
        # rewritten modes keep logical selection; the explicit result flag
        # distinguishes physical slots from the two-level fallback.
        prefer_physical = (
            self._b12x_bundled
            and forward_batch.forward_mode is ForwardMode.EXTEND
            and getattr(forward_batch, "_original_forward_mode", None) is None
            and _ordinary_eager_step()
        )
        offset = 0
        for b, group_start, group_end in rows.groups:
            lengths = rows.context_lens[group_start:group_end]
            if group_end == group_start:  # a request with no rows this step
                offset = group_end
                continue
            group_width = width
            if host_bound:
                group_width = min(
                    group_width,
                    score_width(
                        int(forward_batch.seq_lens_cpu[b]), MISTRAL5_DSA_INDEX_PAGE
                    ),
                )
            # One row per request, bounded on-device by the group's longest causal
            # row (= the request's own length): the partial final page survives and
            # every page past the sequence goes to the reserved page. Read through
            # ``req_to_token`` directly, so no [batch, width] slot window is
            # materialized to address a page map that is 64x smaller.
            page_table = self._b12x_page_table(
                req_rows[b : b + 1],
                group_width,
                lengths.max(dim=0, keepdim=True).values,
            ).contiguous()
            lengths = lengths.to(torch.int32)
            if prefer_physical:
                positions, physical = self._b12x.select(
                    q_fp8=q_fp8[group_start:group_end].contiguous(),
                    weights=weights[group_start:group_end].contiguous(),
                    packed=packed,
                    page_table=page_table,
                    lengths=lengths,
                    mode="prefill",
                    prefer_physical_slots=True,
                    **stable,
                )
            else:
                positions = self._b12x.select(
                    q_fp8=q_fp8[group_start:group_end].contiguous(),
                    weights=weights[group_start:group_end].contiguous(),
                    packed=packed,
                    page_table=page_table,
                    lengths=lengths,
                    mode="prefill",
                    **stable,
                )
                physical = False
            if physical:
                out[group_start:group_end] = positions
            else:
                out[group_start:group_end] = slots_from_positions(
                    page_table.expand(group_end - group_start, -1), positions
                )
            valid[group_start:group_end] = lengths.clamp(max=self.index_topk)
            offset = group_end
        if offset != num_rows:
            raise ValueError(
                f"row spans cover {offset} rows but {num_rows} were scored"
            )
        return out, valid

    def _verify_table_rows(
        self, forward_batch: ForwardBatch, rows: _Mistral5DsaRows, num_rows: int
    ) -> torch.Tensor:
        """The request-row buffer entry behind each query row of a verify step.

        ``rows.requests`` here is the backend's persistent ``i // draft_token_num``
        map for the bucket (``_verify_request_map``): its values are the shape, its
        storage outlives every graph captured against it, so gathering the
        runner's live ``req_pool_indices`` through it is sound at replay and maps
        non-contiguous, radix-reused rows through the table as it stands now.
        """
        if rows.requests.shape[0] != num_rows:
            raise NotImplementedError(
                "the captured uniform-verify selection addresses the request-row "
                f"buffer through its persistent row map; this plan maps "
                f"{rows.requests.shape[0]} rows for {num_rows} queries."
            )
        return forward_batch.req_pool_indices[rows.requests.to(torch.long)]

    def _select_slots_paged(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        index_q_fp8: torch.Tensor,
        index_weights: torch.Tensor,
        rows: _Mistral5DsaRows,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score the live keys of every row of a captured decode or uniform
        verify step.

        The grouped path is correct here and costs the table: it gathers
        ``[batch, width]`` slots and dequantizes every key behind them, per DSA
        layer, for rows that may each hold one token. This goes through the
        paged kernel in ``mistral5_lechonk_index``, which takes the request rows
        and the causal lengths out of the step's own buffers (so a replay sees
        what replay wrote, not what capture saw), reads each row's keys as the FP8
        bytes the cache holds, and stops at that row's live length. One FP32 score
        per live token is written; no key is materialized.

        From the scores on it is the grouped path's own selection: ``causal_topk``
        ranks the causal set, so the surviving keys, the ``-1`` padding, the valid
        counts and the physical slot mapping follow the rule the eager step uses --
        the same algorithm on the same FP32 values, with the FP32 dot summed in the
        kernel's order instead of ``torch.einsum``'s. That difference is why the
        crafted fixtures (scores exact in FP32 in any order) are compared bit for
        bit while realistic near-boundary scores are only claimed to be inside the
        measured drift: a swap of two keys whose scores sit within the drift of
        each other at the k-th boundary is possible here, as it already is between
        one ``torch.topk`` call and another. The device case that draws the line is
        ``test_realistic_signed_inputs_stay_inside_the_measured_drift`` in
        ``test_mistral5_dsa_paged_index_unit.py``.

        What is *not* bounded this way is that ranking: it reads one FP32 score
        per column of the captured width, because ``torch.topk`` takes a static
        width rather than a per-row device length. On a decode plan the causal
        mask it applies is still the full-width copy -- the ``arange``/``where``/
        ``gather`` temporaries the grouped path pays are paid there too, and the
        width still costs 4 bytes per token of the clamped table per row in the
        scratch and in the mask, instead of the 132 a gathered key costs. On a
        captured uniform-verify plan of the measured Nano native launch (see
        ``_dense_verify_prep_is_dead``) the copy is gone: the reset below puts
        the mask in the scratch once per replay, the step's rankings run on the
        scratch itself (``causal_topk_from_causal_scores`` -- the same
        ``torch.topk`` call on a numerically identical array, tie resolution
        included), and no ranking allocates a second matrix. Every other
        captured step, this launch's decode plans included, still ranks the
        masked copy. The length-bounded alternative is the
        selection the QSA decode path already uses (``qsa_fast_topk`` /
        ``fast_topk_v2``: device ``lengths`` and ``row_starts``, ``topk`` in
        ``(512, 2048)``), whose within-row order is unspecified and whose tie
        rule is its own; switching to it would change the ranking, so it is not
        done here.
        """
        num_rows = index_q_fp8.shape[0]
        if num_rows == 0:
            return (
                index_q_fp8.new_empty((0, self.index_topk), dtype=torch.int32),
                torch.zeros(0, dtype=torch.int32, device=index_q_fp8.device),
            )
        packed = self._kv_pool.get_index_k_packed_buffer(layer.layer_id)
        width = min(width, self._paged_score_width())
        if rows.batch_order:
            if (
                rows.requests.shape[0] != num_rows
                or forward_batch.req_pool_indices.shape[0] < num_rows
            ):
                raise NotImplementedError(
                    "the captured decode index selection addresses the request-row "
                    f"buffer by row position; this plan has {len(rows.spans)} requests "
                    f"for {num_rows} queries, batch_order={rows.batch_order}, and the "
                    f"batch carries {forward_batch.req_pool_indices.shape[0]} rows"
                )
            # The runner's own request-row buffer, sliced -- not ``rows.requests``,
            # the plan's device temporary. ``_init_dsa_metadata`` builds that
            # arange outside the capture and every replan replaces it, so
            # recording a read through it leaves the replay indexing storage the
            # allocator is free to hand to someone else, exactly the trap the
            # causal lengths avoid by aliasing ``seq_lens``. A decode plan is one
            # row per request in batch order (the check above), so the buffer's
            # own order is the row mapping, and a slice is a view of storage the
            # runner keeps alive: no copy, no second lifetime.
            table_rows = forward_batch.req_pool_indices[:num_rows]
        elif self._verify_plan and rows.requests.shape[0] == num_rows:
            # A uniform-verify plan: query row i belongs to request
            # ``i // draft_token_num`` through the backend's own persistent
            # per-bucket map -- see ``_verify_table_rows``.
            table_rows = self._verify_table_rows(forward_batch, rows, num_rows)
        else:
            raise NotImplementedError(
                "the captured step's index selection addresses the request-row "
                f"buffer by row position; this plan has {len(rows.spans)} requests "
                f"for {num_rows} queries, batch_order={rows.batch_order}: only a "
                "decode plan or a uniform-verify plan owns a row map here."
            )
        scores = self._index_score_scratch(num_rows, width)
        # One selection-local predicate gates BOTH changes, so no step can rank
        # an unreset scratch: the measured Nano native W4 TP1 SM120 launch
        # (``_dense_verify_prep_is_dead``, read-only -- it already carries the
        # exact-type FlashInfer child, bundled MTP draft, SM120, TP1 with no
        # replicas and a full-attention indexer on every layer -- plus the
        # published draft-revision pin matching the target's own, which the
        # path-only bundled fact cannot see), a uniform verify plan, and this
        # paged path's fixed W4 row width. Any other captured uniform verify
        # -- a Flash launch, a draft that is not the bundled native block, a
        # same-path draft pinned to another revision, W3 -- and every decode
        # plan keep the masking reference below, byte for byte.
        causal_scratch = (
            self._dense_verify_prep_is_dead
            and self._verify_plan
            and self._verify_row_width == 4
            and _draft_revision_pin_matches()
        )
        # The causal bound as data, not as a per-layer mask: reset the
        # whole score slice to -inf ONCE per replay, in the first DSA
        # layer's selection, before that layer's first scoring write. The
        # reset is sound as a bound because every layer of this step's
        # plan rewrites every live position of every row through this
        # same ``[num_rows, width]`` view of the same persistent block
        # (the kernel's store covers every column below the live length
        # it re-reads, empty keys included, and writes nothing above
        # it), and sound as a *replayable* bound because the fill is
        # recorded with the step it bounds: the captured kernels replay
        # it against the captured address before every ranking, at any
        # request count the graph was captured at, however the replayed
        # lengths shrink, however the rows re-map, however the batches
        # mix, and a zero- or partial-page row ranks its whole -inf row
        # to the same all-``-1`` list the mask produces. Per layer, the
        # full-width ``masked_fill`` copy (96 MiB per 24-row matrix at
        # 1M width), the ``arange`` and the bool mask go; one full-width
        # write per replay stays.
        if causal_scratch and layer.layer_id == self._first_dsa_layer:
            scores.fill_(-float("inf"))
        lechonk.paged_index_key_scores(
            packed,
            self.req_to_token,
            table_rows,
            rows.context_lens,
            index_q_fp8,
            index_weights,
            index_head_dim=self.index_head_dim,
            out=scores,
        )
        positions = (
            causal_topk_from_causal_scores(scores, self.index_topk)
            if causal_scratch
            else causal_topk(scores, rows.context_lens, self.index_topk)
        )
        slots = lechonk.live_slots_for_positions(
            self.req_to_token, table_rows, positions
        )
        # Causal at the boundary, exactly as the grouped path computes it: a row
        # shorter than top-k kept every causal key, so it contributes that many
        # rather than the -1 padding of a longer row's list.
        valid = rows.context_lens[:num_rows].clamp(max=self.index_topk).to(torch.int32)
        return slots, valid

    def _sparse_attention(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        index_q_fp8: torch.Tensor,
        index_weights: torch.Tensor,
        rows: _Mistral5DsaRows,
        width: int,
    ) -> torch.Tensor:
        num_heads, head_dim = layer.tp_q_head_num, layer.head_dim
        num_rows = q.shape[0]
        if num_rows == 0:
            return q.new_empty((0, num_heads * head_dim))
        slots, valid_lens = self._select_slots(
            layer, forward_batch, index_q_fp8, index_weights, rows, width
        )
        verify_width = getattr(self, "_verify_row_width", 0)
        if (
            getattr(self, "_verify_b12x_w4", False)
            and forward_batch.forward_mode.is_target_verify()
            and 2 <= verify_width <= 8
            and len(rows.spans) > 0
            and all(span == verify_width for span in rows.spans)
            and sum(rows.spans) == num_rows
            and self.is_fp8_kv
            and num_heads == 16
            and head_dim == 256
        ):
            num_splits = {
                2: 64,
                3: 60,
                4: 32,
                5: 37,
                6: 31,
                7: 26,
                8: 22,
                9: 37,
                10: 37,
                12: 15,
                14: 26,
                15: 24,
                16: 23,
            }.get(num_rows)
            if num_splits is not None:
                # Split-KV changes softmax reduction order; deterministic mode
                # retains the direct reader with the selected slots and lengths.
                if get_exec().deterministic.enable_deterministic_inference:
                    return self._attend(q, layer, slots, valid_lens)
                # Measured split counts by physical query count; no entry means
                # the direct reader.
                from sglang.kernels.ops.attention.mistral5_w4_splitkv import (
                    sparse_mqa_attention_fp8_w4,
                )

                k_cache, v_cache = self._kv_pool.get_kv_buffer(layer.layer_id)
                out = sparse_mqa_attention_fp8_w4(
                    q.reshape(num_rows, num_heads, head_dim),
                    k_cache,
                    v_cache,
                    self._kv_pool.get_kv_scale_rows(layer.layer_id),
                    slots,
                    sm_scale=layer.scaling,
                    kv_lens=valid_lens,
                    page_size=self._kv_pool.page_size,
                    num_splits=num_splits,
                )
                return out.reshape(num_rows, num_heads * head_dim)
        return self._attend(q, layer, slots, valid_lens)

    def _attend(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        slots: torch.Tensor,
        kv_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Softmax ``q`` over ``slots`` of the attention cache (``[rows, heads*dim]``).

        Decode, prefill and target verification all supply physical slots and
        per-row live counts. For E4M3, the device and layout determine whether
        the reader can apply each slot's block scales in the attention tile.
        Unsupported layouts use the bounded BF16 workspace. The BF16 cache
        continues to use the sparse MQA helper directly.
        """
        num_rows, num_heads, head_dim = q.shape[0], layer.tp_q_head_num, layer.head_dim
        if num_rows == 0:
            return q.new_empty((0, num_heads * head_dim))
        k_cache, v_cache = self._kv_pool.get_kv_buffer(layer.layer_id)
        rows = q.reshape(num_rows, num_heads, head_dim)
        if self.is_fp8_kv:
            out = fp8_prefill.sparse_mqa_attention_fp8_extend(
                rows,
                k_cache,
                v_cache,
                self._kv_pool.get_kv_scale_rows(layer.layer_id),
                slots,
                sm_scale=layer.scaling,
                kv_lens=kv_lens,
                page_size=self._kv_pool.page_size,
            )
        else:
            out = dsa_kernels.sparse_mqa_attention(
                rows,
                k_cache,
                v_cache,
                slots,
                sm_scale=layer.scaling,
                kv_lens=kv_lens,
            )
        return out.reshape(num_rows, num_heads * head_dim)

    def _dense_prefix_attention(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        rows: _Mistral5DsaRows,
        width: int,
    ) -> torch.Tensor:
        """The at-or-below-top-k prefix off the E4M3 cache: every causal key.

        At or below the threshold top-k keeps every causal key, so this is the dense
        attention the wrapped backend would have run -- over the same request window,
        with each row's own causal length as its valid count, and the columns past it
        masked to -1 (there the table holds the previous request's slot ids, not
        sentinels, and the attention stage's read rounds up to a whole tile).
        """
        window = self._request_slot_window(forward_batch, width)
        k_cache = self._kv_pool.get_kv_buffer(layer.layer_id)[0]
        slots = mistral5_fp8_kv.causal_window_slots(
            window[rows.requests.long()],
            rows.context_lens,
            page_size=self._kv_pool.page_size,
            num_slots=k_cache.shape[0],
        )
        return self._attend(q, layer, slots, rows.context_lens)

    # ----------------------------------------------------------------- forwards

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        dsa_index_q_fp8: Optional[torch.Tensor] = None,
        dsa_index_weights: Optional[torch.Tensor] = None,
        dsa_index_k_fp8: Optional[torch.Tensor] = None,
        dsa_index_k_scale: Optional[torch.Tensor] = None,
        dsa_index_k_raw: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if dsa_index_q_fp8 is None:
            return self._dense_fallback(
                layer, forward_batch, q, k, v, "decode", save_kv_cache
            )
        (
            dsa_index_q_fp8,
            dsa_index_weights,
            dsa_index_k_fp8,
            dsa_index_k_scale,
        ) = _slice_dsa_inputs(
            q.shape[0],
            dsa_index_q_fp8,
            dsa_index_weights,
            dsa_index_k_fp8,
            dsa_index_k_scale,
        )
        if save_kv_cache:
            self._store_kv(layer, forward_batch, k, v)
            self._store_index_k(
                layer,
                forward_batch.out_cache_loc,
                dsa_index_k_fp8,
                dsa_index_k_scale,
                index_k_raw=dsa_index_k_raw,
            )
        # Decode always selects, from the plan this step already made. Selection is
        # not conditional on the length -- that choice is read from GPU state, so a
        # length-dependent branch would not survive graph replay -- but at or below
        # the threshold it keeps every causal key, which is the set the dense kernel
        # would have read.
        return self._sparse_attention(
            q,
            layer,
            forward_batch,
            dsa_index_q_fp8,
            dsa_index_weights,
            self.rows,
            self.score_width_step,
        )

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        dsa_index_q_fp8: Optional[torch.Tensor] = None,
        dsa_index_weights: Optional[torch.Tensor] = None,
        dsa_index_k_fp8: Optional[torch.Tensor] = None,
        dsa_index_k_scale: Optional[torch.Tensor] = None,
        dsa_index_k_raw: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        _reject_irregular_verify(forward_batch)
        if dsa_index_q_fp8 is None:
            return self._dense_fallback(
                layer, forward_batch, q, k, v, "extend", save_kv_cache
            )
        (
            dsa_index_q_fp8,
            dsa_index_weights,
            dsa_index_k_fp8,
            dsa_index_k_scale,
        ) = _slice_dsa_inputs(
            q.shape[0],
            dsa_index_q_fp8,
            dsa_index_weights,
            dsa_index_k_fp8,
            dsa_index_k_scale,
        )
        if forward_batch.forward_mode.is_target_verify():
            # A uniform MTP chain verifies through this module's own sparse
            # stage -- never through the wrapped dense backend's prefill, which
            # has no idea which top-k of the causal set the model attends. The
            # K/V, index keys and block scales of every location spec V2 mapped
            # for this step land in the caches *before* the selection scores
            # them, so the later rows of a request see the earlier rows of the
            # same chain (the row plan, the graph rules and the refusals are in
            # ``_init_verify_metadata``).
            if save_kv_cache:
                if (
                    self._verify_fused_w4_store
                    and layer.layer_id in self.full_layer_to_idx
                    and dsa_index_k_raw is None
                    and dsa_index_k_fp8 is not None
                    and dsa_index_k_scale is not None
                    and k.is_cuda
                    and v.is_cuda
                    and k.dtype is torch.bfloat16
                    and v.dtype is torch.bfloat16
                ):
                    # One launch writes K/V, their four exponent bytes, and the
                    # already quantized index K/scale before any layer scores.
                    self._kv_pool.set_fused_w4_buffer(
                        layer,
                        forward_batch.out_cache_loc,
                        k,
                        v,
                        dsa_index_k_fp8,
                        dsa_index_k_scale,
                    )
                else:
                    self._store_kv(layer, forward_batch, k, v)
                    self._store_index_k(
                        layer,
                        forward_batch.out_cache_loc,
                        dsa_index_k_fp8,
                        dsa_index_k_scale,
                        index_k_raw=dsa_index_k_raw,
                    )
            return self._sparse_attention(
                q,
                layer,
                forward_batch,
                dsa_index_q_fp8,
                dsa_index_weights,
                self.rows,
                self.score_width_step,
            )
        if not self.is_sparse:
            # Exact, not a substitute: at or below the threshold every causal key
            # survives top-k, so the dense kernel's answer is DSA's answer. The index
            # cache is still maintained here, because a request that grows past the
            # threshold later must not have to re-score tokens already written.
            if save_kv_cache:
                self._store_index_k(
                    layer,
                    forward_batch.out_cache_loc,
                    dsa_index_k_fp8,
                    dsa_index_k_scale,
                    index_k_raw=dsa_index_k_raw,
                )
            if not self.is_fp8_kv:
                return self._dense_backend.forward_extend(
                    q, k, v, layer, forward_batch, save_kv_cache
                )
            # Same keys, read with their scales. The dense backend would have written
            # the cache correctly through the pool, but it cannot read it back, so the
            # write and the attention both stay here -- and stay exactly once.
            if save_kv_cache:
                self._store_kv(layer, forward_batch, k, v)
            return self._dense_prefix_attention(
                q, layer, forward_batch, self.rows, self.score_width_step
            )
        if save_kv_cache:
            self._store_kv(layer, forward_batch, k, v)
            self._store_index_k(
                layer,
                forward_batch.out_cache_loc,
                dsa_index_k_fp8,
                dsa_index_k_scale,
                index_k_raw=dsa_index_k_raw,
            )
        return self._sparse_attention(
            q,
            layer,
            forward_batch,
            dsa_index_q_fp8,
            dsa_index_weights,
            self.rows,
            self.score_width_step,
        )


class _Mistral5DsaRows:
    """Per-query-row request index (into forward_batch) and causal KV length.

    ``spans`` is how many rows each request contributes, held on the host: a request's
    rows are contiguous in both modes (extend flattens Q with ``repeat_interleave``,
    decode is one row per request), so the scoring loop gathers one key window per
    *request* rather than one per row, and reading the spans costs no device sync that
    a captured graph would trip over.

    ``batch_order`` says what the decode plan knows and the extend plan does not:
    that query row ``i`` belongs to request ``i`` of the batch. The captured-decode
    index selection needs that to address the runner's request-row buffer directly,
    because ``requests`` is a device temporary the plan builds outside the capture
    and every replan replaces -- recording a read of it would leave the replay
    indexing storage the allocator is free to hand to someone else.

    The uniform-verify plan is neither: its ``requests`` is the backend's own
    persistent ``i // draft_token_num`` map and its ``context_lens`` the
    backend's persistent ``positions + 1`` buffer, both read through the graph a
    captured verify step records and refreshed out of the graph at every plan
    (see ``_init_verify_metadata``).
    """

    __slots__ = ("requests", "context_lens", "spans", "batch_order")

    def __init__(
        self,
        requests: torch.Tensor,
        context_lens: torch.Tensor,
        spans: List[int],
        batch_order: bool = False,
    ):
        self.requests = requests
        self.context_lens = context_lens
        self.spans = [int(n) for n in spans]
        self.batch_order = bool(batch_order)

    @property
    def groups(self) -> List[tuple]:
        """``[(request batch index, row start, row end)]``, in batch order."""
        out, offset = [], 0
        for b, count in enumerate(self.spans):
            out.append((b, offset, offset + count))
            offset += count
        return out


def _slice_dsa_inputs(
    num_rows: int,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
):
    """Trim padded indexer tensors to the real query rows.

    A piecewise-graph segment narrows q to the live token count and passes the
    indexer tensors through ``aux_tensors``, which pads them to the bucket; the
    backend must not score rows that are not in ``q``.
    """
    if q_fp8.shape[0] > num_rows:
        q_fp8 = q_fp8[:num_rows]
        weights = weights[:num_rows]
    if k_fp8 is not None and k_fp8.shape[0] > num_rows:
        k_fp8 = k_fp8[:num_rows]
    if k_scale is not None and k_scale.shape[0] > num_rows:
        k_scale = k_scale[:num_rows]
    return q_fp8, weights, k_fp8, k_scale
