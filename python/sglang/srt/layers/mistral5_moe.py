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
"""Mistral 5 ("NemoChonk") latent-MoE blocks.

Port of the ``Mistral5MoE`` / ``Mistral5MLP`` modules from sglang PR 59465
(JustinTong0323/sglang@3ea0f99, ``models/mistral5.py``) onto the Penny
Royal 3.3.1 layer interfaces. Class names, constructor kwargs, parameter
paths and the ``forward_routed_local`` / ``finish_routed`` /
``shared_experts`` call protocol match the upstream model file so the
W1-owned ``models/mistral5.py`` can import them unchanged.

Routed experts run as packed OCP MXFP4 in latent space (see
``layers/quantization/mistral5_quant.py``): route at model width with a
sigmoid+bias score-space router, project to the latent width, combine with
a squared-ReLU expert bank under a tanh soft clamp, RMSNorm the TP-reduced
latent sum and project back, plus one dense shared expert.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Optional

import torch
from torch import nn

from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.dp_attention import (
    dp_gather_replicate,
    dp_scatter,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_dp_attention_enabled,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.topk import StandardTopKOutput  # noqa: F401  (D contract)
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    get_moe_runner_backend,
)
from sglang.srt.layers.quantization.mistral5_quant import (
    clamped_relu2_torch,
    nano_shared_actpack_call_ok,
    nano_shared_actpack_scope,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import add_prefix

logger = logging.getLogger(__name__)


_FUSED_MODULES: dict = {}


def _fused_kernels():
    """W1-owned fused kernel module, when present (optional fast path).

    Resolved exactly once per process (a missing module is cached too, so
    token-hot calls never repeat the failed import machinery).
    """
    if "m" not in _FUSED_MODULES:
        try:
            from sglang.srt.layers import mistral5_kernels  # type: ignore[attr-defined]

            _FUSED_MODULES["m"] = mistral5_kernels
        except (ImportError, AttributeError):
            _FUSED_MODULES["m"] = None
    return _FUSED_MODULES["m"]


def clamped_relu2(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    """Soft-clamped squared ReLU: relu(c * tanh(x / c))^2, with tanh in FP32."""
    kernels = _fused_kernels() if x.is_cuda else None
    if kernels is not None and hasattr(kernels, "clamped_relu2"):
        return kernels.clamped_relu2(x, clamp_value)
    return clamped_relu2_torch(x, clamp_value)


def route_score_space(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
    routed_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nano router_bias_space='score': topk(sigmoid(logits) + bias), weighted by
    unbiased sigmoid scores (optional fused routed_scale)."""
    del hidden_states
    kernels = _fused_kernels() if gating_output.is_cuda else None
    if kernels is not None and hasattr(kernels, "fused_sigmoid_bias_topk"):
        return kernels.fused_sigmoid_bias_topk(
            gating_output,
            bias,
            topk=topk,
            routed_scale=routed_scale,
            bias_space="score",
            renormalize=renormalize,
        )
    scores = gating_output.float().sigmoid()
    topk_ids = torch.topk(scores + bias.float(), k=topk, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    if routed_scale != 1.0:
        topk_weights = topk_weights * routed_scale
    return topk_weights, topk_ids.to(torch.int32)


def route_logit_space(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
    routed_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flash router_bias_space='logit': topk(logits + bias), weighted by
    unbiased sigmoid scores (optional fused routed_scale)."""
    del hidden_states
    kernels = _fused_kernels() if gating_output.is_cuda else None
    if kernels is not None and hasattr(kernels, "fused_sigmoid_bias_topk"):
        return kernels.fused_sigmoid_bias_topk(
            gating_output,
            bias,
            topk=topk,
            routed_scale=routed_scale,
            bias_space="logit",
            renormalize=renormalize,
        )
    logits = gating_output.float()
    topk_ids = torch.topk(logits + bias.float(), k=topk, dim=-1, sorted=False)[1]
    topk_weights = logits.gather(1, topk_ids).sigmoid()
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    if routed_scale != 1.0:
        topk_weights = topk_weights * routed_scale
    return topk_weights, topk_ids.to(torch.int32)


def _check_clamped_relu2_backend() -> None:
    backend = get_moe_runner_backend()
    if backend.is_triton():
        return
    raise ValueError(
        "Mistral 5 routed experts run the bundled packed-MXFP4 kernels and "
        "require an explicit --moe-runner-backend triton. Not wired for this "
        "model: deep_gemm and flashinfer_cutedsl (SM100-only GEMMs; the RTX "
        "PRO 6000 is SM120), flashinfer_mxfp4 (its SM120 cutlass path is the "
        "GPT-OSS swiglu shape), marlin (plain square-of-relu epilogue, no "
        "tanh clamp) and triton_kernels (expands the packed bank to BF16 at "
        "load)." + f" (got {backend})"
    )


class Mistral5MLP(nn.Module):
    def __init__(
        self,
        config: Any,
        intermediate_size: int,
        quant_config: Optional[Any],
        prefix: str,
        parallel_group: Optional[str] = None,
    ):
        super().__init__()
        self.clamp_value = config.activation_clamp_value
        self.up_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            use_dp_attention_reduce=(
                parallel_group == "attn_tp" and is_dp_attention_enabled()
            ),
            prefix=add_prefix("down_proj", prefix),
        )
        if prefix == "shared_experts" or prefix.endswith(".shared_experts"):
            self.down_proj._mistral5_shared_actpack_target = True

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        return clamped_relu2(x, self.clamp_value)

    def forward(
        self, x: torch.Tensor, *, skip_all_reduce: bool = False
    ) -> torch.Tensor:
        x, _ = self.up_proj(x)
        if self.clamp_value is not None and nano_shared_actpack_call_ok(
            self.down_proj, x
        ):
            with nano_shared_actpack_scope(self.clamp_value):
                x, _ = self.down_proj(x, skip_all_reduce=skip_all_reduce)
        else:
            x, _ = self.down_proj(self._activate(x), skip_all_reduce=skip_all_reduce)
        return x

    def forward_sp(
        self,
        local_x: torch.Tensor,
        *,
        num_tokens: int,
        padded_tokens: int,
        tp_group,
    ) -> torch.Tensor:
        # Sequence-parallel dense MLP (kept for the upstream interface; the
        # collectives module is owned by the wide-residual worker).
        from sglang.srt.layers.mistral5_sp_collectives import (  # noqa: F401
            sp_fused_all_gather_linear,
            sp_fused_linear_reduce_scatter,
        )

        _, x = sp_fused_all_gather_linear(local_x, self.up_proj, num_tokens, tp_group)
        return sp_fused_linear_reduce_scatter(
            self._activate(x), self.down_proj, padded_tokens, tp_group
        )


class Mistral5MoE(nn.Module):
    """Latent MoE: route at model width, run MXFP4 experts in latent space,
    RMSNorm the TP-reduced latent sum, project back, and add shared expert."""

    def __init__(
        self,
        config: Any,
        layer_id: int,
        quant_config: Optional[Any],
        prefix: str,
    ):
        super().__init__()
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        # Upstream folds the tiny-router GEMM in on SM100 only; the Penny
        # Royal 3.3.1 kernels package ships no equivalent SM120 kernel, so
        # these fast-path budgets stay 0 (plain fp32 router GEMM).
        self._tiny_gate_max_tokens = 0
        self._tiny_fc1_max_tokens = 0
        _check_clamped_relu2_backend()
        self.experts = get_moe_impl_class(quant_config)(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            activation="relu2",
            gemm1_clamp_limit=config.activation_clamp_value,
            layer_id=layer_id,
            is_gated=False,
            routing_method_type=RoutingMethodType.DeepSeekV3,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        bias_space = getattr(config, "moe_router_bias_space", "score")
        if bias_space == "score":
            routing_fn = route_score_space
        elif bias_space == "logit":
            routing_fn = route_logit_space
        else:
            raise ValueError(
                f"Unsupported moe_router_bias_space={bias_space!r}; "
                "expected 'score' or 'logit'."
            )
        # Upstream folds routed_scaling_factor into the fused router when the
        # MoE backend skips post-combine scaling; the packed-MXFP4 method
        # applies it once in its combine instead.
        fused_routed_scale = (
            self.routed_scaling_factor
            if self.experts.should_fuse_routed_scaling_factor_in_topk
            else 1.0
        )
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=config.num_experts_per_tok > 1,
            scoring_func="sigmoid",
            custom_routing_function=functools.partial(
                routing_fn,
                bias=self.gate.e_score_correction_bias,
                routed_scale=fused_routed_scale,
            ),
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=False,
        )
        if hasattr(self.topk, "bind_runner_backend"):
            self.topk.bind_runner_backend(
                self.experts.runner_backend,
                routing_method_type=self.experts.routing_method_type,
            )
        # Latent down/up projections are unquantized BF16 on both Nano and Flash.
        self.fc1_latent_proj = ReplicatedLinear(
            config.hidden_size,
            config.moe_latent_size,
            bias=False,
            quant_config=None,
            prefix=add_prefix("fc1_latent_proj", prefix),
        )
        self.fc2_norm = (
            RMSNorm(config.moe_latent_size, eps=config.rms_norm_eps)
            if getattr(config, "expert_latent_rms_norm", True)
            else nn.Identity()
        )
        self.fc2_latent_proj = ReplicatedLinear(
            config.moe_latent_size,
            config.hidden_size,
            bias=False,
            quant_config=None,
            prefix=add_prefix("fc2_latent_proj", prefix),
        )
        self.shared_experts = Mistral5MLP(
            config,
            intermediate_size=config.moe_shared_expert_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("shared_experts", prefix),
            parallel_group="attn_tp",
        )
        self.reduce_routed = get_parallel().tp_size > 1
        self.gather_tokens = get_parallel().attn_dp_size > 1

    def forward(
        self,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        forward_batch=None,
    ) -> torch.Tensor:
        if not self.gather_tokens:
            return self._forward(routed_input, shared_input)
        # Under attn-DP, gather routed_input exactly once on every rank (active
        # or idle — avoids idle empty-tensor identity mismatch deadlock on MTP
        # shortcut MoE) and run shared_experts locally on the attn_tp group.
        routed_global = _gather_dp_tokens(routed_input, forward_batch)
        routed_out = self.finish_routed(self.forward_routed_local(routed_global))
        local = get_local_dp_buffer(get_parallel().tp_group)
        dp_scatter(
            local_tokens=local, global_tokens=routed_out, forward_batch=forward_batch
        )
        if forward_batch.forward_mode.is_idle():
            return local
        return local + self.shared_experts(shared_input)

    def forward_routed_local(self, routed_input: torch.Tensor) -> torch.Tensor:
        """Compute local routed-expert output without TP/EP reduction (safe on alt stream)."""
        if routed_input.is_cuda and routed_input.dtype == torch.bfloat16:
            router_logits = torch.mm(
                routed_input, self.gate.weight.t(), out_dtype=torch.float32
            )
        else:
            router_logits = torch.mm(routed_input.float(), self.gate.weight.float().t())
        topk_output = self.topk(routed_input, router_logits)
        latent, _ = self.fc1_latent_proj(routed_input)
        return self.experts(latent, topk_output)

    def finish_routed(self, routed_local: torch.Tensor) -> torch.Tensor:
        """Reduce local routed-expert partials and project out of the latent space."""
        routed = (
            tensor_model_parallel_all_reduce(routed_local)
            if self.reduce_routed
            else routed_local
        )
        out, _ = self.fc2_latent_proj(self.fc2_norm(routed))
        return out

    def finish_routed_and_shared(
        self, routed_local: torch.Tensor, shared_partial: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack routed-latent and shared-expert TP partials into a single AllReduce."""
        if self.reduce_routed and routed_local.dtype == shared_partial.dtype:
            n_r = routed_local.numel()
            packed = torch.cat(
                [routed_local.reshape(-1), shared_partial.reshape(-1)], dim=0
            )
            packed = tensor_model_parallel_all_reduce(packed)
            routed = packed[:n_r].view_as(routed_local)
            shared_out = packed[n_r:].view_as(shared_partial)
        elif self.reduce_routed:
            routed = tensor_model_parallel_all_reduce(routed_local)
            shared_out = tensor_model_parallel_all_reduce(shared_partial)
        else:
            routed = routed_local
            shared_out = shared_partial
        routed_out, _ = self.fc2_latent_proj(self.fc2_norm(routed))
        return routed_out, shared_out

    def _forward(
        self, routed_input: torch.Tensor, shared_input: torch.Tensor
    ) -> torch.Tensor:
        routed_local = self.forward_routed_local(routed_input)
        shared_partial = self.shared_experts(
            shared_input, skip_all_reduce=self.reduce_routed
        )
        routed_out, shared_out = self.finish_routed_and_shared(
            routed_local, shared_partial
        )
        return routed_out + shared_out


def _gather_dp_tokens(local_tokens: torch.Tensor, forward_batch) -> torch.Tensor:
    global_tokens = get_global_dp_buffer(get_parallel().tp_group)
    dp_gather_replicate(
        global_tokens=global_tokens,
        local_tokens=local_tokens,
        forward_batch=forward_batch,
    )
    return global_tokens
