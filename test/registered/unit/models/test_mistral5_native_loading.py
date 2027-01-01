"""CPU checks for the Mistral 5 ("NemoChonk") native config, registration and
checkpoint mapping on the 3.3.1 base.

Runs with no GPU, no quantization kernels and no weight download: the mapping is
checked against a fixture captured from the real
``mistralai/NemoChonk-Nano-95B-A7B-Preview`` key index (60,861 tensors), and the
loader is driven against a tiny model with the same four block types.

``models/mistral5.py`` resolves its branches from the sibling lanes
(``sglang.srt.layers.mistral5_moe``, ``...attention.mistral5_gdp_backend``,
``...attention.mistral5_dsa_backend``) lazily, so the fakes below are patched into
``sys.modules`` for one test at a time (``_lane_fakes``) instead of at collection:
they never leak into other test modules, and ``TestMistral5KernelIsolation`` proves
the module still imports for a non-Nano launch with no lane present.
``TestMistral5LaneContract`` imports the real lane modules whenever they exist in
the checkout and asserts they export what the loader writes into.

``TestMistral5RoutedExpertOverlap`` covers the shortcut-MoE block's overlapped
routed branch: the eligibility gate, the serial fallback, and the order and inputs
the fork produces -- on CPU, where the two CUDA helpers themselves run against
stream/tensor stand-ins. ``TestMistral5RoutedOverlapCuda`` skips unless a CUDA
device exists, and there runs the same block with the real stream waits, against
the serial path, over changing inputs and through a graph replay.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=45, suite="base-a-test-cpu")

import contextlib
import copy
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.configs.linear_attn_model_registry import get_linear_attn_config
from sglang.srt.configs.mistral5 import (
    GDP_LAYER_TYPES,
    MOE_LAYER_TYPES,
    Mistral5TextConfig,
    mistral5_gdp_conv_dim,
    mistral5_gdp_key_dim,
    mistral5_gdp_value_dim,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models import mistral5
from sglang.srt.models.mistral5 import (
    MISTRAL5_DRAFT_PREFIXES,
    MISTRAL5_VISION_PREFIXES,
    Mistral5ForCausalLM,
    Mistral5ForConditionalGeneration,
    Mistral5WideResidualConnection,
    Mistral5WideResidualRead,
    _expected_native_shape,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils.hf_transformers.mistral_utils import (
    adapt_config_dict,
    is_mistral_model,
)

FIXTURES = Path(__file__).parent / "fixtures"
GDP_BACKEND = "sglang.srt.layers.attention.mistral5_gdp_backend.Mistral5GDPAttnBackend"
LANE_MODULES = (
    "sglang.srt.layers.mistral5_moe",
    "sglang.srt.layers.attention.mistral5_gdp_backend",
    "sglang.srt.layers.attention.mistral5_dsa_backend",
)

GDP_PROJ = ["wo_gate", "wv", "wk", "wq", "w_beta", "w_decay"]
GDP_CONV = ["v_conv1d", "k_conv1d", "q_conv1d"]
CONN_TAILS = [
    "reader.read_logit",
    "writer.write_logit",
    "writer.discount.retention_logit",
]
INDEXER_PLAIN = [
    "q_input_norm.weight",
    "q_input_norm.bias",
    "wk.weight",
    "wq_b.weight",
    "k_norm.weight",
    "k_norm.bias",
    "weights_proj.weight",
]
ATTENTION_PROJ = ("wq", "wk", "wv", "wo")

NANO_PARAMS = json.loads((FIXTURES / "mistral5_nano_params.json").read_text())
NANO_KEYS = json.loads((FIXTURES / "mistral5_nano_key_index.json").read_text())


# ---------------------------------------------------------------------------
# The native checkpoint schema as a function of the config (mirrors load_weights)
# ---------------------------------------------------------------------------


def normalize_key(name: str) -> str:
    """Fold checkpoint-layer / expert indices so a tiny checkpoint can be compared
    with the real one (the fixture uses the same rules)."""
    name = re.sub(r"^layers\.\d+\.", "layers.L.", name)
    name = re.sub(r"^mtp_layers\.\d+\.", "mtp_layers.L.", name)
    name = re.sub(
        r"^vision_encoder\.transformer\.layers\.\d+\.",
        "vision_encoder.transformer.layers.L.",
        name,
    )
    return re.sub(r"(?<=\.)\d+(?=\.)", "E", name)


def checkpoint_names(
    cfg: Mistral5TextConfig, *, quantized: bool, draft: bool, vision_layers: int = 0
) -> list[str]:
    """Every tensor name a Mistral 5 text target ships with."""
    names: list[str] = []
    for ckpt_id, layer_type in zip(cfg.ckpt_layer_ids, cfg.layer_types):
        p = f"layers.{ckpt_id}."
        gdp = layer_type in GDP_LAYER_TYPES
        attn = layer_type in ("full_attention", "shortcut_moe_attn")
        if gdp:
            names += [f"{p}attention.{proj}.weight" for proj in GDP_PROJ + GDP_CONV]
            names += [
                f"{p}attention.wo.weight",
                f"{p}attention.o_norm.weight",
                f"{p}attention.decay.A_log",
                f"{p}attention.decay.dt_bias",
            ]
        if attn:
            for proj in ATTENTION_PROJ:
                names.append(f"{p}attention.{proj}.weight")
                if quantized:
                    names.append(f"{p}attention.{proj}.qscale_weight")
            names += [f"{p}attention.indexer.{x}" for x in INDEXER_PLAIN]
            if quantized:
                names.append(f"{p}attention.indexer.wq_b.qscale_weight")
        if gdp or attn:
            names += [f"{p}attention_connection.{tail}" for tail in CONN_TAILS]
            names.append(f"{p}attention_norm.weight")
        if layer_type in MOE_LAYER_TYPES:
            names += [f"{p}ffn_connection.{tail}" for tail in CONN_TAILS]
            names += [
                f"{p}ffn_norm.weight",
                f"{p}shortcut_moe_reader.read_logit",
                f"{p}shortcut_moe_pre_norm.weight",
                f"{p}gate.weight",
                f"{p}router_biases",
                f"{p}routed_expert_down_proj.weight",
                f"{p}routed_expert_norm.weight",
                f"{p}routed_expert_up_proj.weight",
            ]
            names += _mlp_names(f"{p}shared_experts.", quantized)
            names += _expert_names(p, cfg.n_routed_experts)
        if layer_type == "mlp":
            names += [f"{p}ffn_connection.{tail}" for tail in CONN_TAILS]
            names += [f"{p}ffn_norm.weight"]
            names += _mlp_names(f"{p}ffn.ffn.", quantized)

    names += [
        "tok_embeddings.weight",
        "norm.weight",
        "wide_residual_readout.read_logit",
        "output.weight",
    ]
    if draft:
        # Single-residual draft block: no wide-residual logits and no reader.
        names += _draft_names("mtp_layers.0.", cfg, quantized=quantized)
        names += [
            "mtp_linear.weight",
            "mtp_norm.weight",
            "mtp_norm_e.weight",
            "mtp_norm_h.weight",
        ]
        if quantized:
            names.append("mtp_linear.qscale_weight")
    if vision_layers:
        names += [
            "vision_encoder.ln_pre.weight",
            "vision_encoder.patch_conv.weight",
            "patch_merger.merging_layer.weight",
            "pre_mm_projector_norm.weight",
            "vision_language_adapter.w_in.weight",
            "vision_language_adapter.w_out.weight",
        ]
        for i in range(vision_layers):
            p = f"vision_encoder.transformer.layers.{i}."
            names += [f"{p}attention.{x}.weight" for x in ATTENTION_PROJ]
            names += [
                f"{p}attention_norm.weight",
                f"{p}ffn_norm.weight",
                f"{p}feed_forward.w1.weight",
                f"{p}feed_forward.w2.weight",
                f"{p}feed_forward.w3.weight",
            ]
    return names


def _draft_names(prefix: str, cfg: Mistral5TextConfig, *, quantized: bool) -> list[str]:
    names = [f"{prefix}attention.{proj}.weight" for proj in ATTENTION_PROJ]
    names += (
        [f"{prefix}attention.{proj}.qscale_weight" for proj in ATTENTION_PROJ]
        if quantized
        else []
    )
    names += [f"{prefix}attention.indexer.{x}" for x in INDEXER_PLAIN]
    names += [f"{prefix}attention.indexer.wq_b.qscale_weight"] if quantized else []
    names += [
        f"{prefix}attention_norm.weight",
        f"{prefix}ffn_norm.weight",
        f"{prefix}shortcut_moe_pre_norm.weight",
        f"{prefix}gate.weight",
        f"{prefix}router_biases",
        f"{prefix}routed_expert_down_proj.weight",
        f"{prefix}routed_expert_norm.weight",
        f"{prefix}routed_expert_up_proj.weight",
    ]
    names += _mlp_names(f"{prefix}shared_experts.", quantized)
    names += _expert_names(prefix, cfg.n_routed_experts)
    return names


def _mlp_names(prefix: str, quantized: bool) -> list[str]:
    names = [f"{prefix}w1.weight", f"{prefix}w2.weight"]
    if quantized:
        names += [f"{prefix}w1.qscale_weight", f"{prefix}w2.qscale_weight"]
    return names


def _expert_names(prefix: str, num_experts: int) -> list[str]:
    return [
        f"{prefix}experts.{e}.{proj}.{suffix}"
        for e in range(num_experts)
        for proj in ("w1", "w2")
        for suffix in ("weight", "weight_scale")
    ]


# ---------------------------------------------------------------------------
# Sibling-lane stand-ins: the same parameter names, without the MoE/attn runtime
# ---------------------------------------------------------------------------

GDP_SLICE_CALLS: list[tuple[int, int]] = []


def _slice_gdp_head_major(
    loaded_weight: torch.Tensor,
    *,
    global_heads: int,
    num_householder: int,
    tp_rank: int,
    tp_size: int,
    checkpoint_is_head_major: bool = True,
) -> torch.Tensor:
    """TP1 stand-in for the head-major -> Householder-major permutation.

    Only the shape contract is checked here (W3 owns the permutation); the
    recorded (rows, num_householder) pairs pin the per-projection householder
    counts that ``load_mistral5_block_weight`` reads out of the mixer slices.
    """
    assert tp_rank == 0 and tp_size == 1, "fake assumes TP1"
    assert loaded_weight.shape[0] % (global_heads * num_householder) == 0
    GDP_SLICE_CALLS.append((loaded_weight.shape[0], num_householder))
    return loaded_weight


def _scaled_linear(out_features: int, in_features: int, *, quant: bool = False):
    """A ``.weight`` ``[out, in]`` (+ 1x32-scale ``.weight_scale_inv``) pair, the

    shape the linear layers of the real branches expose to the loader.
    """
    layer = nn.Module()
    layer.weight = nn.Parameter(torch.zeros(out_features, in_features))
    # No-op loader: the production linear/expert loaders narrow, pad or broadcast
    # rather than reject, so the doubles must not be what rejects a bad shape.
    layer.weight.weight_loader = _permissive_loader
    if quant:
        assert in_features % 32 == 0
        layer.weight_scale_inv = nn.Parameter(
            torch.zeros(out_features, in_features // 32, dtype=torch.float32),
            requires_grad=False,
        )
        layer.weight_scale_inv.weight_loader = _permissive_loader
    return layer


def _permissive_loader(param, loaded_weight, *args, **kwargs):
    """A loader that narrows/broadcasts instead of rejecting.

    Mirrors what ``default_weight_loader`` and the linear/expert loaders in this
    base do for other checkpoints (truncate an overlong row block, fill a trailing
    1, copy a short slice), so a shape that survives to this point is written
    rather than challenged: every rejection in these tests must come from W1.
    """
    rows = min(param.shape[0], loaded_weight.shape[0])
    src = loaded_weight[:rows]
    if src.dim() == 2 and param.dim() == 2 and src.shape[-1] != param.shape[-1]:
        src = (
            src.expand(-1, param.shape[-1])
            if src.shape[-1] == 1
            else src[:, : param.shape[-1]]
        )
    param.data[:rows].copy_(src.to(param.dtype))


def _recording_loader(calls: list):
    """A loader double that records what it was handed and writes it verbatim."""

    def weight_loader(param, loaded_weight, *args, **kwargs):
        calls.append(tuple(loaded_weight.shape))
        param.data.copy_(loaded_weight.to(param.dtype))

    return weight_loader


def _norm(size: int) -> nn.Module:
    mod = nn.Module()
    mod.weight = nn.Parameter(torch.zeros(size))
    return mod


class _FakeMLP(nn.Module):
    """Mistral5MLP: unquantized or 1x32-scaled up/down pair."""

    def __init__(
        self,
        config,
        intermediate_size,
        quant_config,
        prefix,
        parallel_group=None,
        quantized=None,
    ):
        super().__init__()
        quant = quant_config is not None if quantized is None else quantized
        self.up_proj = _scaled_linear(
            intermediate_size, config.hidden_size, quant=quant
        )
        self.down_proj = _scaled_linear(
            config.hidden_size, intermediate_size, quant=quant
        )

    def forward(self, x, skip_all_reduce=False):
        return x


class _FakeExperts(nn.Module):
    """Packed-MXFP4 expert stack: the fused w13/w2 buffers plus bias buffers that
    Mxfp4MoEMethod allocates even when the checkpoint has no expert biases."""

    def __init__(self, cfg: Mistral5TextConfig):
        super().__init__()
        n, latent, inter = (
            cfg.n_routed_experts,
            cfg.moe_latent_size,
            cfg.moe_intermediate_size,
        )
        self.w13_weight = nn.Parameter(torch.zeros(n, inter, latent // 2))
        self.w13_weight_scale = nn.Parameter(
            torch.zeros(n, inter, latent // 32, dtype=torch.uint8), requires_grad=False
        )
        self.w2_weight = nn.Parameter(torch.zeros(n, latent, inter // 2))
        self.w2_weight_scale = nn.Parameter(
            torch.zeros(n, latent, inter // 32, dtype=torch.uint8), requires_grad=False
        )
        self.w13_weight_bias = nn.Parameter(torch.zeros(n, inter))
        self.w2_weight_bias = nn.Parameter(torch.zeros(n, latent))
        self.w13_weight.weight_loader = self._loader()
        self.w13_weight_scale.weight_loader = self._loader()
        self.w2_weight.weight_loader = self._loader()
        self.w2_weight_scale.weight_loader = self._loader()

    def _loader(self):
        def weight_loader(param, loaded_weight, weight_name, *, shard_id, expert_id):
            # Permissive like the MXFP4 MoE loader: it copies a short slice and
            # leaves the rest zero instead of rejecting the tensor.
            dst = param.data[expert_id]
            rows = min(dst.shape[0], loaded_weight.shape[0])
            cols = min(dst.shape[1], loaded_weight.shape[1])
            dst[:rows, :cols] = loaded_weight[:rows, :cols].to(param.dtype) + 1

        return weight_loader


class _FakeMoE(nn.Module):
    """Mistral5MoE: router, latent in/out projections, latent norm, experts and
    the shared expert."""

    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__()
        self.gate = _scaled_linear(config.n_routed_experts, config.hidden_size)
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.zeros(config.n_routed_experts, dtype=torch.float32)
        )
        self.experts = _FakeExperts(config)
        self.fc1_latent_proj = _scaled_linear(
            config.moe_latent_size, config.hidden_size
        )
        self.fc2_norm = _norm(config.moe_latent_size)
        self.fc2_latent_proj = _scaled_linear(
            config.hidden_size, config.moe_latent_size
        )
        self.shared_experts = _FakeMLP(
            config,
            config.moe_shared_expert_intermediate_size,
            quant_config,
            f"{prefix}.shared_experts",
            quantized=True,
        )

    def forward_routed_local(self, routed_input):
        return routed_input

    def finish_routed(self, routed_local):
        return routed_local


class _FakeGDPMixer(nn.Module):
    """Mirrors Mistral5GDPMixer's packed in_proj / conv1d row layout."""

    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__()
        n, heads = config.gdp_num_householder, config.gdp_num_heads
        value_dim = mistral5_gdp_value_dim(config)
        key_dim = mistral5_gdp_key_dim(config)
        conv_dim = mistral5_gdp_conv_dim(config)
        self.global_num_heads = heads
        self.num_householder = n
        self.split_sizes = [value_dim, conv_dim, n * heads, heads]
        self._in_proj_local_size = sum(self.split_sizes)
        self._in_proj_pad = 8  # upstream pads in_proj rows to a multiple of 32
        self.in_proj = _scaled_linear(
            self._in_proj_local_size + self._in_proj_pad, config.hidden_size
        )
        conv = nn.Module()
        conv.weight = nn.Parameter(
            torch.zeros(conv_dim, 1, config.gdp_conv_kernel, dtype=torch.bfloat16)
        )
        self.conv1d = conv
        self.A_log = nn.Parameter(torch.zeros(heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(heads, dtype=torch.float32))
        self.norm = _norm(value_dim)
        self.out_proj = _scaled_linear(config.hidden_size, value_dim)

        v_all, k_all, b_all = n * value_dim, n * key_dim, n * heads
        edges = [0, value_dim]
        edges.append(edges[1] + v_all)
        edges.append(edges[2] + k_all)
        edges.append(edges[3] + key_dim)
        edges.append(edges[4] + b_all)
        edges.append(edges[5] + heads)
        self._in_proj_slices = {
            "wo_gate": (edges[0], edges[1], 1),
            "wv": (edges[1], edges[2], n),
            "wk": (edges[2], edges[3], n),
            "wq": (edges[3], edges[4], 1),
            "w_beta": (edges[4], edges[5], n),
            "w_decay": (edges[5], edges[6], 1),
        }
        self._conv_slices = {
            "v_conv1d": (0, v_all, n),
            "k_conv1d": (v_all, v_all + k_all, n),
            "q_conv1d": (v_all + k_all, v_all + k_all + key_dim, 1),
        }

    def refresh_cached_weights(self):
        pass

    def forward(self, hidden_states, forward_batch, *, skip_all_reduce=False):
        return hidden_states


class _FakeAttention(nn.Module):
    """Mirrors Mistral5Attention's packed QKV + DSA indexer."""

    def __init__(self, config, layer_id, quant_config, prefix, use_dsa=True):
        super().__init__()
        q_size = config.num_attention_heads * config.head_dim
        kv_size = config.num_key_value_heads * config.head_dim
        self.qkv_proj = _scaled_linear(
            q_size + 2 * kv_size, config.hidden_size, quant=True
        )
        regions = {
            "q": (0, q_size),
            "k": (q_size, q_size + kv_size),
            "v": (q_size + kv_size, q_size + 2 * kv_size),
        }
        self.filled = set()

        def shard_loader(rows_key):
            def weight_loader(param, loaded_weight, shard_id):
                # Narrows like the production QKV loader instead of rejecting, so
                # only W1's own gate can turn a malformed shard away.
                start, stop = regions[shard_id]
                rows = min(stop - start, loaded_weight.shape[0])
                src = loaded_weight[:rows]
                if src.dim() == 2 and src.shape[-1] != param.shape[-1]:
                    src = (
                        src.expand(-1, param.shape[-1])
                        if src.shape[-1] == 1
                        else src[:, : param.shape[-1]]
                    )
                param.data[start : start + rows] = (src.float() + 1).to(param.dtype)
                self.filled.add(shard_id)

            del rows_key
            return weight_loader

        self.qkv_proj.weight.weight_loader = shard_loader("weight")
        self.qkv_proj.weight_scale_inv.weight_loader = shard_loader("scale")
        self.o_proj = _scaled_linear(config.hidden_size, q_size, quant=True)
        indexer = nn.Module()
        indexer.wq_b = _scaled_linear(
            config.index_n_heads * config.index_head_dim, config.hidden_size, quant=True
        )
        indexer.wk = _scaled_linear(config.index_head_dim, config.hidden_size)
        for name, size in (
            ("k_norm", config.index_head_dim),
            ("q_input_norm", config.hidden_size),
        ):
            norm = nn.Module()
            norm.weight = nn.Parameter(torch.zeros(size))
            norm.bias = nn.Parameter(torch.zeros(size))
            setattr(indexer, name, norm)
        indexer.weights_proj = _scaled_linear(config.index_n_heads, config.hidden_size)
        self.indexer = indexer

    def forward(self, hidden_states, forward_batch, *, skip_all_reduce=False):
        return hidden_states


def _lane_fakes(**overrides):
    """Isolate the branch fakes for one test: the model resolves the lane modules
    lazily, so patching ``sys.modules`` for the duration of the test is enough and
    nothing leaks into the rest of the suite."""
    fakes = {
        LANE_MODULES[0]: {"Mistral5MLP": _FakeMLP, "Mistral5MoE": _FakeMoE},
        LANE_MODULES[1]: {
            "Mistral5GDPMixer": _FakeGDPMixer,
            "gdp_in_proj_blocks": lambda cfg: [],
            "_slice_gdp_head_major": _slice_gdp_head_major,
        },
        LANE_MODULES[2]: {"Mistral5Attention": _FakeAttention},
    }
    for name, attrs in overrides.items():
        fakes.setdefault(name, {}).update(attrs)
    modules = {}
    for name, attrs in fakes.items():
        module = ModuleType(name)
        for attr, value in attrs.items():
            setattr(module, attr, value)
        modules[name] = module
    return mock.patch.dict(sys.modules, modules)


# -- doubles for the overlapped routed branch -------------------------------

_CUDA0 = torch.device("cuda", 0)


class _FakeStream:
    """No-CUDA stand-in for ``torch.cuda.Stream``: it knows its device and writes
    every fence it is asked to place into *log*, so a CPU test can read the
    producer/consumer/allocator order the block has to produce."""

    def __init__(self, name, log, device=_CUDA0):
        self.name, self.log, self.device = name, log, device

    def wait_stream(self, other):
        self.log.append(f"{self.name}.wait({other.name})")


class _FakeCrossing:
    """Tensor stand-in for the fork/join test: a device, a row count and a
    ``record_stream`` that logs instead of talking to the caching allocator."""

    def __init__(self, name, log, device=_CUDA0):
        self.name, self.log, self.device = name, log, device
        self.shape = (1, 32)

    def record_stream(self, stream):
        self.log.append(f"{self.name}.record_stream({stream.name})")


@contextlib.contextmanager
def _logging_context(log, name):
    log.append(f"enter {name}")
    yield
    log.append(f"exit {name}")


def _overlap_moe(log):
    """A ``Mistral5MoE`` double whose two halves really compute, and compute
    differently, each recording the tensor it was handed: the only way to tell a
    pre-mixer read from a post-mixer one is that they differ."""

    class OverlapMoE(nn.Module):
        def __init__(self, config, layer_id, quant_config, prefix):
            super().__init__()
            hidden = config.hidden_size
            wide = torch.linspace(-1.0, 1.0, hidden * hidden).reshape(hidden, hidden)
            self.routed_w = nn.Parameter(wide, requires_grad=False)
            self.shared_w = nn.Parameter(wide.t().contiguous(), requires_grad=False)
            self.log = log
            self.seen = {}

        def forward_routed_local(self, routed_input):
            self.log.append("routed")
            self.seen["routed"] = routed_input.detach().clone()
            return torch.tanh(routed_input @ self.routed_w)

        def finish_routed(self, routed_local):
            self.log.append("finish")
            return routed_local * 3

        def shared_experts(self, shared_input):
            self.log.append("shared")
            self.seen["shared"] = shared_input.detach().clone()
            return shared_input @ self.shared_w

    return OverlapMoE


def _overlap_mixer(base, log):
    """A mixer double that records that it ran and moves the residual along, so the
    shared expert's post-mixer read cannot be mistaken for the routed pre-mixer one."""

    class OverlapMixer(base):
        def forward(self, hidden_states, forward_batch, *, skip_all_reduce=False):
            log.append("mixer")
            return super().forward(hidden_states, forward_batch) + 1.0

    return OverlapMixer


def _shortcut_block(layer_type, log, *, alt_stream=None):
    """One real ``Mistral5ShortcutMoELayer`` over the tiny config and the doubles
    above; ``log`` collects the block's branch calls, mixers included.

    Two fixture-only jobs, both because the block is real: its norms are built with
    ``force_native`` so a CUDA host cannot dispatch these CPU tensors into the fused
    kernel, and its wide-residual logits -- ``torch.empty`` until a weight load
    fills them -- are filled and the derived caches refreshed before anything can
    cache an uninitialized (NaN under ``fill_uninitialized_memory``) logit.
    """
    layer_id = 3 if layer_type == "shortcut_moe_attn" else 4
    with _lane_fakes(
        **{
            LANE_MODULES[0]: {"Mistral5MoE": _overlap_moe(log)},
            LANE_MODULES[1]: {"Mistral5GDPMixer": _overlap_mixer(_FakeGDPMixer, log)},
            LANE_MODULES[2]: {"Mistral5Attention": _overlap_mixer(_FakeAttention, log)},
        }
    ), mock.patch.object(mistral5, "RMSNorm", _native_norm):
        block = mistral5.Mistral5ShortcutMoELayer(
            _tiny_config(),
            layer_type,
            layer_id,
            None,
            prefix="",
            alt_stream=alt_stream,
        )
    _load_residual_logits(block)
    return block


def _native_norm(hidden_size, eps=1e-6, **kwargs):
    """``RMSNorm`` on the pure-torch path, so the fixture's norms are the same
    kernels whatever host the suite runs on."""
    return RMSNorm(hidden_size, eps=eps, force_native=True, **kwargs)


_RESIDUAL_LOGIT_NAMES = (
    "logit",
    "read_logit",
    "write_logit",
    "retention_logit",
)


def _load_residual_logits(block):
    """Fill every wide-residual logit the way ``load_weights`` would, and refresh
    the cached weights, before a forward can freeze a NaN into them."""
    filled = 0
    for name, param in block.named_parameters():
        if name.rpartition(".")[2] in _RESIDUAL_LOGIT_NAMES:
            param.data.copy_(torch.linspace(-0.5, 0.5, param.numel()))
            filled += 1
    assert filled, "no wide-residual logits to fill"
    for module in block.modules():
        if hasattr(module, "refresh_cached_weights"):
            module.refresh_cached_weights()


def _install_launch(test):
    """Publish a one-process-per-device launch context for one test and undo it on
    ``addCleanup``, so a failing assertion cannot leak the override into the next
    test (both overlap classes share this, and the CUDA class's ``tearDown`` is
    ``unittest.TestCase``'s)."""
    context = get_context().override_server_args(
        model_path="/tmp", tp_size=1, dp_size=1
    )
    context.install()
    test.addCleanup(context.restore)
    parallel = get_parallel().override(
        tp_size=1,
        tp_rank=0,
        attn_tp_size=1,
        attn_tp_rank=0,
        attn_dp_size=1,
        attn_cp_size=1,
        attn_dcp_size=1,
        moe_dp_size=1,
        moe_ep_size=1,
        world_size=1,
        world_rank=0,
    )
    parallel.__enter__()
    test.addCleanup(parallel.__exit__, None, None, None)
    return context


# 8 slots -> 6 blocks: gdp, mlp, gdp, attn+shortcut-moe, gdp+shortcut-moe, mlp.
TINY_PATTERN = "M-M*EME-"
NANO_EXPECTED_COUNTS = {
    # 44 blocks of which 28 carry a shortcut MoE, 512 experts, 8 DSA blocks and
    # 4 standalone dense-MLP blocks.
    "layers.L.gate.weight": 28,
    "layers.L.shortcut_moe_reader.read_logit": 28,
    "layers.L.experts.E.w1.weight": 28 * 512,
    "layers.L.experts.E.w2.weight_scale": 28 * 512,
    "layers.L.attention.decay.A_log": 32,
    "layers.L.attention.indexer.wq_b.weight": 8,
    "layers.L.ffn.ffn.w1.qscale_weight": 4,
    "layers.L.shared_experts.w2.qscale_weight": 28,
}


def _real_index_names() -> set[str]:
    """Every checkpoint tensor name, rebuilt from the captured index buckets.

    The fixture is lossless by construction: the generator that wrote it asserted
    this reconstruction against the real consolidated.safetensors.index.json.
    """
    from sglang.srt.configs.mistral5 import parse_mistral5_hybrid_pattern

    layer_types, ckpt_ids = parse_mistral5_hybrid_pattern(
        NANO_KEYS["hybrid_layer_pattern"]
    )
    assert (layer_types, ckpt_ids) == (
        NANO_KEYS["layer_types"],
        NANO_KEYS["ckpt_layer_ids"],
    ), "fixture block map disagrees with the collapsed pattern"
    names = set(NANO_KEYS["top_level_keys"]) | set(NANO_KEYS["vision_other_keys"])
    for cid, layer_type in zip(ckpt_ids, layer_types):
        names |= {
            f"layers.{cid}.{sub}"
            for sub in NANO_KEYS["block_subkeys"].get(layer_type, ())
        }
        if layer_type in MOE_LAYER_TYPES:
            names |= _expanded_expert_keys(f"layers.{cid}.")
    names |= {f"mtp_layers.0.{sub}" for sub in NANO_KEYS["mtp_block_subkeys"]}
    names |= _expanded_expert_keys("mtp_layers.0.")
    for layer in range(NANO_KEYS["vision_num_hidden_layers"]):
        names |= {
            f"vision_encoder.transformer.layers.{layer}.{sub}"
            for sub in NANO_KEYS["vision_block_subkeys"]
        }
    return names


def _expanded_expert_keys(prefix: str) -> set[str]:
    return {
        f"{prefix}{tpl.replace('{E}', str(expert))}"
        for expert in range(NANO_KEYS["n_routed_experts"])
        for tpl in NANO_KEYS["expert_subkeys"]
    }


def _tiny_config(**overrides) -> Mistral5TextConfig:
    kwargs = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        hybrid_layer_pattern=TINY_PATTERN,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        gdp_num_householder=3,
        gdp_num_heads=4,
        gdp_key_head_dim=8,
        gdp_head_dim=4,
        index_n_heads=2,
        index_head_dim=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_latent_size=32,
        moe_intermediate_size=64,
    )
    kwargs.update(overrides)
    return Mistral5TextConfig(**kwargs)


def _synthetic_weights(cfg: Mistral5TextConfig, *, quantized: bool, draft: bool):
    """One tensor per expected checkpoint name, shaped from *cfg*."""
    hidden, head_dim = cfg.hidden_size, cfg.head_dim
    value_dim, key_dim = mistral5_gdp_value_dim(cfg), mistral5_gdp_key_dim(cfg)
    n, heads = cfg.gdp_num_householder, cfg.gdp_num_heads
    latent, inter, experts = (
        cfg.moe_latent_size,
        cfg.moe_intermediate_size,
        cfg.n_routed_experts,
    )
    qkv_shapes = {
        "wq": (cfg.num_attention_heads * head_dim, hidden),
        "wk": (cfg.num_key_value_heads * head_dim, hidden),
        "wv": (cfg.num_key_value_heads * head_dim, hidden),
        "wo": (hidden, cfg.num_attention_heads * head_dim),
    }
    gdp_shapes = {
        "wo_gate": (value_dim, hidden),
        "wo": (hidden, value_dim),
        "wv": (n * value_dim, hidden),
        "wk": (n * key_dim, hidden),
        "wq": (key_dim, hidden),
        "w_beta": (n * heads, hidden),
        "w_decay": (heads, hidden),
        "v_conv1d": (n * value_dim, cfg.gdp_conv_kernel),
        "k_conv1d": (n * key_dim, cfg.gdp_conv_kernel),
        "q_conv1d": (key_dim, cfg.gdp_conv_kernel),
    }

    def shape_for(core: str, *, gdp: bool) -> tuple[tuple, torch.dtype]:
        """Shape of a checkpoint name, with its ``layers.<id>.`` / ``mtp_layers.<id>.``
        block prefix stripped. ``gdp`` selects the mixer widths, since a GDP block's
        wq/wk/wv are the mixer projections, not QKV."""
        core = re.sub(r"^(?:mtp_)?layers\.\d+\.", "", core)
        if core.endswith("qscale_weight"):
            rows, cols = shape_for(core.replace(".qscale_weight", ".weight"), gdp=gdp)[
                0
            ]
            return (rows, cols // 32), torch.float32
        if core.endswith((".read_logit", ".write_logit", ".retention_logit")):
            return (cfg.wide_residual_num_streams,), torch.bfloat16
        if core in ("tok_embeddings.weight", "output.weight"):
            return (cfg.vocab_size, hidden), torch.bfloat16
        if core in (
            "norm.weight",
            "mtp_norm.weight",
            "mtp_norm_e.weight",
            "mtp_norm_h.weight",
        ):
            return (hidden,), torch.bfloat16
        if core == "mtp_linear.weight":
            return (hidden, 2 * hidden), torch.bfloat16
        if core == "router_biases":
            return (experts,), torch.float32
        if core == "gate.weight":
            return (experts, hidden), torch.bfloat16
        if core == "routed_expert_down_proj.weight":
            return (latent, hidden), torch.bfloat16
        if core == "routed_expert_up_proj.weight":
            return (hidden, latent), torch.bfloat16
        if core == "routed_expert_norm.weight":
            return (latent,), torch.bfloat16
        if core.startswith("experts."):
            _, proj, suffix = core.rsplit(".", 2)
            rows, cols = (inter, latent) if proj == "w1" else (latent, inter)
            cols = cols // (2 if suffix == "weight" else 32)
            return (rows, cols), (torch.bfloat16 if suffix == "weight" else torch.uint8)
        if core.startswith("shared_experts.") or core.startswith("ffn.ffn."):
            base = core.rsplit(".", 2)[-2]
            rows, cols = (
                (inter, hidden)
                if core.startswith("shared_experts.")
                else (cfg.intermediate_size, hidden)
            )
            if base == "w2":
                rows, cols = cols, rows
            return (rows, cols), torch.bfloat16
        if ".indexer." in core:
            tail = core.split(".indexer.", 1)[1]
            if tail.startswith(("q_input_norm", "k_norm")):
                size = hidden if tail.startswith("q_input_norm") else cfg.index_head_dim
                return (size,), torch.bfloat16
            if tail.startswith("weights_proj"):
                return (cfg.index_n_heads, hidden), torch.bfloat16
            if tail.startswith("wk"):
                return (cfg.index_head_dim, hidden), torch.bfloat16
            return (cfg.index_n_heads * cfg.index_head_dim, hidden), torch.bfloat16
        if core.endswith("decay.A_log") or core.endswith("decay.dt_bias"):
            return (heads,), torch.bfloat16
        if core.endswith("o_norm.weight"):
            return (value_dim,), torch.bfloat16
        for proj, shape in ({**gdp_shapes} if gdp else qkv_shapes).items():
            if core == f"attention.{proj}.weight":
                return shape, torch.bfloat16
        if core.endswith(".weight"):
            return (hidden,), torch.bfloat16
        raise AssertionError(f"unshaped checkpoint tensor {core}")

    weights = []
    layer_types = dict(zip(cfg.ckpt_layer_ids, cfg.layer_types))
    for name in checkpoint_names(cfg, quantized=quantized, draft=draft):
        match = re.match(r"^(?:mtp_)?layers\.(\d+)\.", name)
        is_gdp = (
            match is not None
            and not name.startswith("mtp_layers.")
            and layer_types[int(match.group(1))] in GDP_LAYER_TYPES
        )
        shape, dtype = shape_for(name, gdp=is_gdp)
        weights.append((name, torch.ones(shape, dtype=dtype)))
    return weights


class TestMistral5NativeLoading(unittest.TestCase):
    def setUp(self):
        self.context = get_context().override_server_args(model_path="/tmp", tp_size=1)
        self.context.install()
        self.parallel = get_parallel().override(
            tp_size=1,
            tp_rank=0,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_dp_size=1,
            attn_cp_size=1,
            attn_dcp_size=1,
            moe_dp_size=1,
            moe_ep_size=1,
            world_size=1,
            world_rank=0,
        )
        self.parallel.__enter__()

    def tearDown(self):
        self.parallel.__exit__(None, None, None)
        self.context.restore()

    @staticmethod
    def _nano_config():
        _, config = adapt_config_dict(
            copy.deepcopy(NANO_PARAMS), "mistralai/NemoChonk-Nano-95B-A7B-Preview"
        )
        return config

    def test_native_params_json_becomes_mistral5_config(self):
        config = self._nano_config()
        text = config.get_text_config()
        self.assertEqual(config.model_type, "mistral5")
        self.assertEqual(config.architectures, ["Mistral5ForConditionalGeneration"])
        self.assertEqual(text.architectures, ["Mistral5ForCausalLM"])
        # 72 Megatron slots collapse into 44 physical blocks whose checkpoint ids
        # must match the real weight names.
        self.assertEqual(text.raw_num_layers, 72)
        self.assertEqual(text.num_hidden_layers, 44)
        self.assertEqual(text.ckpt_layer_ids, NANO_KEYS["ckpt_layer_ids"])
        self.assertEqual(len(text.linear_layer_ids), 32)
        self.assertEqual(len(text.full_attention_layer_ids), 8)
        self.assertEqual(len(text.moe_layer_ids), 28)
        # params.json ships no max_seq_len, so the context is 1M and not the
        # 128k default that the generic Mistral remap would have applied.
        self.assertEqual(text.max_seq_len, 1_048_576)
        self.assertEqual(text.moe_router_bias_space, "score")  # Nano, not Flash
        self.assertIsNone(text.gdp_decay_lower_bound)
        self.assertTrue(text.pack_mxfp4_routed_experts)
        self.assertTrue(all(text.nope_layer_flags))
        self.assertTrue(text.mtp_shortcut_moe)
        self.assertEqual(text.num_nextn_predict_layers, 3)

    def test_native_quantization_config_is_mistral5_mxfp4_with_1x32_scales(self):
        quant = self._nano_config().get_text_config().quantization_config
        self.assertEqual(quant["quant_method"], "mistral5_mxfp4")
        self.assertTrue(quant["has_mxfp8_linears"])
        self.assertTrue(quant["pack_mxfp4_routed_experts"])
        self.assertEqual(quant["weight_block_size"], [1, 32])
        self.assertTrue(quant["use_ue8m0_for_qscales"])

    def test_gdp_mamba_cache_params_match_checkpoint_widths(self):
        text = self._nano_config().get_text_config()
        params = text.mamba2_cache_params
        self.assertEqual(params.layers, text.linear_layer_ids)
        # v/k/q_conv1d are [4608|9216|3072, 4] in the checkpoint, and the recurrent
        # state is one [24 heads, 64 v, 128 k] FP32 matrix per GDP layer.
        self.assertEqual(params.shape.conv_dim, 4608 + 9216 + 3072)
        self.assertEqual(params.shape.conv, [(16896, 3)])
        self.assertEqual(params.shape.temporal, (24, 64, 128))
        self.assertEqual(
            params.shape.conv_shard_groups, [1536, 1536, 1536, 3072, 3072, 3072, 3072]
        )
        self.assertEqual(params.shape.conv_kernel, 4)

    def test_hybrid_linear_attn_registration_is_discovered(self):
        text = self._nano_config().get_text_config()
        found = get_linear_attn_config(text)
        self.assertIsNotNone(found, "Mistral5TextConfig never reached the registry")
        spec, config = found
        self.assertIs(config, text)
        self.assertEqual(spec.backend_class_name, GDP_BACKEND)
        self.assertEqual(
            spec.arch_names,
            ["Mistral5ForCausalLM", "Mistral5ForConditionalGeneration"],
        )
        self.assertTrue(spec.uses_mamba_radix_cache)
        self.assertTrue(spec.support_mamba_cache)
        # A draft config (no GDP blocks) must not enroll in the Mamba pool.
        draft = _tiny_config(hybrid_layer_pattern="*E")
        self.assertEqual(draft.linear_layer_ids, [])
        self.assertIsNone(get_linear_attn_config(draft))

    def test_checkpoint_names_match_the_real_nano_key_index(self):
        config = self._nano_config()
        text = config.get_text_config()
        names = checkpoint_names(
            text,
            quantized=True,
            draft=True,
            vision_layers=config.vision_config.num_hidden_layers,
        )
        # Exact, name for name, against every tensor of the real checkpoint.
        self.assertEqual(sorted(names), sorted(_real_index_names()))
        self.assertEqual(len(names), NANO_KEYS["total_keys"])
        counts: dict[str, int] = {}
        for name in names:
            key = normalize_key(name)
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(counts, {k: v["count"] for k, v in NANO_KEYS["keys"].items()})
        for pattern, expected in NANO_EXPECTED_COUNTS.items():
            self.assertEqual(counts.get(pattern), expected, pattern)

    # One entry per distinct text-tensor class, with the shape read out of the
    # safetensors headers of the four consolidated shards of the real checkpoint
    # (dtype U8 for the packed MXFP4 bytes, F32 for the scales).
    REAL_HEADER_SHAPES = {
        "attention.wq.weight": (4096, 3072),
        "attention.wq.qscale_weight": (4096, 96),
        "attention.wk.weight": (256, 3072),
        "attention.wk.qscale_weight": (256, 96),
        "attention.wv.weight": (256, 3072),
        "attention.wv.qscale_weight": (256, 96),
        "attention.wo.weight": (3072, 4096),
        "attention.wo.qscale_weight": (3072, 128),
        "attention.indexer.wq_b.weight": (512, 3072),
        "attention.indexer.wq_b.qscale_weight": (512, 96),
        "attention.indexer.wk.weight": (128, 3072),
        "attention.indexer.weights_proj.weight": (4, 3072),
        "attention.indexer.q_input_norm.weight": (3072,),
        "attention.indexer.q_input_norm.bias": (3072,),
        "attention.indexer.k_norm.weight": (128,),
        "attention.indexer.k_norm.bias": (128,),
        "experts.0.w1.weight": (4096, 384),
        "experts.0.w1.weight_scale": (4096, 24),
        "experts.511.w2.weight": (768, 2048),
        "experts.511.w2.weight_scale": (768, 128),
        "shared_experts.w1.weight": (4096, 3072),
        "shared_experts.w1.qscale_weight": (4096, 96),
        "shared_experts.w2.weight": (3072, 4096),
        "shared_experts.w2.qscale_weight": (3072, 128),
        "ffn.ffn.w1.weight": (12288, 3072),
        "ffn.ffn.w1.qscale_weight": (12288, 96),
        "ffn.ffn.w2.weight": (3072, 12288),
        "ffn.ffn.w2.qscale_weight": (3072, 384),
        "gate.weight": (512, 3072),
        "router_biases": (512,),
        "routed_expert_down_proj.weight": (768, 3072),
        "routed_expert_up_proj.weight": (3072, 768),
        "routed_expert_norm.weight": (768,),
        "shortcut_moe_pre_norm.weight": (3072,),
        "shortcut_moe_reader.read_logit": (3,),
        "attention_norm.weight": (3072,),
        "ffn_norm.weight": (3072,),
        "attention_connection.reader.read_logit": (3,),
        "attention_connection.writer.write_logit": (3,),
        "attention_connection.writer.discount.retention_logit": (3,),
        "ffn_connection.reader.read_logit": (3,),
        "ffn_connection.writer.write_logit": (3,),
        "ffn_connection.writer.discount.retention_logit": (3,),
        "tok_embeddings.weight": (262144, 3072),
        "norm.weight": (3072,),
        "wide_residual_readout.read_logit": (3,),
        "output.weight": (262144, 3072),
    }
    # The GDP mixer's own projections (headers at hidden 3072): wq 3072, wk 9216,
    # wv 4608, plus wo_gate / w_beta / w_decay / *_conv1d / o_norm / decay.*. Their
    # rows are head-major and householder-expanded, so the W3 mixer's slices guard
    # them rather than this table -- except ``attention.wo``, which is a plain
    # (hidden, value_dim) matrix and is checked like every other tensor.
    GDP_MIXER_TENSORS = (
        "attention.wq.weight",
        "attention.wk.weight",
        "attention.wv.weight",
        "attention.wo.weight",
        "attention.wo_gate.weight",
        "attention.w_beta.weight",
        "attention.w_decay.weight",
        "attention.q_conv1d.weight",
        "attention.k_conv1d.weight",
        "attention.v_conv1d.weight",
        "attention.o_norm.weight",
        "attention.decay.A_log",
        "attention.decay.dt_bias",
    )
    REAL_GDP_HEADER_SHAPES = {"attention.wo.weight": (3072, 1536)}
    # A class-body comprehension cannot see class scope, so the gated tensor is
    # named literally here.
    GDP_DELEGATED = tuple(n for n in GDP_MIXER_TENSORS if n != "attention.wo.weight")

    def test_config_shapes_match_the_real_checkpoint_headers_exactly(self):
        """No gaps: every text tensor class is either checked against the shape the
        real headers carry, or is a GDP mixer tensor whose head-major slices W3
        guards, and every name in the real index falls into one of those two sets.
        """
        from sglang.srt.models.mistral5 import _expected_native_shape

        text = self._nano_config().get_text_config()
        for subkey, shape in self.REAL_HEADER_SHAPES.items():
            self.assertEqual(
                _expected_native_shape(text, subkey),
                shape,
                f"{subkey}: config-derived shape disagrees with the checkpoint header",
            )
        for subkey in self.GDP_DELEGATED:
            self.assertIsNone(
                _expected_native_shape(text, subkey, gdp_attention=True),
                f"{subkey} must be guarded by the mixer's own slices, not by width",
            )
        # ``normalize_key`` folds both attention families into the same class name,
        # so the two widths of ``attention.wo`` are asserted apart here: the GDP
        # output projection reads the value dim (24 heads x 64) and the DSA one the
        # full Q width (16 heads x 256). A corruption of one must not be excused by
        # the other, which is what the per-block test below pins down.
        self.assertEqual(
            _expected_native_shape(text, "attention.wo.weight"),
            (3072, 4096),
            "DSA output projection width",
        )
        for subkey, shape in self.REAL_GDP_HEADER_SHAPES.items():
            self.assertEqual(
                _expected_native_shape(text, subkey, gdp_attention=True),
                shape,
                f"{subkey}: GDP config-derived shape disagrees with the header",
            )
        # The GDP block really does reuse the names, so the block type matters.
        for subkey in ("attention.wq.weight", "attention.wk.weight"):
            self.assertIsNotNone(_expected_native_shape(text, subkey))

        self.assertEqual(
            set(self.GDP_MIXER_TENSORS),
            {f"attention.{proj}.weight" for proj in GDP_PROJ + GDP_CONV}
            | {
                "attention.wo.weight",
                "attention.o_norm.weight",
                "attention.decay.A_log",
                "attention.decay.dt_bias",
            },
            "the mixer tensor list must be exactly what the loader consumes",
        )

        by_id = dict(zip(text.ckpt_layer_ids, text.layer_types))
        top_level = {
            "tok_embeddings.weight",
            "norm.weight",
            "wide_residual_readout.read_logit",
            "output.weight",
        }
        unclassified = []
        for name in checkpoint_names(text, quantized=True, draft=True, vision_layers=2):
            if name.startswith(MISTRAL5_DRAFT_PREFIXES) or name.startswith(
                MISTRAL5_VISION_PREFIXES
            ):
                continue  # the draft and vision lanes own their own shapes
            if name in top_level:
                self.assertIn(name, self.REAL_HEADER_SHAPES, f"{name} unchecked")
                continue
            cid = int(name.split(".")[1])
            subkey = name.split(".", 2)[2]
            layer_type = by_id[cid]
            if _expected_native_shape(
                text, subkey, gdp_attention=layer_type in GDP_LAYER_TYPES
            ):
                continue
            if layer_type in GDP_LAYER_TYPES and subkey.startswith("attention."):
                self.assertIn(
                    subkey,
                    self.GDP_DELEGATED,
                    f"{name}: a mixer tensor outside the delegated set",
                )
                continue
            unclassified.append(name)
        self.assertEqual(
            unclassified,
            [],
            "text tensors that reach the loaders with no shape expectation",
        )

    def test_real_nano_layout_loads_every_tensor_through_the_mapping(self):
        """44 blocks / 512 experts of the real checkpoint, tiny dims.

        The whole text target (58,504 tensors once draft/vision are excluded, as
        in the ``language_model_only`` boot) is pushed through the mapping, so an
        unaccounted expert slice or mixer projection anywhere in the real layout
        fails, not just in the 6-block toy model.
        """
        cfg = _tiny_config(
            hybrid_layer_pattern=NANO_PARAMS["hybrid_layer_pattern"],
            n_routed_experts=NANO_PARAMS["moe"]["num_experts"],
        )
        self.assertEqual(cfg.num_hidden_layers, 44)
        model = self._loaded_model(cfg)
        optional = {
            f"model.language_model.layers.{block}.moe.experts.{suffix}"
            for block, layer_type in enumerate(cfg.layer_types)
            if layer_type in MOE_LAYER_TYPES
            for suffix in ("w13_weight_bias", "w2_weight_bias")
        }
        self.assertEqual(model.all_targets - model.loaded_targets, optional)
        for name, param in model.named_parameters():
            if name in optional:
                continue
            self.assertTrue(bool(param.data.ne(0).any()), f"{name} was never written")

    def _loaded_model(
        self, cfg, *, omit=(), extra=(), replace=(), draft=True, quantized=True
    ):
        """Load a synthetic checkpoint shaped from *cfg* through the real mapping."""
        weights = _synthetic_weights(cfg, quantized=quantized, draft=draft)
        if omit:
            weights = [(n, w) for n, w in weights if n not in set(omit)]
        replaced = dict(replace)
        weights = [(n, replaced.pop(n, tensor)) for n, tensor in weights]
        weights += list(extra)
        captured: dict = {}

        def capture(params_dict, loaded):
            captured["loaded"] = set(loaded)
            captured["params"] = set(params_dict)
            return []

        with _lane_fakes(), mock.patch(
            "sglang.srt.models.mistral5.warn_unloaded_params", capture
        ):
            model = Mistral5ForCausalLM(config=cfg, quant_config=object())
            for param in model.parameters():
                param.data.zero_()
            model.load_weights(iter(weights))
        model.loaded_targets = captured["loaded"]
        model.all_targets = captured["params"]
        return model

    def test_loader_accounts_for_every_target_tensor(self):
        cfg = _tiny_config()
        GDP_SLICE_CALLS.clear()
        model = self._loaded_model(cfg)

        params = dict(model.named_parameters())
        optional = {
            f"model.language_model.layers.{block}.moe.experts.{suffix}"
            for block, layer_type in enumerate(cfg.layer_types)
            if layer_type in MOE_LAYER_TYPES
            for suffix in ("w13_weight_bias", "w2_weight_bias")
        }
        self.assertEqual(model.all_targets - model.loaded_targets, optional)
        # Nothing may stay at the sentinel: that would mean a key routed somewhere
        # other than where the model reads it.
        for name, param in params.items():
            if name in optional:
                continue
            self.assertTrue(bool(param.data.ne(0).any()), f"{name} was never written")

        # The GDP in_proj/conv1d tensors arrive as 6 and 3 separate projections:
        # both must be merged, the in_proj padding must be zeroed again, and every
        # projection must have reached the mixer with its householder count.
        mixer = model.model.language_model.layers[0].mixer
        local = mixer._in_proj_local_size
        self.assertTrue(torch.eq(mixer.in_proj.weight.data[:local], 1).all())
        self.assertTrue(torch.eq(mixer.in_proj.weight.data[local:], 0).all())
        self.assertTrue(torch.eq(mixer.conv1d.weight.data, 1).all())
        n, heads = cfg.gdp_num_householder, cfg.gdp_num_heads
        value_dim, key_dim = mistral5_gdp_value_dim(cfg), mistral5_gdp_key_dim(cfg)
        self.assertEqual(
            set(GDP_SLICE_CALLS),
            {
                (value_dim, 1),  # wo_gate
                (n * value_dim, n),  # wv / v_conv1d
                (n * key_dim, n),  # wk / k_conv1d
                (key_dim, 1),  # wq / q_conv1d
                (n * heads, n),  # w_beta
                (heads, 1),  # w_decay, decay.A_log, decay.dt_bias, o_norm
            },
        )

        # The DSA block's QKV shards and the expert shard/expert_id routing ran too.
        attention = model.model.language_model.layers[3].self_attn
        self.assertEqual(attention.filled, {"q", "k", "v"})
        experts = model.model.language_model.layers[4].moe.experts
        self.assertEqual(
            experts.w13_weight.shape,
            (cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size // 2),
        )
        self.assertTrue(bool(experts.w13_weight.ne(0).all()))

    def test_draft_lane_can_reuse_the_block_mapper_without_coverage(self):
        """models/mistral5_mtp.py passes only the dict tracker D defines: coverage
        bookkeeping is opt-in, so the draft entry point keeps its own checks."""
        from sglang.srt.models.mistral5 import load_mistral5_block_weight

        cfg = _tiny_config()
        with _lane_fakes():
            model = Mistral5ForCausalLM(config=cfg, quant_config=object())
            params = dict(model.named_parameters())
            loaded: set[str] = set()
            # One tracker for the whole block: the packed in_proj / conv1d targets
            # are only reported loaded once every projection has arrived.
            tracker: dict[str, set[str]] = {}
            block = model.model.language_model.layers[4]
            for subkey, tensor in (
                ("attention.wv.weight", torch.ones(3 * 16, 32)),
                ("attention.wo.weight", torch.ones(32, 16)),
                ("attention.o_norm.weight", torch.ones(16)),
                ("attention.decay.A_log", torch.ones(4)),
                ("attention.decay.dt_bias", torch.ones(4)),
                ("attention.wo_gate.weight", torch.ones(16, 32)),
                ("attention.wk.weight", torch.ones(3 * 32, 32)),
                ("attention.wq.weight", torch.ones(32, 32)),
                ("attention.w_beta.weight", torch.ones(3 * 4, 32)),
                ("attention.w_decay.weight", torch.ones(4, 32)),
                ("attention.v_conv1d.weight", torch.ones(3 * 16, 4)),
                ("attention.k_conv1d.weight", torch.ones(3 * 32, 4)),
                ("attention.q_conv1d.weight", torch.ones(32, 4)),
            ):
                load_mistral5_block_weight(
                    block=block,
                    block_prefix="model.language_model.layers.4",
                    subkey=subkey,
                    loaded_weight=tensor,
                    params_dict=params,
                    loaded=loaded,
                    partial_tracker=tracker,
                    is_mtp=True,
                )
        self.assertIn("model.language_model.layers.4.mixer.in_proj.weight", loaded)
        self.assertIn("model.language_model.layers.4.mixer.conv1d.weight", loaded)
        self.assertIn("model.language_model.layers.4.mixer.out_proj.weight", loaded)

    def test_gdp_native_shapes_are_rejected_before_w3_slicing(self):
        """Malformed GDP tensors fail on shape, not on broadcast or truncation.

        Real shapes are v_conv1d [4608, 4] / wq [3072, 3072] / A_log [24]; at tiny
        dims the same traps are [48, 1] (broadcasts over the kernel dim), [32, 1]
        (broadcasts into the hidden dim) and [5] (truncated to 24 rows by the
        num_householder=1 slice).
        """
        cfg = _tiny_config()
        malformed = (
            ("layers.0.attention.v_conv1d.weight", (48, 1)),  # singleton kernel
            ("layers.0.attention.q_conv1d.weight", (32, 5)),  # wrong kernel
            ("layers.0.attention.k_conv1d.weight", (96, 4, 1)),  # wrong rank
            ("layers.0.attention.wq.weight", (32, 1)),  # singleton hidden dim
            ("layers.0.attention.wv.weight", (96, 32)),  # oversize rows
            ("layers.0.attention.wk.weight", (64, 32)),  # short rows
            ("layers.0.attention.w_beta.weight", (12, 1)),
            ("layers.0.attention.decay.A_log", (5,)),  # would be truncated
            ("layers.0.attention.decay.dt_bias", (8,)),
            ("layers.0.attention.o_norm.weight", (24,)),
            ("layers.0.attention.wo_gate.weight", (17, 32)),
        )
        for name, shape in malformed:
            with self.subTest(tensor=name), self.assertRaises(KeyError):
                self._loaded_model(
                    cfg, replace=[(name, torch.zeros(shape, dtype=torch.bfloat16))]
                )

    def test_guard_uses_the_real_nano_gdp_widths(self):
        """The reviewer's exact tensors, at NemoChonk dimensions (TP1)."""
        from sglang.srt.models.mistral5 import (
            _copy_gdp_shard,
            _require_gdp_native_shape,
        )

        valid = {
            "v_conv1d": torch.zeros(4608, 4),
            "k_conv1d": torch.zeros(9216, 4),
            "q_conv1d": torch.zeros(3072, 4),
            "wq": torch.zeros(3072, 3072),
            "wv": torch.zeros(4608, 3072),
            "wk": torch.zeros(9216, 3072),
            "wo_gate": torch.zeros(1536, 3072),
            "w_beta": torch.zeros(72, 3072),
            "w_decay": torch.zeros(24, 3072),
            "A_log": torch.zeros(24),
            "o_norm": torch.zeros(1536),
        }
        rows = {"v_conv1d": 4608, "wq": 3072, "A_log": 24, "o_norm": 1536}
        for name, tensor in valid.items():
            tail = () if tensor.ndim == 1 else (tensor.shape[1],)
            _require_gdp_native_shape(
                name, tensor, rows.get(name, tensor.shape[0]), tail, 1
            )
        # Broadcast traps: right rows, wrong trailing dim.
        for name, tensor, tail in (
            ("v_conv1d", torch.zeros(4608, 1), (4,)),
            ("wq", torch.zeros(3072, 1), (3072,)),
            ("w_beta", torch.zeros(72, 1), (3072,)),
        ):
            with self.subTest(trailing=name), self.assertRaises(KeyError):
                _require_gdp_native_shape(name, tensor, tensor.shape[0], tail, 1)
        # Truncation trap: A_log with one extra row survives the num_householder=1
        # slice as 24 rows, so it has to fail on the native shape.
        with self.assertRaises(KeyError):
            _require_gdp_native_shape("A_log", torch.zeros(25), 24, (), 1)
        # And a shard that no longer matches its destination cannot be written.
        destination = torch.zeros(1536, 3072)
        with self.assertRaises(KeyError):
            _copy_gdp_shard(destination, torch.ones(1536, 1), "wo_gate")
        self.assertTrue(torch.eq(destination, 0).all())
        _copy_gdp_shard(destination, torch.ones(1536, 3072), "wo_gate")
        self.assertTrue(torch.eq(destination, 1).all())

    def test_destination_shape_is_required_even_if_the_lane_slices_differently(self):
        """A lane that hands back a broadcastable shard must not be able to write."""

        def column_slicer(
            loaded_weight,
            *,
            global_heads,
            num_householder,
            tp_rank,
            tp_size,
            checkpoint_is_head_major=True,
        ):
            return loaded_weight[:, :1]

        cfg = _tiny_config()
        weights = _synthetic_weights(cfg, quantized=True, draft=False)
        with self.assertRaises(KeyError) as ctx, _lane_fakes(
            **{
                LANE_MODULES[1]: {
                    "Mistral5GDPMixer": _FakeGDPMixer,
                    "gdp_in_proj_blocks": lambda cfg: [],
                    "_slice_gdp_head_major": column_slicer,
                }
            }
        ):
            model = Mistral5ForCausalLM(config=cfg, quant_config=object())
            model.load_weights(iter(weights))
        self.assertIn("sliced to", str(ctx.exception))

    def test_malformed_gdp_tensor_writes_nothing(self):
        cfg = _tiny_config()
        with self.assertRaises(KeyError), _lane_fakes():
            model = Mistral5ForCausalLM(config=cfg, quant_config=object())
            for param in model.parameters():
                param.data.zero_()
            weights = [
                (
                    n,
                    (
                        torch.zeros((48, 1), dtype=torch.bfloat16)
                        if n == "layers.0.attention.v_conv1d.weight"
                        else torch.ones_like(t)
                    ),
                )
                for n, t in _synthetic_weights(cfg, quantized=True, draft=False)
            ]
            model.load_weights(iter(weights))
        mixer = model.model.language_model.layers[0].mixer
        v_all = cfg.gdp_num_householder * mistral5_gdp_value_dim(cfg)
        self.assertTrue(torch.eq(mixer.conv1d.weight.data[:v_all], 0).all())
        self.assertIsNone(
            model.model.language_model.layers[0].residual_connection._buffers[
                "_read_weight"
            ],
            "finalize_weights ran on a rejected checkpoint",
        )

    # (subkey, malformed shape, correct shape) straight from review 3, at the real
    # NemoChonk-Nano dims: hidden 3072, head_dim 256, 16 q / 1 kv heads,
    # 512 experts, latent 768, expert intermediate 4096, dense 12288.
    NANO_MALFORMED = (
        ("attention.wq.qscale_weight", (4097, 96), (4096, 96)),
        ("attention.wk.weight", (257, 3072), (256, 3072)),
        ("attention.wv.weight", (256, 3073), (256, 3072)),
        ("attention.wo.weight", (3072, 4097), (3072, 4096)),
        ("attention.wo.qscale_weight", (3072, 129), (3072, 128)),
        ("attention.indexer.wq_b.qscale_weight", (513, 96), (512, 96)),
        ("attention.indexer.k_norm.weight", (129,), (128,)),
        ("experts.0.w1.weight", (4095, 384), (4096, 384)),
        ("experts.511.w1.weight_scale", (4095, 24), (4096, 24)),
        ("experts.0.w2.weight", (768, 2047), (768, 2048)),
        ("experts.511.w2.weight_scale", (768, 127), (768, 128)),
        ("shared_experts.w1.qscale_weight", (4096, 97), (4096, 96)),
        ("shared_experts.w2.qscale_weight", (3072, 129), (3072, 128)),
        ("ffn.ffn.w1.weight", (12289, 3072), (12288, 3072)),
        ("ffn.ffn.w2.weight", (3072, 12287), (3072, 12288)),
        ("gate.weight", (512, 3073), (512, 3072)),
        ("router_biases", (513,), (512,)),
        ("routed_expert_norm.weight", (769,), (768,)),
        ("routed_expert_down_proj.weight", (768, 3071), (768, 3072)),
        ("routed_expert_up_proj.weight", (3072, 767), (3072, 768)),
        ("shortcut_moe_reader.read_logit", (4,), (3,)),
        ("ffn_connection.writer.write_logit", (2,), (3,)),
        ("ffn_norm.weight", (3071,), (3072,)),
    )

    def test_native_shape_table_at_real_nano_dims(self):
        """W1 rejects the malformed cases (and kin) on shape alone.

        The tensors are meta: the gate only reads ``.shape``, and the real-dim
        matrices would otherwise cost ~3 GiB of pointless zeroing per case.
        """
        from sglang.srt.models.mistral5 import _require_native_shape

        text = self._nano_config().get_text_config()

        def meta(shape):
            return torch.empty(shape, device="meta")

        for subkey, bad, good in self.NANO_MALFORMED:
            with self.subTest(subkey=subkey, bad=bad):
                with self.assertRaises(KeyError) as ctx:
                    _require_native_shape(text, "layers.5", subkey, meta(bad))
                self.assertIn(str(tuple(good)), str(ctx.exception))
            _require_native_shape(text, "layers.5", subkey, meta(good))
        # Embeddings/head must use the unpadded vocab, not the padded destination
        # rows, and must not broadcast from a single column.
        for subkey, bad in (
            ("tok_embeddings.weight", (262144, 1)),
            ("tok_embeddings.weight", (262145, 3072)),
            ("output.weight", (262144, 3071)),
        ):
            with self.subTest(embedding=subkey), self.assertRaises(KeyError):
                _require_native_shape(text, "checkpoint", subkey, meta(bad))
        for subkey in ("tok_embeddings.weight", "output.weight"):
            _require_native_shape(text, "checkpoint", subkey, meta((262144, 3072)))
        # The GDP output projection is the checkpoint's own (hidden, value_dim)
        # matrix, so it is gated like every other tensor -- and at its own width,
        # not the DSA one. Every deviation the review reproduced is refused.
        gdp_wo = (3072, 1536)
        for bad in (
            (3072, 1537),
            (3072, 1535),
            (3072, 1),
            (3073, 1536),
            (1536, 3072),
            (1536,),
            (3072, 4096),  # the DSA width must not pass on a GDP block
            (1, 1, 1),
        ):
            with self.subTest(gdp_wo=bad), self.assertRaises(KeyError):
                _require_native_shape(
                    text,
                    "layers.0",
                    "attention.wo.weight",
                    meta(bad),
                    gdp_attention=True,
                )
        _require_native_shape(
            text,
            "layers.0",
            "attention.wo.weight",
            meta(gdp_wo),
            gdp_attention=True,
        )
        self.assertNotEqual(
            _expected_native_shape(text, "attention.wo.weight", gdp_attention=True),
            _expected_native_shape(text, "attention.wo.weight"),
        )
        # The rest of a GDP block's attention names are head-major, householder
        # tensors: those are the mixer's business, not this table's.
        for subkey in self.GDP_DELEGATED:
            self.assertIsNone(
                _expected_native_shape(text, subkey, gdp_attention=True), subkey
            )

    def test_gdp_output_projection_is_gated_per_occurrence(self):
        """Mutate exactly one ``attention.wo.weight`` at a time.

        The class-name fold used above turns both attention families into
        ``layers.L.attention.wo.weight``, so a GDP tensor that slips through can hide
        behind the DSA block's rejection of the same name. Here one physical GDP block
        and one physical DSA block are corrupted separately, each with its own width in
        the error, and the GDP block's output projection carries a loader that fails the
        test if the generic path is reached at all: the rejection must be W1's, before
        any write, before coverage and before finalize.
        """
        from sglang.srt.configs.mistral5 import (
            ATTENTION_LAYER_TYPES,
            mistral5_gdp_value_dim,
        )

        cfg = _tiny_config()
        gdp_idx = next(i for i, t in enumerate(cfg.layer_types) if t in GDP_LAYER_TYPES)
        dsa_idx = next(
            i for i, t in enumerate(cfg.layer_types) if t in ATTENTION_LAYER_TYPES
        )
        hidden, value_dim = cfg.hidden_size, mistral5_gdp_value_dim(cfg)
        q_dim = cfg.num_attention_heads * cfg.head_dim
        self.assertNotEqual(value_dim, q_dim)  # the two widths must be tellable apart

        cases = (
            ("mixer", gdp_idx, (hidden, value_dim)),
            ("self_attn", dsa_idx, (hidden, q_dim)),
        )
        for attr, idx, good in cases:
            target = f"model.language_model.layers.{idx}.{attr}.out_proj.weight"
            if attr == "self_attn":
                target = target.replace(".out_proj.", ".o_proj.")
            ckpt_id = cfg.ckpt_layer_ids[idx]
            name = f"layers.{ckpt_id}.attention.wo.weight"
            malformed = [
                torch.zeros(good[0], good[1] + 1),  # one stray column
                torch.zeros(good[0], good[1] - 1),  # one missing column
                torch.zeros(good[0], 1),  # broadcastable trailing dim
                torch.zeros(good[1], good[0]),  # transposed
                torch.zeros(good[0] + 1, good[1]),  # long rows
                torch.zeros(good[0]),  # wrong rank
                torch.zeros(good[0], 1, 1),  # wrong rank
            ]
            for tensor in malformed:
                if tuple(tensor.shape) == good:
                    continue  # a square projection cannot be "transposed"
                with self.subTest(block=attr, shape=tuple(tensor.shape)):
                    calls: list = []
                    reports: list = []
                    with _lane_fakes(), mock.patch(
                        "sglang.srt.models.mistral5.warn_unloaded_params",
                        lambda *a: reports.append(a),
                    ):
                        model = Mistral5ForCausalLM(config=cfg, quant_config=object())
                        for param in model.parameters():
                            param.data.zero_()
                        destination = dict(model.named_parameters())[target]
                        # A pure recorder that writes verbatim: reaching it with a
                        # malformed tensor shows up as a reshape error, not a pass.
                        destination.weight_loader = _recording_loader(calls)
                        weights = [
                            (n, tensor if n == name else t)
                            for n, t in _synthetic_weights(
                                cfg, quantized=True, draft=True
                            )
                        ]
                        with self.assertRaises(KeyError) as ctx:
                            model.load_weights(iter(weights))
                    message = str(ctx.exception)
                    self.assertIn("must be", message)
                    self.assertIn(str(tuple(good)), message, "wrong width in the error")
                    self.assertIn(f"layers.{idx}", message, "wrong block in the error")
                    self.assertEqual(calls, [], "the generic loader ran anyway")
                    self.assertFalse(
                        bool(destination.data.ne(0).any()), "tensor written"
                    )
                    self.assertEqual(reports, [], "coverage reported after rejection")
                    self.assertIsNone(
                        model.model.language_model.residual_readout._buffers[
                            "_read_weight"
                        ],
                        "finalize_weights ran after rejection",
                    )
        # Control: the recorder is on the live path, so the assertions above cannot
        # pass because the target was never reached.
        reports: list = []
        gdp_calls: list = []
        with _lane_fakes(), mock.patch(
            "sglang.srt.models.mistral5.warn_unloaded_params",
            lambda *a: reports.append(a),
        ):
            model = Mistral5ForCausalLM(config=cfg, quant_config=object())
            gdp_target = dict(model.named_parameters())[
                f"model.language_model.layers.{gdp_idx}.mixer.out_proj.weight"
            ]
            gdp_target.weight_loader = lambda *a, **k: gdp_calls.append(
                tuple(a[1].shape)
            )
            model.load_weights(
                iter(_synthetic_weights(cfg, quantized=True, draft=True))
            )
        self.assertEqual([(hidden, value_dim)], gdp_calls)
        self.assertEqual(len(reports), 1)

        # The MTP draft reuses the public mapper with a partial tracker and no
        # coverage object, so the config-derived gate never runs there: the GDP
        # branch must reject a malformed output projection on its own.
        from sglang.srt.models.mistral5 import load_mistral5_block_weight

        target = f"model.language_model.layers.{gdp_idx}.mixer.out_proj.weight"
        with _lane_fakes():
            model = Mistral5ForCausalLM(config=cfg, quant_config=object())
            params = dict(model.named_parameters())
            for param in params.values():
                param.data.zero_()
            block = model.model.language_model.layers[gdp_idx]
            with self.assertRaises(KeyError):
                load_mistral5_block_weight(
                    block=block,
                    block_prefix=f"model.language_model.layers.{gdp_idx}",
                    subkey="attention.wo.weight",
                    loaded_weight=torch.ones(
                        hidden, value_dim + 1, dtype=torch.bfloat16
                    ),
                    params_dict=params,
                    loaded=set(),
                    partial_tracker={},
                )
            self.assertFalse(bool(params[target].data.ne(0).any()), "tensor written")
            loaded: set = set()
            load_mistral5_block_weight(
                block=block,
                block_prefix=f"model.language_model.layers.{gdp_idx}",
                subkey="attention.wo.weight",
                loaded_weight=torch.ones(hidden, value_dim, dtype=torch.bfloat16),
                params_dict=params,
                loaded=loaded,
                partial_tracker={},
            )
            self.assertEqual(loaded, {target})

    def test_module_internal_suffixes_are_not_native_keys(self):
        """Rename one real ``qscale_weight`` key instead of adding a duplicate.

        ``weight_scale_inv`` is the destination's own parameter name on a Nano-linear, so
        renaming a checkpoint key to ``attention.wo.weight_scale_inv`` (or the ``wq`` /
        ``indexer.wq_b`` siblings) at the matching width left the shape gate nothing to
        say: the linear branch looked the name up, let the generic loader narrow axis 1,
        credited the target and finalized -- a complete bad load. ``weight`` and
        ``qscale_weight`` are the only native linear suffixes, enforced before the lookup.
        """
        from sglang.srt.configs.mistral5 import ATTENTION_LAYER_TYPES

        cfg = _tiny_config()
        dsa_idx = next(
            i for i, t in enumerate(cfg.layer_types) if t in ATTENTION_LAYER_TYPES
        )
        cid = cfg.ckpt_layer_ids[dsa_idx]
        hidden = cfg.hidden_size
        q_rows = cfg.num_attention_heads * cfg.head_dim
        idx_rows = cfg.index_n_heads * cfg.index_head_dim
        block = f"model.language_model.layers.{dsa_idx}"
        # (real checkpoint key, module-internal name it was renamed to, alias shape)
        aliases = (
            (
                f"layers.{cid}.attention.wo.qscale_weight",
                f"{block}.self_attn.o_proj.weight_scale_inv",
                (hidden, q_rows // 32),
            ),
            (
                f"layers.{cid}.attention.wq.qscale_weight",
                f"{block}.self_attn.qkv_proj.weight_scale_inv",
                (q_rows, hidden // 32),
            ),
            (
                f"layers.{cid}.attention.indexer.wq_b.qscale_weight",
                f"{block}.self_attn.indexer.wq_b.weight_scale_inv",
                (idx_rows, hidden // 32),
            ),
        )
        for real, target, shape in aliases:
            alias_key = f"{real.rsplit('.', 1)[0]}.weight_scale_inv"
            for bad in (shape, (shape[0], shape[1] + 1)):  # exact size, then overwide
                with self.subTest(key=alias_key, shape=bad):
                    calls: list = []
                    reports: list = []
                    weights, renamed = [], False
                    for n, t in _synthetic_weights(cfg, quantized=True, draft=True):
                        if n == real and not renamed:
                            weights.append(
                                (alias_key, torch.zeros(bad, dtype=torch.float32))
                            )
                            renamed = True
                        else:
                            weights.append((n, t))
                    self.assertTrue(renamed, real)
                    with _lane_fakes(), mock.patch(
                        "sglang.srt.models.mistral5.warn_unloaded_params",
                        lambda *a: reports.append(a),
                    ):
                        model = Mistral5ForCausalLM(config=cfg, quant_config=object())
                        params = dict(model.named_parameters())
                        self.assertIn(target, params, real)
                        for param in params.values():
                            param.data.zero_()
                        params[target].weight_loader = _recording_loader(calls)
                        with self.assertRaises(KeyError) as ctx:
                            model.load_weights(iter(weights))
                    message = str(ctx.exception)
                    self.assertIn("suffix", message)
                    self.assertIn("weight_scale_inv", message)
                    self.assertEqual(calls, [], "the generic loader ran anyway")
                    self.assertFalse(bool(params[target].data.ne(0).any()), "written")
                    self.assertEqual(reports, [], "coverage reported after rejection")
                    self.assertIsNone(
                        model.model.language_model.residual_readout._buffers[
                            "_read_weight"
                        ],
                        "finalize_weights ran after rejection",
                    )
        # Control: the native key still loads, credits its scale and finalizes.
        reports: list = []
        with _lane_fakes(), mock.patch(
            "sglang.srt.models.mistral5.warn_unloaded_params",
            lambda *a: reports.append(a),
        ):
            model = Mistral5ForCausalLM(config=cfg, quant_config=object())
            params = dict(model.named_parameters())
            scale = f"{block}.self_attn.o_proj.weight_scale_inv"
            for param in params.values():
                param.data.zero_()
            model.load_weights(
                iter(_synthetic_weights(cfg, quantized=True, draft=True))
            )
        self.assertEqual(len(reports), 1)
        self.assertTrue(
            bool(params[scale].data.ne(0).any()), "native qscale not loaded"
        )

    def test_loader_rejects_malformed_native_shapes_without_writing(self):
        """One malformed tensor per checkpoint tensor class, loaded with permissive
        doubles: W1's own gate must reject every shape class before the
        destination's weight loader runs, before coverage credits the target, and
        before ``finalize_weights()`` turns zeros into a bootable model.
        """
        from sglang.srt.configs.mistral5 import ATTENTION_LAYER_TYPES
        from sglang.srt.models.mistral5 import _expected_native_shape

        cfg = _tiny_config()
        by_id = dict(zip(cfg.ckpt_layer_ids, cfg.layer_types))
        top_level = (
            "tok_embeddings.weight",
            "norm.weight",
            "wide_residual_readout.read_logit",
            "output.weight",
        )
        # One representative per tensor class of the real layout (indices folded).
        classes: dict = {}
        for name in checkpoint_names(cfg, quantized=True, draft=False, vision_layers=0):
            classes.setdefault(normalize_key(name), name)
        self.assertGreater(len(classes), 25)
        # The MTP draft block reuses this mapping with a partial tracker and no
        # coverage object (mistral5_mtp owns its strictness), so it is absent here.
        for draft in [k for k in classes if k.startswith("mtp")]:
            del classes[draft]

        checked = 0
        for name in sorted(classes):
            rep = classes[name]
            sub = rep.split(".", 2)[2] if rep.startswith("layers.") else rep
            gdp = (
                by_id.get(int(rep.split(".")[1]), "") in GDP_LAYER_TYPES
                if rep.startswith("layers.")
                else False
            )
            expected = _expected_native_shape(cfg, sub, gdp_attention=gdp)
            malformed = [torch.zeros(1)]
            if expected and len(expected) == 2:
                malformed.append(torch.zeros(expected[0] + 1, expected[1]))  # long rows
                malformed.append(
                    torch.zeros(expected[0], expected[1] + 1)
                )  # long width
                malformed.append(torch.zeros(*expected, 1))  # an extra dim
                if expected[1] != 1:
                    # A 1x32 scale of a 32-wide hidden dim genuinely is [rows, 1],
                    # so a singleton trailing dim is only a fault at wider sizes.
                    malformed.append(torch.zeros(expected[0], 1))  # broadcastable
            elif expected and len(expected) == 1:
                malformed.append(torch.zeros(expected[0] + 1))
                malformed.append(torch.zeros(1, 1))
            elif gdp and sub.startswith("attention."):
                # Head-major mixer tensors get their widths from the mixer's own
                # slices, so a plainly wrong rank stands in for a wrong width.
                malformed.append(torch.zeros(1, 1))
            for tensor in malformed:
                with self.subTest(tensor=name, shape=tuple(tensor.shape)):
                    with self.assertRaises(KeyError) as ctx, _lane_fakes():
                        model = Mistral5ForCausalLM(config=cfg, quant_config=object())
                        weights = [
                            (
                                n,
                                tensor if normalize_key(n) == name else t,
                            )
                            for n, t in _synthetic_weights(
                                cfg, quantized=True, draft=True
                            )
                        ]
                        model.load_weights(iter(weights))
                    self.assertIn("must be", str(ctx.exception))
                    self.assertIsNone(
                        model.model.language_model.residual_readout._buffers[
                            "_read_weight"
                        ],
                        f"{name}: finalize_weights ran after the rejection",
                    )
                    checked += 1
        self.assertGreater(checked, 60)
        for name in top_level:
            self.assertIn(name, classes)
        # Sanity: the class list covers both attention families and both MLPs.
        families = {
            by_id[int(n.split(".")[1])] if n.startswith("layers.") else "top-level"
            for n in classes.values()
        }
        self.assertTrue(set(families) & set(GDP_LAYER_TYPES), families)
        self.assertTrue(set(families) & set(ATTENTION_LAYER_TYPES), families)
        self.assertIn("mlp", families)

    def test_loader_fails_closed_on_omitted_components(self):
        """Every shard, expert slice and projection is required, not best effort."""
        cfg = _tiny_config()
        omissions = (
            ["layers.3.experts.1.w2.weight_scale"],  # one expert scale slice
            ["layers.3.experts.0.w1.weight"],  # one expert weight slice
            ["layers.3.attention.wk.qscale_weight"],  # one QKV scale shard
            ["layers.3.attention.wk.weight"],  # one QKV weight shard
            ["layers.0.attention.wq.weight"],  # one GDP in_proj projection
            ["layers.0.attention.k_conv1d.weight"],  # one GDP conv projection
            ["layers.0.attention.o_norm.weight"],  # mixer output norm
            ["output.weight"],  # LM head
            ["wide_residual_readout.read_logit"],  # final readout
            ["layers.3.routed_expert_norm.weight"],  # latent norm
            ["layers.3.shared_experts.w1.qscale_weight"],  # shared-expert scale
        )
        for omit in omissions:
            with self.subTest(omit=omit[0]), self.assertRaises(ValueError):
                self._loaded_model(cfg, omit=omit)

    def test_loader_rejects_duplicate_out_of_range_and_unknown_expert_parts(self):
        cfg = _tiny_config()
        with self.subTest("duplicate qkv shard"), self.assertRaises(KeyError):
            self._loaded_model(
                cfg,
                extra=[
                    (
                        "layers.3.attention.wq.weight",
                        torch.ones(32, 32, dtype=torch.bfloat16),
                    )
                ],
            )
        with self.subTest("expert id out of range"), self.assertRaises(KeyError):
            self._loaded_model(
                cfg,
                extra=[
                    (
                        f"layers.3.experts.{cfg.n_routed_experts}.w1.weight",
                        torch.ones(cfg.moe_intermediate_size, cfg.moe_latent_size // 2),
                    )
                ],
            )
        # Only w1 (up) and w2 (down) exist on these FFNs; w3 must not be aliased.
        with self.subTest("w3 rejected"), self.assertRaises(KeyError):
            self._loaded_model(
                cfg,
                extra=[
                    (
                        "layers.3.shared_experts.w3.weight",
                        torch.ones(cfg.moe_intermediate_size, cfg.hidden_size),
                    )
                ],
            )

    def test_native_qscale_never_drops_silently(self):
        cfg = _tiny_config()
        weights = _synthetic_weights(cfg, quantized=True, draft=False)
        with self.assertRaises(KeyError) as ctx, _lane_fakes():
            model = Mistral5ForCausalLM(config=cfg, quant_config=object())
            del model.model.language_model.layers[3].self_attn.qkv_proj.weight_scale_inv
            model.load_weights(iter(weights))
        self.assertIn("weight_scale_inv", str(ctx.exception))

    def test_native_format_checkpoint_selects_the_mistral_parser(self):
        """params.json without a config.json view must route to the Mistral parser."""
        # Name path: no filesystem or hub access needed.
        self.assertTrue(is_mistral_model("mistralai/NemoChonk-Nano-95B-A7B-Preview"))
        self.assertFalse(is_mistral_model("Qwen/Qwen3-Next-80B-A3B-Instruct"))
        with tempfile.TemporaryDirectory() as tmp:
            only_params = Path(tmp) / "nano-95b-preview"
            only_params.mkdir()
            (only_params / "params.json").write_text("{}")
            (only_params / "consolidated-00001-of-00004.safetensors").write_text("")
            self.assertTrue(is_mistral_model(only_params))

            hf_view = Path(tmp) / "some-95b-preview"
            hf_view.mkdir()
            (hf_view / "params.json").write_text("{}")
            (hf_view / "config.json").write_text("{}")
            (hf_view / "model-00001-of-00002.safetensors").write_text("")
            self.assertFalse(is_mistral_model(hf_view))

    def test_local_layout_beats_the_mistral5_name_hint(self):
        """The Mistral5/NemoChonk name shortcut must not outrank the layout.

        A checkpoint dir with a ``config.json`` and no ``params.json`` that merely
        sits under a ``mistral5-*``/``NemoChonk-*`` parent is an HF checkpoint: on
        the name hint alone both loaders used to go looking for a params.json that
        is not there (QA W1 regression, CPU only, no hub access).
        """
        from sglang.srt.utils.hf_transformers import config as hf_config
        from sglang.srt.utils.hf_transformers import mistral_utils as mu
        from sglang.srt.utils.hf_transformers import processor as hf_processor

        def no_mistral_loader(module):
            # Reaching the params.json parser at all is the failure mode; the
            # AutoProcessor sentinel below is the other loader boundary, so
            # whichever message comes back names the route the call site took.
            return mock.patch.object(
                module, "load_mistral_config", side_effect=AssertionError("params.json")
            )

        with tempfile.TemporaryDirectory() as tmp:
            for parent in (
                "mistral5-comparison",
                "NemoChonk-comparison",
                "MISTRAL5-Comparison",
            ):
                model = Path(tmp) / parent / "Flash-Next"
                model.mkdir(parents=True)
                (model / "config.json").write_text(
                    json.dumps(
                        {
                            "model_type": "llama",
                            "architectures": ["LlamaForCausalLM"],
                        }
                    )
                )
                (model / "tokenizer.json").write_text("{}")
                with self.subTest(parent=parent):
                    self.assertFalse(is_mistral_model(model))
                    with no_mistral_loader(hf_config):
                        self.assertEqual(
                            hf_config.get_config(str(model), False).model_type, "llama"
                        )
                    with no_mistral_loader(hf_processor), mock.patch.object(
                        hf_processor, "AutoProcessor"
                    ) as auto_processor:
                        auto_processor.from_pretrained.side_effect = AssertionError(
                            "hf-processor"
                        )
                        with self.assertRaises(AssertionError) as ctx:
                            hf_processor.get_processor(str(model))
                        self.assertEqual(str(ctx.exception), "hf-processor")

                # Native (params.json + tekken.json, no config.json) still selects
                # the Mistral parser, under a Mistral5-named *and* a neutral parent.
                native = Path(tmp) / parent / "Heretic"
                native.mkdir()
                (native / "params.json").write_text("{}")
                (native / "tekken.json").write_text("{}")
                with self.subTest(native=parent):
                    self.assertTrue(is_mistral_model(native))
            neutral = Path(tmp) / "some-checkpoint" / "Heretic"
            neutral.mkdir(parents=True)
            (neutral / "params.json").write_text("{}")
            (neutral / "tekken.json").write_text("{}")
            self.assertTrue(is_mistral_model(neutral))

            # A name-only remote id is decided by the name, with no hub probe.
            with mock.patch.object(
                mu, "_cached_file_exists", side_effect=AssertionError("hub")
            ), mock.patch.object(
                mu, "_remote_file_exists", side_effect=AssertionError("hub")
            ):
                self.assertTrue(
                    is_mistral_model("mistralai/NemoChonk-Nano-95B-A7B-Preview")
                )
                self.assertTrue(is_mistral_model("mistralai/Mistral5-Flash-Preview"))

    def test_wide_residual_read_write_matches_reference_math(self):
        """Y_k = gamma_k * X_k + 2 * sigmoid(w_k) * U, read = sum_k sigmoid(r_k) * X_k."""
        cfg = _tiny_config(hidden_size=8)
        conn = Mistral5WideResidualConnection(cfg)
        conn.read_logit.data.copy_(torch.linspace(-1.0, 1.0, 3))
        conn.write_logit.data.copy_(torch.linspace(-2.0, 2.0, 3))
        conn.retention_logit.data.copy_(torch.linspace(0.5, -0.5, 3))
        conn.refresh_cached_weights()
        self.assertTrue(
            torch.allclose(conn.write_weight, 2 * torch.sigmoid(conn.write_logit))
        )
        self.assertTrue(
            torch.allclose(
                conn.retention,
                1
                - cfg.wide_residual_retention_max_forget
                * torch.sigmoid(-conn.retention_logit),
            )
        )

        streams = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3 * 8)
        update = torch.full((2, 8), 3.0)
        extra = torch.full((2, 8), -1.5)
        written = conn.write(streams, update, extra_update=extra)
        expected = (
            streams.view(2, 3, 8) * conn.retention.view(1, 3, 1)
            + (update + extra).unsqueeze(1) * conn.write_weight.view(1, 3, 1)
        ).view(2, 3 * 8)
        self.assertTrue(torch.allclose(written, expected))
        # A folded routed+shared update is one write across all three streams.
        self.assertTrue(torch.allclose(conn.write(streams, update + extra), written))

        read = conn.read(written)
        self.assertEqual(read.shape, (2, 8))
        self.assertTrue(
            torch.allclose(
                read,
                (written.view(2, 3, 8) * conn.read_weight.view(1, 3, 1)).sum(1),
            )
        )
        # The shortcut-MoE reader and the final readout are the same 3-stream read.
        readout = Mistral5WideResidualRead(cfg)
        readout.logit.data.copy_(conn.read_logit.data)
        readout.refresh_cached_weights()
        self.assertTrue(torch.allclose(readout(written), read))

    def test_tp2_residual_dispatch_does_not_lease_routed_overlap(self):
        """TP2 residual lanes are eligible without a routed side stream."""
        from sglang.srt.layers.attention import mistral5_gdp_backend as backend
        from sglang.srt.layers.attention import mistral5_wide_residual as wide
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        config = self._nano_config().get_text_config()
        # The setUp launch already supplies rank 0 and plain sibling sizes.
        with get_parallel().config.override(tp_size=2), get_parallel().override(
            tp_size=2, attn_tp_size=2, world_size=2, pp_size=1
        ), mock.patch.multiple(
            mistral5,
            is_sm120=lambda: True,
            get_stream=lambda name: self.fail("TP2 leased a routed side stream"),
        ), mock.patch.object(
            torch, "get_default_dtype", return_value=torch.bfloat16
        ), mock.patch.object(
            torch.cuda,
            "current_stream",
            lambda *args: SimpleNamespace(device=_CUDA0),
        ), mistral5.get_spec().override(
            speculative_draft_model_path=mistral5.get_model().model_path,
            speculative_draft_model_revision=mistral5.get_model().revision,
        ), _lane_fakes():
            for name in ("_native_tp2_topology", "_native_tp2_config"):
                setattr(sys.modules[LANE_MODULES[1]], name, getattr(backend, name))
            self.assertIsNone(mistral5._routed_side_stream(config))
            with torch.device("meta"):
                model = mistral5.Mistral5TextModel(config, object(), prefix="")
            layers = model.layers
            shortcut = next(
                layer
                for layer in layers
                if isinstance(layer, mistral5.Mistral5ShortcutMoELayer)
            )
            single = next(
                layer
                for layer in layers
                if isinstance(layer, mistral5.Mistral5SingleBranchLayer)
            )
            self.assertTrue(shortcut._wide_native_draft)

            prefill = SimpleNamespace(forward_mode=ForwardMode.EXTEND, spec_info=None)
            prefill_streams = SimpleNamespace(
                device=_CUDA0, shape=(64, 3 * config.hidden_size)
            )
            for layer in (single, shortcut):
                self.assertIs(
                    layer._wide_residual_prefill_lane(prefill, prefill_streams), wide
                )

            verify = SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_algorithm=SpeculativeAlgorithm.EAGLE,
                spec_info=SimpleNamespace(
                    draft_token_num=2, topk=1, ragged_verify_layout=None
                ),
                batch_size=1,
            )
            verify_streams = SimpleNamespace(
                device=_CUDA0, shape=(2, 3 * config.hidden_size)
            )
            self.assertIs(shortcut._wide_residual_lane(verify, 2), wide)
            self.assertIsNone(shortcut.alt_stream)
            self.assertIsNone(shortcut._routed_overlap_stream(verify_streams, verify))

    def test_loader_rejects_tensors_it_does_not_know(self):
        cfg = _tiny_config()
        with self.subTest("unknown mixer tensor"), self.assertRaises(KeyError):
            self._loaded_model(
                cfg,
                draft=False,
                extra=[("layers.0.attention.mystery.weight", torch.ones(1))],
            )
        # A checkpoint layer index outside ckpt_layer_ids is a hard error too: the
        # pattern collapses slots, so a stray index means a wrong block map.
        stray_slot = max(set(range(cfg.raw_num_layers)) - set(cfg.ckpt_layer_ids))
        with self.subTest("stray checkpoint layer index"), self.assertRaises(KeyError):
            self._loaded_model(
                cfg,
                draft=False,
                extra=[(f"layers.{stray_slot}.gate.weight", torch.ones(4, 32))],
            )

    def _tiny_vlm_config(self, *, language_model_only: bool):
        from sglang.srt.configs.mistral5 import Mistral5Config

        cfg = Mistral5Config(
            text_config=_tiny_config().to_dict(),
            vision_config={
                "model_type": "pixtral",
                "hidden_size": 32,
                "num_channels": 3,
                "image_size": 28,
                "max_image_size": 28,
                "patch_size": 14,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "rope_theta": 10000.0,
                "image_token_id": 10,
                "spatial_merge_size": 2,
                "mm_projector_id": "patch_merge",
                "add_pre_mm_projector_layer_norm": True,
                "adapter_bias": False,
            },
        )
        if language_model_only:
            # What --json-model-override-args '{"language_model_only":true}'
            # produces on this base (get_config applies model_override_args).
            cfg.update({"language_model_only": True})
        return cfg

    def test_language_model_only_builds_no_vision_tower(self):
        cfg = self._tiny_vlm_config(language_model_only=True)
        with _lane_fakes():
            model = Mistral5ForConditionalGeneration(config=cfg, quant_config=object())
        self.assertFalse(model.has_vision)
        self.assertIsNone(getattr(model, "vision_encoder", None))
        params = dict(model.named_parameters())
        self.assertFalse([n for n in params if n.startswith(MISTRAL5_VISION_PREFIXES)])

        # The checkpoint's vision tensors must be skipped, not mapped or fatal.
        weights = _synthetic_weights(cfg.get_text_config(), quantized=True, draft=True)
        weights += [
            ("vision_encoder.ln_pre.weight", torch.ones(32)),
            ("vision_encoder.patch_conv.weight", torch.ones(32, 3, 14, 14)),
            (
                "vision_encoder.transformer.layers.0.attention.wq.weight",
                torch.ones(32, 32),
            ),
            ("patch_merger.merging_layer.weight", torch.ones(32, 128)),
            ("pre_mm_projector_norm.weight", torch.ones(32)),
            ("vision_language_adapter.w_in.weight", torch.ones(32, 32)),
        ]
        with _lane_fakes():
            model.load_weights(iter(weights))
        self.assertEqual(sorted(params), sorted(dict(model.named_parameters())))

    def test_vision_tower_params_are_reachable_by_checkpoint_name(self):
        cfg = self._tiny_vlm_config(language_model_only=False)
        with _lane_fakes():
            model = Mistral5ForConditionalGeneration(config=cfg, quant_config=object())
        self.assertTrue(model.has_vision)
        params = dict(model.named_parameters())
        vision_params = {
            n: p for n, p in params.items() if n.startswith(MISTRAL5_VISION_PREFIXES)
        }
        self.assertTrue(vision_params)
        weights = _synthetic_weights(cfg.get_text_config(), quantized=True, draft=False)
        weights += [
            (n, torch.ones(p.shape, dtype=p.dtype)) for n, p in vision_params.items()
        ]
        with _lane_fakes():
            model.load_weights(iter(weights))
        for name in vision_params:
            self.assertTrue(bool(params[name].data.ne(0).any()), name)

        with self.assertRaises(ValueError), _lane_fakes():
            model.load_weights(
                iter(
                    [
                        (n, w)
                        for n, w in weights
                        if n != "vision_encoder.transformer.layers.0.ffn_norm.weight"
                    ]
                )
            )

    def test_draft_and_vision_names_are_separate_namespaces(self):
        cfg = _tiny_config()
        names = checkpoint_names(cfg, quantized=True, draft=True, vision_layers=2)
        draft = [n for n in names if n.startswith(MISTRAL5_DRAFT_PREFIXES)]
        vision = [n for n in names if n.startswith(MISTRAL5_VISION_PREFIXES)]
        text = [n for n in names if n not in draft and n not in vision]
        self.assertIn("mtp_layers.0.shortcut_moe_pre_norm.weight", draft)
        # Every draft block tensor is one the target's shortcut-MoE block also
        # ships, which is why load_mistral5_block_weight(is_mtp=True) is reusable.
        first_moe_ckpt_id = next(
            cid
            for cid, layer_type in zip(cfg.ckpt_layer_ids, cfg.layer_types)
            if layer_type in MOE_LAYER_TYPES
        )
        for name in draft:
            if name.startswith("mtp_layers.0."):
                self.assertIn(
                    f"layers.{first_moe_ckpt_id}.{name.removeprefix('mtp_layers.0.')}",
                    names,
                    name,
                )
        # The draft is single-residual: it has no wide-residual logits at all.
        self.assertFalse([n for n in draft if "connection" in n])
        self.assertTrue(vision)
        self.assertTrue(text)


class TestMistral5RoutedExpertOverlap(unittest.TestCase):
    """The Nano routed fork: who may take it (DECODE or TARGET_VERIFY), what
    keeps a block serial, and in what order the overlapped block runs, checked
    here with no GPU (the two CUDA helpers are stand-ins;
    ``TestMistral5RoutedOverlapCuda`` below runs them for real where a device
    exists).
    """

    def setUp(self):
        _install_launch(self)

    # -- eligibility -------------------------------------------------------

    def test_serial_is_the_default_everywhere_but_the_lechonk_launch(self):
        built = []
        nano = _tiny_config()
        flash = _tiny_config(moe_router_bias_space="logit")
        with mock.patch.object(
            mistral5,
            "get_stream",
            lambda name: built.append(name) or "stream",
        ):
            # A host that is not SM120 declines on the device fact alone -- and
            # without touching the lease. Stated as a mock, not as an assumption
            # about the check host, because this suite also runs on SM120.
            with mock.patch.object(mistral5, "is_sm120", lambda: False):
                self.assertIsNone(mistral5._routed_side_stream(nano))
            self.assertEqual(built, [])

            with mock.patch.object(mistral5, "is_sm120", lambda: True):
                self.assertEqual(mistral5._routed_side_stream(nano), "stream")
                self.assertEqual(built, ["alt"])  # the house stream, leased once
                # Mistral Flash: the config alone declines, before any device read.
                self.assertIsNone(mistral5._routed_side_stream(flash))
                # TP x PP: a multi-process world is not one device.
                with get_parallel().override(world_size=2):
                    self.assertIsNone(mistral5._routed_side_stream(nano))
                # Ordinary data parallelism starts a separate world per replica.
                # Each TP1 worker still sees world_size 1 in a DP2 launch.
                dp = get_context().override_server_args(
                    model_path="/tmp", tp_size=1, dp_size=2
                )
                dp.install()
                self.addCleanup(dp.restore)
                self.assertIsNone(mistral5._routed_side_stream(nano))
                self.assertEqual(built, ["alt"])

    def test_the_config_check_comes_before_the_device_and_the_lease(self):
        """Mistral Flash declines on the config alone: the capability read and the
        lease are both never reached, so a Flash launch cannot pay for this path --
        and this holds on a check host whatever its device is."""

        def no_device():
            raise AssertionError("read the device capability for a Flash config")

        with mock.patch.object(mistral5, "is_sm120", no_device), mock.patch.object(
            mistral5, "get_stream", lambda name: self.fail("leased a stream")
        ):
            self.assertIsNone(
                mistral5._routed_side_stream(
                    _tiny_config(moe_router_bias_space="logit")
                )
            )

    def test_one_model_side_stream_for_every_shortcut_moe_block(self):
        with _lane_fakes(), mock.patch.object(
            mistral5, "_routed_side_stream", lambda config: "stream"
        ):
            model = Mistral5ForCausalLM(config=_tiny_config(), quant_config=object())
        blocks = model.model.language_model.layers
        shortcut = [
            b for b in blocks if isinstance(b, mistral5.Mistral5ShortcutMoELayer)
        ]
        single = [b for b in blocks if b not in shortcut]
        self.assertEqual(
            [b.layer_type for b in shortcut],
            ["shortcut_moe_attn", "shortcut_moe_gdp"],
        )
        # One stream, made once, shared by every block that can use it -- and no
        # stream on the blocks that cannot.
        self.assertEqual([b.alt_stream for b in shortcut], ["stream", "stream"])
        self.assertFalse([b for b in single if hasattr(b, "alt_stream")])

    def test_per_call_gate(self):
        from sglang.srt.layers.quantization import mistral5_quant

        # The fork gate and the packed-MXFP4 fast path must open and close on
        # exactly the same rows (their own module pins the CUDA-side copies).
        self.assertEqual(mistral5._ROUTED_OVERLAP_MAX_TOKENS, 128)
        self.assertEqual(
            mistral5._ROUTED_OVERLAP_MAX_TOKENS,
            mistral5_quant._NANO_GEMV_MAX_M,
            "the side-stream overlap and the fast path disagree on rows",
        )
        log = []
        stream = _FakeStream("alt", log, device=torch.device("cuda", 0))
        layer = _shortcut_block("shortcut_moe_gdp", log, alt_stream=stream)
        decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        verify = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)

        def rows(count, device=torch.device("cuda", 0)):
            return SimpleNamespace(device=device, shape=(count, 32))

        # Both proven modes overlap every physical row 1..128, including the
        # mode-free baseline, W4's 24 rows, and the 128-row boundary.
        for mode, batch in (("decode", decode), ("verify", verify)):
            for count in range(1, 129):
                with self.subTest(mode=mode, rows=count):
                    self.assertIs(
                        layer._routed_overlap_stream(rows(count), batch), stream
                    )
        # Empty and rows past the ceiling stay serial for either proof.
        for batch in (decode, verify):
            for count in (0, 129, 256):
                with self.subTest(mode=batch.forward_mode, rows=count):
                    self.assertIsNone(layer._routed_overlap_stream(rows(count), batch))
        # A live proven mode is required even on rows 1/2.  Ordinary prefill,
        # mixed chunks, draft extension, idle, other modes, and an absent mode
        # all stay serial on baseline and wide rows alike.
        for count in (1, 2, 24, 128):
            for mode in (
                ForwardMode.EXTEND,
                ForwardMode.MIXED,
                ForwardMode.DRAFT_EXTEND_V2,
                ForwardMode.IDLE,
                ForwardMode.PREBUILT,
                ForwardMode.SPLIT_PREFILL,
                ForwardMode.DLLM_EXTEND,
                None,
            ):
                with self.subTest(rows=count, mode=mode):
                    self.assertIsNone(
                        layer._routed_overlap_stream(
                            rows(count), SimpleNamespace(forward_mode=mode)
                        )
                    )
        declined = {
            "cpu batch": (rows(1, torch.device("cpu")), decode),
            "other device": (rows(1, torch.device("cuda", 1)), decode),
        }
        for what, (routed_input, batch) in declined.items():
            with self.subTest(what):
                self.assertIsNone(layer._routed_overlap_stream(routed_input, batch))
        layer.alt_stream = None
        self.assertIsNone(layer._routed_overlap_stream(rows(1), decode))

    def test_block_forward_proves_the_live_mode_to_the_fast_path(self):
        # The shortcut block must hand its live forward_batch.forward_mode to
        # the quantization module's per-call proof on every forward -- decode,
        # target verify, extend, mixed, draft extension, idle, decode again --
        # so wide rows fall back on unproven modes without any mutable state
        # surviving the call.
        import sglang.srt.layers.quantization.mistral5_quant as quant

        log = []
        layer = _shortcut_block("shortcut_moe_gdp", log, alt_stream=None)
        seen_modes = []
        real_step = quant.nano_gemv_decode_step

        def spy(mode):
            seen_modes.append(mode)
            return real_step(mode)

        with mock.patch.object(quant, "nano_gemv_decode_step", spy):
            modes = (
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
                ForwardMode.EXTEND,
                ForwardMode.MIXED,
                ForwardMode.DRAFT_EXTEND_V2,
                ForwardMode.IDLE,
                ForwardMode.DECODE,
            )
            for mode in modes:
                layer(torch.randn(4, 3 * 32), SimpleNamespace(forward_mode=mode))
        self.assertEqual(
            seen_modes,
            list(modes),
            "the block must prove the live mode to the wide-row gate per call",
        )
        # Outside every scope the proof is gone: the ContextVar default again
        # leaves wide rows grouped (the decision itself is pinned in the
        # quantization tests).
        self.assertFalse(quant._NANO_GEMV_DECODE.get())
        self.assertFalse(quant._NANO_GEMV_VERIFY.get())

    # -- scheduling --------------------------------------------------------

    def test_fork_and_join_fence_order(self):
        log = []
        main, side = _FakeStream("main", log), _FakeStream("side", log)
        routed_input, partial = _FakeCrossing("routed_input", log), _FakeCrossing(
            "partial", log
        )
        moe = SimpleNamespace(
            forward_routed_local=lambda x: log.append("routed_body") or partial
        )
        with mock.patch.object(
            torch.cuda, "current_stream", lambda dev: main
        ), mock.patch.object(
            torch.cuda, "stream", lambda s: _logging_context(log, s.name)
        ):
            got, main_stream = mistral5._fork_routed(moe, routed_input, side)
            self.assertIs(got, partial)
            self.assertIs(main_stream, main)
            # Producer fence before the body, allocator fence on the crossing input,
            # and nothing but the routed subset inside the side-stream context.
            self.assertEqual(
                log,
                [
                    "side.wait(main)",
                    "routed_input.record_stream(side)",
                    "enter side",
                    "routed_body",
                    "exit side",
                ],
            )
        log.clear()
        mistral5._join_routed(partial, main, side)
        # The partial is claimed for the main stream before the main stream waits,
        # so its memory cannot be recycled under the consumer.
        self.assertEqual(log, ["partial.record_stream(main)", "main.wait(side)"])

    def _overlap_runs_the_same_block(
        self, layer_type, tokens=2, mode=ForwardMode.DECODE
    ):
        log = []
        stream = _FakeStream("alt", log)
        layer = _shortcut_block(layer_type, log, alt_stream=None)
        streams = torch.randn(tokens, 3 * 32)
        batch = SimpleNamespace(forward_mode=mode)

        serial = layer(streams.clone(), batch)
        serial_log, serial_seen = list(log), dict(layer.moe.seen)
        self.assertEqual(serial_log, ["mixer", "routed", "finish", "shared"])
        for name, seen in serial_seen.items():
            self.assertTrue(torch.isfinite(seen).all(), name)

        # The overlapped run: the per-call gate is what the CUDA device exercises;
        # here it is asked to say yes, and the two helpers are stand-ins that keep
        # the routed subset identical and only report when they ran.
        log.clear()
        layer.moe.seen.clear()
        writes = []
        connection = layer.moe_residual_connection
        serial_write = connection.write

        def counted_write(streams_, update, extra_update=None):
            writes.append(update.clone())
            return serial_write(streams_, update, extra_update)

        with mock.patch.object(
            mistral5.Mistral5ShortcutMoELayer,
            "_routed_overlap_stream",
            lambda self, routed_input, forward_batch: self.alt_stream,
        ), mock.patch.object(
            mistral5,
            "_fork_routed",
            lambda moe, routed_input, side: log.append("fork")
            or (moe.forward_routed_local(routed_input), None),
        ), mock.patch.object(
            mistral5, "_join_routed", lambda *a: log.append("join")
        ), mock.patch.object(
            connection, "write", counted_write
        ):
            layer.alt_stream = stream
            overlapped = layer(streams.clone(), batch)
        self.assertEqual(len(writes), 1, "the block writes the residual once")
        # Routed first (on the side stream), then the mixer and the shared MLP that
        # it overlaps, then the join, then finish_routed -- and so one write.
        self.assertEqual(log, ["fork", "routed", "mixer", "shared", "join", "finish"])
        self.assertTrue(torch.equal(overlapped, serial))
        self.assertTrue(torch.isfinite(overlapped).all())
        # Same inputs to both halves: routed from the pre-mixer read, shared from
        # the post-mixer residual -- different tensors, both finite.
        for name in ("routed", "shared"):
            self.assertTrue(torch.equal(layer.moe.seen[name], serial_seen[name]), name)
            self.assertTrue(torch.isfinite(layer.moe.seen[name]).all(), name)
        self.assertFalse(torch.equal(serial_seen["routed"], serial_seen["shared"]))

    def test_both_shortcut_types_overlap_the_same_block(self):
        for layer_type in ("shortcut_moe_gdp", "shortcut_moe_attn"):
            with self.subTest(layer_type):
                self._overlap_runs_the_same_block(layer_type)

    def test_every_eligible_width_overlaps_the_same_block(self):
        # The overlapped branch must compute the serial block's expressions in
        # the serial order at every physical row the gate accepts, for both
        # proven modes (including W4's 24 rows and the 128-row boundary).
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            for tokens in range(1, 129):
                with self.subTest(mode=mode, tokens=tokens):
                    self._overlap_runs_the_same_block(
                        "shortcut_moe_gdp", tokens=tokens, mode=mode
                    )

    def test_serial_path_when_the_gate_declines(self):
        log = []
        layer = _shortcut_block(
            "shortcut_moe_gdp", log, alt_stream=_FakeStream("alt", log)
        )
        # A CPU batch: the real gate declines, and with no fork the block is exactly
        # what it was before the overlap existed.
        out = layer(
            torch.randn(2, 3 * 32), SimpleNamespace(forward_mode=ForwardMode.DECODE)
        )
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(log, ["mixer", "routed", "finish", "shared"])


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestMistral5RoutedOverlapCuda(unittest.TestCase):
    """The opt-in device half: the same block, the real ``_fork_routed``/
    ``_join_routed`` (so real stream waits and allocator fences), against the serial
    path over changing inputs, and through a captured graph's replay. Nothing here
    needs the SM120 kernels -- the point is the cross-stream bookkeeping; the SM120
    launch's own equivalence check is the service-side run."""

    def setUp(self):
        _install_launch(self)
        self.device = torch.device("cuda", torch.cuda.current_device())

    def _block(self, routed_on):
        """The GDP shortcut block on the device, with its routed half wrapped to
        report the stream it ran on, so path selection is observed separately from
        numerical agreement. ``routed_on`` is the caller's, cleared at every phase
        boundary: a stale id from the previous round or from a warmup would otherwise
        be read as this round's evidence."""
        log = []
        block = _shortcut_block("shortcut_moe_gdp", log, alt_stream=None).to(
            self.device
        )
        routed_local = block.moe.forward_routed_local

        def where_ran(routed_input):
            routed_on.append(torch.cuda.current_stream(self.device).cuda_stream)
            return routed_local(routed_input)

        block.moe.forward_routed_local = where_ran
        return log, block

    def _streams(self, rows):
        return torch.randn(rows, 3 * 32, device=self.device)

    def test_real_fork_matches_serial_over_changing_inputs(self):
        routed_on = []
        log, block = self._block(routed_on)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        side = torch.cuda.Stream()
        block.alt_stream = side
        # rows 2: the baseline batch; rows 5: a wide eligible batch (the
        # fork/join bookkeeping is row-count agnostic -- same fences, same
        # single crossing tensor).
        for rows in (2, 5):
            for _ in range(3):  # a different batch every round, not one frozen input
                inputs = self._streams(rows)
                log.clear()
                block.moe.seen.clear()
                routed_on.clear()
                main_stream = torch.cuda.current_stream(self.device).cuda_stream
                block.alt_stream = None
                serial = block(inputs.clone(), batch)
                serial_log = list(log)
                serial_seen = dict(block.moe.seen)
                serial_routed_on = list(routed_on)
                log.clear()
                block.moe.seen.clear()
                routed_on.clear()
                block.alt_stream = side
                overlapped = block(inputs.clone(), batch)
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(overlapped, serial))
                self.assertTrue(torch.isfinite(overlapped).all())
                # The routed half ran on the stream it is on, and the overlapped
                # block moved it ahead of the mixer and the shared MLP it
                # overlaps.
                self.assertEqual(serial_routed_on, [main_stream])
                self.assertEqual(routed_on, [side.cuda_stream])
                self.assertEqual(serial_log, ["mixer", "routed", "finish", "shared"])
                self.assertEqual(log, ["routed", "mixer", "shared", "finish"])
                for name in ("routed", "shared"):
                    self.assertTrue(
                        torch.equal(block.moe.seen[name], serial_seen[name]), name
                    )

    def test_graph_replay_over_changing_inputs(self):
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        # rows 2 replays the baseline batch; rows 6 replays a wide eligible
        # batch (the capture contains the same single fork and single join).
        for rows in (2, 6):
            with self.subTest(rows=rows):
                routed_on = []
                log, block = self._block(routed_on)
                side = torch.cuda.Stream()
                block.alt_stream = side
                static_in = self._streams(rows)
                # The side stream must exist, and be warmed, pre-capture.
                for _ in range(3):
                    block(static_in, batch)
                torch.cuda.synchronize()
                log.clear()
                routed_on.clear()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out = block(static_in, batch)
                    captured_on = list(routed_on)
                # What went into the graph, and on which stream -- not what the
                # warmups did.
                self.assertEqual(log, ["routed", "mixer", "shared", "finish"])
                self.assertEqual(captured_on, [side.cuda_stream])
                log.clear()
                routed_on.clear()
                block.alt_stream = None
                for _ in range(3):
                    static_in.copy_(self._streams(rows))
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(static_out, block(static_in, batch)))


class TestMistral5KernelIsolation(unittest.TestCase):
    """models/registry.py imports every models.* module at discovery, so loading
    this module for a non-Nano launch (QFN) must not import or initialize the
    Nano branch lanes."""

    def test_model_module_import_does_not_pull_the_lane_modules(self):
        import importlib

        import sglang.srt.models.mistral5 as mistral5_module

        with mock.patch.dict(sys.modules, {}, clear=False):
            for name in LANE_MODULES:
                sys.modules.pop(name, None)
            importlib.reload(mistral5_module)
            self.assertFalse(
                [name for name in LANE_MODULES if name in sys.modules],
                "models/mistral5.py imported a branch lane at file scope",
            )
            # Arch discovery still works with the lanes absent.
            self.assertTrue(hasattr(mistral5_module, "EntryClass"))
        importlib.reload(mistral5_module)

    def test_lane_fakes_do_not_leak_into_other_tests(self):
        with _lane_fakes():
            fakes = {name: sys.modules[name] for name in LANE_MODULES}
        for name, fake in fakes.items():
            self.assertIsNot(sys.modules.get(name), fake, f"{name} leaked")


class TestMistral5LaneContract(unittest.TestCase):
    """Once W2/W3/W4 land, their modules must export what models/mistral5.py
    imports and what the loader writes into."""

    REAL_EXPORTS = {
        "sglang.srt.layers.mistral5_moe": ("Mistral5MLP", "Mistral5MoE"),
        "sglang.srt.layers.attention.mistral5_gdp_backend": (
            "Mistral5GDPMixer",
            "gdp_in_proj_blocks",
            "_slice_gdp_head_major",
        ),
        "sglang.srt.layers.attention.mistral5_dsa_backend": ("Mistral5Attention",),
    }

    def test_lane_modules_export_the_contracted_names(self):
        import importlib
        import importlib.util

        for module_name, exports in self.REAL_EXPORTS.items():
            if importlib.util.find_spec(module_name) is None:
                self.skipTest(f"{module_name} is not in this checkout yet")
            module = importlib.import_module(module_name)
            for attr in exports:
                self.assertTrue(hasattr(module, attr), f"{module_name}.{attr} missing")


if __name__ == "__main__":
    unittest.main()
