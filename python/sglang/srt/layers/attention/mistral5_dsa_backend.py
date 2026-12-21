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
bound.

What is deliberately NOT here (each raises, no silent degradation):

* Upstream's E4M3 readers. The FP8 K/V cache (``--kv-cache-dtype fp8_e4m3``,
  ``dsa_fp8_kv_cache``) is served, but by this tree: K/V is stored as E4M3 with one
  power-of-two scale per 128 values — Mistral's native 528-byte KV row, split across
  the pool's K, V and ``kv_scales`` buffers — written by the pool and read back
  through ``mistral5_fp8_kv``, which dequantizes just the selected rows into a
  bounded BF16 workspace and hands them to the sparse-MQA kernel the BF16 cache
  already uses. Upstream instead reads it through DeepGEMM's packed-logit kernel
  plus a dequant workspace, and the TRT-LLM sparse kernels, none of which ship SM120
  builds. BF16 (``--kv-cache-dtype auto``) stays the default and the control.
* TRT-LLM sparse prefill/decode and the ``<= index_topk`` dense-prefix split:
  optimizations, not semantics.
* Speculative verify (``is_target_verify``): the draft KV ring is excluded from
  the initial text-only baseline.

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
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    SharedReadEnds,
)
from sglang.srt.layers.attention.mistral5_dsa_kernels import (
    MISTRAL5_DSA_INDEX_PAGE,
    causal_topk,
    extend_is_sparse,
    gather_index_k,
    index_key_scores,
    quantize_fp8_pow2,
    score_row_chunk,
    score_width,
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
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_parallel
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
    if arch == MTP_ARCH or not index_topk:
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
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(q_fp8, weights, k_fp8, k_scale)`` for the split store path."""
        q = self.wq_b(self.q_input_norm(hidden_states))[0].view(
            -1, self.n_heads, self.head_dim
        )
        k = self.k_norm(self.wk(hidden_states)[0])
        if self.apply_hadamard:
            from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation

            q = rotate_activation(q)
            k = rotate_activation(k)
        q_fp8, q_scale = quantize_fp8_pow2(q.reshape(-1, self.head_dim))
        k_fp8, k_scale = quantize_fp8_pow2(k)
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
        # graph decode can still be reading a shared request row when the
        # dense backend's IN_REPLAY bound says the reads are done. Fence the
        # graph decode no earlier than after the replay: take the LATER of
        # the inherited bound so a dense backend that still owes an audit
        # (UNKNOWN's coarse whole-forward wait) keeps it. Every other mode
        # keeps the dense backend's audited bound (extend hands it the whole
        # mode).
        declared = self._dense_backend.shared_read_ends(fm)
        if fm.is_decode():
            return SharedReadEnds.max_of([SharedReadEnds.POST_REPLAY, declared])
        return declared

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        self._dense_backend.init_forward_metadata(forward_batch)
        self._init_dsa_metadata(forward_batch)

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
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
        *decode*: the static batch it sees carries the runner's dummy
        ``seq_len_fill_value`` lengths, and replay updates the *buffers*, not
        the Python objects the captured kernels read, so the captured width
        is planned for the whole configured request table (page-rounded
        context length, clamped to the table's width in
        :meth:`_request_slot_window`). Correctness at replay comes from the
        live lengths the causal bound reads through the stable buffer, never
        from this width. Extend-mode capture batches keep this plan's
        live-length rule.
        """
        mode = forward_batch.forward_mode
        self.rows = None
        self.is_sparse = False
        self.score_width_step = self.score_width
        self._reset_slot_window()
        if mode.is_target_verify():
            raise NotImplementedError(
                "Mistral 5 DSA target-verify selection (the draft KV ring) is not "
                "part of the text-only baseline; run without speculation or add "
                "the verify row mapping from upstream's DSA backend."
            )
        if in_capture and mode.is_decode():
            # The dummy lengths of a decode-graph capture batch are a
            # placeholder, not a bound: read no host state (none of it is
            # live) and price the full configured table. The prefill graph
            # runner passes the same in_capture flag for EXTEND batches --
            # there the original live-length plan stands.
            max_len = self.score_width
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
        shrinks is the dequantized gather and the score GEMM. Captured steps, a
        missing host mirror and decode keep the conservative full width, and the
        narrowed path reads no device state.
        """
        packed = self._kv_pool.get_index_k_packed_buffer(layer.layer_id)
        window = self._request_slot_window(forward_batch, width)
        num_rows = index_q_fp8.shape[0]
        out = index_q_fp8.new_empty((num_rows, self.index_topk), dtype=torch.int32)
        valid = torch.zeros(num_rows, dtype=torch.int32, device=index_q_fp8.device)
        rows_per_chunk = score_row_chunk(
            num_rows, width, max(self.index_n_heads, 1), self.index_topk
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
            # prefix+extend), so a batch that mixes a short prompt with a long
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
                        int(forward_batch.seq_lens_cpu[b]), MISTRAL5_DSA_INDEX_PAGE
                    ),
                )
            key_slots = key_slots[:group_width]
            keys, key_scales = gather_index_k(
                packed, key_slots, index_head_dim=self.index_head_dim
            )
            for start in range(group_start, group_end, rows_per_chunk):
                end = min(start + rows_per_chunk, group_end)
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
                context_lens = rows.context_lens[start:end]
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
        return self._attend(q, layer, slots, valid_lens)

    def _attend(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        slots: torch.Tensor,
        kv_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Softmax ``q`` over ``slots`` of the attention cache (``[rows, heads*dim]``).

        The one read path for both cache layouts, so what a run of the candidate and a
        run of the control disagree on is the quantization, not the reader: the BF16
        cache goes to the sparse-MQA helper as it always did, the E4M3 one through the
        gather that multiplies each block by its own power of two first.
        """
        num_rows, num_heads, head_dim = q.shape[0], layer.tp_q_head_num, layer.head_dim
        if num_rows == 0:
            return q.new_empty((0, num_heads * head_dim))
        k_cache, v_cache = self._kv_pool.get_kv_buffer(layer.layer_id)
        rows = q.reshape(num_rows, num_heads, head_dim)
        if self.is_fp8_kv:
            out = mistral5_fp8_kv.sparse_mqa_attention_fp8(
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
    """

    __slots__ = ("requests", "context_lens", "spans")

    def __init__(
        self,
        requests: torch.Tensor,
        context_lens: torch.Tensor,
        spans: List[int],
    ):
        self.requests = requests
        self.context_lens = context_lens
        self.spans = [int(n) for n in spans]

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
