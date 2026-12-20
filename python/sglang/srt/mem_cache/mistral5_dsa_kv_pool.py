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
"""Hybrid KV pool carrying Mistral 5's paged FP8 DSA index-key cache.

Ported from sgl-project/sglang PR 59465 (JustinTong0323/sglang@3ea0f99,
``python/sglang/srt/mem_cache/mistral5_dsa_kv_pool.py``) onto Pennyroyal 3.3.1's
``HybridLinearKVPool``: that tree has no ``mem_cache.device_pool_info`` module,
so the sidecar is exposed through the pool's own buffer accessors instead of a
``get_device_pool_infos()`` registration, and ``get_cpu_copy`` / ``load_cpu_copy``
keep the 3.3.1 ``(indices, mamba_indices=...)`` signature.

Every full-attention (DSA) layer keeps one FP8 index key (``index_head_dim``
bytes) plus one FP32 power-of-two scale (4 bytes) per KV slot, in the 64-token
paged layout the DSA scoring kernels read:
``[64 x index_head_dim fp8 keys][64 x fp32 scales]``.

The sidecar is priced per token (``mistral5_dsa_bytes_per_token``) and added to
``get_kv_size_bytes()``, so the memory profiler sizes the token budget with the
index cache in mind -- nothing here reserves memory the pool does not account
for.

Two units matter and are not the same. ``--page-size`` may be 64 or any multiple
of it, so the *backup* unit is the token: ``get_cpu_copy`` / ``load_cpu_copy`` carry
exactly the slots they are given, in the order they are given, as raw key+scale
bytes -- copying whole 64-token pages would write rows the caller never named and
would reorder a request whose runs arrive out of order. The *addressing* unit is
the paged allocator's: ``PagedTokenToKVPoolAllocator.clear`` reserves page 0 and
assigns pages 1..n, so page 0 -- not the page past the end, which holds the highest
allocated slots -- is where a padding location reads and writes (see
``mistral5_dsa_kernels.scratch_addressing``).
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import List, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
# NOTE: the paged-layout helpers (mistral5_dsa_kernels) are imported *inside* the
# methods that move index bytes, not here. This module is on the path every hybrid
# model's memory planning takes -- KVCacheConfigurator asks it whether a config is
# Mistral 5, and DefaultPoolConfigurator prices the sidecar -- and neither question
# may cost a QFN run an import of the Nano kernels.

from sglang.srt.mem_cache.memory_pool import GB, HybridLinearKVPool, MambaPool

# The pool owns the packed layout: one 64-token page of ``index_head_dim`` FP8 bytes
# plus a 4-byte FP32 UE8M0 scale per token, one page row per token, in the KV pool's
# own slot space. ``mistral5_dsa_kernels`` reads these from here rather than defining
# its own, so the allocation and the scatter cannot drift, and so that a model which
# is not Mistral 5 can be sized by this module without importing them.
MISTRAL5_DSA_INDEX_PAGE = 64
MISTRAL5_DSA_INDEX_SCALE_BYTES = 4

__all__ = [
    "Mistral5DsaTokenToKVPool",
    "MISTRAL5_DSA_INDEX_PAGE",
    "MISTRAL5_DSA_INDEX_SCALE_BYTES",
]


class Mistral5DsaTokenToKVPool(HybridLinearKVPool):
    """Hybrid full/GDP KV pool plus a paged FP8+FP32 DSA index-key sidecar."""

    # Retraction offload (``get_cpu_copy`` / ``load_cpu_copy`` below) carries the
    # sidecar, so a backed-up request comes back with its index keys. The HiCache
    # L2/L3 tiers do not: they copy ``full_kv_pool`` and the mamba state and have
    # no slot for this buffer, which would restore a request whose sparse
    # selection then reads keys that were never written back — so the pool refuses
    # that configuration instead of leaving it silently stale.
    cpu_copy_carries_mamba = True

    @staticmethod
    def mistral5_dsa_bytes_per_token(*, index_head_dim: int, num_layers: int) -> int:
        """Index-cache bytes per token across ``num_layers`` DSA layers."""
        return (int(index_head_dim) + MISTRAL5_DSA_INDEX_SCALE_BYTES) * int(num_layers)

    def __init__(
        self,
        *,
        size: int,
        dtype: torch.dtype,
        page_size: int,
        head_num: int,
        head_dim: int,
        full_attention_layer_ids: List[int],
        device: str,
        mamba_pool: MambaPool,
        mistral5_index_head_dim: int,
        enable_memory_saver: bool = False,
        enable_kv_cache_copy: bool = False,
        start_layer: Optional[int] = None,
        full_kv_pool_class: Optional[type] = None,
        quant_method=None,
        post_capture_active: bool = False,
        enable_hierarchical_cache: bool = False,
    ):
        if enable_hierarchical_cache:
            raise NotImplementedError(
                "Mistral 5 DSA has no HiCache path for its paged index-key cache: "
                "the L2/L3 tiers copy the full-attention KV and the GDP state, so a "
                "restored request would select blocks from index keys that were "
                "never backed up. Run without --enable-hierarchical-cache, or "
                "register the sidecar as a PoolName.INDEXER host pool alongside "
                "PoolName.KV first."
            )
        if page_size <= 0 or page_size % MISTRAL5_DSA_INDEX_PAGE != 0:
            raise ValueError(
                "Mistral 5 DSA requires --page-size to be a multiple of "
                f"{MISTRAL5_DSA_INDEX_PAGE} so the paged index-key cache and the "
                f"KV cache share one slot space; got --page-size {page_size}."
            )
        if mistral5_index_head_dim != 128:
            raise ValueError(
                "Mistral 5 DSA paged FP8 index cache requires index_head_dim=128 "
                f"(the block the UE8M0 scale covers), got {mistral5_index_head_dim}."
            )
        # The base __init__ sizes mem_usage through the overridden
        # get_kv_size_bytes, so the sidecar placeholders must exist first.
        self.index_k_buffer_pool: tuple[torch.Tensor, ...] = ()
        self.kv_scales: Optional[torch.Tensor] = None
        self.kv_scales_page_pool: tuple[torch.Tensor, ...] = ()
        super().__init__(
            size=size,
            dtype=dtype,
            page_size=page_size,
            head_num=head_num,
            head_dim=head_dim,
            full_attention_layer_ids=full_attention_layer_ids,
            device=device,
            mamba_pool=mamba_pool,
            enable_memory_saver=enable_memory_saver,
            enable_kv_cache_copy=enable_kv_cache_copy,
            use_mla=False,
            start_layer=start_layer,
            full_kv_pool_class=full_kv_pool_class,
            quant_method=quant_method,
            post_capture_active=post_capture_active,
        )
        self.mistral5_index_head_dim = int(mistral5_index_head_dim)
        self._kernel_page_bytes = MISTRAL5_DSA_INDEX_PAGE * (
            self.mistral5_index_head_dim + MISTRAL5_DSA_INDEX_SCALE_BYTES
        )
        # Same slot space as the backing MHA pool (slots [0, page_size) are the
        # reserved padding page), so an index key is addressed by the token's KV
        # slot with no second index space to keep in step.
        num_slots = int(size) + int(page_size)
        num_kv_pages = -(-num_slots // page_size)
        page_bytes = page_size * (
            self.mistral5_index_head_dim + MISTRAL5_DSA_INDEX_SCALE_BYTES
        )
        allocation_pool = self.full_kv_pool
        with (
            allocation_pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(allocation_pool.custom_mem_pool)
                if getattr(allocation_pool, "enable_custom_mem_pool", False)
                else nullcontext()
            ),
        ):
            self.index_k_packed = torch.zeros(
                (len(full_attention_layer_ids), num_kv_pages, page_bytes),
                dtype=torch.uint8,
                device=device,
            )
            # Per-token block-128 UE8M0 power-of-two FP32 KV scales
            # [sk0, sk1, sv0, sv1] for the --kv-cache-dtype fp8_e4m3 layout.
            # Kept page-aligned so a layer views cleanly as
            # [num_kv_pages, page_size * 16] uint8 for HiCache / PD transfer.
            self.kv_scales = (
                torch.zeros(
                    (len(full_attention_layer_ids), num_kv_pages * page_size, 4),
                    dtype=torch.float32,
                    device=device,
                )
                if dtype == torch.float8_e4m3fn
                else None
            )
        self.index_k_buffer_pool = tuple(self.index_k_packed.unbind(0))
        self.kv_scales_page_pool = (
            tuple(
                layer_scales.view(torch.uint8).view(num_kv_pages, page_size * 16)
                for layer_scales in self.kv_scales.unbind(0)
            )
            if self.kv_scales is not None
            else ()
        )
        k_size, v_size = self.get_kv_size_bytes()
        self.mem_usage = (k_size + v_size) / GB

    # ------------------------------------------------------------------ reads

    @staticmethod
    def index_head_dim_of(hf_config) -> Optional[int]:
        """Index-key width when Mistral 5 DSA serves this model, else ``None``.

        Mirrors ``configs/mistral5.mistral5_dsa_index_head_dim`` off the same
        config fields rather than importing it: the cache side must be able to
        decide without pulling the model's config module (and the MTP draft's
        attention is dense, so it gets no index cache).
        """
        architectures = getattr(hf_config, "architectures", None) or [None]
        if architectures[0] == "Mistral5ForCausalLMMTP":
            return None
        text_config = (
            hf_config.get_text_config()
            if hasattr(hf_config, "get_text_config")
            else hf_config
        )
        if getattr(text_config, "model_type", None) != "mistral5_text":
            return None
        head_dim = getattr(text_config, "index_head_dim", None)
        return int(head_dim) if head_dim else None

    def get_index_k_packed_buffer(self, layer_id: int) -> torch.Tensor:
        """Per-layer packed FP8+FP32 index-K buffer as ``[num_64_pages, 64 * 132]``."""
        self._wait_for_layer(layer_id)
        buf = self.index_k_buffer_pool[self._transfer_full_attention_id(layer_id)]
        return buf.view(-1, self._kernel_page_bytes)

    def get_index_k_state_buf_infos(self):
        """Per-KV-page packed FP8+FP32 index-K transfer buffers (PD disagg)."""
        return (
            [buf.data_ptr() for buf in self.index_k_buffer_pool],
            [buf.nbytes for buf in self.index_k_buffer_pool],
            [buf[0].nbytes for buf in self.index_k_buffer_pool],
        )

    def get_kv_scale_state_buf_infos(self):
        """Per-KV-page FP8 KV scale transfer buffers (PD disagg)."""
        return (
            [buf.data_ptr() for buf in self.kv_scales_page_pool],
            [buf.nbytes for buf in self.kv_scales_page_pool],
            [buf[0].nbytes for buf in self.kv_scales_page_pool],
        )

    def get_index_k_state_layer_ids(self) -> List[int]:
        """Global layer IDs aligned with ``get_index_k_state_buf_infos()``."""
        return list(self.full_attention_layer_id_mapping.keys())

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        index_size = sum(int(t.nbytes) for t in self.index_k_buffer_pool)
        scale_size = self.kv_scales.nbytes if self.kv_scales is not None else 0
        return k_size + index_size + scale_size, v_size

    # ----------------------------------------------------------------- writes

    def set_index_k(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k_fp8: torch.Tensor,
        index_k_scale: torch.Tensor,
    ) -> None:
        """Scatter quantized index keys + scales for ``loc`` into the sidecar.

        The fused Triton norm-quant-store replaces this when the CUDA fast path
        is available; this is the layout-authoritative reference both the FP8 and
        BF16 bring-up builds use.
        """
        from sglang.srt.layers.attention.mistral5_dsa_kernels import (
            store_index_k,
        )

        store_index_k(
            self.get_index_k_packed_buffer(layer_id),
            loc,
            index_k_fp8,
            index_k_scale,
            index_head_dim=self.mistral5_index_head_dim,
        )

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        """Page hand-off: the KV pool moves its rows, the sidecar moves its own."""
        from sglang.srt.layers.attention.mistral5_dsa_kernels import move_index_k

        super().move_kv_cache(tgt_loc, src_loc)
        if tgt_loc.numel() == 0:
            return
        tgt_flat = tgt_loc.view(-1).long()
        src_flat = src_loc.view(-1).long()
        for buf in self.index_k_buffer_pool:
            move_index_k(
                self._packed_view(buf),
                tgt_flat,
                src_flat,
                index_head_dim=self.mistral5_index_head_dim,
            )
        if self.kv_scales is not None:
            self.kv_scales[:, tgt_flat] = self.kv_scales[:, src_flat]

    # ------------------------------------------------------- retraction offload

    def get_cpu_copy(self, indices, mamba_indices=None):
        kv_cpu, mamba_cpu = super().get_cpu_copy(
            indices, mamba_indices=mamba_indices
        )
        if len(indices) == 0 or (
            not self.index_k_buffer_pool and self.kv_scales is None
        ):
            return kv_cpu, mamba_cpu, None, None
        index_cpu = None
        if self.index_k_buffer_pool:
            slots = self._copy_slots(indices)
            index_cpu = [
                # Blocking D2H into memory this call owns: the host tier keeps the
                # snapshot after the step that produced it, and a non-blocking copy
                # of a freshly gathered tensor is only safe until the next write.
                self._index_bytes_at(self._packed_view(buf), slots).to("cpu")
                for buf in self.index_k_buffer_pool
            ]
        scales_cpu = None
        if self.kv_scales is not None:
            scales_cpu = self.kv_scales[
                :, self._copy_slots(indices).to(self.kv_scales.device)
            ].to("cpu")
        return kv_cpu, mamba_cpu, index_cpu, scales_cpu

    def load_cpu_copy(self, cache_cpu, indices, mamba_indices=None):
        kv_cpu, mamba_cpu, index_cpu, scales_cpu = cache_cpu
        super().load_cpu_copy(
            (kv_cpu, mamba_cpu), indices, mamba_indices=mamba_indices
        )
        if len(indices) == 0:
            return
        if index_cpu is not None and self.index_k_buffer_pool:
            for buf, cpu_buf in zip(
                self.index_k_buffer_pool, index_cpu, strict=True
            ):
                self._store_index_bytes_at(
                    self._packed_view(buf),
                    self._copy_slots(indices),
                    cpu_buf.to(buf.device),
                )
        if scales_cpu is not None and self.kv_scales is not None:
            self.kv_scales[
                :, self._copy_slots(indices).to(self.kv_scales.device)
            ] = scales_cpu.to(self.kv_scales.device)

    # ------------------------------------------------------------------ helpers

    def _packed_view(self, buf: torch.Tensor) -> torch.Tensor:
        """A buffer as ``[index pages, 64 * (index_head_dim + 4)]`` rows."""
        return buf.view(-1, self._kernel_page_bytes)

    def _copy_slots(self, indices) -> torch.Tensor:
        """The requested token slots, in the caller's order, on ``device``.

        The base KV pool backs up and restores per *token*, in logical order, and so
        must the sidecar: gathering whole 64-token pages instead would write rows the
        caller never asked for (a partial backup would clobber its neighbours), and
        sorting page ids would silently reorder a request whose slots arrived out of
        order -- which radix/prefix paths do.

        Device placement is the addressed buffer's business, not this one's: the
        caller's list arrives on the host (that is how retraction works, and the base
        pool indexes its own buffers with it), and :func:`
        mistral5_dsa_kernels.scratch_addressing` moves it where the mask is built.
        """
        return torch.as_tensor(indices, dtype=torch.long).reshape(-1)

    def _index_bytes_at(
        self, packed: torch.Tensor, slots: torch.Tensor
    ) -> torch.Tensor:
        """Raw ``[tokens, index_head_dim + 4]`` sidecar bytes: FP8 key, then scale.

        Addressed per token, so the snapshot is exactly the caller's set in the
        caller's order. The bytes (not the dequantized key) travel, so a restore is
        bit-identical rather than lossily re-quantized.
        """
        from sglang.srt.layers.attention.mistral5_dsa_kernels import (
            index_key_views,
            scratch_addressing,
        )

        keys, scales = index_key_views(
            packed, index_head_dim=self.mistral5_index_head_dim
        )
        page_ids, offsets, valid = scratch_addressing(
            slots, keys.shape[0], device=packed.device
        )
        key_bytes = keys[page_ids, offsets].view(torch.uint8)
        scale_bytes = (
            scales[page_ids, offsets]
            .contiguous()
            .view(torch.uint8)
            .view(slots.shape[0], MISTRAL5_DSA_INDEX_SCALE_BYTES)
        )
        zero = torch.zeros((), dtype=torch.uint8, device=packed.device)
        key_bytes = torch.where(valid.unsqueeze(-1), key_bytes, zero)
        scale_bytes = torch.where(
            valid.unsqueeze(-1).expand_as(scale_bytes), scale_bytes, zero
        )
        return torch.cat([key_bytes, scale_bytes], dim=-1).clone()

    def _store_index_bytes_at(
        self, packed: torch.Tensor, slots: torch.Tensor, blob: torch.Tensor
    ) -> None:
        """Scatter a :meth:`_index_bytes_at` snapshot back to ``slots``."""
        from sglang.srt.layers.attention.mistral5_dsa_kernels import (
            index_key_views,
            scratch_addressing,
        )

        width = self.mistral5_index_head_dim + MISTRAL5_DSA_INDEX_SCALE_BYTES
        if blob.shape != (slots.shape[0], width):
            raise ValueError(
                f"index snapshot is {tuple(blob.shape)}, expected "
                f"{(slots.shape[0], width)} for {slots.shape[0]} slots"
            )
        keys, scales = index_key_views(
            packed, index_head_dim=self.mistral5_index_head_dim
        )
        page_ids, offsets, _ = scratch_addressing(
            slots, keys.shape[0], device=packed.device
        )
        keys[page_ids, offsets] = blob[:, : self.mistral5_index_head_dim]
        scales[page_ids, offsets] = (
            blob[:, self.mistral5_index_head_dim :]
            .contiguous()
            .view(torch.float32)
            .squeeze(-1)
        )
