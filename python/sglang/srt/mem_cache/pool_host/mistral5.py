from __future__ import annotations

import torch

from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
    MISTRAL5_DSA_INDEX_PAGE,
    MISTRAL5_DSA_INDEX_SCALE_BYTES,
    MISTRAL5_DSA_KV_SCALE_BYTES,
    Mistral5DsaTokenToKVPool,
)
from sglang.srt.mem_cache.pool_host.common import SHARED_ALLOCATOR_TYPE
from sglang.srt.mem_cache.pool_host.qsa import QSACompressedPoolHost


class _Mistral5PageQSAAdapter:
    """Present packed Mistral pages to QSA's whole-page byte kernels.

    This is a shape adapter only.  The registered device pool remains the
    Mistral5 DSA pool; no QSA pool or QSA model path is introduced.
    """

    def __init__(self, device_pool, buffers, bytes_per_layer: int):
        self.device = device_pool.device
        self.index_state_dtype = torch.uint8
        self.qsa_compress_ratio = 1
        self.qsa_index_kv_heads = 1
        self.qsa_index_head_dim = bytes_per_layer
        # QSA expects [slots, heads, dim].  Each Mistral buffer already has
        # one contiguous uint8 row per physical page; this view only exposes
        # its 64 token rows without copying or changing any scale bits.
        self.qsa_compressed_k_buffer_pool = tuple(
            buffer.view(-1, 1, bytes_per_layer) for buffer in buffers
        )


def _page_buffers(device_pool, *, scales: bool):
    if scales:
        return tuple(device_pool.kv_scales_page_pool), MISTRAL5_DSA_KV_SCALE_BYTES
    return (
        tuple(device_pool.index_k_buffer_pool),
        int(device_pool.mistral5_index_head_dim) + MISTRAL5_DSA_INDEX_SCALE_BYTES,
    )


def _target_layer_count(device_pool):
    mapping = getattr(device_pool, "full_attention_layer_id_mapping", None)
    if mapping is not None:
        return len(mapping)
    count = getattr(device_pool, "full_layer_nums", None)
    if count is not None:
        return int(count)
    # HybridLinearKVPool's generic layer_num can include non-target layers;
    # the packed buffer tuples are authoritative for this sidecar.
    return None


class Mistral5PagePoolHost(QSACompressedPoolHost):
    """Target-only HiCache storage for Mistral 5 DSA packed sidecar bytes.

    ``scales=False`` mirrors ``index_k_buffer_pool`` (FP8 index bytes plus the
    FP32 row-scale bytes).  ``scales=True`` mirrors ``kv_scales_page_pool``
    (the four FP32 KV block exponents), as raw uint8 bytes in both cases.
    The anchor KV host supplies the page count and owns the shared indices;
    Core registers this pool with ``indices_from_pool=PoolName.KV``.
    """

    def __init__(
        self,
        device_pool: Mistral5DsaTokenToKVPool,
        anchor_host,
        layout: str,
        *,
        scales: bool = False,
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
    ):
        shared = allocator_type == SHARED_ALLOCATOR_TYPE
        setup_error = None
        try:
            buffers, bytes_per_layer = self._validate_layout(
                device_pool, anchor_host, layout, scales=scales
            )
            adapter = _Mistral5PageQSAAdapter(device_pool, buffers, bytes_per_layer)
        except Exception as exc:
            if not shared:
                raise
            setup_error = exc
        if shared:
            # Keep validation/adapter preparation in one collective phase;
            # neither rank may proceed to QSA allocation after a peer failure.
            from sglang.srt.mem_cache.pool_host.shared import gather_setup_errors

            failures = gather_setup_errors(setup_error)
            if failures:
                raise RuntimeError(f"Shared Mistral 5 preparation failed: {failures}")

        try:
            super().__init__(
                adapter,
                anchor_host,
                layout,
                pin_memory=pin_memory,
                device=device,
                allocator_type=allocator_type,
                allocation_label=(
                    "Mistral 5 FP8 KV scales"
                    if scales
                    else "Mistral 5 DSA index keys and row scales"
                ),
            )
            self._finish_init(
                adapter, device_pool, buffers, bytes_per_layer, scales=scales
            )
        except BaseException:
            if getattr(getattr(self, "allocator", None), "shared_across_ranks", False):
                self.destroy()
            raise

    def _finish_init(
        self, adapter, device_pool, buffers, bytes_per_layer, *, scales: bool
    ):
        # QSA initialization used the adapter for its geometry and pointer
        # tables.  Keep the real Mistral pool as the public device_pool and
        # use the adapter only for the inherited transfer methods.
        self.device_pool = device_pool
        self._qsa_device_pool = adapter
        self.scales = bool(scales)
        self._bytes_per_layer = bytes_per_layer
        if (
            self.compressed_k_buffer.dtype != torch.uint8
            or not self.compressed_k_buffer.is_contiguous()
        ):
            raise ValueError("Mistral 5 HiCache host mirror must be contiguous uint8")
        if self.target_layer_num != len(buffers) or self.layer_num != len(buffers):
            raise ValueError(
                "Mistral 5 HiCache target layer count changed during setup"
            )
        if self.size_per_token != len(buffers) * bytes_per_layer:
            raise ValueError("Mistral 5 HiCache packed byte geometry mismatch")

    @classmethod
    def bytes_per_full_token(cls, device_pool, *, scales: bool = False) -> int:
        """Return packed bytes per token across the pool's actual target layers."""
        if scales:
            buffers = tuple(getattr(device_pool, "kv_scales_page_pool", ()))
            if not buffers:
                return 0
            bytes_per_layer = MISTRAL5_DSA_KV_SCALE_BYTES
        else:
            buffers = tuple(getattr(device_pool, "index_k_buffer_pool", ()))
            if not buffers:
                return 0
            bytes_per_layer = (
                int(device_pool.mistral5_index_head_dim)
                + MISTRAL5_DSA_INDEX_SCALE_BYTES
            )
        return len(buffers) * bytes_per_layer

    @classmethod
    def _validate_layout(cls, device_pool, anchor_host, layout: str, *, scales: bool):
        if layout not in ("layer_first", "page_first", "page_first_direct"):
            raise ValueError(f"Unsupported Mistral 5 HiCache layout: {layout}")
        anchor_layout = getattr(anchor_host, "layout", None)
        if anchor_layout is not None and anchor_layout != layout:
            raise ValueError(
                "Mistral 5 HiCache sidecar and anchor layouts must match; "
                f"got {layout} and {anchor_layout}"
            )
        page_size = int(device_pool.page_size)
        if (
            page_size != MISTRAL5_DSA_INDEX_PAGE
            or int(anchor_host.page_size) != page_size
        ):
            raise ValueError(
                "Mistral 5 HiCache requires matching 64-token device and anchor pages; "
                f"got device={page_size}, anchor={anchor_host.page_size}"
            )
        if int(anchor_host.size) <= 0 or int(anchor_host.size) % page_size:
            raise ValueError(
                "Mistral 5 HiCache anchor size must be positive and page-aligned"
            )
        if int(anchor_host.page_num) <= 0:
            raise ValueError("Mistral 5 HiCache anchor page count must be positive")

        buffers, bytes_per_layer = _page_buffers(device_pool, scales=scales)
        if not buffers:
            raise ValueError(
                "Mistral 5 HiCache scales buffer is empty"
                if scales
                else "Mistral 5 HiCache index buffer is empty"
            )
        expected_layers = _target_layer_count(device_pool)
        if expected_layers is not None and len(buffers) != expected_layers:
            raise ValueError(
                f"Mistral 5 HiCache has {len(buffers)} target buffers for "
                f"{expected_layers} target layers"
            )

        page_counts = set()
        for buffer in buffers:
            if not isinstance(buffer, torch.Tensor):
                raise TypeError("Mistral 5 HiCache buffers must be torch tensors")
            if buffer.dtype != torch.uint8:
                raise TypeError("Mistral 5 HiCache page mirrors require uint8 buffers")
            if buffer.ndim != 2 or not buffer.is_contiguous():
                raise ValueError(
                    "Mistral 5 HiCache requires contiguous [pages, bytes] uint8 views"
                )
            if buffer.shape[1] != page_size * bytes_per_layer:
                raise ValueError(
                    f"Mistral 5 HiCache page row has {buffer.shape[1]} bytes; "
                    f"expected {page_size * bytes_per_layer}"
                )
            if buffer.shape[0] <= 0:
                raise ValueError("Mistral 5 HiCache buffers must contain pages")
            if buffer.data_ptr() % 8:
                raise ValueError(
                    "Mistral 5 HiCache page buffers must be 8-byte aligned"
                )
            page_counts.add(buffer.shape[0])
        if len(page_counts) != 1:
            raise ValueError(
                "Mistral 5 HiCache target layers have different page counts"
            )

        other_name = "index_k_buffer_pool" if scales else "kv_scales_page_pool"
        other_buffers = tuple(getattr(device_pool, other_name, ()))
        if other_buffers:
            if len(other_buffers) != len(buffers):
                raise ValueError("Mistral 5 HiCache sidecar layer counts differ")
            other_pages = {
                buffer.shape[0]
                for buffer in other_buffers
                if isinstance(buffer, torch.Tensor) and buffer.ndim == 2
            }
            if other_pages and other_pages != page_counts:
                raise ValueError("Mistral 5 HiCache sidecar page counts differ")
        return buffers, bytes_per_layer

    def _transfer_adapter(self, device_pool, *, is_draft: bool = False):
        if device_pool is not self.device_pool:
            raise ValueError("Mistral 5 HiCache transfer pool is not its target pool")
        if is_draft:
            raise ValueError("Mistral 5 HiCache target pool does not own draft layers")
        return self._qsa_device_pool

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        adapter = self._transfer_adapter(device_pool, is_draft=is_draft)
        if not 0 <= layer_id < self.target_layer_num:
            raise ValueError(
                f"Mistral 5 HiCache layer {layer_id} is outside "
                f"[0, {self.target_layer_num})"
            )
        super().load_to_device_per_layer(
            adapter,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=False,
        )

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        adapter = self._transfer_adapter(device_pool)
        super().backup_from_device_all_layer(
            adapter, host_indices, device_indices, io_backend
        )

    def get_hybrid_pool_buffer(self):
        # NIXL zero-copy hybrid storage needs one contiguous row per physical
        # page.  Layer-first storage uses its bounce path instead; asking for
        # page metadata on that layout would otherwise fail during registration.
        if self.layout == "layer_first":
            return []
        return super().get_hybrid_pool_buffer()
