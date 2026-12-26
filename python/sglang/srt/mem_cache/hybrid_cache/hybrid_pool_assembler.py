from __future__ import annotations

import logging
import math
import mmap
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.memory_pool_host import (
    DeepSeekV4PagedHostPool,
    DeepSeekV4StateHostPool,
    LogicalHostPool,
)
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.pool_host.common import (
    SHARED_ALLOCATOR_TYPE,
    get_allocator_type,
)
from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKOnlyPoolHost,
    get_mha_host_pool_cls,
)
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.qsa import QSACompressedPoolHost
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import (
    get_memory,
    get_parallel,
    get_serving,
)

if TYPE_CHECKING:
    import torch

    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.hiradix_cache import HiRadixCache
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def _get_allocator_type() -> str:
    return get_allocator_type()


def _evict_swa_for_device_alloc(cache: UnifiedRadixCache, required_size: int) -> None:
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams

    available_size = cache.token_to_kv_pool_allocator.swa_available_size()
    shortfall = max(0, required_size - available_size)
    if shortfall > 0:
        cache.evict_for_alloc(EvictParams(swa_num_tokens=shortfall))


def _evict_mamba_for_device_alloc(cache: UnifiedRadixCache, required_size: int) -> None:
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams

    available_size = (
        cache.req_to_token_pool.mamba_allocator.schedulable_available_size()
    )
    shortfall = max(0, required_size - available_size)
    if shortfall > 0:
        cache.evict_for_alloc(EvictParams(mamba_num=shortfall))


def _make_layer_mapper(
    layer_mapping: dict[int, int],
    transfer_layer_num: int,
) -> Callable[[int], Optional[int]]:
    def mapper(layer_id: int) -> Optional[int]:
        if not 0 <= layer_id < transfer_layer_num:
            return None
        return layer_mapping.get(layer_id)

    return mapper


def _with_mtp_layer_mapping(
    layer_mapping: dict[int, int],
    *,
    transfer_layer_start: int,
    target_device_layer_num: int,
    draft_layer_num: int,
) -> dict[int, int]:
    return layer_mapping | {
        transfer_layer_start + depth: target_device_layer_num + depth
        for depth in range(draft_layer_num)
    }


def _as_mistral5_dsa_pool(pool: Any):
    """Recognize the native Mistral pool without importing it for other models."""
    if not hasattr(pool, "index_k_buffer_pool"):
        return None
    from sglang.srt.mem_cache.mistral5_dsa_kv_pool import (
        Mistral5DsaTokenToKVPool,
    )

    return pool if isinstance(pool, Mistral5DsaTokenToKVPool) else None


def _mamba_transfer_layer_num(
    full_layer_mapping: dict[int, int],
    mamba_layer_mapping: dict[int, int],
    *,
    mistral5: bool,
) -> int:
    if not mistral5:
        return len(full_layer_mapping | mamba_layer_mapping)
    # Mistral's physical IDs are sparse.  The controller and layer wait events
    # use ID-indexed slots, not the number of populated layers.
    return max(full_layer_mapping.keys() | mamba_layer_mapping.keys(), default=-1) + 1


def _mistral5_draft_pools(draft_pools, kv_pool: Any) -> tuple[Any, ...]:
    if not draft_pools:
        return ()
    if len(draft_pools) != 1:
        raise ValueError("Mistral5 HiCache supports one packed flat MHA draft")
    draft = draft_pools[0]
    if hasattr(draft, "full_kv_pool"):
        raise ValueError(
            "Mistral5 HiCache requires a flat MHA draft, not a hybrid pool"
        )
    if draft.layer_num != 1:
        raise ValueError("Mistral5 HiCache requires a one-layer packed draft")
    for attr in (
        "head_num",
        "head_dim",
        "store_dtype",
        "dtype",
        "page_size",
        "kv_cache_layout",
    ):
        if getattr(draft, attr, None) != getattr(kv_pool, attr, None):
            raise ValueError(f"Mistral5 packed draft has incompatible {attr}")
    if getattr(draft, "v_head_dim", draft.head_dim) != getattr(
        kv_pool, "v_head_dim", kv_pool.head_dim
    ):
        raise ValueError("Mistral5 packed draft has incompatible v_head_dim")
    if getattr(draft, "qsa_compressed_k_buffer_pool", None) is not None or getattr(
        getattr(draft, "quant_method", None), "qsa_packed_kv", False
    ):
        raise ValueError("Mistral5 HiCache does not support a QSA packed draft")
    if getattr(draft, "index_k_buffer_pool", None) or getattr(
        draft, "kv_scales_page_pool", None
    ):
        raise ValueError("Mistral5 packed draft must not have target sidecars")
    if (
        getattr(draft, "k_scale_buffer", None) is not None
        or getattr(draft, "v_scale_buffer", None) is not None
    ):
        raise ValueError("Mistral5 packed draft must not have separate KV scales")
    return (draft,)


def _validate_mistral5_native_stack(
    *,
    server_args: ServerArgs,
    storage_backend: Optional[str],
    params: CacheInitParams,
    device_pool: Any,
    kv_pool: Any,
) -> None:
    if server_args.hicache_host_memory_mode != "cache":
        raise ValueError("Mistral5 HiCache requires native cache host mode")
    if storage_backend not in (None, "nixl"):
        raise NotImplementedError(
            "Mistral5 HiCache supports L2 standalone or NIXL FILE storage only"
        )
    memory = get_memory()
    if (
        memory.hicache_mem_layout != "page_first"
        or memory.hicache_io_backend != "kernel"
    ):
        raise NotImplementedError(
            "Mistral5 HiCache requires the page_first/kernel transfer path"
        )
    if (
        getattr(params, "draft_swa_device_pool", None) is not None
        or getattr(device_pool, "swa_kv_pool", None) is not None
    ):
        raise NotImplementedError("Mistral5 HiCache does not support an SWA pool")
    # Real TP/DP/PP topology is checked before tree creation in the builder.
    if params.page_size != 64 or device_pool.page_size != 64 or kv_pool.page_size != 64:
        raise ValueError("Mistral5 HiCache requires 64-token KV pages")

    import torch

    if kv_pool.dtype != torch.float8_e4m3fn:
        raise ValueError("Mistral5 HiCache requires E4M3 KV")
    if getattr(getattr(kv_pool, "quant_method", None), "qsa_packed_kv", False):
        raise ValueError("Mistral5 HiCache does not support QSA packed KV")
    if (
        getattr(kv_pool, "k_scale_buffer", None) is not None
        or getattr(kv_pool, "v_scale_buffer", None) is not None
    ):
        raise ValueError("Mistral5 HiCache requires KV scales in the outer pool")
    if (
        kv_pool.head_num != 1
        or kv_pool.head_dim != 256
        or getattr(kv_pool, "v_head_dim", kv_pool.head_dim) != 256
    ):
        raise ValueError("Mistral5 HiCache requires one KV head of dimension 256")
    full_layer_num = kv_pool.layer_num
    if (
        not device_pool.index_k_buffer_pool
        or not device_pool.kv_scales_page_pool
        or len(device_pool.index_k_buffer_pool) != full_layer_num
        or len(device_pool.kv_scales_page_pool) != full_layer_num
    ):
        raise ValueError(
            "Mistral5 HiCache requires index and KV-scale sidecars for every full layer"
        )


def _destroy_host_pools(pools) -> None:
    """Best-effort rollback without masking the coordinated setup error."""
    for pool in pools:
        if pool is not None:
            try:
                pool.destroy()
            except Exception:
                logger.exception("Failed to roll back host pool")


def _page_round_bytes(nbytes: int) -> int:
    return -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE


def _shared_mapping_bytes(tokens: int, widths: tuple[int, ...]) -> int:
    return sum(_page_round_bytes(tokens * width) for width in widths)


def _shared_bytes_for_floor(
    floor_bytes: int, page_size: int, widths: tuple[int, ...]
) -> int:
    # The floor is logical shared capacity; padding is charged to the machine
    # budget when the private mappings are priced below.
    row_bytes = sum(widths)
    tokens = -(-floor_bytes // row_bytes)
    tokens = -(-tokens // page_size) * page_size
    return _shared_mapping_bytes(tokens, widths)


def _mamba_host_mapping_widths(mamba_pool: Any, layout: str) -> tuple[int, ...]:
    """Mirror MambaPoolHost geometry without allocating another host pool."""
    cache = mamba_pool.mamba_cache
    layer_num = mamba_pool.num_mamba_layers
    temporal = cache.temporal
    temporal_width = layer_num * math.prod(temporal.shape[2:]) * temporal.dtype.itemsize
    conv_dtype = cache.conv[0].dtype
    conv_widths = [
        layer_num * math.prod(conv.shape[2:]) * conv_dtype.itemsize
        for conv in cache.conv
    ]
    sibling_widths = []
    if getattr(mamba_pool, "_slot_siblings", ()):
        from sglang.srt.mem_cache.pool_host.mamba import _align_slot_sibling_strides

        specs = MambaPoolHost._collect_slot_sibling_specs(mamba_pool)
        if layout in ("page_first", "page_first_direct"):
            _align_slot_sibling_strides(specs)
        sibling_widths = [spec.bytes_per_slot for spec in specs]
    return tuple(
        width for width in (temporal_width, *conv_widths, *sibling_widths) if width > 0
    )


def _private_bytes_for_slots(slot_count: int, mapping_widths: tuple[int, ...]) -> int:
    return sum(_page_round_bytes(slot_count * width) for width in mapping_widths)


def _check_shared_host_memory(share_group, mapping_lengths: list[int]) -> None:
    """Make one aggregate RAM-admission decision for every shared buffer."""
    import torch

    available_bytes = 0
    shares = []
    local_error = None
    try:
        from sglang.srt.mem_cache.pool_host.base import host_memory_budget_bytes

        # This runs after both private Mamba/GDP allocations have prefaulted.
        available_bytes = host_memory_budget_bytes()
        shares = []
        for nbytes in mapping_lengths:
            mapping_bytes = _page_round_bytes(nbytes)
            shares.append(-(-mapping_bytes // share_group.world_size))
    except Exception as exc:
        local_error = exc

    reports = [None] * share_group.world_size
    torch.distributed.all_gather_object(
        reports,
        (available_bytes, shares, repr(local_error) if local_error else None),
        group=share_group.cpu_group,
    )
    failures = []
    for index, (available, rank_shares, error) in enumerate(reports):
        if error is not None:
            failures.append((share_group.ranks[index], error))
        elif sum(rank_shares) > available:
            failures.append(
                (
                    share_group.ranks[index],
                    f"shared physical share {sum(rank_shares)} bytes exceeds "
                    f"available {available} bytes",
                )
            )
    if failures:
        raise ValueError(f"Shared host pool RAM admission failed: {failures}")


def _mistral5_fixed_host_pools(
    *,
    hicache_size: float,
    device_pool: Any,
    kv_pool: Any,
    draft_pools: tuple[Any, ...],
    mamba_pool: Any,
    page_size: int,
    share_group=None,
) -> tuple[float, Any]:
    from sglang.srt.mem_cache.pool_host.mistral5 import Mistral5PagePoolHost

    def device_bytes(pool) -> int:
        size_bytes = pool.get_kv_size_bytes()
        return sum(size_bytes) if isinstance(size_bytes, tuple) else size_bytes

    def row_geometry() -> tuple[int, int, int, int]:
        # These are the actual standard MHA host rows, including the packed
        # draft and the two target-only sidecars.
        kv_bytes_per_token = sum(
            pool.head_num
            * pool.head_dim
            * pool.layer_num
            * pool.store_dtype.itemsize
            * 2
            for pool in (kv_pool, *draft_pools)
        )
        index_bytes_per_token = Mistral5PagePoolHost.bytes_per_full_token(
            device_pool, scales=False
        )
        scale_bytes_per_token = Mistral5PagePoolHost.bytes_per_full_token(
            device_pool, scales=True
        )
        row_bytes = kv_bytes_per_token + index_bytes_per_token + scale_bytes_per_token
        return (
            kv_bytes_per_token,
            index_bytes_per_token,
            scale_bytes_per_token,
            row_bytes,
        )

    configured_bytes = 0
    sizing_error = None
    mamba_host_size = 0
    kv_bytes_per_token = index_bytes_per_token = scale_bytes_per_token = row_bytes = 0
    common_device_bytes = 0
    gdp_device_bytes = 0
    private_mappings = ()
    shared_widths = ()
    layout_metadata = None
    effective_bias_bytes = None
    preagreed_available_bytes = None

    if share_group is None:
        # Preserve the existing TP1 and non-Mistral sizing exactly.
        try:
            shares = _split_hicache_size(
                hicache_size, (device_pool, mamba_pool, *draft_pools)
            )
        except ZeroDivisionError as exc:
            raise ValueError(
                "Mistral5 HiCache has no device bytes to size against"
            ) from exc
        mamba_host_size = _bias_mamba_host_size(shares[1])
        if mamba_host_size <= 0:
            raise ValueError(
                "Mistral5 HiCache fixed size leaves no recurrent pool budget"
            )
        (
            kv_bytes_per_token,
            index_bytes_per_token,
            scale_bytes_per_token,
            row_bytes,
        ) = row_geometry()
        if row_bytes <= 0:
            raise ValueError("Mistral5 HiCache has an invalid host row width")
    else:
        import torch

        local = {
            "budget": 0,
            "available": 0,
            "common": 0,
            "gdp": 0,
            "private_mappings": (),
            "page_size": page_size,
            "kv_bytes": 0,
            "index_bytes": 0,
            "scale_bytes": 0,
            "error": None,
        }
        try:
            if hicache_size <= 0:
                raise NotImplementedError(
                    "Mistral5 shared host pools require a fixed --hicache-size"
                )
            import psutil

            from sglang.srt.mem_cache.pool_host.base import (
                HICACHE_HOST_MEMORY_RESERVE_BYTES,
            )

            # Sample whole-machine usable RAM before either private allocation.
            local["available"] = (
                psutil.virtual_memory().available - HICACHE_HOST_MEMORY_RESERVE_BYTES
            )
            configured_bytes = int(hicache_size * 1e9)
            local["budget"] = configured_bytes
            layout = get_memory().hicache_mem_layout
            # The target and packed draft are common to the TP ranks.  Price
            # them once; only the private GDP shards are summed below.
            common_device_bytes = device_bytes(device_pool) + sum(
                device_bytes(pool) for pool in draft_pools
            )
            gdp_device_bytes = device_bytes(mamba_pool)
            local["common"] = common_device_bytes
            local["gdp"] = gdp_device_bytes
            (
                kv_bytes_per_token,
                index_bytes_per_token,
                scale_bytes_per_token,
                row_bytes,
            ) = row_geometry()
            if page_size <= 0:
                raise ValueError("Mistral5 HiCache has an invalid host page size")
            if (
                row_bytes <= 0
                or min(kv_bytes_per_token, index_bytes_per_token, scale_bytes_per_token)
                < 0
            ):
                raise ValueError("Mistral5 HiCache has an invalid host row width")
            local.update(
                kv_bytes=kv_bytes_per_token,
                index_bytes=index_bytes_per_token,
                scale_bytes=scale_bytes_per_token,
            )
            private_mappings = _mamba_host_mapping_widths(mamba_pool, layout)
            if not private_mappings or sum(private_mappings) <= 0:
                raise ValueError("Mistral5 HiCache has invalid private GDP geometry")
            local["private_mappings"] = private_mappings
            # Build the common metadata in the gathered sizing phase so an
            # attribute failure cannot leave a peer waiting at the next gather.
            layout_metadata = (
                layout,
                page_size,
                getattr(kv_pool, "page_size", None),
                getattr(device_pool, "page_size", None),
                tuple(getattr(pool, "page_size", None) for pool in draft_pools),
                kv_pool.head_num,
                kv_pool.head_dim,
                getattr(kv_pool, "v_head_dim", kv_pool.head_dim),
                kv_pool.layer_num,
                str(kv_pool.store_dtype),
                getattr(kv_pool, "kv_cache_layout", None),
                tuple(
                    (
                        pool.head_num,
                        pool.head_dim,
                        pool.layer_num,
                        str(pool.store_dtype),
                        getattr(pool, "kv_cache_layout", None),
                    )
                    for pool in draft_pools
                ),
                device_pool.mistral5_index_head_dim,
                len(device_pool.index_k_buffer_pool),
                len(device_pool.kv_scales_page_pool),
                tuple(
                    tuple(
                        tuple(buffer.shape)
                        for buffer in (getattr(pool, "k_buffer", ()) or ())
                    )
                    for pool in (kv_pool, *draft_pools)
                ),
                tuple(
                    tuple(
                        tuple(buffer.shape)
                        for buffer in device_pool.index_k_buffer_pool
                    )
                ),
                tuple(
                    tuple(
                        tuple(buffer.shape)
                        for buffer in device_pool.kv_scales_page_pool
                    )
                ),
                common_device_bytes,
                kv_bytes_per_token,
                index_bytes_per_token,
                scale_bytes_per_token,
                row_bytes,
            )
        except Exception as exc:
            local["error"] = repr(exc)

        # Gather device and mapping geometry before the single private allocation.
        sizing_reports = [None] * share_group.world_size
        torch.distributed.all_gather_object(
            sizing_reports, local, group=share_group.cpu_group
        )
        metadata_failures = [
            (share_group.ranks[index], report["error"])
            for index, report in enumerate(sizing_reports)
            if report["error"] is not None
        ]
        if metadata_failures:
            raise RuntimeError(
                "Mistral5 shared host pools could not size host pools: "
                f"{metadata_failures}"
            )

        first = sizing_reports[0]
        machine_bytes = first["budget"]
        mismatched_budgets = [
            share_group.ranks[index]
            for index, report in enumerate(sizing_reports)
            if report["budget"] != machine_bytes
        ]
        if mismatched_budgets:
            raise ValueError(
                "Mistral5 shared host pools require one machine-wide hicache size; "
                f"mismatched ranks: {mismatched_budgets}"
            )

        def private_bytes_for_rank(total_gdp_gb, weight, widths, total_weight):
            if weight <= 0:
                return 0
            host_size = total_gdp_gb * weight / total_weight
            slots = int(host_size * 1e9 // sum(widths)) + 1
            return _private_bytes_for_slots(slots, widths)

        def private_bytes_for_total(total_gdp_gb, weights, mappings):
            total_weight = sum(weights)
            return sum(
                private_bytes_for_rank(total_gdp_gb, weight, widths, total_weight)
                for weight, widths in zip(weights, mappings)
            )

        try:
            weights = [report["gdp"] for report in sizing_reports]
            mappings = [report["private_mappings"] for report in sizing_reports]
            total_gdp_weight = sum(weights)
            total_device_weight = first["common"] + total_gdp_weight
            if total_device_weight <= 0:
                raise ValueError("Mistral5 HiCache has no device bytes to size against")
            if total_gdp_weight <= 0:
                raise ValueError(
                    "Mistral5 HiCache fixed size leaves no recurrent pool budget"
                )
            initial_bytes = (
                max(1, int(machine_bytes * total_gdp_weight / total_device_weight))
                if machine_bytes > 0
                else 0
            )
            if initial_bytes <= 0:
                raise ValueError(
                    "Mistral5 HiCache fixed size leaves no recurrent pool budget"
                )
            requested_gb = _bias_mamba_host_size(
                initial_bytes / 1e9, budget_gb=machine_bytes / 1e9
            )
            if requested_gb <= 0:
                raise ValueError(
                    "Mistral5 HiCache fixed size leaves no recurrent pool budget"
                )
            requested_bytes = max(initial_bytes, int(requested_gb * 1e9))
            shared_widths = (
                first["kv_bytes"],
                first["index_bytes"],
                first["scale_bytes"],
            )
            floor_shared_bytes = _shared_bytes_for_floor(
                16_000_000_000, first["page_size"], shared_widths
            )

            def fits_floor(total_bytes):
                return (
                    private_bytes_for_total(total_bytes / 1e9, weights, mappings)
                    + floor_shared_bytes
                    <= machine_bytes
                )

            # If the unbiased geometry can cover the floor, reduce only the
            # extra until actual private mappings plus the minimum shared pages
            # fit.  Otherwise retain the existing proportional policy.
            if fits_floor(initial_bytes) and not fits_floor(requested_bytes):
                low, high = initial_bytes, requested_bytes
                while high - low > 1:
                    midpoint = (low + high) // 2
                    if fits_floor(midpoint):
                        low = midpoint
                    else:
                        high = midpoint
                effective_bytes = low
            else:
                effective_bytes = requested_bytes

            projected_total_bytes = sum(
                private_bytes_for_rank(
                    effective_bytes / 1e9, weight, widths, total_gdp_weight
                )
                for weight, widths in zip(weights, mappings)
            )
            common_available_bytes = min(
                report["available"] for report in sizing_reports
            )
            if projected_total_bytes > common_available_bytes:
                raise ValueError(
                    "Mistral5 shared host pools exceed available machine RAM: "
                    f"projected {projected_total_bytes} bytes, available "
                    f"{common_available_bytes} bytes"
                )
            local_projected_bytes = private_bytes_for_rank(
                effective_bytes / 1e9,
                gdp_device_bytes,
                private_mappings,
                total_gdp_weight,
            )
            # Reserve the peer's projected cost instead of splitting RAM evenly.
            preagreed_available_bytes = common_available_bytes - (
                projected_total_bytes - local_projected_bytes
            )
            effective_bias_bytes = effective_bytes
            mamba_host_size = (
                effective_bytes / 1e9 * gdp_device_bytes / total_gdp_weight
            )
            if mamba_host_size <= 0:
                raise ValueError(
                    "Mistral5 HiCache fixed size leaves no recurrent pool budget"
                )
        except Exception as exc:
            sizing_error = exc
            mamba_host_size = 0
            effective_bias_bytes = None
            preagreed_available_bytes = None

    # MambaPoolHost rounds its slot count up by one.  Construct it once and
    # price those actual aligned slots (including siblings) before assigning
    # the remaining bytes to KV and its two target sidecars.
    mamba_host_pool = None
    mamba_error = sizing_error
    mamba_bytes = 0
    if sizing_error is None:
        try:
            mamba_kwargs = {}
            if share_group is not None:
                mamba_kwargs["available_bytes"] = preagreed_available_bytes
            mamba_host_pool = MambaPoolHost(
                mamba_pool,
                get_memory().hicache_ratio,
                mamba_host_size,
                allocator_type=_get_allocator_type(),
                layout=get_memory().hicache_mem_layout,
                **mamba_kwargs,
            )
            mamba_bytes = mamba_host_pool.size * mamba_host_pool.size_per_token
            if share_group is not None:
                mamba_bytes = _private_bytes_for_slots(
                    mamba_host_pool.size, private_mappings
                )
        except Exception as exc:
            if share_group is None:
                raise
            mamba_error = exc
            mamba_bytes = 0

    if share_group is None:
        remaining_kv_bytes = hicache_size * 1e9 - mamba_bytes
        if remaining_kv_bytes < page_size * row_bytes:
            mamba_host_pool.destroy()
            raise ValueError(
                "Mistral5 HiCache fixed size leaves less than one KV host page"
            )
        host_tokens = int(remaining_kv_bytes // row_bytes)
        rounded_tokens = host_tokens // page_size * page_size
    else:
        # Reuse the gathered common metadata for the pre-existing checks.
        # Private shard geometry remains intentionally asymmetric.
        reports = [None] * share_group.world_size
        try:
            torch.distributed.all_gather_object(
                reports,
                {
                    "private_bytes": mamba_bytes,
                    "layout": layout_metadata,
                    "error": repr(mamba_error) if mamba_error is not None else None,
                    "bias": effective_bias_bytes,
                },
                group=share_group.cpu_group,
            )
        except BaseException:
            if mamba_host_pool is not None:
                mamba_host_pool.destroy()
            raise
        try:
            allocation_failures = [
                (share_group.ranks[index], report["error"])
                for index, report in enumerate(reports)
                if report["error"] is not None
            ]
            if allocation_failures:
                raise RuntimeError(
                    "Mistral5 shared host pools could not allocate private GDP "
                    f"state: {allocation_failures}"
                )

            # Compare the priced total, not raw environment strings or
            # per-rank shard sizes: floor-capped policies may coincide.
            mismatched_bias = [
                share_group.ranks[index]
                for index, report in enumerate(reports)
                if report["bias"] != reports[0]["bias"]
            ]
            if mismatched_bias:
                raise ValueError(
                    "Mistral5 shared host pools require equal effective Mamba bias; "
                    f"mismatched ranks: {mismatched_bias}"
                )

            mismatched = [
                share_group.ranks[index]
                for index, report in enumerate(reports)
                if report["layout"] != layout_metadata
            ]
            if mismatched:
                raise ValueError(
                    "Mistral5 shared host pools require equal layouts across "
                    f"attention-TP ranks; mismatched ranks: {mismatched}"
                )

            remaining_kv_bytes = machine_bytes - sum(
                report["private_bytes"] for report in reports
            )
            if remaining_kv_bytes < page_size * row_bytes:
                raise ValueError(
                    "Mistral5 HiCache fixed size leaves less than one KV host page"
                )

            # Charge each shared mapping's OS-page padding once in the physical
            # budget, while retaining whole token pages for the shared pool.
            rounded_tokens = (
                int(remaining_kv_bytes // (page_size * row_bytes)) * page_size
            )
            while rounded_tokens > 0:
                mapping_lengths = [
                    rounded_tokens * kv_bytes_per_token,
                    rounded_tokens * index_bytes_per_token,
                    rounded_tokens * scale_bytes_per_token,
                ]
                mapped_bytes = _shared_mapping_bytes(rounded_tokens, shared_widths)
                if mapped_bytes <= remaining_kv_bytes:
                    break
                rounded_tokens -= page_size
            if rounded_tokens <= 0:
                raise ValueError(
                    "Mistral5 HiCache fixed size leaves less than one KV host page"
                )
            _check_shared_host_memory(share_group, mapping_lengths)
        except BaseException:
            if mamba_host_pool is not None:
                mamba_host_pool.destroy()
            raise

    # HostKVCache adds one page after flooring the requested slot count.  Ask
    # for one fewer token than the desired rounded capacity so the anchor and
    # both anchor-sized sidecars follow that rounded capacity.
    requested_tokens = rounded_tokens - 1
    kv_host_size = requested_tokens * kv_bytes_per_token / 1e9
    if kv_host_size <= 0:
        mamba_host_pool.destroy()
        raise ValueError("Mistral5 HiCache fixed size would fall back to ratio sizing")
    return kv_host_size, mamba_host_pool


def build_kv_host_pool(
    *,
    kv_pool: Any,
    page_size: int,
    server_args: ServerArgs,
    use_mla: bool,
    override_kv_cache_dim: Optional[int] = None,
    host_size: Optional[float] = None,
    mtp_draft_device_pools: tuple[Any, ...] = (),
    pool_label: str = "kv",
    share_across_ranks: bool = False,
):
    kv_host_pool_cls = (
        MLATokenToKVPoolHost if use_mla else get_mha_host_pool_cls(kv_pool)
    )
    kwargs = {}
    if override_kv_cache_dim is not None:
        kwargs["override_kv_cache_dim"] = override_kv_cache_dim
    if mtp_draft_device_pools:
        kwargs["mtp_draft_device_pools"] = mtp_draft_device_pools
    parallel = get_parallel()
    if parallel.dcp_enabled:
        assert use_mla, (
            "HiCache + DCP is only wired for the MLA host pool; the MHA host "
            "pool has no DCP index translation."
        )
        kwargs["dcp_size"] = parallel.attn_dcp_size
        kwargs["dcp_rank"] = parallel.attn_dcp_rank
    return kv_host_pool_cls(
        kv_pool,
        get_memory().hicache_ratio,
        get_memory().hicache_size if host_size is None else host_size,
        page_size,
        get_memory().hicache_mem_layout,
        allocator_type=(
            SHARED_ALLOCATOR_TYPE if share_across_ranks else _get_allocator_type()
        ),
        pool_label=pool_label,
        **kwargs,
    )


def _split_hicache_size(
    hicache_size: int, kv_pools: tuple[Any, ...]
) -> tuple[float, ...]:
    device_pool_sizes = []
    for kv_pool in kv_pools:
        size_bytes = kv_pool.get_kv_size_bytes()
        device_pool_sizes.append(
            sum(size_bytes) if isinstance(size_bytes, tuple) else size_bytes
        )
    total_device_pool_size = sum(device_pool_sizes)
    return tuple(
        hicache_size * size_bytes / total_device_pool_size
        for size_bytes in device_pool_sizes
    )


def _bias_mamba_host_size(
    mamba_host_size: float, *, budget_gb: Optional[float] = None
) -> float:
    """Move host gigabytes from the KV/QSA budget onto Mamba.

    The proportional split follows GPU pool bytes and leaves about 110 host
    Mamba slots. ``SGLANG_HICACHE_MAMBA_EXTRA_GB`` adds slots without growing
    the hicache total or the GPU Mamba pool. KV+QSA keeps at least 16 GB.
    ``budget_gb`` supplies the gathered machine budget for shared TP2; the
    default preserves the published budget for every existing caller.
    """
    raw = os.environ.get("SGLANG_HICACHE_MAMBA_EXTRA_GB", "")
    if not raw:
        return mamba_host_size
    try:
        extra = float(raw)
    except ValueError:
        logger.warning("Ignoring invalid SGLANG_HICACHE_MAMBA_EXTRA_GB=%r", raw)
        return mamba_host_size
    if extra <= 0:
        return mamba_host_size
    budget = float(get_memory().hicache_size if budget_gb is None else budget_gb)
    floor = 16.0
    grown = min(mamba_host_size + extra, max(mamba_host_size, budget - floor))
    if grown > mamba_host_size:
        logger.info(
            "Mamba host pool bias: %.2f GB -> %.2f GB (requested extra %.2f GB)",
            mamba_host_size,
            grown,
            extra,
        )
    return grown


def build_pool_entry(
    *,
    name: PoolName,
    host_pool: Any,
    device_pool: Any,
    layer_mapping: dict[int, int],
    transfer_layer_num: int,
    is_anchor: bool = False,
    host_evict_fn: Optional[Callable[[int], Any]] = None,
    device_evict_fn: Optional[Callable[[int], Any]] = None,
    device_alloc_fn: Optional[Callable[[int], Any]] = None,
    device_free_fn: Optional[Callable[[Any], Any]] = None,
    packed_draft_device_pools: tuple[Any, ...] = (),
) -> PoolEntry:
    return PoolEntry(
        name=name,
        host_pool=host_pool,
        device_pool=device_pool,
        layer_mapper=_make_layer_mapper(layer_mapping, transfer_layer_num),
        is_primary_index_anchor=is_anchor,
        host_evict_fn=host_evict_fn,
        device_evict_fn=device_evict_fn,
        device_alloc_fn=device_alloc_fn,
        device_free_fn=device_free_fn,
        packed_draft_device_pools=packed_draft_device_pools,
    )


def build_draft_swa_entry(
    *,
    params: CacheInitParams,
    page_size: int,
    target_host_logical_size: int,
    host_swa_evict_fn: Optional[Callable[[int], Any]] = None,
    device_swa_evict_fn: Optional[Callable[[int], Any]] = None,
):
    """HiCache entry for a windowed DFLASH draft's bounded KV sub-pool.

    The draft's windowed slots are a sliding-window store even when the target
    has no sliding-window layers, so they ride the SWA entry the hybrid-SWA
    stacks already build: its own host tier, `PoolHitPolicy.TRAILING_PAGES`
    semantics from the component side, and device slots allocated/freed by the
    windowed allocator that borrowed the target's full allocator.

    The host tier is sized by the same ratio every other draft sidecar uses: the
    target host pool's logical slot count over the draft pool's own slots. Draft
    host capacity therefore follows the target's ordinary --hicache-size budget
    and is independent of how few draft GPU slots were allocated -- the draft is
    an additional sidecar, as it has always been, and takes nothing away from the
    target's host budget.
    """
    swa_kv_pool = params.draft_swa_device_pool
    swa_attn_allocator = params.token_to_kv_pool_allocator.swa_attn_allocator
    swa_host_pool = _build_mha_mla_host_pool(
        pool=swa_kv_pool,
        host_to_device_ratio=target_host_logical_size / swa_kv_pool.size,
        page_size=page_size,
        layout=get_memory().hicache_mem_layout,
        allocator_type=_get_allocator_type(),
        pool_label="draft_swa",
    )
    return build_pool_entry(
        name=PoolName.SWA,
        host_pool=swa_host_pool,
        device_pool=swa_kv_pool,
        layer_mapping={i: i for i in range(swa_kv_pool.layer_num)},
        transfer_layer_num=swa_host_pool.layer_num,
        host_evict_fn=host_swa_evict_fn,
        device_evict_fn=device_swa_evict_fn,
        device_alloc_fn=swa_attn_allocator.alloc,
        device_free_fn=swa_attn_allocator.free,
    )


def build_kv_only_group(
    *,
    page_size: int,
    server_args: ServerArgs,
    kv_pool: Any,
    full_layer_mapping: dict[int, int],
    use_mla: bool,
    override_kv_cache_dim: Optional[int] = None,
    host_size: Optional[float] = None,
    mtp_draft_device_pools: tuple[Any, ...] = (),
) -> HostPoolGroup:
    """Anchor-only host pool group for a flat MHA/MLA device pool."""
    transfer_layer_num = len(full_layer_mapping)
    kv_host_pool = build_kv_host_pool(
        kv_pool=kv_pool,
        page_size=page_size,
        server_args=server_args,
        use_mla=use_mla,
        override_kv_cache_dim=override_kv_cache_dim,
        host_size=host_size,
        mtp_draft_device_pools=mtp_draft_device_pools,
    )
    if mtp_draft_device_pools:
        full_layer_mapping = _with_mtp_layer_mapping(
            full_layer_mapping,
            transfer_layer_start=transfer_layer_num,
            target_device_layer_num=kv_pool.layer_num,
            draft_layer_num=len(mtp_draft_device_pools),
        )
    return HostPoolGroup(
        [
            build_pool_entry(
                name=PoolName.KV,
                host_pool=kv_host_pool,
                device_pool=kv_pool,
                layer_mapping=full_layer_mapping,
                transfer_layer_num=transfer_layer_num + len(mtp_draft_device_pools),
                is_anchor=True,
                packed_draft_device_pools=mtp_draft_device_pools,
            )
        ]
    )


def build_hybrid_swa_group(
    *,
    page_size: int,
    server_args: ServerArgs,
    full_kv_pool: Any,
    swa_kv_pool: Any,
    full_layer_mapping: dict[int, int],
    swa_layer_mapping: dict[int, int],
    use_mla: bool,
    kv_host_size: Optional[float] = None,
    swa_host_size: Optional[float] = None,
    host_swa_evict_fn: Optional[Callable[[int], Any]] = None,
    device_swa_evict_fn: Optional[Callable[[int], Any]] = None,
    swa_attn_allocator: Any = None,
    mtp_swa_device_pools: tuple[Any, ...] = (),
) -> HostPoolGroup:
    """Anchor (full) + SWA host pool group for a hybrid-SWA device pool."""
    transfer_layer_num = len(full_layer_mapping | swa_layer_mapping)
    kv_host_pool = build_kv_host_pool(
        kv_pool=full_kv_pool,
        page_size=page_size,
        server_args=server_args,
        use_mla=use_mla,
        host_size=kv_host_size,
        pool_label="full",
    )
    swa_host_pool = build_kv_host_pool(
        kv_pool=swa_kv_pool,
        page_size=page_size,
        server_args=server_args,
        use_mla=use_mla,
        host_size=swa_host_size,
        mtp_draft_device_pools=mtp_swa_device_pools,
        pool_label="swa",
    )
    if mtp_swa_device_pools:
        swa_layer_mapping = _with_mtp_layer_mapping(
            swa_layer_mapping,
            transfer_layer_start=transfer_layer_num,
            target_device_layer_num=swa_kv_pool.layer_num,
            draft_layer_num=len(mtp_swa_device_pools),
        )
    return HostPoolGroup(
        [
            build_pool_entry(
                name=PoolName.KV,
                host_pool=kv_host_pool,
                device_pool=full_kv_pool,
                layer_mapping=full_layer_mapping,
                transfer_layer_num=transfer_layer_num,
                is_anchor=True,
            ),
            build_pool_entry(
                name=PoolName.SWA,
                host_pool=swa_host_pool,
                device_pool=swa_kv_pool,
                layer_mapping=swa_layer_mapping,
                transfer_layer_num=transfer_layer_num + len(mtp_swa_device_pools),
                host_evict_fn=host_swa_evict_fn,
                device_evict_fn=device_swa_evict_fn,
                device_alloc_fn=(
                    swa_attn_allocator.alloc if swa_attn_allocator is not None else None
                ),
                device_free_fn=(
                    swa_attn_allocator.free if swa_attn_allocator is not None else None
                ),
                packed_draft_device_pools=mtp_swa_device_pools,
            ),
        ]
    )


def build_kv_only_stack(
    *,
    params: CacheInitParams,
    server_args: ServerArgs,
    kv_pool: Any,
    full_layer_mapping: dict[int, int],
    load_cache_event,
    storage_backend: Optional[str],
    use_mla: bool,
    override_kv_cache_dim: Optional[int] = None,
    prefetch_threshold: int = 256,
    model_name: Optional[str] = None,
    storage_backend_extra_config: Optional[dict] = None,
    enable_storage_metrics: bool = False,
) -> tuple[HostPoolGroup, HybridCacheController]:
    transfer_layer_num = len(full_layer_mapping)
    host_pool_group = build_kv_only_group(
        page_size=params.page_size,
        server_args=server_args,
        kv_pool=kv_pool,
        full_layer_mapping=full_layer_mapping,
        use_mla=use_mla,
        override_kv_cache_dim=override_kv_cache_dim,
        mtp_draft_device_pools=params.mtp_draft_device_pools,
    )
    cache_controller = HybridCacheController(
        params.token_to_kv_pool_allocator,
        host_pool_group,
        params.page_size,
        params.tp_cache_group,
        load_cache_event=load_cache_event,
        attn_cp_group=params.attn_cp_cache_group,
        attn_tp_group=params.attn_tp_cache_group,
        pp_group=params.pp_cache_group,
        write_policy=get_memory().hicache_write_policy,
        io_backend=get_memory().hicache_io_backend,
        storage_backend=storage_backend,
        prefetch_threshold=prefetch_threshold,
        model_name=model_name,
        storage_backend_extra_config=storage_backend_extra_config,
        transfer_layer_num=transfer_layer_num,
        enable_storage_metrics=enable_storage_metrics,
        host_memory_mode=server_args.hicache_host_memory_mode,
    )
    return host_pool_group, cache_controller


def build_hybrid_swa_stack(
    *,
    params: CacheInitParams,
    server_args: ServerArgs,
    full_kv_pool: Any,
    swa_kv_pool: Any,
    full_layer_mapping: dict[int, int],
    swa_layer_mapping: dict[int, int],
    load_cache_event,
    storage_backend: Optional[str],
    use_mla: bool,
    host_swa_evict_fn: Optional[Callable[[int], Any]] = None,
    device_swa_evict_fn: Optional[Callable[[int], Any]] = None,
    prefetch_threshold: int = 256,
    model_name: Optional[str] = None,
    storage_backend_extra_config: Optional[dict] = None,
    enable_storage_metrics: bool = False,
) -> tuple[HostPoolGroup, HybridCacheController]:
    transfer_layer_num = len(full_layer_mapping | swa_layer_mapping)
    # MTP draft pools follow the target SWA layout; select their SWA storage.
    mtp_swa_device_pools = tuple(
        pool.swa_kv_pool for pool in params.mtp_draft_device_pools
    )

    kv_host_size = swa_host_size = None
    if get_memory().hicache_size > 0:
        kv_host_size, swa_host_size = _split_hicache_size(
            get_memory().hicache_size, (full_kv_pool, swa_kv_pool)
        )

    host_pool_group = build_hybrid_swa_group(
        page_size=params.page_size,
        server_args=server_args,
        full_kv_pool=full_kv_pool,
        swa_kv_pool=swa_kv_pool,
        full_layer_mapping=full_layer_mapping,
        swa_layer_mapping=swa_layer_mapping,
        use_mla=use_mla,
        kv_host_size=kv_host_size,
        swa_host_size=swa_host_size,
        host_swa_evict_fn=host_swa_evict_fn,
        device_swa_evict_fn=device_swa_evict_fn,
        # For SWA hybrid, device allocation goes through the inner allocator.
        swa_attn_allocator=params.token_to_kv_pool_allocator.swa_attn_allocator,
        mtp_swa_device_pools=mtp_swa_device_pools,
    )
    cache_controller = HybridCacheController(
        params.token_to_kv_pool_allocator,
        host_pool_group,
        params.page_size,
        params.tp_cache_group,
        load_cache_event=load_cache_event,
        attn_cp_group=params.attn_cp_cache_group,
        attn_tp_group=params.attn_tp_cache_group,
        pp_group=params.pp_cache_group,
        write_policy=get_memory().hicache_write_policy,
        io_backend=get_memory().hicache_io_backend,
        storage_backend=storage_backend,
        prefetch_threshold=prefetch_threshold,
        model_name=model_name,
        storage_backend_extra_config=storage_backend_extra_config,
        transfer_layer_num=transfer_layer_num,
        enable_storage_metrics=enable_storage_metrics,
        host_memory_mode=server_args.hicache_host_memory_mode,
    )
    return host_pool_group, cache_controller


def _deepseek_v4_num_host_pages(
    *,
    params: CacheInitParams,
    kvcache: Any,
    page_size: int,
    swa_page_size: int,
) -> tuple[int, int]:
    allocator = params.token_to_kv_pool_allocator
    device_full_size = getattr(allocator, "size_full", kvcache.size)
    device_full_pages = (device_full_size + page_size - 1) // page_size

    device_swa_pages = (kvcache.swa_size + swa_page_size - 1) // swa_page_size

    if get_memory().hicache_size > 0:
        raise ValueError(
            "DeepSeek V4 HiCache currently does not support --hicache-size; "
            "use --hicache-ratio instead."
        )
    ratio = get_memory().hicache_ratio
    full_host_pages = int(device_full_pages * ratio)
    swa_host_pages = int(device_swa_pages * ratio)
    return full_host_pages, swa_host_pages


def _dsv4_compressed_region_buffers(kvcache: Any, ratio: int) -> tuple[list, int]:
    """
    Resolve ``(device_buffers, item_bytes)`` for a DeepSeek V4 C4/C128 main-KV
    HiCache pool, hiding the device KV layout from the stack builder.
    """
    if getattr(kvcache, "_unified_kv", False):
        return kvcache.unified_region_buffers(ratio)
    pool = kvcache.c4_kv_pool if ratio == 4 else kvcache.c128_kv_pool
    return pool.kv_buffer, pool.bytes_per_page_padded


def build_deepseek_v4_hicache_stack(
    *,
    params: CacheInitParams,
    server_args: ServerArgs,
    kvcache: Any,
    load_cache_event,
    storage_backend: Optional[str],
    host_swa_evict_fn: Optional[Callable[[int], Any]] = None,
    device_swa_evict_fn: Optional[Callable[[int], Any]] = None,
    prefetch_threshold: int = 256,
    model_name: Optional[str] = None,
    storage_backend_extra_config: Optional[dict] = None,
    enable_storage_metrics: bool = False,
) -> tuple[HostPoolGroup, HybridCacheController]:
    page_size = params.page_size
    transfer_layer_num = kvcache.end_layer - kvcache.start_layer
    full_layer_mapping = {layer_id: layer_id for layer_id in range(transfer_layer_num)}

    is_unified_kv = getattr(kvcache, "_unified_kv", False)
    mtp_swa_device_buffers = []
    if is_unified_kv:
        # unified_kv keeps the SWA ring inside the unified pool and never offloads it,
        # so there is no separate SWA host pool to map.
        swa_layer_mapping = {}
    else:
        if len(kvcache.swa_kv_pool.kv_buffer) != transfer_layer_num:
            raise ValueError(
                "DeepSeek V4 SWA KV pool must be PP-stage-local: "
                f"got {len(kvcache.swa_kv_pool.kv_buffer)} buffers for "
                f"{transfer_layer_num} local layers"
            )
        swa_layer_mapping = {
            layer_id: layer_id for layer_id in range(transfer_layer_num)
        }
        # Keep every uncompressed draft SWA layer after the target SWA layers.
        # NextN has one layer per pool, while DSpark keeps all stages in one pool.
        mtp_swa_device_buffers = [
            buffer
            for pool in params.mtp_draft_device_pools
            for buffer in pool.swa_kv_pool.kv_buffer
        ]
        swa_layer_mapping = _with_mtp_layer_mapping(
            swa_layer_mapping,
            transfer_layer_start=transfer_layer_num,
            target_device_layer_num=transfer_layer_num,
            draft_layer_num=len(mtp_swa_device_buffers),
        )

    c4_layer_mapping = {}
    c128_layer_mapping = {}
    c4_state_local_layers = []
    c4_state_global_layers = []
    for local_layer_id, layer_item in enumerate(
        kvcache.layer_mapping[kvcache.start_layer : kvcache.end_layer]
    ):
        global_layer_id = kvcache.start_layer + local_layer_id
        if layer_item.compress_ratio == 4:
            c4_layer_mapping[local_layer_id] = layer_item.compress_layer_id
            c4_state_local_layers.append(local_layer_id)
            c4_state_global_layers.append(global_layer_id)
        elif layer_item.compress_ratio == 128:
            c128_layer_mapping[local_layer_id] = layer_item.compress_layer_id

    c4_state_mapping = {
        layer_id: local_id for local_id, layer_id in enumerate(c4_state_local_layers)
    }
    num_host_pages, swa_num_host_pages = _deepseek_v4_num_host_pages(
        params=params,
        kvcache=kvcache,
        page_size=page_size,
        swa_page_size=kvcache.swa_page_size,
    )

    logical_host_pool = LogicalHostPool(
        num_host_pages * page_size, page_size, layout=get_memory().hicache_mem_layout
    )
    entries = [
        build_pool_entry(
            name=PoolName.KV,
            host_pool=logical_host_pool,
            device_pool=kvcache,
            layer_mapping=full_layer_mapping,
            transfer_layer_num=transfer_layer_num,
            is_anchor=True,
        ),
    ]

    if not is_unified_kv:
        swa_host_pool = DeepSeekV4PagedHostPool(
            pool_name=str(PoolName.SWA),
            device_buffers=[
                *kvcache.swa_kv_pool.kv_buffer,
                *mtp_swa_device_buffers,
            ],
            item_bytes=kvcache.swa_kv_pool.bytes_per_page_padded,
            num_host_pages=swa_num_host_pages,
            slot_page_size=kvcache.swa_page_size,
            layout=get_memory().hicache_mem_layout,
            allocator_type=_get_allocator_type(),
        )
        swa_attn_allocator = params.token_to_kv_pool_allocator.swa_attn_allocator
        entries.append(
            build_pool_entry(
                name=PoolName.SWA,
                host_pool=swa_host_pool,
                device_pool=kvcache.swa_kv_pool,
                layer_mapping=swa_layer_mapping,
                transfer_layer_num=transfer_layer_num + len(mtp_swa_device_buffers),
                host_evict_fn=host_swa_evict_fn,
                device_evict_fn=device_swa_evict_fn,
                device_alloc_fn=swa_attn_allocator.alloc,
                device_free_fn=swa_attn_allocator.free,
                packed_draft_device_pools=tuple(mtp_swa_device_buffers),
            )
        )

    if c4_layer_mapping:
        c4_device_buffers, c4_item_bytes = _dsv4_compressed_region_buffers(kvcache, 4)
        c4_host_pool = DeepSeekV4PagedHostPool(
            pool_name=str(PoolName.DEEPSEEK_V4_C4),
            device_buffers=c4_device_buffers,
            item_bytes=c4_item_bytes,
            num_host_pages=num_host_pages,
            slot_page_size=page_size,
            layout=get_memory().hicache_mem_layout,
            allocator_type=_get_allocator_type(),
        )
        c4_indexer_host_pool = DeepSeekV4PagedHostPool(
            pool_name=str(PoolName.DEEPSEEK_V4_C4_INDEXER),
            device_buffers=kvcache.c4_indexer_kv_pool.index_k_with_scale_buffer,
            item_bytes=(
                kvcache.c4_indexer_kv_pool.index_k_with_scale_buffer[0].shape[1]
                * kvcache.c4_indexer_kv_pool.index_k_with_scale_buffer[0].element_size()
            ),
            num_host_pages=num_host_pages,
            slot_page_size=page_size,
            layout=get_memory().hicache_mem_layout,
            allocator_type=_get_allocator_type(),
        )
        entries.extend(
            [
                build_pool_entry(
                    name=PoolName.DEEPSEEK_V4_C4,
                    host_pool=c4_host_pool,
                    device_pool=kvcache.c4_kv_pool,
                    layer_mapping=c4_layer_mapping,
                    transfer_layer_num=transfer_layer_num,
                ),
                build_pool_entry(
                    name=PoolName.DEEPSEEK_V4_C4_INDEXER,
                    host_pool=c4_indexer_host_pool,
                    device_pool=kvcache.c4_indexer_kv_pool,
                    layer_mapping=c4_layer_mapping,
                    transfer_layer_num=transfer_layer_num,
                ),
            ]
        )

        if not is_unified_kv:
            c4_state_host_pool = DeepSeekV4StateHostPool(
                pool_name=str(PoolName.DEEPSEEK_V4_C4_STATE),
                state_pools=[
                    kvcache.compress_state_pools[layer_id]
                    for layer_id in c4_state_global_layers
                ],
                num_host_pages=swa_num_host_pages,
                swa_page_size=kvcache.swa_page_size,
                layout=get_memory().hicache_mem_layout,
                allocator_type=_get_allocator_type(),
            )
            c4_indexer_state_host_pool = DeepSeekV4StateHostPool(
                pool_name=str(PoolName.DEEPSEEK_V4_C4_INDEXER_STATE),
                state_pools=[
                    kvcache.indexer_compress_state_pools[layer_id]
                    for layer_id in c4_state_global_layers
                ],
                num_host_pages=swa_num_host_pages,
                swa_page_size=kvcache.swa_page_size,
                layout=get_memory().hicache_mem_layout,
                allocator_type=_get_allocator_type(),
            )
            entries.extend(
                [
                    build_pool_entry(
                        name=PoolName.DEEPSEEK_V4_C4_STATE,
                        host_pool=c4_state_host_pool,
                        device_pool=None,
                        layer_mapping=c4_state_mapping,
                        transfer_layer_num=transfer_layer_num,
                    ),
                    build_pool_entry(
                        name=PoolName.DEEPSEEK_V4_C4_INDEXER_STATE,
                        host_pool=c4_indexer_state_host_pool,
                        device_pool=None,
                        layer_mapping=c4_state_mapping,
                        transfer_layer_num=transfer_layer_num,
                    ),
                ]
            )

    if c128_layer_mapping:
        c128_device_buffers, c128_item_bytes = _dsv4_compressed_region_buffers(
            kvcache, 128
        )
        c128_host_pool = DeepSeekV4PagedHostPool(
            pool_name=str(PoolName.DEEPSEEK_V4_C128),
            device_buffers=c128_device_buffers,
            item_bytes=c128_item_bytes,
            num_host_pages=num_host_pages,
            slot_page_size=page_size,
            layout=get_memory().hicache_mem_layout,
            allocator_type=_get_allocator_type(),
        )
        # C128 state pool is intentionally not registered with hicache.
        # page_size=256 % 128 == 0, so state pool is not consumed on load.
        entries.extend(
            [
                build_pool_entry(
                    name=PoolName.DEEPSEEK_V4_C128,
                    host_pool=c128_host_pool,
                    device_pool=kvcache.c128_kv_pool,
                    layer_mapping=c128_layer_mapping,
                    transfer_layer_num=transfer_layer_num,
                ),
            ]
        )

    host_pool_group = HostPoolGroup(entries)
    cache_controller = HybridCacheController(
        params.token_to_kv_pool_allocator,
        host_pool_group,
        page_size,
        params.tp_cache_group,
        load_cache_event=load_cache_event,
        attn_cp_group=params.attn_cp_cache_group,
        attn_tp_group=params.attn_tp_cache_group,
        pp_group=params.pp_cache_group,
        write_policy=get_memory().hicache_write_policy,
        io_backend=get_memory().hicache_io_backend,
        storage_backend=storage_backend,
        prefetch_threshold=prefetch_threshold,
        model_name=model_name,
        storage_backend_extra_config=storage_backend_extra_config,
        transfer_layer_num=transfer_layer_num,
        enable_storage_metrics=enable_storage_metrics,
        host_memory_mode=server_args.hicache_host_memory_mode,
    )
    return host_pool_group, cache_controller


def build_hybrid_mamba_stack(
    *,
    params: CacheInitParams,
    server_args: ServerArgs,
    kv_pool: Any,
    mamba_pool: Any,
    qsa_pool: Any = None,
    full_layer_mapping: dict[int, int],
    mamba_layer_mapping: dict[int, int],
    load_cache_event,
    storage_backend: Optional[str],
    use_mla: bool,
    host_mamba_evict_fn: Optional[Callable[[int], Any]] = None,
    device_mamba_evict_fn: Optional[Callable[[int], Any]] = None,
    prefetch_threshold: int = 256,
    model_name: Optional[str] = None,
    storage_backend_extra_config: Optional[dict] = None,
    enable_storage_metrics: bool = False,
) -> tuple[HostPoolGroup, HybridCacheController]:
    mistral5_pool = _as_mistral5_dsa_pool(kv_pool)
    target_full_layer_mapping = full_layer_mapping
    mamba_allocator = params.req_to_token_pool.mamba_allocator
    share_group = None
    if mistral5_pool is not None:
        kv_pool = mistral5_pool.full_kv_pool
        mtp_draft_device_pools = _mistral5_draft_pools(
            params.mtp_draft_device_pools, kv_pool
        )
        _validate_mistral5_native_stack(
            server_args=server_args,
            storage_backend=storage_backend,
            params=params,
            device_pool=mistral5_pool,
            kv_pool=kv_pool,
        )
        if qsa_pool is not None:
            raise NotImplementedError("Mistral5 HiCache does not support QSA packing")
        if use_mla:
            raise NotImplementedError("Mistral5 HiCache requires the MHA path")
        transfer_layer_num = _mamba_transfer_layer_num(
            full_layer_mapping, mamba_layer_mapping, mistral5=True
        )
        attn_tp_group = get_parallel().attn_tp_group
        if attn_tp_group.world_size > 1:
            share_group = attn_tp_group
    else:
        transfer_layer_num = len(full_layer_mapping | mamba_layer_mapping)
        mtp_draft_device_pools = tuple(
            pool.full_kv_pool for pool in params.mtp_draft_device_pools
        )
    mtp_qsa_device_pools = tuple(
        pool
        for pool in params.mtp_draft_device_pools
        if hasattr(pool, "qsa_compressed_k_buffer_pool")
    )
    fixed_share_kwargs = {}
    anchor_share_kwargs = {}
    if share_group is not None:
        fixed_share_kwargs["share_group"] = share_group
        anchor_share_kwargs["share_across_ranks"] = True
    kv_host_size, mamba_host_size = None, 0
    mamba_host_pool = None
    if share_group is not None or get_memory().hicache_size > 0:
        if mistral5_pool is not None:
            kv_host_size, mamba_host_pool = _mistral5_fixed_host_pools(
                hicache_size=get_memory().hicache_size,
                device_pool=mistral5_pool,
                kv_pool=kv_pool,
                draft_pools=mtp_draft_device_pools,
                mamba_pool=mamba_pool,
                page_size=params.page_size,
                **fixed_share_kwargs,
            )
        elif qsa_pool is None:
            kv_host_size, mamba_host_size = _split_hicache_size(
                get_memory().hicache_size, (kv_pool, mamba_pool)
            )
            biased = _bias_mamba_host_size(mamba_host_size)
            kv_host_size = max(0.0, kv_host_size - (biased - mamba_host_size))
            mamba_host_size = biased
        else:
            qsa_pools = (qsa_pool, *mtp_qsa_device_pools)
            kv_device_bytes = sum(kv_pool.get_kv_size_bytes()) + sum(
                sum(pool.get_kv_size_bytes()) for pool in mtp_draft_device_pools
            )
            qsa_device_bytes = sum(
                tensor.numel() * tensor.element_size()
                for pool in qsa_pools
                for tensor in pool.qsa_compressed_k_buffer_pool
            )
            mamba_device_bytes = mamba_pool.get_kv_size_bytes()
            total_device_bytes = kv_device_bytes + qsa_device_bytes + mamba_device_bytes
            mamba_host_size = (
                get_memory().hicache_size * mamba_device_bytes / total_device_bytes
            )
            mamba_host_size = _bias_mamba_host_size(mamba_host_size)
            kv_qsa_budget = get_memory().hicache_size - mamba_host_size
            kv_bytes_per_token = (
                (
                    kv_pool.head_dim * 9 // 16
                    if getattr(
                        getattr(kv_pool, "quant_method", None), "qsa_packed_kv", False
                    )
                    else kv_pool.head_dim
                )
                * kv_pool.head_num
                * (
                    kv_pool.layer_num
                    + sum(pool.layer_num for pool in mtp_draft_device_pools)
                )
                * kv_pool.store_dtype.itemsize
                * 2
            )
            qsa_bytes_per_token = QSACompressedPoolHost.bytes_per_full_token(qsa_pools)
            host_tokens = int(
                kv_qsa_budget * 1e9 // (kv_bytes_per_token + qsa_bytes_per_token)
            )
            kv_host_size = host_tokens * kv_bytes_per_token / 1e9
    kv_host_pool = None
    anchor_error = None
    try:
        kv_host_pool = build_kv_host_pool(
            kv_pool=kv_pool,
            page_size=params.page_size,
            server_args=server_args,
            use_mla=use_mla,
            host_size=kv_host_size,
            mtp_draft_device_pools=mtp_draft_device_pools,
            **anchor_share_kwargs,
        )
    except Exception as exc:
        if share_group is None:
            raise
        anchor_error = exc

    if share_group is not None:
        from sglang.srt.mem_cache.pool_host.shared import gather_setup_errors

        try:
            failures = gather_setup_errors(anchor_error, share_group)
        except BaseException:
            _destroy_host_pools((kv_host_pool, mamba_host_pool))
            raise
        if failures:
            _destroy_host_pools((kv_host_pool, mamba_host_pool))
            raise RuntimeError(f"Shared MHA setup failed: {failures}")
    if mtp_draft_device_pools:
        full_layer_mapping = _with_mtp_layer_mapping(
            full_layer_mapping,
            transfer_layer_start=transfer_layer_num,
            target_device_layer_num=kv_pool.layer_num,
            draft_layer_num=len(mtp_draft_device_pools),
        )
    if mamba_host_pool is None:
        mamba_host_pool = MambaPoolHost(
            mamba_pool,
            get_memory().hicache_ratio,
            mamba_host_size,
            allocator_type=_get_allocator_type(),
            layout=get_memory().hicache_mem_layout,
        )
    entries = [
        build_pool_entry(
            name=PoolName.KV,
            host_pool=kv_host_pool,
            device_pool=kv_pool,
            layer_mapping=full_layer_mapping,
            transfer_layer_num=transfer_layer_num + len(mtp_draft_device_pools),
            is_anchor=True,
            packed_draft_device_pools=mtp_draft_device_pools,
        ),
        build_pool_entry(
            name=PoolName.MAMBA,
            host_pool=mamba_host_pool,
            device_pool=mamba_pool,
            layer_mapping=mamba_layer_mapping,
            transfer_layer_num=transfer_layer_num,
            host_evict_fn=host_mamba_evict_fn,
            device_evict_fn=device_mamba_evict_fn,
            device_alloc_fn=mamba_allocator.alloc,
            device_free_fn=mamba_allocator.free,
        ),
    ]
    if qsa_pool is not None:
        qsa_host_pool = QSACompressedPoolHost(
            qsa_pool,
            kv_host_pool,
            get_memory().hicache_mem_layout,
            draft_device_pools=mtp_qsa_device_pools,
            allocator_type=_get_allocator_type(),
        )
        entries.append(
            build_pool_entry(
                name=PoolName.QSA_COMPRESSED,
                host_pool=qsa_host_pool,
                device_pool=qsa_pool,
                layer_mapping=full_layer_mapping,
                transfer_layer_num=transfer_layer_num + len(mtp_qsa_device_pools),
                packed_draft_device_pools=mtp_qsa_device_pools,
            )
        )
    if mistral5_pool is not None:
        from sglang.srt.mem_cache.pool_host.mistral5 import Mistral5PagePoolHost

        for name, scales in (
            (PoolName.INDEXER, False),
            (PoolName.KV_SCALES, True),
        ):
            sidecar_host_pool = None
            sidecar_error = None
            try:
                sidecar_host_pool = Mistral5PagePoolHost(
                    mistral5_pool,
                    kv_host_pool,
                    get_memory().hicache_mem_layout,
                    scales=scales,
                    allocator_type=(
                        SHARED_ALLOCATOR_TYPE
                        if share_group is not None
                        else _get_allocator_type()
                    ),
                )
            except Exception as exc:
                if share_group is None:
                    raise
                sidecar_error = exc

            if share_group is not None:
                from sglang.srt.mem_cache.pool_host.shared import gather_setup_errors

                try:
                    failures = gather_setup_errors(sidecar_error, share_group)
                except BaseException:
                    _destroy_host_pools(
                        [
                            sidecar_host_pool,
                            *(entry.host_pool for entry in entries),
                        ]
                    )
                    raise
                if failures:
                    _destroy_host_pools(
                        [
                            sidecar_host_pool,
                            *(entry.host_pool for entry in entries),
                        ]
                    )
                    raise RuntimeError(
                        f"Shared sidecar setup failed for {name}: {failures}"
                    )
            entries.append(
                build_pool_entry(
                    name=name,
                    host_pool=sidecar_host_pool,
                    device_pool=mistral5_pool,
                    # Only target full layers use these sidecars.  In particular,
                    # the packed draft has no index or KV-scale sidecar mapping.
                    layer_mapping=target_full_layer_mapping,
                    transfer_layer_num=transfer_layer_num,
                )
            )
    host_pool_group = HostPoolGroup(entries)
    cache_controller = HybridCacheController(
        params.token_to_kv_pool_allocator,
        host_pool_group,
        params.page_size,
        params.tp_cache_group,
        load_cache_event=load_cache_event,
        attn_cp_group=params.attn_cp_cache_group,
        attn_tp_group=params.attn_tp_cache_group,
        pp_group=params.pp_cache_group,
        write_policy=get_memory().hicache_write_policy,
        io_backend=get_memory().hicache_io_backend,
        storage_backend=storage_backend,
        prefetch_threshold=prefetch_threshold,
        model_name=model_name,
        storage_backend_extra_config=storage_backend_extra_config,
        transfer_layer_num=transfer_layer_num,
        enable_storage_metrics=enable_storage_metrics,
        host_memory_mode=server_args.hicache_host_memory_mode,
    )
    return host_pool_group, cache_controller


def build_hybrid_mamba_swa_stack(
    *,
    params: CacheInitParams,
    server_args: ServerArgs,
    full_kv_pool: Any,
    swa_kv_pool: Any,
    mamba_pool: Any,
    full_layer_mapping: dict[int, int],
    swa_layer_mapping: dict[int, int],
    mamba_layer_mapping: dict[int, int],
    page_size: int,
    tp_group,
    load_cache_event,
    attn_cp_group: Optional[torch.distributed.ProcessGroup] = None,
    attn_tp_group: Optional[torch.distributed.ProcessGroup] = None,
    pp_group: Optional[torch.distributed.ProcessGroup] = None,
    storage_backend: Optional[str],
    host_swa_evict_fn: Optional[Callable[[int], Any]] = None,
    device_swa_evict_fn: Optional[Callable[[int], Any]] = None,
    host_mamba_evict_fn: Optional[Callable[[int], Any]] = None,
    device_mamba_evict_fn: Optional[Callable[[int], Any]] = None,
    prefetch_threshold: int = 256,
    model_name: Optional[str] = None,
    storage_backend_extra_config: Optional[dict] = None,
    enable_storage_metrics: bool = False,
) -> tuple[HostPoolGroup, HybridCacheController]:
    transfer_layer_num = len(
        full_layer_mapping | swa_layer_mapping | mamba_layer_mapping
    )
    swa_attn_allocator = params.token_to_kv_pool_allocator.swa_attn_allocator
    mamba_allocator = params.req_to_token_pool.mamba_allocator
    kv_host_size, swa_host_size, mamba_host_size = None, None, 0
    if get_memory().hicache_size > 0:
        kv_host_size, swa_host_size, mamba_host_size = _split_hicache_size(
            get_memory().hicache_size, (full_kv_pool, swa_kv_pool, mamba_pool)
        )
    kv_host_pool = build_kv_host_pool(
        kv_pool=full_kv_pool,
        page_size=page_size,
        server_args=server_args,
        use_mla=False,
        host_size=kv_host_size,
        pool_label="full",
    )
    swa_host_pool = build_kv_host_pool(
        kv_pool=swa_kv_pool,
        page_size=page_size,
        server_args=server_args,
        use_mla=False,
        host_size=swa_host_size,
        pool_label="swa",
    )
    mamba_host_pool = MambaPoolHost(
        mamba_pool,
        get_memory().hicache_ratio,
        mamba_host_size,
        allocator_type=get_memory().hicache_storage_backend,
        layout=get_memory().hicache_mem_layout,
    )
    entries = [
        build_pool_entry(
            name=PoolName.KV,
            host_pool=kv_host_pool,
            device_pool=full_kv_pool,
            layer_mapping=full_layer_mapping,
            transfer_layer_num=transfer_layer_num,
            is_anchor=True,
        ),
        build_pool_entry(
            name=PoolName.SWA,
            host_pool=swa_host_pool,
            device_pool=swa_kv_pool,
            layer_mapping=swa_layer_mapping,
            transfer_layer_num=transfer_layer_num,
            host_evict_fn=host_swa_evict_fn,
            device_evict_fn=device_swa_evict_fn,
            device_alloc_fn=swa_attn_allocator.alloc,
            device_free_fn=swa_attn_allocator.free,
        ),
        build_pool_entry(
            name=PoolName.MAMBA,
            host_pool=mamba_host_pool,
            device_pool=mamba_pool,
            layer_mapping=mamba_layer_mapping,
            transfer_layer_num=transfer_layer_num,
            host_evict_fn=host_mamba_evict_fn,
            device_evict_fn=device_mamba_evict_fn,
            device_alloc_fn=mamba_allocator.alloc,
            device_free_fn=mamba_allocator.free,
        ),
    ]
    host_pool_group = HostPoolGroup(entries)
    cache_controller = HybridCacheController(
        params.token_to_kv_pool_allocator,
        host_pool_group,
        page_size,
        tp_group,
        load_cache_event=load_cache_event,
        attn_cp_group=attn_cp_group,
        attn_tp_group=attn_tp_group,
        pp_group=pp_group,
        write_policy=get_memory().hicache_write_policy,
        io_backend=get_memory().hicache_io_backend,
        storage_backend=storage_backend,
        prefetch_threshold=prefetch_threshold,
        model_name=model_name,
        storage_backend_extra_config=storage_backend_extra_config,
        transfer_layer_num=transfer_layer_num,
        enable_storage_metrics=enable_storage_metrics,
        host_memory_mode=server_args.hicache_host_memory_mode,
    )
    return host_pool_group, cache_controller


def build_anchor_sidecar_stack(
    *,
    params: CacheInitParams,
    server_args: ServerArgs,
    kv_pool: Any,
    sidecar_pool_name: PoolName,
    full_layer_mapping: dict[int, int],
    load_cache_event,
    storage_backend: Optional[str],
    use_mla: bool,
    override_kv_cache_dim: Optional[int] = None,
    sidecar_host_pool_factory: Callable[[Any], Any],
    prefetch_threshold: int = 256,
    model_name: Optional[str] = None,
    storage_backend_extra_config: Optional[dict] = None,
    enable_storage_metrics: bool = False,
) -> tuple[HostPoolGroup, HybridCacheController]:
    transfer_layer_num = len(full_layer_mapping)
    mtp_draft_device_pools = tuple(
        pool for pool in params.mtp_draft_device_pools if pool.index_k_with_scale_buffer
    )
    kv_host_pool = build_kv_host_pool(
        kv_pool=kv_pool,
        page_size=params.page_size,
        server_args=server_args,
        use_mla=use_mla,
        override_kv_cache_dim=override_kv_cache_dim,
        mtp_draft_device_pools=mtp_draft_device_pools,
    )
    sidecar_host_pool = sidecar_host_pool_factory(kv_host_pool)
    # Expose packed MTP tail layers to the controller's flat transfer builder.
    if mtp_draft_device_pools:
        full_layer_mapping = _with_mtp_layer_mapping(
            full_layer_mapping,
            transfer_layer_start=transfer_layer_num,
            target_device_layer_num=kv_pool.layer_num,
            draft_layer_num=len(mtp_draft_device_pools),
        )
    entries = [
        build_pool_entry(
            name=PoolName.KV,
            host_pool=kv_host_pool,
            device_pool=kv_pool,
            layer_mapping=full_layer_mapping,
            transfer_layer_num=transfer_layer_num + len(mtp_draft_device_pools),
            is_anchor=True,
            packed_draft_device_pools=mtp_draft_device_pools,
        ),
        build_pool_entry(
            name=sidecar_pool_name,
            host_pool=sidecar_host_pool,
            device_pool=kv_pool,
            layer_mapping=full_layer_mapping,
            transfer_layer_num=transfer_layer_num + len(mtp_draft_device_pools),
            packed_draft_device_pools=mtp_draft_device_pools,
        ),
    ]
    host_pool_group = HostPoolGroup(entries)
    cache_controller = HybridCacheController(
        params.token_to_kv_pool_allocator,
        host_pool_group,
        params.page_size,
        params.tp_cache_group,
        load_cache_event=load_cache_event,
        attn_cp_group=params.attn_cp_cache_group,
        attn_tp_group=params.attn_tp_cache_group,
        pp_group=params.pp_cache_group,
        write_policy=get_memory().hicache_write_policy,
        io_backend=get_memory().hicache_io_backend,
        storage_backend=storage_backend,
        prefetch_threshold=prefetch_threshold,
        model_name=model_name,
        storage_backend_extra_config=storage_backend_extra_config,
        transfer_layer_num=transfer_layer_num,
        enable_storage_metrics=enable_storage_metrics,
        host_memory_mode=server_args.hicache_host_memory_mode,
    )
    return host_pool_group, cache_controller


def _build_mha_mla_host_pool(
    *,
    pool: Any,
    host_to_device_ratio: float,
    page_size: int,
    layout: str,
    allocator_type: str,
    pool_label: str,
):
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    kwargs = dict(
        host_to_device_ratio=host_to_device_ratio,
        host_size=0,
        page_size=page_size,
        layout=layout,
        allocator_type=allocator_type,
        pool_label=pool_label,
    )
    if isinstance(pool, MHATokenToKVPool):
        return get_mha_host_pool_cls(pool)(pool, **kwargs)
    return MLATokenToKVPoolHost(
        pool,
        override_kv_cache_dim=pool.kv_cache_dim,
        **kwargs,
    )


def build_full_draft_pools(
    *,
    draft_kv_pool: Any,
    tree_cache: Any,
    server_args: ServerArgs,
) -> tuple[list[SidecarPoolSpec], list[PoolEntry]]:
    """Build draft KV/DSA sidecars whose indices follow target full KV."""
    from sglang.srt.mem_cache.memory_pool import (
        DSATokenToKVPool,
        HybridLinearKVPool,
    )

    pool = draft_kv_pool
    if isinstance(pool, HybridLinearKVPool):
        # Hybrid draft runners keep their sole attention layer in this sub-pool.
        pool = pool.full_kv_pool
    if pool.layer_num == 0:
        return [], []

    controller = tree_cache.cache_controller
    host_pool_group = controller.mem_pool_host

    # Note(kpham-sgl): DCP x DSpark draft KV is replicated and spans the virtual
    # loc space, so match the target host's logical_size instead of physical size.
    draft_host_pool = _build_mha_mla_host_pool(
        pool=pool,
        host_to_device_ratio=host_pool_group.logical_size / pool.size,
        page_size=controller.page_size,
        layout=get_memory().hicache_mem_layout,
        allocator_type=_get_allocator_type(),
        pool_label="draft",
    )
    draft_layer_mapping = {i: i for i in range(pool.layer_num)}

    specs = [
        SidecarPoolSpec(
            pool_name=PoolName.DRAFT,
            indices_from_pool=PoolName.KV,
        )
    ]
    entries = [
        build_pool_entry(
            name=PoolName.DRAFT,
            host_pool=draft_host_pool,
            device_pool=pool,
            layer_mapping=draft_layer_mapping,
            transfer_layer_num=draft_host_pool.layer_num,
        )
    ]

    if isinstance(pool, DSATokenToKVPool) and pool.index_k_with_scale_buffer:
        indexer_host_pool = DSAIndexerPoolHost(
            pool,
            draft_host_pool,
            get_memory().hicache_mem_layout,
            allocator_type=_get_allocator_type(),
        )
        specs.append(
            SidecarPoolSpec(
                pool_name=PoolName.DRAFT_INDEXER,
                indices_from_pool=PoolName.KV,
            )
        )
        entries.append(
            build_pool_entry(
                name=PoolName.DRAFT_INDEXER,
                host_pool=indexer_host_pool,
                device_pool=pool,
                layer_mapping=draft_layer_mapping,
                transfer_layer_num=indexer_host_pool.layer_num,
            )
        )

    return specs, entries


def build_swa_draft_pools(
    *,
    draft_kv_pool: Any,
    tree_cache: Any,
    server_args: ServerArgs,
) -> tuple[list[SidecarPoolSpec], list[PoolEntry]]:
    """Build a draft SWA sidecar whose indices follow target SWA."""
    draft_swa_pool = draft_kv_pool.swa_kv_pool
    if draft_swa_pool is None:
        raise NotImplementedError(
            "HiCache draft SWA sidecar requires a non-unified draft SWA pool."
        )
    if draft_swa_pool.layer_num == 0:
        return [], []
    controller = tree_cache.cache_controller
    host_pool_group = controller.mem_pool_host
    target_swa_host_pool = host_pool_group.entry_map[PoolName.SWA].host_pool

    if isinstance(target_swa_host_pool, DeepSeekV4PagedHostPool):
        host_pool = DeepSeekV4PagedHostPool(
            pool_name=str(PoolName.DRAFT_SWA),
            device_buffers=draft_swa_pool.kv_buffer,
            item_bytes=draft_swa_pool.bytes_per_page_padded,
            num_host_pages=target_swa_host_pool.num_host_pages,
            slot_page_size=draft_swa_pool.page_size,
            layout=target_swa_host_pool.layout,
            allocator_type=_get_allocator_type(),
        )
    else:
        host_pool = _build_mha_mla_host_pool(
            pool=draft_swa_pool,
            host_to_device_ratio=target_swa_host_pool.size / draft_swa_pool.size,
            page_size=target_swa_host_pool.page_size,
            layout=target_swa_host_pool.layout,
            allocator_type=_get_allocator_type(),
            pool_label="draft_swa",
        )

    layer_mapping = {i: i for i in range(draft_swa_pool.layer_num)}
    spec = SidecarPoolSpec(
        pool_name=PoolName.DRAFT_SWA,
        indices_from_pool=PoolName.SWA,
        hit_policy=PoolHitPolicy.TRAILING_PAGES,
    )
    entry = build_pool_entry(
        name=PoolName.DRAFT_SWA,
        host_pool=host_pool,
        device_pool=draft_swa_pool,
        layer_mapping=layer_mapping,
        transfer_layer_num=host_pool.layer_num,
    )
    return [spec], [entry]


def build_hicache_draft_sidecars(
    *,
    draft_device_pools: tuple[Any, ...],
    tree_cache: Any,
    server_args: ServerArgs,
) -> tuple[list[SidecarPoolSpec], list[PoolEntry]]:
    """Compose the full and SWA draft-sidecar paths."""
    from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

    assert len(draft_device_pools) == 1
    draft_kv_pool = draft_device_pools[0]
    builder = (
        build_swa_draft_pools
        if isinstance(draft_kv_pool, BaseSWAKVPool)
        else build_full_draft_pools
    )
    return builder(
        draft_kv_pool=draft_kv_pool,
        tree_cache=tree_cache,
        server_args=server_args,
    )


_COMPONENT_HOST_ATTR: dict[ComponentType, tuple[str, str]] = {
    ComponentType.FULL: ("full_kv_pool_host", "_full_kv_pool_host"),
    ComponentType.SWA: ("swa_kv_pool_host", "_swa_kv_pool_host"),
    ComponentType.MAMBA: ("mamba_pool_host", "_mamba_pool_host"),
}


@dataclass
class StackBuildResult:
    host_pool_group: HostPoolGroup
    cache_controller: HybridCacheController
    component_host_pools: dict[ComponentType, Any]
    sidecars: list[SidecarPoolSpec] = field(default_factory=list)
    # Mamba state lives in req_to_token_pool, not in kvcache, so its
    # layer_transfer_counter has to be wired separately.
    register_req_to_token_counter: bool = False
    transfer_layer_num: int = 0
    pools_desc: str = ""


class StackStrategy:
    def matches(self, kvcache: Any, components: set[ComponentType]) -> bool:
        raise NotImplementedError

    def build(
        self,
        *,
        cache: UnifiedRadixCache,
        kvcache: Any,
        params: CacheInitParams,
        server_args: ServerArgs,
        load_cache_event,
        storage_backend: Optional[str] = None,
        storage_backend_extra_config: Optional[dict] = None,
        prefetch_threshold: int = 256,
        model_name: Optional[str] = None,
        enable_storage_metrics: bool = False,
    ) -> StackBuildResult:
        raise NotImplementedError


class _DeepSeekV4Strategy(StackStrategy):
    def matches(self, kvcache, components):
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
        )

        return isinstance(kvcache, DeepSeekV4TokenToKVPool) and components == {
            ComponentType.FULL,
            ComponentType.SWA,
        }

    def build(
        self,
        *,
        cache,
        kvcache,
        params,
        server_args,
        load_cache_event,
        storage_backend=None,
        storage_backend_extra_config=None,
        prefetch_threshold=256,
        model_name=None,
        enable_storage_metrics=False,
    ):
        host_pool_group, cache_controller = build_deepseek_v4_hicache_stack(
            params=params,
            server_args=server_args,
            kvcache=kvcache,
            load_cache_event=load_cache_event,
            storage_backend=storage_backend,
            host_swa_evict_fn=lambda n: cache.evict_host(n, ComponentType.SWA),
            device_swa_evict_fn=lambda n: _evict_swa_for_device_alloc(cache, n),
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            enable_storage_metrics=enable_storage_metrics,
        )
        sidecars = [
            SidecarPoolSpec(
                pool_name=name,
                indices_from_pool=src,
                hit_policy=(
                    PoolHitPolicy.TRAILING_PAGES
                    if src == PoolName.SWA
                    else PoolHitPolicy.ALL_PAGES
                ),
            )
            for name, src in (
                (PoolName.DEEPSEEK_V4_C4, PoolName.KV),
                (PoolName.DEEPSEEK_V4_C4_INDEXER, PoolName.KV),
                (PoolName.DEEPSEEK_V4_C128, PoolName.KV),
                (PoolName.DEEPSEEK_V4_C4_STATE, PoolName.SWA),
                (PoolName.DEEPSEEK_V4_C4_INDEXER_STATE, PoolName.SWA),
                (PoolName.DEEPSEEK_V4_C128_STATE, PoolName.SWA),
            )
            if name in host_pool_group.entry_map
        ]
        component_host_pools = {
            ComponentType.FULL: host_pool_group.get_pool(PoolName.KV),
        }
        if PoolName.SWA in host_pool_group.entry_map:
            component_host_pools[ComponentType.SWA] = host_pool_group.get_pool(
                PoolName.SWA
            )

        return StackBuildResult(
            host_pool_group=host_pool_group,
            cache_controller=cache_controller,
            component_host_pools=component_host_pools,
            sidecars=sidecars,
            transfer_layer_num=kvcache.end_layer - kvcache.start_layer,
            pools_desc="KV + SWA + DeepSeekV4 sidecars",
        )


class _MambaStrategy(StackStrategy):
    def matches(self, kvcache, components):
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        if not isinstance(kvcache, HybridLinearKVPool):
            return False
        # The third component is the windowed DFLASH draft pool (see
        # build_draft_swa_entry); the target itself has no sliding-window layers.
        return components in (
            {ComponentType.FULL, ComponentType.MAMBA},
            {ComponentType.FULL, ComponentType.MAMBA, ComponentType.SWA},
        )

    def build(
        self,
        *,
        cache,
        kvcache,
        params,
        server_args,
        load_cache_event,
        storage_backend=None,
        storage_backend_extra_config=None,
        prefetch_threshold=256,
        model_name=None,
        enable_storage_metrics=False,
    ):
        full_layer_mapping = dict(kvcache.full_attention_layer_id_mapping)
        mamba_layer_mapping = dict(params.req_to_token_pool.mamba_map)
        mistral5_pool = _as_mistral5_dsa_pool(kvcache)
        transfer_layer_num = _mamba_transfer_layer_num(
            full_layer_mapping,
            mamba_layer_mapping,
            mistral5=mistral5_pool is not None,
        )
        host_pool_group, cache_controller = build_hybrid_mamba_stack(
            params=params,
            server_args=server_args,
            kv_pool=kvcache if mistral5_pool is not None else kvcache.full_kv_pool,
            mamba_pool=params.req_to_token_pool.mamba_pool,
            qsa_pool=(
                kvcache if hasattr(kvcache, "qsa_compressed_k_buffer_pool") else None
            ),
            full_layer_mapping=full_layer_mapping,
            mamba_layer_mapping=mamba_layer_mapping,
            load_cache_event=load_cache_event,
            storage_backend=storage_backend,
            use_mla=kvcache.use_mla,
            host_mamba_evict_fn=lambda n: cache.evict_host(n, ComponentType.MAMBA),
            device_mamba_evict_fn=lambda n: _evict_mamba_for_device_alloc(cache, n),
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            enable_storage_metrics=enable_storage_metrics,
        )
        sidecars = []
        if PoolName.QSA_COMPRESSED in host_pool_group.entry_map:
            sidecars.append(
                SidecarPoolSpec(
                    pool_name=PoolName.QSA_COMPRESSED,
                    indices_from_pool=PoolName.KV,
                    hit_policy=PoolHitPolicy.ALL_PAGES,
                )
            )
        if mistral5_pool is not None:
            sidecars.extend(
                SidecarPoolSpec(
                    pool_name=name,
                    indices_from_pool=PoolName.KV,
                    hit_policy=PoolHitPolicy.ALL_PAGES,
                )
                for name in (PoolName.INDEXER, PoolName.KV_SCALES)
            )
        component_host_pools = {
            ComponentType.FULL: host_pool_group.get_pool(PoolName.KV),
            ComponentType.MAMBA: host_pool_group.get_pool(PoolName.MAMBA),
        }
        if params.draft_swa_device_pool is not None:
            # Through the controller, not HostPoolGroup.add_entry: the controller
            # owns the per-pool host-release queue and the storage-backend
            # registration that a later-added entry otherwise misses -- which is
            # exactly the NIXL tier this profile runs on.
            cache_controller.register_host_pool_entry(
                build_draft_swa_entry(
                    params=params,
                    page_size=params.page_size,
                    target_host_logical_size=host_pool_group.logical_size,
                    host_swa_evict_fn=lambda n: cache.evict_host(n, ComponentType.SWA),
                    device_swa_evict_fn=lambda n: _evict_swa_for_device_alloc(cache, n),
                )
            )
            component_host_pools[ComponentType.SWA] = host_pool_group.get_pool(
                PoolName.SWA
            )
        return StackBuildResult(
            host_pool_group=host_pool_group,
            cache_controller=cache_controller,
            component_host_pools=component_host_pools,
            register_req_to_token_counter=True,
            sidecars=sidecars,
            transfer_layer_num=transfer_layer_num,
            pools_desc=(
                "KV + MAMBA + INDEXER + KV_SCALES"
                if mistral5_pool is not None
                else ("KV + MAMBA + QSA compressed" if sidecars else "KV + MAMBA")
            ),
        )


def _swa_layer_mappings(kvcache) -> tuple[dict[int, int], dict[int, int]]:
    full = {
        gid: lid for gid, (lid, is_swa) in kvcache.layers_mapping.items() if not is_swa
    }
    swa = {gid: lid for gid, (lid, is_swa) in kvcache.layers_mapping.items() if is_swa}
    return full, swa


class _SwaStrategy(StackStrategy):
    def matches(self, kvcache, components):
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
        )
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        return (
            isinstance(kvcache, SWAKVPool)
            and not isinstance(kvcache, DeepSeekV4TokenToKVPool)
            and components == {ComponentType.FULL, ComponentType.SWA}
        )

    def build(
        self,
        *,
        cache,
        kvcache,
        params,
        server_args,
        load_cache_event,
        storage_backend=None,
        storage_backend_extra_config=None,
        prefetch_threshold=256,
        model_name=None,
        enable_storage_metrics=False,
    ):
        full_layer_mapping, swa_layer_mapping = _swa_layer_mappings(kvcache)
        host_pool_group, cache_controller = build_hybrid_swa_stack(
            params=params,
            server_args=server_args,
            full_kv_pool=kvcache.full_kv_pool,
            swa_kv_pool=kvcache.swa_kv_pool,
            full_layer_mapping=full_layer_mapping,
            swa_layer_mapping=swa_layer_mapping,
            load_cache_event=load_cache_event,
            storage_backend=storage_backend,
            use_mla=False,
            host_swa_evict_fn=lambda n: cache.evict_host(n, ComponentType.SWA),
            device_swa_evict_fn=lambda n: _evict_swa_for_device_alloc(cache, n),
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            enable_storage_metrics=enable_storage_metrics,
        )
        return StackBuildResult(
            host_pool_group=host_pool_group,
            cache_controller=cache_controller,
            component_host_pools={
                ComponentType.FULL: host_pool_group.get_pool(PoolName.KV),
                ComponentType.SWA: host_pool_group.get_pool(PoolName.SWA),
            },
            transfer_layer_num=len(full_layer_mapping | swa_layer_mapping),
            pools_desc="Full + SWA",
        )


class _MambaSwaStrategy(StackStrategy):
    def matches(self, kvcache, components):
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
        )
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        return (
            isinstance(kvcache, SWAKVPool)
            and not isinstance(kvcache, DeepSeekV4TokenToKVPool)
            and components
            == {ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA}
        )

    def build(
        self,
        *,
        cache,
        kvcache,
        params,
        server_args,
        load_cache_event,
        attn_cp_group=None,
        attn_tp_group=None,
        storage_backend=None,
        storage_backend_extra_config=None,
        prefetch_threshold=256,
        model_name=None,
        enable_storage_metrics=False,
    ):
        full_layer_mapping, swa_layer_mapping = _swa_layer_mappings(kvcache)
        mamba_layer_mapping = dict(params.req_to_token_pool.mamba_map)
        host_pool_group, cache_controller = build_hybrid_mamba_swa_stack(
            params=params,
            server_args=server_args,
            full_kv_pool=kvcache.full_kv_pool,
            swa_kv_pool=kvcache.swa_kv_pool,
            mamba_pool=params.req_to_token_pool.mamba_pool,
            full_layer_mapping=full_layer_mapping,
            swa_layer_mapping=swa_layer_mapping,
            mamba_layer_mapping=mamba_layer_mapping,
            page_size=cache.page_size,
            tp_group=params.tp_cache_group,
            load_cache_event=load_cache_event,
            attn_cp_group=attn_cp_group,
            attn_tp_group=attn_tp_group,
            pp_group=params.pp_cache_group,
            storage_backend=storage_backend,
            host_swa_evict_fn=lambda n: cache.evict_host(n, ComponentType.SWA),
            device_swa_evict_fn=lambda n: _evict_swa_for_device_alloc(cache, n),
            host_mamba_evict_fn=lambda n: cache.evict_host(n, ComponentType.MAMBA),
            device_mamba_evict_fn=lambda n: _evict_mamba_for_device_alloc(cache, n),
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            enable_storage_metrics=enable_storage_metrics,
        )
        return StackBuildResult(
            host_pool_group=host_pool_group,
            cache_controller=cache_controller,
            component_host_pools={
                ComponentType.FULL: host_pool_group.get_pool(PoolName.KV),
                ComponentType.SWA: host_pool_group.get_pool(PoolName.SWA),
                ComponentType.MAMBA: host_pool_group.get_pool(PoolName.MAMBA),
            },
            register_req_to_token_counter=True,
            transfer_layer_num=len(
                full_layer_mapping | swa_layer_mapping | mamba_layer_mapping
            ),
            pools_desc="KV + SWA + MAMBA",
        )


class _DsaStrategy(StackStrategy):
    def matches(self, kvcache, components):
        from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

        return isinstance(kvcache, DSATokenToKVPool) and components == {
            ComponentType.FULL
        }

    def build(
        self,
        *,
        cache,
        kvcache,
        params,
        server_args,
        load_cache_event,
        storage_backend=None,
        storage_backend_extra_config=None,
        prefetch_threshold=256,
        model_name=None,
        enable_storage_metrics=False,
    ):
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        full_kv_pool = kvcache
        use_mla = isinstance(kvcache, MLATokenToKVPool)
        full_layer_mapping = {i: i for i in range(full_kv_pool.layer_num)}
        host_pool_group, cache_controller = build_anchor_sidecar_stack(
            params=params,
            server_args=server_args,
            kv_pool=full_kv_pool,
            sidecar_pool_name=PoolName.INDEXER,
            full_layer_mapping=full_layer_mapping,
            load_cache_event=load_cache_event,
            storage_backend=storage_backend,
            use_mla=use_mla,
            override_kv_cache_dim=full_kv_pool.kv_cache_dim,
            sidecar_host_pool_factory=lambda kv_host_pool: DSAIndexerPoolHost(
                full_kv_pool,
                kv_host_pool,
                get_memory().hicache_mem_layout,
                allocator_type=_get_allocator_type(),
            ),
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            enable_storage_metrics=enable_storage_metrics,
        )
        return StackBuildResult(
            host_pool_group=host_pool_group,
            cache_controller=cache_controller,
            component_host_pools={
                ComponentType.FULL: host_pool_group.get_pool(PoolName.KV),
            },
            sidecars=[
                SidecarPoolSpec(
                    pool_name=PoolName.INDEXER,
                    indices_from_pool=PoolName.KV,
                ),
            ],
            transfer_layer_num=len(full_layer_mapping),
            pools_desc="KV + INDEXER",
        )


class _MiniMaxSparseStrategy(StackStrategy):
    def matches(self, kvcache, components):
        from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool

        return isinstance(kvcache, MiniMaxSparseKVPool) and components == {
            ComponentType.FULL
        }

    def build(
        self,
        *,
        cache,
        kvcache,
        params,
        server_args,
        load_cache_event,
        storage_backend=None,
        storage_backend_extra_config=None,
        prefetch_threshold=256,
        model_name=None,
        enable_storage_metrics=False,
    ):
        host_pool_group, cache_controller = build_minimax_sparse_hicache_stack(
            params=params,
            server_args=server_args,
            sparse_pool=kvcache,
            load_cache_event=load_cache_event,
            storage_backend=storage_backend,
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            enable_storage_metrics=enable_storage_metrics,
        )
        sidecars = []
        pools_desc = "KV"
        if kvcache.index_k_pool is not None:
            sidecars.append(
                SidecarPoolSpec(
                    pool_name=PoolName.INDEXER,
                    indices_from_pool=PoolName.KV,
                )
            )
            pools_desc = "KV + INDEXER(k-only)"
        return StackBuildResult(
            host_pool_group=host_pool_group,
            cache_controller=cache_controller,
            component_host_pools={
                ComponentType.FULL: host_pool_group.get_pool(PoolName.KV),
            },
            sidecars=sidecars,
            transfer_layer_num=kvcache.main_pool.layer_num,
            pools_desc=pools_desc,
        )


class _PlainKvStrategy(StackStrategy):
    def matches(self, kvcache, components):
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
        )
        from sglang.srt.mem_cache.memory_pool import (
            DSATokenToKVPool,
            HybridLinearKVPool,
            MiniMaxSparseKVPool,
        )
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        if isinstance(
            kvcache,
            (
                SWAKVPool,
                HybridLinearKVPool,
                DSATokenToKVPool,
                MiniMaxSparseKVPool,
                DeepSeekV4TokenToKVPool,
            ),
        ):
            return False
        # The second set carries a windowed DFLASH draft sub-pool (its SWA entry
        # is added below); the target itself has no sliding-window layers.
        return components in (
            {ComponentType.FULL},
            {ComponentType.FULL, ComponentType.SWA},
        )

    def build(
        self,
        *,
        cache,
        kvcache,
        params,
        server_args,
        load_cache_event,
        storage_backend=None,
        storage_backend_extra_config=None,
        prefetch_threshold=256,
        model_name=None,
        enable_storage_metrics=False,
    ):
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        full_kv_pool = kvcache
        use_mla = isinstance(kvcache, MLATokenToKVPool)
        full_layer_mapping = {i: i for i in range(full_kv_pool.layer_num)}
        host_pool_group, cache_controller = build_kv_only_stack(
            params=params,
            server_args=server_args,
            kv_pool=full_kv_pool,
            full_layer_mapping=full_layer_mapping,
            load_cache_event=load_cache_event,
            storage_backend=storage_backend,
            use_mla=use_mla,
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            enable_storage_metrics=enable_storage_metrics,
        )
        component_host_pools = {
            ComponentType.FULL: host_pool_group.get_pool(PoolName.KV),
        }
        if params.draft_swa_device_pool is not None:
            cache_controller.register_host_pool_entry(
                build_draft_swa_entry(
                    params=params,
                    page_size=params.page_size,
                    target_host_logical_size=host_pool_group.logical_size,
                    host_swa_evict_fn=lambda n: cache.evict_host(n, ComponentType.SWA),
                    device_swa_evict_fn=lambda n: _evict_swa_for_device_alloc(cache, n),
                )
            )
            component_host_pools[ComponentType.SWA] = host_pool_group.get_pool(
                PoolName.SWA
            )
        return StackBuildResult(
            host_pool_group=host_pool_group,
            cache_controller=cache_controller,
            component_host_pools=component_host_pools,
            transfer_layer_num=len(full_layer_mapping),
            pools_desc=(
                "KV + draft SWA" if params.draft_swa_device_pool is not None else "KV"
            ),
        )


# Resolved first-to-last; _PlainKvStrategy is the catch-all fallback.
_STRATEGIES: list[StackStrategy] = [
    _DeepSeekV4Strategy(),
    _MambaStrategy(),
    _SwaStrategy(),
    _MambaSwaStrategy(),
    _DsaStrategy(),
    _MiniMaxSparseStrategy(),
    _PlainKvStrategy(),
]


def register_stack_strategy(strategy: StackStrategy) -> None:
    """Prepend a strategy so downstream forks can plug in (kvcache, components)
    combinations not in the built-in list."""
    _STRATEGIES.insert(0, strategy)


def _select_strategy(kvcache: Any, components: set[ComponentType]) -> StackStrategy:
    for strategy in _STRATEGIES:
        if strategy.matches(kvcache, components):
            return strategy
    raise AssertionError(
        f"No matching HiCache strategy for kvcache={type(kvcache).__name__}, "
        f"components={sorted(c.name for c in components)}"
    )


def _apply_stack_result(
    cache: UnifiedRadixCache,
    kvcache: Any,
    params: CacheInitParams,
    result: StackBuildResult,
) -> None:
    cache.host_pool_group = result.host_pool_group
    cache.cache_controller = result.cache_controller

    for ct, host_pool in result.component_host_pools.items():
        cache_attr, component_attr = _COMPONENT_HOST_ATTR[ct]
        setattr(cache, cache_attr, host_pool)
        setattr(cache.components[ct], component_attr, host_pool)

    for sidecar in result.sidecars:
        cache.register_sidecar_pool(sidecar)

    kvcache.register_layer_transfer_counter(result.cache_controller.layer_done_counter)
    if result.register_req_to_token_counter:
        params.req_to_token_pool.register_layer_transfer_counter(
            result.cache_controller.layer_done_counter
        )

    logger.info(
        "Attached hybrid pool stack to UnifiedRadixCache: pools=%s, transfer_layer_num=%s",
        result.pools_desc,
        result.transfer_layer_num,
    )


def attach_hybrid_pool_to_unified_cache(
    cache: UnifiedRadixCache,
    params: CacheInitParams,
    server_args: ServerArgs,
    *,
    load_cache_event,
    storage_backend: Optional[str] = None,
    storage_extra_config: Optional[dict] = None,
    storage_prefetch_threshold: int = 256,
) -> None:
    """Attach HostPoolGroup + HybridCacheController to UnifiedRadixCache."""
    try:
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        components = set(cache.components.keys())
        strategy = _select_strategy(kvcache, components)
        result = strategy.build(
            cache=cache,
            kvcache=kvcache,
            params=params,
            server_args=server_args,
            load_cache_event=load_cache_event,
            storage_backend=storage_backend,
            storage_backend_extra_config=storage_extra_config,
            prefetch_threshold=storage_prefetch_threshold,
            model_name=get_serving().served_model_name,
            enable_storage_metrics=cache._enable_metrics_flag,
        )
        _apply_stack_result(cache, kvcache, params, result)
    except Exception:
        logger.exception("attach_hybrid_pool_to_unified_cache failed")
        raise


def build_minimax_sparse_hicache_stack(
    *,
    params: CacheInitParams,
    server_args: ServerArgs,
    sparse_pool: Any,
    load_cache_event,
    storage_backend: Optional[str],
    prefetch_threshold: int = 256,
    model_name: Optional[str] = None,
    storage_backend_extra_config: Optional[dict] = None,
    enable_storage_metrics: bool = False,
) -> tuple[HostPoolGroup, HybridCacheController]:
    """KV (main_pool) + INDEXER (index_k_pool) host stack for MiniMax M3 sparse."""
    # Mappings are stage-local keyed (controller iterates 0..transfer_layer_num).
    # PP>1 stays gated below pending end-to-end validation of the sparse host path.
    if params.pp_size > 1:
        raise NotImplementedError(
            "MiniMax-M3 sparse HiCache does not support pipeline parallelism "
            "(pp_size>1) yet."
        )
    # mirror HiRadix's guard, which the Unified-tree strategy path otherwise skips.
    if sparse_pool.index_kv_pool is not None:
        raise ValueError(
            "MiniMax sparse HiCache currently supports index-k-only sparse layers; "
            "index_kv_pool (value-bearing) layers are not cached/restored yet."
        )
    main_pool = sparse_pool.main_pool
    start_layer = main_pool.start_layer
    transfer_layer_num = main_pool.layer_num
    # Stage-local keys (0..transfer_layer_num) match the controller's per-layer
    # load loop; values index the host pool's local layer buffer.
    full_layer_mapping = {layer_id: layer_id for layer_id in range(transfer_layer_num)}

    kv_host_pool = build_kv_host_pool(
        kv_pool=main_pool,
        page_size=params.page_size,
        server_args=server_args,
        use_mla=False,
    )
    entries = [
        build_pool_entry(
            name=PoolName.KV,
            host_pool=kv_host_pool,
            device_pool=main_pool,
            layer_mapping=full_layer_mapping,
            transfer_layer_num=transfer_layer_num,
            is_anchor=True,
        ),
    ]

    index_k_pool = sparse_pool.index_k_pool
    if index_k_pool is not None:
        index_host_pool = MHATokenToKOnlyPoolHost(
            index_k_pool,
            kv_host_pool,
            get_memory().hicache_mem_layout,
            allocator_type=get_memory().hicache_storage_backend,
        )
        entries.append(
            build_pool_entry(
                name=PoolName.INDEXER,
                host_pool=index_host_pool,
                device_pool=index_k_pool,
                layer_mapping={
                    gid - start_layer: sub_id
                    for gid, sub_id in sparse_pool.index_k_layer_id_mapping.items()
                },
                transfer_layer_num=transfer_layer_num,
            )
        )

    host_pool_group = HostPoolGroup(entries)
    cache_controller = HybridCacheController(
        params.token_to_kv_pool_allocator,
        host_pool_group,
        params.page_size,
        params.tp_cache_group,
        load_cache_event=load_cache_event,
        attn_cp_group=params.attn_cp_cache_group,
        attn_tp_group=params.attn_tp_cache_group,
        write_policy=get_memory().hicache_write_policy,
        io_backend=get_memory().hicache_io_backend,
        storage_backend=storage_backend,
        prefetch_threshold=prefetch_threshold,
        model_name=model_name,
        storage_backend_extra_config=storage_backend_extra_config,
        pp_group=params.pp_cache_group,
        transfer_layer_num=transfer_layer_num,
        enable_storage_metrics=enable_storage_metrics,
    )
    return host_pool_group, cache_controller


def attach_hybrid_minimax_sparse_pool_to_hiradix_cache(
    radix_cache: HiRadixCache,
    params: CacheInitParams,
    server_args: ServerArgs,
    *,
    extra_config: dict,
    prefetch_threshold: int,
    enable_storage_metrics: bool,
    load_cache_event,
) -> None:
    """Attach HostPoolGroup (KV + index K) + HybridCacheController for HiRadixCache."""
    from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool

    try:
        sparse_pool = radix_cache.kv_cache
        if not isinstance(sparse_pool, MiniMaxSparseKVPool):
            raise TypeError(
                f"Expected MiniMaxSparseKVPool, got {type(sparse_pool).__name__}"
            )
        if sparse_pool.index_kv_pool is not None:
            raise ValueError(
                "MiniMax M3 HiCache L2 currently supports index-k-only sparse layers "
                "(sparse_disable_index_value=1 for all sparse layers). "
                "This model has index_kv_pool layers; INDEXER_KV sidecar is not "
                "implemented yet."
            )

        main_pool = sparse_pool.main_pool
        if sparse_pool.index_k_pool is None:
            host_pool_group, cache_controller = build_kv_only_stack(
                params=params,
                server_args=server_args,
                kv_pool=main_pool,
                full_layer_mapping={
                    layer_id: layer_id for layer_id in range(main_pool.layer_num)
                },
                load_cache_event=load_cache_event,
                storage_backend=get_memory().hicache_storage_backend,
                use_mla=False,
                prefetch_threshold=prefetch_threshold,
                model_name=get_serving().served_model_name,
                storage_backend_extra_config=extra_config,
                enable_storage_metrics=enable_storage_metrics,
            )
            pools_desc = "KV"
        else:
            host_pool_group, cache_controller = build_minimax_sparse_hicache_stack(
                params=params,
                server_args=server_args,
                sparse_pool=sparse_pool,
                load_cache_event=load_cache_event,
                storage_backend=get_memory().hicache_storage_backend,
                prefetch_threshold=prefetch_threshold,
                model_name=get_serving().served_model_name,
                storage_backend_extra_config=extra_config,
                enable_storage_metrics=enable_storage_metrics,
            )
            pools_desc = "KV + INDEXER(k-only)"

        sparse_pool.register_layer_transfer_counter(cache_controller.layer_done_counter)
        radix_cache.full_kv_pool_host = host_pool_group.get_pool(PoolName.KV)
        radix_cache.token_to_kv_pool_host = host_pool_group
        radix_cache.cache_controller = cache_controller
        logger.info(
            "Attached hybrid MiniMax sparse pool stack to HiRadixCache: pools=%s, "
            "transfer_layer_num=%s, sparse_index_k_layers=%s",
            pools_desc,
            main_pool.layer_num,
            len(sparse_pool.index_k_layer_id_mapping),
        )
    except Exception:
        logger.exception("attach_hybrid_minimax_sparse_pool_to_hiradix_cache failed")
        raise


def attach_hybrid_dsa_pool_to_hiradix_cache(
    radix_cache: HiRadixCache,
    params: CacheInitParams,
    server_args: ServerArgs,
    *,
    extra_config: dict,
    prefetch_threshold: int,
    enable_storage_metrics: bool,
    load_cache_event,
) -> None:
    """Attach HostPoolGroup (KV + indexer) + HybridCacheController for HiRadixCache.

    This entrypoint is currently intended only for HiRadixCache's DSA path.
    """
    try:
        kv = radix_cache.kv_cache
        layer_mapping = {layer_id: layer_id for layer_id in range(kv.layer_num)}
        host_pool_group, cache_controller = build_anchor_sidecar_stack(
            params=params,
            server_args=server_args,
            kv_pool=kv,
            sidecar_pool_name=PoolName.INDEXER,
            full_layer_mapping=layer_mapping,
            load_cache_event=load_cache_event,
            storage_backend=get_memory().hicache_storage_backend,
            use_mla=True,
            override_kv_cache_dim=kv.kv_cache_dim,
            prefetch_threshold=prefetch_threshold,
            sidecar_host_pool_factory=lambda kv_host_pool: DSAIndexerPoolHost(
                kv,
                kv_host_pool,
                get_memory().hicache_mem_layout,
                allocator_type=_get_allocator_type(),
            ),
            model_name=get_serving().served_model_name,
            storage_backend_extra_config=extra_config,
            enable_storage_metrics=enable_storage_metrics,
        )
        radix_cache.full_kv_pool_host = host_pool_group.get_pool(PoolName.KV)
        radix_cache.token_to_kv_pool_host = host_pool_group
        radix_cache.cache_controller = cache_controller
        logger.info(
            "Attached hybrid DSA pool stack to HiRadixCache: pools=KV + INDEXER, "
            "transfer_layer_num=%s",
            len(layer_mapping),
        )
    except Exception:
        logger.exception("attach_hybrid_dsa_pool_to_hiradix_cache failed")
        raise
