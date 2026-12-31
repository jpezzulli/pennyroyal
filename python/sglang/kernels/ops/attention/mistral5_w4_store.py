"""One SM120 writer for the Nano W4 K/V and index-cache stores.

The kernel quantizes two 128-wide K and V blocks per row, writes their E4M3FN
payloads and K0/K1/V0/V1 exponent bytes, and scatters the already quantized
index key and FP32 scale into the existing 64-token packed pages.  It uses the
current stream and allocates no scratch; ``prepare`` must resolve the module
before CUDA graph capture.
"""

from __future__ import annotations

import math
import operator
from functools import lru_cache
from numbers import Real
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

__all__ = ["fused_store_w4", "prepare"]

_HEAD_DIM = 256
_INDEX_DIM = 128
_INDEX_PAGE = 64
_PACKED_PAGE_BYTES = _INDEX_PAGE * (_INDEX_DIM + 4)
_kernel_run = None


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "mistral5_w4_fused_store_u8",
        cuda_files=["attention/mistral5_w4_store.cuh"],
        cuda_wrappers=[
            (
                "run",
                "sglang::mistral5_w4_store::Mistral5W4StoreKernel::run",
            )
        ],
        # The power-of-two scale and FP8 conversions are explicit; do not let
        # fast-math change the reference writer's rounding.
        extra_cuda_cflags=["-O3"],
    )


@lru_cache(maxsize=None)
def _capability(device: torch.device) -> Optional[tuple[int, int]]:
    try:
        return tuple(torch.cuda.get_device_capability(device))
    except Exception:
        return None


def prepare(device=None):
    """Resolve the writer before capture, without reading any tensor values."""
    global _kernel_run
    if device is None:
        if not torch.cuda.is_available():
            return None
        device = torch.device("cuda")
    else:
        device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("prepare expects a CUDA device")
    if torch.cuda.is_current_stream_capturing():
        if _kernel_run is None:
            raise RuntimeError(
                "mistral5_w4_store: call prepare() before CUDA graph capture"
            )
        return _kernel_run
    with torch.cuda.device(device):
        if _capability(device) != (12, 0):
            raise ValueError(
                f"mistral5_w4_store requires SM120, got {_capability(device)}"
            )
        if _kernel_run is None:
            _kernel_run = _jit_module().run
    return _kernel_run


def _bf16_rows(x: torch.Tensor, rows: int, device: torch.device) -> bool:
    if x.device != device or x.dtype is not torch.bfloat16:
        return False
    if x.ndim == 2:
        return x.shape == (rows, _HEAD_DIM) and x.stride(1) == 1
    if x.ndim == 3:
        return x.shape == (rows, 1, _HEAD_DIM) and x.stride(2) == 1
    return False


def _supported(
    k: torch.Tensor,
    v: torch.Tensor,
    loc: torch.Tensor,
    index_k: torch.Tensor,
    index_scale: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_scales: torch.Tensor,
    index_packed: torch.Tensor,
) -> bool:
    if not k.is_cuda or k.ndim not in (2, 3):
        return False
    rows = k.shape[0]
    device = k.device
    if not _bf16_rows(k, rows, device) or not _bf16_rows(v, rows, device):
        return False
    if (
        loc.device != device
        or loc.ndim != 1
        or loc.shape != (rows,)
        or loc.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        index_k.device != device
        or index_k.ndim != 2
        or index_k.shape != (rows, _INDEX_DIM)
        or index_k.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or index_k.stride(1) != 1
    ):
        return False
    scale_row = (index_scale.ndim == 1 and index_scale.shape == (rows,)) or (
        index_scale.ndim == 2 and index_scale.shape == (rows, 1)
    )
    if (
        index_scale.device != device
        or index_scale.dtype is not torch.float32
        or not scale_row
    ):
        return False
    if (
        k_cache.device != device
        or v_cache.device != device
        or k_cache.dtype is not torch.uint8
        or v_cache.dtype is not torch.uint8
        or k_cache.ndim != 3
        or v_cache.ndim != 3
        or k_cache.shape[1:] != (1, _HEAD_DIM)
        or v_cache.shape[1:] != (1, _HEAD_DIM)
        or k_cache.stride(2) != 1
        or v_cache.stride(2) != 1
        or k_cache.shape[0] != v_cache.shape[0]
    ):
        return False
    num_slots = k_cache.shape[0]
    if (
        kv_scales.device != device
        or kv_scales.dtype is not torch.uint8
        or kv_scales.ndim != 2
        or kv_scales.shape[0] < num_slots
        or kv_scales.shape[1] != 4
        or kv_scales.stride(1) != 1
        or index_packed.device != device
        or index_packed.dtype is not torch.uint8
        or index_packed.ndim != 2
        or index_packed.shape[1] != _PACKED_PAGE_BYTES
        or index_packed.stride(1) != 1
        or index_packed.shape[0] * _INDEX_PAGE < num_slots
    ):
        return False
    return _capability(device) == (12, 0)


def fused_store_w4(
    k: torch.Tensor,
    v: torch.Tensor,
    loc: torch.Tensor,
    index_k: torch.Tensor,
    index_scale: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_scales: torch.Tensor,
    index_packed: torch.Tensor,
    *,
    scale_floor: float = 0.0,
    size_limit: Optional[int] = None,
) -> None:
    """Write one row per location with a single CUDA launch; no copies."""
    if (
        isinstance(scale_floor, torch.Tensor)
        or not isinstance(scale_floor, Real)
        or not math.isfinite(float(scale_floor))
        or float(scale_floor) < 0.0
    ):
        raise ValueError(f"scale_floor must be finite and >= 0, got {scale_floor!r}")
    if size_limit is None:
        size_limit = k_cache.shape[0]
    elif isinstance(size_limit, (torch.Tensor, bool)):
        raise TypeError("size_limit must be a Python integer")
    else:
        try:
            size_limit = operator.index(size_limit)
        except TypeError as error:
            raise TypeError("size_limit must be a Python integer") from error
    if not 0 < size_limit <= k_cache.shape[0]:
        raise ValueError("size_limit must be within the MHA payload rows")
    if not _supported(
        k,
        v,
        loc,
        index_k,
        index_scale,
        k_cache,
        v_cache,
        kv_scales,
        index_packed,
    ):
        raise ValueError(
            "unsupported mistral5_w4_store layout; expected SM120 BF16 "
            "[rows,256] or [rows,1,256] K/V, int32/int64 locations, "
            "uint8/FP8 index keys [rows,128], FP32 scales, and the existing "
            "uint8 MHA/64-page buffers on one device"
        )
    if k.shape[0] == 0:
        return
    run = _kernel_run
    if run is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "mistral5_w4_store: call prepare() before CUDA graph capture"
            )
        run = prepare(k.device)
    if run is None:
        raise RuntimeError("mistral5_w4_store: CUDA module is unavailable")
    # Same-itemsize views and stride metadata are free; no tensor is copied or
    # converted on this path.  The CUDA wrapper reads all row pitches itself.
    with torch.cuda.device(k.device):
        run(
            k,
            v,
            loc,
            index_k.view(torch.uint8),
            index_scale,
            k_cache,
            v_cache,
            kv_scales,
            index_packed,
            float(scale_floor),
            size_limit,
        )
