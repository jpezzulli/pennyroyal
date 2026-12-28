"""Native SM120 split-KV reader for LeChonk's W4 FP8 attention.

The direct reference is
:mod:`sglang.srt.layers.attention.mistral5_fp8_prefill`.  This module keeps its
query scaling, per-slot E4M3FN dequantization and BF16-input/FP32-accumulate
contract, but parallelizes the selected positions instead of launching one
large Triton tile per query row.  The CUDA source is
``kernels/jit/csrc/attention/mistral5_w4_splitkv.cuh``.

Only the Nano W4 geometry is claimed: BF16 ``q [R, 16, 256]``, E4M3FN K/V
``[N, 1, 256]``, uint8 exponent bytes ``[N, 4]``, and ``slots [R, 2048]`` with page size
64.  Slot and length tensors may be int32 or int64 and may have arbitrary
strides.  K/V feature axes and scale feature axes must be contiguous; their
row pitches may be strided.  Unsupported layouts are rejected before launch,
rather than silently changing the math.  No input is gathered or modified.

``prepare`` resolves the JIT module before graph capture.  Each call allocates
its own FP32 partials and BF16 output, so replaying an older graph cannot
invalidate another bucket or share partials between graphs.  All slot bounds,
reserved-page IDs and stale tails are checked on the device before K/V or scale
loads; there is no host readback or synchronization in the call path.
"""

from __future__ import annotations

import operator
from functools import lru_cache
from numbers import Real
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

__all__ = ["prepare", "sparse_mqa_attention_fp8_w4"]

_HEADS = 16
_HEAD_DIM = 256
_SLOT_COLUMNS = 2048
_PAGE_SIZE = 64
_MAX_SPLITS = 64
_PARTIAL_WIDTH = _HEAD_DIM + 2

_kernel_run = None  # None = not resolved, callable = loaded


@cache_once
def _jit_module() -> Module:
    # Do not use fast-math: the merge and online softmax are FP32 and should
    # retain their normal exp2/division behavior.  The scale ABI is now uint8
    # exponent bytes rather than float pointers; keep a distinct JIT identity so
    # an earlier float-pointer build cannot satisfy this caller.
    return load_jit(
        "mistral5_w4_splitkv_u8",
        cuda_files=["attention/mistral5_w4_splitkv.cuh"],
        cuda_wrappers=[
            (
                "run",
                "sglang::mistral5_w4_splitkv::Mistral5W4SplitKVKernel::run",
            )
        ],
        extra_cuda_cflags=["-O3"],
    )


@lru_cache(maxsize=None)
def _capability(device: torch.device) -> Optional[tuple[int, int]]:
    try:
        return tuple(torch.cuda.get_device_capability(device))
    except Exception:
        return None


def _int_arg(value, name: str) -> int:
    # In particular, do not call int() on a CUDA scalar: that would be a host
    # readback during capture.  Python/NumPy integer scalars are fine.
    if isinstance(value, (torch.Tensor, bool)):
        raise TypeError(f"{name} must be a Python integer")
    try:
        return operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be a Python integer") from error


def prepare(device=None):
    """Resolve the native callable before CUDA graph capture.

    With no device, use the current CUDA device.  Returns the loaded FFI
    callable, or ``None`` when no CUDA device is available.  Calling it during
    capture is an error if the module has not already been resolved; compilation
    is never attempted while recording a graph.
    """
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
                "mistral5_w4_splitkv: call prepare() before CUDA graph capture"
            )
        return _kernel_run
    with torch.cuda.device(device):
        if _capability(device) != (12, 0):
            raise ValueError(
                f"mistral5_w4_splitkv requires SM120, got {_capability(device)}"
            )
        if _kernel_run is None:
            _kernel_run = _jit_module().run
    return _kernel_run


def _supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_scales: torch.Tensor,
    slots: torch.Tensor,
    kv_lens: torch.Tensor,
) -> bool:
    """Static layout guard; no tensor values are read on the host."""
    if not q.is_cuda or q.ndim != 3 or q.shape[1:] != (_HEADS, _HEAD_DIM):
        return False
    rows = q.shape[0]
    if q.dtype is not torch.bfloat16 or q.stride(2) != 1:
        return False
    if (
        k_cache.ndim != 3
        or v_cache.ndim != 3
        or k_cache.shape[1:] != (1, _HEAD_DIM)
        or v_cache.shape[1:] != (1, _HEAD_DIM)
        or k_cache.dtype is not torch.float8_e4m3fn
        or v_cache.dtype is not torch.float8_e4m3fn
        or k_cache.stride(2) != 1
        or v_cache.stride(2) != 1
    ):
        return False
    num_slots = k_cache.shape[0]
    if (
        v_cache.shape[0] != num_slots
        or kv_scales.ndim != 2
        or kv_scales.shape != (num_slots, 4)
        or kv_scales.dtype is not torch.uint8
        or kv_scales.stride(1) != 1
    ):
        return False
    if (
        slots.ndim != 2
        or slots.shape != (rows, _SLOT_COLUMNS)
        or slots.dtype not in (torch.int32, torch.int64)
        or kv_lens.ndim != 1
        or kv_lens.shape != (rows,)
        or kv_lens.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if any(
        tensor.device != q.device
        for tensor in (k_cache, v_cache, kv_scales, slots, kv_lens)
    ):
        return False
    return _capability(q.device) == (12, 0)


def sparse_mqa_attention_fp8_w4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_scales: torch.Tensor,
    slots: torch.Tensor,
    *,
    sm_scale: float,
    kv_lens: torch.Tensor,
    page_size: int,
    num_splits: int,
) -> torch.Tensor:
    """Attend to selected FP8 slots and return contiguous BF16 ``[R, 16, 256]``.

    ``num_splits`` partitions each row's leading ``kv_lens`` positions into
    contiguous ranges.  Invalid holes remain in place (they are not compacted),
    duplicates remain, and no additional causal mask is applied.  The merge is
    an FP32 log-sum-exp merge of unnormalized partials, including empty splits.
    """
    page_size = _int_arg(page_size, "page_size")
    num_splits = _int_arg(num_splits, "num_splits")
    if page_size != _PAGE_SIZE:
        raise ValueError(f"page_size must be {_PAGE_SIZE}")
    if not 1 <= num_splits <= _MAX_SPLITS:
        raise ValueError(f"num_splits must be in [1, {_MAX_SPLITS}]")
    if isinstance(sm_scale, torch.Tensor) or not isinstance(sm_scale, Real):
        raise TypeError("sm_scale must be a real Python scalar")
    if not _supported(q, k_cache, v_cache, kv_scales, slots, kv_lens):
        raise ValueError(
            "unsupported mistral5_w4_splitkv layout; expected SM120 Nano W4 "
            "BF16 q [R,16,256], E4M3FN K/V [N,1,256], uint8 exponent bytes [N,4], "
            "int32/int64 slots [R,2048] and lengths [R] on one device"
        )

    rows = q.shape[0]
    if rows == 0:
        return torch.empty(
            (0, _HEADS, _HEAD_DIM), dtype=torch.bfloat16, device=q.device
        )
    run = _kernel_run
    if run is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "mistral5_w4_splitkv: call prepare() before CUDA graph capture"
            )
        run = prepare(q.device)
    if run is None:
        raise RuntimeError("mistral5_w4_splitkv: CUDA module is unavailable")

    # Per-call temporary allocation is intentional: captured graphs retain
    # their own partials, and different row/split buckets never share a cache
    # entry.  Every partial is written, including empty splits.
    with torch.cuda.device(q.device):
        partials = torch.empty(
            (rows, _HEADS, num_splits, _PARTIAL_WIDTH),
            dtype=torch.float32,
            device=q.device,
        )
        out = torch.empty(
            (rows, _HEADS, _HEAD_DIM), dtype=torch.bfloat16, device=q.device
        )
        run(
            q,
            k_cache,
            v_cache,
            kv_scales,
            slots,
            kv_lens,
            partials,
            out,
            num_splits,
            float(sm_scale),
            page_size,
        )
    return out
