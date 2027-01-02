"""Private SM120 Nano W4 Q/K preparation in one CUDA launch.

Call ``quantize_qk(q, k)`` with contiguous BF16 ``q [R,4,128]`` and ``k
[R,128]`` on one SM120 device. ``R`` is four times a request count in 1..8 or
16 (physical rows 4..32 or 64). It returns ``(q_fp8, q_scale, k_fp8, k_scale)``
with the exact layouts of the two incumbent calls::

    q_fp8, q_scale = quantize_fp8_pow2(q.reshape(-1, 128))
    k_fp8, k_scale = quantize_fp8_pow2(k)

Thus Q is E4M3FN ``[4*R,128]`` with FP32 scales ``[4*R,1]``; K is E4M3FN
``[R,128]`` with FP32 scales ``[R,1]``. Unsupported layouts return ``None`` so
the caller keeps its original quantization. Call ``prepare(device)`` before
CUDA graph capture; every launch uses the current stream and no scratch.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

__all__ = ["prepare", "quantize_qk"]

_kernel_run = None


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "mistral5_dsa_qk_e4m3",
        cuda_files=["attention/mistral5_dsa_qk.cuh"],
        cuda_wrappers=[
            (
                "run",
                "sglang::mistral5_dsa_qk::Mistral5DsaQkKernel::run",
            )
        ],
        # Explicit FP32 division, exponent rounding and E4M3FN conversion.
        extra_cuda_cflags=["-O3"],
    )


@lru_cache(maxsize=None)
def _capability(device: torch.device) -> Optional[tuple[int, int]]:
    try:
        return tuple(torch.cuda.get_device_capability(device))
    except Exception:
        return None


def prepare(device=None):
    """Resolve the single-launch helper before CUDA graph capture."""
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
                "mistral5_dsa_qk: call prepare() before CUDA graph capture"
            )
        return _kernel_run
    with torch.cuda.device(device):
        if _capability(device) != (12, 0):
            raise ValueError(
                f"mistral5_dsa_qk requires SM120, got {_capability(device)}"
            )
        if _kernel_run is None:
            _kernel_run = _jit_module().run
    return _kernel_run


def _supported(q: torch.Tensor, k: torch.Tensor, rows: int) -> bool:
    if not q.is_cuda or q.device != k.device:
        return False
    if not (
        rows % 4 == 0
        and (4 <= rows <= 32 or rows == 64)
        and q.dtype is torch.bfloat16
        and k.dtype is torch.bfloat16
        and q.shape == (rows, 4, 128)
        and k.shape == (rows, 128)
        and q.stride() == (512, 128, 1)
        and k.stride() == (128, 1)
    ):
        return False
    return _capability(q.device) == (12, 0)


def quantize_qk(q: torch.Tensor, k: torch.Tensor):
    """Quantize both inputs in one launch, or return ``None`` if unsupported."""
    rows = k.shape[0] if k.ndim else 0
    if not _supported(q, k, rows):
        return None
    run = _kernel_run
    if run is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "mistral5_dsa_qk: call prepare() before CUDA graph capture"
            )
        run = prepare(q.device)
    if run is None:
        raise RuntimeError("mistral5_dsa_qk: CUDA module is unavailable")
    with torch.cuda.device(q.device):
        q_fp8 = torch.empty((rows * 4, 128), dtype=torch.float8_e4m3fn, device=q.device)
        q_scale = torch.empty((rows * 4, 1), dtype=torch.float32, device=q.device)
        k_fp8 = torch.empty((rows, 128), dtype=torch.float8_e4m3fn, device=q.device)
        k_scale = torch.empty((rows, 1), dtype=torch.float32, device=q.device)
        run(q, k, q_fp8, q_scale, k_fp8, k_scale)
    return q_fp8, q_scale, k_fp8, k_scale
