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
"""SM120 fused clamped-ReLU2 and MXFP8 activation packing for Nano."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


NANO_SHARED_ACT_LOCAL_K = (2048, 4096)  # TP2 and TP1 down-projection widths
CUDA_HEADER = "gemm/mistral5_nano_shared_actpack.cuh"


@cache_once
def _jit_mistral5_nano_shared_actpack_module(k: int) -> Module:
    if k not in NANO_SHARED_ACT_LOCAL_K:
        raise ValueError(f"Unsupported Nano shared down-projection width: {k}")
    args = make_cpp_args(k)
    return load_jit(
        "mistral5_nano_shared_actpack",
        *args,
        cuda_files=[CUDA_HEADER],
        cuda_wrappers=[
            ("run", f"sglang::m5shared::NanoSharedActpackKernel<{args}>::run")
        ],
        extra_cuda_cflags=["-O3"],
    )


def prepare(k: int) -> None:
    """Compile one TP local width during weight preparation."""
    _jit_mistral5_nano_shared_actpack_module(k)


def fused_clamped_relu2_mxfp8_pack(
    x: torch.Tensor, clamp_value: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return b12x's E4M3 payload and zero-padded 128x4 UE8M0 scales.

    One CUDA launch reads the up-projection BF16 rows, applies the clamped
    squared ReLU in registers and writes both activation packs. The scale
    allocation is uninitialized because that same launch writes every real
    and padding scale byte; no memset or host synchronization is needed.
    """
    m, k = x.shape
    if k not in NANO_SHARED_ACT_LOCAL_K:
        raise ValueError(f"Unsupported Nano shared down-projection width: {k}")
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty(
        (((m + 127) // 128) * 128) * (k // 32),
        dtype=torch.uint8,
        device=x.device,
    )
    _jit_mistral5_nano_shared_actpack_module(k).run(x, q, xs, float(clamp_value))
    return q, xs
