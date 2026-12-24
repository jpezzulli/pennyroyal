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
"""Lazily JIT-loaded SM120 decode fast path for Mistral 5 Nano's packed-MXFP4
routed experts ("LeChonk"): M in 1..NANO_MAX_M, top-10, TP1, BF16 activations.
M counts physical token rows -- padded rows included -- and is independent of
the number of serving slots: 16 concurrent requests verify 64 rows at width 4
and 128 at width 8. Rows 1/2 match the baseline; rows 3..NANO_MAX_M reach the
run() host guard only when mistral5_quant's per-call gate has the live
ordinary-decode or target-verify proof (see nano_gemv_decode_step there) --
this wrapper does not re-check the mode.

Runs the native resident banks (U8 E2M1 + U8 UE8M0 block-32 scales, stored
separately for w13/w2) with a register-unpack batched GEMV per (token, slot)
pair, and keeps the grouped path's scratch layout and FP32 per-slot combine, so
the two paths are the same function of the checkpoint. The kernels are adapted
from Strata (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors,
pinned at ``RubenTorney/Strata@d50d1cb290b4fb4a21dc987c75245852d7915d4f``,
``engine/src/nemochonk/nc_kernels.cu``); see
``jit/csrc/gemm/mistral5_nano_mxfp4_gemv.cuh`` for the full notice and for the
list of modifications this port makes.

Like the Nano Triton module, nothing here is imported at startup:
``mistral5_quant`` reaches it only after its SM120 + exact-Nano-geometry gate
passes, and ``prepare()`` builds the extension once while the weights are
prepared so that no first compile can land inside a CUDA graph capture.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Nano's exact routed-expert geometry; this path exists for nothing else. The
# gate in ``mistral5_quant`` restates them (importing this module there would
# put JIT plumbing on the quantization-registry import path) and the CPU test
# pins the two together.
NANO_EXPERTS = 512
NANO_LATENT = 768
NANO_INTER = 4096
NANO_TOP_K = 10
# The row ceiling, restated from ``mistral5_quant._NANO_GEMV_MAX_M`` (that
# module cannot import this one: the JIT wrapper stays off the quantization
# registry's import path). The CPU test pins this constant, the two gate
# constants and the header's ``kMaxDecodeRows`` to the same number. Physical
# rows, not serving slots: the widest batch this band is sized for is 16
# requests x verify width 8 = 128.
NANO_MAX_M = 128

CUDA_HEADER = "gemm/mistral5_nano_mxfp4_gemv.cuh"


@cache_once
def _jit_mistral5_nano_gemv_module() -> Module:
    args = make_cpp_args(NANO_EXPERTS, NANO_LATENT, NANO_INTER, NANO_TOP_K)
    return load_jit(
        "mistral5_nano_mxfp4_gemv",
        *args,
        cuda_files=[CUDA_HEADER],
        cuda_wrappers=[("run", f"sglang::NanoMxfp4DecodeKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def prepare() -> None:
    """Compile-or-reuse the extension, before any capture. A failure (no
    toolkit, no tvm-ffi) propagates: ``mistral5_quant._nano_gemv_build`` warns
    once per target, remembers it and keeps the grouped kernels, so an
    unavailable compiler costs one attempt per worker rather than one per expert
    layer. Nothing is caught around the kernels themselves."""
    _jit_mistral5_nano_gemv_module()


def nano_mxfp4_moe_gemv(
    x: torch.Tensor,
    w13_packed: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_value: float,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Packed-MXFP4 experts for M in 1..NANO_MAX_M physical rows: ``[M, 768]`` BF16
    in, ``[M, 768]`` BF16 out, with the routed scaling factor applied exactly once.

    The scratch is sized from ``M * top_k`` on every call, so the whole band --
    the 1/2-row baseline and the wide decode/verify rows up to NANO_MAX_M --
    takes the same three launches and the same ordered FP32 combine.

    ``topk_ids`` (``I32``) and ``topk_weights`` (``FP32``) are the router's own
    device tensors and are read on device: ids outside ``[0, 512)`` (EP/DP
    padding uses ``-1``) contribute exactly zero without addressing a bank.
    No host sync, no host-side plan, so this is CUDA-graph replay safe with
    changed ids over reused buffers.
    """
    m, top_k = topk_ids.shape
    inter = torch.empty((m * top_k, NANO_INTER), dtype=torch.bfloat16, device=x.device)
    part = torch.empty((m * top_k, NANO_LATENT), dtype=torch.float32, device=x.device)
    out = torch.empty((m, NANO_LATENT), dtype=torch.bfloat16, device=x.device)
    _jit_mistral5_nano_gemv_module().run(
        x,
        w13_packed,
        w13_scale,
        w2_packed,
        w2_scale,
        topk_ids,
        topk_weights,
        inter,
        part,
        out,
        float(clamp_value),
        float(routed_scaling_factor),
    )
    return out
