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
routed experts ("LeChonk"): M in 1..NANO_MAX_M, top-10, TP1/TP2, BF16 activations.
M counts physical token rows -- padded rows included -- and is independent of
the number of serving slots: 16 concurrent requests verify 64 rows at width 4
and 128 at width 8. For rows 3..NANO_MAX_M, mistral5_quant.nano_gemv_decode_step
checks for decode, target verification or the built-in MTP layer's draft
extension. This wrapper relies on that check.

Runs the native resident banks (U8 E2M1 + U8 UE8M0 block-32 scales, stored
separately for w13/w2) with a register-unpack batched GEMV per (token, slot)
pair, and keeps the grouped path's scratch layout and FP32 per-slot combine, so
the two paths are the same function of the checkpoint. The kernels are adapted
from Strata (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors,
pinned at ``RubenTorney/Strata@d50d1cb290b4fb4a21dc987c75245852d7915d4f``,
``engine/src/nemochonk/nc_kernels.cu``); the optional same-expert W2 reuse is
the same donor's grouped-prefill W2 idea (``k_mxfp4_w2_accum_grouped``,
pinned at ``RubenTorney/Strata@2e053c3dcf1224de9e33f34135e08a9252e2a86d``,
``engine/src/nemochonk/nc_kernels.cu:4616``, whose Nano math matches this
pinned file) with a device-side map instead of a host-built group plan, and
the W1 candidate reuses that same map for the donor's grouped-prefill W1 idea
(``k_mxfp4_w1_act_grouped``, same pinned revision,
``engine/src/nemochonk/nc_kernels.cu:4511-4613``). See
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

# Nano's routed geometry. TP1 retains the global 4096 intermediate; TP2 uses
# the actual 2048-wide local expert banks. The gate in ``mistral5_quant``
# restates these values (importing this module there would put JIT plumbing on
# the quantization-registry import path).
NANO_EXPERTS = 512
NANO_LATENT = 768
NANO_INTER = 4096  # default/TP1; preparation selects the local width
NANO_LOCAL_INTERMEDIATES = (NANO_INTER, 2048)
NANO_TOP_K = 10
# The row ceiling, restated from ``mistral5_quant._NANO_GEMV_MAX_M`` (that
# module cannot import this one: the JIT wrapper stays off the quantization
# registry's import path). The CPU test pins this constant, the two gate
# constants and the header's ``kMaxDecodeRows`` to the same number. Physical
# rows, not serving slots: the widest batch this band is sized for is 16
# requests x verify width 8 = 128.
NANO_MAX_M = 128

# Stride of one record in the same-expert group map (grouped W2, and grouped
# W1 on the candidate path): a count plus up to
# ``NANO_W2_GROUP_MAX_ROUTES`` pair ids, with the map's int32 0 as the
# allocation counter. A group always has at least one member, so one step can
# never need more than one record per (token, slot) pair and the map is
# ``1 + NANO_W2_GROUP_RECORD * pairs`` int32s -- the same ceiling the W2 grid's
# group dimension uses. ``m5nano::kGroupMaxRoutes`` in the header is the same
# four: the record is written by that kernel and sized here, so the two numbers
# travel together.
NANO_W2_GROUP_MAX_ROUTES = 4
NANO_W2_GROUP_RECORD = 1 + NANO_W2_GROUP_MAX_ROUTES

CUDA_HEADER = "gemm/mistral5_nano_mxfp4_gemv.cuh"


@cache_once
def _jit_mistral5_nano_gemv_module(inter: int = NANO_INTER) -> Module:
    if inter not in NANO_LOCAL_INTERMEDIATES:
        raise ValueError(f"Unsupported Nano local intermediate width: {inter}")
    args = make_cpp_args(NANO_EXPERTS, NANO_LATENT, inter, NANO_TOP_K)
    return load_jit(
        "mistral5_nano_mxfp4_gemv",
        *args,
        cuda_files=[CUDA_HEADER],
        cuda_wrappers=[
            ("run", f"sglang::NanoMxfp4DecodeKernel<{args}>::run"),
            (
                "run_grouped_w2",
                f"sglang::NanoMxfp4DecodeKernel<{args}>::run_grouped_w2",
            ),
            (
                "run_grouped_w1w2",
                f"sglang::NanoMxfp4DecodeKernel<{args}>::run_grouped_w1w2",
            ),
        ],
        extra_cuda_cflags=["-O3"],
    )


def prepare(inter: int = NANO_INTER) -> None:
    """Compile-or-reuse the extension for one local width, before any capture.
    A failure (no toolkit, no tvm-ffi) propagates:
    ``mistral5_quant._nano_gemv_build`` warns once per target/width, remembers
    it and keeps the grouped kernels, so an unavailable compiler costs one
    attempt per worker/geometry rather than one per expert layer. Nothing is
    caught around the kernels themselves."""
    _jit_mistral5_nano_gemv_module(inter)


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
    group_w2: bool = False,
    group_w1: bool = False,
    inter: int = NANO_INTER,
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

    ``group_w2`` (default: off) replaces the W2 launch with the same-expert
    reuse: one extra launch builds the group map on this stream from the live
    ``topk_ids`` alone, and the W2 grid rows become groups of up to
    ``NANO_W2_GROUP_MAX_ROUTES`` pairs of one expert instead of single pairs, so
    the bank is loaded and decoded once for the whole group. Every pair keeps
    its own FP32 accumulator, its own slot partial and the control's exact
    arithmetic and epilogue, so W1, the BF16 intermediate, the invalid-route
    zeroing and the ordered combine are untouched -- the same function of the
    checkpoint, read fewer times. Off is the incumbent path and stays directly
    callable (``group_w2=False``, or the ``run`` entry point) as the comparison
    control. The extra map is per-call scratch, zero-filled because a step whose
    routing turns out less repetitive than the grid was sized for must read "no
    group here", not the previous step's record.

    ``group_w1`` (default: off) adds the same reuse to FC1: the one map moves
    before the FC launches, both grouped FCs read it, and each grouped expert's
    W1 bank is loaded once per group too -- still four launches, no extra
    mapping. Every inter row keeps the per-pair W1's exact arithmetic, BF16
    rounding and invalid-route zeroing through the same records. It implies the
    grouped W2 (``run_grouped_w1w2``), so ``group_w2=True`` alone stays the
    incumbent W2-only comparison, directly callable for the A/B.
    """
    if inter not in NANO_LOCAL_INTERMEDIATES:
        raise ValueError(f"Unsupported Nano local intermediate width: {inter}")
    m, top_k = topk_ids.shape
    pairs = m * top_k
    inter_scratch = torch.empty((pairs, inter), dtype=torch.bfloat16, device=x.device)
    part = torch.empty((pairs, NANO_LATENT), dtype=torch.float32, device=x.device)
    out = torch.empty((m, NANO_LATENT), dtype=torch.bfloat16, device=x.device)
    module = _jit_mistral5_nano_gemv_module(inter)
    if not (group_w1 or group_w2):
        module.run(
            x,
            w13_packed,
            w13_scale,
            w2_packed,
            w2_scale,
            topk_ids,
            topk_weights,
            inter_scratch,
            part,
            out,
            float(clamp_value),
            float(routed_scaling_factor),
        )
        return out
    grp = torch.zeros(
        1 + NANO_W2_GROUP_RECORD * pairs, dtype=torch.int32, device=x.device
    )
    grouped = module.run_grouped_w1w2 if group_w1 else module.run_grouped_w2
    grouped(
        x,
        w13_packed,
        w13_scale,
        w2_packed,
        w2_scale,
        topk_ids,
        topk_weights,
        inter_scratch,
        part,
        grp,
        out,
        float(clamp_value),
        float(routed_scaling_factor),
    )
    return out
