# Copyright (c) 2025 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PTX memory intrinsics the in-tree indexer kernels need.

Stock FlashInfer 0.7.5.post1 exports most of these from ``b12x._lib.intrinsics``
and its bodies are byte-identical to the donor's, so they are re-exported here
rather than copied. The two CuTe ops below -- a predicated ``cp.async`` with an
L2 hint, and a relaxed GPU-scope vector store -- do not exist in that release and
are carried verbatim.

Source: Local Inference Lab ``flashinfer`` @
84fa0d615efcf8432e3884a4983c3f2909bc15b6, tree
``flashinfer/experimental/b12x/_lib/intrinsics/memory.py`` @
b4ac8a4e121a5f024e8d817473a8315b0f656867 (Apache-2.0).
"""

from b12x._lib.intrinsics import (  # noqa: F401  (re-exported for the kernels)
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    cp_async_u32_shared_global,
    get_ptr_as_int64,
    ld_global_cg_v4_u32,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_left_half_b16,
    ldmatrix_m8n8x4_right_half_b16,
    shared_ptr_to_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_global_v4_f32,
    st_global_v4_u32,
    st_shared_u8,
    st_shared_v4_u32,
    u32_as_f32,
)
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

__all__ = [
    "cp_async4_shared_global",
    "cp_async4_shared_global_pred",
    "cp_async4_shared_global_pred_l2_256b",
    "cp_async_u32_shared_global",
    "get_ptr_as_int64",
    "ld_global_cg_v4_u32",
    "ld_global_nc_f32",
    "ld_global_nc_u32",
    "ld_global_v4_u32",
    "ld_shared_v4_u32",
    "ldmatrix_m8n8x2_b16",
    "ldmatrix_m8n8x4_b16",
    "ldmatrix_m8n8x4_left_half_b16",
    "ldmatrix_m8n8x4_right_half_b16",
    "shared_ptr_to_u32",
    "st_global_relaxed_gpu_v4_u32",
    "st_global_v2_f32",
    "st_global_v2_u32",
    "st_global_v4_f32",
    "st_global_v4_u32",
    "st_shared_u8",
    "st_shared_v4_u32",
    "u32_as_f32",
]


# --- carried verbatim from the donor, newer than stock 0.7.5.post1 ----------


@dsl_user_op
def cp_async4_shared_global_pred_l2_256b(
    smem_addr: Int32, gmem_addr: Int64, pred: Int32, *, loc=None, ip=None
):
    """Predicated 16-byte `cp.async.cg.shared.global.L2::256B` copy."""
    llvm.inline_asm(
        None,
        [
            Int32(pred).ir_value(loc=loc, ip=ip),
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.ne.b32 p, $0, 0; @p cp.async.cg.shared.global.L2::256B [$1], [$2], 16; }",
        "r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_relaxed_gpu_v4_u32(
    base_ptr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Store 128 bits (4 x uint32) to global memory with GPU-scope relaxed ordering."""
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.gpu.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
