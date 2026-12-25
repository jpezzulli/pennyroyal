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
"""The installed ``b12x`` surface the in-tree indexer kernels call into.

The FP8 DSA kernels under :mod:`...mistral5_b12x.dsa_indexer` are carried in
tree, but they launch through helpers FlashInfer's ``b12x`` package already
ships: its CuTe compile/launch path, its Triton launch hook, its scratch layout
and the PTX intrinsics whose bodies are byte-identical to the donor's. Copying
those too would mean copying the donor-wide compiler, its program cache, its
compile pool and its global CUTLASS patches, so the ABI is pinned here instead
and checked once, by :func:`missing_prerequisites`, before a kernel is built.

The surface is stock FlashInfer 0.7.5.post1 (flashinfer-ai/flashinfer @
61f84d72101563f78f51598dc4d9d82c24197055), the release Penny requires. Note the
flat ``b12x._lib.intrinsics``: 0.7.5.post1 keeps every intrinsic in one module,
where the donor had split them into ``intrinsics.{arch,atomics,...}``, so this
tree imports the flat form. A FlashInfer that reorganizes it again fails the
probe with the names it lacks, rather than at the first launch of a backend that
already loaded.

Keep this list in sync with the bundled indexer's imports from ``b12x``.
"""

from __future__ import annotations

import importlib
from typing import Dict, Tuple

__all__ = ["REQUIRED", "missing_prerequisites"]

#: ``module`` -> names a stock release must expose for the vendored kernels.
REQUIRED: Dict[str, Tuple[str, ...]] = {
    "b12x._lib.compile_plan": (
        "compile_only_launches_enabled",
        "launch_triton",
    ),
    "b12x._lib.compiler": (
        "DimKey",
        "KernelCompileSpec",
        "launch",
        "run_compiled",
        "tensor_compile_fact",
    ),
    "b12x._lib.intrinsics": (
        "atomic_add_global_i32",
        "atomic_add_global_u64",
        "atomic_add_shared_i32",
        "cp_async4_shared_global",
        "cp_async4_shared_global_pred",
        "cp_async_u32_shared_global",
        "create_l2_evict_first_policy",
        "f32_to_raw_bits",
        "fmax_f32",
        "fmin_f32",
        "frag_layout_swizzle_16b_to_8b",
        "get_sm_version",
        "get_ptr_as_int64",
        "ld_global_acquire_i32",
        "ld_global_cg_v4_u32",
        "ld_global_nc_f32",
        "ld_global_nc_u32",
        "ld_global_v4_u32",
        "ld_shared_f32",
        "ld_shared_i32",
        "ld_shared_i32_relaxed",
        "ld_shared_v4_u32",
        "ldmatrix_m8n8x2_b16",
        "ldmatrix_m8n8x4_b16",
        "ldmatrix_m8n8x4_left_half_b16",
        "ldmatrix_m8n8x4_right_half_b16",
        "mma_m16n8k32_f32_e4m3",
        "mxfp8_mma_m16n8k32_f32_e4m3",
        "red_add_global_i32",
        "red_add_global_release_i32",
        "red_add_shared_i32",
        "shared_ptr_to_u32",
        "spin_wait_global_ge_i32",
        "st_global_v2_f32",
        "st_global_v2_u32",
        "st_global_v4_f32",
        "st_global_v4_u32",
        "st_shared_i32",
        "st_shared_u8",
        "st_shared_v4_u32",
        "threadfence",
        "u32_as_f32",
    ),
    "b12x._lib.scratch_layout": (
        "SCRATCH_ALIGN_BYTES",
        "align_up",
        "dtype_nbytes",
        "materialize_scratch_view",
    ),
    # Submodules rather than attributes, reached with
    # ``from b12x.attention._shared.cute import <name>``.
    "b12x.attention._shared.cute": (
        "copy",
        "ops",
    ),
}


def missing_prerequisites() -> Tuple[str, ...]:
    """Describe what the installed ``b12x`` lacks, or ``()`` when it has it all.

    A package that cannot be imported at all is reported as one entry naming the
    distribution, so the caller's message can tell "FlashInfer is not installed"
    apart from "the installed FlashInfer predates these kernels" -- the first
    needs an install, the second a matching one.
    """
    try:
        importlib.import_module("b12x")
    except ImportError as error:
        return (f"b12x is not importable ({error})",)
    missing: list[str] = []
    for module, names in REQUIRED.items():
        try:
            resolved = importlib.import_module(module)
        except ImportError:
            missing.append(module)
            continue
        for name in names:
            if hasattr(resolved, name):
                continue
            try:
                # ``from <module> import <name>`` also resolves a submodule,
                # which the import system may not have set on the parent yet.
                importlib.import_module(f"{module}.{name}")
            except ImportError:
                missing.append(f"{module}.{name}")
    return tuple(missing)
