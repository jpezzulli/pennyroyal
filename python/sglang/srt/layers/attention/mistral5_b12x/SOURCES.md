# Sources for the bundled b12x FP8 sparse indexer

LeChonk bundles the indexer under its own namespace and uses the FlashInfer
installation that Penny already requires. Nano's two-rank SM120 path adds
local tie resolution to the grouped and fused prefill kernels.

## Revisions

| Role | Revision | Used for |
| --- | --- | --- |
| Donor (carried) | Local Inference Lab [`flashinfer`](https://github.com/local-inference-lab/flashinfer) @ `84fa0d615efcf8432e3884a4983c3f2909bc15b6`, tree `flashinfer/experimental/b12x` @ `b4ac8a4e121a5f024e8d817473a8315b0f656867` | the FP8 indexer kernels and its paged scratch planner (PR #599 packed contiguous prefill + fused/tiled decode, PR #606 fused FP8 prefill, PR #610 paged grouped decode) |
| Stock (imported, not copied) | [`flashinfer-ai/flashinfer`](https://github.com/flashinfer-ai/flashinfer) @ `61f84d72101563f78f51598dc4d9d82c24197055` = 0.7.5.post1, i.e. the `flashinfer_python[cu13]==0.7.5.post1` Penny already requires | CuTe compile/launch, Triton launch hook, PTX intrinsics, scratch layout |

License: Apache-2.0, as the donor's and stock's own. Upstream copyright headers
are preserved; `fp8_prefill_fused.py` and `fp8_grouped_decode.py` keep NVIDIA's,
`_device.py`/`_scratch.py`/`_pipeline.py` keep b12x's.

## Grouped decode update

The grouped score kernel follows [Local Inference Lab #707](https://github.com/local-inference-lab/flashinfer/pull/707)
by aliasocracy, merge `52b7cc3b9588322c89de1d44e16528f52f9b8300`.
Its K-index and scale reads mark streaming data for early L2 eviction.
The score compile key advances to version 4. Stock provides
`create_l2_evict_first_policy`. The scale copy helper
`cp_async4_shared_global_l2hint` in `_memory.py` comes from the same
merge at `_lib/intrinsics/memory.py` (blob `34cdb12bb63247aa879d80bf3381ed8aab6d4201`).
Other kernels remain at the revisions above.

## What is carried

Every file below is the donor's, byte for byte except the import lines and the
adaptations listed after the table. The five-line `# Vendored from ...` marker at
the top of each is ours.

| In-tree file | Donor path (under `flashinfer/experimental/b12x/`) |
| --- | --- |
| `dsa_indexer/paged.py` | `attention/dsa_indexer/paged.py` |
| `dsa_indexer/scratch.py` | `attention/dsa_indexer/scratch.py` |
| `dsa_indexer/kernel.py` | `attention/dsa_indexer/kernel.py` |
| `dsa_indexer/contiguous_kernel.py` | `attention/dsa_indexer/contiguous_kernel.py` |
| `dsa_indexer/tiled_topk.py` | `attention/dsa_indexer/tiled_topk.py` |
| `dsa_indexer/fp8_prefill_fused.py` | `attention/dsa_indexer/fp8_prefill_fused.py` |
| `dsa_indexer/fp8_grouped_decode.py` | `attention/dsa_indexer/fp8_grouped_decode.py` |
| `dsa_indexer/fused_indexer.py` | `attention/dsa_indexer/fused_indexer.py` |
| `dsa_indexer/_impl.py` | `attention/dsa_indexer/_impl.py` |
| `dsa_indexer/reference.py` | `attention/dsa_indexer/reference.py` |
| `dsa_indexer/msa_reference.py` | `attention/dsa_indexer/msa_reference.py` |
| `dsa_indexer/schedule_metadata.py` | `attention/dsa_indexer/schedule_metadata.py` |
| `_shared/fused_indexer_scratch.py` | `attention/_shared/fused_indexer_scratch.py` |
| `_scratch.py` | `_lib/scratch.py` |
| `_pipeline.py` | `_lib/pipeline.py` |
| `_device.py` | `_lib/utils/device.py` |
| `_tuning.py` | `attention/dsa_indexer/_tuning.py`, lines 31-34 only |
| `_memory.py` | `_lib/intrinsics/memory.py`, three ops that stock lacks |
| `_stock.py`, `__init__.py` | ours: the stock-ABI table and the factory |

`dsa_indexer/__init__.py` and `_shared/__init__.py` are ours and import nothing;
the donor's `dsa_indexer/__init__.py` installs its lazy public API
(`install_lazy_api`, `api.py`) which is the tuning-facing surface, not kernels.

Relative imports were rewritten (`b12x.attention.dsa_indexer.x` -> `.x`,
`b12x.attention._shared.fused_indexer_scratch` -> `.._shared...`,
`b12x._lib.{scratch,intrinsics.memory,utils.device}` -> the carried modules,
`b12x._lib.pipeline` -> `.._pipeline`). The changes below describe the
local adaptations.

## Nano TP2 selection

Both ranks score the same four index heads. When scores tie at the cutoff,
the order in which GPU threads claim slots can give each rank different
tokens. For equal FP32 scores, Nano TP2 keeps the higher logical token
position first. The kernels visit newer pages first, so an older token tied
with the current cutoff cannot displace a winner.

The local `dsa_indexer/stable_selection.py` adapts the donor's radix selection.
It treats signed zeros as equal and uses two 10-bit position digits only
when a score tie spans the cutoff. This covers positions 0 through 1,048,575.
Grouped decode, W4 verification and eager fused prefill use this rule at
intermediate trims and final selection, including the grouped split merge.
Each rank translates the winning positions to its own cache slots. With
identical scores the selected set agrees, although output order may vary.

`dsa_indexer/paged.py` restricts this mode to those two kernel families.
TP1 retains its existing selection. The TP2 score, merge and prefill
compile keys are separate. When changing the shared selection helper,
bump all three TP2 versions together as described under Kernel cache keys.

## What is not carried, and what replaced it

* **Launch and compile path** — `_lib/compiler.py`, `_lib/compile_plan.py`,
  `b12x.preparation`. The vendored kernels call the installed stock versions:
  `KernelCompileSpec`, `launch`, `run_compiled`, `tensor_compile_fact`, `DimKey`,
  `DeferredCuTeKernel`, `compile_only_launches_enabled`, `launch_triton`. Every
  one of those exists in 0.7.5.post1 with the same signature, and stock's
  `launch`/`compile` are what the donor was written against here. Copying the
  donor's compiler would have meant copying its program cache, its compile pool,
  its `runtime_patches` CUTLASS monkeypatches and its tuning ledger with it.
* **PTX intrinsics** — stock's `_lib/intrinsics` exports all but three of what the
  kernels use, and the ones it does export are byte-identical to the donor's
  (verified by comparing the function ASTs). `_memory.py` re-exports those and
  carries `cp_async4_shared_global_pred_l2_256b`, `cp_async4_shared_global_l2hint` and
  `st_global_relaxed_gpu_v4_u32` verbatim. 0.7.5.post1 keeps all of them in one
  flat module, where the donor had split them into
  `intrinsics.{arch,atomics,math,mma,packed,sync,memory}` with a docstring-only
  `__init__` that re-exports nothing, so the vendored files import the flat form;
  `_stock.REQUIRED` names the whole surface, and the factory raises it as a list
  if an installed FlashInfer moves them again.
* **Scratch specs** — the donor's `ScratchBufferSpec` grew an `alignment` field,
  which the paged plan needs because the index cache is read by vector loads at a
  declared stride. Stock's has no alignment, so `_lib/scratch.py` is carried
  whole rather than re-exported. `_lib/scratch_layout.py` is unchanged between
  the two and is imported from stock.
* **CuTe pipeline** — `_lib/pipeline.py` is the donor's fenced
  `PipelineTmaAsync`/`PipelineAsync` wrappers. Stock keeps an older copy at
  `attention/_shared/cute/pipeline.py` without the SM120 fences and the
  `PipelineTmaStore`/`Agent`/`CooperativeGroup` re-exports the kernels need, so
  it is carried. `_shared/cute/{copy,ops}.py` are ABI-compatible with stock
  (`ops.py` identical; `copy.py` differs only in a parameter annotation for a
  function the indexer does not call), so those two come from stock.
* **Device helpers** — `_lib/utils/device.py` is carried whole. Stock's
  `_lib/utils.py` is a different module (dtypes and pointers), and the SM-count,
  green-context and cooperative-launch arithmetic the planner uses
  (`effective_cooperative_sms`, `get_active_sm_count`, `require_min_compute_sms`,
  `validate_reserve_sms`, `validate_active_sm_count`) is donor-only. Its two
  caches are declared locally instead of imported from `_lib.utils.dtypes`,
  which is where the donor keeps them and where stock does not.
* **MXFP4** — `mxfp4.py`, `_mxfp4_preparation.py`, `_mxfp4_tuning.py`,
  `_dcp.py`, `glm_pool.py`, `_glm_pool_kernels.py`, `hierarchical_fused.py`,
  `msa.py`, `_position_sort.py` and `_ops.py` are not carried: LeChonk's index
  cache is FP8 keys with FP32 row scales, in the packed `[64 * (128 + 4)]` layout
  `mistral5_dsa_kernels.index_key_views` already writes. The donor's fused
  indexer serves MXFP4 through them, so the MXFP4-only paths here fail with a
  `NotImplementedError` naming what is missing rather than importing a module
  this tree does not have: `dsa_indexer/scratch.py`'s `cache_format="mxfp4"`
  branch of `plan_indexer_scratch`, `dsa_indexer/_impl.py`'s MXFP4 compile-cache
  clear, and in `dsa_indexer/fused_indexer.py` the candidate fast-lookup default
  and the `mxfp4=True` construction (which needs `_TensorCorePagedScore`) -- the
  latter rejecting explicit MXFP4 on the host, before any kernel is traced. The
  donor's `self.mxfp4` query staging is dropped from the kernel body rather than
  left as a raise there: an early exit inside a traced region is rejected by the
  CuTe DSL frontend (`UNSUP_EARLY_EXIT`) even in a `const_expr` arm it omits, so
  only the FP8 staging arms compile. `_check_mxfp4_cooperative_residency` (called
  only by `_mxfp4_preparation`, and asking for a
  `b12x.preparation.types.CandidateResourceIneligibleError` stock does not define)
  is likewise not carried.
* **Tuning stack** — `attention/dsa_indexer/_tuning.py`, `_preparation.py` and
  `api.py` are the donor's knob space, and this tree passes its route and its
  streamed supertile width explicitly, so the only part that has to exist is the
  four-value `FUSED_MERGE_*` vocabulary the planner and the fused kernel validate
  against. That is `_tuning.py`.

## Kernel cache keys

`b12x._lib.compiler` keys a compiled CuTe object on the explicit
`KernelCompileSpec(kernel_id, version, facts)`, on `_explicit_spec_compile_target`
(which is `_function_fingerprint` of the entry callable), on the fingerprint of the
*installed* b12x package, and on the toolchain, device architecture, compile
options and environment. Two things keep the carried kernels from colliding with
the stock ones of the same name:

* the vendor already raised the version of every kernel whose body it changed
  (`attention.indexer.paged_logits` 2->3, `paged_tiled_logits` 2->3,
  `tiled_topk`/`row_topk` 4->5, `contiguous_logits` 3->5,
  `contiguous_block_scores` 2->3, `fused_indexer` 1->3), and PR #606/#610 add
  ids stock does not register at all
  (`attention.indexer.fp8_prefill_fused`, `attention.dsa_indexer.fp8_grouped_*`);
* the carried kernels' `__module__` starts with
  `sglang.srt.layers.attention.mistral5_b12x`, not `b12x`, so `_function_fingerprint`
  hashes their source instead of folding them into the b12x package fingerprint.
  The key is therefore distinctive even where an id and version do match stock.

That hash covers the **entry callable only**: `_function_fingerprint` takes
`inspect.getsource` of the decorated kernel, and the payload has no entry for the
functions that kernel calls. Editing a nested helper that is traced into a kernel
-- an op in `_memory.py`, a device helper in `_device.py`, the pipeline in
`_pipeline.py`, a shared `_smem_addr_from_b128_offset`-style routine in
`kernel.py` consumed by `contiguous_kernel.py` -- leaves the key alone, and the
disk cache will hand back a cubin built before the edit. Such a change has to
bump the `version` at the `KernelCompileSpec` call sites that reach it (the donor
bumps the same way, which is the first bullet above). The stock fingerprint does
not cover this tree either, so a `pip install -U flashinfer` moves the key only
for the helpers taken from stock.

The local FP8 fix removed the MXFP4 query-staging branch from
`DSAFusedIndexerKernel.kernel`. FlashInfer fingerprints
`DSAFusedIndexerKernel.__call__`, which stayed unchanged when the nested
kernel changed. To prevent reuse of an older compiled binary, our
`_launch_fused` wrapper raises the donor's `attention.indexer.fused_indexer`
compile spec version from 3 to 4 and updates all four variant names from
`fused_indexer_v15_*` to `fused_indexer_v16_*`.

## Environment

No new variables. The donor's own `B12X_*` reads come along unchanged
(`B12X_PAGED_INDEX_SUPERTILE_K`, `B12X_INDEXER_STREAM_SCORER`,
`B12X_INDEXER_TWO_LEVEL_FOLD*`, `B12X_DSA_VALIDATE_PAGE_IDS`,
`B12X_VALIDATE_PAGED_INDEXER_CUDA_VALUES`, `B12X_INDEXER_DIRECT_K`,
`B12X_FUSED_FP8_PREFILL`, `B12X_DSA_CONTIGUOUS_PREFILL_*`,
`B12X_OFFLINE_COMPILE_DEVICE_ORDINAL`). The adapter passes the route and the
supertile explicitly, so the routing and width variables never apply, and
`B12X_FUSED_INDEXER=0` keeps its donor meaning of removing the fused decode
route. `B12X_FUSED_FP8_PREFILL` only moves `route="auto"`, which the adapter
never asks for.

## Validation scope

For Nano TP2, CPU checks cover routing and position-to-slot mapping with
supplied rankings. Device validation must compare scores and selected
logical positions across ranks, including ties, different physical page
orders, split merges and W4 replay.

CPU checks covered the imports, scratch planning and binding for all five
routes. The checks used FlashInfer 0.7.5.post1 and CUTLASS DSL 4.8.0. A static
scan also checked 63 relative imports, including 17 inside functions.

On SM120, verify cold compilation and execution for each route, the fused
decode occupancy limit, page mapping and causal top-2,048 selection. Include
valid grouped requests longer than 2,048 tokens and changes to live lengths
during graph replay. Hardware correctness and throughput remain unverified.
