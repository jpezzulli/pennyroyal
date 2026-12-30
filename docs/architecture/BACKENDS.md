# Penny Royal backends on RTX PRO 6000

Penny Royal 3.5.3 serves both models through the Rust HTTP frontend.
Flash-Next uses the Rust cache tree. [LeChonk Nano](../../configs/pennyroyal/LECHONK.md)
uses Python UnifiedTreeCore on one GPU and Rust TreeCore on two.
The recipes select different GPU kernels and use separate cache namespaces.

<a id="lechonk-nano-beta"></a>

## LeChonk Nano

With a 64K draft map, Penny shares the selected rows before automatic cache sizing. The mapped draft uses FP8 output weights with FP32 logits. The [measured W4 profile](../../configs/pennyroyal/LECHONK.md#qualified-profile) enables rejection sampling by default and checks proposals against the full target vocabulary. On TP2, workers agree on each sampled mapped token before continuing the draft.

The one- and two-GPU launchers select MXFP4 experts, MXFP8 expert prefill, FP8
target and draft KV, and the bundled B12x sparse indexer. The checkpoint
supplies its own NEXTN draft. With four physical verification rows, the
indexer gives each query an independent group. Larger batches retain the
shared layout. On TP1, tied zero scores at the boundary can change which
IDs are selected. On TP2, grouped decode, W4 verification and fused prefill
break ties by keeping higher logical positions first. Each rank maps those
positions to its own cache slots. The [B12x sources](../../python/sglang/srt/layers/attention/mistral5_b12x/SOURCES.md)
describe the bundled code and upstream credits.

## Qwen3.8 Flash-Next

| Recipe | Target MoE | Native NEXTN MoE | Proposal vocabulary |
|---|---|---|---|
| `next`, one GPU (default) | FlashInfer SM12x NVFP4 with packed FP8 expert scales | FlashInfer CUTLASS, BF16 routed experts | 65,536 FR-Spec IDs |
| `next`, two GPUs | FlashInfer SM12x NVFP4 with the model’s default scales and four wider verification paths | FlashInfer CUTLASS | 65,536 FR-Spec IDs |

On one GPU, FR-Spec selects `flashinfer_sm12x_nvfp4_penny`. Its kernels
reconstruct the original FP8 scale bytes as they use them. The loader frees
its packing buffer before Penny sizes the GPU KV pool. For the model’s
default scales, set `PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4`.
The single-GPU FR-Spec launch defaults to the fixed W4 width, seven requests
and 36 device Mamba slots. `PENNY_MTP_POLICY=tiered` or `adaptive`,
`MAX_RUNNING_REQUESTS` and `MAX_MAMBA_CACHE_SIZE` stay explicit overrides.

On two GPUs, FR-Spec keeps its earlier profile: the model’s default scales,
the tiered width at four requests and 24 slots, and a 0.94 static memory
fraction. You can also select CUTLASS. [Community members](../../COMMUNITY-RESULTS.md#flash-next-on-two-gpus)
tested `3.2.0-tp2-test` and 3.2.1 on two GPUs, and that remains the GPU
evidence for this path. For 3.2.2 we checked the two-GPU launch settings on
CPU and tested serving on one GPU; 3.5.0 checks launch settings on CPU as well.
[Launch selection](../../configs/pennyroyal/qfn-execution.sh) · [3.5.0 results](../../RESULTS.md#penny-royal-350) · [3.3 results](../../RESULTS.md#penny-royal-33) · [3.2.2 results](../../RESULTS.md#penny-royal-322) · [Discussion #215](https://github.com/jpezzulli/pennyroyal/discussions/215)

## Serving path (Rust)

The maintained Flash-Next NEXTN launches require the Rust HTTP frontend and
the Rust cache tree. The old Python HTTP app and the C++ tree are not offered
there. The frontend enforces the configured API key and can return opt-in
prompt and response token IDs on a non-streaming chat call. Image placeholders
are read as typed slots in the request layout, and quoted vision markers in
message text stay plain text. Rendered token prefixes are reused across
workers. Request counters, latency histograms and the Prometheus read run in
the frontend outside the scheduler, and request latency is measured after the
last frame is delivered. The compiled parts ship with the package and the
image; a launch missing one stops at startup instead of compiling. Optional
[Grafana Live](../../configs/pennyroyal/GRAFANA-LIVE.md) publishing is off by
default. The GPU backends below are unchanged by this.

The Rust server accepts inline images and [HTTP or HTTPS image URLs](../../CONFIGURATION.md#image-urls).
It downloads remote images before sending them to the CPU workers. Requests
with multiple choices share the download. The Rust preprocessing cache is
off by default. Python media-device and cache settings do not control it.

## Attention and speculative verification

| Phase | Backend and work |
|---|---|
| Qwen sparse attention (QSA) prefill | Triton sparse grouped-query attention. Chunked prefill uses the packed path when a prefix is present. |
| QSA decode and verification | Triton gathers the selected KV rows. FlashInfer paged XQA attends to those rows on SM120, including target verification and native draft extension on the paged path. |
| QSA index scoring | TileLang scores compressed BF16 index keys. During uniform four-token target verification on TP1, four index heads can share a key tile across rows. Each row retains its own visibility mask and top-k selection. Decode, eight-token verification, and ragged batches use per-row scoring. |
| QSA index selection | The measured checkpoint selects 512 compressed blocks using SGLang’s JIT top-k. Native draft decode reuses target-aligned indices. |
| Gated DeltaNet (GDN) prefill and decode | FlashInfer handles both phases with BF16 recurrent state. The SM12x prefill kernel uses FP16 matrix operations with FP32 carry. |
| GDN verification and recovery | With intermediate SSM storage disabled, FlashInfer WY computes verification outputs. A separate FlashInfer replay writes recurrent state for the accepted steps. Full/tree state-writing verification uses Triton on SM120. |
| Vocabulary and sampling | FR-Spec selects rows of the output head, including their scales when using FP8. It maps draft IDs back to target IDs before verification. The target uses its full vocabulary. Native NEXTN accepts `min_p` sampling. The qualified single-GPU launch filters and draws with the packaged W4 sampler pair that ships beside the serving package. |

[QSA attention](../../python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py) · [QSA index scoring](../../python/sglang/srt/layers/attention/qsa/qsa_indexer.py) · [GDN dispatch](../../python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py) · [Accepted-state recovery](../../python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py)

## Precision and weight loading

Single-GPU FR-Spec groups adjacent expert weights into large reads and
transfers each group to the GPU together. The loader reads the remaining
tensors by name on the CPU. It skips shards that the bulk plan covered in
full. When host RAM permits, the reads use the filesystem page cache.
Otherwise the loader requests direct I/O where the filesystem supports it.

If the loader declines a plan before writing weights, it logs the reason
and uses ordinary placement. A failed transfer after placement begins stops
startup because the destination may contain only part of the weights.

With RAM-backed PLE, the loader reads the embedding table in parallel with
the target weights and pins the memory once the rows are in place. It
rereads the table on every start. The [two startup caches](../../CONFIGURATION.md#startup-caching)
save the bulk plan and the packed scales. [Weight loader](../../python/sglang/srt/model_loader/loader.py)

Ordinary target loading uses FastSafetensors 0.5.0 with host staging and
a buffered CPU reader for RAM-backed PLE shards. The native NEXTN head
uses FastSafetensors too. It checks shard headers first and reads only the
shards containing draft weights, **3 of 206** on our checkpoint. The build
pairs FlashInfer 0.7.5.post1 with CuTe DSL 4.8.0. [Build guide](../../BUILD.md)

[Online FP8](../configuration/FP8.md) converts eligible dense projections, HyperConnection
mix weights and the output head at load time. Expert scale packing is a
separate choice. The Flash-Next FR-Spec recipe enables wider verification
kernels on one or two GPUs. Eligible batches of 17–64
rows can use the wider projection, output-head and Triton HC MIX2 kernels.
The two-GPU MIX2 path also requires the standard two-rank layout and
non-deterministic execution.

The qualified single-GPU launch (one GPU, packed scales, fixed W4) turns on
programmatic dependent launch (`SGLANG_TRITON_PDL=1`) and adaptive target
autotuning (`SGLANG_ADAPTIVE_TARGET_AUTOTUNE=1`), first tried as opt-ins in
the December 3 run. It also enables cache reporting. You can override the
two tuning settings explicitly. Strict thinking filters tool-call markers
during reasoning on both GPU configurations, across all width policies.
[Launch controls](../../BUILD.md#operator-tuning)

The recipe keeps FP8 E4M3 KV. An experimental NVFP4 KV cache sits behind an
explicit `--kv-cache-dtype nvfp4` with `SGLANG_QSA_NVFP4_KV=1`: SM120 only,
the FlashInfer attention paths, a native draft that inherits the KV format,
and the host tier in RAM only without the disk tier. It is off by default,
the configurator does not offer it, and no measurement here covers it.

## Qualified configuration matrix

These single-GPU FR-Spec runs used different settings.
[December 18 results](../../RESULTS.md#penny-royal-33) · [December 11 results](../../RESULTS.md#penny-royal-322) · [December 3 results](../../RESULTS.md#penny-royal-32-december-3-2026)

| Setting | Public default in 3.5.0 | December 11, 3.2.2 | December 3, 3.2.0 |
|---|---|---|---|
| Expert scales | Packed | Packed | Model’s default scales |
| Width policy | Fixed W4 | Adaptive | Adaptive |
| Request capacity / Mamba slots | 7 / 36 | 6 / 36 | 6 / 36 |
| Reasoning effort | Medium | Xhigh | Xhigh |
| Context per request | 524,288 tokens | 524,288 tokens | 524,288 tokens |
| Shared GPU KV capacity | Sized at startup | 1,335,936 tokens | 1,134,720 tokens |
| Host cache | 32 decimal GB | 37 decimal GB | 32 decimal GB |
| PLE table placement | RAM | RAM | RAM |

The December 18 source run used the release settings with xhigh reasoning and
a 48 decimal GB host tier, and the December 19 container check used the public
defaults of medium reasoning and the 32 GB host budget. Both disabled NIXL
explicitly; the disk tier stays on by default. Both sized 1,513,408 GPU KV
tokens.
[Memory and persistence](MEMORY-AND-PERSISTENCE.md#what-fit-in-322) records
both.

Target and native draft KV use FP8 E4M3 with 64-token pages. QSA keeps one compressed BF16 index row per four tokens. HiCache transfers packed KV and saves Mamba checkpoints with their PLE state and the corresponding QSA keys. The optional NIXL POSIX FILE tier persists that state on disk. The PLE embedding table can separately move to NVMe. [Memory and persistence](MEMORY-AND-PERSISTENCE.md) · [NVMe PLE](../configuration/NVME-PLE.md)

### How the SM120 gates were handled

The launcher selects FlashInfer for GDN prefill and decode. SGLang dispatches the output-only verification and accepted-state replay separately, preserving the state-writing fallback. QSA uses FlashInfer’s XQA dispatch on SM120. The TRTLLM-Gen QSA cubin examined in the original bring-up targets SM100. [Source lineage](../development/PROVENANCE.md) · [FlashInfer issue 3628](https://github.com/flashinfer-ai/flashinfer/issues/3628) · [TensorRT-LLM issue 11799](https://github.com/NVIDIA/TensorRT-LLM/issues/11799)

Earlier backend matrices remain available with the releases that used them. [3.1.7 backend reference](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.1.7/BACKENDS.md)
