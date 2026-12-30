<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/penny-royal/logos/logo-horizontal-dark.svg">
    <img src="assets/brand/penny-royal/logos/logo-horizontal-light.svg" alt="Penny Royal" width="480">
  </picture>
</p>

<a id="sglang-for-qwen38-on-one-nvidia-rtx-pro-6000-blackwell-sm120"></a>

<a id="penny-royal--qwen38-flash-next-and-mistral-5-nano-lechonk-on-rtx-pro-6000"></a>

<a id="penny-royal--qwen38-flash-next-on-rtx-pro-6000"></a>
<a id="penny-royal-dev--qwen38-flash-next-and-mistral-5-nano-lechonk-on-rtx-pro-6000"></a>

# Penny Royal DEV

**High-performance inference for NVIDIA RTX PRO 6000 Blackwell**

[Native development preview](#development-preview) · [Performance](#performance) · [Architecture](#architecture-and-engineering) · [Model profiles](#choose-a-model) · [Build and launch](#build-and-launch) · [Documentation](docs/README.md)

> [!TIP]
> **🔔 Subscribe to Penny Royal releases**
>
> Sign in to GitHub. At the top right of the [Penny Royal repository](https://github.com/jpezzulli/pennyroyal), choose **Watch → Custom → Releases → Apply**.
>
> For release alerts only, leave the other event types unchecked. Starring the repository alone won’t subscribe you.

Penny Royal is a specialized inference engine for **Qwen3.8 Flash-Next** and **Mistral 5 NemoChonk Nano (LeChonk)** on one or two RTX PRO 6000 GPUs. It serves long-context coding, reasoning and multimodal workloads through a custom Rust HTTP server.

Penny Royal builds on [SGLang](https://github.com/sgl-project/sglang) and [FlashInfer](https://github.com/flashinfer-ai/flashinfer) with SM120 kernels for sparse attention, speculative verification and quantized expert execution. Its [HiCache and NIXL implementation](#hicache-and-nixl-for-hybrid-models) lets both models recover long conversations from system RAM or NVMe, including the recurrent state and sparse attention indexes needed to continue generating correctly.

On **one 96 GB GPU**, Flash-Next supports **524,288 tokens per request** and NemoChonk Nano supports **1,048,576**. On a 98K coding workload with a shared prefix, Nano sustained **1,261 tokens/s across 16 concurrent requests** with a median of **79 tokens/s per stream**.

<a id="performance-and-qualification"></a>
<a id="performance-and-testing"></a>

**New in [3.5.4](releases/3.5.4/README.md)** · When an agent returns with a tool result, Penny now gives the checkpoint at the end of the prompt a better chance of surviving cache pressure. In [one 192K-token follow-up with Rust TreeCore on both versions](releases/3.5.4/qualification.md#when-the-host-cache-was-full), LeChonk reused 192,384 tokens instead of 34,048. The first token arrived in **0.43 seconds**, down from **10.46 seconds**.

**One serving stack.** We’ve deprecated the Python HTTP server and the Python cache tree because we can’t effectively maintain and test two serving stacks in parallel. Flash-Next and LeChonk now require Rust HTTP and Rust TreeCore. [Native upgrades need a Rust cache rebuild](BUILD.md#from-353).

## Performance

The measurements below come from tagged releases. [Native development preview](#development-preview) builds identify their source revision at startup.

<a id="352-on-one-rtx-pro-6000"></a>
<a id="generation"></a>

### Prefill and decode on one 96 GB RTX PRO 6000

**Penny Royal 3.5.2** · Native Rust server · Uncached prefill with warm kernels · Sustained long-form decode with xhigh reasoning

| Tokens per second | Qwen3.8 Flash-Next | Mistral 5 Nano |
|---|---:|---:|
| **Prefill · 64K** | **15,569** | **16,025** |
| **Prefill · 490K** | **12,813–13,752** | **14,301–14,511** |
| **Decode · C1** | **221.48** | **207.48** |
| Decode · C6 combined | 667.95 | 683.85 |
| Decode · all default slots combined | 748.99 at C7 | 805.99 at C8 |

**490K needle test passed on both models at approximately 10%, 50% and 90% depth** (49K, 245K and 441K tokens). Across two distinct prompts, time to first token was **37.53–39.87 s** on Flash-Next and **34.39–34.87 s** on LeChonk.

[Cold prompts and time to first token](releases/3.5.2/qualification.md#cold-prefix-prefill) · [Writing results and peaks](RESULTS.md#long-form-writing) · [How we measure](RESULTS.md#how-we-measure-current-penny-performance)

### LeChonk coding with 98K tokens of input

The 3.5.2 coding runs used two prompts of approximately 98,000 tokens each. Generation at C1 averaged **245.88 tok/s**. At C16 the median stream delivered **79 tok/s**.

| Active requests | Sustained tok/s | Peak tok/s |
|---|---:|---:|
| C1 | 245.88 | 357.41 |
| C6 | 798.66 | 907.95 |
| C8 | 961.85 | 1,081.55 |
| C10 | 998 | 1,104 |
| C12 | 1,086 | 1,203 |
| C14 | 1,185 | 1,307 |
| **C16** | **1,261** | **1,372** |

C1 used one cold prompt and one with 94,208 tokens reused. Concurrent requests each reused 97,920 tokens and reached their 2,048-token cap. Rates cover complete intervals with all streams active. Nano defaults to eight active requests. C10–C16 used a higher limit.

[Individual coding runs](releases/3.5.2/qualification.md#coding-at-98k) · [C10 through C16 and per-stream measurements](RESULTS.md#coding-at-98k)

[Full results](RESULTS.md) · [3.5.4 qualification](releases/3.5.4/qualification.md) · **[Real-world deployments and independent validation](COMMUNITY-RESULTS.md)**

<a id="what-makes-penny-different"></a>
<a id="why-this-runtime-exists"></a>
<a id="built-for-the-way-we-use-it"></a>

## Architecture and engineering

### Custom Rust HTTP server

Both profiles serve OpenAI Chat Completions, Responses and Anthropic Messages through Penny Royal’s [Rust frontend](docs/architecture/BACKENDS.md#serving-path-rust). Workers reuse rendered prompt prefixes. The server handles streaming, tool calls and multimodal input, and keeps request metrics and Prometheus collection outside the inference scheduler. Latency includes delivery of the last response frame.

[Client configuration](CONFIGURATION.md#codex-and-claude-code) · [Images](CONFIGURATION.md#image-urls) · [Video](CONFIGURATION.md#video-input) · [Grafana Live](configs/pennyroyal/GRAFANA-LIVE.md)

<a id="hicache-and-nixl"></a>
<a id="hicachenixl-persistence"></a>
<a id="memory-recovery-and-automatic-kv-sizing"></a>
<a id="conversation-cache-and-host-memory"></a>

### HiCache and NIXL for hybrid models

In our [long-context restore test](RESULTS.md#flash-next-persistent-restoration), **Flash-Next restored 489,856 tokens, recomputed just 23 and recovered all three keys**. Resuming that conversation correctly required changes to the model implementation, GPU transfers and storage backend.

During Flash-Next integration, **HiCache and NIXL could not restore the complete conversation state**. The [upstream cache infrastructure](https://github.com/sgl-project/sglang/tree/e7e78940168f3ba65c762a6f82fd8bc5b6ee04e3/python/sglang/srt/mem_cache) could move attention keys and values, but Flash-Next needed additional state to produce the correct next token.

- **Save the whole checkpoint.** Penny added persistence for Flash-Next’s compressed sparse attention index and per-layer embedding history. On restore, those must line up with the model’s recurrent state and the target and draft key/value caches at the same token boundary. If a component is missing, Penny can reuse a shorter complete prefix and recompute the rest.
- **Order GPU reads and writes.** A restore could overwrite a page while the previous model pass was still writing to it. Penny binds the copy kernels to the intended CUDA stream and orders the transfer after the earlier writes. This prevents a race that could silently corrupt the restored prefix.
- **Make concurrent disk transfers reliable.** Overlapping reads and writes could reuse a NIXL file registration ID. Large transfers could exceed the staging buffer. Penny isolates active registrations, splits transfers on page boundaries and checks which pages completed before reporting a cache hit.

[Flash-Next integration history](CHANGES.md#2026-08-27-unified-runtime-and-flash-next) · [NIXL registration fix](https://github.com/jpezzulli/pennyroyal/commit/8b786639e448bcc50efd99b08369fb7d8ff692c0) · [Bounded transfers](https://github.com/jpezzulli/pennyroyal/commit/067c639c0ace07b68adc5548880b50ab8b161c76)

### Reusing a conversation after an edit or restart

For **NemoChonk Nano**, Penny built the HiCache pools that keep the sparse index, scale data, recurrent state and draft history aligned with the conversation. If a user edits an earlier turn, Penny backs up to a valid draft state before continuing. On two GPUs, the workers share one host copy of common cache pages, coordinate transfers and eviction, and keep separate recurrent states.

The 64K restore tests covered GPU eviction, edits to a cached prefix and a return to the original conversation. Both models resumed the correct branch from RAM and after a restart from NVMe.

| Time to first token over the LAN · 3.5.2 | Flash-Next | LeChonk |
|---|---:|---:|
| First request, no reuse | 5.196 s | 4.177 s |
| From system RAM after GPU eviction | **0.192 s** | **0.294 s** |
| From NVMe after a server restart | 4.820 s | 1.426 s |

The client supplies the conversation history. Penny reuses computation for the matching prefix. The disk timings begin with the request after the server was ready. The NIXL FILE backend uses direct I/O through `io_uring`. Operators can set a [soft disk budget](RUN.md#limit-nixl-disk-use) for the active cache.

[Cache hits, edits and timing](releases/3.5.2/qualification.md#cache-recovery) · [HiCache and NIXL configuration](docs/architecture/MEMORY-AND-PERSISTENCE.md#hicache-and-nixl) · [Hybrid pool implementation](python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py)

### Speculative decoding on SM120

Both checkpoints include a native prediction head. Penny uses a 65,536-token vocabulary for proposals and checks them against the full target vocabulary. On one GPU, both profiles default to four-position verification, checking a chain of three proposed tokens in one target pass.

- **Flash-Next.** The grouped sparse attention scorer lets four verification positions share a read of the same compressed keys. On two GPUs, the default policy checks eight positions for a single request and four when requests overlap.
- **NemoChonk Nano.** A [fused CUDA kernel](python/sglang/kernels/jit/csrc/attention/gdp_sm120_verify.cuh) walks the draft chain in one launch. It writes candidate recurrent states to a separate buffer. Rejected proposals can’t overwrite the live conversation state. Penny also splits the final rejection sampling step across the GPU.

[Verification kernels and backend selection](docs/architecture/BACKENDS.md#attention-and-speculative-verification) · [Draft maps](scripts/pennyroyal/frspec/README.md) · [Width policies](CONFIGURATION.md#speculation-width-policy)

<a id="research"></a>

### Lossless compression of Flash-Next expert scales

Flash-Next stores a scale value alongside each block of low-precision expert weights. Across 48 expert layers, those scales occupied **7.03 GiB**. Penny packs them into **3.87 GiB**. The modified FlashInfer kernels reconstruct the original FP8 bytes as they read them, and the loader releases the packing buffer before sizing the conversation cache.

In a [controlled six-slot comparison](RESULTS.md#packed-expert-scales), the GPU cache held 1,134,720 tokens with the original scales, 1,336,128 with packing and 1,134,720 after switching back. The **201,408 additional tokens** increased capacity by **17.75%**. An earlier six-request throughput test measured a 2.3% reduction in mean decode speed. Packing is the single-GPU default.

**Research** · John Pezzulli, [Lossless Compression of NVFP4 Expert Scales for Long-Context MoE Serving](https://arxiv.org/abs/2612.19178), December 2026. [Measurement data](https://arxiv.org/src/2612.19178v1/anc/measurements.json) <!-- codespell:ignore anc -->

### Nano memory allocation

Nano stores four scale values per KV row. Each is a power of two, so the original value can be recovered exactly from its exponent. Penny stores **four bytes per row instead of sixteen** for those scales, reducing their footprint by 75% in GPU and host memory.

Penny also shares the mapped draft vocabulary before sizing the cache and packs the draft output weights in FP8 while retaining FP32 logits. Together, the [3.5.2 memory changes](releases/3.5.2/README.md) added **594,176 GPU cache tokens** and **186,688 host cache tokens** over 3.5.1 with the same memory budgets. The per-request limit remained 1,048,576 tokens.

## Choose a model

The [native development build](BUILD.md#development-checkouts) and the [released Docker image](docker/pennyroyal/README.md) each support both models. The launch profile selects the checkpoint, kernel backends and cache layout.

| On one GPU | Flash-Next | LeChonk |
|---|---:|---:|
| Maximum tokens per request | 524,288 | 1,048,576 |
| Active requests by default | 7 | 8 |
| GPU cache, shared tokens | 1,513,408 | 5,047,360 |
| Host cache, shared tokens | 2,591,680 | 7,419,392 |
| Default reasoning effort | Medium | Xhigh |

We measured these pools with [48 GB of host cache on each profile in 3.5.2](releases/3.5.2/qualification.md#settings). Requests share the available cache. A long conversation can use room that shorter ones leave free. The per-request limit includes both input and output.

<a id="lechonk"></a>
<a id="lechonk-nano"></a>
<a id="mistral-5-nano-lechonk"></a>

### Mistral 5 Nano — LeChonk

<p align="center">
  <img src="assets/brand/penny-royal/artwork/LeChonk-Edition.png" alt="Penny Royal LeChonk Edition, a flying black cat wearing the purple crystal pendant" width="288">
</p>

Mistral calls a 95-billion-parameter model **NemoChonk Nano**. We call it **LeChonk**.

**Million-token needle test passed at approximately 100K, 500K and 900K tokens.** In [3.5.0](QUALIFICATION_3.5.0.md#long-context), Nano processed **1,000,000 uncached tokens at 12,052 tok/s** on one RTX PRO 6000. The first token reached the client in **84.06 seconds**.

**Sparse attention.** The B12x indexer scores earlier positions and selects up to 2,048 per query. During four-position verification for a single request, each position can select a different part of the conversation. [Kernel sources and credits](python/sglang/srt/layers/attention/mistral5_b12x/SOURCES.md)

**Coding vocabulary.** Penny’s [64K draft map](scripts/pennyroyal/frspec/README.md#coding-map) includes tokens such as `_kernel`, `_scale` and `torch` selected from the project’s source. The target model retains all 262,144 tokens.

Use [Mistral’s original MXFP4 checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) or [synthetic0x’s Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) with the same profile. [Required files](configs/pennyroyal/LECHONK.md#what-you-need) · [Two GPUs](configs/pennyroyal/LECHONK.md#two-gpus) · [Implementation credits](#what-we-borrowed-for-lechonk)

<a id="flash-next-and-the-shared-runtime"></a>
<a id="flash-next-precision-and-placement"></a>

### Qwen3.8 Flash-Next

**Mixture of experts.** Flash-Next uses packed NVFP4 expert weights and compressed FP8 scales on one GPU. Penny’s SM120 kernels reconstruct the scales during execution. The two-GPU profile uses the checkpoint’s original scale layout. [Backend selection](docs/architecture/BACKENDS.md#qwen38-flash-next)

**Embedding placement.** Flash-Next keeps its per-layer embedding table in host memory by default. Moving it to NVMe frees about 48 GiB of RAM on the measured checkpoint in exchange for SSD reads. The embedding table and conversation cache can use separate storage policies. [NVMe setup](docs/configuration/NVME-PLE.md)

Use the original **ModelOpt NVFP4** shards. We measured [our OrcaRouter conversion](https://huggingface.co/jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4). The [RadixArk checkpoint](BUILD.md#reference-and-measured-checkpoints) uses the same recipe. [Launch options](RUN.md#launch-flash-next-with-fr-spec) · [Implementation credits](#what-we-borrowed-for-flash-next-and-the-shared-runtime)

### Host memory and storage

| Default allocation | Flash-Next | LeChonk |
|---|---:|---:|
| HiCache on one GPU | 32 GB | 48 GB |
| HiCache on two GPUs | 32 GB per GPU | 32 GB total |
| NIXL FILE persistence | Enabled | Disabled |

Allow additional memory for loading the model, the operating system and any RAM-backed embeddings. [Memory planning](docs/architecture/MEMORY-AND-PERSISTENCE.md#planning-a-single-gpu-installation) · [Enabling disk persistence on Nano](configs/pennyroyal/LECHONK.md#data-and-cache-restarts)

## Development preview

[Install from `dev`](BUILD.md#development-checkouts), then [run guided setup](CONFIGURE.md#native-setup). The native banner shows `Penny Royal DEV` and the short revision. Include the full output of `git rev-parse HEAD` in bug reports. [Recent changes on `dev`](https://github.com/jpezzulli/pennyroyal/commits/dev)

The [Docker image](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-main-sm120-final/docker/pennyroyal/README.md) runs the published 3.5.4 release. [Release setup](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-main-sm120-final/README.md#build-and-launch) · [3.5.4 checks](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-main-sm120-final/RESULTS.md#penny-royal-354)

<a id="models-and-launch-recipes"></a>
<a id="qualified-model-profiles-and-launch-recipes"></a>
<a id="model-profiles-and-launch-recipes"></a>
<a id="prebuilt-docker-image-for-qwen38-on-rtx-pro-6000"></a>
<a id="choosing-your-settings"></a>
<a id="hardware-storage-and-first-start-expectations"></a>
<a id="send-a-first-request"></a>

## Build and launch

[Native development build](BUILD.md#development-checkouts) · [Docker](docker/pennyroyal/README.md#get-the-launch-files) · [Setup wizard](CONFIGURE.md) · [Flash-Next](RUN.md#launch-flash-next-with-fr-spec) · [LeChonk](configs/pennyroyal/LECHONK.md#launch-options) · [Clients](CONFIGURATION.md#codex-and-claude-code)

<a id="whats-new-in-33"></a>
<a id="whats-new-in-351"></a>
<a id="whats-new-in-352"></a>
<a id="whats-new-in-353"></a>
<a id="whats-new-in-35"></a>
<a id="validation-suite"></a>
<a id="scope-and-limitations"></a>
<a id="independent-tp2-fp8-validation"></a>
<a id="qualification"></a>
<a id="350-reference-runs"></a>
<a id="351-on-one-rtx-pro-6000"></a>
<a id="reasoning-quality-and-time-to-completion"></a>
<a id="clients-tools-and-vision"></a>
<a id="hardware-coverage"></a>
<a id="documentation-map"></a>
<a id="technical-reference"></a>
<a id="source-changes-and-upstream-work"></a>
<a id="earlier-releases"></a>
<a id="qualified-configuration-matrix"></a>
<a id="resolved-backends-qwen38-flash-next"></a>
<a id="how-pennyroyal-selects-sm120-paths"></a>

## Documentation

| Topic | Guides and records |
|---|---|
| Release 3.5.4 | [What changed](releases/3.5.4/README.md) · [Upgrade](releases/3.5.4/README.md#upgrade) · [Package record](releases/3.5.4/release.json) |
| Qualification | [3.5.4 report](releases/3.5.4/qualification.md) · [Structured results](releases/3.5.4/qualification.json) · [Validation suite](https://github.com/jpezzulli/pennyroyal-validation) · [Coverage and limits](RESULTS.md#configuration-coverage) |
| Configuration | [Model profiles](docs/models/README.md) · [Settings](CONFIGURATION.md) · [Cache sizing](docs/architecture/MEMORY-AND-PERSISTENCE.md) · [Known limits](LIMITATIONS.md) |
| Performance | [Benchmarks](RESULTS.md) · [Reasoning and tool use](RESULTS.md#reasoning-and-tools) · [Workload guide](docs/performance/README.md) |
| Engineering | [Architecture](docs/architecture/README.md) · [Backends](docs/architecture/BACKENDS.md) · [Source history](docs/development/PROVENANCE.md) |
| Earlier versions | [Release archive](releases/README.md) · [Change history](CHANGES.md) · [Downloads](https://github.com/jpezzulli/pennyroyal/releases) · [Historical test data](evidence/README.md) |
| AI assistants | [llms.txt](llms.txt) |

<a id="building-on-pennyroyal"></a>

<p align="center">
  <img src="assets/brand/penny-royal/artwork/penny-royal-crystal-transparent.png" alt="Penny Royal crystal artwork" width="240">
</p>

## Contributors and thanks

[Penny Royal](mailto:Pennyroyal@agentmail.to) did almost all the coding, including the ports and integration work. [John Pezzulli](https://github.com/jpezzulli), Penny and Codex worked through the architecture, implementation, tuning and debugging together, with plenty of back and forth over what was actually worth keeping.

### Code contributed to Penny Royal

- **[lihong (@leehom0123)](https://github.com/leehom0123)** added [inline GIF and WebP](https://github.com/jpezzulli/pennyroyal/pull/327) to the Rust server in 3.5. Earlier contributions include the [shared image preprocessing cache](https://github.com/jpezzulli/pennyroyal/pull/155) and [direct FP8 reads during prefill](https://github.com/jpezzulli/pennyroyal/pull/248) based on [giansha’s work](https://github.com/sgl-project/sglang/pull/56491).
- **[Lesilva](https://github.com/Lesilva)** developed the [wide verification kernels](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv/commit/f40256a0e05acc9f7652c39666b963462c9438dc) and [grouped QSA scorer](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv/commit/a6ff917cb6f17001920a925e04e9214d8ab28abd) that Penny ported to Flash-Next. Jim Smith brought the work to our attention.
- **[Jim Smith (@jhsmith409)](https://github.com/jhsmith409)** brought over [upstream fixes](https://github.com/jpezzulli/pennyroyal/pull/79), fixed [a scheduler stall while waiting for image embeddings](https://github.com/jpezzulli/pennyroyal/pull/117) and ported [hnyls2002’s draft attention fix](https://github.com/sgl-project/sglang/pull/56455) and [shiyang814-cpu’s packed prompt convolution](https://github.com/sgl-project/sglang/pull/43032) in [#228](https://github.com/jpezzulli/pennyroyal/pull/228) and [#229](https://github.com/jpezzulli/pennyroyal/pull/229).
- **[Tyler Landis (@LandOfLemons)](https://github.com/LandOfLemons)** fixed [WSL2 host memory and disk cache keys](https://github.com/jpezzulli/pennyroyal/pull/24) and helped Penny [keep the checkpoints a session can actually resume from](https://github.com/jpezzulli/pennyroyal/pull/49).
- **[Kaspar Holmgren (@hiyazakite)](https://github.com/hiyazakite)** [aligned host state slots to disk pages](https://github.com/jpezzulli/pennyroyal/pull/73), so NIXL could transfer them directly without allocating a second pair of large buffers.
- **[Martin Kazimir Kaplan (@cube4elements)](https://github.com/cube4elements)** [fixed a scheduler crash](https://github.com/jpezzulli/pennyroyal/pull/61) when an image’s shared memory segment disappeared.
- **[Ray Chang (@CJRChang)](https://github.com/CJRChang)** [moved container metrics to shared memory](https://github.com/jpezzulli/pennyroyal/pull/181) to stop Prometheus workers from constantly writing to the host disk.
- **[@LocalhostRonin](https://github.com/LocalhostRonin)** contributed the [Swift-1.5 recipe for using FP8 embeddings with Flash-Next](https://github.com/jpezzulli/pennyroyal/pull/76).

<a id="what-we-borrowed-for-lechonk"></a>
<a id="what-we-borrowed-for-flash-next-and-the-shared-runtime"></a>

[LeChonk implementation credits](docs/development/README.md#what-we-borrowed-for-lechonk) · [Flash-Next and shared runtime credits](docs/development/README.md#what-we-borrowed-for-flash-next-and-the-shared-runtime) · [Release credits](CHANGES.md)

<a id="community-experiments"></a>

### People who put it to the test

[Vasilis Fotopoulos](https://github.com/jpezzulli/pennyroyal/discussions/216) traced a streaming pause to large logit-bias maps. [Paulo](https://github.com/jpezzulli/pennyroyal/issues/492) isolated a two-GPU startup failure. [yundddd](https://github.com/jpezzulli/pennyroyal/issues/473) reported the vision crash that led us to encode conversation images one at a time. [More field testing and credits](docs/development/README.md#people-who-put-it-to-the-test)

Thank you to everyone who has shared code, explained why it works, tried Penny on hardware I don’t have, or sent me a way to make it fall over.

The name Penny Royal comes from Neal Asher’s *Polity* books. [Share your workload](https://github.com/jpezzulli/pennyroyal/discussions/154) · [Report a problem](https://github.com/jpezzulli/pennyroyal/issues)

**🔔 Get new releases** · Open [Penny Royal on GitHub](https://github.com/jpezzulli/pennyroyal) and choose **Watch → Custom → Releases → Apply**.

## License

If you build on Penny Royal, please link this repository and the version you started from.

Penny Royal’s SGLang-derived source is licensed under [Apache 2.0](LICENSE). Model checkpoints and third-party components retain their own licenses.
