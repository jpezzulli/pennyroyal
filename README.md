<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/penny-royal/logos/logo-horizontal-dark.svg">
    <img src="assets/brand/penny-royal/logos/logo-horizontal-light.svg" alt="Penny Royal" width="480">
  </picture>
</p>

<a id="sglang-for-qwen38-on-one-nvidia-rtx-pro-6000-blackwell-sm120"></a>

# Penny Royal — Qwen3.8 Flash-Next on RTX PRO 6000

Run long conversations, coding agents, and tool-heavy workflows on one NVIDIA RTX PRO 6000 Blackwell. Penny Royal runs Qwen3.8 Flash-Next ModelOpt NVFP4 with its native NEXTN prediction head and FR-Spec. Each request can use up to **524,288 tokens** of context. HiCache and NIXL let a conversation pick up from cached history, even after a server restart.

[Build and launch](#build-and-launch) · [Performance](#performance) · [Qualification](#qualification) · [Backends](BACKENDS.md) · [Documentation](#documentation)

**We don’t recommend using 3.3.0.** [Penny Royal 3.3.1](RELEASE_NOTES_3.3.1.md) fixes failed Codex conversations, Claude Code tool results and images, and Chat Completions settings that 3.3.0 ignored. We tested with Codex, Claude Code, Open WebUI and Pi. To upgrade from 3.3.0, [rebuild the Rust HTTP server](BUILD.md#update-an-existing-install) or [update the container](docker/pennyroyal/README.md#start-and-verify).

## Development preview

[Latest source on `dev`](https://github.com/jpezzulli/pennyroyal/tree/dev) · [Native installation](https://github.com/jpezzulli/pennyroyal/blob/dev/BUILD.md#development-checkouts) · [Changes since 3.3.1](https://github.com/jpezzulli/pennyroyal/compare/pennyroyal-v3.3.1...dev)

The preview is **native only**. It has no container image and hasn’t completed full release qualification. At startup, look for `Penny Royal DEV` and the short commit ID. When reporting a bug, include the full output of `git rev-parse HEAD` from your checkout.

## What's new in 3.3

- **Rust serving and cache management.** Chat Completions, Responses and Anthropic Messages now run through an embedded Rust server. When an agent sends its history back after a tool call, Penny can reuse token IDs and cached model state.
- **13.3% more GPU cache.** Penny shares the draft vocabulary before sizing the cache and reuses temporary buffers across expert layers. Our 96 GB card held **1,513,408 tokens**, up **177,472** from 3.2.2. We kept the packed expert scales and [recovered the decode speed we gave up in 3.2.1](RELEASE_NOTES_3.3.md#packed-expert-scales-and-decode-speed) at both one and six requests.
- **Seven active requests on one GPU.** Flash-Next with FR-Spec now verifies four tokens at a time at every batch size. New Blackwell kernels handle expert projections, sampling and draft acceptance. Attention can read selected FP8 cache entries directly during long-prefix prefill and verification.
- **Monitoring.** Rust reads Prometheus metrics without competing for the Python interpreter lock. The native journal highlights throughput and cache usage. You can also enable the [Grafana Live dashboard](configs/pennyroyal/GRAFANA-LIVE.md).

**3.3 is probably the last feature release for Qwen3.8 Flash-Next.** We’re down to [shaving a few microseconds off individual kernels](RELEASE_NOTES_3.3.md#where-flash-next-goes-from-here). I’ll keep maintaining Flash-Next and fixing bugs while we evaluate **NanoChonk 95B**.

[3.3.1 update instructions](RELEASE_NOTES_3.3.1.md#update) · [3.3 release notes](RELEASE_NOTES_3.3.md) · [3.2.2 notes](releases/RELEASE_NOTES_3.2.2.md) · [All releases](https://github.com/jpezzulli/pennyroyal/releases)

<a id="performance-and-qualification"></a>
<a id="performance-and-testing"></a>

## Performance

We measured 3.3.1 on December 19 using one RTX PRO 6000, Flash-Next with FR-Spec, packed expert scales, FP8 KV, fixed W4 and xhigh reasoning. The native server used seven request slots, 36 device Mamba slots and 48 GB HiCache.

| Active requests | Native mean tok/s | Sampled peak tok/s | Complete decode intervals |
|---|---:|---:|---:|
| One | 224.64 | 343.29 | 210 |
| Four, aggregate | 564.41 | 799.19 | 179 |
| Six, aggregate | 691.83 | 820.95 | 135 |
| Seven, aggregate | 750.20 | 1,051.54 | 152 |

All 18 requests finished normally. The means weight each complete interval by its duration. Concurrent rates count only intervals with every request generating. [3.3.1 measurements](RESULTS.md#penny-royal-331) · [3.3.0 results](RESULTS.md#penny-royal-33)

For real application workloads, our [December 3 runs on 3.2.0](RESULTS.md#decode-rates-native-nextn-mtp-tp1) averaged **264.99 tok/s** over 25 Pi coding turns and **231.78 tok/s** while Open WebUI built a ten-slide presentation. Those rates include reasoning and exclude prefill and time spent running tools.

<a id="validation-suite"></a>
<a id="scope-and-limitations"></a>
<a id="independent-tp2-fp8-validation"></a>

## Qualification

On 3.3.1 we sent **493,837 tokens and four images** in a single request. Penny recovered all three keys and all four slide titles in order. The two cold runs took 36.13 and 37.26 seconds to first token. Replaying the request reused 493,824 tokens and took 5.15 seconds to first token. [Client and image tests](RESULTS.md#penny-royal-331)

On 3.3.0, three long conversations with five images totaled **1.43 million input tokens**. Penny recovered all nine keys and five slide titles on both passes. The second pass reused 1,433,792 tokens from GPU memory.

The full 3.3 suite also covered reasoning, tools, vision, agent workflows and cache recovery from RAM and NVMe. [Results and exceptions by revision](RESULTS.md#qualification-by-revision) · [Earlier two-GPU field reports](COMMUNITY-RESULTS.md#flash-next-on-two-gpus)

<a id="models-and-launch-recipes"></a>
<a id="qualified-model-profiles-and-launch-recipes"></a>
<a id="model-profiles-and-launch-recipes"></a>
<a id="prebuilt-docker-image-for-qwen38-on-rtx-pro-6000"></a>
<a id="choosing-your-settings"></a>
<a id="hardware-storage-and-first-start-expectations"></a>

## Build and launch

| Installation | Start here |
|---|---|
| Prebuilt container | [Download the launch files and run the tested image](docker/pennyroyal/README.md). Your configuration, weights, and caches live on the host. |
| Native | [Build the runtime and get the weights](BUILD.md), then [launch Flash-Next with FR-Spec](RUN.md#launch-flash-next-with-fr-spec). |
| Guided setup | [Run the configurator](CONFIGURE.md) for native or Docker. Choose Flash-Next or LeChonk, then enter the checkpoint path. Mistral’s Nano and Heretic use the same LeChonk settings. |

Penny Royal 3.3 supports **Qwen3.8 Flash-Next checkpoints in NVIDIA’s ModelOpt NVFP4 format** and uses the model’s native NEXTN prediction head. Support covers checkpoint files as distributed, with their original shard layout. User-repacked checkpoints are unsupported. The only launch profile is `next`. FR-Spec narrows the draft head to 65,536 tokens. The model still verifies proposals against its full vocabulary. The qualification used [our OrcaRouter ModelOpt NVFP4 conversion](https://huggingface.co/jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4). The native recipe also documents the [RadixArk checkpoint](BUILD.md#reference-and-measured-checkpoints).

On one or two GPUs, strict thinking filters tool-call markers while the model reasons. Send images [inline or by URL](CONFIGURATION.md#image-urls). Rust uses the CPU by default. The native development preview adds [video input in chat](CONFIGURATION.md#video-input) and [GPU selection for media preprocessing](CONFIGURATION.md#image-preprocessing-device). The [image preprocessing cache](CONFIGURATION.md#shared-image-preprocessing-cache) defaults off.

On one GPU, the default FR-Spec setup uses medium reasoning, seven request slots, 36 Mamba state slots and fixed W4. Penny sizes the shared GPU KV pool automatically. Explicit settings carry over. To use the new defaults, clear any saved overrides for `MAX_RUNNING_REQUESTS`, `MAX_MAMBA_CACHE_SIZE` and `PENNY_MTP_POLICY`. [Measured capacity and settings](RESULTS.md#penny-royal-33)

<a id="hicache-and-nixl"></a>

<a id="hicachenixl-persistence"></a>
<a id="memory-recovery-and-automatic-kv-sizing"></a>

## Conversation cache and host memory

Every tool call adds another turn. When a client sends the next turn, Penny can reuse the matching prefix and process only the new material. Flash-Next needs its recurrent state and sparse-attention index alongside the attention KV cache. Penny saves and restores those together.

| Tier | What it does |
|---|---|
| GPU | Keeps active conversations ready for the next turn. |
| System RAM (HiCache) | Holds reusable state after it leaves GPU memory. The default budget is 32 GB. |
| NVMe (NIXL FILE) | Persists reusable state across restarts with matching cache settings. Disk caching is on by default. |

By default, the PLE embedding table uses about **48 GiB** of system RAM. Leave room for model loading and the operating system. If you prefer to keep PLE on NVMe, you can do that independently of your conversation cache settings. The [startup caches](CONFIGURATION.md#startup-caching) work with either choice. [Memory and persistence](MEMORY-AND-PERSISTENCE.md#hicache-and-nixl) · [NVMe PLE setup](NVME-PLE.md)

Running Penny on your hardware? Your context length, concurrency, and biggest bottleneck help guide the next optimization. [Share your workload](https://github.com/jpezzulli/pennyroyal/discussions/154) · [Community results](COMMUNITY-RESULTS.md)

<a id="why-this-runtime-exists"></a>
<a id="building-on-pennyroyal"></a>

## Built for the way we use it

Penny Royal started on my home server (two Intel Xeon Platinum 8358 processors
and 224 GiB of DDR4-3200 RAM). I wanted long conversations
and useful coding agents on the hardware I already owned. The tuning follows
that workload. I want to keep several requests moving, make tool calls usable, and avoid
reprocessing a long conversation when its state can be restored.

The name comes from Penny Royal in Neal Asher's Polity books.

Thanks to **[aiueo52](https://github.com/aiueo52)** for the Flash-Next optimization
work and discussion, **[LandOfLemons](https://github.com/LandOfLemons)** for the
session-cache and WSL2 contributions, **[cube4elements](https://github.com/cube4elements)**
for the image-request crash fix, and **[untcoder2](https://github.com/untcoder2)**,
**[StockSpecialist1707](https://www.reddit.com/user/StockSpecialist1707/)**, and
**[palves](https://github.com/palves)** for field testing and setup feedback.
For 3.1, **[Jim Smith (@jhsmith409)](https://github.com/jhsmith409)** and
**[@LocalhostRonin](https://github.com/LocalhostRonin)** contributed directly.
For 3.2, **Ray Chang ([@CJRChang](https://github.com/CJRChang))** added shared-memory container metrics in [PR #181](https://github.com/jpezzulli/pennyroyal/pull/181). Jim Smith introduced us to **[Lesilva’s Flash-Next work](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv)**, which Penny used for wider verification and grouped sparse-attention scoring. **[aiueo52](https://github.com/aiueo52)** contributed native NEXTN `min_p` sampling. [Source credits](PROVENANCE.md)

For 3.3, **[lihong (@leehom0123)](https://github.com/leehom0123)** contributed [direct FP8 reads for prefill](https://github.com/jpezzulli/pennyroyal/pull/248) and the [experimental NVFP4 cache](#community-experiments). We adapted the [Rust cache tree](https://github.com/sgl-project/sglang/pull/32710) that **Jialin Ouyang** and other contributors developed for SGLang.

**[Vasilis Fotopoulos](https://github.com/jpezzulli/pennyroyal/discussions/216)** traced a pause in active streams to large `logit_bias` requests. His report led to [batched updates](https://github.com/jpezzulli/pennyroyal/pull/254).

[Penny Royal](mailto:Pennyroyal@agentmail.to) did almost all the coding across
these releases, including the ports and integration work. [John Pezzulli](https://github.com/jpezzulli),
Penny and Codex worked through the architecture, implementation, tuning,
verification-backend choice and debugging together, with plenty of back and forth
over what was actually worth keeping.

<a id="documentation-map"></a>
<a id="technical-reference"></a>
<a id="source-changes-and-upstream-work"></a>
<a id="earlier-releases"></a>
<a id="qualified-configuration-matrix"></a>
<a id="resolved-backends-qwen38-flash-next"></a>
<a id="how-pennyroyal-selects-sm120-paths"></a>
<a id="flash-next-precision-and-placement"></a>

## Documentation

| I want to… | Read |
|---|---|
| Install or upgrade | [Native build](BUILD.md) · [Container](docker/pennyroyal/README.md) |
| Choose launch, cache, GPU, and context settings | [Run guide](RUN.md) · [Configuration reference](CONFIGURATION.md) |
| Understand conversation caching | [HiCache and NIXL](#hicache-and-nixl) · [Memory and persistence](MEMORY-AND-PERSISTENCE.md#hicache-and-nixl) |
| Try guided setup | [Beta configurator](CONFIGURE.md) |
| Watch a running server in Grafana | [Optional Grafana Live push](configs/pennyroyal/GRAFANA-LIVE.md) |
| Understand the FP8 and SSD options | [Online FP8](FP8.md) · [NVMe PLE](NVME-PLE.md) |
| See measurements | [Results and history](RESULTS.md) · [Community reports](COMMUNITY-RESULTS.md) |
| Read the implementation details | [Backends](BACKENDS.md) · [Memory and persistence](MEMORY-AND-PERSISTENCE.md) |
| Check changes and source lineage | [3.3.1 notes](RELEASE_NOTES_3.3.1.md) · [Release record](release-3.3.1.json) · [History](CHANGES.md) · [Provenance](PROVENANCE.md) |
| Check known issues | [Limitations](LIMITATIONS.md) · [Open issues](https://github.com/jpezzulli/pennyroyal/issues) |
| Use an AI assistant for setup | [llms.txt](llms.txt) |

Our [validation suite](https://github.com/jpezzulli/pennyroyal-validation)
contains the reasoning, tool, image, context, and performance tests.

To hear about new releases, choose **Watch → Custom → Releases** on GitHub.
If you build on Penny Royal, please link this repository and the version you
started from. Feedback, contributions, and real workload reports are welcome.

<p align="center">
  <img src="assets/brand/penny-royal/artwork/penny-royal-crystal-transparent.png" alt="Penny Royal crystal artwork" width="240">
</p>

## Community experiments

[@leehom0123](https://github.com/leehom0123) contributed an
[experimental NVFP4 KV cache](docs/qsa-nvfp4-kv.md). FP8 remains the default.
The opt-in is outside our supported configurations and can reduce output quality
or decode speed.

## Research

John Pezzulli, [Lossless Compression of NVFP4 Expert Scales for Long-Context MoE Serving](https://arxiv.org/abs/2612.19178), arXiv:2612.19178 [cs.AR], December 2026.

The paper explains how FlashInfer reads packed FP8 scales directly and how that changes [KV cache capacity and decode speed](RESULTS.md#packed-expert-scales).

## License

The SGLang-derived source is Apache-2.0. Model checkpoints and third-party
components retain their own licenses.
