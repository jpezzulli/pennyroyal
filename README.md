<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/penny-royal/logos/logo-horizontal-dark.svg">
    <img src="assets/brand/penny-royal/logos/logo-horizontal-light.svg" alt="Penny Royal" width="480">
  </picture>
</p>

<a id="sglang-for-qwen38-on-one-nvidia-rtx-pro-6000-blackwell-sm120"></a>

# Penny Royal 3.5.0 on RTX PRO 6000 Blackwell

Run long conversations, coding agents and multimodal tools on one 96 GB GPU.
**Qwen3.8 Flash-Next** is the default. Its 524,288-token context, native NEXTN
head and FR-Spec work with the original ModelOpt NVFP4 checkpoint shards.

**[LeChonk Nano](configs/pennyroyal/LECHONK.md)** runs the official NemoChonk Nano 95B A7B Preview
checkpoint natively on one GPU. In one uncached million-token prompt it
recovered all three keys. The first token reached the client in **85.30 seconds**.
[Measurement and limits](RESULTS.md#one-million-tokens-on-nano)

[Build and launch](#build-and-launch) · [Performance](#performance) · [Qualification](#qualification) · [Backends](BACKENDS.md) · [Documentation](#documentation)

**Upgrading from 3.3.x?** [Rebuild both Rust modules](BUILD.md#update-an-existing-install)
and update the tokenizer dependency, or use [matching Docker launch files](docker/pennyroyal/README.md#start-and-verify).
Keep your saved model paths and settings. [Release notes](RELEASE_NOTES_3.5.0.md)

## Development preview

[Latest source on `dev`](https://github.com/jpezzulli/pennyroyal/tree/dev) · [Native installation](https://github.com/jpezzulli/pennyroyal/blob/dev/BUILD.md#development-checkouts) · [Changes since 3.5.0](https://github.com/jpezzulli/pennyroyal/compare/pennyroyal-v3.5.0...dev)

The preview is **native only**. It has no container image and hasn’t completed full release qualification. At startup, look for `Penny Royal DEV` and the short commit ID. When reporting a bug, include the full output of `git rev-parse HEAD` from your checkout.

## What's new in 3.5

- **Editable launch commands.** Each native recipe exposes its `sglang serve` settings together. Keep KV sizing automatic or set a cap. The request limit and Mamba state slots are independent.
- **Conversation recovery.** When NIXL FILE restores a complete prefix, the cleaner refreshes its age in the background. This helps frequently reused prompts survive disk pressure. [How it works](MEMORY-AND-PERSISTENCE.md#disk-cleanup)
- **Media and tools.** Send inline GIF and WebP images, or sample a video through [Chat Completions](CONFIGURATION.md#video-input) on a video-enabled build. Codex page context stays in order alongside tool results. [Client settings](CONFIGURATION.md#codex-and-claude-code)

<a id="performance-and-qualification"></a>
<a id="performance-and-testing"></a>

## Performance

One RTX PRO 6000 Blackwell, native serving on December 24, 2026. Each cell
shows **mean / sampled peak** generation tokens per second. Concurrent rates
combine all requests while every slot in the measured batch was generating.

| Active requests | Flash-Next | LeChonk Nano |
|---|---:|---:|
| 1 | 208.46 / 323.44 | 181.27 / 264.08 |
| 4 | 548.77 / 681.96 | 502.47 / 626.71 |
| 6 | 678.97 / 1,077.52 | 647.76 / 786.81 |
| 7 | 758.43 / 934.07 | — |
| 8 | — | 735.39 / 877.46 |

Both runs used xhigh reasoning and 48 GB of HiCache. Nano used an optional
64K draft map and disk caching. Tokenizers differ, so rates alone cannot
tell you which model finishes a task sooner. [Settings, sample counts and first-token times](RESULTS.md#penny-royal-350)

For real application workloads, our [December 3 runs on 3.2.0](RESULTS.md#decode-rates-native-nextn-mtp-tp1) averaged **264.99 tok/s** over 25 Pi coding turns and **231.78 tok/s** while Open WebUI built a ten-slide presentation. Those rates include reasoning and exclude prefill and time spent running tools.

<a id="validation-suite"></a>
<a id="scope-and-limitations"></a>
<a id="independent-tp2-fp8-validation"></a>

## Qualification

We ran Codex, Claude Code, Pi and Open WebUI with both models. After a
restart, each model recovered over 63,000 tokens from disk, answered a
question about an edited passage and still recalled the original.
Both scored 25/30 on the automatic tool checks. Both identified images
returned by Claude Code Read and replayed image history in Codex. [Test results](RESULTS.md#penny-royal-350) · [Limits](LIMITATIONS.md) · [Earlier two-GPU reports](COMMUNITY-RESULTS.md#flash-next-on-two-gpus)

<a id="models-and-launch-recipes"></a>
<a id="qualified-model-profiles-and-launch-recipes"></a>
<a id="model-profiles-and-launch-recipes"></a>
<a id="prebuilt-docker-image-for-qwen38-on-rtx-pro-6000"></a>
<a id="choosing-your-settings"></a>
<a id="hardware-storage-and-first-start-expectations"></a>

## Build and launch

| Installation | Start here |
|---|---|
| Prebuilt container | [Download the Flash-Next launch files](docker/pennyroyal/README.md). Your configuration, weights, and caches live on the host. |
| Native | [Build the runtime and get the weights](BUILD.md), then [launch Flash-Next with FR-Spec](RUN.md#launch-flash-next-with-fr-spec). |
| Native Nano | [Use the LeChonk recipe](configs/pennyroyal/LECHONK.md) with the official four-shard checkpoint. |
| Guided setup | [Use the beta configurator](CONFIGURE.md) for native or container Flash-Next. |

Penny Royal 3.5.0 supports **Qwen3.8 Flash-Next checkpoints in NVIDIA’s ModelOpt NVFP4 format** and uses the model’s native NEXTN prediction head. Support covers checkpoint files as distributed, with their original shard layout. User-repacked checkpoints are unsupported. The Flash-Next profile is `next`. FR-Spec narrows the draft head to 65,536 tokens. The model still verifies proposals against its full vocabulary. The qualification used [our OrcaRouter ModelOpt NVFP4 conversion](https://huggingface.co/jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4). The native recipe also documents the [RadixArk checkpoint](BUILD.md#reference-and-measured-checkpoints).

On one or two GPUs, strict thinking filters tool-call markers while the model reasons. Send images [inline or by URL](CONFIGURATION.md#image-urls). Rust uses the CPU by default. See [video input in chat](CONFIGURATION.md#video-input) and [GPU selection for media preprocessing](CONFIGURATION.md#image-preprocessing-device). The [image preprocessing cache](CONFIGURATION.md#shared-image-preprocessing-cache) defaults off.

On one GPU, the default FR-Spec setup uses medium reasoning, seven request slots, 36 Mamba state slots and fixed W4. Penny sizes the shared GPU KV pool automatically. Explicit settings carry over. To use the new defaults, clear any saved overrides for `MAX_RUNNING_REQUESTS`, `MAX_MAMBA_CACHE_SIZE` and `PENNY_MTP_POLICY`. [Measured settings](RESULTS.md#penny-royal-350)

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

For 3.5, **[lihong (@leehom0123)](https://github.com/leehom0123)** contributed [inline GIF and WebP support](https://github.com/jpezzulli/pennyroyal/pull/327). See the [LeChonk credits](configs/pennyroyal/LECHONK.md#credits) for the model and kernel work behind Nano.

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
| Check changes and source lineage | [3.5.0 notes](RELEASE_NOTES_3.5.0.md) · [Release record](release-3.5.0.json) · [History](CHANGES.md) · [Provenance](PROVENANCE.md) |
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
