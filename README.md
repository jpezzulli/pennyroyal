<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/penny-royal/logos/logo-horizontal-dark.svg">
    <img src="assets/brand/penny-royal/logos/logo-horizontal-light.svg" alt="Penny Royal" width="480">
  </picture>
</p>

<a id="sglang-for-qwen38-on-one-nvidia-rtx-pro-6000-blackwell-sm120"></a>

# Penny Royal — Qwen3.8 Flash-Next and Mistral 5 Nano (LeChonk) on RTX PRO 6000

Penny Royal is an SGLang-derived inference engine for long conversations, coding agents and tool use on one or two NVIDIA RTX PRO 6000 Blackwell GPUs. **Qwen3.8 Flash-Next** supports up to **524,288 tokens** per request and **Mistral 5 Nano** up to **1,048,576**. Both use their own NEXTN prediction heads, support vision and tools, and can reuse cached history across restarts with [disk caching](#conversation-cache-and-host-memory) enabled.

[Build and launch](#build-and-launch) · [Performance](#performance) · [Qualification](#qualification) · [Backends](BACKENDS.md) · [Documentation](#documentation) · [Contributors and thanks](#contributors-and-thanks)

## Choose a model

The same [native install](BUILD.md#fresh-install) or [Penny Royal image](docker/pennyroyal/README.md) runs either model. Pick one at startup. Both answer to `pennyroyal` by default. To switch models, restart the server with the other profile and checkpoint.

| Checkpoint | [Guided setup](CONFIGURE.md) | Manual launch |
|---|---|---|
| [Qwen3.8 Flash-Next](BUILD.md#reference-and-measured-checkpoints) · ModelOpt NVFP4 | `./configure-penny --profile next` | [Native](RUN.md#launch-flash-next-with-fr-spec) · [Docker](docker/pennyroyal/README.md#flash-next) |
| [Mistral 5 Nano (LeChonk)](configs/pennyroyal/LECHONK.md#what-you-need) · MXFP4, including Heretic | `./configure-penny --profile lechonk` | [Native](configs/pennyroyal/LECHONK.md#launch-options) · [Docker](docker/pennyroyal/README.md#lechonk-nano) |

For [Docker](CONFIGURE.md#container-setup), add `--container` to either setup command. The 3.5.3 wizard handles both profiles. [Upgrading a saved setup](CONFIGURE.md#upgrading-from-352)

**[LeChonk](#lechonk).** We run Mistral’s [NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), [Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) and other Mistral 5 Nano checkpoints with the same MXFP4 layout.

**LeChonk 3.5.2 averaged 245.88 tokens/s with one 98K coding request at a time and 1,261 tokens/s across 16 concurrent requests** on one 96 GB RTX PRO 6000. At C16, the median was **79 tokens/s per stream**. [Coding results](RESULTS.md#coding-at-98k)

**These optimizations ship on by default.** Select LeChonk and point Penny at your checkpoint. The native and Docker launchers use the bundled 64K coding map, fixed W4 and rejection sampling. The draft uses FP8 weights for its output projection and shares the vocabulary before Penny sizes the cache.

**5,047,360 GPU KV tokens shared across eight slots.** That’s 594,176 more than 3.5.1 on the same card. A single request can still use up to 1,048,576 tokens including the answer. [GPU and host memory](QUALIFICATION_3.5.2.md#settings)

In 3.5.0 we sent **1,000,000 uncached tokens in a single request**. Nano found all three keys we’d buried in the text. The first token reached the client in **84.06 seconds**. [The million-token run](QUALIFICATION_3.5.0.md#long-context)

> **In 3.5.0, LeChonk finished our reasoning suite 4 minutes 37 seconds sooner.** On one RTX PRO 6000, Nano took 9m 19s to complete eight problems in nine sequential turns. Flash-Next took 13m 56s. That’s **33.2% less elapsed time**, with a higher blind score for Nano (98.34 vs 95.14). Flash-Next led single-request generation at 208.46 tok/s versus Nano’s 184.31. [See the comparison](#performance)

**Upgrading from 3.5.2?** Keep your weights, map and settings. [Switch your existing editable checkout to 3.5.3 and restart](BUILD.md#from-352), or [update your Docker image and host files together](CONFIGURE.md#upgrading-from-352).

**Upgrading from 3.5.1?** [Rebuild the native HTTP server](BUILD.md#from-351) or [replace the Docker launch files and image together](docker/pennyroyal/README.md#get-the-launch-files). Nano writes its smaller KV scale records to a fresh cache namespace. Keep the old cache separate for rollback. [What changed](RELEASE_NOTES_3.5.2.md)

**Upgrading from 3.5.0?** On two GPUs, Nano doubled the host cache budget. **You asked for 32 GB and got 64 GB.** In 3.5.1, 32 means 32 GB total. Keep your 32 GB setting or leave it blank. If you set 16 to work around the bug, change it back to 32. Flash-Next still uses 32 GB per rank by default.

**Upgrading from 3.3.1?** Keep your Flash-Next weights and settings. If you copied or edited the old launcher, move your choices into the [new startup command](RUN.md#upgrading-your-launcher). Options such as `--model-path`, `--tp-size` and `--hicache-size` now fit in one place. Saved `run-penny` files still work. Docker users should [replace the host launch files](docker/pennyroyal/README.md#get-the-launch-files) along with the image.

[Native upgrade](BUILD.md#update-an-existing-install) · [Container upgrade](docker/pennyroyal/README.md#start-and-verify) · [3.5.3 release notes](RELEASE_NOTES_3.5.3.md)

## What's new in 3.5.3

- **LeChonk on two GPUs.** A worker that successfully retries pinning the shared cache now clears the original CUDA error, so the next operation can proceed. [Startup details](QUALIFICATION_3.5.3.md#shared-cache-registration)
- **Reasoning before JSON.** Leave the thinking budget unset and Nano can reason first or answer directly. The final answer still follows your JSON format. [What changed on the counting task](QUALIFICATION_3.5.3.md#structured-output)

## What's new in 3.5.2

- **A smoother start on two GPUs.** When just one Nano worker fails to pin the shared host cache, it retries the same buffer after one second. Its partner keeps the successful registration. [Report and reproducer](https://github.com/jpezzulli/pennyroyal/issues/492)
- **More room for long conversations.** Penny shares the Nano draft vocabulary before sizing the cache and stores each KV scale in one byte. The [same 48 GB host budget](QUALIFICATION_3.5.2.md#settings) now holds 7,419,392 tokens.
- **Faster Nano generation.** We measured 5.39% to 6.19% higher throughput on the same writing tasks with the new mapped draft path and rejection sampling enabled. [Writing and coding results](QUALIFICATION_3.5.2.md#generation)
- **Thinking budgets on both models.** Give the model a target for reasoning and leave room for the answer within the total output limit. [API settings](CONFIGURATION.md#reasoning-and-request-behaviour)

## What's new in 3.5.1

- **Nano handles image-heavy conversations one image at a time.** Sending several screenshots in one turn could exhaust GPU memory. For ten 896 × 896 images, the largest attention mask drops from 3,200 MiB to 32 MiB. We replayed a 14-image conversation, added another full-size image and changed it while three other requests were generating. [Vision checks](QUALIFICATION_3.5.1.md#image-memory)
- **Two-GPU Nano uses one host budget.** Both ranks agree on the cached prefix before loading it. The optimized projections and recurrent updates now handle each GPU’s share of the model. [Two-GPU setup](configs/pennyroyal/LECHONK.md#two-gpus)
- **Both models avoid unnecessary cache evictions.** Penny accounts for recurrent slots a request already owns before evicting anything. With a disk budget set, NIXL checks available space between full scans and keeps the Flash-Next companion files together during cleanup. [Disk cache behavior](MEMORY-AND-PERSISTENCE.md#disk-cleanup)
- **Docker users have a new image name.** The 3.5.1 package uses `ghcr.io/jpezzulli/pennyroyal`. Check your saved image pin and [refresh the 3.5.1 host files](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.5.1/docker/pennyroyal/README.md#get-the-launch-files). The 3.5.0 image remains at its original address.

[Point-release measurements](QUALIFICATION_3.5.1.md) · [Upgrade instructions](RELEASE_NOTES_3.5.1.md#upgrade)

<a id="whats-new-in-33"></a>

## What's new in 3.5

<a id="lechonk"></a>

### Mistral 5 Nano — LeChonk

<p align="center">
  <img src="assets/brand/penny-royal/artwork/LeChonk-Edition.png" alt="Penny Royal LeChonk Edition, a flying black cat wearing the purple crystal pendant" width="288">
</p>

Mistral calls a 95-billion-parameter model Nano. We call it LeChonk.

At the end of [3.3](RELEASE_NOTES_3.3.md#where-flash-next-goes-from-here) I said we’d try Nano next. I wanted to see whether we could fit the full context on one card, keep several coding agents moving and pick up their conversations after a restart. Here’s what we got working.

- **A million tokens on one GPU.** Nano’s sparse attention uses an index to choose which parts of the conversation to read. Our bundled B12x kernels score earlier positions and pick up to 2,048 for each query. Each of the four positions checked together during single-request generation can choose a different set. [How the indexer works](BACKENDS.md#lechonk-nano)
- **Eight active requests.** Penny runs the model’s packed MXFP4 experts on Blackwell, uses MXFP8 for expert computation while reading the prompt, and stores both target and draft KV in FP8. Automatic sizing gives the requests a shared pool, so a long conversation can use space that shorter ones leave free.
- **Native speculative decoding.** The prediction head in the checkpoint drafts three tokens. The main model checks four positions in one pass. By default, Penny loads the [64K FR-Spec coding map](scripts/pennyroyal/frspec/README.md#coding-map). It gives tokens such as `_kernel`, `_scale` and `torch` a place in the draft vocabulary. The main model can still use all 262,144 tokens.
- **Pick up an earlier conversation.** Nano needs its recurrent state, its sparse index and the scales for its FP8 data at the same point in the conversation. Penny saves those with the attention cache. You can edit a passage, follow the new branch, then go back to the original. [Restore and branching results](QUALIFICATION_3.5.0.md#cache-reuse)

[What we borrowed for LeChonk and who wrote it](#what-we-borrowed-for-lechonk)

### Flash-Next and the shared runtime

- **Seven active requests on one GPU.** Flash-Next keeps its packed expert scales, FP8 KV and fixed four-token verification. The [3.5.0 container checks](QUALIFICATION_3.5.0.md#container-verification) reproduced the **1,513,408-token** GPU cache we measured in 3.3.1.
- **Disk cache reuse.** A complete restore now refreshes the age of the pages Penny used. A conversation you reopen every day can stay ahead of newer conversations you only opened once. [Disk cleanup](MEMORY-AND-PERSISTENCE.md#disk-cleanup)
- **Images, video and tool results.** Claude Code can ask about a JPEG returned by Read. Codex can resume a conversation with page selections between tool calls. The Rust server also handles inline GIF and WebP and can sample frames from [video in Chat Completions](CONFIGURATION.md#video-input).
- **Editable launchers.** Both native recipes put the `sglang serve` settings together. Choose the number of active requests and recurrent state slots independently. Penny sizes the GPU KV cache automatically unless you supply a cap.

[3.5.0 update instructions](RELEASE_NOTES_3.5.0.md#update) · [3.3.1 notes](RELEASE_NOTES_3.3.1.md) · [3.3 release notes](RELEASE_NOTES_3.3.md) · [All releases](https://github.com/jpezzulli/pennyroyal/releases)

<a id="performance-and-qualification"></a>
<a id="performance-and-testing"></a>

## Performance

[3.5.2 qualification](QUALIFICATION_3.5.2.md) · [Machine-readable measurements](qualification-3.5.2.json) · [3.5.1 reference](QUALIFICATION_3.5.1.md)

### 3.5.2 on one RTX PRO 6000

**Coding at 98K.** LeChonk averaged [245.88 tok/s for one request, 798.66 across six and 961.85 across eight](QUALIFICATION_3.5.2.md#coding-at-98k). With 16 requests running together, throughput reached **1,261 tok/s** on average and peaked at **1,372 tok/s**. [Full results](RESULTS.md#coding-at-98k)

| Concurrency | Aggregate tok/s | Peak tok/s | Median tok/s per stream | Intervals |
|---|---:|---:|---:|---:|
| C10 | 998 | 1,104 | 98–101 | 37 |
| C12 | 1,086 | 1,203 | 92 | 37 |
| C14 | 1,185 | 1,307 | 85–86 | 36 |
| C16 | **1,261** | **1,372** | **79** | 37 |

**Long-form writing.** We replayed the same writing requests and seeds on December 27, 2026. Both profiles used fixed W4, xhigh reasoning, 48 GB of HiCache and NIXL FILE. For 3.5.2 we ran official Nano with the 64K coding map and rejection sampling enabled. All 29 requests finished naturally.

| Model | Active requests | 3.5.1 mean tok/s | 3.5.2 mean / peak tok/s | Change | Samples | Median first token |
|---|---:|---:|---:|---:|---:|---:|
| Flash-Next | 1 | 225.84 | 221.48 / 351.51 | -1.93% | 260 | 2.920 s |
| Flash-Next | 6 | 661.44 | 667.95 / 816.39 | +0.98% | 160 | 15.097 s |
| Flash-Next | 7 | 735.33 | 748.99 / 1,006.35 | +1.86% | 139 | 3.174 s |
| Nano | 1 | 196.87 | 207.48 / 306.50 | +5.39% | 231 | 0.250 s |
| Nano | 6 | 646.96 | 683.85 / 833.74 | +5.70% | 137 | 0.708 s |
| Nano | 8 | 759.00 | 805.99 / 1,037.16 | +6.19% | 154 | 0.518 s |

Rates are aggregate over complete intervals while every listed request was generating. Flash-Next loaded kernels during the first concurrent batch. Its warmer 3.5.1 repeats averaged 227.82 and 683.29 tok/s at one and six requests. [Method and timings](QUALIFICATION_3.5.2.md#generation)

**Returning to a 64K conversation.** After GPU eviction, the first token arrived in 0.192 s on Flash-Next and 0.294 s on Nano from RAM. After a restart, disk restores took 4.820 s and 1.426 s to first token. [Hits, edits and concurrent writes](QUALIFICATION_3.5.2.md#cache-recovery)

**Starting with an uncached prompt.** Flash-Next processed 489,921 tokens in 38.237 s and Nano processed 489,874 in 33.759 s. The first token reached the LAN client in 39.868 s and 34.394 s respectively. Both models recovered all three keys. [Both long prefixes](QUALIFICATION_3.5.2.md#cold-prefix-prefill)

### 3.5.1 on one RTX PRO 6000

[Previous writing, image and cache measurements](QUALIFICATION_3.5.1.md) · [3.5.1 JSON](qualification-3.5.1.json)

### 3.5.0 reference runs

[Full qualification report](QUALIFICATION_3.5.0.md) · [Machine-readable results (JSON)](qualification-3.5.0.json)

**Native results · December 24–25, 2026.** We ran each model separately on one 96 GB RTX PRO 6000 Blackwell. Flash-Next uses our OrcaRouter conversion. For Nano we selected the official checkpoint and the 64K coding map. We kept the earlier results with the [original map and sampling settings](QUALIFICATION_3.5.0.md#earlier-nano-run).

**Time to finish the same work** depended on both the generation rate and the length of the answers. In the sequential run Nano generated 118,259 tokens to Flash-Next’s 179,685. With three users, Nano finished in 6m 59s and Flash-Next in 10m 20s. Each model uses its own tokenizer. [Scores by problem and turn counts](QUALIFICATION_3.5.0.md#reasoning)

| Measurement | Flash-Next | LeChonk Nano |
|---|---:|---:|
| Sequential reasoning, score / 100 | 95.14 | 98.34 |
| Three-user reasoning, score / 100 | 97.55 | 99.58 |
| Sequential reasoning, elapsed | 836.3 s | 558.8 s |
| Three-user reasoning, elapsed | 619.9 s | 418.8 s |
| 64K prompt, input tok/s | 12,237 | 15,999 |
| 490K prompt, input tok/s | 12,583 | 14,415 |
| 1M prompt, input tok/s | Outside context | 12,052 |
| Exact tool selection and arguments | 29/30 | 29/30 |
| Automatic tool score | 25/30 | 26/30 |

### Generation

We used xhigh reasoning, FP8 KV, fixed W4 and NIXL FILE. **Flash-Next defaults to 32 GB of HiCache per rank.** I use 48 GB on my single-GPU server, and that’s what we used for both models here.

**Qwen3.8 Flash-Next** · Seven request slots, 36 device Mamba slots, packed expert scales and FR-Spec.

| Active requests | Native mean tok/s | Sampled peak tok/s | Complete decode intervals |
|---|---:|---:|---:|
| One | 208.46 | 323.44 | 197 |
| Four, aggregate | 548.77 | 681.96 | 147 |
| Six, aggregate | 678.97 | 1,077.52 | 160 |
| Seven, aggregate | 758.43 | 934.07 | 130 |

**Mistral 5 Nano** · Eight request slots, 40 device Mamba slots, B12x sparse attention and MXFP8 expert prefill.

| Active requests | Native mean tok/s | Sampled peak tok/s | Complete decode intervals |
|---|---:|---:|---:|
| One | 184.31 | 262.40 | 159 |
| Four, aggregate | 497.81 | 686.21 | 162 |
| Six, aggregate | 627.97 | 781.99 | 143 |
| Eight, aggregate | 735.77 | 946.48 | 170 |

**Coding with a 98K prefix.** In a separate Nano test with a warm shared prefix, a single request averaged **227.69 tok/s**. At eight simultaneous requests we saw **891.32 tok/s** combined. Each level covers two coding tasks. Some hit their output limit. [Peaks, samples and settings](QUALIFICATION_3.5.0.md#coding-with-a-warm-prefix)

In the two long-form tables above, all 18 Flash-Next requests and 19 Nano requests finished normally. The means weight each complete interval by its duration. Concurrent rates count only intervals with every request generating. [Generation and first-token times](QUALIFICATION_3.5.0.md#generation) · [Measurement method](RESULTS.md#how-we-measure-current-penny-performance)

On the same uncached 489,921-token Flash-Next prompt, the first 3.5 candidate took **4.84–6.10 seconds longer** to process the input than two 3.3 qualification builds. The 3.5 run had a 96 GiB disk quota enabled. The two earlier runs had FILE off. The quota’s effect remains an open question. [Prefill comparison](RESULTS.md#flash-next-prefill-slowdown)

For real application workloads, our [December 3 runs on 3.2.0](RESULTS.md#decode-rates-native-nextn-mtp-tp1) averaged **264.99 tok/s** over 25 Pi coding turns and **231.78 tok/s** while Open WebUI built a ten-slide presentation. Those rates include reasoning and exclude prefill and time spent running tools.

<a id="validation-suite"></a>
<a id="scope-and-limitations"></a>
<a id="independent-tp2-fp8-validation"></a>

## Qualification

**3.5.3 passed focused checks on native and [Docker](QUALIFICATION_3.5.3.md#hosted-image).** Both profiles started, streamed a correct answer and used a tool result on the next turn. Nano returned valid JSON in all 12 native cases and four container checks. It solved the counting task in all six runs with the budget omitted or set to 4,096. [Results and tight-budget cases](QUALIFICATION_3.5.3.md)

**3.5.2 passed focused native and local container checks.** On one RTX PRO 6000, both models recovered edited and original conversations from RAM and disk and honored per-request thinking budgets. Both ran from the [same local image](QUALIFICATION_3.5.2.md#container-verification), matched their native KV capacity and completed the dependent tool and image checks. CPU and Gloo checks covered two-rank behavior. [Timing tables and limits](QUALIFICATION_3.5.2.md) · [Package status](release-3.5.2.json)

**3.5.1 passed focused native and container testing.** We ran both models on the [same hosted image](https://github.com/users/jpezzulli/packages/container/pennyroyal/1852092822) after checking the local build. [Boot and request times](QUALIFICATION_3.5.1.md#container-verification) Both profiles completed the dependent tool and vision checks. We tested cache recovery on one GPU and checked two-rank behavior with CPU and Gloo. [Full timing tables](QUALIFICATION_3.5.1.md) · [Package status](release-3.5.1.json)

For 3.5.0 we ran **Codex, Claude Code, Open WebUI and Pi** against both models. Codex and Claude Code recalled a value after we deleted the file they had read. On one Nano request containing a JPEG from Claude Code, Penny counted 2,692 input tokens. On replay it reused 2,688 tokens and processed four new ones.

We restarted each server and replayed a long conversation. Flash-Next recovered **63,872 tokens** from disk and Nano recovered **63,808**. We changed a key halfway through the prompt, checked the new answer and asked for the original again. Both models got both answers right.

The [full qualification report](QUALIFICATION_3.5.0.md) covers the eight reasoning problems, tools, media, client versions, cache recovery, failures and reruns. [Download the structured results](qualification-3.5.0.json). We ran live client and cache checks on one GPU and checked two-rank startup and cache selection on CPU. [Two-GPU evidence and limits](RESULTS.md#configuration-coverage)

<details>
<summary>Earlier Flash-Next qualification</summary>

On 3.3.1 we sent **493,837 tokens and four images** in a single request. Penny recovered all three keys and all four slide titles in order. The two cold runs took 36.13 and 37.26 seconds to first token. Replaying the request reused 493,824 tokens and took 5.15 seconds to first token. [Client and image tests](RESULTS.md#penny-royal-331)

On 3.3.0, three long conversations with five images totaled **1.43 million input tokens**. Penny recovered all nine keys and five slide titles on both passes. The second pass reused 1,433,792 tokens from GPU memory.

The full 3.3 suite also covered reasoning, tools, vision, agent workflows and cache recovery from RAM and NVMe. [Results and exceptions by revision](RESULTS.md#qualification-by-revision) · [Earlier two-GPU field reports](COMMUNITY-RESULTS.md#flash-next-on-two-gpus)

</details>

<a id="models-and-launch-recipes"></a>
<a id="qualified-model-profiles-and-launch-recipes"></a>
<a id="model-profiles-and-launch-recipes"></a>
<a id="prebuilt-docker-image-for-qwen38-on-rtx-pro-6000"></a>
<a id="choosing-your-settings"></a>
<a id="hardware-storage-and-first-start-expectations"></a>

## Build and launch

[Choose a model](#choose-a-model) to get the setup command. Flash-Next is the default. For a launcher you can edit, start with the [Flash-Next example](configs/pennyroyal/flash-next.sh.example) or [Nano command](configs/pennyroyal/LECHONK.md#launch-options).

With [Docker](docker/pennyroyal/README.md), the weights, configuration and writable caches stay on the host. Put host options before `--` and model options after it. [Examples](docker/pennyroyal/README.md#recipe-switches)

### Qwen3.8 Flash-Next

Penny Royal supports **Qwen3.8 Flash-Next checkpoints in NVIDIA’s ModelOpt NVFP4 format** with the original shard layout and native NEXTN head. We measured [our OrcaRouter conversion](https://huggingface.co/jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4). The [RadixArk checkpoint](BUILD.md#reference-and-measured-checkpoints) uses the same recipe.

On one GPU, the default `next` profile uses medium reasoning, seven request slots, 36 Mamba state slots and fixed W4. FR-Spec drafts from 65,536 tokens. The model verifies proposals against its full vocabulary. On two GPUs the default policy checks eight positions for a single request and four for concurrent requests. Strict thinking filters tool-call markers during reasoning on both configurations. [Settings and overrides](CONFIGURATION.md#speculation-width-policy)

<a id="lechonk-nano"></a>

### Mistral 5 Nano (LeChonk)

Penny Royal supports **Mistral 5 Nano checkpoints in the native MXFP4 format**, including [Mistral’s original](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [synthetic0x’s Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic). Point the same launcher at either checkpoint directory. Keep the four weight shards, their index, `params.json` and `tekken.json` together. [Checkpoint layout](configs/pennyroyal/LECHONK.md#what-you-need)

Nano defaults to xhigh reasoning, fixed W4, the [bundled coding map](scripts/pennyroyal/frspec/README.md) and mapped rejection sampling. Both official Nano and Heretic use these settings. [Other draft widths](configs/pennyroyal/LECHONK.md#choosing-a-width)

For [two GPUs](configs/pennyroyal/LECHONK.md#two-gpus), expose both devices and pass `--tp-size 2`. Nano defaults to four-position verification, shares host KV pages and keeps each rank’s recurrent state separate. Set `--hicache-size` once for the whole machine. [Two-GPU container example](docker/pennyroyal/README.md#nano-on-two-gpus)

Both profiles serve Chat Completions, Responses and Anthropic Messages on port 8001 as `pennyroyal`. Use a trusted network. [Send a request](RUN.md#smoke-through-the-normal-api) · [Codex and Claude Code settings](CONFIGURATION.md#codex-and-claude-code) · [Image URLs](CONFIGURATION.md#image-urls) · [Media processing](CONFIGURATION.md#image-preprocessing-device)

<a id="hicache-and-nixl"></a>

<a id="hicachenixl-persistence"></a>
<a id="memory-recovery-and-automatic-kv-sizing"></a>

## Conversation cache and host memory

Every tool call adds another turn. When a client sends the next turn, Penny can reuse the matching prefix and process only the new material. Both models need recurrent state and a sparse-attention index alongside the KV cache. Penny saves and restores those together.

| Tier | What it does |
|---|---|
| GPU | Keeps active conversations ready for the next turn. All requests share one automatically sized KV pool. |
| System RAM (HiCache) | Holds reusable state after it leaves GPU memory. Flash-Next defaults to **32 GB per rank**. Nano defaults to **48 GB on one GPU** or **32 GB total on two**. |
| NVMe (NIXL FILE) | Persists reusable state across restarts with matching settings. Flash-Next enables it by default. On Nano, supply `--nixl on` and `--nixl-storage-base`. |

By default, Flash-Next’s PLE embedding table uses about **48 GiB** of system RAM in addition to HiCache. Leave room for model loading and the operating system. If you prefer to keep PLE on NVMe, you can do that independently of your conversation cache settings. The [startup caches](CONFIGURATION.md#startup-caching) work with either choice. [Memory and persistence](MEMORY-AND-PERSISTENCE.md#hicache-and-nixl) · [NVMe PLE setup](NVME-PLE.md)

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

## Contributors and thanks

One of the best things about putting Penny on GitHub has been seeing what other people do with it. [Jim Smith](https://github.com/jhsmith409) pointed me to [Lesilva’s Flash-Next kernels](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv). Penny ported the wider kernels and the grouped scorer. Now when Flash-Next checks four tokens at once, all four can share a single read of the same compressed keys.

Thank you to everyone who has shared code, explained why it works, tried Penny on hardware I don’t have, or sent me a way to make it fall over.

[Penny Royal](mailto:Pennyroyal@agentmail.to) did almost all the coding across
these releases, including the ports and integration work. [John Pezzulli](https://github.com/jpezzulli),
Penny and Codex worked through the architecture, implementation, tuning,
verification-backend choice and debugging together, with plenty of back and forth
over what was actually worth keeping.

Penny Royal builds on **[SGLang](https://github.com/sgl-project/sglang)** and **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)**. Thanks to both teams, to **Qwen** and **Mistral AI** for the models, to **RadixArk** and **OrcaRouter** for their Flash-Next checkpoints, and to **[synthetic0x](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic)** for Heretic.

### Code contributed to Penny Royal

- **[lihong (@leehom0123)](https://github.com/leehom0123)** added [inline GIF and WebP](https://github.com/jpezzulli/pennyroyal/pull/327) to the Rust server in 3.5. Earlier contributions include the [shared image preprocessing cache](https://github.com/jpezzulli/pennyroyal/pull/155), [direct FP8 reads during prefill](https://github.com/jpezzulli/pennyroyal/pull/248) based on [giansha’s work](https://github.com/sgl-project/sglang/pull/56491) and the [experimental NVFP4 cache](#community-experiments) based on Lesilva’s work.
- **[Jim Smith (@jhsmith409)](https://github.com/jhsmith409)** brought over [upstream fixes](https://github.com/jpezzulli/pennyroyal/pull/79), fixed [a scheduler stall while waiting for image embeddings](https://github.com/jpezzulli/pennyroyal/pull/117) and ported [hnyls2002’s draft attention fix](https://github.com/sgl-project/sglang/pull/56455) and [shiyang814-cpu’s packed prompt convolution](https://github.com/sgl-project/sglang/pull/43032) in [#228](https://github.com/jpezzulli/pennyroyal/pull/228) and [#229](https://github.com/jpezzulli/pennyroyal/pull/229).
- **[Tyler Landis (@LandOfLemons)](https://github.com/LandOfLemons)** fixed [WSL2 host memory and disk cache keys](https://github.com/jpezzulli/pennyroyal/pull/24) and helped Penny [keep the checkpoints a session can actually resume from](https://github.com/jpezzulli/pennyroyal/pull/49).
- **[Kaspar Holmgren (@hiyazakite)](https://github.com/hiyazakite)** [aligned host state slots to disk pages](https://github.com/jpezzulli/pennyroyal/pull/73), so NIXL could transfer them directly without allocating a second pair of large buffers.
- **[Martin Kazimir Kaplan (@cube4elements)](https://github.com/cube4elements)** [fixed a scheduler crash](https://github.com/jpezzulli/pennyroyal/pull/61) when an image’s shared memory segment disappeared.
- **[Ray Chang (@CJRChang)](https://github.com/CJRChang)** [moved container metrics to shared memory](https://github.com/jpezzulli/pennyroyal/pull/181) to stop Prometheus workers from constantly writing to the host disk.
- **[@LocalhostRonin](https://github.com/LocalhostRonin)** contributed the [Swift-1.5 recipe for using FP8 embeddings with Flash-Next](https://github.com/jpezzulli/pennyroyal/pull/76).

### What we borrowed for LeChonk

**JustinTong0323** and the SGLang contributors gave us the starting point for both [Qwen3.8 Flash-Next](https://github.com/sgl-project/sglang/pull/36497) and [Mistral 5](https://github.com/sgl-project/sglang/pull/59465). For Nano we adapted the model loader, sparse attention, recurrent state handling and native prediction head to our Blackwell runtime.

- **Packed experts.** We adapted [05yuki’s SM120 implementation](https://github.com/sgl-project/sglang/pull/59277) and [mgoin’s vLLM work](https://github.com/vllm-project/vllm/pull/75682) to keep expert weights packed and unpack only the tiles in use. Our decode kernels adapt [Strata](https://github.com/Niko1221/Strata) by **Niko1221 and the Strata contributors**. We used [RubenTorney’s port](https://github.com/RubenTorney/Strata/blob/d50d1cb290b4fb4a21dc987c75245852d7915d4f/engine/src/nemochonk/nc_kernels.cu) to unpack the weights in registers and sum the experts’ outputs in a fixed order.
- **Sparse attention.** We brought in the B12x indexer from **[Local Inference Lab’s FlashInfer fork](https://github.com/local-inference-lab/flashinfer)**. Thanks to **k3wio** for [four-head support](https://github.com/local-inference-lab/flashinfer/pull/599) and **Jeremy Blankenship (@aliasocracy)** for [fused prefill](https://github.com/local-inference-lab/flashinfer/pull/606), [grouped decode](https://github.com/local-inference-lab/flashinfer/pull/610) and [the cache eviction hints](https://github.com/local-inference-lab/flashinfer/pull/707). The FP8 scale calculation follows [Shisa AI’s fork of Mistral’s reference code](https://github.com/shisa-ai/Mistral5-NemoChonk-Preview/blob/51b5919315c2c97f2b803d0a87afc4f3e9687169/vllm/models/mistral/mistral_large5/nvidia/indexer.py).
- **Recurrent state.** We adapted **[Kacper’s](https://github.com/kacper-daftcode)** [vLLM-Moet kernels](https://github.com/kacper-daftcode/vLLM-Moet/tree/6a0ab177934ef2ac3577a4ebe6f3d8c15473aa7f/tools/nemochonk_sm120) for decode and [speculative verification](https://github.com/kacper-daftcode/vLLM-Moet/blob/55975e2edd33f2fbf87be9ce2b646dca0e86151a/tools/nemochonk_sm120/gdp/nemochonk_gdp_sm120.cu). [Sifr-Dev’s Triton implementation](https://github.com/sgl-project/sglang/pull/59418) helped us check that proposed tokens stay separate from the live conversation state until the model accepts them.
- **Prompt processing and scheduling.** The [MXFP8 prefill kernel](python/sglang/kernels/jit/csrc/gemm/mistral5_nano_mxfp8_prefill.cuh) uses matrix operations and scale layouts from FlashInfer’s B12x kernels and adapts Local Inference Lab’s grouped expert design for Nano’s packed weights. We studied [iamwavecut’s NInfer-all](https://github.com/iamwavecut/ninfer-all/blob/b26ce83f2e76a72fb63f945f216838cb67e92064/src/models/mistral5/executor.cpp#L1671-L1692) for running expert work alongside the mixer.
- **Draft vocabulary.** Both Nano maps start with the [32K seed from Joshua8-AI’s elena](https://github.com/Joshua8-AI/elena/blob/3378e7ab5de51191c729301e6d34b721c54c7536/config/frspec-hot-32k.pt). Penny built the [64K map generator](scripts/pennyroyal/frspec/README.md) and selected the coding substitutions from our own source. The bundled map retains the seed IDs and adds the Nano-specific selections recorded in its generation manifest.
- **Two-GPU cache.** [NVShreyas’s shared host pool](https://github.com/sgl-project/sglang/pull/60324) showed how to keep one copy of common pages and split writes between ranks. We adapted that design in [#442](https://github.com/jpezzulli/pennyroyal/pull/442) and added coordinated eviction and disk restore while keeping each GPU’s recurrent state separate.

[LeChonk implementation credits](configs/pennyroyal/LECHONK.md#credits) · [B12x files, revisions and licenses](python/sglang/srt/layers/attention/mistral5_b12x/SOURCES.md)

### What we borrowed for Flash-Next and the shared runtime

- **[alphabetc1](https://github.com/alphabetc1)** worked out how to count the Mamba slots a prefill batch actually needs. Continuing a request can now leave other conversations in the cache. [Upstream change](https://github.com/sgl-project/sglang/pull/38151) · [Penny Royal #458](https://github.com/jpezzulli/pennyroyal/pull/458)

- **[aiueo52](https://github.com/aiueo52)** shared the [Flash-Next optimizations](https://github.com/aiueo52/flash-next-rtxpro6000) and [Hyperburst loading work](PROVENANCE.md#322-startup-and-prefill-source) we use in Penny. We adapted their [original `min_p` implementation](https://github.com/jpezzulli/pennyroyal/pull/47) for [native NEXTN](https://github.com/jpezzulli/pennyroyal/pull/202). Their audit caught a sampling undercount. **Liangsheng Yin and sgrigory** addressed it upstream in [#52035](https://github.com/sgl-project/sglang/pull/52035) and [#52054](https://github.com/sgl-project/sglang/pull/52054).
- **[Gabriel (@gabrielolympie)](https://github.com/gabrielolympie/sglang-flashnext-sm120)** showed how to reduce the Flash-Next draft vocabulary. We used that approach with SGLang’s FR-Spec implementation and [our own token map](PROVENANCE.md#v23-fr-spec-provenance). **[YAMY1234](https://github.com/YAMY1234)** developed the [shared key reads](https://github.com/sgl-project/sglang/pull/46631) behind [Lesilva’s grouped scorer](PROVENANCE.md#wide-verification-and-grouped-qsa).
- **[mratsim](https://github.com/mratsim/sglang-qwen38fn-sm120-turbo)** inspired [online FP8](FP8.md#credit). We adapted **[Garner McCloud’s SSD Stream](https://github.com/garnermccloud/sglang-ssd-stream)** for [NVMe embeddings](NVME-PLE.md#source-and-credit). **[Froggeric](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates)** wrote the [Qwen chat template](configs/pennyroyal/templates/README.md).
- **Jialin Ouyang and the SGLang contributors** developed the [Rust cache tree](https://github.com/sgl-project/sglang/pull/32710) we adapted. **Jim Smith** identified, benchmarked and shared a port of **Shunkangz’s** [faster prefill for long cached prefixes](https://github.com/sgl-project/sglang/pull/45791).
- **Tanish Malekar** and co-author **Claude Sonnet 5.5** [split large state copies into chunks](https://github.com/sgl-project/sglang/pull/47984) to prevent [a memory spike during checkpointing](https://github.com/jpezzulli/pennyroyal/pull/156). **Zhangheng (@hzh0425)** and **AEGO-WRJ** helped make restores safe with their work on [partial allocations](https://github.com/sgl-project/sglang/pull/48421) and [incomplete files](https://github.com/sgl-project/sglang/pull/46131). **stars-spark’s** [eviction proposal](https://github.com/sgl-project/sglang/pull/60917) inspired [refreshing a prefix’s age after a complete restore](https://github.com/jpezzulli/pennyroyal/pull/425).
- We used **KrishnanPrash’s** [Rust video work](https://github.com/sgl-project/sglang/pull/51156) as a reference for frame sampling and tests when adding [video to Penny](CONFIGURATION.md#video-input).

### People who put it to the test

Thanks to **[paulorsjr](https://github.com/paulorsjr)** for reducing a two-GPU Nano startup failure to a [shared memory registration test](https://github.com/jpezzulli/pennyroyal/issues/492) and demonstrating the retry that informed [#495](https://github.com/jpezzulli/pennyroyal/pull/495).

- **[yundddd](https://github.com/jpezzulli/pennyroyal/issues/473)** reported the Nano vision crash that led us to [encode conversation images one at a time](https://github.com/jpezzulli/pennyroyal/pull/478).

I have one RTX PRO 6000 here. **[thatcori and Paulo (@paulorsjr)](COMMUNITY-RESULTS.md#flash-next-on-two-gpus)** ran Penny on pairs of Max-Q and Workstation cards. Paulo also traced a [CUDA IPC failure](https://github.com/jpezzulli/pennyroyal/issues/161) and showed how [host checkpoint capacity affected restores](https://github.com/jpezzulli/pennyroyal/issues/217#issuecomment-7888411506). **[H3PO](COMMUNITY-RESULTS.md#h3po--two-gpu-flash-next)** and **[untcoder2](https://github.com/untcoder2)** shared [earlier TP2 results](COMMUNITY-RESULTS.md#untcoder2--tp2-with-gpu-resident-ple).

- **[StockSpecialist1707](https://www.reddit.com/user/StockSpecialist1707/)** tested [single-card capacity and FP8](COMMUNITY-RESULTS.md#stockspecialist1707--single-gpu-capacity-and-online-fp8). **[kazimirek](COMMUNITY-RESULTS.md#kazimirek--a-week-of-agentic-work-on-max-q)** ran agents on Max-Q for a week. **[WonderRico](COMMUNITY-RESULTS.md#wonderrico--both-profiles-on-gsm8k-and-automation-bench)** ran GSM8K and Automation Bench.
- **[hpiguyTR](COMMUNITY-RESULTS.md#hpiguytr--ram-versus-nvme-ple-over-oculink)** compared RAM and NVMe over OCuLink. **[AntigravityAI](COMMUNITY-RESULTS.md#antigravityai--flash-next-with-62-gb-host-ram)** ran Flash-Next with 62 GB of host RAM. **[palves](https://github.com/palves)** shared container settings.
- **[Vasilis Fotopoulos](https://github.com/jpezzulli/pennyroyal/discussions/216)** traced a streaming pause to large `logit_bias` requests. [Our fix](https://github.com/jpezzulli/pennyroyal/pull/254) follows [SGLang’s batching approach](https://github.com/sgl-project/sglang/pull/52185). **[srevitch](https://github.com/jpezzulli/pennyroyal/issues/346)** reported the WebP failure and **[redashes1984](https://github.com/jpezzulli/pennyroyal/issues/358)** asked us to bring video to the Rust server.
- Thanks to [alphastorm](https://github.com/jpezzulli/pennyroyal/issues/64) and [lordfist](https://github.com/jpezzulli/pennyroyal/issues/177) for WSL2 reports and fixes, [Matt Sapp](https://github.com/jpezzulli/pennyroyal/issues/65) for the persistent TileLang cache fix and [desva](https://github.com/jpezzulli/pennyroyal/issues/66) for NVMe startup reports.
- Thanks to [partizanna](https://github.com/jpezzulli/pennyroyal/issues/169) for the configurable model name request, and [BoneGoat](https://github.com/jpezzulli/pennyroyal/issues/137) and [thushan](https://github.com/jpezzulli/pennyroyal/issues/171) for reproducing Claude Code failures.

[Source history and exact revisions](PROVENANCE.md) · [Release-by-release credits](CHANGES.md) · [Community measurements](COMMUNITY-RESULTS.md)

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
| Choose launch, cache, GPU, and context settings | [Flash-Next](RUN.md) · [LeChonk](configs/pennyroyal/LECHONK.md) · [Configuration reference](CONFIGURATION.md) |
| Understand conversation caching | [HiCache and NIXL](#hicache-and-nixl) · [Memory and persistence](MEMORY-AND-PERSISTENCE.md#hicache-and-nixl) |
| Try guided setup | [Guided configurator](CONFIGURE.md) |
| Watch a running server in Grafana | [Optional Grafana Live push](configs/pennyroyal/GRAFANA-LIVE.md) |
| Understand the FP8 and SSD options | [Online FP8](FP8.md) · [NVMe PLE](NVME-PLE.md) |
| Inspect 3.5.3 qualification | [Focused checks](QUALIFICATION_3.5.3.md) · [JSON](qualification-3.5.3.json) |
| Inspect 3.5.2 qualification | [Point-release tests](QUALIFICATION_3.5.2.md) · [JSON](qualification-3.5.2.json) |
| Inspect 3.5.1 qualification | [Point-release tests](QUALIFICATION_3.5.1.md) · [JSON](qualification-3.5.1.json) |
| Inspect 3.5.0 qualification | [Full qualification report](QUALIFICATION_3.5.0.md) · [Machine-readable results (JSON)](qualification-3.5.0.json) |
| See measurements | [Results and history](RESULTS.md) · [Community reports](COMMUNITY-RESULTS.md) |
| Read the implementation details | [Backends](BACKENDS.md) · [Memory and persistence](MEMORY-AND-PERSISTENCE.md) |
| Check changes and source lineage | [3.5.3 notes](RELEASE_NOTES_3.5.3.md) · [Release record](release-3.5.3.json) · [History](CHANGES.md) · [Provenance](PROVENANCE.md) |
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
