# Penny Royal 3.5.0

[Native installation](BUILD.md#fresh-install) · [Container guide](docker/pennyroyal/README.md) · [Verified v3.5.0 image](https://github.com/users/jpezzulli/packages/container/sglang-rtxpro6000/1846147578) · [Qualification](QUALIFICATION_3.5.0.md#container-verification)

**If you run Flash-Next on 3.3.1, keep your weights and saved settings.**
Flash-Next stays the default. The new launchers put model settings such as
`--model-path`, `--tp-size` and `--hicache-size` in one command. If you
copied or edited the old script, [move your settings to the 3.5 launcher](RUN.md#upgrading-your-launcher).
For Docker, update the image and host launch files together.

**LeChonk brings Mistral 5 Nano to Penny Royal.** The 95B model activates
7B parameters per token and gives you a 1,048,576-token context on the same 96 GB RTX PRO
6000 Blackwell. One container image serves either model. Supply your own checkpoint and select
the startup file on the host. Nano also supports [Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic)
and other checkpoints with the same MXFP4 layout.

> **LeChonk finished our reasoning suite 4 minutes 37 seconds sooner.** On one RTX PRO 6000, Nano took 9m 19s to complete eight problems in nine sequential turns. Flash-Next took 13m 56s. That’s **33.2% less elapsed time**, with a higher blind score for Nano (98.34 vs 95.14). Flash-Next led single-request generation at 208.46 tok/s versus Nano’s 184.31. [Workload and results](QUALIFICATION_3.5.0.md#reasoning)

[Update from 3.3.1](#update) · [What changed](#what-changed) · [Test results](#what-we-tested) · [Known limits](#known-limits)

## Update

### Native

[Follow the 3.3.x upgrade steps](BUILD.md#update-an-existing-install).
Keep your working FlashInfer SM120 build and W4 sampler libraries.

1. Install `mistral-common==1.13.0` explicitly. The editable install skips
   dependency resolution. Install CMake and NASM, plus the [FFmpeg headers](BUILD.md#optional-video-support)
   if you want video.
2. Rebuild **both Rust modules**, even for Flash-Next. The HTTP server
   handles the new media formats. The cache tree needs to understand the
   scale counts returned on disk reads.
3. If you use **saved settings**, keep your `next` file and run
   `./run-penny --config /path/to/saved.env --check`. If you maintain
   **your own launcher**, start with the [editable example](configs/pennyroyal/flash-next.sh.example).
   Copy your paths and overrides into its command. For example,
   `PENNY_HICACHE_SIZE_GB=48` becomes `--hicache-size 48`. The standard
   Flash-Next budget is 32 GB per rank.

The native recipes now call `sglang serve`. For an external virtual
environment, set `SGLANG_EXE` to its `bin/sglang`. Verify the
`Penny Royal 3.5.0` banner and effective settings on restart.

### Docker

Keep the 3.3.1 folder and image for rollback. [Get the matching 3.5 files](docker/pennyroyal/README.md#get-the-launch-files)
in a fresh directory. Transfer your host paths, GPU selection, port and
user IDs. If you used guided setup, [regenerate the launch folder](CONFIGURE.md#update-the-setup-files).
The new `run.sh` takes host options before `--` and recipe options
after it. For example, `./run.sh --gpu 0 -- --hicache-size 32` overrides
the host cache budget for one launch. [Docker examples](docker/pennyroyal/README.md#recipe-switches)

Pull the same image for either model.

```bash
docker pull ghcr.io/jpezzulli/sglang-rtxpro6000:v3.5.0
```

### Switching to Nano

Stop Flash-Next. The [updated configurator](CONFIGURE.md#before-you-start)
adds a LeChonk choice for both Mistral’s Nano and Heretic. If you use the
original 3.5.0 tag, run the recipe directly. Use
[Nano’s four original shards](configs/pennyroyal/LECHONK.md#what-you-need)
with the [native launcher](README.md#lechonk-nano) or select
`--startup config/start-lechonk.sh` in [Docker](docker/pennyroyal/README.md#lechonk-nano).
The default API address and model name stay the same.

Nano starts with disk caching off. For persistence, set `--nixl on`
and supply `--nixl-storage-base`. Changing models or draft maps can
select a new cache. Keep the old one if you plan to switch back.

## What changed

- **Two GPUs.** On Nano, expose both devices and pass `--tp-size 2`. The two ranks share host KV, index and scale pages. Each keeps its own recurrent state. HiCache defaults to 32 GB per rank on two GPUs and 48 GB on one. `--hicache-size` overrides either default. [Native](configs/pennyroyal/LECHONK.md#two-gpus) · [Container](docker/pennyroyal/README.md#nano-on-two-gpus)

- **Frequently reused conversations.** Penny used to judge the age of a
  disk cache entry by when it was written. Even a prefix you reopened
  every day could be first in line for eviction. A complete restore now
  refreshes the age of its pages in the background.
- **Coding tools.** Nano gives repeated calls distinct IDs. When results
  arrive out of order, images stay with the right calls. Standalone Codex
  pages keep their place in history. Claude Code can ask about a JPEG
  returned by Read.
- **Sampling.** If the checkpoint supplies no generation config, Nano’s
  model defaults are temperature `1`, `top_p=1` and `min_p=0.005` on Chat
  Completions, Responses and Messages. Explicit settings win, including
  `min_p=0` to disable the filter.
- **Images and video.** Inline GIF and WebP use the first frame of an
  animation. [Video in Chat Completions](CONFIGURATION.md#video-input)
  sends sampled frame pairs to Flash-Next and timestamped stills to Nano.
  Audio is ignored.

### Which Nano map should I use?

We recommend the [64K coding map](scripts/pennyroyal/frspec/README.md#coding-map).
It trades 1,877 draft slots for common pieces of code such as `_kernel`
and `_scale`. The target model keeps its full vocabulary.

| Choice | Builder | Nano launcher |
|---|---|---|
| Coding map | `--variant coding` | `--speculative-token-map /path/to/lechonk-coding-64k.pt` |
| Original map | `--variant baseline` or omit the variant | `--speculative-token-map /path/to/lechonk-64k.pt` |
| Full draft vocabulary | No file needed | Omit `--speculative-token-map` (default) |

## What we tested

We ran both models separately on **one RTX PRO 6000 Blackwell** on
December 24–25. The latest Nano run used the recommended coding map and
sampling settings of 1/1/0.005. The [full qualification report](QUALIFICATION_3.5.0.md)
and [machine-readable results](qualification-3.5.0.json) include earlier
runs with the original map.

| Test | Flash-Next | LeChonk Nano |
|---|---:|---:|
| Sequential reasoning, elapsed | 13m 56s | 9m 19s |
| Sequential reasoning, blind score / 100 | 95.14 | 98.34 |
| Three-user reasoning, elapsed | 10m 20s | 6m 59s |
| Three-user reasoning, blind score / 100 | 97.55 | 99.58 |
| One request, mean / sampled peak tok/s | 208.46 / 323.44 | 184.31 / 262.40 |
| Six requests combined, mean / sampled peak tok/s | 678.97 / 1,077.52 | 627.97 / 781.99 |
| Tokens restored from disk after a restart | 63,872 | 63,808 |
| Automatic tool checks | 25/30 | 26/30 |

We measured generation only while every listed request was generating.
The two tokenizers differ. [Peaks, interval counts and settings](RESULTS.md#generation-on-350)

Nano recovered all three keys from **1,000,000 input tokens** with no
cache hits. The server processed the prompt in 82.976 seconds. The LAN
client received its first token after 84.058 seconds.

Codex and Claude Code resumed conversations and used tool results on both
models. Pi read a file. Open WebUI streamed an answer and recalled it on
the next turn. In one Nano JPEG replay, the client’s 2,692 input tokens
split into 2,688 cached and four fresh tokens.
[Client tests](RESULTS.md#client-reasoning-and-tool-checks) · [Token counts](RESULTS.md#image-token-accounting)

## Known limits

- **Flash-Next prefill slowed down in one long-prompt test.** The same
  uncached 489,921-token input took 38.94 seconds to process on the first
  3.5 candidate, up from 32.84–34.10 seconds on two 3.3 builds. The 3.5 run
  enabled a 96 GiB disk quota. The cause remains open.
  [Timing comparison](RESULTS.md#flash-next-prefill-slowdown)
- **Parallel tools on Nano.** The v15 prompt omits ID labels on tool
  results. If two results would be easy to confuse, call the tools in sequence.
- **WSL2.** Keep the [pinned host memory workaround](RUN.md#wsl2-host-memory-workaround)
  if you already use it.
- **Two GPUs.** We checked rank selection, memory budgets and shared cache
  behavior on CPU. [Community results](COMMUNITY-RESULTS.md) cover hardware runs separately.
- **Tool and reasoning checks.** Both models returned 30 parseable tool
  outputs. Automatic scores were 25/30 for Flash-Next and 26/30 for Nano. In a Nano control using
  top-p 0.95 and min-p 0, a request-ID bug capped the three-user reasoning
  score at 35. The recommended settings scored 99.58 on that schedule.
  [Sampling comparison](QUALIFICATION_3.5.0.md#sampling-on-nano)

[Coverage and revisions](RESULTS.md#configuration-coverage) · [Other limits](LIMITATIONS.md)

Thanks to [lihong (@leehom0123)](https://github.com/leehom0123) for
[GIF and WebP support](https://github.com/jpezzulli/pennyroyal/pull/327),
Paulo for the [two-GPU cache investigation](https://github.com/jpezzulli/pennyroyal/issues/217#issuecomment-7888411506)
and the community members who [asked for video](https://github.com/jpezzulli/pennyroyal/issues/358).

[Contributors and thanks](README.md#contributors-and-thanks) · [Model and kernel credits](configs/pennyroyal/LECHONK.md#credits) · [Release record](release-3.5.0.json) · [3.3.1 notes](releases/3.3.1/README.md)

<details>
<summary>Pull requests by area</summary>

- **Client history, tools and media** [#327](https://github.com/jpezzulli/pennyroyal/pull/327) · [#344](https://github.com/jpezzulli/pennyroyal/pull/344) · [#352](https://github.com/jpezzulli/pennyroyal/pull/352) · [#353](https://github.com/jpezzulli/pennyroyal/pull/353) · [#359](https://github.com/jpezzulli/pennyroyal/pull/359) · [#407](https://github.com/jpezzulli/pennyroyal/pull/407) · [#422](https://github.com/jpezzulli/pennyroyal/pull/422) · [#429](https://github.com/jpezzulli/pennyroyal/pull/429) · [#431](https://github.com/jpezzulli/pennyroyal/pull/431) · [#439](https://github.com/jpezzulli/pennyroyal/pull/439)
- **Nano model, sparse attention and prefix reuse** [#334](https://github.com/jpezzulli/pennyroyal/pull/334) · [#337](https://github.com/jpezzulli/pennyroyal/pull/337) · [#338](https://github.com/jpezzulli/pennyroyal/pull/338) · [#339](https://github.com/jpezzulli/pennyroyal/pull/339) · [#340](https://github.com/jpezzulli/pennyroyal/pull/340) · [#341](https://github.com/jpezzulli/pennyroyal/pull/341) · [#342](https://github.com/jpezzulli/pennyroyal/pull/342) · [#343](https://github.com/jpezzulli/pennyroyal/pull/343) · [#345](https://github.com/jpezzulli/pennyroyal/pull/345) · [#348](https://github.com/jpezzulli/pennyroyal/pull/348) · [#349](https://github.com/jpezzulli/pennyroyal/pull/349) · [#350](https://github.com/jpezzulli/pennyroyal/pull/350) · [#354](https://github.com/jpezzulli/pennyroyal/pull/354) · [#355](https://github.com/jpezzulli/pennyroyal/pull/355) · [#356](https://github.com/jpezzulli/pennyroyal/pull/356) · [#357](https://github.com/jpezzulli/pennyroyal/pull/357) · [#437](https://github.com/jpezzulli/pennyroyal/pull/437) · [#441](https://github.com/jpezzulli/pennyroyal/pull/441)
- **NEXTN, replay and FR-Spec** [#360](https://github.com/jpezzulli/pennyroyal/pull/360) · [#361](https://github.com/jpezzulli/pennyroyal/pull/361) · [#362](https://github.com/jpezzulli/pennyroyal/pull/362) · [#363](https://github.com/jpezzulli/pennyroyal/pull/363) · [#368](https://github.com/jpezzulli/pennyroyal/pull/368) · [#369](https://github.com/jpezzulli/pennyroyal/pull/369) · [#372](https://github.com/jpezzulli/pennyroyal/pull/372) · [#373](https://github.com/jpezzulli/pennyroyal/pull/373) · [#374](https://github.com/jpezzulli/pennyroyal/pull/374) · [#375](https://github.com/jpezzulli/pennyroyal/pull/375) · [#376](https://github.com/jpezzulli/pennyroyal/pull/376) · [#378](https://github.com/jpezzulli/pennyroyal/pull/378) · [#379](https://github.com/jpezzulli/pennyroyal/pull/379) · [#385](https://github.com/jpezzulli/pennyroyal/pull/385) · [#392](https://github.com/jpezzulli/pennyroyal/pull/392) · [#393](https://github.com/jpezzulli/pennyroyal/pull/393) · [#395](https://github.com/jpezzulli/pennyroyal/pull/395) · [#398](https://github.com/jpezzulli/pennyroyal/pull/398) · [#419](https://github.com/jpezzulli/pennyroyal/pull/419) · [#420](https://github.com/jpezzulli/pennyroyal/pull/420) · [#434](https://github.com/jpezzulli/pennyroyal/pull/434) · [#440](https://github.com/jpezzulli/pennyroyal/pull/440)
- **SM120 expert and recurrent kernels** [#364](https://github.com/jpezzulli/pennyroyal/pull/364) · [#365](https://github.com/jpezzulli/pennyroyal/pull/365) · [#366](https://github.com/jpezzulli/pennyroyal/pull/366) · [#367](https://github.com/jpezzulli/pennyroyal/pull/367) · [#371](https://github.com/jpezzulli/pennyroyal/pull/371) · [#377](https://github.com/jpezzulli/pennyroyal/pull/377) · [#380](https://github.com/jpezzulli/pennyroyal/pull/380) · [#381](https://github.com/jpezzulli/pennyroyal/pull/381) · [#382](https://github.com/jpezzulli/pennyroyal/pull/382) · [#383](https://github.com/jpezzulli/pennyroyal/pull/383) · [#384](https://github.com/jpezzulli/pennyroyal/pull/384) · [#386](https://github.com/jpezzulli/pennyroyal/pull/386) · [#387](https://github.com/jpezzulli/pennyroyal/pull/387) · [#388](https://github.com/jpezzulli/pennyroyal/pull/388) · [#389](https://github.com/jpezzulli/pennyroyal/pull/389) · [#390](https://github.com/jpezzulli/pennyroyal/pull/390) · [#391](https://github.com/jpezzulli/pennyroyal/pull/391) · [#394](https://github.com/jpezzulli/pennyroyal/pull/394) · [#396](https://github.com/jpezzulli/pennyroyal/pull/396) · [#397](https://github.com/jpezzulli/pennyroyal/pull/397) · [#399](https://github.com/jpezzulli/pennyroyal/pull/399) · [#400](https://github.com/jpezzulli/pennyroyal/pull/400) · [#424](https://github.com/jpezzulli/pennyroyal/pull/424) · [#426](https://github.com/jpezzulli/pennyroyal/pull/426) · [#427](https://github.com/jpezzulli/pennyroyal/pull/427) · [#435](https://github.com/jpezzulli/pennyroyal/pull/435) · [#436](https://github.com/jpezzulli/pennyroyal/pull/436)
- **Memory and disk persistence** [#411](https://github.com/jpezzulli/pennyroyal/pull/411) · [#412](https://github.com/jpezzulli/pennyroyal/pull/412) · [#413](https://github.com/jpezzulli/pennyroyal/pull/413) · [#414](https://github.com/jpezzulli/pennyroyal/pull/414) · [#416](https://github.com/jpezzulli/pennyroyal/pull/416) · [#421](https://github.com/jpezzulli/pennyroyal/pull/421) · [#425](https://github.com/jpezzulli/pennyroyal/pull/425) · [#428](https://github.com/jpezzulli/pennyroyal/pull/428) · [#442](https://github.com/jpezzulli/pennyroyal/pull/442)
- **Setup, dependencies and diagnostics** [#330](https://github.com/jpezzulli/pennyroyal/pull/330) · [#332](https://github.com/jpezzulli/pennyroyal/pull/332) · [#333](https://github.com/jpezzulli/pennyroyal/pull/333) · [#335](https://github.com/jpezzulli/pennyroyal/pull/335) · [#347](https://github.com/jpezzulli/pennyroyal/pull/347) · [#351](https://github.com/jpezzulli/pennyroyal/pull/351) · [#370](https://github.com/jpezzulli/pennyroyal/pull/370) · [#401](https://github.com/jpezzulli/pennyroyal/pull/401) · [#402](https://github.com/jpezzulli/pennyroyal/pull/402) · [#403](https://github.com/jpezzulli/pennyroyal/pull/403) · [#404](https://github.com/jpezzulli/pennyroyal/pull/404) · [#405](https://github.com/jpezzulli/pennyroyal/pull/405) · [#406](https://github.com/jpezzulli/pennyroyal/pull/406) · [#408](https://github.com/jpezzulli/pennyroyal/pull/408) · [#409](https://github.com/jpezzulli/pennyroyal/pull/409) · [#410](https://github.com/jpezzulli/pennyroyal/pull/410) · [#415](https://github.com/jpezzulli/pennyroyal/pull/415) · [#417](https://github.com/jpezzulli/pennyroyal/pull/417) · [#423](https://github.com/jpezzulli/pennyroyal/pull/423) · [#430](https://github.com/jpezzulli/pennyroyal/pull/430) · [#432](https://github.com/jpezzulli/pennyroyal/pull/432) · [#443](https://github.com/jpezzulli/pennyroyal/pull/443)
- **Release and contributor guides** [#326](https://github.com/jpezzulli/pennyroyal/pull/326) · [#329](https://github.com/jpezzulli/pennyroyal/pull/329) · [#331](https://github.com/jpezzulli/pennyroyal/pull/331) · [#336](https://github.com/jpezzulli/pennyroyal/pull/336) · [#433](https://github.com/jpezzulli/pennyroyal/pull/433)

</details>
