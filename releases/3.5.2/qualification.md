# Penny Royal 3.5.2 qualification

[All releases](../README.md) · [Release notes](README.md) · [Measurements in JSON](qualification.json) · [Package record](release.json) · [3.5.1 comparison](../3.5.1/qualification.md)

**Focused native checks passed on December 27, 2026, Eastern time.** We tested [`dc92239bb8a2`](https://github.com/jpezzulli/pennyroyal/commit/dc92239bb8a27cb3f3a404712db4dae753a29826) on a single 96 GB RTX PRO 6000 Blackwell with driver 620.85.02 and a 600 W power limit. Each model ran separately through the native Rust HTTP server. The two-rank checks used CPUs and Gloo.

## Settings

Both profiles used TP1, fixed NEXTN W4, a 65,536-entry FR-Spec map, FP8 E4M3 KV, automatic GPU sizing, 48 decimal GB of HiCache and NIXL 1.4.0 POSIX FILE. Each had a private cache with a 96 GiB soft quota. We ran xhigh reasoning at temperature 1. The 29 writing requests matched the first 3.5.1 runs in prompts, seeds, sampling inputs and prefix hits.

| Setting | Flash-Next | Official Nano |
|---|---|---|
| Checkpoint | OrcaRouter ModelOpt NVFP4 | Mistral NemoChonk Nano 95B A7B MXFP4 |
| Attention and prefill | QSA, PLE in RAM | B12x, MXFP8 |
| Draft map | Bundled Flash-Next | [Coding map](../../QUALIFICATION_3.5.0.md#nano-coding-map) |
| Sampling | Top-p 0.95 | Top-p 1, min-p 0.005, unrestricted top-k |
| GPU memory fraction | 0.97 | 0.95 |
| Chunk size | 4,096 | 5,888 |
| Requests / device Mamba slots | 7 / 36 | 8 / 40 |
| Host budget shifted to Mamba | 6.77 GB | 2.34 GB |
| Shared GPU KV tokens | 1,513,408 | 5,047,360 |
| Shared host KV tokens | 2,591,680 | 7,419,392 |
| Per-request context, including output | 524,288 | 1,048,576 |
| Available after capture | 2.15 GiB | 3.48 GiB |
| Minimum free memory sampled by the driver at 500 ms intervals | 551 MiB | 709 MiB |

**Measured Nano launch.** On the native qualification revision we selected the coding map with `--speculative-token-map` and passed `--speculative-use-rejection-sampling`. The 3.5.2 run includes mapped rejection, early vocabulary sharing, the FP8 draft head and packed KV scales. The map SHA-256 was `7ce8d169407acbfb77357ddfade7252b9254507d1bf381ec35fce1c56cc7743f`. The 3.5.1 recipe used the same map before mapped rejection was available. The comparison measures the complete change between releases.

Nano gained **594,176 GPU slots (+13.34%)** and **186,688 host slots (+2.58%)** over the 3.5.1 pools of 4,453,184 and 7,232,704. The request context limit stayed the same.

## Default launch verification

On December 27 we booted [`aaeb185ea3f8`](https://github.com/jpezzulli/pennyroyal/commit/aaeb185ea3f85f9e2478632614b44f55e3abeaae) after [#498](https://github.com/jpezzulli/pennyroyal/pull/498) put the coding map and sampler into the Nano defaults. We left the map, rejection sampling and draft width unset on both native launches. The model code and four serving binaries matched the timed revision. All 231 external package versions matched. The editable SGLang build was `0.5.24.dev1667+gaaeb185ea`.

| Native TP1 on one RTX PRO 6000 | Flash-Next | Official Nano |
|---|---:|---:|
| Draft map | Flash-Next 64K | Coding 64K |
| Verification width | W4 | W4 |
| Rejection sampling | Off | On |
| GPU KV slots | 1,513,408 | 5,047,360 |
| Host KV slots | 2,591,680 | 7,419,392 |
| Correct streamed answer over LAN | Yes | Yes |

Both models shared the draft vocabulary before sizing the cache and reproduced the original pools. The Nano coding replay took 98,026 input tokens and streamed 512 tokens to the requested cap. The first token arrived in 7.88484 seconds and the stream completed in 9.98996 seconds. The throughput tables below use the original timed runs on `dc92239bb8a2`.

## Container verification

On December 27–28 we ran both models from the same local Linux amd64 image built from [`aaeb185ea3f8`](https://github.com/jpezzulli/pennyroyal/commit/aaeb185ea3f85f9e2478632614b44f55e3abeaae). The operator supplied the checkpoint, launch files and writable cache directories. Each model started with an empty compiler cache, 48 GB of host cache and a separate NIXL FILE directory with a 96 GiB quota. The mounted scripts selected the same draft maps and widths as the native defaults. GPU and host KV slot counts matched the native table above.

| Local image, seconds | Flash-Next | Official Nano |
|---|---:|---:|
| Service start to first successful LAN model list | 428.757 | 356.962 |
| First short answer, time to first token | 4.52279 | 23.14326 |
| First short answer, total | 4.62224 | 23.25110 |
| Two dependent tool calls, three model turns | 32.34629 | 3.93340 |
| Image reading and spatial reasoning | 9.96940 | 5.03172 |

Both models returned the correct answer, used the first tool result to make the second call and passed the image checks. These are individual runs. The startup clock starts at the service start event and includes container launch. Request times include first-use compilation.

Nano also streamed 512 tokens from the same 98,026-token prompt used for native launch verification. The first token arrived in 22.74040 seconds and the stream finished in 24.84653 seconds. After restarting with the same cache, the model list responded in 150.405 seconds and the short answer took 0.42819 seconds.

The image contained 219 Python distributions. All 217 shared external packages matched native. The image used its own revision-derived SGLang version and added `types-pyyaml` for the build. Fourteen native development tools stayed outside the image. The [package record](release.json) includes the local image ID and checksums.

**Rootless Podman health checks.** The first Nano probe failed at process creation because its shell had an 8 MiB locked-memory limit. Both models passed the image health check and returned HTTP 200 from inside the container when the probe inherited the service's unlimited locked-memory setting. If a probe fails with `RLIMIT_MEMLOCK`, check the limit of the process running the probe as well as the server.

### Hosted image

On December 28 we pulled [the GitHub build](https://github.com/jpezzulli/pennyroyal/actions/runs/52274857614) anonymously by digest and started each model with its own empty compiler cache. Both ran on the same 96 GB RTX PRO 6000. The external package versions, launch settings, map checksums and GPU and host KV pool sizes matched the local image.

| Hosted image, seconds | Flash-Next | Official Nano |
|---|---:|---:|
| Service start to first successful LAN model list | 509.748 | 464.195 |
| First short answer, time to first token | 30.02460 | 1.32469 |
| First short answer, total | 30.32700 | 1.44456 |
| Two dependent tool calls, three model turns | 48.38266 | 4.59562 |
| Image reading and spatial reasoning | 12.95556 | 6.27028 |

Both models gave the correct answer, completed the tool sequence and passed the image check. Nano streamed 512 tokens on the 98,026-token coding replay. The first token arrived in 25.43632 seconds and the stream finished in 27.79782 seconds.

Podman dropped the health check on import, so we passed the Dockerfile's command and timing at launch. Both checks passed under the service's locked-memory limit. We [promoted that digest](https://github.com/jpezzulli/pennyroyal/actions/runs/52283627390) to `v3.5.2` and verified it again anonymously.

`ghcr.io/jpezzulli/pennyroyal@sha256:ed2740b706abec0976d73d32472ab36874a2c007958051578502232c67e12c25`

## Generation

All 29 writing requests stopped naturally within the 32,768-token ceiling. For each row we divided the sum of native generation rate times interval duration by total eligible duration. Peak uses the same complete intervals. Active counts requests generating throughout each interval. Concurrent rates are aggregate. We excluded warmups, prefill crossings, partial intervals, fill and drain. Output and wall time cover the whole batch. LAN time to first token (TTFT) includes reasoning. [Measurement method](../../RESULTS.md#how-we-measure-current-penny-performance)

| Model | Active | 3.5.1 mean | 3.5.2 mean / peak tok/s | Mean change | Intervals | Eligible s | Median TTFT s | Output | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flash-Next | 1 | 225.84 | 221.48 / 351.51 | -1.93% | 260 | 97.051589 | 2.920204 | 21,541 | 100.124196 |
| Flash-Next | 6 | 661.44 | 667.95 / 816.39 | +0.98% | 160 | 116.045844 | 15.096743 | 110,151 | 188.731925 |
| Flash-Next | 7 | 735.33 | 748.99 / 1,006.35 | +1.86% | 139 | 107.882610 | 3.174336 | 112,327 | 169.447224 |
| Nano | 1 | 196.87 | 207.48 / 306.50 | +5.39% | 231 | 91.075516 | 0.249936 | 19,033 | 91.835062 |
| Nano | 6 | 646.96 | 683.85 / 833.74 | +5.70% | 137 | 96.598188 | 0.708480 | 93,871 | 148.521186 |
| Nano | 8 | 759.00 | 805.99 / 1,037.16 | +6.19% | 154 | 122.802577 | 0.517943 | 135,909 | 179.791314 |

The first concurrent Flash-Next batch included late kernel loading. The 3.5.1 reference also includes first use. Its [warm repeats](../3.5.1/qualification.md#generation) at one and six requests reached 227.82 and 683.29 tok/s with median TTFT of 0.365970 and 0.455352 seconds. The 3.5.2 first runs were 2.78% and 2.24% below those repeat rates.

## Coding at 98K

We ran two coding prompts on official Nano per concurrency and pooled complete intervals by duration. The first single request started with a cold prefix. The second reused 94,208 tokens. All concurrent requests reused 97,920 tokens per request and reached their output cap. These runs measure generation speed. The writing table above covers a different workload.

| Active | Mean tok/s | Peak tok/s | Intervals | Eligible s | Cap per request |
|---|---:|---:|---:|---:|---:|
| 1 | 245.88 | 357.41 | 153 | 63.165352 | 8,192 |
| 6 | 798.66 | 907.95 | 38 | 28.312594 | 2,048 |
| 8 | 961.85 | 1,081.55 | 36 | 30.018131 | 2,048 |

| Case | Active | Input each | Mean tok/s | Median TTFT s | Batch output | Wall s | Finish |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 98,026 | 250.82 | 6.477602 | 7,595 | 36.746813 | Natural |
| 2 | 1 | 98,003 | 241.48 | 0.404488 | 8,192 | 34.226346 | Output cap |
| 1 | 6 | 98,026 | 820.38 | 1.043020 | 12,288 | 16.385667 | Output cap |
| 2 | 6 | 98,003 | 777.42 | 1.171524 | 12,288 | 17.418530 | Output cap |
| 1 | 8 | 98,026 | 956.74 | 1.205485 | 16,384 | 18.565929 | Output cap |
| 2 | 8 | 98,003 | 966.93 | 0.911003 | 16,384 | 18.367973 | Output cap |

## Cold-prefix prefill

We warmed the kernels, then sent six requests with zero prefix hits. Each produced one scheduler prefill observation. Rate is input tokens divided by scheduler seconds. TTFT includes the rest of the path over the LAN. The short prompts returned the expected marker and each long prompt recovered all three keys. A and B use different prefixes of the same length.

| Model | Input | 3.5.1 s | 3.5.2 s | Change s | Input tok/s | TTFT s | Output | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flash-Next | 63,906 | 4.067777 | 4.104574 | +0.036797 | 15,569.46 | 4.269664 | 79 | 4.578538 |
| Flash-Next | 489,921 A | 35.420500 | 38.236667 | +2.816168 | 12,812.86 | 39.867689 | 142 | 40.403003 |
| Flash-Next | 489,921 B | 36.970674 | 35.626619 | -1.344055 | 13,751.54 | 37.534744 | 276 | 38.578321 |
| Nano | 63,870 | 3.950178 | 3.985619 | +0.035441 | 16,025.11 | 4.131023 | 62 | 4.400641 |
| Nano | 489,874 A | 33.717430 | 33.758809 | +0.041379 | 14,511.00 | 34.393591 | 529 | 37.169947 |
| Nano | 489,874 B | 33.748369 | 34.254184 | +0.505816 | 14,301.14 | 34.865468 | 441 | 37.123252 |

Flash-Next took 2.816 seconds longer on A and 1.344 seconds less on B than in 3.5.1. Nano took 0.041 and 0.506 seconds longer, respectively.

## Startup

Elapsed seconds from process start to the Rust listener and to the first successful LAN model discovery. Both profiles reused native and compiler caches. The restart reopened each model’s own FILE namespace.

| Launch | Rust listening, s | LAN models HTTP 200, s |
|---|---:|---:|
| Flash-Next start | 166.101107 | 167.087222 |
| Flash-Next restart | 127.083966 | 129.805310 |
| Nano start | 112.187074 | 114.948164 |
| Nano restart | 114.622385 | 114.919248 |

## Cache recovery

We primed a three-key conversation, repeated it from the GPU, then applied enough pressure to evict the device prefix. Both RAM replays reported zero device hits, a matching host prefix and a recurrent state hit, with zero disk hits and zero prefetch. We changed the middle key and returned to the original branch. After restarting each process, we repeated the disk checks. All keys were correct on both branches.

Reused counts include all tiers. FILE hit Δ is the increase in the storage counter for that request. Each individual FILE restore had a matching prefetch count. An original fork can reuse a prefix already on the device and fetch only its remaining pages from disk.

### Flash-Next

| Operation | Input | Reused | FILE hit Δ | TTFT s | Wall s | Output |
|---|---:|---:|---:|---:|---:|---:|
| Prime | 63,911 | 0 | 0 | 5.195603 | 5.821076 | 195 |
| Device | 63,911 | 63,872 | 0 | 3.773295 | 4.474251 | 216 |
| RAM | 63,911 | 63,872 | 0 | 0.192229 | 0.791758 | 193 |
| RAM edit | 63,911 | 28,672 | 0 | 2.727276 | 3.169812 | 140 |
| Original | 63,917 | 63,872 | 0 | 0.263241 | 0.671088 | 128 |
| FILE reopen | 63,911 | 63,872 | 63,872 | 4.820441 | 5.487227 | 225 |
| FILE 32K | 31,906 | 31,872 | 31,872 | 0.507815 | 1.121698 | 174 |
| FILE edit | 63,911 | 28,672 | 28,672 | 2.834276 | 3.401401 | 190 |
| FILE original | 63,918 | 63,872 | 31,936 | 0.670458 | 1.286499 | 178 |

### Nano

| Operation | Input | Reused | FILE hit Δ | TTFT s | Wall s | Output |
|---|---:|---:|---:|---:|---:|---:|
| Prime | 63,863 | 0 | 0 | 4.177004 | 4.687461 | 128 |
| Device | 63,863 | 63,808 | 0 | 0.308120 | 0.782812 | 126 |
| RAM | 63,863 | 63,808 | 0 | 0.293893 | 0.790796 | 132 |
| RAM edit | 63,864 | 29,440 | 0 | 2.754844 | 3.326505 | 124 |
| Original | 63,869 | 63,808 | 0 | 0.359109 | 0.765494 | 104 |
| FILE reopen | 63,863 | 63,808 | 63,808 | 1.426187 | 2.010744 | 135 |
| FILE 32K | 31,884 | 31,872 | 31,872 | 0.784645 | 1.527689 | 158 |
| FILE edit | 63,865 | 29,440 | 29,440 | 2.778210 | 3.290070 | 109 |
| FILE original | 63,870 | 63,808 | 31,936 | 0.911221 | 4.729808 | 738 |

For the first 64K disk restore, 3.5.1 reached the first token in 3.676195 seconds on Flash-Next and 1.321052 seconds on Nano. These 3.5.2 runs took 4.820441 and 1.426187 seconds.

Nano wrote to a separate `packed_kv_gdp_index_kv_exp8_v2` namespace. We checked 1,074 six-file checkpoints with GDP state and 90,203 four-file groups with index and scale companions. Direct I/O used 4,096-byte aligned staging for each 2,048-byte scale payload. Flash-Next retained both PLE states in its seven-component checkpoints.

### Concurrent write and restore

Both requests in each pair answered correctly. Each reader reused 31,872 tokens. The shared window recorded 31,872 prefetched tokens and a zero storage-hit counter change for each pair.

| Model | Writer TTFT s | Writer wall s | Reader TTFT s | Reader wall s |
|---|---:|---:|---:|---:|
| Flash-Next | 2.338401 | 3.102591 | 2.337797 | 3.135277 |
| Nano | 2.314671 | 2.764351 | 2.313743 | 2.905893 |

## Tools, vision and reasoning budgets

Each tool chain had two dependent calls. Both profiles answered the tool and image prompts correctly.

| Model | Tool chain wall s | Image wall s |
|---|---:|---:|
| Flash-Next | 1.335161 | 5.277840 |
| Nano | 1.377227 | 3.793892 |

All 12 inventory prompts across Chat Completions, Responses and Messages returned the expected answer in streaming and non-streaming mode. Chat and Responses used 33 reasoning tokens on Flash-Next and 34 on Nano for a 32-token target including closing delimiters. The answers used 45 and 42 total tokens. Messages used 134 and 201 total tokens on Flash-Next and 75 and 81 on Nano at a 1,024-token thinking budget. All requests stayed within their firm output limits. The first Flash-Next streaming Messages attempt stopped at the harness idle check before dispatch. The retry passed.

## Focused coverage and reuse

- **Prompt edits.** All 18 Nano answers were correct after the reasoning block at the 256, 512 and 5,888-token boundaries. A changed successor backed off from the stale draft checkpoint. Repeats recovered the full checkpoint and the original fork. Reasoning text varied.
- **Two GPUs.** December 27 CPU and Gloo checks covered host registration retry and cleanup, shared pages and mapped proposal agreement. The [#492 reproducer](https://github.com/jpezzulli/pennyroyal/issues/492) recovered eight standalone failures. A two-GPU startup followed by generation remains the field check.
- **Draft width.** CPU checks produced the same Nano namespace for fixed W2, W4, W8 and adaptive at the same topology and map. Mapped rejection requires fixed W4. The live performance rows use that setting. See [#484](https://github.com/jpezzulli/pennyroyal/pull/484), [#485](https://github.com/jpezzulli/pennyroyal/pull/485) and [#487](https://github.com/jpezzulli/pennyroyal/pull/487).
- **Earlier tests.** The [December 27 image sequence](../3.5.1/qualification.md#image-memory) covers the unchanged per-image encoder. The [December 24–25 full report](../../QUALIFICATION_3.5.0.md) retains the real-client and reasoning results with their original settings and revisions. This point release repeated the affected API, tool, image, cache and performance paths.
- **Native identity.** Python 3.12.13, SGLang `0.5.24.dev1663+gdc92239bb`, Torch `2.13.0+cu130`, NIXL 1.4.0. All 231 external distribution versions matched 3.5.1. The inventory also covered the four native modules, 14 local binaries and both Cargo lockfiles.
