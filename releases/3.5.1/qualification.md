# Penny Royal 3.5.1 qualification

[All releases](../README.md) · [Release notes](README.md) · [Measurements in JSON](qualification.json) · [Package record](release.json) · [3.5.0 full qualification](../../QUALIFICATION_3.5.0.md)

We tested [`4ed38adee06a`](https://github.com/jpezzulli/pennyroyal/commit/4ed38adee06ab10e2c3a386004f3093b3110c2b8) on one 96 GB RTX PRO 6000 Blackwell. Each profile ran separately through the native Rust HTTP server. Dates use Eastern time. Two-rank checks used CPU and Gloo.

**Native qualification passed on December 27, 2026.** We repeated long-form generation, cold-prefix retrieval, RAM and disk restores, concurrent disk reads and writes, image handling and dependent tool calls. All 36 measured writing requests stopped naturally. The [Heretic stress test](#image-memory) used a separate workload with disk caching off.

## Settings

Both models used TP1, fixed NEXTN W4, a 65,536-entry FR-Spec map, FP8 E4M3 KV, automatic GPU cache sizing, 48 decimal GB of host cache and NIXL 1.4 POSIX FILE. We used separate storage directories and a 96 GiB soft limit except in the Flash-Next zero-limit runs. The [3.5.0 reference](#reference-workloads) used the same writing prompts and seeds. Each run used xhigh reasoning, temperature 1 and an output ceiling of 32,768 tokens.

| Setting | Flash-Next | Official Nano |
|---|---|---|
| Weights and attention | OrcaRouter ModelOpt NVFP4, QSA, RAM PLE | Mistral MXFP4, B12x |
| Draft vocabulary | Flash-Next map | [Coding map](../../QUALIFICATION_3.5.0.md#nano-coding-map) |
| Top-p | 0.95 | 1, with min-p 0.005 and unrestricted top-k |
| GPU memory fraction | 0.97 | 0.95 |
| Prefill chunk | 4,096 | 5,888 |
| Request slots | 7 | 8 |
| Shared GPU KV tokens | 1,513,408 | 4,453,184 |
| Host budget shifted to recurrent state | 6.77 GB | 2.34 GB |

## Startup

The clock starts when systemd starts the main process. The two endpoints are the Rust server listening and the first successful LAN model discovery. These launches reused existing native and compiler caches.

| Native run | Rust listening, s | LAN models HTTP 200, s |
|---|---:|---:|
| Flash-Next, 96 GiB | 131.287829 | 132.778202 |
| Flash-Next, first restart | 129.429812 | 130.809406 |
| Flash-Next, second restart | 130.391554 | 132.295404 |
| Flash-Next, zero limit | 129.126627 | 130.158212 |
| Official Nano, 96 GiB | 231.067413 | 233.854812 |
| Official Nano, restart | 114.723742 | 116.066480 |

## Generation

Mean and peak are native tokens per second. We weighted each complete interval by its duration and took the peak over the same intervals. Active means the observed number of requests generating throughout each interval. Rates with multiple requests are aggregate. The [method](../../RESULTS.md#how-we-measure-current-penny-performance) excludes warmup, prefill, fill, drain and partial intervals. Wall time and total output include the whole batch. LAN time to first token (TTFT) includes reasoning. Different answer lengths affect total time.

| Model | Active | 3.5.0 mean / peak | 3.5.1 mean / peak | Mean change | Intervals | Eligible s | Median TTFT s | Output | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flash-Next | 1 | 208.46 / 323.44 | 225.84 / 333.94 | +8.34% | 175 | 65.156643 | 2.957128 | 14,779 | 68.347595 |
| Flash-Next | 6 | 678.97 / 1,077.52 | 661.44 / 806.88 | -2.58% | 124 | 90.070826 | 15.691052 | 92,010 | 181.436063 |
| Flash-Next | 7 | 758.43 / 934.07 | 735.33 / 935.28 | -3.05% | 158 | 123.668192 | 0.773521 | 128,285 | 189.527143 |
| Flash-Next repeat | 1 | 208.46 / 323.44 | 227.82 / 333.77 | +9.29% | 174 | 64.783382 | 0.365970 | 14,839 | 65.441310 |
| Flash-Next repeat | 6 | 678.97 / 1,077.52 | 683.29 / 870.08 | +0.64% | 157 | 114.424688 | 0.455352 | 96,754 | 152.739026 |
| Official Nano | 1 | 184.31 / 262.40 | 196.87 / 287.23 | +6.81% | 169 | 66.907240 | 0.198695 | 13,207 | 67.249150 |
| Official Nano | 6 | 627.97 / 781.99 | 646.96 / 775.09 | +3.02% | 178 | 126.993051 | 0.694337 | 94,747 | 152.726880 |
| Official Nano | 8 | 735.77 / 946.48 | 759.00 / 947.41 | +3.16% | 153 | 124.149898 | 0.515535 | 118,421 | 163.407196 |

**Flash-Next first use.** The first single request loaded sparse prefill kernels. The six requests arrived within 0.0031 seconds of one another. Two reached cache matching before a roughly 13-second gap to the other four. The journal recorded kernel loads during the gap. The first run reused zero prompt tokens, while the repeat and the published six-request run each reused 64 per stream. Median TTFT fell from 15.691052 to 0.455352 seconds on repeat. At seven requests, mean throughput was **3.05% below** the December 24 measurement. The two single-request results and both six-request results are shown separately.

**Nano.** Mean throughput rose 6.81% for one request, 3.02% across six and 3.16% across eight. The official checkpoint used the coding map for these long-form writing requests. The [98K coding screen](../../QUALIFICATION_3.5.0.md#coding-with-a-warm-prefix) used different tasks. The short 48-token shape warmups ended at their requested ceiling and are excluded.

## Cold-prefix prefill

We warmed the kernels first. Every request had zero cache hits and exactly one scheduler `prefill_forward` observation. Rate is actual input tokens divided by scheduler prefill seconds. The LAN clock includes the rest of the request path. The small prompts returned the readiness marker. Each long prompt returned all three keys.

| Model | Input | 3.5.0 prefill s | 3.5.1 prefill s | Change s | Input tok/s | Rate change | TTFT s | Output | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flash-Next | 63,906 | 5.222539 | 4.067777 | -1.154761 | 15,710.30 | +28.39% | 4.238085 | 57 | 4.434613 |
| Flash-Next | 489,921 | 38.936055 | 35.420500 | -3.515555 | 13,831.57 | +9.93% | 37.486929 | 187 | 38.133611 |
| Flash-Next variant | 489,921 | — | 36.970674 | — | 13,251.61 | — | 38.763732 | 256 | 39.651870 |
| Flash-Next, zero limit | 63,906 | — | 4.038623 | — | 15,823.71 | — | 4.205768 | 44 | 4.382410 |
| Flash-Next, zero limit | 489,921 | — | 35.743760 | — | 13,706.48 | — | 37.784432 | 162 | 38.390400 |
| Flash-Next, zero limit variant | 489,921 | — | 34.942192 | — | 14,020.90 | — | 36.646752 | 187 | 37.294406 |
| Official Nano | 63,870 | 3.992038 | 3.950178 | -0.041860 | 16,168.89 | +1.06% | 4.092318 | 65 | 4.350414 |
| Official Nano | 489,874 | 33.983105 | 33.717430 | -0.265675 | 14,528.81 | +0.79% | 34.355183 | 176 | 35.355778 |
| Official Nano variant | 489,874 | — | 33.748369 | — | 14,515.49 | — | 34.341571 | 95 | 34.845210 |

**Flash-Next disk limit.** FILE stayed on in both configurations. Zero disables the byte limit and leaves disk-pressure cleanup active. With 489,921 tokens, the 96 GiB run was 0.323260 seconds faster than zero. Changing one early word kept the input length unchanged and reversed the result. The 96 GiB run took 2.028482 seconds longer. The pair averaged 36.195587 seconds with the limit and 35.342976 without it.

The runs stayed below the limit and the processes had different warmup histories. The second 96 GiB prompt followed decode work. This comparison leaves the cause of the [3.3 slowdown](../../RESULTS.md#flash-next-prefill-slowdown) open. On the published prompt, 35.420500 seconds improved on 38.936055 seconds in 3.5.0 and remained 1.326–2.582 seconds above the two December 18 runs.

## Tools and vision

Both models looked up customer C-771, used that ID in the next call and returned order O-9 for $42.50. Each also transcribed the two comments in the image correctly.

| Model | Two dependent tool calls, wall s | Image transcription, wall s |
|---|---:|---:|
| Flash-Next | 5.005724 | 4.824629 |
| Nano | 1.111460 | 4.371910 |

## Image memory

Heretic used the Nano MXFP4 profile with B12x, W4, FP8 E4M3 KV, the [65,536-entry coding map](../../QUALIFICATION_3.5.0.md#nano-coding-map), eight slots, 5,888-token prefill chunks and static memory fraction 0.95. The shared GPU pool held 4,453,184 KV tokens. NIXL was off for this test.

The encoder processed each image separately. The largest attention mask for ten 896 × 896 images fell from 3,200 MiB to 32 MiB by geometry. One 1,540 × 1,540 image still uses about 279 MiB. These sizes describe individual masks. The live test used a constructed history to exercise the failure reported in [#473](https://github.com/jpezzulli/pennyroyal/issues/473). The reporter’s exact input was unavailable.

| Workload | Input | Cached | Output | LAN first token | Total time | Finish |
|---|---:|---:|---:|---:|---:|---|
| Red then blue | 6,203 | 0 | 61 | 2.691 s | 2.952 s | Correct |
| Blue then red | 6,203 | 0 | 98 | 1.751 s | 2.160 s | Correct |
| 14 images | 247,155 | 0 | 153 | 17.701 s | 18.785 s | Correct |
| Text follow-up | 247,174 | 247,104 | 65 | 0.905 s | 1.237 s | Correct |
| Add a yellow 1,540 × 1,540 image | 250,274 | 247,168 | 236 | 2.588 s | 4.575 s | Correct |
| Replace yellow with green | 250,274 | 247,168 | 71 | 2.540 s | 3.046 s | Correct |

Both changes to the last image ran while three other requests were generating. The answers followed the current image, with no out-of-memory error or unexpected restart.

### Concurrent coding load

The first three requests reached the 4,096-token ceiling without a final answer. We repeated the same prompts and seeds at a 32,768-token ceiling. All three stopped naturally. These requests supplied concurrent load during the image checks.

| Workload | Input | Cached | Output | LAN first token | Total time | Finish |
|---|---:|---:|---:|---:|---:|---|
| Inventory, 4,096 | 68 | 0 | 4,096 | 0.219 s | 28.446 s | Output cap |
| Purchase, 4,096 | 68 | 0 | 4,096 | 0.219 s | 27.919 s | Output cap |
| Shipping, 4,096 | 69 | 0 | 4,096 | 0.218 s | 28.698 s | Output cap |
| Inventory, 32,768 | 68 | 64 | 9,176 | 0.218 s | 53.064 s | Natural stop |
| Purchase, 32,768 | 68 | 64 | 8,270 | 0.214 s | 48.659 s | Natural stop |
| Shipping, 32,768 | 69 | 64 | 11,321 | 0.214 s | 61.971 s | Natural stop |

## Cache recovery

Both profiles recovered all three keys on replay, after the edit to `SAFFRON-1394` and on return to the original `LANTERN-4826` branch. We applied shared-history pressure with one wave of three requests on Flash-Next and five waves on Nano. All 18 pressure conversations recovered their assignments. Both RAM replays matched zero device tokens, one host Mamba state and the cached prefix in RAM, with zero storage and prefetch increments. A fresh process then reopened the same FILE directory.

**Reading the tables.** Cached counts all reused tokens for the request. FILE hit Δ and Prefetched are separate counter changes. Adding them to Cached would count tokens twice. Each concurrent writer and reader shared one measurement window. Both pairs prefetched 31,872 tokens from disk through host memory with the matching recurrent state. The subsequent lookup matched the device. The storage-hit increment for each pair was zero.

### Flash-Next

The first restart measured a 7.990883-second TTFT on the edit while chunked prefill kernels loaded. The second restart repeated the 3.5.0 sequence with a standalone writer and a concurrent read and write before editing. Its edit took 2.843864 seconds versus 3.963530 seconds in 3.5.0, with 28,672 storage hits in each. Both sequences appear below. Before the paired restart, we counted 586 complete seven-file checkpoints including both PLE files.

| Operation | Input | Cached | FILE hit Δ | Prefetched | LAN TTFT s | Output | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prime | 63,911 | 0 | 0 | 0 | 4.326495 | 141 | 4.807237 |
| Device | 63,911 | 63,872 | 0 | 0 | 3.025936 | 194 | 3.643144 |
| RAM | 63,911 | 63,872 | 0 | 0 | 0.253303 | 145 | 0.727648 |
| RAM edit | 63,911 | 28,672 | 0 | 0 | 3.701621 | 129 | 4.117746 |
| RAM original | 63,911 | 63,872 | 0 | 0 | 0.280694 | 156 | 0.753404 |
| FILE after restart | 63,911 | 63,872 | 63,872 | 63,872 | 3.676195 | 162 | 4.287149 |
| FILE 32K | 31,906 | 31,872 | 31,872 | 31,872 | 0.501775 | 184 | 1.088429 |
| Write alone | 31,905 | 0 | 0 | 0 | 5.959279 | 185 | 6.560886 |
| Concurrent write | 31,905 | 0 | — | — | 2.344935 | 214 | 3.145165 |
| Concurrent read | 31,906 | 31,872 | — | — | 2.346688 | 138 | 2.966760 |
| FILE edit | 63,911 | 28,672 | 28,672 | 28,672 | 2.843864 | 127 | 3.257986 |
| FILE original | 63,918 | 63,872 | 31,936 | 31,936 | 0.650054 | 219 | 1.322452 |
| First restart, FILE after restart | 63,911 | 63,872 | 63,872 | 63,872 | 3.660008 | 189 | 4.231677 |
| First restart, FILE 32K | 31,906 | 31,872 | 31,872 | 31,872 | 0.582477 | 202 | 1.227282 |
| First restart, FILE edit | 63,911 | 28,672 | 28,672 | 28,672 | 7.990883 | 121 | 8.375600 |
| First restart, FILE original | 63,918 | 63,872 | 31,936 | 31,936 | 0.586615 | 123 | 0.982883 |

### Official Nano

The disk inventory included 860 six-file checkpoints with index keys and scales, plus 76,466 four-file page groups. No empty files were found. The 3.5.0 first-token times for 32K, edited and original replays were 0.731333, 2.699011 and 0.820252 seconds. Output lengths varied across runs.

| Operation | Input | Cached | FILE hit Δ | Prefetched | LAN TTFT s | Output | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prime | 63,863 | 0 | 0 | 0 | 4.108526 | 96 | 4.585415 |
| Device | 63,863 | 63,808 | 0 | 0 | 0.318605 | 100 | 0.716757 |
| RAM | 63,863 | 63,808 | 0 | 0 | 0.290148 | 118 | 0.874963 |
| RAM edit | 63,864 | 29,440 | 0 | 0 | 2.689026 | 119 | 3.184309 |
| RAM original | 63,869 | 63,808 | 0 | 0 | 0.295566 | 129 | 0.857742 |
| FILE after restart | 63,863 | 63,808 | 63,808 | 63,808 | 1.321052 | 90 | 1.727764 |
| FILE 32K | 31,884 | 31,872 | 31,872 | 31,872 | 0.735196 | 90 | 1.113999 |
| Write alone | 31,883 | 0 | 0 | 0 | 3.433700 | 110 | 3.903629 |
| Concurrent write | 31,883 | 0 | — | — | 2.316754 | 196 | 3.305215 |
| Concurrent read | 31,884 | 31,872 | — | — | 2.315477 | 706 | 5.838593 |
| FILE edit | 63,865 | 29,440 | 29,440 | 29,440 | 2.656193 | 121 | 3.174088 |
| FILE original | 63,870 | 63,808 | 31,936 | 31,936 | 0.724818 | 82 | 1.062602 |

The next two checks used separate inputs during the initial functional pass. Their timings stand apart from the matched runs above.

### Nano Heretic, long conversation

The same Heretic process retrieved three keys, tracked an edit in the middle of the text and answered from the original branch again. The optional W4 recorder collected 23,068 rows, including 611 above 262,144 tokens, with zero drops. These runs exercised the long-context and expert changes together.

| Workload | Input | Cached | Output | LAN first token | Total time | Finish |
|---|---:|---:|---:|---:|---:|---|
| Cold | 489,874 | 0 | 158 | 35.143 s | 35.871 s | Correct |
| Edited key | 489,874 | 241,408 | 126 | 18.335 s | 18.963 s | Correct |
| Original branch | 489,874 | 489,856 | 984 | 0.667 s | 6.322 s | Correct |

### Flash-Next, separate 32K restart check

OrcaRouter Flash-Next used packed scales, fixed W4, RAM PLE, seven slots, static memory fraction 0.97 and 48 GB HiCache. NIXL POSIX FILE ran with io_uring, direct I/O and a 96 GiB soft quota. Before restart, we saw 28 checkpoint groups with seven files apiece, including both PLE files.

| Workload | Input | Cached | FILE hit Δ | Output | LAN first token | Total time | Finish |
|---|---:|---:|---:|---:|---:|---:|---|
| Prime the shorter prompt | 31,903 | 0 | — | 189 | 22.493 s | 23.058 s | Correct |
| Prime the longer prompt | 63,908 | 0 | — | 197 | 6.792 s | 7.426 s | Correct |
| Warm device replay | 31,903 | 31,872 | — | 219 | 0.360 s | 1.076 s | Correct |
| After restart | 31,903 | 31,872 | 31,872 | 149 | 4.865 s | 5.353 s | Correct |
| Edit the longer prompt | 63,908 | 28,672 | 28,672 | 140 | 8.464 s | 8.914 s | Correct |
| Return to original | 63,908 | 63,872 | 31,936 | 112 | 4.701 s | 5.069 s | Correct |

The warm replay hit GPU memory. The final three rows all restored host Mamba state. FILE hit Δ counts new storage hits for that request. The last response reused 28,672 tokens on the device and 35,200 from host memory, for 63,872 total. Disk supplied 31,936 new tokens during that request. Adding storage hits again would double-count part of the host result. The first request includes first-use kernel loading.

## Two GPUs and shared cache

| Path | Evidence on December 26–27 |
|---|---|
| Nano TP2 host RAM | A request for 32 GB now budgets 32 GB for both ranks combined. CPU checks covered NumPy counters, uneven rank requirements, minimum allocations, both rank orders and refusals. |
| Nano TP2 restore | Two CPU Gloo ranks with the Rust tree checked cold and stale ranges, partial matches, recurrent state, refusal and continuation. Device transfers were simulated. |
| Nano TP2 FILE | With 1,024 candidate pages the cold case examined 2,048 metadata entries instead of 8,192. A 32-page prefix examined 2,240, and a complete hit still examined 8,192. |
| Nano TP2 compute | Six eligible output shapes reduced exactly once across both CPU Gloo ranks. The model splits 24 recurrent heads into 12 per rank. Hardware compilation, registration, numerical agreement, graph replay and throughput need two GPUs. |
| Shared allocator | With a full pool, the simulated eviction demand changed from 3 to 0 for continuation, 3 to 2 for a matched request, 3 to 3 for a new request and 9 to 5 for a mixed batch. |
| Host and vision suites | 132 host tests and 57 subtests passed. One unrelated object-store fixture was excluded. 14 vision tests passed and the CPU runner skipped a CUDA case. Pressure eviction used disposable fixtures. |

## Reference workloads

The [December 24–25 report](../../QUALIFICATION_3.5.0.md) supplies the reference numbers for standard long-form generation. The official Nano comparison uses the coding map. The 98K coding screen and Heretic image stress run have different workloads.

| 3.5.0 model | Active requests | Mean tok/s | Peak tok/s | Intervals | Median LAN first token | Batch time | Output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flash-Next | 1 | 208.46 | 323.44 | 197 | 0.243 s | 76.423 s | 15,884 |
| Flash-Next | 4 | 548.77 | 681.96 | 147 | 0.768 s | 136.185 s | 67,026 |
| Flash-Next | 6 | 678.97 | 1077.52 | 160 | 0.876 s | 145.009 s | 91,236 |
| Flash-Next | 7 | 758.43 | 934.07 | 130 | 0.439 s | 157.586 s | 108,870 |
| Nano | 1 | 184.31 | 262.40 | 159 | 0.189 s | 68.851 s | 12,663 |
| Nano | 4 | 497.81 | 686.21 | 162 | 0.196 s | 130.023 s | 56,530 |
| Nano | 6 | 627.97 | 781.99 | 143 | 0.539 s | 155.528 s | 85,302 |
| Nano | 8 | 735.77 | 946.48 | 170 | 0.550 s | 190.056 s | 128,937 |

| 3.5.0 model | Uncached input | Scheduler prefill | Input tok/s | LAN first token | Total time |
|---|---:|---:|---:|---:|---:|
| Flash-Next | 63,906 | 5.223 s | 12236.58 | 5.457 s | 5.665 s |
| Flash-Next | 489,921 | 38.936 s | 12582.71 | 40.427 s | 41.317 s |
| Nano | 63,870 | 3.992 s | 15999.35 | 4.133 s | 4.431 s |
| Nano | 489,874 | 33.983 s | 14415.22 | 34.602 s | 35.568 s |
| Nano | 1,000,000 | 82.976 s | 12051.67 | 84.058 s | 85.449 s |

Flash-Next used `bb950072a3fc` on December 24 with NIXL FILE and a 96 GiB quota. Official Nano used `89b49877a94f` on December 25. Both used a 48 GB host budget, xhigh reasoning, fixed W4, FP8 KV and NIXL FILE. Flash-Next used 4,096-token chunks and Nano used 5,888. The [earlier 3.3 comparison](../../RESULTS.md#flash-next-prefill-slowdown) changed both FILE and disk limits. Those runs do not isolate a quota effect.

## Dated reuse

The client adapters, tool protocol and sampling defaults carry forward. The [3.5.0 report](../../QUALIFICATION_3.5.0.md#clients-and-media) records actual Codex, Claude Code, Pi and Open WebUI checks. December 25 image history ran on `1d84dc23786c`, with final client, sampling and coding-map checks on `89b49877a94f`. The [reasoning suite](../../QUALIFICATION_3.5.0.md#reasoning) and the million-token result remain attributed to those earlier runs.

## Container verification

The native environment contained 232 distributions, including SGLang `0.5.24.dev1614+g4ed38adee`. All 231 external package versions match the pinned baseline. The setup and launcher checks passed 350 tests and 377 subtests. Three Compose checks require the Docker Compose CLI and were skipped here. The 22 dependency checks also passed.

The local Linux amd64 build used the same source and tree as the native tests. It took **29m 33.402s** and produced a 16,981,965,376-byte image. The version banner reads `Penny Royal 3.5.1 | source 4ed38adee0`. The [package record](release.json) contains image identity, module hashes and FFmpeg versions.

| Package check | Result |
|---|---|
| Shared external packages | All 217 installed versions matched the native environment |
| Native development tools | 14 omitted from the image |
| Image-specific packages | `types-PyYAML 6.0.12.20260906` |
| SGLang in the image | `0.5.19+g4ed38adee06a`, built from the same source revision |
| Total installed in the image | 219, zero unexplained differences |
| Offline checks | Rust HTTP, Rust cache tree, both W4 samplers, FlashInfer SM120 module, NIXL POSIX, FFmpeg 8.1.4 and both mounted launchers |

### Local image on one RTX PRO 6000

The same image ran each profile with the checkpoint and startup files mounted from the host. Switch time includes stopping the previous process, starting the next one and checking LAN health about once per second. The first two launches started with empty runtime cache directories. These times use a different clock from the native startup table. All times are seconds.

| Model | Cache | Switch to health | Arithmetic | WebM | MP4 | Tools | Vision | Page replay |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Official Nano | fresh | 289.766486 | 31.003590 | 12.879044 | 1.469768 | 3.691411 | 4.633300 | 0.455702 |
| Flash-Next | fresh | 412.306668 | 40.538298 | 21.720529 | 0.661178 | 9.917217 | 5.598829 | 5.158812 |
| Flash-Next | warm | 179.713276 | — | — | — | — | — | 7.198259 |

Both models returned 391 for 17 × 23, used a customer lookup to retrieve order O-9 and $42.50, transcribed the two comments in order and retrieved Juniper from standalone Responses history. They identified red then blue in VP9 WebM and blue then red in H.264 Baseline MP4. NIXL reported direct I/O on both. The fresh launches held 4,453,184 GPU KV tokens on Nano and 1,513,408 on Flash-Next. The warm launch reused the Flash-Next loading plan and all 48 packed-scale files and repeated the page check.

### Hosted image on one RTX PRO 6000

The [GitHub build](https://github.com/jpezzulli/pennyroyal/actions/runs/52075207744) took 1h 36m 44s from workflow start to completion. We pulled the Linux amd64 image anonymously by its [registry digest](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.5.1/docker/pennyroyal/README.md#start-and-verify). Both images used the same revision. Each image matched all 219 expected package versions. The two Rust modules matched byte for byte. The separately compiled W4 samplers and FlashInfer module had different binary hashes. The [package record](release.json) lists all five for each build.

The registry configuration includes the Docker health check. Podman 5.8.11 dropped it on import. We applied its exact command, interval, timeout, start period and retry count at launch. The health check and direct in-container request both passed.

The wizard saved and reloaded the registry digest for both profiles. We intercepted the generated Docker commands and checked that each passed the exact digest once.

Switch and request times below use the same clocks as the local table. Each build started with separate empty writable mounts. Host conditions varied between runs.

| Model | Cache | Switch to health | Arithmetic | WebM | MP4 | Tools | Vision | Page replay |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Official Nano | fresh | 472.269604 | 31.995627 | 12.632777 | 1.002789 | 3.496214 | 5.044333 | 1.401868 |
| Flash-Next | fresh | 503.350123 | 45.919856 | 27.526149 | 0.758170 | 14.312826 | 8.101413 | 7.062458 |
| Flash-Next | warm | 241.987760 | — | — | — | — | — | 10.357723 |

Both hosted profiles passed the same arithmetic, two-tool, image, video, standalone page and direct I/O checks as the local build. The Flash-Next restart reused the same loading plan and all 48 packed-scale files. The cache restore timings above come from the native runs.
