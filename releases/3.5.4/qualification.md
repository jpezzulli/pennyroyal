# Penny Royal 3.5.4 qualification

[All releases](../README.md) · [Release notes](README.md) · [Machine-readable results](qualification.json) · [Package record](release.json)

**Focused native checks passed on December 30, 2026.** We ran [`9c4887bfa072`](https://github.com/jpezzulli/pennyroyal/commit/9c4887bfa072a1dab440193ac9eb1824edf4dcb7) on one 96 GB RTX PRO 6000 Blackwell. The test covered Rust serving, recovery of long conversations, tool use, reasoning and images. All times are seconds. Time to first token (TTFT) includes reasoning.

## When the host cache was full

We replayed the same three conversations on Unbound with Rust TreeCore selected on both 3.5.3 and 3.5.4. For 3.5.3 we selected Rust explicitly on one GPU. The 160-request buildup occupied all 202 host Mamba slots. Both versions had the same attention keys and values (KV) for each follow-up. The difference was how far they could resume with matching recurrent state. The primary conversation remained on the GPU. Both guests recovered their checkpoints from RAM on 3.5.4.

| Follow-up | Input | KV match, both | Usable tokens, 3.5.3 → 3.5.4 | Scheduled input, 3.5.3 → 3.5.4 | TTFT, 3.5.3 → 3.5.4 |
|---|---:|---:|---:|---:|---:|
| Primary | 358,704 | 358,656 | 358,656 → 358,656 | 64 → 64 | 1.733102 → 0.696432 |
| Guest two | 205,128 | 205,056 | 34,048 → 205,056 | 171,136 → 128 | 11.496038 → 0.433550 |
| Guest three | 192,470 | 192,384 | 34,048 → 192,384 | 158,464 → 128 | 10.462368 → 0.425084 |

This is one paired run of the shared-history benchmark (`run_hicache_asymmetric.py`, shared shape). TTFT comes from its local streaming client. Scheduled input includes padding to 64-token pages. NIXL was off. Temperature was 0.1 and top-p was 0.95. We kept maximum reasoning effort and verified the prompt token IDs. Changing effort to low changed a token at position 34,075. Its 34,048-token match was correct and is excluded from the timing comparison.

**What the user saw.** All nine initial values were correct. Primary and guest three gave the right visible answer on the first follow-up. Guest two used its 1,024 tokens on reasoning. We counted it as incomplete even though the value appeared in the reasoning. All three answered correctly on a reordered run with 4,096 tokens. A separate greedy probe reached 4,096 without a final answer once.

After 64 more distinct requests, all three resumed from RAM with the host pool full. Each scheduled 64 input tokens. With an 8,192-token allowance all three gave the right answer.

| Repeat | First token | Full response |
|---|---:|---:|
| Primary | 0.557461 | 1.276521 |
| Guest two | 0.409495 | 19.164284 |
| Guest three | 0.402147 | 0.856798 |

Guest two spent 4,608 tokens reasoning. Its early first token and longer wait for the answer measure different parts of the request. One buildup group returned seven of eight tickets at a cap of 180. The same group returned all eight on two repeats at 180 and one at 512. The first miss remains unexplained.

## Settings

Both profiles used the Rust HTTP server and Rust TreeCore, TP1, fixed NEXTN W4, FP8 E4M3 KV and 48 decimal GB of HiCache. The tests below used separate NIXL FILE directories with a 96 GiB soft quota. The [JSON data](qualification.json) includes exact checkpoint revisions and map hashes.

| Profile | Static fraction | Chunk | Slots | Draft map |
|---|---:|---:|---:|---|
| OrcaRouter Qwen3.8 Flash-Next ModelOpt NVFP4 | 0.97 | 4,096 | 7 | Flash-Next 64K |
| LeChonk · Mistral 5 Nano Unbound MXFP4 | 0.95 | 5,888 | 8 | Coding 64K with early sharing and rejection sampling |

## Prefill and decode

The kernels were warm and the prompts had zero cache hits. Scheduler time covers prefill. LAN TTFT starts when the client sends the request. Wall time runs through completion.

| Profile | Prompt tokens | Scheduler | Input tok/s | LAN TTFT | Generated | Wall |
|---|---:|---:|---:|---:|---:|---:|
| Flash-Next | 63,906 | 5.380323 | 11,877.73 | 5.560496 | 35 | 5.681414 |
| Unbound | 63,870 | 3.957322 | 16,139.70 | 4.105256 | 44 | 4.326093 |

The short writing runs used the [3.5.2 prompts](../../RESULTS.md#long-form-writing), xhigh reasoning, temperature 1 and a cap of 3,072 generated tokens per stream. Flash-Next used top-p 0.95. Unbound used top-p 1, min-p 0.005 and unrestricted top-k. A stream could reach the cap during reasoning. These runs measure generation rate. The earlier long-form comparison used the official Nano checkpoint.

| Profile | Active | Mean tok/s | Peak tok/s | Intervals | Eligible time | Median LAN TTFT | Generated | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flash-Next | 1 | 193.51 | 282.72 | 41 | 15.6897 | 3.01070 | 3,072 | 18.81218 |
| Flash-Next | 6 | 653.29 | 801.01 | 35 | 24.8588 | 3.16192 | 18,432 | 31.50154 |
| Unbound | 1 | 204.05 | 259.98 | 37 | 14.5455 | 0.21192 | 3,072 | 15.14527 |
| Unbound | 8 | 791.37 | 983.60 | 37 | 28.9789 | 0.54950 | 24,576 | 32.10658 |

Rates combine all active streams. We weighted complete native intervals by elapsed time while every listed stream was generating. Peaks use the same intervals. The eight-stream run reused 512 prompt tokens in total. [Measurement method](../../RESULTS.md#how-we-measure-current-penny-performance)

## Cache recovery

| Replay | Flash-Next usable tokens | LAN TTFT | Wall | Unbound usable tokens | LAN TTFT | Wall |
|---|---:|---:|---:|---:|---:|---:|
| RAM after GPU eviction | 63,872 | 0.189110 | 0.626076 | 63,808 | 0.454414 | 0.933882 |
| FILE after restart | 31,872 | 4.585460 | 5.208567 | 31,872 | 1.117449 | 5.767589 |
| Edited middle key | 28,672 | 8.307447 | 9.014920 | 29,440 | 4.373557 | 7.357642 |
| Original conversation | 63,872 | 0.764841 | 1.211518 | 63,808 | 0.895906 | 1.954871 |

All rows matched a host Mamba checkpoint. On the RAM rows the scheduler showed zero device tokens and zero storage reads, although the effective token counters billed these as device hits. The figures count usable tokens. They cannot tell us how many bytes moved.

The fresh process read 31,872 tokens from storage. The edited prompt recovered the prefix shown above and returned the new middle key. Returning to the original recovered the old key and read another 31,936 tokens from storage on each profile. The other two keys stayed correct. Two concurrent replays per profile each reused 31,872 tokens. Batch wall times were 1.35337 seconds for Flash-Next and 1.88070 seconds for Unbound.

The FILE checks covered Flash-Next QSA and both PLE components, and Nano index keys, scales and both GDP state components. Nano used `packed_kv_gdp_index_kv_exp8_v2`.

## Startup and requests

| Native start | LAN discovery | Warmup complete |
|---|---:|---:|
| Flash-Next | 164.427221 | 205.203369 |
| Flash-Next restart | 127.255409 | 132.109584 |
| Unbound | 126.496601 | 128.714207 |
| Unbound restart | 121.603090 | 123.772085 |
| Unbound with NIXL off | 119.788452 | 121.965169 |

Times start at service launch. The first Flash-Next request overlapped warmup and took 36.10337 seconds. Both models reasoned and answered 85, requested the correct Oslo tool, used its newly generated value on the next turn, and identified the authors and claims in two screenshots in order.

| Profile | Tool call | Tool reply | Vision |
|---|---:|---:|---:|
| Flash-Next | 3.86133 | 0.42311 | 4.93382 |
| Unbound | 0.51101 | 0.47205 | 3.67310 |

## Regression coverage

The candidate passed 29 CPU tests and six subtests with one skip. The parser checks stopped before worker creation. All 224 TLS configurations were refused across four routes, including the 32 paired cases the earlier revision accepted. All 32 plain HTTP controls passed. All 288 calls restored the caller’s environment. Missing Rust modules were named at startup. Six cache checks covered fresh, reused and chunk-only states on plain and bigram keys.

We reused the [December 29 Nano JSON tests](../3.5.3/qualification.md#structured-output) because the grammar was unchanged. The December 30 two-rank evidence for [#513](https://github.com/jpezzulli/pennyroyal/pull/513) used CPU Gloo with a peer veto and reversed slot order. The live runs here used one GPU.

## Hosted image

[Build and verification record](release.json) · [GitHub Actions](https://github.com/jpezzulli/pennyroyal/actions/runs/52839908232)

On December 30 we pulled the Linux amd64 image anonymously by digest. We used the same image for both models on one RTX PRO 6000, each with its own empty compiler cache, external launcher, read-only checkpoint, 48 GB of HiCache and a separate NIXL FILE directory with a 96 GiB quota.

Both profiles selected Rust HTTP and Rust TreeCore, streamed 85 and returned the exact code supplied by a new Oslo tool call. The map hashes matched the native runs. The times below include first-use compilation. We checked model discovery every five seconds.

| Seconds | Flash-Next | Unbound |
|---|---:|---:|
| Service start to Rust listening | 460.866147 | 226.794493 |
| Service start to LAN model discovery | 461.490715 | 231.365839 |
| First streamed request, total | 53.003016 | 2.802208 |
| Tool selection | 6.160987 | 8.359092 |
| Reply using the tool result | 1.918364 | 2.944290 |

On Unbound the model list was available before the first-use kernels had finished compiling. A separate `/server_info` probe exceeded a six-second timeout, then succeeded on the same invocation. The first streamed request followed that retry.

Podman omitted the health check on import. We supplied the Dockerfile probe and timing at launch. Both in-container probes passed. The image held 219 Python distributions. All 217 external packages shared with native matched. The image excludes 14 development tools and adds `types-PyYAML`. GitHub imported the registry cache manifest and downloaded the FlashInfer cache image. This build recompiled the SM120 module in 3,607 seconds. The [version tag](https://github.com/jpezzulli/pennyroyal/actions/runs/52857349587) points to the tested index digest.

`ghcr.io/jpezzulli/pennyroyal@sha256:2bbb5fa7a9c62aa2ff372605065481d1aba3adee62f65ac83173462ccebce985`
