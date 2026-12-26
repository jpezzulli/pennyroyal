# Penny Royal 3.5.0 qualification

**December 24–25, 2026 · Native · One 96 GB RTX PRO 6000 Blackwell**

[Structured results (JSON)](qualification-3.5.0.json) · [Performance history](RESULTS.md#penny-royal-350) · [Build and package record](release-3.5.0.json)

These are the measured runs behind the [README](README.md#performance). Each model ran the same reasoning problems and long-form generation workloads. The separate Nano coding tests used a shared input prefix and different output limits.

**Native qualification passed on [`89b49877a94f`](https://github.com/jpezzulli/pennyroyal/commit/89b49877a94fa88b3561770e99c9be961df8723a).** We ran both models on the same card, one at a time. Both repeated the client, sampling and cache checks on December 25. Nano also repeated the performance, tools and reasoning suites with the coding map. The Flash-Next throughput, full reasoning and tool results come from the December 24 run on `bb950072a3fc`. [Revisions and checks](#revisions-and-checks) gives the scope of each run.

[Settings](#settings) · [Generation](#generation) · [Long context](#long-context) · [Reasoning](#reasoning) · [Tools](#tools) · [Cache reuse](#cache-reuse) · [Clients and media](#clients-and-media) · [Revisions and checks](#revisions-and-checks) · [Container verification](#container-verification)

## Settings

Both native runs used the Rust HTTP server, CPU media processing, xhigh reasoning, automatic GPU KV sizing, FP8 E4M3 KV, native NEXTN with fixed four-position verification, HiCache and NIXL FILE. We started one model at a time. The GPU KV capacity is shared by all active requests. The context limit applies to a single request, including the answer.

| Measurement | Flash-Next | LeChonk Nano |
| --- | ---: | ---: |
| Checkpoint | OrcaRouter Qwen3.8 Flash-Next | Mistral 5 Nano 95B A7B, official MXFP4 |
| Experts | ModelOpt NVFP4, packed scales | MXFP4, MXFP8 expert prefill |
| Sparse attention | QSA | B12x indexer |
| Prefix tree | Rust TreeCore | Python UnifiedTreeCore |
| Draft vocabulary | 65,536, Flash-Next map | 65,536, coding map |
| Context limit | 524,288 | 1,048,576 |
| Shared GPU KV tokens | 1,513,408 | 4,453,184 |
| Request slots | 7 | 8 |
| Device Mamba slots | 36 | 40 |
| Host Mamba slots | 193 | 215 |
| Host cache in these tests | 48 GB | 48 GB |
| Host cache default on one GPU | 32 GB | 48 GB |
| Disk tier default | On | Off |
| Prefill chunk, tokens | 4,096 | 5,888 |
| Static GPU memory fraction | 0.97 | 0.95 |
| Captured batch sizes | 1–7 | 1–8 |

The Nano measurements use [Mistral’s original checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). [Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) uses the same recipe. Flash-Next retained its own FR-Spec map.

### Nano coding map

The official run used the [coding-optimized FR-Spec map from #440](https://github.com/jpezzulli/pennyroyal/pull/440). We [built it](scripts/pennyroyal/frspec/README.md#coding-map) with `--variant coding` and selected it at launch with `--speculative-token-map /path/to/lechonk-coding-64k.pt`. The builder defaults to the original map. The launcher uses the full vocabulary unless given a map.

| Check | Verified value |
|---|---|
| Unique token IDs | 65,536 |
| File SHA-256 | `7ce8d169407acbfb77357ddfade7252b9254507d1bf381ec35fce1c56cc7743f` |
| Ordered-ID SHA-256 | `9d2b42a59017c5c2d9a4fe364e50cbc21fa85aa703f1ebc873c2bb88305a18bb` |
| Worker and FILE identity | Both matched the selected map |

The digest of the ordered IDs lets us compare maps even if two PyTorch versions serialize them differently.

## Generation

The long-form runs used temperature 1, xhigh reasoning and an output limit of 32,768 tokens per request. Flash-Next used top-p 0.95. Nano used top-p 1, min-p 0.005 and unrestricted top-k. All 18 Flash-Next and 19 Nano requests stopped naturally.

| Model | Active requests | Mean tok/s | Peak tok/s | Intervals | Median TTFT | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash-Next | 1 | 208.46 | 323.44 | 197 | 0.243 s | 15,884 |
| Flash-Next | 4 | 548.77 | 681.96 | 147 | 0.768 s | 67,026 |
| Flash-Next | 6 | 678.97 | 1,077.52 | 160 | 0.876 s | 91,236 |
| Flash-Next | 7 | 758.43 | 934.07 | 130 | 0.439 s | 108,870 |
| Nano | 1 | 184.31 | 262.40 | 159 | 0.189 s | 12,663 |
| Nano | 4 | 497.81 | 686.21 | 162 | 0.196 s | 56,530 |
| Nano | 6 | 627.97 | 781.99 | 143 | 0.539 s | 85,302 |
| Nano | 8 | 735.77 | 946.48 | 170 | 0.550 s | 128,937 |

Mean and peak are the elapsed-weighted mean and highest sample of native SGLang generation rates. Each interval has the stated number of requests generating throughout. Rates at higher concurrency are the sum across those requests. Warmup, prefill, fill, drain and partial intervals are excluded. Output tokens count the complete responses. Time to first token (TTFT) is measured at the client, including the first reasoning token. [Measurement method](RESULTS.md#how-we-measure-current-penny-performance)

## Long context

The kernels were warm and all prompts had zero cache hits. The server’s usage record gives the actual input length. Native prefill is the change in the scheduler’s `prefill_forward` timer. Each request increased the count by one. The client clock also includes request handling and transport.

| Model | Input tokens | Native prefill | Input tok/s | LAN TTFT |
| --- | ---: | ---: | ---: | ---: |
| Flash-Next | 63,906 | 5.223 s | 12,236.58 | 5.457 s |
| Flash-Next | 489,921 | 38.936 s | 12,582.71 | 40.427 s |
| Nano | 63,870 | 3.992 s | 15,999.35 | 4.133 s |
| Nano | 489,874 | 33.983 s | 14,415.22 | 34.602 s |
| Nano | 1,000,000 | 82.976 s | 12,051.67 | 84.058 s |

Both 64K prompts returned the readiness marker. Both 490K prompts recovered all three keys. Nano also retrieved all three from **1,000,000 uncached tokens**. It spent 82.976 seconds in native prefill. The server recorded the first token at 83.475 seconds and the LAN client at 84.058 seconds. The response stopped naturally after 208 tokens, including 178 reasoning tokens.

### Flash-Next comparison

On `bb950072a3fc`, NIXL FILE was enabled with a 96 GiB quota. The same 489,921-token text request took 32.838 and 34.095 seconds of server prefill in two 3.3 qualification builds. It took 38.936 seconds on the first 3.5 candidate. The older runs had FILE off. The quota and storage settings changed together. Two stretches of slower batches accounted for 5.29 of the 6.10 extra seconds against the faster baseline. The logs show the timing of the slow batches. They leave the cause open. The 3.3.1 four-slide request was a different workload. [Comparison and settings](RESULTS.md#flash-next-prefill-slowdown)

## Reasoning

The same eight problems ran sequentially and on a three-user schedule. The correction case had a second turn. Each run had nine measured turns, all ending naturally. Grading was blind to runtime identity, timing and token counts.

| Problem | Flash sequential | Flash 3 users | Nano sequential | Nano 3 users |
| --- | ---: | ---: | ---: | ---: |
| C1 · Tunnel latency diagnosis | 100.00 | 97.83 | 98.10 | 98.91 |
| C2 · Authoritative event ordering | 100.00 | 97.28 | 100.00 | 100.00 |
| C3 · Production optimization | 100.00 | 100.00 | 100.00 | 100.00 |
| C4 · Constrained scheduling | 93.48 | 100.00 | 100.00 | 100.00 |
| C5 · Transaction implementation review | 86.96 | 89.67 | 91.03 | 98.10 |
| C6 · Release decision | 97.28 | 100.00 | 100.00 | 100.00 |
| C7 · Conditional probability | 96.74 | 100.00 | 100.00 | 100.00 |
| C8 · Multi-turn correction | 84.50 | 96.50 | 99.00 | 100.00 |
| **Weighted score / 100** | **95.14** | **97.55** | **98.335** | **99.58** |

| Model | Schedule | Generated tokens | Elapsed | Natural stops | Confirmed loops |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flash-Next | Sequential | 179,685 | 836.3 s | 9/9 | 0 |
| Flash-Next | Three users | 162,419 | 619.9 s | 9/9 | 0 |
| Nano | Sequential | 118,259 | 558.8 s | 9/9 | 0 |
| Nano | Three users | 119,989 | 418.8 s | 9/9 | 0 |

Nano finished the sequential schedule **277.494 seconds sooner** (33.2%) and the three-user schedule **201.116 seconds sooner** (32.4%). The weighted sequential score of 98.335 rounds to 98.34 in the README.

Elapsed time runs from the first measured start to the last completion. The score rewards correct answers and successful corrections. Extended reasoning, rechecking, repeated derivations and alternative approaches carry no penalty. A loop requires concrete evidence. Length, token count, repetition or similarity alone cannot establish one.

Flash-Next missed a duplicate-transfer race and lost points on assumptions, confidence estimates and transaction handling. Nano made assumptions about TCP maximum segment size and the first turn of the correction case. One schedule omitted the concurrent duplicate-transfer race. Its transaction answer needed a more precise representation of invalid amounts. Both received full revision-quality credit. The two models use different tokenizers, so elapsed time and generated tokens answer different questions.

### Sampling on Nano

The shipped model defaults correspond to **arm C**, temperature 1, top-p 1 and min-p 0.005. We ran the coding map in all three arms, in order C, A, B. Each started with an empty disk namespace. We matched 90 inputs per arm across reasoning and coding after removing the two varied settings and excluding generated replies from follow-up comparisons. Each reasoning schedule ran once per arm. Every one of the 54 measured responses stopped naturally.

| Run | Top-p | Min-p | Sequential score · elapsed · tokens | Three-user score · elapsed · tokens | Automatic tools |
|---|---:|---:|---|---|---:|
| A | 0.95 | 0 | 99.8 · 594.17 s · 127,885 | 35 (capped from 96.8) · 617.36 s · 172,414 | 26/30 |
| B | 1 | 0 | 99.6 · 597.61 s · 126,099 | 99.73 · 436.59 s · 126,816 | 25/30 |
| **C · default** | 1 | 0.005 | 98.335 · 558.84 s · 118,259 | 99.58 · 418.77 s · 119,989 | 26/30 |

**Why A scored 35.** In the three-user run, the C5 answer rejected an invalid transfer amount before recording the request ID. A retry could therefore reuse that ID with a different amount. This triggered the grading rule that caps the score at 35. The answer finished naturally. B’s explanation of rejected requests was conditional but included the rule covering every outcome. C recorded the ID before validation.

### Generation during reasoning

These native rates come from the same reasoning runs as the scores. During the three-user schedule the number actively generating varied. Each cell in the first table gives mean / sampled peak tok/s for that active count. Interval counts are available here only for Nano’s sequential run.

| Phase | Flash-Next | Nano · C |
|---|---:|---:|
| Sequential C1 | 215.54 / 368.34 | 212.32 / 346.04 |
| Three-user run, C3 | 454.60 / 638.75 | 467.49 / 612.25 |
| Three-user run, C2 | 365.41 / 517.45 | 368.65 / 472.49 |
| Three-user run, C1 | 214.58 / 373.32 | 210.64 / 322.90 |

Each Nano sampling arm also has a sequential interval summary.

| Nano run | Mean tok/s | Sampled peak tok/s | Intervals |
|---|---:|---:|---:|
| A | 216.09 | 341.36 | 1430 |
| B | 211.52 | 357.17 | 1456 |
| C | 212.32 | 346.04 | 1354 |

### Coding with a warm prefix

We ran two coding tasks at each concurrency with about 98K tokens of shared input. The limit per stream was 8,192 tokens at one active request and 2,048 at higher concurrency. The second single-request task hit its limit in all three arms. These capped tests measure throughput only. They do not establish completion quality.

**Coding run C.** Each round proposes three tokens. Emitted tokens include the bonus or replacement token. Round timings and draft acceptance are estimates from rounded scheduler samples. Each interval spans 40 forward steps.

| Active | Mean tok/s | Peak tok/s | Intervals | Accepted drafts | Emitted per round | ms per round |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 227.69 | 350.24 | 157 | 47.8% | 2.435 | 10.70 |
| 2 | 385.68 | 543.46 | 38 | 48.1% | 2.442 | 12.66 |
| 3 | 488.87 | 619.91 | 37 | 46.6% | 2.400 | 14.73 |
| 4 | 600.91 | 688.84 | 38 | 46.9% | 2.405 | 16.01 |
| 5 | 680.34 | 809.30 | 40 | 46.3% | 2.392 | 17.57 |
| 6 | 760.31 | 846.97 | 38 | 46.6% | 2.397 | 18.91 |
| 7 | 833.72 | 923.78 | 40 | 47.1% | 2.411 | 20.25 |
| 8 | 891.32 | 1,004.31 | 38 | 46.7% | 2.399 | 21.54 |

**All three arms.** Each cell gives the aggregate native mean / sampled peak tok/s (number of complete intervals). A and B peaks were recorded to one decimal place. These tasks used a warm prefix. The [long-form test](#generation) had a different workload and budget.

| Active | A | B | C |
|---:|---:|---:|---:|
| 1 | 226.09 / 345.4 (165) | 225.17 / 337.5 (162) | 227.69 / 350.24 (157) |
| 2 | 392.99 / 467.8 (38) | 380.77 / 493.3 (40) | 385.68 / 543.46 (38) |
| 3 | 507.85 / 599.2 (39) | 500.38 / 654.9 (39) | 488.87 / 619.91 (37) |
| 4 | 609.46 / 713.3 (38) | 591.16 / 740.3 (38) | 600.91 / 688.84 (38) |
| 5 | 702.05 / 788.3 (39) | 698.61 / 786.7 (38) | 680.34 / 809.30 (40) |
| 6 | 771.60 / 926.6 (39) | 779.51 / 915.6 (37) | 760.31 / 846.97 (38) |
| 7 | 827.79 / 940.6 (38) | 813.56 / 924.8 (39) | 833.72 / 923.78 (40) |
| 8 | 905.96 / 1,032.4 (37) | 898.67 / 1,058.7 (38) | 891.32 / 1,004.31 (38) |

The first single-user task finished in 36.91, 35.29 and 33.55 seconds in A, B and C respectively. At eight active requests, the means of the two median LAN TTFTs were 0.912, 1.008 and 0.880 seconds. The [structured data](qualification-3.5.0.json) includes all three arms’ draft acceptance and round timing estimates.

### Earlier Nano run

On December 24, [`aa1461069eab`](https://github.com/jpezzulli/pennyroyal/commit/aa1461069eab5dd1cdbc8cd055964cfe0eed62b1) used the [original 64K map](scripts/pennyroyal/frspec/README.md#original-map) and top-p 0.95. Sequential and three-user scores were **98.62** and **98.95**. Long-form generation averaged 181.27 tok/s at one request (264.08 peak, 191 intervals) and 735.39 tok/s at eight (877.46 peak, 147 intervals). The million-token prompt reached the LAN client in 85.298 seconds after 84.088 seconds of prefill. A separate 994,979-token Tekken adaptation retrieved the key and answered the arithmetic follow-up. The [JSON record](qualification-3.5.0.json) preserves the full earlier tables. The comparison covers changes to the runtime, map and sampling together.

## Tools

| Measurement | Flash-Next | LeChonk Nano |
| --- | ---: | ---: |
| Parseable arguments | 30/30 | 30/30 |
| Exact tool choice and arguments | 29/30 | 29/30 |
| Automatic score | 25/30 | 26/30 |
| Runtime errors | 0 | 0 |
| Workflow turns | 6/6 | 6/6 |
| Workflow calls | 5/5 | 5/5 |
| Workflow elapsed | 16.32 s | 4.93 s |

Both agents created a release note, inspected it, corrected a defect and passed final inspection. Cross-turn tool IDs were distinct and responses were associated with their calls.

**Why the automatic checks fell short.** Each model spelled out two dates instead of using ISO format. Flash-Next rejected February 30 twice and Nano once without the expected word `invalid`. In C13 the mock returned budget information for a schedule request. Flash-Next identified the missing evidence. Nano tried again and still got budget data. The December 24 Nano retry reached its generation limit. The December 25 retry stopped naturally. Neither model passed the automatic gate.

**Natural-decode control.** The scorer read `token_ids` and reported zero for each run. Both native responses contained 3,072 IDs under `response_token_ids`. The automated check remains failed.

## Cache reuse

All rows below use [`89b49877a94f`](https://github.com/jpezzulli/pennyroyal/commit/89b49877a94fa88b3561770e99c9be961df8723a). Each restore returned the expected keys. The original fork remained usable after we edited the middle of the prompt.

| Observation | Flash-Next | LeChonk Nano |
|---|---:|---:|
| Archive input | 63,911 | 63,863 |
| First request in the RAM test · LAN TTFT | 9.519 s | 4.156 s |
| GPU tokens reused · LAN TTFT | 63,872 · 0.238 s | 63,808 · 0.280 s |
| RAM tokens restored with recurrent state · TTFT | 63,872 · 0.276 s | 63,808 · 0.275 s |
| FILE after restart · LAN TTFT | 63,872 · 4.467 s | 63,808 · 1.673 s |
| Edited fork · disk tokens · TTFT | 28,672 · 3.964 s | 29,440 · 2.699 s |
| Original fork · additional disk tokens · TTFT | 31,936 · 0.667 s | 31,936 · 0.820 s |

We checked the scheduler before it readmitted restored pages to the GPU. In the RAM cases it recorded zero device hits, the host counts above and a Mamba state hit. Later usage fields can count those tokens as device hits. Another client overlapped the Flash-Next archive prime, so we exclude that request from cold-speed comparisons.

### Concurrent reads and writes

| Client time to first token | Flash-Next | LeChonk Nano |
|---|---:|---:|
| Reader alone, 31,872 tokens from FILE | 0.560 s | 0.731 s |
| Writer alone | 7.224 s | 3.907 s |
| Paired reader / writer | 2.266 / 2.269 s | 2.499 / 2.502 s |

The paired runs prefetched 31,872 tokens. We verified 498 refreshed file timestamps on each model. A second Nano pair with disk counters attached to the device returned first tokens in 2.319 / 2.316 seconds. Device counters including settling time covered 204.12 MiB read and 388.95 MiB written for Nano, and 486.2 MiB read and 1,019.33 MiB written for Flash-Next. These are single observations including other system activity. The timings cover the whole request, including cache work.

## Clients and media

We used the real clients against both native servers on December 25.

| Client | Verified on both models |
| --- | --- |
| Codex 0.180.0 | Streaming, shell result, resume, standalone and interleaved page history, local and page images |
| Claude Code 2.1.353 | Text and JPEG Read, adaptive thinking, tool replies, resume and recall after file deletion |
| Open WebUI 0.14.0 | Streaming and a follow-up that recalled the first answer |
| Pi 1.8.0 | Read with a fresh value on each model, verified in separate CLI sessions |

Both models passed spatial checks, reversed two-image order and the MP4 color sequence. Flash-Next used frame pairs. Nano used ordered timestamped stills. These runs used CPU preprocessing. Video in Chat Completions ignores audio.

Nano matched two reversed tool results with an interleaved standalone page in both color orders. Missing, duplicated and wrong IDs for real tool replies returned HTTP 400. Tekken v15 still renders result blocks without ID labels. In the earlier December 25 five-marker history replay, a 4,096-token budget ran out. A repeat with 16,384 available recovered all five markers and used 4,038 tokens, including 4,005 reasoning tokens.

**Sampling across APIs.** For each model we sent 36 requests, covering Chat Completions, Responses and Messages in streaming and non-streaming modes. Omission, null min-p, explicit 0.005, explicit zero and custom values passed. A malformed min-p object returned HTTP 400 before generation. Separate CPU checks traced the effective values into the scheduler. The HTTP responses do not expose internal sampling tensors.

### Messages image counts

On December 25 the cold count from `/v1/messages/count_tokens` matched input usage. On replay, fresh plus cached tokens matched the original count. Scheduler hits were verified. Cache creation was zero. Nano used `--enable-cache-report`.

| Model | JPEG source | Cold input | Fresh on replay | Cached on replay |
| --- | ---: | ---: | ---: | ---: |
| Flash-Next | user | 3,366 | 38 | 3,328 |
| Flash-Next | Read | 3,795 | 19 | 3,776 |
| Nano | user | 2,610 | 50 | 2,560 |
| Nano | Read | 2,692 | 4 | 2,688 |

## Revisions and checks

| Date (ET) | Native revision | Evidence |
| --- | --- | --- |
| 2026-12-24 | [bb950072a3fc](https://github.com/jpezzulli/pennyroyal/commit/bb950072a3fc8adfd886240bfcb771d6965a7a85) | Flash-Next reasoning, tools, performance, media, RAM, Pi and Open WebUI. Earlier disk failure superseded. |
| 2026-12-24 | [aa1461069eab](https://github.com/jpezzulli/pennyroyal/commit/aa1461069eab5dd1cdbc8cd055964cfe0eed62b1) | Both FILE reruns and Nano suite including Pi, Open WebUI and prefill. Earlier page replay failure superseded. |
| 2026-12-24 | [9352058317bc](https://github.com/jpezzulli/pennyroyal/commit/9352058317bcfdea67d4cf68504ec6fce61179fe) | Previous native fix for standalone text page history. December 25 image checks supersede earlier Nano image limitations. |
| 2026-12-25 | [1d84dc23786c](https://github.com/jpezzulli/pennyroyal/commit/1d84dc23786c6c3416a8e4e6740bcc14f4e8a55a) | Native Codex and Claude Code image history, replay and token counts after #431. Earlier Nano HTTP image limitations superseded. |
| 2026-12-25 | [`89b49877a94f`](https://github.com/jpezzulli/pennyroyal/commit/89b49877a94fa88b3561770e99c9be961df8723a) | Final native checks for both models, Nano coding-map qualification, API sampling, cache, tooling and performance as scoped above. |

- [#428](https://github.com/jpezzulli/pennyroyal/pull/428) Partial FILE restore could stop the scheduler on Flash-Next. Full restore and edited and original prefixes passed on both models.
- [#429](https://github.com/jpezzulli/pennyroyal/pull/429) Nano rejected standalone page history on Responses. Text history and strict reply pairing passed.
- [#431](https://github.com/jpezzulli/pennyroyal/pull/431) Nano rejected image history outside Chat Completions. Claude Code JPEG, Codex page images, count_tokens and fresh plus cached input verified on both models.

### Regression and packaging evidence

The groups below overlap and cover different stages of qualification. They should not be added together.

| Check | Result |
|---|---|
| Focused CPU regression | 752 passed, 567 subtests, 31 skips |
| Shared cache CPU checks | 291 passed, 60 subtests |
| Sampling in Rust | 390 in-process route cases and 211 focused Rust tests |
| Final live API controls | 72 passed across both models |
| Nano sampling workload | 54 measured reasoning turns, 90 tool cases and 216 coding requests |
| Setup and packaging | 408 passed, 406 subtests. The three Compose skips passed separately on CLI 5.8.1. |
| Final launcher CPU checks | 135 passed, 186 subtests. Eight native/mounted argument pairs agreed. |
| Revised Rust cache tree | 21 CPU tests plus two subtests. Prefix identity, pinning, victim selection and stale eviction checked against the compiled binding. |
| Rust HTTP server | 587 passed, 2 ignored |
| Rust media | 91 passed |
| Cache parity | 21 passed, 2 subtests |
| Packed expert and bundled B12x device checks | 3 with matched reference mode and 7 with the bundled indexer |
| Native inventory and image pins | 232 distributions checked, 216 unchanged index pins, 219 expected image distributions |
| Packaging QA | 27 passed |
| Earlier setup and guides | 261 passed, 269 subtests, 3 skips, 492 links and 54 shell examples checked |
| Later setup rerun | 265 passed including Compose |

The M4 expert reference left EXTEND mode before comparison. Eleven elements differed, with a maximum absolute difference of 1.0. Both met the numerical tolerance and matched bitwise in the same mode. The peak-memory case passed in isolation. The original combined-process fixture limitations remain open.

The [earlier Flash-Next image](RESULTS.md#flash-next-container-checks-on-december-25) used source `3b36670555c8`. Local and hosted checks covered the order lookup, images, VP9 and H.264 clips, warm restart and streamed page history. The two-model build uses the revised source above. [Package versions and digests](release-3.5.0.json)

### Container verification

We built `89b49877a94f` locally, then pulled the [GitHub build](https://github.com/jpezzulli/pennyroyal/actions/runs/51869235757) by digest. Each image ran both models on one 96 GB RTX PRO 6000 Blackwell. We mounted the checkpoint, startup file and writable caches from the host. The [published image](https://github.com/users/jpezzulli/packages/container/sglang-rtxpro6000/1846147578) uses the same digest.

| Check | Flash-Next | Official Nano |
|---|---|---|
| Host startup file | `start-flash-next-frspec.sh` | `start-lechonk.sh` |
| Automatic GPU KV capacity | 1,513,408 tokens, 7 slots | 4,453,184 tokens, 8 slots |
| Draft map | Flash-Next FR-Spec | Explicit 64K coding map |
| Prefix tree | Rust TreeCore | Python UnifiedTreeCore |
| Local and hosted | Passed | Passed |

Both models looked up a customer and used the returned ID to find order O-9 and its $42.50 total. Both read the top and bottom comments in a screenshot, identified the colors in order in VP9 WebM and H.264 MP4 clips, and recovered a document title from standalone page history in a streamed Responses request. The first local Nano MP4 request returned no final text with greedy sampling and a 2,048-token budget. With the shipped sampling settings it answered in 372 tokens out of 16,384 available.

Flash-Next reused the loading plan and all 48 packed scale files after restarting each image on its original cache mount. Both images matched the expected 219 installed distributions. The registry includes the Docker health check. Podman 5.8.11 dropped it on import, so we supplied the same command and timings to Podman and ran the probe inside the service. [Versions, module hashes and digests](release-3.5.0.json)

### Coverage by topology

Both Nano launchers support two ranks and select Rust TreeCore with a default host budget of 32 GB per rank. Two-rank evidence covers source and CPU behavior. See [two-GPU limits](LIMITATIONS.md#nano-on-two-gpus) for startup, memory headroom, cold metadata and graph coverage. [Community hardware reports](COMMUNITY-RESULTS.md) stay separate.

[Launch either model from the same image](docker/pennyroyal/README.md).
