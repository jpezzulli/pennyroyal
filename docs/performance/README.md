# Penny Royal performance and qualification

[Penny Royal](../../README.md) · [Guides](../README.md)

Read the [3.5.3 verification report](../../releases/3.5.3/qualification.md) for the current release. The latest full speed comparison below used 3.5.2. We ran the models separately on one 96 GB RTX PRO 6000 Blackwell.

| Question | Evidence |
| --- | --- |
| How fast is one coding session or a batch of 16? | [LeChonk at 98K](../../RESULTS.md#coding-at-98k) |
| How do the models compare on the same writing jobs? | [Long-form generation](../../RESULTS.md#long-form-writing) |
| How long does the first token take with a cold prompt? | [Cold prefix prefill](../../releases/3.5.2/qualification.md#cold-prefix-prefill) |
| Can I resume after a restart? | [Cache capacity and restore](../../RESULTS.md#kv-capacity-and-restore) |
| What does a million-token request look like? | [Nano retrieval and timing](../../QUALIFICATION_3.5.0.md#long-context) |
| What do other owners see? | [Community reports](../../COMMUNITY-RESULTS.md) |

[Measurement method](../../RESULTS.md#how-we-measure-current-penny-performance) · [Results by version](../../RESULTS.md) · [Release records and JSON](../../releases/README.md) · [Earlier test data](../../evidence/README.md)

## Generation and latency

[3.5.2 qualification](../../releases/3.5.2/qualification.md) · [Machine-readable measurements](../../releases/3.5.2/qualification.json) · [3.5.1 reference](../../releases/3.5.1/qualification.md)

### 3.5.2 on one RTX PRO 6000

**Coding at 98K.** LeChonk averaged [245.88 tok/s for one request, 798.66 across six and 961.85 across eight](../../releases/3.5.2/qualification.md#coding-at-98k). With 16 requests running together, throughput reached **1,261 tok/s** on average and peaked at **1,372 tok/s**. [Full results](../../RESULTS.md#coding-at-98k)

| Concurrency | Aggregate tok/s | Peak tok/s | Median tok/s per stream | Intervals |
|---|---:|---:|---:|---:|
| C10 | 998 | 1,104 | 98–101 | 37 |
| C12 | 1,086 | 1,203 | 92 | 37 |
| C14 | 1,185 | 1,307 | 85–86 | 36 |
| C16 | **1,261** | **1,372** | **79** | 37 |

The concurrent coding requests shared a prefix and reached their 2,048-token output cap. The single-request mean combines one cold prompt with one that reused most of its prefix. [Request settings and timings](../../RESULTS.md#coding-at-98k)

**Long-form writing.** We replayed the same writing requests and seeds on December 27, 2026. Both profiles used fixed W4, xhigh reasoning, 48 GB of HiCache and NIXL FILE. For 3.5.2 we ran official Nano with the 64K coding map and rejection sampling enabled. All 29 requests finished naturally.

| Model | Active requests | 3.5.1 mean tok/s | 3.5.2 mean / peak tok/s | Change | Samples | Median first token |
|---|---:|---:|---:|---:|---:|---:|
| Flash-Next | 1 | 225.84 | 221.48 / 351.51 | -1.93% | 260 | 2.920 s |
| Flash-Next | 6 | 661.44 | 667.95 / 816.39 | +0.98% | 160 | 15.097 s |
| Flash-Next | 7 | 735.33 | 748.99 / 1,006.35 | +1.86% | 139 | 3.174 s |
| Nano | 1 | 196.87 | 207.48 / 306.50 | +5.39% | 231 | 0.250 s |
| Nano | 6 | 646.96 | 683.85 / 833.74 | +5.70% | 137 | 0.708 s |
| Nano | 8 | 759.00 | 805.99 / 1,037.16 | +6.19% | 154 | 0.518 s |

Rates are aggregate over complete intervals while every listed request was generating. Flash-Next loaded kernels during the first concurrent batch. Its warmer 3.5.1 repeats averaged 227.82 and 683.29 tok/s at one and six requests. [Method and timings](../../releases/3.5.2/qualification.md#generation)

**Returning to a 64K conversation.** After GPU eviction, the first token arrived in 0.192 s on Flash-Next and 0.294 s on Nano from RAM. After a restart, disk restores took 4.820 s and 1.426 s to first token. [Hits, edits and concurrent writes](../../releases/3.5.2/qualification.md#cache-recovery)

**Starting with an uncached prompt.** Flash-Next processed 489,921 tokens in 38.237 s and Nano processed 489,874 in 33.759 s. The first token reached the LAN client in 39.868 s and 34.394 s respectively. Both models recovered all three keys. [Both long prefixes](../../releases/3.5.2/qualification.md#cold-prefix-prefill)

### 3.5.1 on one RTX PRO 6000

[Previous writing, image and cache measurements](../../releases/3.5.1/qualification.md) · [3.5.1 JSON](../../releases/3.5.1/qualification.json)

### 3.5.0 reference runs

[Full qualification report](../../QUALIFICATION_3.5.0.md) · [Machine-readable results (JSON)](../../qualification-3.5.0.json)

**Native results · December 24–25, 2026.** We ran each model separately on one 96 GB RTX PRO 6000 Blackwell. Flash-Next uses our OrcaRouter conversion. For Nano we selected the official checkpoint and the 64K coding map. We kept the earlier results with the [original map and sampling settings](../../QUALIFICATION_3.5.0.md#earlier-nano-run).

**Time to finish the same work** depended on both the generation rate and the length of the answers. In the sequential run Nano generated 118,259 tokens to Flash-Next’s 179,685. With three users, Nano finished in 6m 59s and Flash-Next in 10m 20s. Each model uses its own tokenizer. [Scores by problem and turn counts](../../QUALIFICATION_3.5.0.md#reasoning)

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

**Coding with a 98K prefix.** In a separate Nano test with a warm shared prefix, a single request averaged **227.69 tok/s**. At eight simultaneous requests we saw **891.32 tok/s** combined. Each level covers two coding tasks. Some hit their output limit. [Peaks, samples and settings](../../QUALIFICATION_3.5.0.md#coding-with-a-warm-prefix)

In the two long-form tables above, all 18 Flash-Next requests and 19 Nano requests finished normally. The means weight each complete interval by its duration. Concurrent rates count only intervals with every request generating. [Generation and first-token times](../../QUALIFICATION_3.5.0.md#generation) · [Measurement method](../../RESULTS.md#how-we-measure-current-penny-performance)

On the same uncached 489,921-token Flash-Next prompt, the first 3.5 candidate took **4.84–6.10 seconds longer** to process the input than two 3.3 qualification builds. The 3.5 run had a 96 GiB disk quota enabled. The two earlier runs had FILE off. The quota’s effect remains an open question. [Prefill comparison](../../RESULTS.md#flash-next-prefill-slowdown)

For real application workloads, our [December 3 runs on 3.2.0](../../RESULTS.md#decode-rates-native-nextn-mtp-tp1) averaged **264.99 tok/s** over 25 Pi coding turns and **231.78 tok/s** while Open WebUI built a ten-slide presentation. Those rates include reasoning and exclude prefill and time spent running tools.

<a id="validation-suite"></a>
<a id="scope-and-limitations"></a>
<a id="independent-tp2-fp8-validation"></a>

## Qualification

**3.5.3 passed focused checks on native and [Docker](../../releases/3.5.3/qualification.md#hosted-image).** Both profiles started, streamed a correct answer and used a tool result on the next turn. Nano returned valid JSON in all 12 native cases and four container checks. It solved the counting task in all six runs with the budget omitted or set to 4,096. [Results and tight-budget cases](../../releases/3.5.3/qualification.md)

**3.5.2 passed focused native and local container checks.** On one RTX PRO 6000, both models recovered edited and original conversations from RAM and disk and honored per-request thinking budgets. Both ran from the [same local image](../../releases/3.5.2/qualification.md#container-verification), matched their native KV capacity and completed the dependent tool and image checks. CPU and Gloo checks covered two-rank behavior. [Timing tables and limits](../../releases/3.5.2/qualification.md) · [Package status](../../releases/3.5.2/release.json)

**3.5.1 passed focused native and container testing.** We ran both models on the [same hosted image](https://github.com/users/jpezzulli/packages/container/pennyroyal/1852092822) after checking the local build. [Boot and request times](../../releases/3.5.1/qualification.md#container-verification) Both profiles completed the dependent tool and vision checks. We tested cache recovery on one GPU and checked two-rank behavior with CPU and Gloo. [Full timing tables](../../releases/3.5.1/qualification.md) · [Package status](../../releases/3.5.1/release.json)

For 3.5.0 we ran **Codex, Claude Code, Open WebUI and Pi** against both models. Codex and Claude Code recalled a value after we deleted the file they had read. On one Nano request containing a JPEG from Claude Code, Penny counted 2,692 input tokens. On replay it reused 2,688 tokens and processed four new ones.

We restarted each server and replayed a long conversation. Flash-Next recovered **63,872 tokens** from disk and Nano recovered **63,808**. We changed a key halfway through the prompt, checked the new answer and asked for the original again. Both models got both answers right.

The [full qualification report](../../QUALIFICATION_3.5.0.md) covers the eight reasoning problems, tools, media, client versions, cache recovery, failures and reruns. [Download the structured results](../../qualification-3.5.0.json). We ran live client and cache checks on one GPU and checked two-rank startup and cache selection on CPU. [Two-GPU evidence and limits](../../RESULTS.md#configuration-coverage)

<details>
<summary>Earlier Flash-Next qualification</summary>

On 3.3.1 we sent **493,837 tokens and four images** in a single request. Penny recovered all three keys and all four slide titles in order. The two cold runs took 36.13 and 37.26 seconds to first token. Replaying the request reused 493,824 tokens and took 5.15 seconds to first token. [Client and image tests](../../RESULTS.md#penny-royal-331)

On 3.3.0, three long conversations with five images totaled **1.43 million input tokens**. Penny recovered all nine keys and five slide titles on both passes. The second pass reused 1,433,792 tokens from GPU memory.

The full 3.3 suite also covered reasoning, tools, vision, agent workflows and cache recovery from RAM and NVMe. [Results and exceptions by revision](../../RESULTS.md#qualification-by-revision) · [Earlier two-GPU field reports](../../COMMUNITY-RESULTS.md#flash-next-on-two-gpus)

</details>

Our [validation suite](https://github.com/jpezzulli/pennyroyal-validation)
contains the reasoning, tool, image, context, and performance tests.
