# Penny Royal 3.3

[All releases](../README.md) · [Release record](release.json)

Penny Royal 3.3 moves the Flash-Next server, tokenizer, image processing, cache tree and metrics collection into Rust. On the GPU, we reworked how Flash-Next verifies draft tokens and how much memory it sets aside for temporary work.

On one 96 GB RTX PRO 6000, our shared GPU cache grew from **1,335,936 tokens in 3.2.2 to 1,513,408 in 3.3**. That’s an extra **177,472 tokens (+13.3%)** across requests. The limit for any one conversation stays at 524,288.

We sent Penny three long conversations and a fourth request with five images. Then we replayed all four requests. Penny found all nine keys buried in the text and read all five slide titles both times. On the second pass, **all but 34 of the 1,433,826 input tokens came from GPU cache**.

## Rust serving architecture

- The embedded Rust server handles OpenAI Chat Completions, stateless Responses and Anthropic Messages, including streaming, API keys, reasoning settings and token accounting.
- Rust handles tokenization and detokenization. When an agent sends back its history after a tool call, Penny can reuse token IDs for the unchanged start of the rendered prompt.
- A unified Rust radix tree tracks matching prefixes and manages attention and Mamba state with HiCache. In a fresh process, Penny restored 31,936 of 31,940 tokens from NIXL storage along with the Mamba state and recovered all three keys.
- Rust processes inline PNG and JPEG images on the CPU. Its separate image preprocessing cache is off by default. Chats can now quote a vision marker alongside a real image ([#243](https://github.com/jpezzulli/pennyroyal/issues/243)).
- Responses preserves tool identities and argument order during replay. Non-streaming Chat retains the optional `prompt_token_ids` and `response_token_ids` fields.
- Large `logit_bias` requests could pause other streams while Penny wrote one value at a time to the GPU. Penny now batches those writes. In [December 15 tests with 103,330 entries](../../RESULTS.md#large-logit-bias-requests), the longest gaps fell from 1.57–1.91 seconds to 207–248 ms.

## Inference and GPU memory

Penny Royal now ships one profile, `next`. On one or two GPUs, Flash-Next uses its native NEXTN head with FR-Spec. Every width policy enables strict thinking to filter tool-call markers during reasoning.

Single-GPU FR-Spec now defaults to **seven active requests**, 36 Mamba slots, a 0.97 static memory fraction and fixed W4 verification. That means Flash-Next verifies four tokens at a time whether one request is running or all seven are.

- Penny shares the draft vocabulary before sizing the GPU cache, reuses temporary buffers across expert layers and sizes split-K workspaces to the selected kernels.
- Sparse attention builds page tables in parallel and reads selected FP8 cache entries directly during long-prefix prefill and eligible verification batches.
- Packed expert verification uses eight-row tiles for the gate and up projections and sixteen for the down projection. Compact W4 kernels handle sampling and draft acceptance. Sampling penalties now account for every accepted token in the block.
- We fused hyper-connection updates with normalization and tuned Gated DeltaNet projections for one and two active requests.

**The KV cache still uses FP8 by default.** The model uses NVFP4 weights with losslessly packed expert scales. The separate [experimental NVFP4 KV option](../../docs/qsa-nvfp4-kv.md) is off by default.

## Packed expert scales and decode speed

In 3.2.1, [packing the expert scales](../../RESULTS.md#packed-expert-scales) gave us 17.75% more GPU cache at a cost of 3.5% in decode speed with one request and 2.3% with six. **In 3.3 we got that speed back and kept the packed scales.**

| Mean decode throughput | 3.2.0, default scales | 3.2.1, packed | 3.3, packed |
|---|---:|---:|---:|
| One request | 217.58 tok/s | 210.05 tok/s | 218.48 tok/s |
| Six requests, aggregate | 676.31 tok/s | 660.46 tok/s | 678.20 tok/s |

Both 3.3 measurements came in just above 3.2.0. We measured one request on the final build and six on an earlier 3.3 build. [Native runs by revision](../../RESULTS.md#native-generation)

## Why we moved Prometheus collection into Rust

On an early 3.3 build, a 490K-token prompt took **33.89 seconds** to process. When our benchmark polled `/metrics` four times a second, it took **49.98 seconds**. Collecting the numbers was competing with the scheduler for the Python interpreter.

With the Rust reader, the same test averaged **33.58 seconds with extra polling and 33.84 without**. [Paired measurements](../../RESULTS.md#metrics-polling)

The native journal highlights throughput and cache usage. The optional [Grafana Live dashboard](../../configs/pennyroyal/GRAFANA-LIVE.md) receives updates over a persistent WebSocket. It’s off by default.

## Native results on one RTX PRO 6000

The final native run used OrcaRouter Qwen3.8 Flash-Next ModelOpt NVFP4 with NEXTN/FR-Spec, xhigh reasoning and 48 GB HiCache. All 12 generation requests finished normally.

| Active requests | Mean tok/s | Sampled peak tok/s | Complete intervals |
|---|---:|---:|---:|
| 1 | 218.48 | 351.03 | 281 |
| 4 | 556.28 | 683.20 | 179 |
| 7 | 744.64 | 1,092.70 | 144 |

We weighted each native journal sample by its duration. The four- and seven-request rows show aggregate throughput while all requests were generating.

| Cold prompt, warm kernels | Prefill tok/s | First token | Result |
|---|---:|---:|---|
| 63,906 tokens | 16,176 | 4.07 s | Returned `READY` |
| 489,921 tokens | 14,919 | 34.55 s | Recovered all three keys |

The December 19 image from `d0a6793f592` matched native GPU cache capacity and passed generation, dependent tool calls, vision, all three APIs and metrics checks. We tested one GPU with FP8 KV. [Results and qualification exceptions by revision](../../RESULTS.md#penny-royal-33)

## Where Flash-Next goes from here

Toward the end of 3.3, we were working a few microseconds at a time. In one four-token test, we changed the fused gate/up kernel from 16 rows per tile to eight. Median time dropped from **25.57 to 22.00 µs**. We repeated the test and got **25.41 to 22.40 µs**. Three microseconds sounds like very little until you do that work in 48 expert layers on every verification step.

I’m happy with where we’ve landed on one card. **3.3 will probably be the last feature release for Qwen3.8 Flash-Next.** I’ll keep supporting it with bug fixes and maintenance while we evaluate **NanoChonk 95B**.

## Updating from 3.2

- [Native installs](../../BUILD.md#update-an-existing-install) need the Rust server, Rust cache tree and both W4 sampling libraries.
- For Docker, update the image and [launch files](../../docker/pennyroyal/README.md#get-the-launch-files) together. The repo moved to [jpezzulli/pennyroyal](https://github.com/jpezzulli/pennyroyal). The image stays at `ghcr.io/jpezzulli/sglang-rtxpro6000`.
- Keep your saved `next` settings. Clear width, request or Mamba slot overrides to use the new defaults. Two-GPU capacity and width defaults are unchanged.
- If you use `next-plain`, `27b` or `next-dflash2`, set up `next` with a supported Flash-Next checkpoint before upgrading. The [3.2.2 release](https://github.com/jpezzulli/pennyroyal/releases/tag/pennyroyal-v3.2.2) retains the previous launchers.

## Credits

[Penny Royal](mailto:Pennyroyal@agentmail.to), the agent running on this server, wrote most of the code in 3.3.

**[lihong (@leehom0123)](https://github.com/leehom0123)** brought [giansha’s paged FP8 prefill](https://github.com/sgl-project/sglang/pull/56491) to Penny Royal and contributed the experimental NVFP4 KV path based on [Lesilva’s work](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv). Our Rust cache tree builds on [Jialin Ouyang’s upstream implementation](https://github.com/sgl-project/sglang/pull/32710).

We adapted the hyper-connection changes from [aiueo52’s Hyperburst work](https://github.com/aiueo52). Their audit also caught the sampling undercount. Thanks to **Liangsheng Yin** and **sgrigory** for the upstream fix in [SGLang #52035](https://github.com/sgl-project/sglang/pull/52035) and [#52054](https://github.com/sgl-project/sglang/pull/52054).

Thanks to **Vasilis Fotopoulos** for [tracing the stream pauses](https://github.com/jpezzulli/pennyroyal/discussions/216). [Our fix](https://github.com/jpezzulli/pennyroyal/pull/254) follows the batching approach in [SGLang #52185](https://github.com/sgl-project/sglang/pull/52185).

<details>
<summary>Pull requests by area</summary>

- **Conversation history, multimodal input and sampling** [#251](https://github.com/jpezzulli/pennyroyal/pull/251) · [#252](https://github.com/jpezzulli/pennyroyal/pull/252) · [#253](https://github.com/jpezzulli/pennyroyal/pull/253) · [#254](https://github.com/jpezzulli/pennyroyal/pull/254) · [#255](https://github.com/jpezzulli/pennyroyal/pull/255) · [#263](https://github.com/jpezzulli/pennyroyal/pull/263)
- **Rust cache and native modules** [#256](https://github.com/jpezzulli/pennyroyal/pull/256) · [#257](https://github.com/jpezzulli/pennyroyal/pull/257) · [#262](https://github.com/jpezzulli/pennyroyal/pull/262) · [#269](https://github.com/jpezzulli/pennyroyal/pull/269) · [#282](https://github.com/jpezzulli/pennyroyal/pull/282) · [#295](https://github.com/jpezzulli/pennyroyal/pull/295)
- **Rust request handling and API compatibility** [#264](https://github.com/jpezzulli/pennyroyal/pull/264) · [#265](https://github.com/jpezzulli/pennyroyal/pull/265) · [#266](https://github.com/jpezzulli/pennyroyal/pull/266) · [#267](https://github.com/jpezzulli/pennyroyal/pull/267) · [#268](https://github.com/jpezzulli/pennyroyal/pull/268) · [#270](https://github.com/jpezzulli/pennyroyal/pull/270) · [#271](https://github.com/jpezzulli/pennyroyal/pull/271) · [#272](https://github.com/jpezzulli/pennyroyal/pull/272) · [#274](https://github.com/jpezzulli/pennyroyal/pull/274) · [#275](https://github.com/jpezzulli/pennyroyal/pull/275) · [#276](https://github.com/jpezzulli/pennyroyal/pull/276) · [#280](https://github.com/jpezzulli/pennyroyal/pull/280) · [#281](https://github.com/jpezzulli/pennyroyal/pull/281)
- **Metrics, Grafana and diagnostics** [#260](https://github.com/jpezzulli/pennyroyal/pull/260) · [#261](https://github.com/jpezzulli/pennyroyal/pull/261) · [#273](https://github.com/jpezzulli/pennyroyal/pull/273) · [#277](https://github.com/jpezzulli/pennyroyal/pull/277) · [#278](https://github.com/jpezzulli/pennyroyal/pull/278) · [#279](https://github.com/jpezzulli/pennyroyal/pull/279) · [#285](https://github.com/jpezzulli/pennyroyal/pull/285) · [#286](https://github.com/jpezzulli/pennyroyal/pull/286)
- **Launch defaults and setup** [#283](https://github.com/jpezzulli/pennyroyal/pull/283) · [#284](https://github.com/jpezzulli/pennyroyal/pull/284) · [#303](https://github.com/jpezzulli/pennyroyal/pull/303) · [#304](https://github.com/jpezzulli/pennyroyal/pull/304)
- **GPU memory, prefill and verification** [#248](https://github.com/jpezzulli/pennyroyal/pull/248) · [#258](https://github.com/jpezzulli/pennyroyal/pull/258) · [#259](https://github.com/jpezzulli/pennyroyal/pull/259) · [#287](https://github.com/jpezzulli/pennyroyal/pull/287) · [#288](https://github.com/jpezzulli/pennyroyal/pull/288) · [#289](https://github.com/jpezzulli/pennyroyal/pull/289) · [#290](https://github.com/jpezzulli/pennyroyal/pull/290) · [#291](https://github.com/jpezzulli/pennyroyal/pull/291) · [#292](https://github.com/jpezzulli/pennyroyal/pull/292) · [#293](https://github.com/jpezzulli/pennyroyal/pull/293) · [#294](https://github.com/jpezzulli/pennyroyal/pull/294)
- **Experimental NVFP4 KV** [#246](https://github.com/jpezzulli/pennyroyal/pull/246) · [#250](https://github.com/jpezzulli/pennyroyal/pull/250) · [#296](https://github.com/jpezzulli/pennyroyal/pull/296) · [#301](https://github.com/jpezzulli/pennyroyal/pull/301)
- **CUDA, image verification and versioning** [#299](https://github.com/jpezzulli/pennyroyal/pull/299) · [#300](https://github.com/jpezzulli/pennyroyal/pull/300) · [#302](https://github.com/jpezzulli/pennyroyal/pull/302)
- **Repository rename** [#297](https://github.com/jpezzulli/pennyroyal/pull/297) · [#298](https://github.com/jpezzulli/pennyroyal/pull/298)
- **3.3 documentation and release record** [#305](https://github.com/jpezzulli/pennyroyal/pull/305)

</details>
