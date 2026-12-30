# Penny Royal 3.5.2

**LeChonk averaged 245.88 tokens/s on our 98K coding workload** with one request on a single 96 GB RTX PRO 6000. Six concurrent requests delivered 798.66 tokens/s and eight delivered **961.85 tokens/s**. [See the per-run timings](qualification.md#coding-at-98k).

**The optimizations are on by default.** Choose LeChonk and supply your Nano or Heretic checkpoint. Penny ships the 64K coding map, uses fixed W4 with rejection sampling and shares the FP8 draft head before sizing the cache. On our card that left space for **5,047,360 GPU KV tokens** across eight requests, up 13.34% from 3.5.1.

**Running Nano on two GPUs?** If startup sometimes stops at `cudaHostRegister`, 3.5.2 gives the worker that failed a second chance to pin the buffer. Keep your existing host cache budget. If you use disk caching, expect a cold first request after upgrading.

[All releases](../README.md) · [Upgrade](#upgrade) · [Full measurements](qualification.md) · [Results in JSON](qualification.json) · [Package record](release.json)

## A second chance at startup

### [P1][Bug] Retry a failed shared memory registration · [#495](https://github.com/jpezzulli/pennyroyal/pull/495)

On a two-GPU Nano server, one worker could register the shared host cache while its partner failed. Penny used to tear down the pool. Now the successful worker keeps its memory pinned while the other retries the same buffer once, after one second. Both workers confirm success before proceeding. If the retry fails, Penny cleans up and reports the errors.

Thanks to [paulorsjr](https://github.com/paulorsjr) for [the report and reproducer](https://github.com/jpezzulli/pennyroyal/issues/492). All eight initial failures recovered in the standalone two-card probe. We checked both failure orders and cleanup with two CPU processes and simulated CUDA results. [Issue #492](https://github.com/jpezzulli/pennyroyal/issues/492) tracks the two-GPU check from startup through the first answer.

## Speed on one RTX PRO 6000

### Coding at 98K

We measured two 98K coding tasks on the official Nano checkpoint. Single-request rates were 250.82 and 241.48 tokens/s. The first started cold and the second reused 94,208 input tokens. At six and eight requests each stream reused 97,920 tokens and reached its 2,048-token output cap.

| Active requests | Mean tokens/s | Peak tokens/s |
|---|---:|---:|
| 1 | **245.88** | 357.41 |
| 6 | 798.66 | 907.95 |
| 8 | 961.85 | 1,081.55 |

### Long-form writing

We ran the same long-form writing prompts and seeds on each release. The numbers below are tokens per second while all the listed requests were generating. Nano used the official checkpoint, fixed W4, the 64K coding map and **rejection sampling on** in 3.5.2. This compares the whole release with 3.5.1.

| Model | Active requests | 3.5.1 mean | 3.5.2 mean | Change |
|---|---:|---:|---:|---:|
| LeChonk Nano | 1 | 196.87 | 207.48 | +5.39% |
| LeChonk Nano | 6 | 646.96 | 683.85 | +5.70% |
| LeChonk Nano | 8 | 759.00 | 805.99 | +6.19% |
| Flash-Next | 1 | 225.84 | 221.48 | −1.93% |
| Flash-Next | 6 | 661.44 | 667.95 | +0.98% |
| Flash-Next | 7 | 735.33 | 748.99 | +1.86% |

Prompt processing was mixed. Nano read 489,874 uncached tokens in 33.76 seconds, close to 33.72 seconds in 3.5.1. Flash-Next took 2.82 seconds longer on one 490K prompt and 1.34 seconds less on another. [First-token times and warm repeats](qualification.md#cold-prefix-prefill)

## How much more fits in cache

| Shared Nano KV pool | 3.5.1 | 3.5.2 | Extra tokens |
|---|---:|---:|---:|
| GPU | 4,453,184 | **5,047,360** | +594,176 (+13.34%) |
| RAM | 7,232,704 | **7,419,392** | +186,688 (+2.58%) |

Both runs used a 0.95 GPU memory fraction and 48 GB of host cache. With the same 64K conversation, Nano reached the first token in **0.294 s** after a RAM restore and **1.426 s** after a restart and disk restore. Flash-Next held 1,513,408 GPU and 2,591,680 host tokens in the 3.5.2 run. [Restore and branching checks](qualification.md#cache-recovery)

- **[P2][Performance] Size the pool after sharing the vocabulary.** Penny now installs the mapped draft vocabulary before measuring available GPU memory. It also packs the draft output weights in FP8 and keeps logits in FP32. [#494](https://github.com/jpezzulli/pennyroyal/pull/494) · [#496](https://github.com/jpezzulli/pennyroyal/pull/496)
- **[P2][Performance] Store four bytes of KV scales per row instead of sixteen.** Each scale is a power of two, so Penny can recover it exactly from its exponent. This saves space on GPU and in host memory. Nano uses a new disk layout to keep the old and new pages separate. [#497](https://github.com/jpezzulli/pennyroyal/pull/497)
- **[P2][Performance] Do less work between accepted tokens.** Nano sizes its draft planning buffers to the captured batch, computes expert outputs and logits only for rows the draft consumes, and splits the final rejection draw across the GPU. With two GPUs, both workers agree on the mapped proposal before using it. [#487](https://github.com/jpezzulli/pennyroyal/pull/487) · [#489](https://github.com/jpezzulli/pennyroyal/pull/489) · [#490](https://github.com/jpezzulli/pennyroyal/pull/490) · [#491](https://github.com/jpezzulli/pennyroyal/pull/491)

## Conversations, thinking and draft settings

- **[P2][Performance] Start Nano with the measured coding settings.** Native, Docker and guided setup now select the same 64K coding map, share the draft weights before cache sizing and enable rejection sampling at fixed W4. Replace your mounted startup files along with the image. [#498](https://github.com/jpezzulli/pennyroyal/pull/498)
- **[P2][Bug] Both models honor per-request thinking budgets.** For a normal single reasoning block, the thinking budget is a soft target. Closing the block can take another token or two. The total output limit stays firm. Leave room for the answer. [#483](https://github.com/jpezzulli/pennyroyal/pull/483)
- **[P2][Bug] Edit a cached prompt and come back to it.** If the next token changes at a checkpoint, Nano backs up to a valid draft state. Switching draft width alone keeps compatible committed history reusable. [#484](https://github.com/jpezzulli/pennyroyal/pull/484) · [#486](https://github.com/jpezzulli/pennyroyal/pull/486)
- **[Enhancement] Choose a draft width for Nano.** Fixed W4 remains the default. Adaptive NEXTN is available on one or two GPUs. Use fixed W4 for the mapped rejection configuration measured above. [#485](https://github.com/jpezzulli/pennyroyal/pull/485)

## Upgrade

1. Keep your checkpoint. [Rebuild the native HTTP server](../../BUILD.md#from-351) or [refresh the container launch files and image together](../../docker/pennyroyal/README.md#get-the-launch-files). Regenerate saved launchers with the [matching setup tool](../../CONFIGURE.md#update-the-setup-files).
2. On a fresh Nano setup, leave the map field blank to use the bundled coding map. When you edit a saved setup, Enter keeps your selection. Type `clear` at the map prompt to switch back to the bundle. Fixed W4 turns on rejection sampling with either 64K map. If you saved `false`, select `true` to enable it. Leave the GPU token limit unset for automatic sizing.
3. Nano FILE starts a fresh cache under `packed_kv_gdp_index_kv_exp8_v2`. Keep old data separate for rollback. Your client still owns the conversation history.

The coding map builds on [Joshua8-AI’s elena vocabulary](https://github.com/Joshua8-AI/elena/blob/3378e7ab5de51191c729301e6d34b721c54c7536/config/frspec-hot-32k.pt). Thanks to everyone who shared two-GPU traces and helped us check startup and cache recovery.

[Contributors and thanks](../../README.md#contributors-and-thanks) · [Previous release](../3.5.1/README.md)
