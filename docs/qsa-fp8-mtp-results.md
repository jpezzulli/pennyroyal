# Flash-Next with an FP8 MTP cache

Official v3.5.4 FP8 KV passed 119 of 130 coding tasks. Keeping FP8 on
the draft layer and switching the target to NVFP4 passed 120. The mixed
prototype took longer per task at the median. Its throughput gains on
short coding requests are relative to an all-NVFP4 cache.

## Coding results against the official FP8 baseline

The baseline is unmodified Penny Royal v3.5.4 with FP8 E4M3 KV for both
the target and draft. All rows use the same NVFP4 weights. We checked
request hashes for all 130 tasks across the four runs below. The harness
used a custom Aider Polyglot subset with visible public tests, one attempt
per task and a 16,384-token limit. Tests ran in containers without network
access.

| Target / draft KV | Python /34 | Java /47 | JS /49 | Total /130 | Pass rate | Change vs FP8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Official FP8 / FP8 | 33 | 40 | 46 | 119 | 91.54% | — |
| Official NVFP4 / NVFP4, initial | 34 | 43 | 43 | 120 | 92.31% | +0.77 pp |
| Official NVFP4 / NVFP4, retest | 32 | 43 | 43 | 118 | 90.77% | −0.77 pp |
| Prototype NVFP4 / FP8 | 33 | 42 | 45 | 120 | 92.31% | +0.77 pp |

Compared with official FP8, the prototype gained eight passes and lost
seven (two-sided exact McNemar p = 1.0). The sample does not establish
a quality improvement or equivalence. Each run had two truncated answers.

| Target / draft KV | Output tokens | Median seconds | p90 seconds | Median request tok/s |
| --- | ---: | ---: | ---: | ---: |
| Official FP8 / FP8 | 438,270 | 19.01 | 54.41 | 136.07 |
| Official NVFP4 / NVFP4, initial | 478,714 | 22.19 | 63.16 | 123.29 |
| Official NVFP4 / NVFP4, retest | 443,644 | 22.24 | 50.92 | 120.87 |
| Prototype NVFP4 / FP8 | 486,071 | 23.36 | 71.12 | 117.92 |

The FP8 run used six clients for 59 tasks and eight for 71. All other
coding runs used eight. The initial NVFP4 run used default FP8 scratch.
The retest and prototype used BF16 scratch and 32 GB HiCache. These
differences and variable answer lengths limit timing comparisons.

### Which tasks changed against FP8?

- Gained: Python book-store, Java bottle-song, bowling, ledger, mazy-mice,
  poker and zebra-puzzle, and JavaScript food-chain.
- Lost: Python bowling, Java connect, pov, sgf-parsing and
  variable-length-quantity, and JavaScript bowling and tournament.

## Fixed-length results against FP8

These are median batch output tokens per second with 5,485 input tokens
and 1,024 generated tokens per request. The initial official pair had
4, 5, 5 and 5 usable rounds. The prototype was timed in a separate
series against the NVFP4 retest. Cross-series differences are descriptive.

| Clients | Official FP8 | Initial NVFP4 | NVFP4 retest | Mixed prototype |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 279.68 | 267.31 | 279.64 | 276.28 |
| 2 | 430.33 | 417.22 | 422.19 | 431.87 |
| 4 | 631.25 | 584.59 | 604.89 | 609.74 |
| 6 | 723.28 | 680.72 | 695.96 | 717.82 |

## Matched comparison with the NVFP4 retest

The remaining sections isolate the draft change under the same launch
settings. All percentages below use the official NVFP4 retest as the
control. There was no FP8 run of the short, warm coding throughput test.

### Setup

The January 2, 2027 comparison used the Penny Royal v3.5.4 container
(image revision `9c4887bfa0`) and a prototype built on that image.
The prototype used the Flash-Next dimensions directly. The submitted code
derives sizes from pool dimensions and adds configuration checks. The
measurements below are from the prototype comparison.

- Model: `jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4`.
- Follow the [NVFP4 recipe](qsa-nvfp4-kv.md) with
  `SGLANG_QSA_NVFP4_SCRATCH=bf16`, FR-Spec, fixed NEXTN width 4
  (3 steps, top-k 1, 4 draft tokens), TP1 and PP1.
- Use a 524,288-token context, 4,096-token prefill chunks, 10 running
  requests maximum, 0.95 static memory fraction and 32 GB of RAM HiCache
  with 64-token pages, kernel I/O, `page_first` and `write_through`.
- Leave draft KV unset for the baseline. For the second run add
  `--speculative-draft-kv-cache-dtype fp8_e4m3`. Both use NVFP4 target KV.
  Sampling used temperature 0, top-p 1 and seed 246.

### Cache capacity

| Metric | NVFP4 draft | FP8 draft |
| --- | ---: | ---: |
| GPU tokens | 2,227,840 | 2,114,048 |
| Host tokens | 3,294,016 | 2,994,560 |
| Available GPU memory at startup (GB) | 3.54 | 3.64 |

For each K or V head, 256 values take 128 packed bytes and 16 scale bytes
in NVFP4, or 256 bytes in FP8. With two KV heads the single draft layer
adds 2 × 2 × (256 − 144) = 448 bytes per GPU token. The host allocator
rounds the average width across 12 target layers and one draft layer up to
a multiple of 16 bytes. The allocated KV component grows from 7,488 to
8,320 bytes per token. Index keys and recurrent states have separate pools.

### Coding throughput

The harness used 108 distinct coding prompts. Each concurrency had one
warm-up batch and five measured batches with a 1,024-token output limit.
Both servers had already run the coding suite. The initial baseline had
cold first-token delays near five seconds, so we repeated it warm with a
fresh cache salt. All 90 measured requests on each side reported zero
cached input tokens.

Throughput divides actual output tokens by total batch wall time, including
early stops. Each pair lists NVFP4 draft first and FP8 draft second.
Acceptance length is the median of per-batch log medians.

| Clients | Output tok/s | Change | Median first token (ms) | Acceptance length |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 607.31 → 618.68 | +1.87% | 696 → 862 | 3.025 → 3.160 |
| 6 | 723.17 → 756.15 | +4.56% | 876 → 1,067 | 3.070 → 3.155 |
| 8 | 793.05 → 858.55 | +8.26% | 1,262 → 1,318 | 3.025 → 3.120 |

Keeping only matched batches where every request reached 1,024 tokens
left 3, 2 and 4 pairs respectively. Throughput changed by +4.62%, +5.25%
and +7.44% in those subsets.

### Fixed-length generation

Each request had 5,485 input and 1,024 output tokens. After one warm-up
batch we ran five rounds per concurrency and excluded pairs affected by
other traffic. The small sample at one client limits the comparison.

| Clients | Pairs | Median batch tok/s | Median per-stream decode tok/s | Acceptance length |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 279.639 → 276.275 | 328.887 → 324.041 | 3.143 → 3.072 |
| 2 | 4 | 422.188 → 431.869 | 258.687 → 269.929 | 3.095 → 3.190 |
| 4 | 5 | 604.887 → 609.735 | 192.175 → 200.095 | 3.055 → 3.180 |
| 6 | 5 | 695.963 → 717.815 | 147.988 → 154.844 | 3.060 → 3.175 |

### Full coding tasks

Against the NVFP4 retest the prototype gained seven passes and lost five
(two-sided exact McNemar p = 0.7744). Output increased 9.56% and median
completion time rose from 22.24 to 23.36 seconds. Short-request throughput
did not predict full-task completion time.
