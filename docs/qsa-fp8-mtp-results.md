# Flash-Next with an FP8 MTP cache

On one RTX PRO 6000 Blackwell Workstation (96 GB, SM120), eight concurrent
coding requests produced 8.26% more tokens per second with FP8 draft KV.
The median time to first token rose 4.43% at that concurrency. A single
fixed-length request was slightly slower. The default remains NVFP4 draft
KV when the target uses NVFP4.

## Setup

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

## Cache capacity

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

## Coding throughput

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

## Fixed-length generation

Each request had 5,485 input and 1,024 output tokens. After one warm-up
batch we ran five rounds per concurrency and excluded pairs affected by
other traffic. The small sample at one client limits the comparison.

| Clients | Pairs | Median batch tok/s | Median per-stream decode tok/s | Acceptance length |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 279.639 → 276.275 | 328.887 → 324.041 | 3.143 → 3.072 |
| 2 | 4 | 422.188 → 431.869 | 258.687 → 269.929 | 3.095 → 3.190 |
| 4 | 5 | 604.887 → 609.735 | 192.175 → 200.095 | 3.055 → 3.180 |
| 6 | 5 | 695.963 → 717.815 | 147.988 → 154.844 | 3.060 → 3.175 |

## Coding correctness and completion time

We used a custom 130-task Aider Polyglot subset with visible public tests,
one attempt per task, eight concurrent requests and a 16,384-token limit.
Local tests ran in containers with networking disabled. These scores apply
only to this harness.

| Language | Tasks | NVFP4 draft passes | FP8 draft passes |
| --- | ---: | ---: | ---: |
| Python | 34 | 32 | 33 |
| Java | 47 | 43 | 42 |
| JavaScript | 49 | 43 | 45 |
| Total | 130 | 118 | 120 |

Seven tasks switched to passing and five to failing (two-sided exact
McNemar p = 0.7744). This sample does not establish a quality gain.
Each run hit the output limit twice.

Total output grew from 443,644 to 486,071 tokens. Median request duration
rose from 22.24 to 23.36 seconds and p90 from 50.92 to 71.12 seconds.
Median per-request end-to-end throughput fell from 120.87 to 117.92 tok/s.
The short coding benchmark therefore does not predict faster completion
of full tasks.
