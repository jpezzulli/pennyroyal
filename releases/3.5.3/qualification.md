# Penny Royal 3.5.3 qualification

[All releases](../README.md) · [Release notes](README.md) · [Machine-readable results](qualification.json) · [Package record](release.json)

**Focused native checks passed on December 29, 2026.** We ran [`b5ba7f859bd7`](https://github.com/jpezzulli/pennyroyal/commit/b5ba7f859bd7ea64f82628b256dc5c0c17bc70fc) on one 96 GB RTX PRO 6000 Blackwell. Each profile used its default map, native Rust HTTP, TP1, fixed NEXTN W4, FP8 KV, 48 GB of HiCache, a separate NIXL FILE directory with a 96 GiB quota and prepopulated kernel caches.

## Native startup and requests

| One boot per model | Flash-Next | Official Nano |
|---|---:|---:|
| Checkpoint | OrcaRouter ModelOpt NVFP4 | Mistral Nano MXFP4 |
| Active request limit | 7 | 8 |
| Prefill chunk, tokens | 4,096 | 5,888 |
| Static memory fraction | 0.97 | 0.95 |
| 64K map | Flash-Next | Coding |
| Rejection sampling | Off | On |
| Strict thinking | On | Off |
| GPU KV tokens | 1,513,408 | 5,047,360 |
| Host KV tokens | 2,591,680 | 7,419,392 |
| Rust listening, seconds | 169.745265 | 168.957856 |
| First successful LAN model list, seconds | 172.106576 | 171.744205 |
| First streamed request, total seconds | 31.37485 | 0.86762 |

Startup times run from service start. The first Flash-Next request arrived during warm-up. Both models streamed the correct answer to 17 × 5, finished normally, selected the Oslo lookup tool and returned the exact code supplied by the tool on the next turn.

## Structured output

We sent twelve Nano requests using high reasoning effort with an 8,192-token output limit. All twelve returned HTTP 200 and a JSON object containing one integer answer. All finished with `stop` on the first attempt. The expected count was **401**. The two direct-answer controls asked for **17** with the reasoning opener suppressed.

| Thinking budget | JSON schema answers | JSON object answers | Reasoning tokens, schema / object | Correct |
|---|---|---|---|---:|
| Omitted | 401, 401 | 401, 401 | 270, 240 / 275, 213 | 4/4 |
| 4,096 | 401 | 401 | 290 / 280 | 2/2 |
| 0 | 338 | 532 | 2 / 2 | 0/2 |
| 1 | 285 | 434 | 3 / 3 | 0/2 |
| Direct control | 17 | 17 | 0 / 0 | 2/2 |

The zero and one-token limits applied to the reasoning body. The usage counters include two delimiter tokens. Both limits held, and the counts were wrong in those four cases.

The [#506 regression](https://github.com/jpezzulli/pennyroyal/pull/506) reproduced the blocked opener on the previous revision. All 79 CPU tests passed on the change. The checks included direct JSON, invalid answers, mixed budgets, rollback and 32 W4 masks compared with serial decoding.

## Shared cache registration

On December 28 we checked [#504](https://github.com/jpezzulli/pennyroyal/pull/504) at [`9c8c73584f33`](https://github.com/jpezzulli/pennyroyal/commit/9c8c73584f33889ad2891639e9160ef33a77fefa). The registration code is unchanged in this candidate. The 33 tests and five subtests passed. Twenty-five paired Gloo cases and four controls used shared memory and simulated CUDA results. They covered a retry at the same address, removal of a stale error 1, preservation of a separate error 713 and cleanup by both workers.

Two processes on one A4000 also completed the real retry, calculation and copy after a controlled first failure. [#492](https://github.com/jpezzulli/pennyroyal/issues/492) remains open for Nano startup under memory pressure on two physical GPUs and a generated answer.

## Hosted image

We tested [the GitHub build](https://github.com/jpezzulli/pennyroyal/actions/runs/52573695762) from `b5ba7f859bd7` on December 29. We pulled the image anonymously by digest and ran each model with its own empty compiler cache, 48 GB of HiCache and a separate NIXL FILE directory with a 96 GiB quota. Both models matched their native maps, draft settings and KV pool sizes.

| One hosted image, seconds | Flash-Next | Official Nano |
|---|---:|---:|
| Service start to Rust listening | 416.373766 | 260.443464 |
| Service start to first successful LAN model list | 421.047564 | 261.649792 |
| First streamed request, total | 47.883794 | 20.238970 |
| Tool selection | 5.029814 | 8.107543 |
| Answer using the tool result | 1.930268 | 2.650122 |

Both profiles streamed 85 and returned the exact code from a fresh Oslo lookup. The timings include first-use compilation. All four additional Nano JSON responses were valid. Both formats returned 401 when the budget was omitted. With a 4,096-token budget, `json_schema` returned 401. With a zero budget, `json_object` returned 274.

The image contained 219 Python distributions. All 217 external packages shared with native matched. The image added `types-PyYAML` and omitted 14 development tools. GitHub restored the compiled FlashInfer module from the registry cache. Podman omitted the health check on import, so we supplied the Dockerfile command and timing at launch. Both probes passed inside the service.

`ghcr.io/jpezzulli/pennyroyal@sha256:ca1d00a28a30a92efbab0d103d08bde1be10b332da68d0201fd711fbf0b5b201`

## Earlier measurements

The [3.5.2 qualification](../3.5.2/qualification.md) covers performance, long context, cache recovery, clients and media under the conditions recorded there. The December 27–28 runs used `dc92239bb8a2` for timed native tests and `aaeb185ea3f8` for the shipping defaults. The [C10–C16 coding table](../../RESULTS.md#coding-at-98k) is also a 3.5.2 measurement.
