<a id="lechonk-text-beta"></a>

# LeChonk Nano on one GPU

[serve-lechonk.sh](serve-lechonk.sh) starts the native
`mistralai/NemoChonk-Nano-95B-A7B-Preview` model at TP1 on one SM120 GPU. The
native recipe includes text and vision, bundled NEXTN, B12x sparse attention, MXFP8
expert prefill and FP8 E4M3 KV. Flash-Next remains the default Penny Royal
profile. Choose this recipe at startup and use Flash-Next again to switch back.

## What you need

- A [native Penny Royal 3.5.0 build](../../BUILD.md#fresh-install) with its
  compiled Rust server. The standard
  Linux x86-64 Python 3.12 installation pins `mistral-common==1.13.0` for
  Tekken v15.
- The default uses one SM120 GPU and CPU preprocessing. If you select `cuda:N`,
  that device must be visible. The recorded qualification used an RTX PRO 6000
  Blackwell.
- The official checkpoint in its original layout. Keep `params.json`,
  `tekken.json` and `consolidated.safetensors.index.json` beside the weights.
  The index must reference exactly four files, named
  `consolidated-00001-of-00004.safetensors`,
  `consolidated-00002-of-00004.safetensors`,
  `consolidated-00003-of-00004.safetensors` and
  `consolidated-00004-of-00004.safetensors`. Omit a converted `tokenizer.json`.
  The launcher checks the layout and performs no download.

## Launch options

Run this from the repository root. The script uses the default checkout `.venv`.

```bash
configs/pennyroyal/serve-lechonk.sh \
  --model-path /models/NemoChonk-Nano-95B-A7B-Preview \
  --cache-base "$HOME/.cache/pennyroyal"
```

For an external environment, set `SGLANG_EXE` to its `bin/sglang`. If you
set `PYTHON` too, use the same environment. With only `PYTHON` set, the
launcher looks for `sglang` beside it.

Run `configs/pennyroyal/serve-lechonk.sh --help` without a checkpoint.
Command-line values override environment settings. Give each value once
as `--option VALUE` or `--option=VALUE`. Prefix a relative path starting
with a dash with `./`.

| Option | Environment or recipe input | Shipped default |
| --- | --- | --- |
| `--model-path` | `TARGET_MODEL` | required |
| `--cache-base` | `CACHE_BASE` | required |
| `--served-model-name` | `SERVED_MODEL_NAME` | `pennyroyal` |
| `--tp-size` | `TP_SIZE` | `1` |
| `--max-running-requests` | `MAX_RUNNING_REQUESTS` | `8` |
| `--max-mamba-cache-size` | `MAX_MAMBA_CACHE_SIZE` | `40` |
| `--context-length` | `CONTEXT_LENGTH` | checkpoint context (1,048,576 tokens on Preview) |
| `--max-total-tokens` | `MAX_TOTAL_TOKENS` | automatic, 64-token pages |
| `--mem-fraction-static` | None | `0.95` |
| `--chunked-prefill-size` | `PREFILL_CHUNK_SIZE` | `5888` |
| `--kv-cache-dtype` | None | `fp8_e4m3` |
| `--dsa-indexer` | recipe setting | `b12x` |
| `--moe-prefill-backend` | recipe setting | `mxfp8` |
| `--speculative-token-map` | None | optional LeChonk map |
| `--mm-preprocess-device` | `SGLANG_MM_PREPROCESS_DEVICE` | `cpu` |
| `--hicache-size` | `PENNY_HICACHE_SIZE_GB` | `48` decimal GB |
| `--hicache-mamba-extra-gb` | `SGLANG_HICACHE_MAMBA_EXTRA_GB` | `2.34` GB within the host budget |
| `--nixl` | `NIXL` | `off` |
| `--nixl-storage-base` | `NIXL_STORAGE_BASE` | required with `--nixl on` |
| `--nixl-config` | `NIXL_CONFIG` | `nixl-posix-frspec.toml` |
| `--nixl-max-cache-gb` | `SGLANG_HICACHE_NIXL_MAX_CACHE_GB` | `0`, unlimited |
| `--suppress-metrics-access-log` | None | not supplied |
| `--mm-preprocess-cache-dir` | `PENNY_MM_PREPROCESS_CACHE_DIR` | unset |
| `--mm-preprocess-cache-size-mb` | `PENNY_MM_PREPROCESS_CACHE_SIZE_MB` | unset |

Leave `MAX_TOTAL_TOKENS` empty and omit `--max-total-tokens` for automatic
KV sizing. A manual cap and the prefill chunk size must be positive multiples
of 64. The cap must cover any explicit context length. Changing
`--mem-fraction-static` alone leaves sizing automatic.

HiCache is on. The two `--mm-preprocess-cache-*` settings control the
[Python image cache](../../CONFIGURATION.md#shared-image-preprocessing-cache).
Leave them unset for the Rust server. A shared directory requires a positive
MiB budget.

`--kv-cache-dtype fp8_e4m3` selects [FP8 KV](#optional-fp8-kv-cache),
`--dsa-indexer b12x` selects the [bundled indexer](#opt-in-bundled-indexer), and
`--moe-prefill-backend mxfp8` selects [MXFP8 prefill](#opt-in-native-mxfp8-expert-prefill).
Keep `--tp-size` or `TP_SIZE` at 1. The recipe also reads
`WATCHDOG_TIMEOUT` and `SGLANG_MAMBA_CONV_DTYPE` from the environment.
It serves `pennyroyal` on `0.0.0.0:8001` without
authentication. Use a trusted network and wait for warmup before the
[first Chat Completions request](../../RUN.md#smoke-through-the-normal-api).

## Qualified profile

On December 24, 2026 we tested the official checkpoint on one 96 GB RTX PRO
6000 Blackwell with NEXTN W4, eight concurrent requests and 40 Mamba slots.
The [measured runs](../../RESULTS.md#penny-royal-350) also enabled two options
that are off by default, the dedicated LeChonk 64K FR-Spec map and NIXL FILE.

## LeChonk 64K map

Build the separate [LeChonk 64K FR-Spec map](../../scripts/pennyroyal/frspec/README.md)
with its original tokenizer and a fresh output path. The builder checks the seed
and Tekken bytes. Pass `lechonk-64k.pt` with `--speculative-token-map`. Do not use
the Flash-Next map. NEXTN verifies against the full target vocabulary.

## Data and cache restarts

Keep the checkpoint layout and keep `CACHE_BASE` writable. Compiler, runtime and
startup caches remain active with NIXL off. Keep conversation history in your
client because HiCache and NIXL FILE cannot reconstruct it.

NIXL FILE is disposable and needs NIXL on plus a writable storage base. Use
`--nixl on` and `--nixl-storage-base` or the environment settings. The default is
off.

Restart after changing launch settings. For a restore, keep the checkpoint, map,
media, request and slot settings, source revision, checkout path, tracked
worktree state and storage namespace unchanged. Check the printed `NIXL FILE`
path before deleting old data. Resend the same serialized prefix and check
`cached_storage_len` for disk reuse. Changes can select a new namespace and cause
recomputation.

`--nixl-max-cache-gb` is a soft GiB cleanup target for the active namespace.
Zero removes the size limit. Cleanup runs periodically and the
[filesystem watermarks](nixl-posix-frspec.toml) still apply.

<a id="beta-limits"></a>

## Clients and limits

We verified streaming, reasoning, function calls, Claude Code adaptive thinking
and Codex page history. Nano defaults to `xhigh` reasoning.
`reasoning_effort=none` returns HTTP 400. Match each tool result to its call
once. Tekken v15 leaves result blocks unlabelled, so send calls sequentially
when the results could be confused. [Client settings](../../CONFIGURATION.md#codex-and-claude-code)

Send images in Chat Completions, Responses or Messages. Claude Code can read
a JPEG and refer to it in a follow-up. Codex can replay a page image between
tool results. For Messages, compare `count_tokens` with the sum of fresh and
cached input. [Verified examples](../../RESULTS.md#image-token-accounting)

Both image orders and an MP4 passed in Chat Completions. Nano sees
[video](../../CONFIGURATION.md#video-input) as timestamped stills. Audio is ignored.

<a id="optional-fp8-kv-cache"></a>
## KV cache precision

The default is FP8 E4M3 for target and draft KV. `--kv-cache-dtype auto` changes
only the target override. FP8 scales count against the cache budget and checkpoint
weights stay unchanged.

<a id="opt-in-bundled-indexer"></a>
## Bundled sparse indexer

The default is `--dsa-indexer b12x`. Use `auto` to omit the bundled override and
allow an external indexer or built-in scoring. The override adds
`pennyroyal_dsa_indexer`. The path requires one SM120 GPU, Nano’s four 128-wide
heads, FP8 keys, FP32 scales and causal top-2,048 selection. This recipe uses
64-token pages and `--context-length` above 2,048.

<a id="opt-in-native-mxfp8-expert-prefill"></a>
## Expert prefill precision

The default is `--moe-prefill-backend mxfp8`. Use `triton` for the Triton
grouped-prefill path. The override adds `pennyroyal_moe_prefill` and combines with
`b12x`. It changes grouped ordinary prefill only. Packed MXFP4 weights, the default
Triton runner, decode, mixed batches, MTP and KV format stay unchanged.

## Credits

LeChonk adapts [JustinTong0323’s Mistral 5 implementation for SGLang](https://github.com/sgl-project/sglang/pull/59465)
for the Nano text model, recurrent state and sparse attention.
The packed expert implementation builds on [05yuki’s SM120 work](https://github.com/sgl-project/sglang/pull/59277)
and [mgoin’s vLLM work on RTX Blackwell](https://github.com/vllm-project/vllm/pull/75682).
The sparse indexer follows the FP8 scale calculation in
[Shisa AI’s fork of Mistral’s reference implementation](https://github.com/shisa-ai/Mistral5-NemoChonk-Preview/blob/51b5919315c2c97f2b803d0a87afc4f3e9687169/vllm/models/mistral/mistral_large5/nvidia/indexer.py).
The bundled grouped score kernel follows
[Local Inference Lab #707](https://github.com/local-inference-lab/flashinfer/pull/707)
by aliasocracy, merge `52b7cc3b9588322c89de1d44e16528f52f9b8300`. See the
[B12x source notes](../../python/sglang/srt/layers/attention/mistral5_b12x/SOURCES.md)
for donor revisions and license details.

The following projects informed the SM120 performance work. Each link
points to the implementation we studied.

- [JustinTong0323 and FlashInfer](https://github.com/JustinTong0323/sglang/blob/6ec737b7f11b41047d54a44678959ddb7d793334/python/sglang/srt/layers/quantization/fp8_utils.py#L1121-L1129)
  select the native `b12x` kernel for compatible MXFP8 projections.
- [Niko1221 and the Strata contributors](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/nemochonk/nc_kernels.cu#L3803-L3950)
  process selected experts directly during decode.
  [RubenTorney’s branch](https://github.com/RubenTorney/Strata/blob/d50d1cb290b4fb4a21dc987c75245852d7915d4f/engine/src/nemochonk/nc_kernels.cu#L4220-L4351)
  sums their outputs in a fixed order.
- [kacper-daftcode’s vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet/tree/6a0ab177934ef2ac3577a4ebe6f3d8c15473aa7f/tools/nemochonk_sm120)
  fuses the three recurrent updates and provides native SM120 expert kernels.
- [iamwavecut’s NInfer-all](https://github.com/iamwavecut/ninfer-all/blob/b26ce83f2e76a72fb63f945f216838cb67e92064/src/models/mistral5/executor.cpp#L1671-L1692)
  runs routed experts alongside the mixer on a separate CUDA stream.
