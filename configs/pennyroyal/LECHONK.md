<a id="lechonk-text-beta"></a>

# LeChonk Nano on RTX PRO 6000 Blackwell

Choose [Mistral’s original](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), [Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) or another Mistral 5 Nano checkpoint with the same native MXFP4 layout.
Use [serve-lechonk.sh](serve-lechonk.sh) for native installs or select
[the Nano startup file](../../docker/pennyroyal/README.md#lechonk-nano)
with the same container image as Flash-Next. Both launch paths include text and vision, bundled NEXTN, B12x sparse attention, MXFP8
expert prefill and FP8 E4M3 KV. Flash-Next remains the default Penny Royal
profile. Choose this recipe at startup and use Flash-Next again to switch back.

## What you need

- The [prebuilt image](../../docker/pennyroyal/README.md#get-the-launch-files)
  or a [native Penny Royal build](../../BUILD.md#fresh-install) with the
  Rust HTTP server and Rust cache tree (`mem_cache.so`). The standard
  Linux x86-64 Python 3.12 installation pins `mistral-common==1.13.0` for
  Tekken v15.
- The default uses one SM120 GPU and CPU preprocessing. If you select `cuda:N`,
  that device must be visible. The recorded qualification used an RTX PRO 6000
  Blackwell.
- A Nano checkpoint in its original four-shard layout. Keep `params.json`,
  `tekken.json` and `consolidated.safetensors.index.json` beside the weights.
  The index must reference exactly four files, named
  `consolidated-00001-of-00004.safetensors`,
  `consolidated-00002-of-00004.safetensors`,
  `consolidated-00003-of-00004.safetensors` and
  `consolidated-00004-of-00004.safetensors`. Omit a converted `tokenizer.json`.
  The launcher checks the layout and performs no download.

## Launch options

For [guided setup](../../CONFIGURE.md#before-you-start), choose **LeChonk**
and enter the directory containing the four shards. To keep both Mistral’s
original and Heretic handy, save one configuration for each checkpoint.

To run the native recipe directly, use this command from the repository
root. The script uses the checkout's `.venv` and starts `sglang serve`.

```bash
configs/pennyroyal/serve-lechonk.sh \
  --model-path /models/NemoChonk-Nano-95B-A7B-Preview \
  --cache-base "$HOME/.cache/pennyroyal"
```

For Heretic, change `--model-path` to the directory holding its four
shards. Keep the rest of the command. With [Docker](../../docker/pennyroyal/README.md#lechonk-nano),
choose `--startup config/start-lechonk.sh` before `--` and put the model
path inside the container after it.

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
| `--speculative-token-map` | `SPECULATIVE_TOKEN_MAP` | [Bundled coding map](#lechonk-64k-map) with 65,536 entries. Use a path for another map or `none` for the full vocabulary. |
| `--speculative-use-rejection-sampling` | `SPECULATIVE_USE_REJECTION_SAMPLING` | On for mapped fixed W4. Use `--speculative-use-rejection-sampling=false` to turn it off. |
| `--speculative-adaptive` | `SPECULATIVE_ADAPTIVE` | Off. Enable it to vary NEXTN width on TP1 or TP2. |
| `--speculative-adaptive-config` | `SPECULATIVE_ADAPTIVE_CONFIG` | Optional JSON policy path for adaptive mode. |
| `--speculative-num-steps` | `SPECULATIVE_NUM_STEPS` | 3 for fixed W4. Adaptive uses the widest step count in the policy. |
| `--speculative-eagle-topk` | `SPECULATIVE_EAGLE_TOPK` | 1 for a fixed configuration. |
| `--speculative-num-draft-tokens` | `SPECULATIVE_NUM_DRAFT_TOKENS` | 4 by default. For a custom fixed configuration, use steps plus one. |
| `--mm-preprocess-device` | `SGLANG_MM_PREPROCESS_DEVICE` | `cpu` |
| `--hicache-size` | `PENNY_HICACHE_SIZE_GB` | 48 GB total on TP1, 32 GB total on TP2 |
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

The defaults are `--kv-cache-dtype fp8_e4m3` for [FP8 KV](#kv-cache-precision),
`--dsa-indexer b12x` for the [bundled indexer](#bundled-sparse-indexer) and
`--moe-prefill-backend mxfp8` for [MXFP8 prefill](#expert-prefill-precision).
The recipe also reads
`WATCHDOG_TIMEOUT` and `SGLANG_MAMBA_CONV_DTYPE` from the environment.
It serves `pennyroyal` on `0.0.0.0:8001` without
authentication. Use a trusted network and wait for warmup before the
[first Chat Completions request](../../RUN.md#smoke-through-the-normal-api).

## Two GPUs

TP2 divides one model across two GPUs. Grant both devices to the process,
then select two ranks. The native command below uses the same four checkpoint
files as the one-GPU launch.

```bash
CUDA_VISIBLE_DEVICES=0,1 configs/pennyroyal/serve-lechonk.sh \
  --model-path /models/NemoChonk-Nano-95B-A7B-Preview \
  --cache-base "$HOME/.cache/pennyroyal" \
  --tp-size 2
```

For Docker, use the [two-GPU Nano example](../../docker/pennyroyal/README.md#nano-on-two-gpus).
`--tp-size` selects how many ranks share the work. It cannot expose a hidden GPU.

Set `--hicache-size` once for the whole machine. For example,
`--tp-size 2 --hicache-size 50` gives both GPUs one 50 GB host cache.
The flag overrides `PENNY_HICACHE_SIZE_GB`. If neither is set, the launcher
defaults to 32 GB on TP2 or 48 GB on TP1.

Both GPUs write pages asynchronously to the same pool. The budget covers
shared target and draft KV pages, index data, scales and each GPU's own
recurrent state. The allocator rounds down to whole cache pages. Allow
additional RAM for runtime overhead. `--max-total-tokens` limits GPU KV
capacity and `--nixl-max-cache-gb` controls the optional FILE disk quota.

**Upgrading from 3.5.0?** Nano counted the request twice on two GPUs.
Asking for 32 GB gave you a 64 GB host cache budget. In 3.5.1 and later, keep
`--hicache-size 32` or leave it unset for 32 GB total. If you halved the
setting to 16 to work around the bug, change it back to 32.

Penny Royal 3.5.4 uses Rust TreeCore on one or two GPUs.
On TP2 it coordinates restores across the two GPUs. The mounted launcher loads its helper from the image. Upgrade the image as
well as the launcher to move TP1 from the 3.5.3 Python tree to Rust.
[Coverage and limits](../../LIMITATIONS.md#nano-on-two-gpus)

## Qualified profile

**The 3.5.4 launchers enable the optimized path by default.** On official Nano and Heretic, Penny selects fixed W4, the bundled coding map, mapped rejection sampling, the FP8 draft head and early vocabulary sharing. Set the model and cache paths and start the native recipe.

```bash
configs/pennyroyal/serve-lechonk.sh --model-path "$MODEL_PATH" --cache-base "$CACHE_BASE"
```

We measured [245.88 tokens/s on the 98K coding workload](../../releases/3.5.2/qualification.md#coding-at-98k) with one active request on the official checkpoint. The runs used one 96 GB RTX PRO 6000 Blackwell, eight request slots and 40 device Mamba slots.

For the disk tests we also passed `--nixl on --nixl-storage-base DIR --nixl-max-cache-gb 96`. Use a writable storage directory. The [Docker example](../../docker/pennyroyal/README.md#lechonk-nano) uses paths inside the container. The launcher shares the mapped vocabulary before measuring available KV capacity. Keep automatic sizing to let Penny use that space.

### Choosing a width

Fixed W4 verifies three proposals plus one position. For a custom fixed width, supply all three options together. For example, W2 uses `--speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2`.

For a variable width, pass `--speculative-adaptive`. The built-in policy goes up to seven steps. If you saved fixed-width settings or explicitly enabled rejection sampling, clear those overrides before switching.

For W4 at one to three requests and W2 at four or more, save the following JSON and add `--speculative-adaptive --speculative-adaptive-config /path/to/policy.json`. The launcher reads the policy and selects three steps for startup. For guided Docker setup, use a file under the models mount, such as `/models/policy.json`. Restart after changing the policy.

```json
{"1":{"candidate_steps":[3]},"4":{"candidate_steps":[1]}}
```

To return to fixed W4 for one launch, override the saved adaptive policy with `--speculative-adaptive=false --speculative-adaptive-config none --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`. A change of width alone preserves compatible cached history. A change of map or GPU count selects a different cache.

## LeChonk 64K map

The bundled **coding map** gives common code tokens such as `_kernel` and `torch` a place in the 65,536-token draft vocabulary. The target checks proposals against all 262,144 tokens.

You can [rebuild the map](../../scripts/pennyroyal/frspec/README.md#coding-map) from its pinned inputs. To use another matching map, supply `--speculative-token-map PATH`. For Docker, the override uses a path inside the container. Changing maps changes the NIXL FILE identity. Flash-Next uses its own map.

## Structured output

For JSON with optional reasoning, keep strict thinking off and omit the thinking budget. With either `json_object` or `json_schema`, the model can answer directly or reason first. The final object still has to satisfy the requested format. [See the 3.5.3 counting example](../../releases/3.5.3/qualification.md#structured-output).

## Data and cache restarts

**Upgrading from 3.5.1.** Nano now stores each of four KV scales as an exponent byte in `packed_kv_gdp_index_kv_exp8_v2`. The disk cache starts cold in a separate namespace. Keep the old files in their original directory for rollback. Moving pages between layouts would mix incompatible scale formats.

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
With no checkpoint generation configuration, Nano’s model defaults are
`temperature=1`, `top_p=1` and `min_p=0.005` on Chat Completions, Responses and
Messages. An explicit request value wins, including `min_p=0`.
`reasoning_effort=none` returns HTTP 400. Match each tool result to its call
once. Tekken v15 leaves result blocks unlabelled, so send calls sequentially
when the results could be confused. [Client settings](../../CONFIGURATION.md#codex-and-claude-code)

Send images in Chat Completions, Responses or Messages. Claude Code can read
a JPEG and refer to it in a follow-up. Codex can replay a page image between
tool results. By default, Messages reports the whole prompt in `input_tokens`.
For separate fresh and cached counts, add `--enable-cache-report` to the
editable `sglang serve` command inside the startup script. Then compare the sum
of the two counts with `count_tokens`. [Verified examples](../../RESULTS.md#image-token-accounting)

Both image orders and an MP4 passed in Chat Completions. Nano sees
[video](../../CONFIGURATION.md#video-input) as timestamped stills. Audio is ignored.

<a id="optional-fp8-kv-cache"></a>
## KV cache precision

Keep FP8 E4M3 for both target and draft KV. Nano’s HiCache path requires it.
The `auto` control can select BF16 for the target, which that path refuses.
Four power-of-two KV scales use four bytes per row, down from sixteen. The indexer keeps FP32 scales. Checkpoint files stay unchanged.

<a id="opt-in-bundled-indexer"></a>
## Bundled sparse indexer

Keep `--dsa-indexer b12x` on TP2 so both ranks agree when scores tie.
On TP1, `auto` omits the bundled override and allows an external indexer or
built-in scoring. The override adds
`pennyroyal_dsa_indexer`. The indexer uses SM120, Nano’s four 128-wide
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
