# LeChonk text beta

[serve-lechonk.sh](serve-lechonk.sh) selects NemoChonk Nano 95B A7B for
one server process on one SM120 GPU. Flash-Next remains the default.
Choose one recipe at startup. Use the Flash-Next recipe again to switch back.

## What you need

- A native Penny Royal build from this revision, including its compiled Rust
  server. The standard Linux x86-64 Python 3.12 installation pins
  `mistral-common==1.13.0` for the v15 tokenizer settings.
- A local, native four-shard checkpoint with `params.json`, `tekken.json` and
  `consolidated.safetensors.index.json`. Keep the original shard names and
  omit any converted `tokenizer.json`. The launcher checks the files before
  startup and performs no download.
- The single-GPU smoke test used `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`
  on an RTX PRO 6000 Blackwell 96 GB. The official
  `mistralai/NemoChonk-Nano-95B-A7B-Preview` has the same tensor layout.
  GPU testing of the official weights remains open.

## Launch options

Activate the Penny Royal environment and run either command from the checkout.
The first uses existing environment settings. The second supplies the
checkpoint and compiler cache paths directly. Adjust the paths for your host.

```bash
SGLANG_EXE="$VIRTUAL_ENV/bin/sglang" PYTHON="$VIRTUAL_ENV/bin/python" \
  TARGET_MODEL="$TARGET_MODEL" CACHE_BASE="$CACHE_BASE" \
  configs/pennyroyal/serve-lechonk.sh

SGLANG_EXE="$VIRTUAL_ENV/bin/sglang" PYTHON="$VIRTUAL_ENV/bin/python" \
  configs/pennyroyal/serve-lechonk.sh \
    --model-path /models/NemoChonk-Nano-95B-A7B-Preview --cache-base /cache
```

Run `configs/pennyroyal/serve-lechonk.sh --help` to see the options without
loading a checkpoint. Use `--option VALUE` or `--option=VALUE`. Command-line
values override the corresponding environment settings. The launcher rejects
unknown or repeated options, positional arguments, empty values and values
starting with a dash. Prefix a relative path starting with a dash with `./`.

| Option | Environment setting | Default |
| --- | --- | --- |
| `--model-path` | `TARGET_MODEL` | required |
| `--cache-base` | `CACHE_BASE` (this recipe only) | required |
| `--served-model-name` | `SERVED_MODEL_NAME` | `pennyroyal` |
| `--context-length` | `CONTEXT_LENGTH` | 8,192 |
| `--max-running-requests` | `MAX_RUNNING_REQUESTS` | 2 |
| `--max-total-tokens` | `MAX_TOTAL_TOKENS` | sized from the memory left after the weights |
| `--chunked-prefill-size` | `PREFILL_CHUNK_SIZE` | 2,048 |
| `--mem-fraction-static` | None | sized by the runtime |
| `--kv-cache-dtype` | None | `auto` (BF16) |
| `--dsa-indexer` | None | `auto` |
| `--moe-prefill-backend` | None | `triton` |

Use positive integers for counts. Both `--max-total-tokens` and
`--chunked-prefill-size` must be multiples of 64. To size the KV pool
automatically, omit `--max-total-tokens` and leave `MAX_TOTAL_TOKENS`
unset or empty. A memory fraction such as `--mem-fraction-static 0.9`
sets the memory budget and leaves any explicit token cap in place.

Use `--kv-cache-dtype fp8_e4m3` for [FP8 KV caching](#optional-fp8-kv-cache).
Use `--moe-prefill-backend mxfp8` for
[native MXFP8 expert prefill](#opt-in-native-mxfp8-expert-prefill).
`WATCHDOG_TIMEOUT`, `SGLANG_MAMBA_CONV_DTYPE` and `TP_SIZE` remain
environment settings.

The recipe binds to `0.0.0.0:8001` and serves `pennyroyal` by default.
It exposes the Rust API and Prometheus metrics without authentication.
Use a trusted network. Wait for warmup to finish, then check Chat Completions.

```bash
curl -sS http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"pennyroyal","messages":[{"role":"user","content":"What is the capital of France?"}],"reasoning_effort":"low","max_tokens":128}'
```

## Beta limits

- Text only. The tested path covers ordinary and streaming Chat Completions,
  reasoning text and function calls. Image input and multi-GPU execution are
  outside this beta.
- Defaults are 8,192 tokens per request, two simultaneous requests and
  2,048-token prefill chunks. Longer prompts exercise sparse attention across
  chunks. The KV cache defaults to BF16 keys and values, and
  `--kv-cache-dtype fp8_e4m3` selects FP8. Leave `MAX_TOTAL_TOKENS`
  unset or empty to size the pool from available memory. The launcher prints
  `total tokens auto`. To limit the pool, set a multiple of 64 that can hold
  at least one full request.
- The recipe uses eager execution. CUDA graphs, scheduler overlap, prefix
  reuse, HiCache and speculative decoding are off. First use of a shape can
  pause for Triton compilation.
- Within a shortcut layer, Nano can run routed experts on a second CUDA
  stream while the mixer and shared expert run on the main stream. This
  can overlap ordinary decode for one through seven rows on a single SM120
  GPU with one replica. The shared expert still waits for the mixer output.
  The recipe still defaults to two simultaneous requests.
- On SM120, eligible one- and two-row calls use the Strata kernel for packed
  MXFP4 routed experts. Three through seven rows can also use Strata during
  ordinary decode. Other calls use grouped Triton. Strata applies each
  block scale after the dot product. At scale codes 253 and 254, the two
  paths can differ on overflow. All routed expert scale codes in the scanned
  Heretic 95B text model fell between 61 and 125. The kernel does not check
  this range at startup. Other checkpoints need separate verification.
- Optional reasoning can appear in `reasoning_content` while usage reports
  zero reasoning tokens. Do not rely on that breakdown for accounting.
- The Python scheduler and target worker can warn about a missing `tokenizer_config.json`
  and a slow tokenizer. The checkpoint ships a native Tekken vocabulary.
  Rust renders chat into token IDs and decodes generated IDs. The Python
  scheduler still checks stop IDs and can decode a suffix for stop strings.
  The global `--skip-tokenizer-init` flag also disables Rust text handling.

## Optional FP8 KV cache

The recipe defaults to BF16 keys and values. Select `--kv-cache-dtype fp8_e4m3`,
on this launcher or on a direct single-GPU SM120 launch with `sglang serve`, to
store attention keys and values in FP8. The backend computes four scales per
token in each full attention layer and includes their storage in the cache
budget. The separate index keys already use FP8. This setting leaves checkpoint
weights unchanged.

## Opt-in bundled indexer

Use `--dsa-indexer b12x` to select the bundled sparse indexer. The default
`auto` uses a compatible external b12x indexer if available and otherwise
keeps the built-in scoring path. Only the explicit choice adds
`pennyroyal_dsa_indexer` to `--json-model-override-args`. Flash-Next has no
such option. The bundled indexer uses the standard Penny Royal installation.

The bundled path requires one SM120 GPU and Nano’s four 128-wide index heads,
FP8 keys, FP32 scales and causal top-2,048 selection. Index pages hold 64
tokens. This recipe uses 64-token KV pages. The backend also accepts larger
KV pages in multiples of 64. Set `--context-length` above 2,048 for b12x.
At shorter configured lengths every causal key fits, so the default BF16
path stays dense and an explicit b12x request is rejected.

This recipe disables prefill graph capture. Direct launches that capture
prefill use the built-in scorer during capture. Decode can still use b12x.
CPU checks covered option handling and the bundled factory with simulated
SM120 capability. GPU selection parity, graph replay, throughput and the
official `mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint remain unverified.

## Opt-in native MXFP8 expert prefill

Use `--moe-prefill-backend mxfp8` to compute the grouped routed-expert prefill
with native MXFP8 activations. The default `triton` keeps the path this beta was
measured on, and an explicit `triton` is the same launch line as no option at
all. Only the `mxfp8` choice adds `pennyroyal_moe_prefill` to
`--json-model-override-args`, as one more key of the map that already carries
`pennyroyal_dsa_indexer`, so the two opt-ins combine in whichever order they
are named and neither drops the other. Flash-Next has no such option, and no
name exported by the environment selects it.

The native path quantizes the expert input activations to MXFP8 as they arrive,
with block scales computed at that moment; nothing is calibrated in advance and
no second weight file is read. The control path around those dot products stays
BF16. This option changes the compute of grouped ordinary prefill only: the
packed MXFP4 checkpoint weights, `--moe-runner-backend triton`, the router and
its ten expert routes, the small-batch Strata fast path, decode and mixed
batches, MTP and the KV cache format are as they are today.

The choice is written for one SM120 GPU running Nano at TP1 in the standard
Penny Royal installation. CPU checks covered the option and the launch line.
GPU behavior and speed remain unverified.

## Credits

LeChonk adapts [JustinTong0323’s Mistral 5 implementation for SGLang](https://github.com/sgl-project/sglang/pull/59465)
for the Nano text model, recurrent state and sparse attention.
The packed expert implementation builds on [05yuki’s SM120 work](https://github.com/sgl-project/sglang/pull/59277)
and [mgoin’s vLLM work on RTX Blackwell](https://github.com/vllm-project/vllm/pull/75682).
The sparse indexer follows the FP8 scale calculation in
[Shisa AI’s fork of Mistral’s reference implementation](https://github.com/shisa-ai/Mistral5-NemoChonk-Preview/blob/51b5919315c2c97f2b803d0a87afc4f3e9687169/vllm/models/mistral/mistral_large5/nvidia/indexer.py).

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
