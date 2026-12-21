# LeChonk text beta

[serve-lechonk.sh](serve-lechonk.sh) selects NemoChonk Nano 95B A7B for
one server process on one SM120 GPU. Flash-Next remains the default.
Choose one recipe at startup. Use the Flash-Next recipe again to switch back.

## What you need

- A native Penny Royal build from this revision, including its compiled Rust
  server. Use a separate Python environment with `mistral-common==1.13.0`
  for this beta. Version 1.11.7 failed to load the v15 tokenizer settings.
- A local, native four-shard checkpoint with `params.json`, `tekken.json` and
  `consolidated.safetensors.index.json`. Keep the original shard names and
  omit any converted `tokenizer.json`. The launcher checks the files before
  startup and performs no download.
- The single-GPU smoke test used `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`
  on an RTX PRO 6000 Blackwell 96 GB. The official
  `mistralai/NemoChonk-Nano-95B-A7B-Preview` has the same tensor layout.
  GPU testing of the official weights remains open.

Run from the checkout with the beta environment activated. Set `TARGET_MODEL`
to the checkpoint directory and `CACHE_BASE` to a writable compiler cache.

```bash
SGLANG_EXE="$VIRTUAL_ENV/bin/sglang" PYTHON="$VIRTUAL_ENV/bin/python" \
  TARGET_MODEL="$TARGET_MODEL" CACHE_BASE="$CACHE_BASE" \
  configs/pennyroyal/serve-lechonk.sh
```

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
  chunks. The cache uses BF16 keys and values. Leave `MAX_TOTAL_TOKENS`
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

The beta recipe still uses BF16. For a direct single-GPU SM120 launch with
`sglang serve`, select `--kv-cache-dtype fp8_e4m3` to store attention keys
and values in FP8. The backend computes four scales per token in each full
attention layer and includes their storage in the cache budget. The separate
index keys already use FP8. This setting leaves checkpoint weights unchanged.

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
