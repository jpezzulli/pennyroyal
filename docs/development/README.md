# Penny Royal contributors and source history

[Penny Royal](../../README.md) · [Guides](../README.md)

[Source revisions](PROVENANCE.md) · [Change history](../../CHANGES.md) · [Release checklist](../../RELEASING.md) · [Community reports](../../COMMUNITY-RESULTS.md)

## Built for the way we use it

Penny Royal started on my home server (two Intel Xeon Platinum 8358 processors
and 224 GiB of DDR4-3200 RAM). I wanted long conversations
and useful coding agents on the hardware I already owned. The tuning follows
that workload. I want to keep several requests moving, make tool calls usable, and avoid
reprocessing a long conversation when its state can be restored.

The name comes from Penny Royal in Neal Asher's Polity books.

## Contributors and thanks

One of the best things about putting Penny on GitHub has been seeing what other people do with it. [Jim Smith](https://github.com/jhsmith409) pointed me to [Lesilva’s Flash-Next kernels](https://github.com/Lesilva/qwen38-flashnext-nvfp4-kv). Penny ported the wider kernels and the grouped scorer. Now when Flash-Next checks four tokens at once, all four can share a single read of the same compressed keys.

Thank you to everyone who has shared code, explained why it works, tried Penny on hardware I don’t have, or sent me a way to make it fall over.

[Penny Royal](mailto:Pennyroyal@agentmail.to) did almost all the coding across
these releases, including the ports and integration work. [John Pezzulli](https://github.com/jpezzulli),
Penny and Codex worked through the architecture, implementation, tuning,
verification-backend choice and debugging together, with plenty of back and forth
over what was actually worth keeping.

Penny Royal builds on **[SGLang](https://github.com/sgl-project/sglang)** and **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)**. Thanks to both teams, to **Qwen** and **Mistral AI** for the models, to **RadixArk** and **OrcaRouter** for their Flash-Next checkpoints, and to **[synthetic0x](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic)** for Heretic.

### Code contributed to Penny Royal

- **[lihong (@leehom0123)](https://github.com/leehom0123)** added [inline GIF and WebP](https://github.com/jpezzulli/pennyroyal/pull/327) to the Rust server in 3.5. Earlier contributions include the [shared image preprocessing cache](https://github.com/jpezzulli/pennyroyal/pull/155), [direct FP8 reads during prefill](https://github.com/jpezzulli/pennyroyal/pull/248) based on [giansha’s work](https://github.com/sgl-project/sglang/pull/56491) and the [experimental NVFP4 cache](#community-experiments) based on Lesilva’s work.
- **[Jim Smith (@jhsmith409)](https://github.com/jhsmith409)** brought over [upstream fixes](https://github.com/jpezzulli/pennyroyal/pull/79), fixed [a scheduler stall while waiting for image embeddings](https://github.com/jpezzulli/pennyroyal/pull/117) and ported [hnyls2002’s draft attention fix](https://github.com/sgl-project/sglang/pull/56455) and [shiyang814-cpu’s packed prompt convolution](https://github.com/sgl-project/sglang/pull/43032) in [#228](https://github.com/jpezzulli/pennyroyal/pull/228) and [#229](https://github.com/jpezzulli/pennyroyal/pull/229).
- **[Tyler Landis (@LandOfLemons)](https://github.com/LandOfLemons)** fixed [WSL2 host memory and disk cache keys](https://github.com/jpezzulli/pennyroyal/pull/24) and helped Penny [keep the checkpoints a session can actually resume from](https://github.com/jpezzulli/pennyroyal/pull/49).
- **[Kaspar Holmgren (@hiyazakite)](https://github.com/hiyazakite)** [aligned host state slots to disk pages](https://github.com/jpezzulli/pennyroyal/pull/73), so NIXL could transfer them directly without allocating a second pair of large buffers.
- **[Martin Kazimir Kaplan (@cube4elements)](https://github.com/cube4elements)** [fixed a scheduler crash](https://github.com/jpezzulli/pennyroyal/pull/61) when an image’s shared memory segment disappeared.
- **[Ray Chang (@CJRChang)](https://github.com/CJRChang)** [moved container metrics to shared memory](https://github.com/jpezzulli/pennyroyal/pull/181) to stop Prometheus workers from constantly writing to the host disk.
- **[@LocalhostRonin](https://github.com/LocalhostRonin)** contributed the [Swift-1.5 recipe for using FP8 embeddings with Flash-Next](https://github.com/jpezzulli/pennyroyal/pull/76).

### What we borrowed for LeChonk

**JustinTong0323** and the SGLang contributors gave us the starting point for both [Qwen3.8 Flash-Next](https://github.com/sgl-project/sglang/pull/36497) and [Mistral 5](https://github.com/sgl-project/sglang/pull/59465). For Nano we adapted the model loader, sparse attention, recurrent state handling and native prediction head to our Blackwell runtime.

- **Packed experts.** We adapted [05yuki’s SM120 implementation](https://github.com/sgl-project/sglang/pull/59277) and [mgoin’s vLLM work](https://github.com/vllm-project/vllm/pull/75682) to keep expert weights packed and unpack only the tiles in use. Our decode kernels adapt [Strata](https://github.com/Niko1221/Strata) by **Niko1221 and the Strata contributors**. We used [RubenTorney’s port](https://github.com/RubenTorney/Strata/blob/d50d1cb290b4fb4a21dc987c75245852d7915d4f/engine/src/nemochonk/nc_kernels.cu) to unpack the weights in registers and sum the experts’ outputs in a fixed order.
- **Sparse attention.** We brought in the B12x indexer from **[Local Inference Lab’s FlashInfer fork](https://github.com/local-inference-lab/flashinfer)**. Thanks to **k3wio** for [four-head support](https://github.com/local-inference-lab/flashinfer/pull/599) and **Jeremy Blankenship (@aliasocracy)** for [fused prefill](https://github.com/local-inference-lab/flashinfer/pull/606), [grouped decode](https://github.com/local-inference-lab/flashinfer/pull/610) and [the cache eviction hints](https://github.com/local-inference-lab/flashinfer/pull/707). The FP8 scale calculation follows [Shisa AI’s fork of Mistral’s reference code](https://github.com/shisa-ai/Mistral5-NemoChonk-Preview/blob/51b5919315c2c97f2b803d0a87afc4f3e9687169/vllm/models/mistral/mistral_large5/nvidia/indexer.py).
- **Recurrent state.** We adapted **[Kacper’s](https://github.com/kacper-daftcode)** [vLLM-Moet kernels](https://github.com/kacper-daftcode/vLLM-Moet/tree/6a0ab177934ef2ac3577a4ebe6f3d8c15473aa7f/tools/nemochonk_sm120) for decode and [speculative verification](https://github.com/kacper-daftcode/vLLM-Moet/blob/55975e2edd33f2fbf87be9ce2b646dca0e86151a/tools/nemochonk_sm120/gdp/nemochonk_gdp_sm120.cu). [Sifr-Dev’s Triton implementation](https://github.com/sgl-project/sglang/pull/59418) helped us check that proposed tokens stay separate from the live conversation state until the model accepts them.
- **Prompt processing and scheduling.** The [MXFP8 prefill kernel](../../python/sglang/kernels/jit/csrc/gemm/mistral5_nano_mxfp8_prefill.cuh) uses matrix operations and scale layouts from FlashInfer’s B12x kernels and adapts Local Inference Lab’s grouped expert design for Nano’s packed weights. We studied [iamwavecut’s NInfer-all](https://github.com/iamwavecut/ninfer-all/blob/b26ce83f2e76a72fb63f945f216838cb67e92064/src/models/mistral5/executor.cpp#L1671-L1692) for running expert work alongside the mixer.
- **Draft vocabulary.** Both Nano maps start with the [32K seed from Joshua8-AI’s elena](https://github.com/Joshua8-AI/elena/blob/3378e7ab5de51191c729301e6d34b721c54c7536/config/frspec-hot-32k.pt). Penny built the [64K map generator](../../scripts/pennyroyal/frspec/README.md) and selected the coding substitutions from our own source. The bundled map retains the seed IDs and adds the Nano-specific selections recorded in its generation manifest.
- **Two-GPU cache.** [NVShreyas’s shared host pool](https://github.com/sgl-project/sglang/pull/60324) showed how to keep one copy of common pages and split writes between ranks. We adapted that design in [#442](https://github.com/jpezzulli/pennyroyal/pull/442) and added coordinated eviction and disk restore while keeping each GPU’s recurrent state separate.

[LeChonk implementation credits](../../configs/pennyroyal/LECHONK.md#credits) · [B12x files, revisions and licenses](../../python/sglang/srt/layers/attention/mistral5_b12x/SOURCES.md)

### What we borrowed for Flash-Next and the shared runtime

- **[alphabetc1](https://github.com/alphabetc1)** worked out how to count the Mamba slots a prefill batch actually needs. Continuing a request can now leave other conversations in the cache. [Upstream change](https://github.com/sgl-project/sglang/pull/38151) · [Penny Royal #458](https://github.com/jpezzulli/pennyroyal/pull/458)

- **[aiueo52](https://github.com/aiueo52)** shared the [Flash-Next optimizations](https://github.com/aiueo52/flash-next-rtxpro6000) and [Hyperburst loading work](PROVENANCE.md#322-startup-and-prefill-source) we use in Penny. We adapted their [original `min_p` implementation](https://github.com/jpezzulli/pennyroyal/pull/47) for [native NEXTN](https://github.com/jpezzulli/pennyroyal/pull/202). Their audit caught a sampling undercount. **Liangsheng Yin and sgrigory** addressed it upstream in [#52035](https://github.com/sgl-project/sglang/pull/52035) and [#52054](https://github.com/sgl-project/sglang/pull/52054).
- **[Gabriel (@gabrielolympie)](https://github.com/gabrielolympie/sglang-flashnext-sm120)** showed how to reduce the Flash-Next draft vocabulary. We used that approach with SGLang’s FR-Spec implementation and [our own token map](PROVENANCE.md#v23-fr-spec-provenance). **[YAMY1234](https://github.com/YAMY1234)** developed the [shared key reads](https://github.com/sgl-project/sglang/pull/46631) behind [Lesilva’s grouped scorer](PROVENANCE.md#wide-verification-and-grouped-qsa).
- **[mratsim](https://github.com/mratsim/sglang-qwen38fn-sm120-turbo)** inspired [online FP8](../configuration/FP8.md#credit). We adapted **[Garner McCloud’s SSD Stream](https://github.com/garnermccloud/sglang-ssd-stream)** for [NVMe embeddings](../configuration/NVME-PLE.md#source-and-credit). **[Froggeric](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates)** wrote the [Qwen chat template](../../configs/pennyroyal/templates/README.md).
- **Jialin Ouyang and the SGLang contributors** developed the [Rust cache tree](https://github.com/sgl-project/sglang/pull/32710) we adapted. **Jim Smith** identified, benchmarked and shared a port of **Shunkangz’s** [faster prefill for long cached prefixes](https://github.com/sgl-project/sglang/pull/45791).
- **Tanish Malekar** and co-author **Claude Sonnet 5.5** [split large state copies into chunks](https://github.com/sgl-project/sglang/pull/47984) to prevent [a memory spike during checkpointing](https://github.com/jpezzulli/pennyroyal/pull/156). **Zhangheng (@hzh0425)** and **AEGO-WRJ** helped make restores safe with their work on [partial allocations](https://github.com/sgl-project/sglang/pull/48421) and [incomplete files](https://github.com/sgl-project/sglang/pull/46131). **stars-spark’s** [eviction proposal](https://github.com/sgl-project/sglang/pull/60917) inspired [refreshing a prefix’s age after a complete restore](https://github.com/jpezzulli/pennyroyal/pull/425).
- We used **KrishnanPrash’s** [Rust video work](https://github.com/sgl-project/sglang/pull/51156) as a reference for frame sampling and tests when adding [video to Penny](../../CONFIGURATION.md#video-input).

### People who put it to the test

Thanks to **[paulorsjr](https://github.com/paulorsjr)** for reducing a two-GPU Nano startup failure to a [shared memory registration test](https://github.com/jpezzulli/pennyroyal/issues/492) and demonstrating the retry that informed [#495](https://github.com/jpezzulli/pennyroyal/pull/495).

- **[yundddd](https://github.com/jpezzulli/pennyroyal/issues/473)** reported the Nano vision crash that led us to [encode conversation images one at a time](https://github.com/jpezzulli/pennyroyal/pull/478).

I have one RTX PRO 6000 here. **[thatcori and Paulo (@paulorsjr)](../../COMMUNITY-RESULTS.md#flash-next-on-two-gpus)** ran Penny on pairs of Max-Q and Workstation cards. Paulo also traced a [CUDA IPC failure](https://github.com/jpezzulli/pennyroyal/issues/161) and showed how [host checkpoint capacity affected restores](https://github.com/jpezzulli/pennyroyal/issues/217#issuecomment-7888411506). **[H3PO](../../COMMUNITY-RESULTS.md#h3po--two-gpu-flash-next)** and **[untcoder2](https://github.com/untcoder2)** shared [earlier TP2 results](../../COMMUNITY-RESULTS.md#untcoder2--tp2-with-gpu-resident-ple).

- **[StockSpecialist1707](https://www.reddit.com/user/StockSpecialist1707/)** tested [single-card capacity and FP8](../../COMMUNITY-RESULTS.md#stockspecialist1707--single-gpu-capacity-and-online-fp8). **[kazimirek](../../COMMUNITY-RESULTS.md#kazimirek--a-week-of-agentic-work-on-max-q)** ran agents on Max-Q for a week. **[WonderRico](../../COMMUNITY-RESULTS.md#wonderrico--both-profiles-on-gsm8k-and-automation-bench)** ran GSM8K and Automation Bench.
- **[hpiguyTR](../../COMMUNITY-RESULTS.md#hpiguytr--ram-versus-nvme-ple-over-oculink)** compared RAM and NVMe over OCuLink. **[AntigravityAI](../../COMMUNITY-RESULTS.md#antigravityai--flash-next-with-62-gb-host-ram)** ran Flash-Next with 62 GB of host RAM. **[palves](https://github.com/palves)** shared container settings.
- **[Vasilis Fotopoulos](https://github.com/jpezzulli/pennyroyal/discussions/216)** traced a streaming pause to large `logit_bias` requests. [Our fix](https://github.com/jpezzulli/pennyroyal/pull/254) follows [SGLang’s batching approach](https://github.com/sgl-project/sglang/pull/52185). **[srevitch](https://github.com/jpezzulli/pennyroyal/issues/346)** reported the WebP failure and **[redashes1984](https://github.com/jpezzulli/pennyroyal/issues/358)** asked us to bring video to the Rust server.
- Thanks to [alphastorm](https://github.com/jpezzulli/pennyroyal/issues/64) and [lordfist](https://github.com/jpezzulli/pennyroyal/issues/177) for WSL2 reports and fixes, [Matt Sapp](https://github.com/jpezzulli/pennyroyal/issues/65) for the persistent TileLang cache fix and [desva](https://github.com/jpezzulli/pennyroyal/issues/66) for NVMe startup reports.
- Thanks to [partizanna](https://github.com/jpezzulli/pennyroyal/issues/169) for the configurable model name request, and [BoneGoat](https://github.com/jpezzulli/pennyroyal/issues/137) and [thushan](https://github.com/jpezzulli/pennyroyal/issues/171) for reproducing Claude Code failures.

[Source history and exact revisions](PROVENANCE.md) · [Release-by-release credits](../../CHANGES.md) · [Community measurements](../../COMMUNITY-RESULTS.md)

## Community experiments

[@leehom0123](https://github.com/leehom0123) contributed an
[experimental NVFP4 KV cache](../qsa-nvfp4-kv.md). FP8 remains the default.
The opt-in is outside our supported configurations and can reduce output quality
or decode speed.

## Research

John Pezzulli, [Lossless Compression of NVFP4 Expert Scales for Long-Context MoE Serving](https://arxiv.org/abs/2612.19178), arXiv:2612.19178 [cs.AR], December 2026.

The paper explains how FlashInfer reads packed FP8 scales directly and how that changes [KV cache capacity and decode speed](../../RESULTS.md#packed-expert-scales).
