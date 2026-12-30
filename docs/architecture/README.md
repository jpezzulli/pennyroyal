# How Penny Royal serves long conversations

[Penny Royal](../../README.md) · [Guides](../README.md)

A client can send the entire conversation with every request. The work Penny has to repeat depends on how much of that history it can find in the cache. During generation, each model also uses its own prediction head to propose several tokens at once.

[Backends by model](BACKENDS.md) · [Memory and persistence](MEMORY-AND-PERSISTENCE.md) · [Configuration reference](../../CONFIGURATION.md)

## Conversation cache and host memory

Every tool call adds another turn. When a client sends the next turn, Penny can reuse the matching prefix and process only the new material. Both models need recurrent state and a sparse-attention index alongside the KV cache. Penny saves and restores those together.

| Tier | What it does |
|---|---|
| GPU | Keeps active conversations ready for the next turn. All requests share one automatically sized KV pool. |
| System RAM (HiCache) | Holds reusable state after it leaves GPU memory. Flash-Next defaults to **32 GB per rank**. Nano defaults to **48 GB on one GPU** or **32 GB total on two**. |
| NVMe (NIXL FILE) | Persists reusable state across restarts with matching settings. Flash-Next enables it by default. On Nano, supply `--nixl on` and `--nixl-storage-base`. |

By default, Flash-Next’s PLE embedding table uses about **48 GiB** of system RAM in addition to HiCache. Leave room for model loading and the operating system. If you prefer to keep PLE on NVMe, you can do that independently of your conversation cache settings. The [startup caches](../../CONFIGURATION.md#startup-caching) work with either choice. [Memory and persistence](MEMORY-AND-PERSISTENCE.md#hicache-and-nixl) · [NVMe PLE setup](../configuration/NVME-PLE.md)

Running Penny on your hardware? Your context length, concurrency, and biggest bottleneck help guide the next optimization. [Share your workload](https://github.com/jpezzulli/pennyroyal/discussions/154) · [Community results](../../COMMUNITY-RESULTS.md)

## How the two models use the hardware

### Mistral 5 Nano — LeChonk

<p align="center">
  <img src="../../assets/brand/penny-royal/artwork/LeChonk-Edition.png" alt="Penny Royal LeChonk Edition, a flying black cat wearing the purple crystal pendant" width="288">
</p>

Mistral calls a 95-billion-parameter model Nano. We call it LeChonk.

At the end of [3.3](../../releases/3.3.0/README.md#where-flash-next-goes-from-here) I said we’d try Nano next. I wanted to see whether we could fit the full context on one card, keep several coding agents moving and pick up their conversations after a restart. Here’s what we got working.

- **A million tokens on one GPU.** Nano’s sparse attention uses an index to choose which parts of the conversation to read. Our bundled B12x kernels score earlier positions and pick up to 2,048 for each query. Each of the four positions checked together during single-request generation can choose a different set. [How the indexer works](BACKENDS.md#lechonk-nano)
- **Eight active requests.** Penny runs the model’s packed MXFP4 experts on Blackwell, uses MXFP8 for expert computation while reading the prompt, and stores both target and draft KV in FP8. Automatic sizing gives the requests a shared pool, so a long conversation can use space that shorter ones leave free.
- **Native speculative decoding.** The prediction head in the checkpoint drafts three tokens. The main model checks four positions in one pass. By default, Penny loads the [64K FR-Spec coding map](../../scripts/pennyroyal/frspec/README.md#coding-map). It gives tokens such as `_kernel`, `_scale` and `torch` a place in the draft vocabulary. The main model can still use all 262,144 tokens.
- **Pick up an earlier conversation.** Nano needs its recurrent state, its sparse index and the scales for its FP8 data at the same point in the conversation. Penny saves those with the attention cache. You can edit a passage, follow the new branch, then go back to the original. [Restore and branching results](../../QUALIFICATION_3.5.0.md#cache-reuse)

[What we borrowed for LeChonk and who wrote it](../development/README.md#what-we-borrowed-for-lechonk)

### Flash-Next and the shared runtime

- **Seven active requests on one GPU.** Flash-Next keeps its packed expert scales, FP8 KV and fixed four-token verification. The [3.5.0 container checks](../../QUALIFICATION_3.5.0.md#container-verification) reproduced the **1,513,408-token** GPU cache we measured in 3.3.1.
- **Disk cache reuse.** A complete restore now refreshes the age of the pages Penny used. A conversation you reopen every day can stay ahead of newer conversations you only opened once. [Disk cleanup](MEMORY-AND-PERSISTENCE.md#disk-cleanup)
- **Images, video and tool results.** Claude Code can ask about a JPEG returned by Read. Codex can resume a conversation with page selections between tool calls. The Rust server also handles inline GIF and WebP and can sample frames from [video in Chat Completions](../../CONFIGURATION.md#video-input).
- **Editable launchers.** Both native recipes put the `sglang serve` settings together. Choose the number of active requests and recurrent state slots independently. Penny sizes the GPU KV cache automatically unless you supply a cap.
