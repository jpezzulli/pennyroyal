# Penny Royal model guide

[Penny Royal](../../README.md) · [Guides](../README.md)

## Choose a model

The same [native development install](../../BUILD.md#development-checkouts) or [Penny Royal image](../../docker/pennyroyal/README.md) runs either model. Pick one at startup. Both answer to `pennyroyal` by default. To switch models, restart the server with the other profile and checkpoint.

| Checkpoint | [Guided setup](../../CONFIGURE.md) | Manual launch |
|---|---|---|
| [Qwen3.8 Flash-Next](../../BUILD.md#reference-and-measured-checkpoints) · ModelOpt NVFP4 | `./configure-penny --profile next` | [Native](../../RUN.md#launch-flash-next-with-fr-spec) · [Docker](../../docker/pennyroyal/README.md#flash-next) |
| [Mistral 5 Nano (LeChonk)](../../configs/pennyroyal/LECHONK.md#what-you-need) · MXFP4, including Heretic | `./configure-penny --profile lechonk` | [Native](../../configs/pennyroyal/LECHONK.md#launch-options) · [Docker](../../docker/pennyroyal/README.md#lechonk-nano) |

For [Docker](../../CONFIGURE.md#container-setup), add `--container` to either setup command. The 3.5.3 wizard handles both profiles. [Upgrading a saved setup](../../CONFIGURE.md#upgrading-from-352)

## Build and launch

Flash-Next is the default. For a launcher you can edit, start with the [Flash-Next example](../../configs/pennyroyal/flash-next.sh.example) or [Nano command](../../configs/pennyroyal/LECHONK.md#launch-options).

With [Docker](../../docker/pennyroyal/README.md), the weights, configuration and writable caches stay on the host. Put host options before `--` and model options after it. [Examples](../../docker/pennyroyal/README.md#recipe-switches)

### Qwen3.8 Flash-Next

Penny Royal supports **Qwen3.8 Flash-Next checkpoints in NVIDIA’s ModelOpt NVFP4 format** with the original shard layout and native NEXTN head. We measured [our OrcaRouter conversion](https://huggingface.co/jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4). The [RadixArk checkpoint](../../BUILD.md#reference-and-measured-checkpoints) uses the same recipe.

On one GPU, the default `next` profile uses medium reasoning, seven request slots, 36 Mamba state slots and fixed W4. FR-Spec drafts from 65,536 tokens. The model verifies proposals against its full vocabulary. On two GPUs the default policy checks eight positions for a single request and four for concurrent requests. Strict thinking filters tool-call markers during reasoning on both configurations. [Settings and overrides](../../CONFIGURATION.md#speculation-width-policy)

<a id="lechonk-nano"></a>

### Mistral 5 Nano (LeChonk)

Penny Royal supports **Mistral 5 Nano checkpoints in the native MXFP4 format**, including [Mistral’s original](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [synthetic0x’s Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic). Point the same launcher at either checkpoint directory. Keep the four weight shards, their index, `params.json` and `tekken.json` together. [Checkpoint layout](../../configs/pennyroyal/LECHONK.md#what-you-need)

Nano defaults to xhigh reasoning, fixed W4, the [bundled coding map](../../scripts/pennyroyal/frspec/README.md) and mapped rejection sampling. Both official Nano and Heretic use these settings. [Other draft widths](../../configs/pennyroyal/LECHONK.md#choosing-a-width)

For [two GPUs](../../configs/pennyroyal/LECHONK.md#two-gpus), expose both devices and pass `--tp-size 2`. Nano defaults to four-position verification, shares host KV pages and keeps each rank’s recurrent state separate. Set `--hicache-size` once for the whole machine. [Two-GPU container example](../../docker/pennyroyal/README.md#nano-on-two-gpus)

Both profiles serve Chat Completions, Responses and Anthropic Messages on port 8001 as `pennyroyal`. Use a trusted network. [Send a request](../../RUN.md#smoke-through-the-normal-api) · [Codex and Claude Code settings](../../CONFIGURATION.md#codex-and-claude-code) · [Image URLs](../../CONFIGURATION.md#image-urls) · [Media processing](../../CONFIGURATION.md#image-preprocessing-device)

[Compare benchmarks](../performance/README.md) · [Plan memory and storage](../architecture/MEMORY-AND-PERSISTENCE.md) · [Known limits](../../LIMITATIONS.md)
