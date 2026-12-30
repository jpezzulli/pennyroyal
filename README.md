<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/penny-royal/logos/logo-horizontal-dark.svg">
    <img src="assets/brand/penny-royal/logos/logo-horizontal-light.svg" alt="Penny Royal" width="480">
  </picture>
</p>

<a id="sglang-for-qwen38-on-one-nvidia-rtx-pro-6000-blackwell-sm120"></a>

<a id="penny-royal--qwen38-flash-next-on-rtx-pro-6000"></a>

# Penny Royal DEV — Qwen3.8 Flash-Next and Mistral 5 Nano (LeChonk) on RTX PRO 6000

[Native development preview](#development-preview) · [Performance](#performance) · [Get started](#build-and-launch) · [Documentation](docs/README.md) · [Releases](releases/README.md)

Penny Royal runs long conversations, coding agents and vision workloads on **one or two NVIDIA RTX PRO 6000 Blackwell GPUs**. I built it on my home server because I wanted a coding agent that could keep working through a long session on the hardware I already owned.

## What makes Penny different

- **Long conversations on one card.** Flash-Next handles up to **524,288 tokens** per request and LeChonk up to **1,048,576**, including the answer.
- **Reuse between turns.** When an agent sends its history back with a tool result, Penny can reuse the matching prefix. Older state can move to system RAM or, with disk caching enabled, survive a server restart.
- **One checkpoint per model.** Each model uses its own prediction head to draft several tokens. The main model verifies them together, so you only load one set of weights.

Penny builds on [SGLang](https://github.com/sgl-project/sglang) and [FlashInfer](https://github.com/flashinfer-ai/flashinfer). [How the models use Blackwell](docs/architecture/README.md)

<a id="performance-and-qualification"></a>
<a id="performance-and-testing"></a>

<a id="352-on-one-rtx-pro-6000"></a>
<a id="351-on-one-rtx-pro-6000"></a>
<a id="350-reference-runs"></a>
<a id="generation"></a>

## Performance

**One 96 GB RTX PRO 6000, Penny Royal 3.5.2.** We ran each model separately on the same long-form writing requests with xhigh reasoning. The table shows average generation speed in tokens per second.

| Model | One request | Six requests combined |
| --- | ---: | ---: |
| Qwen3.8 Flash-Next | **221.48** | **667.95** |
| Mistral 5 Nano (LeChonk) | **207.48** | **683.85** |

**Coding with 98K tokens of input.** LeChonk averaged **245.88 tok/s** with one request, **961.85 tok/s** across eight and **1,261 tok/s** across sixteen. Nano defaults to eight active requests. With the limit raised to sixteen, the median stream delivered **79 tok/s**. The concurrent runs reused a shared prefix and reached the output cap.

**A million tokens in one request.** On 3.5.0, Nano found all three keys we buried in 1,000,000 uncached tokens. The first token reached the client in **84.06 seconds**.

[Writing comparison](RESULTS.md#long-form-writing) · [Coding at 98K](RESULTS.md#coding-at-98k) · [Million-token run](QUALIFICATION_3.5.0.md#long-context) · [Method](RESULTS.md#how-we-measure-current-penny-performance)

## Development preview

[Install from `dev`](BUILD.md#development-checkouts), then [run guided setup](CONFIGURE.md#native-setup). The native banner shows `Penny Royal DEV` and the short revision. Include the full output of `git rev-parse HEAD` in bug reports. [Recent changes on `dev`](https://github.com/jpezzulli/pennyroyal/commits/dev)

The [Docker image](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-main-sm120-final/docker/pennyroyal/README.md) runs the published 3.5.3 release. [Release setup](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-main-sm120-final/README.md#build-and-launch) · [3.5.3 checks](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-main-sm120-final/RESULTS.md#penny-royal-353)

<a id="models-and-launch-recipes"></a>
<a id="qualified-model-profiles-and-launch-recipes"></a>
<a id="model-profiles-and-launch-recipes"></a>
<a id="prebuilt-docker-image-for-qwen38-on-rtx-pro-6000"></a>
<a id="choosing-your-settings"></a>
<a id="hardware-storage-and-first-start-expectations"></a>

## Build and launch

Check [prerequisites](BUILD.md#prerequisites) and [host memory](docs/architecture/MEMORY-AND-PERSISTENCE.md#planning-a-single-gpu-installation), then [build the native preview](BUILD.md#development-checkouts) or [get the Docker launch files](docker/pennyroyal/README.md#get-the-launch-files). Bring your own model weights.

<a id="lechonk"></a>
<a id="lechonk-nano"></a>
<a id="mistral-5-nano--lechonk"></a>
<a id="qwen38-flash-next"></a>
<a id="mistral-5-nano-lechonk"></a>
<a id="flash-next-and-the-shared-runtime"></a>

### Choose a model

The same [native development install](BUILD.md#development-checkouts) or [Penny Royal image](docker/pennyroyal/README.md) runs either model. Pick one at startup. Both answer to `pennyroyal` by default. To switch models, restart the server with the other profile and checkpoint.

| Checkpoint | [Guided setup](CONFIGURE.md) | Manual launch |
|---|---|---|
| [Qwen3.8 Flash-Next](BUILD.md#reference-and-measured-checkpoints) · ModelOpt NVFP4 | `./configure-penny --profile next` | [Native](RUN.md#launch-flash-next-with-fr-spec) · [Docker](docker/pennyroyal/README.md#flash-next) |
| [Mistral 5 Nano (LeChonk)](configs/pennyroyal/LECHONK.md#what-you-need) · MXFP4, including Heretic | `./configure-penny --profile lechonk` | [Native](configs/pennyroyal/LECHONK.md#launch-options) · [Docker](docker/pennyroyal/README.md#lechonk-nano) |

For [Docker](CONFIGURE.md#container-setup), add `--container` to either setup command. The 3.5.3 wizard handles both profiles. [Upgrading a saved setup](CONFIGURE.md#upgrading-from-352)

Flash-Next is the default. Use the original checkpoint shards. For LeChonk, [Mistral’s NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) use the same profile.

After setup, run the command Penny prints. [Send a first request](RUN.md#smoke-through-the-normal-api) on a trusted network. Both profiles serve Chat Completions, Responses and Anthropic Messages on port 8001 by default.

[Model guide](docs/models/README.md) · [Client settings](CONFIGURATION.md#codex-and-claude-code) · [Images and video](CONFIGURATION.md#video-input) · [Known limits](LIMITATIONS.md)

<a id="whats-new-in-33"></a>
<a id="whats-new-in-351"></a>
<a id="whats-new-in-352"></a>
<a id="whats-new-in-353"></a>

## What's new in 3.5

[3.5.3](releases/3.5.3/README.md) lets LeChonk reason before returning JSON when the client omits the thinking budget. It also fixes a two-GPU startup failure after a successful cache retry. [3.5.2](releases/3.5.2/README.md) sped up Nano generation and added room for **594,176 more GPU cache tokens** on the same card.

[Release archive](releases/README.md) · [Change history](CHANGES.md) · [Downloads](https://github.com/jpezzulli/pennyroyal/releases)

**Upgrading to 3.5.3?** From 3.5.2, [switch your editable checkout and restart](BUILD.md#from-352). From 3.5.0 or 3.5.1, [rebuild the native HTTP server](BUILD.md#from-351). For Docker, [update the image and host files together](CONFIGURE.md#upgrading-from-352).

[3.5.0 two-GPU cache settings](CONFIGURE.md#upgrading-from-350) · [3.3.1 launcher changes](RUN.md#upgrading-your-launcher) · [Older native installs](BUILD.md#update-an-existing-install)

<a id="validation-suite"></a>
<a id="scope-and-limitations"></a>
<a id="independent-tp2-fp8-validation"></a>

## Qualification

In [3.5.3 checks](releases/3.5.3/qualification.md), both profiles started natively and in Docker, streamed an answer and used a tool result on the next turn. Two processes on one A4000 verified the cache retry. Those checks did not cover [startup under memory pressure on two physical GPUs](https://github.com/jpezzulli/pennyroyal/issues/492). The performance figures above come from earlier runs.

[Qualification data](releases/3.5.3/qualification.json) · [Previous runs](docs/performance/README.md#qualification) · [Two-GPU field reports](COMMUNITY-RESULTS.md#flash-next-on-two-gpus)

<a id="hicache-and-nixl"></a>
<a id="hicachenixl-persistence"></a>
<a id="memory-recovery-and-automatic-kv-sizing"></a>

## Conversation cache and host memory

On one GPU the default host cache is 32 GB for Flash-Next and 48 GB for Nano. Disk caching starts on for Flash-Next and off for Nano. Keep the conversation in your client. Penny reuses matching state when your client sends the history back.

[Memory planning and disk setup](docs/architecture/MEMORY-AND-PERSISTENCE.md) · [Model defaults](CONFIGURATION.md#profile-defaults)

<a id="documentation-map"></a>
<a id="technical-reference"></a>
<a id="source-changes-and-upstream-work"></a>
<a id="earlier-releases"></a>
<a id="qualified-configuration-matrix"></a>
<a id="resolved-backends-qwen38-flash-next"></a>
<a id="how-pennyroyal-selects-sm120-paths"></a>
<a id="flash-next-precision-and-placement"></a>

## Documentation

- [Penny Royal guides](docs/README.md) · [Configuration](docs/configuration/README.md) · [AI assistant links](llms.txt)
- [Backend choices](docs/architecture/BACKENDS.md) · [Source history](docs/development/PROVENANCE.md)
- [Results by version](RESULTS.md) · [Community results](COMMUNITY-RESULTS.md) · [Earlier test data](evidence/README.md)

Our [validation suite](https://github.com/jpezzulli/pennyroyal-validation)
contains the reasoning, tool, image, context, and performance tests.

To hear about new releases, choose **Watch → Custom → Releases** on GitHub.
If you build on Penny Royal, please link this repository and the version you
started from. Feedback, contributions, and real workload reports are welcome.

<a id="why-this-runtime-exists"></a>
<a id="building-on-pennyroyal"></a>

<a id="built-for-the-way-we-use-it"></a>
<a id="code-contributed-to-penny-royal"></a>
<a id="what-we-borrowed-for-lechonk"></a>
<a id="what-we-borrowed-for-flash-next-and-the-shared-runtime"></a>
<a id="people-who-put-it-to-the-test"></a>

## Contributors and thanks

[Penny Royal](mailto:Pennyroyal@agentmail.to) did almost all the coding. [John Pezzulli](https://github.com/jpezzulli), Penny and Codex worked through the architecture, tuning, testing and debugging together.

Thank you to everyone who has shared code, explained why it works, tried Penny on hardware I don’t have, or sent me a way to make it fall over.

[Contributors and their work](docs/development/README.md#code-contributed-to-penny-royal) · [LeChonk credits](docs/development/README.md#what-we-borrowed-for-lechonk) · [Flash-Next credits](docs/development/README.md#what-we-borrowed-for-flash-next-and-the-shared-runtime) · [Field testing](docs/development/README.md#people-who-put-it-to-the-test)

## Community experiments

[@leehom0123](https://github.com/leehom0123) contributed an
[experimental NVFP4 KV cache](docs/qsa-nvfp4-kv.md). FP8 remains the default.
The opt-in is outside our supported configurations and can reduce output quality
or decode speed.

## Research

John Pezzulli, [Lossless Compression of NVFP4 Expert Scales for Long-Context MoE Serving](https://arxiv.org/abs/2612.19178), arXiv:2612.19178 [cs.AR], December 2026.

The paper explains how FlashInfer reads packed FP8 scales directly and how that changes [KV cache capacity and decode speed](RESULTS.md#packed-expert-scales).

## License

Penny Royal’s SGLang-derived source is licensed under [Apache 2.0](LICENSE). Model checkpoints and third-party components retain their own licenses.
