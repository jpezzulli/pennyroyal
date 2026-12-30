# Penny Royal documentation

[Home](../README.md) · [Model guide](models/README.md) · [Performance](performance/README.md) · [Releases](../releases/README.md)

**Development preview.** [Build from dev](../BUILD.md#development-checkouts) for the native preview. The [published Docker image](../docker/pennyroyal/README.md) and release measurements cover their stated releases.

## Get running

Choose a checkpoint, then choose the native build or the published Docker image. The same installation runs either model. Pick the profile at startup.

| Model | Weights | Native | Docker |
| --- | --- | --- | --- |
| **Qwen3.8 Flash-Next** | [ModelOpt NVFP4](../BUILD.md#reference-and-measured-checkpoints) | [Flash-Next with FR-Spec](../RUN.md#launch-flash-next-with-fr-spec) | [Flash-Next startup](../docker/pennyroyal/README.md#flash-next) |
| **Mistral 5 Nano (LeChonk)** | [Native MXFP4](../configs/pennyroyal/LECHONK.md#what-you-need) | [Nano launch options](../configs/pennyroyal/LECHONK.md#launch-options) | [Nano startup](../docker/pennyroyal/README.md#lechonk-nano) |

1. Check [hardware and software requirements](../BUILD.md#prerequisites) and [host memory](architecture/MEMORY-AND-PERSISTENCE.md#planning-a-single-gpu-installation).
2. [Install the native preview](../BUILD.md#development-checkouts) or [get the Docker launch files](../docker/pennyroyal/README.md#get-the-launch-files).
3. Use [guided setup](../CONFIGURE.md) or the launch instructions above. [Send a first request](../RUN.md#smoke-through-the-normal-api).

Already running Penny? Check the [3.5.3 upgrade steps](../releases/3.5.3/README.md#upgrade) and [saved settings](../CONFIGURE.md#changing-an-existing-configuration).

## Operate a server

| Task | Guide |
| --- | --- |
| Choose cache, GPU, context and precision settings | [Configuration](configuration/README.md) · [Full reference](../CONFIGURATION.md) |
| Connect clients or send images and video | [Client settings](../CONFIGURATION.md#codex-and-claude-code) · [Video input](../CONFIGURATION.md#video-input) |
| Understand how conversation state survives eviction or restart | [How caching works](architecture/README.md#conversation-cache-and-host-memory) · [Persistence](architecture/MEMORY-AND-PERSISTENCE.md) |
| Diagnose a problem or monitor a running server | [Known limits](../LIMITATIONS.md) · [Grafana Live](../configs/pennyroyal/GRAFANA-LIVE.md) · [Issues](https://github.com/jpezzulli/pennyroyal/issues) |

## Compare results

[Performance and qualification](performance/README.md) separates speed, time to first token and correctness checks. See the [measurement history](../RESULTS.md) for exact conditions and [community results](../COMMUNITY-RESULTS.md) for other systems.

## Explore the project

- [Architecture](architecture/README.md) and [backend choices](architecture/BACKENDS.md)
- [Contributors](development/README.md), [source revisions](development/PROVENANCE.md) and [research](development/README.md#research)
- [Release notes and data](../releases/README.md), [change history](../CHANGES.md) and [release checklist](../RELEASING.md)
- [Setup references for AI assistants](../llms.txt)

<a id="sglang-documentation"></a>
<a id="project-structure"></a>
<a id="local-development"></a>
<a id="prerequisites"></a>
<a id="setup"></a>
<a id="install-the-cli"></a>
<a id="from-docs-where-docsjson-lives-start-the-dev-server-hot-reload"></a>
<a id="useful-commands"></a>
<a id="contributing"></a>
<a id="quick-edit-github"></a>
<a id="local-development-workflow"></a>
<a id="1-fork-sgl-projectsglang-and-clone-your-fork"></a>
<a id="2-create-a-branch"></a>
<a id="3-start-the-dev-server-and-make-your-changes"></a>
<a id="4-verify-links-arent-broken"></a>
<a id="5-commit-and-push"></a>
<a id="6-open-a-pull-request-on-github"></a>
<a id="adding-a-new-cookbook-recipe"></a>
<a id="writing-guidelines"></a>
<a id="acknowledgements"></a>
<a id="community"></a>
<a id="license"></a>

## Upstream SGLang reference

The [upstream documentation and cookbook](upstream/README.md) cover a wider range of models and hardware. Use the Penny Royal guides above for the supported profiles in this repository.
