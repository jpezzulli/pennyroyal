<a id="penny-royal-release-archive"></a>

# Penny Royal releases

[Penny Royal](../README.md) · [Installation](../BUILD.md) · [Upgrade guide](../CONFIGURE.md#upgrading-from-352) · [All downloads](https://github.com/jpezzulli/pennyroyal/releases)

> [!TIP]
> **🔔 Subscribe to Penny Royal releases**
>
> Sign in to GitHub. At the top right of the [Penny Royal repository](https://github.com/jpezzulli/pennyroyal), choose **Watch → Custom → Releases → Apply**.
>
> For release alerts only, leave the other event types unchecked. Starring the repository alone won’t subscribe you.

Start with [3.5.4](3.5.4/README.md) for the current release. Use the [change history](../CHANGES.md) to plan an upgrade or compare [benchmark results](../RESULTS.md) across releases.

Follow guide and report links from the file that contains them. Paths to build inputs such as `docker/pennyroyal/native-baseline.json` refer to the root of the source revision recorded for that build.

## Flash-Next and LeChonk

The 3.5 series supports both models. Each report identifies the tested revision, hardware, results and any checks reused from an earlier release.

| Version | Highlights | Qualification | Records |
| --- | --- | --- | --- |
| [3.5.4](3.5.4/README.md) | Mamba checkpoint reuse and Rust serving on both profiles | [Report](3.5.4/qualification.md) · [Data](3.5.4/qualification.json) | [JSON](3.5.4/release.json) |
| [3.5.3](3.5.3/README.md) | Nano JSON answers and two-GPU startup recovery | [Report](3.5.3/qualification.md) · [Data](3.5.3/qualification.json) | [JSON](3.5.3/release.json) |
| [3.5.2](3.5.2/README.md) | More shared KV cache for Nano, faster drafting and thinking budgets | [Report](3.5.2/qualification.md) · [Data](3.5.2/qualification.json) | [JSON](3.5.2/release.json) |
| [3.5.1](3.5.1/README.md) | Vision memory, host cache sizing and the new image name | [Report](3.5.1/qualification.md) · [Data](3.5.1/qualification.json) | [JSON](3.5.1/release.json) |
| [3.5.0](3.5.0/README.md) | Mistral 5 Nano, video input and disk cache reuse | [Report](../QUALIFICATION_3.5.0.md) · [Data](../qualification-3.5.0.json) | [JSON](../release-3.5.0.json) |

## Earlier releases

For earlier versions, see the notes and package records for the model choices and validation available at the time.

| Version | Highlights | Release record |
| --- | --- | --- |
| [3.3.1](3.3.1/README.md) | Client compatibility for long tool sessions | [JSON](3.3.1/release.json) |
| [3.3.0](3.3.0/README.md) | Rust HTTP server and more GPU cache space | [JSON](3.3.0/release.json) |
| [3.2.2](3.2.2/README.md) | Faster startup and one-process Flash-Next launch | [JSON](3.2.2/release.json) |
| [3.2.1](3.2.1/README.md) | GPU cache capacity, parallel tokenization and two-GPU drafting | [JSON](3.2.1/release.json) |
| [3.2.0](3.2.0/README.md) | Flash-Next with native NEXTN | [JSON](3.2.0/release.json) |
| [3.1.7](3.1.7/README.md) | Claude Code compatibility and multi-GPU startup | [JSON](3.1.7/release.json) |
| [3.1.6](3.1.6/README.md) | Per-request scoring and the shared image cache | [JSON](3.1.6/release.json) |
| [3.1.5](3.1.5/README.md) | Bounded memory use for checkpoint copies | [JSON](3.1.5/release.json) |
| [3.1.4](3.1.4/README.md) | Responses, thinking budgets and Anthropic tool references | [JSON](3.1.4/release.json) |
| [3.1.3](3.1.3/README.md) | Correctness fixes and DFlash2 support limits | [JSON](3.1.3/release.json) |
| [3.1.2](3.1.2/README.md) | Verification width, checkpoint loading and support labels | [JSON](3.1.2/release.json) |
| [3.1.1](3.1.1/README.md) | NVMe embedding startup | [JSON](3.1.1/release.json) |
| [3.1.0](3.1.0/README.md) | DFlash2, automatic cache sizing and MTP width | [JSON](3.1.0/release.json) |
| [3.0.2](3.0.2/README.md) | Host memory use and client compatibility | [JSON](3.0.2/release.json) |
| [3.0.1](3.0.1/README.md) | Embedding startup and container cache fixes | [JSON](3.0.1/release.json) |
| [3.0.0](3.0.0/README.md) | Adaptive decoding and simplified launch settings | [JSON](../release-3.0.json) |

The [3.0.0 announcement](https://github.com/jpezzulli/pennyroyal/releases/tag/pennyroyal-v3.0.0) links to its original [release record](../release-3.0.json) at the repository root.
