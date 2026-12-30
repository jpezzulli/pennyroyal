# Penny Royal configuration

[Penny Royal](../../README.md) · [Guides](../README.md)

Start with the [setup wizard](../../CONFIGURE.md) to save settings for a model. The [configuration reference](../../CONFIGURATION.md) lists profile defaults and overrides for both models.

## Both profiles

| You want to | Start here |
| --- | --- |
| Decide how much system RAM to reserve | [Plan a single-GPU installation](../architecture/MEMORY-AND-PERSISTENCE.md#planning-a-single-gpu-installation) |
| Restore reusable prefixes from disk | [HiCache and NIXL](../architecture/MEMORY-AND-PERSISTENCE.md#hicache-and-nixl) |
| Set the prediction window | [Verification width](../../CONFIGURATION.md#speculation-width-policy) |
| Connect a coding client | [Codex and Claude Code](../../CONFIGURATION.md#codex-and-claude-code) |
| Monitor the server | [Grafana Live](../../configs/pennyroyal/GRAFANA-LIVE.md) |

## Flash-Next

The embedding table normally lives in host RAM. [NVMe PLE](NVME-PLE.md) explains how to put it on a local drive, independently of conversation storage. [Online FP8](FP8.md) explains which weights Penny converts at startup and when to override that choice.

## LeChonk

See the [Nano launch options](../../configs/pennyroyal/LECHONK.md#launch-options) for the checkpoint and cache directories. The [64K map](../../configs/pennyroyal/LECHONK.md#lechonk-64k-map) controls which tokens the prediction head can propose. [Structured output](../../configs/pennyroyal/LECHONK.md#structured-output) covers JSON responses and reasoning budgets.
