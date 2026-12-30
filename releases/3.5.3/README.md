# Penny Royal 3.5.3

You can now ask LeChonk for JSON and let Nano decide whether to think first. On two GPUs, Penny also clears a stale CUDA error that could stop startup even after a successful cache retry.

[All releases](../README.md) · [Upgrade](#upgrade) · [Focused checks](qualification.md) · [Results in JSON](qualification.json) · [Package record](release.json)

## [P1][Bug] Clear a stale CUDA error on two-GPU startup · [#504](https://github.com/jpezzulli/pennyroyal/pull/504)

On a machine under memory pressure, one GPU worker can fail to pin the shared host cache while the other succeeds. In 3.5.2, Penny retried the same buffer after one second. Even when that worked, CUDA could hand the first error back to the next operation.

Penny now clears that specific error after a successful retry. Other errors still reach the caller. Keep your existing host cache budget.

Thanks to [paulorsjr](https://github.com/paulorsjr) for the report and reproducer. [Issue #492](https://github.com/jpezzulli/pennyroyal/issues/492) tracks the remaining field check on two cards under memory pressure through the first generated answer.

## [Enhancement] Give Nano the choice to reason before JSON · [#506](https://github.com/jpezzulli/pennyroyal/pull/506)

In 3.5.2, asking for `json_schema` or `json_object` without a thinking budget forced Nano straight into the answer. With strict thinking off, Nano can now start the JSON immediately or reason first. The same format rules apply to the answer either way.

**If you added a thinking budget just to let Nano reason, you can remove it.** Keep an explicit budget when you want to limit reasoning. Leave enough room in the total output limit for the answer.

We asked Nano how many integers from 1 to 1,000 are divisible by 3 or 5 but not by 7. It returned the correct count, 401, on all six requests with the budget omitted or set to 4,096. With a budget of zero or one, all four answers were valid JSON and all four counts were wrong. [See the individual results](qualification.md#structured-output).

Thanks to [rolo](https://github.com/rolo) for [the example that exposed this](https://github.com/jpezzulli/pennyroyal/issues/505).

## Upgrade

- **Native 3.5.2** — [Switch the existing editable checkout to 3.5.3](../../BUILD.md#from-352) and restart Penny. You can reuse the environment and compiled modules in place.
- **Docker** — [Get the matching launcher files](../../docker/pennyroyal/README.md#get-the-launch-files) and select `ghcr.io/jpezzulli/pennyroyal:v3.5.3`. Update any saved image pin before you [regenerate your launch folder](../../CONFIGURE.md#update-the-setup-files).

Keep your weights, coding map and cache settings. A new source revision can select a new disk cache directory, so the first request may need to rebuild its prefix.

[Previous release](../3.5.2/README.md) · [Speed and cache measurements](../../RESULTS.md#penny-royal-352) · [Contributors and thanks](../../README.md#contributors-and-thanks)
