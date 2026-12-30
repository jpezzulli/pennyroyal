# Penny Royal 3.5.4

An agent reads a long conversation, calls a tool and sends the result back. The next turn should pick up where the agent left off. In one of our Unbound tests, Penny had 192,384 tokens in cache and still had to process most of the conversation again. With 3.5.4 the first token came back in **0.43 seconds instead of 10.46**.

[All releases](../README.md) · [Upgrade](#upgrade) · [Focused checks](qualification.md) · [Results in JSON](qualification.json) · [Package record](release.json)

## [P2][Performance] Keep a useful place to resume · [#513](https://github.com/jpezzulli/pennyroyal/pull/513)

Flash-Next and LeChonk need two things to resume a conversation. The attention cache holds the previous tokens’ keys and values. A Mamba checkpoint holds the model’s running state at a specific position. Penny can resume only where both match.

When the host cache filled up, a checkpoint at the end of the prompt looked expendable once the model had generated more tokens. But the next request can take a different branch. For example, a tool result may follow the visible answer without the reasoning that produced it. The newer checkpoint then belongs to a different history.

Penny now marks the end of the prompt and keeps that checkpoint in the normal eviction order. It can still make room for newer conversations. On the [192,470-token follow-up](qualification.md#when-the-host-cache-was-full), that change cut scheduled input from **158,464 tokens to 128** with all 202 host checkpoint slots occupied.

## [P2][Maintenance] Use the same cache engine on one GPU and two · [#511](https://github.com/jpezzulli/pennyroyal/pull/511)

LeChonk now uses Rust TreeCore on one GPU as well as two. That brings the checkpoint change to the single-card recipe. Keep your existing HiCache budget. Nano defaults to 48 GB on one card and 32 GB total across two.

## [P2][Maintenance] Make startup predictable · [#512](https://github.com/jpezzulli/pennyroyal/pull/512)

**One serving stack.** We’ve deprecated the Python HTTP server and the Python cache tree because we can’t effectively maintain and test two serving stacks in parallel. Flash-Next and LeChonk now require Rust HTTP and Rust TreeCore, whether you use a launcher or run `sglang serve` directly.

If a required module is missing, startup identifies it. If you pass server TLS options, Penny stops before it creates workers. To serve HTTPS, put a reverse proxy in front of Penny and keep the HTTP listener on a trusted network.

## Upgrade

- **Native 3.5.3 or 3.5.2** — Update the checkout, [rebuild `mem_cache.so`](../../BUILD.md#from-353) and restart. Keep your existing HTTP, sampler and FlashInfer builds. If you are upgrading from 3.5.1 or 3.5.0, [rebuild both Rust modules](../../BUILD.md#from-351).
- **Docker** — Use the [matching host launch files](../../docker/pennyroyal/README.md#get-the-launch-files) with `ghcr.io/jpezzulli/pennyroyal:v3.5.4`. Update any saved image pin before you [regenerate the launch folder](../../CONFIGURE.md#update-the-setup-files).

Keep your model, map and cache settings. A new revision can select a fresh disk namespace. Check for **Penny Royal 3.5.4** and **Tree Core: RustUnifiedTreeCore** at startup.

[Verified Docker image](https://github.com/jpezzulli/pennyroyal/pkgs/container/pennyroyal) · [Image checks](qualification.md#hosted-image) · [Previous release](../3.5.3/README.md) · [Cache and generation results](../../RESULTS.md#penny-royal-354) · [Contributors and thanks](../../README.md#contributors-and-thanks)
