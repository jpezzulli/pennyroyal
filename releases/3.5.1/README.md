# Penny Royal 3.5.1

Two fixes matter most if you run Mistral 5 Nano, including Heretic. A long conversation with several large images could take the server down. On two GPUs, Nano doubled the host cache budget. You asked for 32 GB and got 64 GB. This update fixes both problems.

**Keep your Nano HiCache setting at 32 if you want 32 GB total.** If you had to set 16 to get 32 GB, put it back to 32. Leave the setting blank for 32 GB on two GPUs or 48 GB on one. Flash-Next keeps its 32 GB **per rank** default.

[All releases](../README.md) · [Upgrade](#upgrade) · [Measurements](qualification.md) · [Structured results](qualification.json) · [Package record](release.json)

## Fixes for Nano

### [P0][Bug] Keep image-heavy conversations running · [#478](https://github.com/jpezzulli/pennyroyal/pull/478)

The vision encoder built a single attention mask across a group of images. Doubling the number of equal-sized images made that mask four times larger. Penny now encodes each image separately and preserves their order. For ten 896 × 896 images, the largest mask drops from **3,200 MiB to 32 MiB**. A single 1,540 × 1,540 image still needs about 279 MiB for its mask.

On one RTX PRO 6000 we built a 14-image conversation on Heretic, continued it with text, added another full-size image and then changed that image. Three other requests were generating during each image update. The server answered both updates correctly and stayed up. [Image checks and timings](qualification.md#image-memory) · [Original report](https://github.com/jpezzulli/pennyroyal/issues/473)

### [P1][Bug] Honor one host cache budget on two GPUs · [#474](https://github.com/jpezzulli/pennyroyal/pull/474) · [#475](https://github.com/jpezzulli/pennyroyal/pull/475)

In 3.5.0, Nano counted the requested RAM budget once for each GPU. The allocator now fits shared pages and both ranks’ private recurrent state into one budget. It rounds down to complete pages and checks that enough space remains for each pool. Leave room for model loading, the runtime and the operating system. [Sizing and startup](../../configs/pennyroyal/LECHONK.md#two-gpus)

### [P1][Bug] Agree on what to restore before prefill · [#472](https://github.com/jpezzulli/pennyroyal/pull/472)

Both ranks now use the prefix the cache actually matched. Previously they could rely on a request range that the scheduler had yet to fill in or that described an earlier turn. The fix covers partial restores, recurrent state and continuing the request after a restore.

## Decode and cache changes

| Change | What happens in 3.5.1 |
|---|---|
| [P1][Performance] [Nano on two GPUs](https://github.com/jpezzulli/pennyroyal/pull/479) | Each rank can run the optimized input and output projections, convolution and recurrent updates on its local share of the model. The ranks combine the results once. |
| [P2][Performance] [Long Nano conversations](https://github.com/jpezzulli/pennyroyal/pull/476) | For a single request at 262,144 tokens or more, Nano can put spare GPU blocks to work selecting history during four-position verification. The existing single-GPU tie rule can select different positions with equal scores. |
| [P2][Performance] [Nano expert overlap](https://github.com/jpezzulli/pennyroyal/pull/477) | On one GPU, eligible four-position verification finishes routed experts on a second stream while other work continues. The model waits for the result before using it. |
| [P2][Performance] [Nano two-GPU disk lookups](https://github.com/jpezzulli/pennyroyal/pull/466) | When a KV page is missing, Penny stops checking companion files beyond the gap. Missing index or scale data can shorten the reusable prefix further. |
| [P2][Bug] [Mamba cache eviction](https://github.com/jpezzulli/pennyroyal/pull/458) | Both models account for the recurrent state a continuing request already owns. In a full-pool test a continuation went from asking for three evictions to zero. A new request still asked for three. |
| [P2][Performance] [NIXL FILE cleanup](https://github.com/jpezzulli/pennyroyal/pull/438) · [quota checks](https://github.com/jpezzulli/pennyroyal/pull/465) | Penny skips age sorting when it has nothing to evict and estimates disk growth between full scans. Flash-Next keeps both PLE files in the same eviction group as their page. |

**Disk budgets remain soft.** With a positive quota the cleaner scans at the first check, then at the first check after five minutes or sooner under pressure. On a shared disk, unrelated writes can bring a scan forward and deletions can hide growth until the next scan. Leave free space for temporary overruns. [How disk cleanup works](../../docs/architecture/MEMORY-AND-PERSISTENCE.md#disk-cleanup)

[Enhancement] [Nano draft recorder](https://github.com/jpezzulli/pennyroyal/pull/462) is an optional research tool. When enabled, it saves draft features and verification outcomes locally and uses additional GPU work and disk space. Recording defaults to off. Nano still verifies all four positions.

## What we checked

On one RTX PRO 6000, official Nano averaged **196.87 tok/s** with one request and **759.00 tok/s** with eight generating together, up 6.81% and 3.16% from 3.5.0. Flash-Next averaged **225.84 tok/s** with one request and **735.33 tok/s** with seven, up 8.34% and down 3.05% respectively. The first six-request Flash-Next batch took 15.691 seconds to first token at the median. The repeat took 0.455 seconds. [All runs, peaks and sample counts](qualification.md#generation)

A 489,921-token Flash-Next prompt took **35.421 seconds** of scheduler prefill, down from 38.936 seconds. Switching the FILE byte limit between 96 GiB and zero gave opposite results on two prompt variants. [Disk limit comparison](qualification.md#cold-prefix-prefill)

Both models recovered history from RAM, reopened the disk cache after restart and answered correctly on both sides of a conversation edit. [Cache timings](qualification.md#cache-recovery)

[Focused qualification](qualification.md) separates the native runs on one RTX PRO 6000 from the two-rank CPU and Gloo checks. It includes the requests that ran out of output budget and their reruns. The [3.5.0 report](../../QUALIFICATION_3.5.0.md) retains the full reasoning suite, client checks and million-token run with their original dates and settings.

## Upgrade

### Native

Follow [Update an existing install](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.5.1/BUILD.md#update-an-existing-install) to fetch and select the 3.5.1 tag, then run the checks for 3.5.0 installations. Keep your weights, draft map, working environment and cache paths. Verify the editable install points to the updated source. Check the four compiled modules and restart with the **Penny Royal 3.5.1** banner. A changed GPU kernel can compile on first use.

For Nano on two GPUs, set the total host budget once. For example, `--tp-size 2 --hicache-size 32` gives the pair 32 GB. Review any saved `PENNY_HICACHE_SIZE_GB` override. The automatic GPU KV limit is a separate setting.

### Docker

[P3][Maintenance] [New package name](https://github.com/jpezzulli/pennyroyal/pull/461)

**The image name changes with 3.5.1.** Flash-Next, official Nano and Heretic use the same image. Your checkpoint, settings and startup files stay on the host.

| Version | Image tag | Package |
|---|---|---|
| 3.5.1 | `ghcr.io/jpezzulli/pennyroyal:v3.5.1` | [Verified image](https://github.com/users/jpezzulli/packages/container/pennyroyal/1852092822) · [Checks on both profiles](qualification.md#container-verification) |
| 3.5.0 | `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.5.0` | [Published](https://github.com/users/jpezzulli/packages/container/sglang-rtxpro6000/1846147578) |

Keep your current folder and image together for rollback. At upgrade, [download the matching files](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.5.1/docker/pennyroyal/README.md#get-the-launch-files) in a new folder or [regenerate them](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.5.1/CONFIGURE.md#update-the-setup-files). Update any image tag or digest in the wizard, `run.sh` or Compose. Put host options before `--` and recipe options after it.

### Guided setup

The [wizard](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.5.1/CONFIGURE.md) now ships with both model choices and accepts image tags and SHA-256 pins. These updates first shipped as a separate setup download for 3.5.0. Choose `lechonk` for either the official model or Heretic, then point it at your checkpoint. [Feature] [Guided setup](https://github.com/jpezzulli/pennyroyal/pull/451) · [P2][Bug] [Image pins](https://github.com/jpezzulli/pennyroyal/pull/463)

## Thanks

Thanks to **[alphabetc1](https://github.com/alphabetc1)** for the [SGLang allocation fix](https://github.com/sgl-project/sglang/pull/38151) we carried in [#458](https://github.com/jpezzulli/pennyroyal/pull/458), to **[yundddd](https://github.com/jpezzulli/pennyroyal/issues/473)** for reporting the vision crash and to the people who brought us two-GPU cache failures. [Contributors, borrowed work and credits](../../README.md#contributors-and-thanks) · [Source lineage](../../docs/development/PROVENANCE.md)
