<a id="memory-recovery-and-automatic-capacity-calculation"></a>

# Memory and persistence on Flash-Next

A long conversation uses several pools of memory. The **context limit** controls
how long one request can be. The **GPU key/value (KV) pool** holds tokens shared
across requests. **HiCache** keeps reusable conversation state in system RAM,
and **NIXL FILE** can save it to disk across restarts.

Two other kinds of data live outside those pools. The PLE embedding table holds
model weights. The startup caches save work when loading those weights. Turning
off NIXL leaves the embedding table, startup caches and RAM tier in place.

## Planning a single-GPU installation

For [LeChonk Nano](../../configs/pennyroyal/LECHONK.md#data-and-cache-restarts),
the host cache defaults to 48 GB on one GPU or 32 GB total on two and disk
caching starts off. In 3.5.0, Nano doubled the two-GPU budget. Keep a
setting of 32 for 32 GB total in 3.5.1 and later.
For both models, use `--hicache-size` for the host budget and
`--nixl-storage-base` for the native FILE storage root when disk caching
is on. [Launcher upgrade](../../RUN.md#upgrading-your-launcher)

On [3.5.2](../../releases/3.5.2/qualification.md#settings), official Nano held 5,047,360 tokens on the GPU and 7,419,392 in RAM with the same 48 GB host allocation. Those tokens are shared across requests. A single request still has a 1,048,576-token limit. The mapped vocabulary is shared before GPU sizing and the four KV scale values now take four bytes in total. New Nano disk writes use a separate `packed_kv_gdp_index_kv_exp8_v2` namespace. Old pages remain available to the matching older installation. [Restore timings](../../releases/3.5.2/qualification.md#cache-recovery)

These are the defaults for `next`, the Flash-Next ModelOpt NVFP4 recipe with
native NEXTN and FR-Spec, in Penny Royal 3.5.4. The conversation cache runs on
the Rust cache tree; a buffer-only host tier is not supported there and stops
startup before any pool is mounted.

| Resource | Default | What to plan for |
|---|---|---|
| Context | 524,288 tokens per request | The prompt, tool history and generated output share this limit. |
| GPU KV pool | Automatic | Check `max_total_num_tokens` after startup. The pool must serve all active requests. |
| Request and recurrent state capacity | 7 requests, 36 device Mamba slots | More slots reserve memory that could otherwise hold KV. |
| HiCache | 32 GB of host RAM | `PENNY_HICACHE_SIZE_GB` uses decimal GB. This one budget covers cached KV, sparse index keys and the host Mamba pool. |
| RAM-backed PLE | 47.68 GiB for the tested FP8 table | Allow this **in addition** to HiCache, or use the [NVMe option](../configuration/NVME-PLE.md). |
| Startup files | Under `$CACHE_BASE/sglang` or `/cache/sglang` in Docker | The tested model used 3.88 GiB for packed scales and 16 MiB for a bulk loading plan, plus separate compiler caches. |
| Conversation storage | NIXL on | Use a writable local filesystem. [Disk cleanup](#disk-cleanup) depends on the selected recipe. |

On the tested checkpoint, the default 32 decimal GB HiCache budget and the
FP8 PLE table together account for about **77.5 GiB of host RAM** before
other allocations. The host Mamba pool is carved from the same tier, not
added on top of it: the December 18 run moved **6.77 GB** from the KV and
index share onto host Mamba inside its 48 decimal GB tier, taking that share
from 4.57 to **11.34 GB** and holding **193 host Mamba slots** — its own
pool, separate from the 36 device slots. Leave additional room for
loading weights, server processes, media handling and the operating system.
The RAM check that selects buffered expert reads is separate from this budget.
When available memory is low the loader can use direct reads.

## Flash-Next GPU allocation

Penny sizes the GPU pool after loading the model. On one GPU, FR-Spec uses
losslessly [packed expert scales](https://arxiv.org/abs/2612.19178). The kernel reconstructs the original FP8
scale bytes during inference. Penny releases the packing scratch space before
sizing KV, and shares the draft vocabulary there too. Selecting the model’s
default scales leaves less space for KV.

| Recipe | Static GPU memory fraction | Expert scales |
|---|---:|---|
| `next`, one GPU | 0.97 | Packed by default |
| `next`, two GPUs | 0.94 | Model’s default scales |

The static fraction covers model and cache allocations together.
`MAX_TOTAL_TOKENS` can cap the shared pool. Increasing it cannot extend
the context limit or guarantee that several maximum-length requests will fit
together.

The [matched December 8 comparison](../../RESULTS.md#packed-expert-scales) kept
six request slots and 36 Mamba slots throughout. The pool held 1,134,720
tokens with default scales, 1,336,128 with packed scales and 1,134,720 after
switching back. Packing made room for **201,408 more tokens (+17.75%)**.

<a id="what-fit-in-322"></a>

### What fit in 3.3.0

| One 96 GB RTX PRO 6000, packed scales | Request / Mamba slots | HiCache | Shared GPU KV tokens |
|---|---:|---:|---:|
| [December 18 native run](../../RESULTS.md#penny-royal-33), fixed W4, xhigh | 7 / 36 | 48 GB, host Mamba share 11.34 GB | 1,513,408 |
| [December 19 container](../../releases/3.3.0/release.json), fixed W4, NIXL off | 7 / 36 | 32 GB | 1,513,408 |
| [December 11 native run](../../RESULTS.md#penny-royal-322), adaptive width | 6 / 36 | 37 GB | 1,335,936 |
| [Local and hosted images](../../releases/3.2.2/release.json), tiered width with NIXL off | 4 / 24 | 32 GB | 1,386,880 cold, 1,386,752 warm |

These are measured allocations. The launches used different settings. On the
host side, the December 18 tier stored **2,591,680 tokens** and **193 host
Mamba slots** within its 48 GB budget, and the December 19 container launch with the
default 32 GB tier stored **2,046,912 tokens**. Both of those checks turned
the disk tier off; `NIXL=off` is an opt-out, not the default. To
adjust concurrency, see the [six-request example](../../RUN.md#optional-six-request-flash-next-profile)
and check the pool and request limit your own server reports.

Flash-Next also needs recurrent state. The `none` setting for GDN MTP cache
mode skips intermediate speculative state snapshots. After verification,
Penny replays accepted steps to recover the state and keeps the corresponding
PLE data. The memory estimate still includes convolution rollback windows.
[Backend details](BACKENDS.md#attention-and-speculative-verification)

## HiCache and NIXL

A matching prefix lets Penny skip work it has already done. GPU memory serves
active requests. HiCache keeps reusable prefixes in host RAM using page-first
layout, kernel transfers and write-through. With NIXL enabled the POSIX FILE
backend also stores prefix state on local disk using `io_uring` and direct I/O.

A Flash-Next restore needs more than attention KV. It also needs the native
prediction head’s KV, compressed sparse-attention index keys, recurrent state
and matching PLE history. If a required part is missing, Penny can reuse a
shorter complete prefix and recompute the rest. Keep the conversation in
your client and send the history with the next turn. The disk cache is
disposable and cannot reconstruct a chat transcript for you.

### Host Mamba slots

If a new prompt writes little or nothing to disk after a busy period, check
the host Mamba pool. Each write needs room in RAM for recurrent state.
A prompt can hit the GPU cache on an immediate retry even if nothing
survives a restart.

After [adjusting the host Mamba share](../../CONFIGURATION.md#adjust-the-host-mamba-pool),
restart and check each rank. At startup, `Mamba host pool bias` shows the
old and new allocations when the share increases. Send a request and look
for `mamba_used` and `mamba_total` in the `mamba match` log. Compare the
host slot count with the GPU setting `MAX_MAMBA_CACHE_SIZE`.

In [Paulo’s 3.3.1 TP2 report](https://github.com/jpezzulli/pennyroyal/issues/217#issuecomment-7888411506),
20 GB of HiCache per rank with a 2 GB shift raised the Mamba share from
0.57 to 2.57 GB. Each rank had **87 host slots and 48 GPU slots**.
With 87 of 87 host slots in use, a new prompt still wrote 2,318 files.
After restart, resending it restored 24,064 tokens on both ranks.
This is one working configuration. The required capacity depends on the
workload. Check `cached_storage_len` after restart to verify disk reuse.

### Three independent uses of disk

| Data | Location | When it helps |
|---|---|---|
| Conversation state | `NIXL_STORAGE_BASE`, or `/nixl` in Docker | A later request has the same prefix, including after a restart. |
| Expert placement plan and packed scales | `bulk_plan/` and `packed_scales/` under the [startup cache root](../../CONFIGURATION.md#startup-caching) | The next single-GPU FR-Spec launch can reuse verified model-loading work. |
| Optional NVMe PLE table | Prepared snapshot selected by `PENNY_PLE_NVME_MODEL` | Streams embedding rows from SSD instead of keeping the full table pinned in RAM. |

A warm model start can still have a cold conversation cache. In particular,
`NIXL=off` keeps the GPU and HiCache tiers active but removes disk-backed
conversation reuse. For mounted Docker startup files, pair that setting with
`--no-nixl` in `run.sh`. [Container instructions](../../docker/pennyroyal/README.md#optional-disk-caching)

## Representation namespaces

At startup, check the reported NIXL directory. Penny looks there for
compatible prefix data. The [namespace helper](../../scripts/pennyroyal/derive_namespace.py)
adds a 12-character hash suffix and checks the full identity in
`namespace-identity.json`. A conflicting manifest stops startup.

If a restart unexpectedly starts cold, compare the printed directory with the
previous one. These changes can select a new directory.

- Moving or changing the checkpoint, changing the checkout path, switching
  Git revisions or editing tracked files. Even a documentation-only commit
  changes the source identity.
- Changing GPU count, request or Mamba slots, context, page layout, precision,
  PLE placement or the NVMe overlay.
- Changing the chat template, media backend or device, FR-Spec token map,
  width policy or GDN prefill accumulation mode.

The [FR-Spec launcher](../../configs/pennyroyal/serve-flash-next-frspec.sh) and
[Python startup helper](../../scripts/pennyroyal/frspec_launch.py) supply the full
set of fields, including the effective online FP8 mode and PyTorch version.
Changing only `MAX_TOTAL_TOKENS` affects available capacity and leaves the
stored page format alone. Within a namespace, changing `SERVED_MODEL_NAME`
can also cause a miss. Slashes in the name become hyphens, so `team/model` and
`team-model` use the same key. [Model identity](../../CONFIGURATION.md#models-paths-and-identity)

### Disk cleanup

In 3.5.0, a complete NIXL FILE restore refreshes the age of each recovered
page group. This helps a frequently reused system prompt survive when
newer, one-use requests compete for space. A RAM or GPU hit leaves the disk
timestamp unchanged. Rank zero queues updates after all ranks have the
required data and matching Mamba state.

Refresh is best effort. A full queue can drop an update and cleanup already
due can evict the page first. Shutdown allows up to 90 seconds for pending
refreshes. A filesystem call already in progress can finish later.

With the default zero budget, the cleaner skips the full scan while filesystem
usage stays below 85% with the supplied settings. In the published 3.5.0
release, a positive budget caused a scan and an age sort on every check.
In 3.5.1 the cleaner skips the sort when the cache is within budget and
no page group sits on a filesystem under pressure.
See the [Flash-Next prefill measurements](../../RESULTS.md#flash-next-prefill-slowdown).

<a id="disk-limits-on-dev"></a>

#### Disk limits in 3.5.1

Two limits can trigger cleanup. The supplied [FR-Spec configuration](../../configs/pennyroyal/nixl-posix-frspec.toml)
starts cleanup at **85%** filesystem use and targets **80%**.
Other files on the same filesystem count
toward these thresholds.

You can also set `SGLANG_HICACHE_NIXL_MAX_CACHE_GB` to a soft budget in **GiB**
for the active namespace. At `200`, cleanup aims for 180 GiB after usage
exceeds 200 GiB. Writes can temporarily exceed the budget. Zero disables
the byte limit and leaves filesystem thresholds active. Neither mechanism
cleans up inactive namespaces. Before retiring one, check which directory
each running server uses. [Disk budget settings](../../RUN.md#limit-nixl-disk-use)

With a positive budget, the cleaner measures the active cache on its first
check. Between scans it adds increases in filesystem usage to that estimate.
It checks disk pressure every cycle (normally every 30 seconds) and scans
the cache again on the first check after five minutes, or sooner if the
estimate exceeds the budget or disk space runs low.

On a shared drive, other applications can trigger an early scan. Their
deletions can also hide cache growth until the next scan. The cleaner
checks the space actually allocated to cache files before evicting any
pages for the budget. Leave enough free space for temporary overruns.

## Restart evidence

[3.5.1 cache checks](../../releases/3.5.1/qualification.md#cache-recovery) distinguish a RAM
restore on a running server from a FILE restore after a process restart.

[3.5.0 restore tests](../../RESULTS.md#disk-restore-and-branching) cover Flash-Next and Nano, including changes in the middle of a cached conversation.

In 3.3,
the December 18 run at `50338b41558` cold-retrieved all three keys in
**489,921 tokens**, and a separate
fresh-process check at `7e32f9f4b5f` restored **31,936 of 31,940 tokens**
plus Mamba state from NIXL FILE and returned all three keys
([results](../../RESULTS.md#penny-royal-33) ·
[qualification by revision](../../RESULTS.md#qualification-by-revision)). The
December 11 3.2.2 checks at `0e1ce6eadcf` recorded the same pair against two
different prompts ([earlier results](../../RESULTS.md#penny-royal-322)). The focused December 18 run
and the December 19 container check each disabled NIXL explicitly;
`NIXL=off` is an opt-out, not the default. The 3.2.2 local and hosted images
both reused startup files with NIXL off.

To check a restore, restart with the same namespace and resend the same
serialized prefix. In the request timing log, `cached_storage_len` counts
tokens actually reused from disk. `storage_loaded_len` can include data
fetched but never used. The total cached-token count alone can also include
GPU and host hits. [Request counters](../../python/sglang/srt/managers/schedule_batch.py)

For field reports and limits, see [two-GPU results](../../COMMUNITY-RESULTS.md#flash-next-on-two-gpus)
and [known limitations](../../LIMITATIONS.md#hicachenixl).

## Earlier measurements and implementation history

The [3.2.2 archive](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.2.2/MEMORY-AND-PERSISTENCE.md)
preserves the original allocation tables, commit references and test conditions.

The local FILE backend gives overlapping path registrations distinct device
IDs and splits large transfers to fit the staging buffer. The corresponding
upstream submissions [#36520](https://github.com/sgl-project/sglang/pull/36520)
and [#36524](https://github.com/sgl-project/sglang/pull/36524) closed without
merging.

### v2.3 FR-Spec allocation and cache identity

The early FR-Spec configuration held 824,384 KV tokens with a 65,536-row BF16
draft head. Its tests included two dependent turns on a restored 490K
conversation. The token-map content hash separates FR-Spec cache identities.

### v2.5.0 Flash-Next precision and PLE placement

The [online FP8 checks](../configuration/FP8.md) and [NVMe PLE tests](../configuration/NVME-PLE.md) used the
older 824,384-token pool. A separate explicit 1,000,000-token run kept the
same 524,288-token request limit. In one v2.5.0 online FP8 restart, Penny
restored 489,984 KV tokens and two Mamba states and recomputed five tokens.

### Earlier RecoverSSM measurements

Removing the 1.05 GiB of intermediate speculative state increased the measured
pool from 745,600 to 824,384 tokens at 24 Mamba slots. The earlier estimator
and static fraction differ from the current recipe.

### Qwen3.8-27B/DFlash2 GPU allocation

Penny Royal deprecated 27B and both DFlash2 profiles in 3.2. The historical
27B setup used 96 GB of host memory for target KV and Mamba state plus
24.83 GB for draft cache. [3.2.2 configuration](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.2.2/CONFIGURATION.md#legacy-profiles)
