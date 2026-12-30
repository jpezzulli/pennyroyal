# Run Penny Royal on RTX PRO 6000 Blackwell

The default native development recipe runs Qwen3.8 Flash-Next ModelOpt NVFP4 with its native
NEXTN prediction head and FR-Spec. Use the original checkpoint shards.
Use `next` on one or two RTX PRO 6000 Blackwell cards. For
[LeChonk Nano](configs/pennyroyal/LECHONK.md), use its native
launcher or its [host startup file](docker/pennyroyal/README.md#lechonk-nano) with the same image.

From 3.5.2, [update the editable checkout and restart](BUILD.md#from-352). For a 3.5.1 upgrade, [rebuild the Rust HTTP module](BUILD.md#from-351). For a new install, [build the native runtime](BUILD.md) first. For Docker, use the
[container guide](docker/pennyroyal/README.md). The [configuration reference](CONFIGURATION.md)
covers launch settings and what changes after a restart.

## Configure and run

The optional [configurator](CONFIGURE.md#before-you-start) saves the
model path, GPU selection and cache directories. Choose `next` for Flash-Next
or `lechonk` for Mistral 5 Nano, including Heretic. To use command-line
switches directly, see [Flash-Next](#launch-flash-next-with-fr-spec) or
[LeChonk Nano](configs/pennyroyal/LECHONK.md#launch-options).

```bash
./configure-penny
```

Use the timestamped path it prints. Add `--check` to validate the saved
settings, then run the command without it to start Penny.

```bash
./run-penny --config /path/to/saved.env --check
./run-penny --config /path/to/saved.env
```

To run the recipe directly, follow [Common setup](#common-setup) and
[launch Flash-Next](#launch-flash-next-with-fr-spec) in the same shell.
Restart the server after changing settings.

<a id="launch-27b-with-dflash2"></a>
<a id="launch-flash-next-without-fr-spec-alternative"></a>
<a id="launch-flash-next-with-dflash2"></a>

**Upgrading from 3.2.** Keep existing `next` settings or use a fresh
configuration. The [3.2.2 instructions](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.2.2/RUN.md)
remain available for the retired `next-plain`, `27b` and `next-dflash2` launchers.

<a id="launch-flash-next-with-fr-spec-v23"></a>

For the 2.3 release, see the [original Flash-Next command](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v2.3.0/RUN.md#launch-flash-next-with-fr-spec-23).
For current installations use the [current Flash-Next recipe](#launch-flash-next-with-fr-spec).

## Upgrading your launcher

After the [3.3.x rebuild](BUILD.md#from-331-or-330), keep your model and
cache directories. If you use `./run-penny --config`, your saved `next`
file still works. Pass model options directly to the recipe when you want
to control them from the command line.

If you copied or modified the 3.3.1 recipe, **replace that copy with a
short script that calls the current recipe**. The checkout now handles
setup, checks and `sglang serve`. Keep its helpers in the checkout.
For a script outside the checkout, set `REPO_ROOT` to the checkout's
absolute path. Update your service to run your new script.

### Before and after

Here is a 3.3.1 Flash-Next wrapper with a custom 48 GB host cache.
The default is 32 GB per rank. Use your existing paths and budget.

```bash
export REPO_ROOT=/path/to/pennyroyal
export CUDA_VISIBLE_DEVICES=0
export TARGET_MODEL=/models/RadixArk-Qwen3.8-Flash-Next-NVFP4
export CACHE_BASE="$HOME/.cache/pennyroyal"
export TP_SIZE=1
export PENNY_HICACHE_SIZE_GB=48
export NIXL=on
export NIXL_STORAGE_BASE="$HOME/.local/share/pennyroyal/nixl"
bash "$REPO_ROOT/configs/pennyroyal/serve-flash-next-frspec.sh"
```

The same launch on 3.5.3 puts the settings in one command.

```bash
export REPO_ROOT=/path/to/pennyroyal
export CUDA_VISIBLE_DEVICES=0
exec bash "$REPO_ROOT/configs/pennyroyal/serve-flash-next-frspec.sh" \
  --model-path /models/RadixArk-Qwen3.8-Flash-Next-NVFP4 \
  --cache-base "$HOME/.cache/pennyroyal" \
  --tp-size 1 \
  --hicache-size 48 \
  --nixl on \
  --nixl-storage-base "$HOME/.local/share/pennyroyal/nixl"
```

Keep GPU visibility and [process settings](#optional-host-and-launcher-controls)
above the command. A switch overrides its matching environment variable.
Omit the switch to keep an existing export or use the recipe default.
Give each switch once. For automatic KV sizing, omit `--max-total-tokens`
and clear any old `MAX_TOTAL_TOKENS` cap.

- [Editable Flash-Next launcher](configs/pennyroyal/flash-next.sh.example).
  Copy this example anywhere, set `REPO_ROOT` if needed and edit the values.
- [Nano launcher](configs/pennyroyal/LECHONK.md#launch-options).
  Use `serve-lechonk.sh` for the official or Heretic checkpoint.
- [Docker launch files](docker/pennyroyal/README.md#get-the-launch-files).
  Replace or regenerate the host folder. The new `./run.sh` accepts host
  options before `--` and [recipe options after it](docker/pennyroyal/README.md#recipe-switches).

Check the [startup summary](#startup-checks) after restarting. A new
revision can select a new disk namespace under the same storage root.
Leave the previous namespace in place for rollback.

## Common setup

Select the checkout and the devices visible to CUDA. Choose writable cache
directories in the launch command below.

```bash
export REPO_ROOT=/path/to/pennyroyal
export CUDA_VISIBLE_DEVICES=0
cd "$REPO_ROOT"
```

On one GPU, the FR-Spec launcher keeps its startup caches in `bulk_plan` and
`packed_scales` in the `sglang` directory under `--cache-base`. That root
must be writable with or without NIXL. [Startup caching](CONFIGURATION.md#startup-caching)

For native use without disk-backed conversation caching, use `--nixl off` and
omit `--nixl-storage-base`. Keep `CACHE_BASE` writable.
[Docker uses two settings](docker/pennyroyal/README.md#optional-disk-caching).

The native recipes run `sglang serve`. By default the CLI lives at
`$REPO_ROOT/.venv/bin/sglang`. For an external environment, set
`SGLANG_EXE=/path/to/venv/bin/sglang`. With only `PYTHON` set, the recipe
uses the `sglang` beside that interpreter. Keep both in the same environment.
For the [Rust server, Rust cache tree and W4 sampler](BUILD.md#native-extensions-for-the-release),
use the four compiled modules from the same checkout.

If NIXL is installed under a prefix outside the system linker path, add its
`lib64` directory:

```bash
export NIXL_PREFIX=/path/to/nixl-prefix
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

If NIXL is enabled, review the sample NIXL watermarks before first use. The
storage directory must be writable and its filesystem must support the
configured O_DIRECT/io_uring path.

## Launch Flash-Next with FR-Spec

Put the settings in one command or copy the
[editable launcher](configs/pennyroyal/flash-next.sh.example).
The [model directory](BUILD.md#reference-and-measured-checkpoints)
includes the prediction head.

```bash
bash "$REPO_ROOT/configs/pennyroyal/serve-flash-next-frspec.sh" \
  --model-path /models/RadixArk-Qwen3.8-Flash-Next-NVFP4 \
  --cache-base "$HOME/.cache/pennyroyal" \
  --tp-size 1 \
  --reasoning-effort medium \
  --ple-backend ram \
  --hicache-size 32 \
  --nixl on \
  --nixl-storage-base "$HOME/.local/share/pennyroyal/nixl"
```

Run `bash configs/pennyroyal/serve-flash-next-frspec.sh --help` for the full
list, defaults and equivalent environment names. Help needs no model or GPU.
Give each option once. An explicit switch wins over its legacy variable.
An omitted switch keeps the variable or the recipe default. Omit
`--max-total-tokens` **and** leave `MAX_TOTAL_TOKENS` unset or empty for
automatic sizing. Existing `./run-penny --config` files work as before.
For a 3.3.1 checkout use the [3.3.1 launch instructions](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.3.1/RUN.md#launch-flash-next-with-fr-spec).

The default launch listens on port 8001 as `pennyroyal`. Use
`--served-model-name` to change the API name. The bundled
[Froggeric v22.5 template](configs/pennyroyal/templates/README.md)
sets the chat format. Strict thinking filters tool-call markers while
the model reasons on both one and two GPUs.

For two GPUs, export `CUDA_VISIBLE_DEVICES=0,1` and change the command to
`--tp-size 2`. The rank count does not grant GPU access. In Docker, use
`--gpu 0,1` or set `device_ids: ["0", "1"]` in the Compose device reservation.
The two-GPU launch keeps the FlashInfer SM12x backend, uses the model’s default FP8 expert scales
and uses a 0.94 static memory fraction. CUTLASS remains selectable. On the `3.2.0-tp2-test` image, one tester ran out of memory
during a cold prefill at 0.97. Both [3.2.1 community deployments](COMMUNITY-RESULTS.md#flash-next-on-two-gpus)
ran at 0.94. [Discussion #215](https://github.com/jpezzulli/pennyroyal/discussions/215)

The native launcher checks that the tokenizer and bundled 65,536-ID FR-Spec map
are present. With NIXL enabled, it includes the map hash in the cache
namespace. SGLang validates the token IDs. The reduced draft vocabulary
leaves the target vocabulary and acceptance policy unchanged. Gabriel's
[`gabrielolympie/sglang-flashnext-sm120`](https://github.com/gabrielolympie/sglang-flashnext-sm120)
is the source of the reduced-vocabulary work.

| Default | One GPU | Two GPUs |
|---|---|---|
| `PENNY_MTP_POLICY` | `fixed-w4` | `tiered` |
| Requests / device Mamba slots | 7 / 36 | 4 / 24 |
| Static GPU memory fraction | 0.97 | 0.94 |
| Expert scales | Packed | Model’s default scales |

FR-Spec drafts from 65,536 token IDs and verifies against the full target
vocabulary. Fixed W4 verifies four tokens at every concurrency. The tiered
policy uses eight for one request and four for two or more.
[Width policies and overrides](CONFIGURATION.md#speculation-width-policy)

Each request has a 524,288-token context limit. Requests share one GPU KV
pool, sized automatically at startup. On December 18, the [single-GPU
3.3 run](RESULTS.md#penny-royal-33) held **1,513,408 tokens** on a 96 GB
RTX PRO 6000 with packed expert scales and FP8 KV. Two-GPU coverage for
3.5.0 is limited to launch checks on CPU.

### Unknown tool names

Penny returns tool calls to the API client. Check the name and arguments
against the tools the client allows before executing a call. Report an
unknown tool to the model as an error so it can correct the request.

## Smoke through the normal API

Wait for SGLang to report readiness, then check health and send a normal chat
request:

```bash
curl -fsS http://127.0.0.1:8001/health
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"pennyroyal",
    "messages":[{"role":"user","content":"Explain why 17 is prime."}],
    "max_tokens":256,
    "stream":false
  }'
```

Run several ordinary thinking-enabled warmups before measuring. Let requests
finish or cancel them through the protocol; terminal signals do not exercise
normal request cleanup. If you set a custom `SERVED_MODEL_NAME` alias, replace
`"model":"pennyroyal"` above with the exact id that `/v1/models` reports.

### Check Codex compatibility

For a quick check after upgrading from 3.3.0, send the two options that
previously caused HTTP 400. Adjust the address and model alias if needed.

```bash
curl -fsS http://localhost:8001/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "pennyroyal",
    "input": "Reply with the single word READY.",
    "store": false,
    "reasoning": {"effort": "none"},
    "max_output_tokens": 32,
    "client_metadata": {"test": "codex"},
    "include": ["reasoning.encrypted_content"]
  }'
```

Expect a completed response. The server does not echo `client_metadata`
or return encrypted reasoning. Codex can use client-provided tools.
Hosted OpenAI web search remains unsupported.

## Host memory and first start

For Flash-Next, allow **32 GB per rank** for HiCache by default (64 GB total on TP2), plus
about **47.68 GiB** for the RAM-backed PLE table on the measured checkpoint.
For Nano, allow **48 GB total on one GPU or 32 GB total on two** for HiCache.
Leave headroom for loading, the OS, drivers and the filesystem cache.
[Moving PLE to NVMe](docs/configuration/NVME-PLE.md) trades the table’s permanent RAM allocation
for SSD reads. It works independently of the NIXL disk cache.

Allow disk space for the checkpoint, compiler caches and NIXL data.
The first start can spend time hashing weights, compiling kernels and
capturing CUDA graphs. Later one-GPU launches can reuse the
[expert placement plan and packed scales](CONFIGURATION.md#startup-caching).

One built-in JSON-schema warmup runs before readiness. It exercises a stable
grammar/mask path; other schemas, long prefill, media, and concurrency shapes
warm when used.

This page covers the native launchers. For the container
path, use [`docker/pennyroyal`](docker/pennyroyal/README.md); other Docker files
inherited from upstream serve their upstream purposes.

## WSL2 host-memory workaround

If HiCache transfers fail under WSL2, add `--hicache-torch-pinned-alloc on`
to the Flash-Next launch command. For Docker, put it after `--`.

This setting addresses host-memory pointer issues reported under WSL2.
Leave it off on native Linux. If you use `run-penny` with a saved configuration, set
`SGLANG_HICACHE_TORCH_PINNED_ALLOC=true` in that file. Saved settings take
precedence over shell exports. In the beta configurator, choose **WSL2
host-memory workaround** under **Advanced**. For Docker Compose, set the same variable in
your `.env` file using the [host configuration reference](CONFIGURATION.md#host-and-build-controls).

## Startup checks

- Check the banner and short source revision against the checkout or
  [image source](docs/development/PROVENANCE.md#source-identity). Expect **Penny Royal DEV**
  for the [native preview](BUILD.md#development-checkouts) and
  **Penny Royal 3.5.3** for the published release.
- Check the GPU count, width policy, request limit and Mamba slots.
- Check the actual GPU KV allocation and the host pool sizes. Both the
  target and draft use FP8 E4M3 KV by default.
- Confirm the Rust HTTP server started and the cache log shows
  `Tree Core: RustUnifiedTreeCore` for either model on one or two GPUs.
  The 3.5.3 release used `UnifiedTreeCore` for Nano on one GPU.
  If NIXL is on, check the
  namespace and writable storage root. For NVMe PLE, also check that the
  reader opened the prepared snapshot.
- Verify the model ID and [generate a response](#smoke-through-the-normal-api).

[Backends](docs/architecture/BACKENDS.md) · [Memory and persistence](docs/architecture/MEMORY-AND-PERSISTENCE.md)

## Distinguish cache paths

### Choose HiCache RAM size

`--hicache-size` (`PENNY_HICACHE_SIZE_GB`) uses whole decimal GB.
Flash-Next defaults to 32 GB per rank. [Nano](configs/pennyroyal/LECHONK.md#two-gpus)
uses one budget across all ranks, 48 GB on one GPU or 32 GB on two.
If you requested 32 GB for Nano on two GPUs, keep `--hicache-size 32`.
3.5.1 fixed the double allocation in 3.5.0.
A smaller pool holds less conversation history. GPU KV sizing,
the PLE embedding table and the disk budget are separate. To give recurrent
state a larger share of this budget, see [adjust the host Mamba pool](CONFIGURATION.md#adjust-the-host-mamba-pool).

### Limit NIXL disk use

Use `--nixl-max-cache-gb 200` for a 200 GiB budget. The saved or Compose
setting is `SGLANG_HICACHE_NIXL_MAX_CACHE_GB=200`. A quota in the NIXL
TOML takes precedence. Zero leaves disk caching uncapped.

The budget is a soft target for the active cache namespace. On shared drives,
other activity can delay detection of an overrun until the next
[cache scan](docs/architecture/MEMORY-AND-PERSISTENCE.md#disk-cleanup). Cleanup aims for 90%
of the budget. Filesystem watermarks still apply. Old caches from other
versions or configurations and model files are left alone.

### Cache reuse

- **Cold prefill:** no matching GPU radix prefix and no matching NIXL object;
  logs show most tokens as newly computed.
- **Radix reuse:** the same server process retains the prefix in GPU/host state;
  logs show cached tokens without a service restart.
- **Persistent NIXL restore:** restart the service without deleting the selected
  namespace, submit the identical serialized prefix, and verify HiCache/NIXL
  load plus a large restored count and a small recomputed suffix.

A restored-prefix effective rate is different from cold prefill. The namespace
must remain representation-compatible; the helper selects a new directory
after relevant configuration or source changes.

## Optional Flash-Next precision and PLE placement

The launch sets `FLASHINFER_GDN_FP16_ACCUM_MMA=1` for the patched
[FlashInfer SM12x prefill kernels](BUILD.md#flashinfer-sm120-source-integration).
Set it to `0` to opt out. The resolved mode is part of the NIXL namespace.

On eligible SM120 systems, [online FP8](docs/configuration/FP8.md) automatically converts
otherwise-BF16 transformer projections, HyperConnection mix weights and the
output head during loading. NVFP4 experts, routers and PLE keep their
checkpoint formats. GDN state remains BF16 and KV remains FP8. See the
FP8 guide before using the private `SGLANG_SM120_ONLINE_MXFP8` override.

PLE placement is independent. The default is `--ple-backend ram`.
To stream from a prepared local SSD overlay, replace that option with
`--ple-backend nvme --ple-nvme-model /path/on/local-nvme/flash-next-ple`.
Saved files use `PENNY_PLE_BACKEND` and `PENNY_PLE_NVME_MODEL`.

NVMe mode requires the isolated reader and prepared overlay in
[NVME-PLE.md](docs/configuration/NVME-PLE.md). Explicit NVMe errors stop startup. Either PLE
placement can be combined with online FP8.

`nixl-posix-frspec.toml` uses 85%/80% cleaner watermarks for a dedicated cache
filesystem. Review them for your storage.

The [map builder](scripts/pennyroyal/frspec/build_token_map.py) supports a
different tokenizer or corpus. The bundled map defines the supported FR-Spec
profile. A custom map needs separate validation and changes the NIXL namespace. See
[PROVENANCE.md](docs/development/PROVENANCE.md#v23-fr-spec-provenance) for hashes and source
details.

<a id="optional-1000000-token-flash-next-kv-pool"></a>
<a id="optional-six-request-flash-next-profile"></a>

## Request capacity and GPU cache

Leave `MAX_TOTAL_TOKENS` unset for automatic sizing. A manual cap must be a
positive multiple of 64. For example, `--max-total-tokens 1000000` caps the
shared pool at one million tokens. It cannot raise the per-request context
limit or create extra GPU memory.

To keep a six-request Flash-Next setup, use `--max-running-requests 6`
and `--max-mamba-cache-size 36`. Saved files use `MAX_RUNNING_REQUESTS`
and `MAX_MAMBA_CACHE_SIZE`. Clear both saved overrides to use the topology
defaults. [Measured capacities](docs/architecture/MEMORY-AND-PERSISTENCE.md#what-fit-in-322)

<a id="cpu-model-gpu-or-secondary-gpu-media-preprocessing"></a>

## Images in chat

For Chat Completions, send an `image_url` part in a user message. Use a
base64 data URL or an HTTP or HTTPS URL the server can reach. The Rust
worker processes images on the CPU by default. With FFmpeg headers at build time, Chat Completions also accepts [video](CONFIGURATION.md#video-input). See [media device selection](CONFIGURATION.md#image-preprocessing-device) for GPU options.

[Image formats, download limits and allowed hosts](CONFIGURATION.md#image-urls)
· [Codex and Claude Code settings](CONFIGURATION.md#codex-and-claude-code)

## Optional host and launcher controls

Keep process setup above the command. The shell needs `PATH` to locate tools.
Python reads `PYTHONPATH`, `PYTHONNOUSERSITE` and `PYTHONDONTWRITEBYTECODE`
during startup. The dynamic loader needs `LD_LIBRARY_PATH` before loading
native modules. CUDA reads device visibility on initialization. Set an
alternate `CUDA_HOME` before the launcher chooses its compiler and libraries.
OpenMP and MKL can initialize thread pools during imports.

The launcher passes some switches through the environment internally.
The scheduler reads `--auto-numa-bind` (use `off` with external CPU placement).
The host pool reads `--hicache-mamba-extra-gb` to move memory from KV and
sparse attention to Mamba within the same budget. The Rust image worker
reads `--rust-mm-cache-size-mb` in bytes after conversion. The independent
`--mm-preprocess-cache-size-mb` budget applies to Python preprocessing.
For Grafana Live use a credential-free `--grafana-live-url` and an absolute
`--grafana-live-token-file`. The publisher reads the file. Never pass a token.

The launcher defaults `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 4. To use
16 threads for both, set them before launch.

```bash
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
```

`PENNY_BUILD_JOBS` controls the separate four-job build/JIT budget; NVCC uses
one thread by default. Existing per-tool overrides take precedence. These
settings affect compilation, not inference concurrency.

The launchers set `NUMPY_MADVISE_HUGEPAGE=0` to avoid observed huge-page
compaction stalls during CPU image-array allocation. It changes NumPy
allocations in the launched processes; system huge-page policy, GPU pools, and
cache contents are untouched. Set `NUMPY_MADVISE_HUGEPAGE=1` before startup to
restore NumPy's huge-page requests. NumPy reads the setting at import, so a
change requires a server restart. A host-wide `always` policy can still supply
huge pages.

Flash-Next defaults to `medium`. A request can override it with
`reasoning_effort` in Chat Completions or `reasoning.effort` in Responses.
Use `--reasoning-effort` or set `PENNY_REASONING_EFFORT` to change the Flash-Next default. Accepted
values are `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and `max`.
[Nano](configs/pennyroyal/LECHONK.md#clients-and-limits) defaults to `xhigh`
and rejects `none`.

Prometheus metrics are available at `/metrics`. For the optional dashboard,
follow the [Grafana Live guide](configs/pennyroyal/GRAFANA-LIVE.md).
Grafana Live and stall diagnostics default off.

<!-- Compatibility anchors for earlier versions of this guide. -->
<a id="run-qwen38-with-sglang-on-one-rtx-pro-6000-blackwell"></a>
