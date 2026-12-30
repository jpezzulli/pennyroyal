# Run Penny Royal from the prebuilt container

[Get the launch files](#get-the-launch-files) · [Start and verify](#start-and-verify) · [3.5.4 package record](../../releases/3.5.4/release.json) · [Previous image and instructions](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.5.3/docker/pennyroyal/README.md)

**One image runs both models.** The image supplies Penny Royal and its
dependencies. You supply the checkpoint and choose a startup file on the
host. To switch models, stop the server and select the other startup file.
The image stays the same.

**Upgrading from 3.5.3 or 3.5.2?** Use the [3.5.4 launch files](#get-the-launch-files) and update the image tag or digest wherever you pinned it. The image includes the rebuilt Rust cache module for both models. Keep your model, map and host cache budget. Use a [reverse proxy for HTTPS](../../CONFIGURATION.md#serving-requirements).

**Upgrading from 3.5.1?** Keep the package name `ghcr.io/jpezzulli/pennyroyal` and update the image tag or digest in the wizard, `run.sh` or Compose. Nano stores KV scale pages in a new disk namespace. Existing 3.5.0 images remain at `ghcr.io/jpezzulli/sglang-rtxpro6000`.

**Replace the host launch files too.** Download the
[matching files](#get-the-launch-files) in a new folder or [regenerate
them from saved settings](../../CONFIGURE.md#update-the-setup-files).
Keep the old folder paired with the old image for rollback. Pulling a new
image leaves the scripts on your host unchanged.

The new `./run.sh` takes **host options before `--`** and **model options
after it**. For example, in a configured Flash-Next folder,
`./run.sh --port 9000 -- --hicache-size 32` publishes port 9000 and
sets 32 GB of host cache per rank for that run. [More examples](#recipe-switches)

| Model | Host startup file | RTX PRO 6000 Blackwell GPUs |
|---|---|---|
| [Qwen3.8 Flash-Next ModelOpt NVFP4](#flash-next) (default) | `config/start-flash-next-frspec.sh` | One or two |
| [LeChonk Nano](#lechonk-nano) | `config/start-lechonk.sh` | One or two |

For a native install, use [BUILD.md](../../BUILD.md).

## What goes where

```text
Your host
  run.sh                  image, GPUs, port, user and host mount paths
  config/
    start-flash-next-frspec.sh   Flash-Next settings
    start-lechonk.sh             Nano settings
    nixl-posix-frspec.toml       disk-cache settings
  model files             mounted read-only at /models
  compiler/runtime cache  mounted writable at /cache
  optional NIXL cache     mounted writable at /nixl

Container
  Penny Royal runtime, dependencies and bundled templates
  /config                 your selected startup directory, mounted read-only
```

The startup directory is mounted as a directory, so normal editor saves work.
Edit the host files and restart the container to apply changes. No configuration
is copied out of the image and no image rebuild is needed.

## Before you start

- Linux, Docker Engine, a compatible NVIDIA driver and NVIDIA Container Toolkit.
- The original [Flash-Next shards](../../BUILD.md#reference-and-measured-checkpoints)
  or [official Nano checkpoint](../../configs/pennyroyal/LECHONK.md#what-you-need).
- Writable cache directories owned by the UID/GID you will run as.
- <a id="selinux-hosts"></a>**SELinux hosts.** Check that directory labels and ownership
  let the container read the model and startup mounts, write to `/cache`,
  and write to `/nixl` when the disk tier is enabled.
- Flash-Next uses 32 GB of host cache per rank (64 GB on TP2) and about
  48 GiB for the RAM-backed PLE embedding table. Nano defaults to 48 GB of host
  cache on one GPU or 32 GB total on two. Leave room for loading and the OS.
- If using NIXL, a local filesystem supporting its O_DIRECT/io_uring path.

<a id="configure-and-start"></a>

## Get the launch files

Use the launch files from the same release as the image. These commands download the Penny Royal 3.5.4 launcher and configuration templates. [Release notes](../../releases/3.5.4/README.md) · [Release record](../../releases/3.5.4/release.json)

```bash
RELEASE_REF='pennyroyal-v3.5.4'
BASE="https://raw.githubusercontent.com/jpezzulli/pennyroyal/$RELEASE_REF/docker/pennyroyal/launch"
mkdir -p pennyroyal/config
cd pennyroyal
curl -fL "$BASE/run.sh" -o run.sh
for file in start-flash-next-frspec.sh start-lechonk.sh nixl-posix-frspec.toml; do
  curl -fL "$BASE/config/$file" -o "config/$file"
done
chmod +x run.sh
```

[run.sh](launch/run.sh) · [Flash-Next startup](launch/config/start-flash-next-frspec.sh) · [Nano startup](launch/config/start-lechonk.sh) · [NIXL settings](launch/config/nixl-posix-frspec.toml)

## Edit your configuration

In `run.sh`, set the image tag, host model/cache folders, GPU selection, API
port and numeric UID/GID. Select the startup script with `--startup` or
set `PENNYROYAL_STARTUP` to its host path.
Give that identity read access to the model and startup files and write
access to the cache directories you use.

### LeChonk Nano

Use the [four shards, index and tokenizer](../../configs/pennyroyal/LECHONK.md#what-you-need)
from the official checkpoint or Heretic. This example puts the official
checkpoint in `$HOME/models/NemoChonk-Nano-95B-A7B-Preview`. Edit
`config/start-lechonk.sh` to keep your launch settings. This example
starts eight request slots with automatic KV sizing. It leaves disk
caching off and keeps the GPU and host caches.

```bash
mkdir -p "$HOME/.cache/pennyroyal"
./run.sh \
  --startup config/start-lechonk.sh \
  --models "$HOME/models" \
  --cache "$HOME/.cache/pennyroyal" \
  --no-nixl
```

The image includes the [64K coding map](../../scripts/pennyroyal/frspec/README.md#coding-map). The Nano defaults enable rejection sampling at fixed W4 and share the selected vocabulary before automatic KV sizing. The example leaves disk caching off. To match the disk tests, replace `--no-nixl` with `--nixl-root "$HOME/penny-file"` after creating that writable directory and add `-- --nixl on --nixl-max-cache-gb 96`.

If you keep another 64K map at `$HOME/models/my-map.pt`, pass `--speculative-token-map /models/my-map.pt` after the separator. Fixed W4 keeps rejection sampling on with either map.

For a one-run change, put the recipe options after `--`. For example, `-- --speculative-use-rejection-sampling=false` turns off rejection sampling while keeping the map. The stock `run.sh` leaves host `SPECULATIVE_*` variables outside the container. Save persistent choices with [guided setup](../../CONFIGURE.md#lechonk) or set them in the mounted startup script.

For Heretic, put the checkpoint under `$HOME/models` and use its directory
name **inside the container**. Keep all model options after one `--`.

```bash
./run.sh \
  --startup config/start-lechonk.sh \
  --models "$HOME/models" \
  --cache "$HOME/.cache/pennyroyal" \
  --no-nixl \
  -- \
  --model-path /models/NemoChonk-Nano-95B-A7B-Heretic \
  --nixl off
```

For disk reuse, make a writable directory on a suitable filesystem. Check
the watermarks in `config/nixl-posix-frspec.toml` before enabling the cleaner.
This example mounts the disk root and enables NIXL in the recipe.

```bash
./run.sh \
  --startup config/start-lechonk.sh \
  --models "$HOME/models" \
  --cache "$HOME/.cache/pennyroyal" \
  --nixl-root /srv/pennyroyal-nixl \
  -- \
  --nixl on
```

See [Nano launch settings](../../configs/pennyroyal/LECHONK.md#launch-options)
for attention, expert prefill, cache budgets and request limits.

#### Nano on two GPUs

Grant two devices with `--gpu` before the separator. Request two ranks with
`--tp-size` or `--tp` after it. Nano uses a single 32 GB host cache budget
across both GPUs. In 3.5.0 a request for 32 GB gave you 64 GB. Keep 32
or leave the size unset in 3.5.1 and later. If you set 16 as a workaround, restore 32.

For a persistent override, set `PENNY_HICACHE_SIZE_GB` in
`config/start-lechonk.sh`. For one launch, `--hicache-size` after the
separator takes precedence.

```bash
./run.sh \
  --startup config/start-lechonk.sh \
  --gpu 0,1 \
  --models "$HOME/models" \
  --cache "$HOME/.cache/pennyroyal" \
  --no-nixl \
  -- \
  --tp-size 2
```

For disk reuse, replace `--no-nixl` with `--nixl-root /srv/pennyroyal-nixl`
and add `--nixl on` after the separator. Keep caches from different
topologies in their own namespaces.

### Flash-Next

Use `--model-path` after the separator or save `TARGET_MODEL` in
`config/start-flash-next-frspec.sh`. Both take the path **inside the
container**. For example, `./run.sh --models /srv/models -- --model-path /models/MyCheckpoint`
selects `/srv/models/MyCheckpoint` on the host. The startup file also sets
host cache size, GPU count, request capacity and PLE placement.

The [mounted FR-Spec script](launch/config/start-flash-next-frspec.sh)
checks the bundled map and `tokenizer.json` against pinned checksums.
The image’s built-in `next` command follows the [native launcher](../../RUN.md#launch-flash-next-with-fr-spec)
instead. It uses SGLang’s token-ID validation and hashes the map for NIXL
when disk caching is enabled.

On one GPU, the FR-Spec launcher keeps two startup caches under `/cache`,
`/cache/sglang/bulk_plan` and `/cache/sglang/packed_scales`. The next FR-Spec
boot reuses the cached scatter plan and packed expert scales. The launcher
checks the mount and requires it to be writable by the running UID/GID. These
caches do not use the NIXL disk tier.
[Startup caching](../../CONFIGURATION.md#startup-caching)

Single-GPU Flash-Next defaults to medium reasoning, FP8 KV and packed expert
scales. We used xhigh for the native performance runs. Grafana Live is off by
default. The Prometheus `/metrics` endpoint remains available.
[Grafana Live](../../configs/pennyroyal/GRAFANA-LIVE.md)

<a id="profiles-and-checks"></a>

The image’s default `next` command launches Flash-Next with native NEXTN and FR-Spec.
The head drafts from 65,536 token IDs and the target verifies against the
full vocabulary. Strict thinking filters tool-call markers during reasoning
on both GPU configurations.

| GPUs | Width policy | Active requests | Device Mamba slots |
|---|---|---:|---:|
| One | `fixed-w4` verifies four tokens at a time | 7 | 36 |
| Two | `tiered` verifies eight tokens for one request and four for two or more | 4 | 24 |

For two GPUs, pass `--gpu 0,1` to `run.sh` and set `TP_SIZE=2` in the startup file.
`TP_SIZE` does not grant GPU access. With Compose, set `device_ids: ["0", "1"]`
in the device reservation and `TP_SIZE=2` in `.env`.

Leave `PENNY_MTP_POLICY` blank to use the default for your GPU count. You
can also select `adaptive`, which chooses four or eight tokens at one request
and four at higher concurrency. To use the tiered policy on one GPU, edit
this line in the startup file.

```bash
PENNY_MTP_POLICY=tiered          # in config/start-flash-next-frspec.sh
```

The configurator writes the policy into the startup file. Compose reads
`PENNY_MTP_POLICY` from its environment. Each policy uses a separate NIXL
cache namespace. Changing policy leaves the previous cache on disk.

Send images [inline or by URL](../../CONFIGURATION.md#image-urls).
Remote images must be reachable from inside the container. The Rust
image cache is off by default. The `PENNY_MM_PREPROCESS_CACHE_DIR` and
`PENNY_MM_PREPROCESS_CACHE_SIZE_MB` settings apply to Python preprocessing
and do not enable the Rust cache.

### Video on both models

The 3.5.4 Rust image includes the [Chat Completions video path](../../CONFIGURATION.md#video-input)
built against Fedora's FFmpeg libraries. CPU preprocessing is the default.
The [3.5.0 image tests](../../QUALIFICATION_3.5.0.md#container-verification)
covered VP9 in WebM and H.264 Baseline in MP4. Check the codec if an MP4
works on the host but fails in the container.

## Start and verify

Start from your launch folder. Run one model at a time. This command
uses Flash-Next. For Nano, use the [Nano command above](#lechonk-nano).

```bash
IMAGE='ghcr.io/jpezzulli/pennyroyal:v3.5.4'
./run.sh --image "$IMAGE"
```

For Compose, set `PENNYROYAL_IMAGE` to the same reference.
For a digest pin, pass the full image name followed by `@sha256:` and the digest to `./run.sh --image` or save it in `PENNYROYAL_IMAGE`. Both profiles use the same image.

To pin the 3.5.4 image for either model, use this reference.

`ghcr.io/jpezzulli/pennyroyal@sha256:2bbb5fa7a9c62aa2ff372605065481d1aba3adee62f65ac83173462ccebce985`

[Hosted image checks](../../releases/3.5.4/qualification.md#hosted-image) · [Package record](../../releases/3.5.4/release.json)

**Upgrading from 3.3.x.** Transfer your host paths, model path inside the container, GPU selection,
user IDs and cache settings. Update any saved image tag or digest. Keep the
old folder with its matching image for rollback. Stop the previous container,
start the new one and [check Responses](../../RUN.md#check-codex-compatibility).
Existing disk namespaces can remain in place. The launcher selects the
namespace for this revision.

The script runs `docker run` in the foreground and shows the server logs.
Docker pulls the image if needed. Wait for API readiness, then check it from
a second terminal:

```bash
curl -fsS http://localhost:8001/health
curl -fsS http://localhost:8001/v1/models
```

Use the port configured in `run.sh` if you changed it. The OpenAI-compatible
model name is `pennyroyal`. To change it, export `SERVED_MODEL_NAME` before
starting `run.sh` or set it in the Compose environment.
[Model identity](../../CONFIGURATION.md#models-paths-and-identity) · [API smoke check](../../RUN.md#smoke-through-the-normal-api)

Stop with Ctrl-C. Edit your host settings and run the same command to start
again. Your model files and persistent caches remain in their host folders.

**Upgrading from 3.2.** Download the matching launcher and startup files
into a fresh directory and transfer your settings. Replace any older pin
in `run.sh`, `--image` or `PENNYROYAL_IMAGE`. If you use the
[configurator](../../CONFIGURE.md#update-the-setup-files), regenerate the
launch folder. Keep the original folder with its matching image if you
still need a [3.2.2 launcher](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.2.2/docker/pennyroyal/README.md).

<a id="development-launcher-switches"></a>

### Recipe switches

Ask the selected recipe for its switches without a GPU, checkpoint or cache.
Nano help reads the mounted startup file.

```bash
./run.sh --image "$IMAGE" -- --help
./run.sh --image "$IMAGE" --startup config/start-lechonk.sh -- --help
```

Options after `--` override the saved recipe values for that launch.
Set the published port before `--`, for example `./run.sh --port 9000`.
Keep port 8001 inside the container for the API and health check.

```bash
./run.sh \
  --image "$IMAGE" \
  --models "$HOME/models" \
  --cache "$HOME/.cache/pennyroyal" \
  --no-nixl \
  -- \
  --model-path /models/RadixArk-Qwen3.8-Flash-Next-NVFP4 \
  --tp-size 1 \
  --reasoning-effort medium \
  --hicache-size 32 \
  --nixl off
```

Before `--`, choose host mounts,
devices and permissions. After `--`, use paths inside the container.
These switches override the mounted startup file. Without them the file
retains its saved choices and existing environment handling. The built-in
`next` command also takes the recipe switches directly.

## Optional disk caching

NIXL defaults to **off for [Nano](#lechonk-nano)** and **on for Flash-Next**.
To turn it off for a single Flash-Next launch, skip the host mount
with `--no-nixl` and disable disk caching in the recipe with `--nixl off`.

```bash
./run.sh --no-nixl -- --nixl off
```

If you save `NIXL=off` in the startup file, you still need `--no-nixl`
on the host. To enable disk caching again, supply the NIXL configuration
and host storage mount, then use `--nixl on` after the separator.

For Compose, add `NIXL: "off"` under the service's `environment` in
`compose.yaml`. The supplied file does not read this key from `.env`.
You can then remove the bind mount whose target is `/nixl`.

GPU radix caching and RAM HiCache stay active. Existing disk-cache data is
not deleted. NVMe PLE is separate: if using it with NIXL off, also pass
`--nvme-ple` so its io_uring access is retained. See [NVMe PLE](../../docs/configuration/NVME-PLE.md).

The supplied launcher uses `seccomp=unconfined` for the io_uring paths used by
NIXL or NVMe PLE. It does not run privileged. Paths for other optional features,
such as an external PLE snapshot, must be mounted in `run.sh` as well.

## Optional beta configurator

With Python 3 and the [updated checkout](../../CONFIGURE.md#before-you-start),
run `./configure-penny --container`. Choose Flash-Next or LeChonk and enter
your model and cache paths. Setup writes a new timestamped launch folder
and prints the command to start it. The same 3.5.4 image runs either profile.

<a id="manual-setup"></a>
<a id="guided-setup"></a>
<a id="get-the-compose-files"></a>

The supplied Compose file starts Flash-Next. Existing Compose deployments can continue to use their own configuration.
New installations can use the `run.sh` and host startup files above.

<!-- Compatibility anchors for earlier versions of this guide. -->
<a id="check-the-image-and-run-commands"></a>
<a id="image-checks-and-command-boundary"></a>
<a id="optional-settings"></a>
<a id="other-settings"></a>
<a id="pennyroyal-container"></a>
<a id="prerequisites"></a>
<a id="release-builds"></a>
<a id="wsl2"></a>
