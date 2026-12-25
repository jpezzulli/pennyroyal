# Run Penny Royal from the prebuilt container

Download the image, put your startup and configuration files on the host,
and run it. The container supplies the runtime; you control the model,
GPUs, mounts, and settings from ordinary files. No image build or Compose
setup is required.

Use one or two RTX PRO 6000 Blackwell GPUs with Qwen3.8 Flash-Next ModelOpt NVFP4.
For a native install, use [BUILD.md](../../BUILD.md).

## What goes where

```text
Your host
  run.sh                  image, GPUs, port, user and host mount paths
  config/
    start-flash-next-frspec.sh   model and startup settings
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
- Downloaded [target model files](../../BUILD.md#reference-and-measured-checkpoints).
- Writable cache directories owned by the UID/GID you will run as.
- <a id="selinux-hosts"></a>**SELinux hosts.** Check that directory labels and ownership
  let the container read the model and startup mounts, write to `/cache`,
  and write to `/nixl` when the disk tier is enabled.
- Allow 32 GB per rank for HiCache (64 GB on TP2) and about 48 GiB for
  the RAM-backed PLE embedding table. Leave room for loading and the OS.
- If using NIXL, a local filesystem supporting its O_DIRECT/io_uring path.

<a id="configure-and-start"></a>

## Get the launch files

Use the launch files from the same release as the image. These commands download the Penny Royal 3.5.0 launcher and configuration templates. [Release notes](../../RELEASE_NOTES_3.5.0.md) · [Release record](../../release-3.5.0.json)

```bash
RELEASE_REF='pennyroyal-v3.5.0'
BASE="https://raw.githubusercontent.com/jpezzulli/pennyroyal/$RELEASE_REF/docker/pennyroyal/launch"
mkdir -p pennyroyal/config
cd pennyroyal
curl -fL "$BASE/run.sh" -o run.sh
for file in start-flash-next-frspec.sh nixl-posix-frspec.toml; do
  curl -fL "$BASE/config/$file" -o "config/$file"
done
chmod +x run.sh
```

[run.sh](launch/run.sh) · [Flash-Next startup](launch/config/start-flash-next-frspec.sh) · [NIXL settings](launch/config/nixl-posix-frspec.toml)

## Edit your configuration

In `run.sh`, set the image tag, host model/cache folders, GPU selection, API
port and numeric UID/GID. Keep the default `STARTUP` path.
Give that identity read access to the model and startup files and write
access to the cache directories you use.

In `config/start-flash-next-frspec.sh`, set `TARGET_MODEL` to its path **inside**
the container. For example, if you mount `/srv/models` at `/models`, enter
`/models/MyCheckpoint` for `/srv/models/MyCheckpoint`. This file also sets
the host cache size, GPU count, request capacity and PLE placement.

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

The qualified single-GPU FR-Spec launch serves medium reasoning effort over an
FP8 KV cache with packed expert scales. Optional live metrics are off until you
turn them on; the Prometheus `/metrics` endpoint is unchanged.
[Grafana Live](../../configs/pennyroyal/GRAFANA-LIVE.md)

<a id="profiles-and-checks"></a>

For Nano, use the [native LeChonk guide](../../configs/pennyroyal/LECHONK.md).
The 3.5.0 image launches Flash-Next with `next` and the model’s native NEXTN head with FR-Spec.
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

The 3.5.0 Rust image includes the [Chat Completions video path](../../CONFIGURATION.md#video-input)
built against Fedora's FFmpeg libraries. CPU preprocessing is the default.
Both the local and hosted images decoded VP9 in WebM and H.264 Baseline in
MP4. Neither includes an HEVC decoder. Check the codec if an MP4 works on
the host but fails in the container.

## Start and verify

Start the 3.5.0 image from your launch folder. The default Flash-Next FR-Spec
recipe needs only the target checkpoint.

```bash
IMAGE='ghcr.io/jpezzulli/sglang-rtxpro6000:v3.5.0'
./run.sh --image "$IMAGE"
```

For Compose, set `PENNYROYAL_IMAGE` to the same reference.
To pin the exact [build](../../release-3.5.0.json), use
`ghcr.io/jpezzulli/sglang-rtxpro6000@sha256:7208dc871ad1a634c08514812ac7f12ce34a5bcf284dfd04c2921ee9ec44a47f`
in place of the versioned image name.

**Upgrading from 3.3.x.** Download the [matching files](#get-the-launch-files)
in a fresh directory or regenerate the folder with the 3.5.0 configurator.
Transfer your host paths, model path inside the container, GPU selection,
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

With the matching 3.5.0 startup files, `./run.sh --image "$IMAGE" -- --help`
lists the [Flash-Next options](../../RUN.md#launch-flash-next-with-fr-spec)
without requesting GPUs or mounting data. Options after `--` override
the saved recipe values for that launch.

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

NIXL is **on by default**. With `run.sh`, make both changes to turn it off.

1. Set `NIXL=off` in your startup file.
2. Add `--no-nixl` to `run.sh` so it skips the disk-cache mount.

```bash
./run.sh --image "$IMAGE" --startup config/start-flash-next-frspec.sh --no-nixl
```

For Compose, add `NIXL: "off"` under the service's `environment` in
`compose.yaml`. The supplied file does not read this key from `.env`.
You can then remove the bind mount whose target is `/nixl`.

GPU radix caching and RAM HiCache stay active. Existing disk-cache data is
not deleted. NVMe PLE is separate: if using it with NIXL off, also pass
`--nvme-ple` so its io_uring access is retained. See [NVMe PLE](../../NVME-PLE.md).

The supplied launcher uses `seccomp=unconfined` for the io_uring paths used by
NIXL or NVMe PLE. It does not run privileged. Paths for other optional features,
such as an external PLE snapshot, must be mounted in `run.sh` as well.

## Optional beta configurator

With a source checkout and Python 3, [the beta configurator](../../CONFIGURE.md)
can generate the host launch files for you. It writes a new timestamped folder
and prints the command to start it. It is open for testing; the manual files
above are the normal setup path.

<a id="manual-setup"></a>
<a id="guided-setup"></a>
<a id="get-the-compose-files"></a>

Existing Compose deployments can continue to use their own configuration.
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
