# Penny Royal configuration reference

Penny Royal 3.5.4 defaults to Qwen3.8 Flash-Next ModelOpt NVFP4 with the native
NEXTN head and FR-Spec. Use the published checkpoint shards in their
original layout. The launch profile is `next` on one or two GPUs.
For Nano, see [LeChonk settings](configs/pennyroyal/LECHONK.md#launch-options)
and the [container example](docker/pennyroyal/README.md#lechonk-nano).

[Native startup](RUN.md) · [Docker](docker/pennyroyal/README.md) · [Guided setup](CONFIGURE.md) · [Measured results](RESULTS.md#penny-royal-350)

## Serving requirements

Both profiles require Rust HTTP and Rust TreeCore on one or two GPUs. Penny selects both when you start the server, including through `sglang serve`. Python and C++ backend overrides in your shell cannot change this selection. If an extension is missing, [build the native modules](BUILD.md#native-extensions-for-the-release) before starting.

The listener serves plain HTTP. If clients need HTTPS, terminate TLS at a reverse proxy and restrict the backend to trusted hosts. Remove server certificate, key, password, CA and refresh options. Penny rejects those options at startup, including a complete certificate and key pair. This applies to the listener. Fetching images over HTTPS still works.

## Where settings live

| Route | What to edit |
|---|---|
| Native Flash-Next | Put switches on the [recipe command](RUN.md#launch-flash-next-with-fr-spec) or edit a copy of [flash-next.sh.example](configs/pennyroyal/flash-next.sh.example). For `./run-penny --config`, edit the saved `KEY=value` file. |
| Native Nano | Pass [Nano switches](configs/pennyroyal/LECHONK.md#launch-options) to `serve-lechonk.sh` for either the official or Heretic checkpoint. |
| Docker | Use [run.sh](docker/pennyroyal/launch/run.sh) with host options before `--` and [recipe switches](docker/pennyroyal/README.md#recipe-switches) after it. `--startup` selects the [Flash-Next](docker/pennyroyal/launch/config/start-flash-next-frspec.sh) or [Nano](docker/pennyroyal/launch/config/start-lechonk.sh) startup file on the host. |
| Compose (Flash-Next) | Edit `.env` next to [compose.yaml](docker/pennyroyal/compose.yaml). Shell exports take precedence over that file. |
| [Guided setup](CONFIGURE.md) | Run `./configure-penny` or `./configure-penny --container`. Choose `next` or `lechonk` and enter the checkpoint path. Each save creates a timestamped file or folder and prints its launch command. |

Moving from 3.3.1? See the [launcher migration](RUN.md#upgrading-your-launcher).
The native recipes accept `--option value` or `--option=value`. An explicit
switch wins over the corresponding environment input, then the recipe
supplies defaults. Keep process settings such as `CUDA_VISIBLE_DEVICES`
in the environment. Run either recipe with `--help` for its options.

| Direct recipe option | Native environment or saved Flash-Next key |
|---|---|
| `--model-path` | `TARGET_MODEL` |
| `--cache-base` | `CACHE_BASE` |
| `--tp-size` | `TP_SIZE` |
| `--hicache-size` | `PENNY_HICACHE_SIZE_GB` |
| `--nixl` | `NIXL` |
| `--nixl-storage-base` | `NIXL_STORAGE_BASE` |

For `run-penny`, `--config PATH` wins over `PENNYROYAL_CONFIG`. Otherwise
`./run-penny` looks for `~/.config/pennyroyal/pennyroyal.env`. Saved values
take precedence over inherited values. Use `--check` to validate a file or
`--show-config` to inspect the launch command.

For a generated Docker folder, the startup files are what run. After editing
the saved settings, [regenerate the folder](CONFIGURE.md#update-the-setup-files)
or edit the startup files directly. Restart the server to apply changes.

## Profile defaults

Set the host budget per rank for Flash-Next and once for the machine for Nano.
An explicit `--hicache-size` overrides
the saved size. Native recipes and mounted Nano use `PENNY_HICACHE_SIZE_GB`.
The mounted Flash-Next script uses `HICACHE_SIZE_GB`.
With no size supplied, the selected model and final
`--tp-size` determine the budget. Leave room for model loading and the OS.

| Model | TP1 | TP2 | Disk tier |
|---|---:|---:|---|
| Flash-Next | 32 GB | 32 GB per rank, 64 GB total | On by default |
| [LeChonk Nano](configs/pennyroyal/LECHONK.md#launch-options) | 48 GB | 32 GB total | Off by default |

Nano TP2 in 3.5.0 doubled the requested budget. In 3.5.1 and later,
`--hicache-size 32` means 32 GB for the whole machine. The allocator
rounds down to whole pages. Leave room for runtime overhead.

Nano defaults to [fixed W4](configs/pennyroyal/LECHONK.md#choosing-a-width) at both rank counts. The following settings apply to **Flash-Next**.

| Setting | One GPU (TP1) | Two GPUs (TP2) |
|---|---|---|
| `TP_SIZE` | 1 | 2 |
| Expert scales | Losslessly packed | Model’s default FP8 scales |
| `PENNY_MTP_POLICY` | `fixed-w4` | `tiered` |
| `MAX_RUNNING_REQUESTS` | 7 | 4 |
| `MAX_MAMBA_CACHE_SIZE` | 36 | 24 |
| `--mem-fraction-static` | 0.97 | 0.94 |

Both use the embedded Rust HTTP server and Rust cache tree. FR-Spec
proposes tokens from a 65,536-ID subset. The model verifies them against
the full vocabulary. The target and draft use FP8 E4M3 KV by default.
Each request can use up to 524,288 tokens within the shared GPU cache.
[Backend selection](docs/architecture/BACKENDS.md) · [Memory and persistence](docs/architecture/MEMORY-AND-PERSISTENCE.md)

### Legacy profiles

Version 3.3 retired `next-plain`, `next-dflash2` and `27b`. Setup refuses a saved
selection of any of these profiles. Start a fresh `next` setup with a
supported checkpoint or use the [3.2.2 configuration guide](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.2.2/CONFIGURATION.md).
A saved `container:next` still selects `next`. An old `DRAFT_MODEL` line in
a `next` file is unnecessary. The prediction head is in the target checkpoint.

## Speculation width policy

For **Nano**, the [default profile](configs/pennyroyal/LECHONK.md#qualified-profile) uses the bundled 64K coding map, fixed W4 and rejection sampling. The launcher shares the vocabulary before sizing the KV pool. To change the map, pass `--speculative-token-map PATH`. For another width use the [Nano recipe options](configs/pennyroyal/LECHONK.md#choosing-a-width). Docker takes recipe switches after `--`.

For **Flash-Next**, `PENNY_MTP_POLICY` controls how many tokens the target verifies in one pass.
Leave it unset for the GPU-count defaults above.

| Policy | One active request | Two or more | Bundled policy file |
|---|---|---|---|
| `fixed-w4` | 4 | 4 | [Fixed W4](configs/pennyroyal/adaptive-next-fixed-w4.json) |
| `tiered` | 8 | 4 | [Tiered](configs/pennyroyal/adaptive-next.json) |
| `adaptive` | 4 or 8, based on recent acceptance | 4 | [Adaptive](configs/pennyroyal/adaptive-next-v3.0.2.json) |

The [width selector](configs/pennyroyal/mtp-policy.sh) sets the policy
and launch limits together. For example, to try adaptive width on a native
install that has no saved policy, run `PENNY_MTP_POLICY=adaptive ./run-penny`.
In Docker, edit the `PENNY_MTP_POLICY=` line in the mounted startup file.
Each policy uses its own NIXL cache namespace.

Strict thinking filters tool-call markers during reasoning for every
supported combination of GPU count, width and expert scales. The compact
W4 sampler and cache reporting are specific to the single-GPU packed
`fixed-w4` launch.

## Models, paths and identity

| Setting | Default | Notes |
|---|---|---|
| `TARGET_MODEL` | required | Use an absolute path for the direct recipe. Native setup also accepts paths relative to `REPO_ROOT`. For Docker, use the path inside `/models`. |
| `SERVED_MODEL_NAME` | `pennyroyal` | Export an alias before starting the launcher, or set it in Compose. Use that ID in API requests. Avoid a leading dash or colon. Requested by @partizanna in [#169](https://github.com/jpezzulli/pennyroyal/issues/169). |
| `PENNYROYAL_PROFILE` | `next` | Use `next` for Flash-Next or `lechonk` for Mistral 5 Nano. The checkpoint path selects the weights. An explicit `--profile` overrides an inherited selection. |
| `REPO_ROOT` / `VENV_PATH` | Checkout and its `.venv` | Native setup uses these to locate the recipe and environment. |
| `PYTHON` | `$REPO_ROOT/.venv/bin/python` | With only this override, the native launcher selects `sglang` from the same directory. |
| `SGLANG_EXE` | `$REPO_ROOT/.venv/bin/sglang` | An explicit path selects the CLI. Keep the Python interpreter in the same environment. |
| `CACHE_BASE` | Native setup `~/.cache/pennyroyal`, Docker `/cache` | Writable root for compiler, runtime and [startup caches](#startup-caching). See the WSL2 note below. |
| `NIXL_STORAGE_BASE` | Native setup `~/.local/share/pennyroyal/nixl`, Docker `/nixl` | Persistent NIXL root; required only while `NIXL=on`. |

For a direct launch, pass `--cache-base` and, when NIXL is on,
`--nixl-storage-base`. The [native example](RUN.md#launch-flash-next-with-fr-spec)
sets both. The matching variables are `CACHE_BASE` and `NIXL_STORAGE_BASE`.

## Capacity and memory

For **Nano**, see the [LeChonk capacity table](configs/pennyroyal/LECHONK.md#launch-options).
The host budget covers both GPUs together. Nano defaults to 48 GB on one GPU
or 32 GB on two, with a 2.34 GB shift toward recurrent state inside that
budget. Both topologies use eight requests, 40 device Mamba slots and a
1,048,576-token context limit. Disk caching starts off.

The table and examples below apply to **Flash-Next**.

| Setting | Default | Notes |
|---|---|---|
| `PENNY_HICACHE_SIZE_GB` | 32 per rank | Host RAM for KV, sparse index keys and recurrent state. Use a positive integer in decimal GB. Allow about 48 GiB more for Flash-Next with RAM-backed PLE. |
| `SGLANG_HICACHE_MAMBA_EXTRA_GB` | Unset | Shift part of that budget from KV and sparse index keys to host Mamba slots. [How to set it](#adjust-the-host-mamba-pool) |
| `MAX_TOTAL_TOKENS` | Automatic | Leave blank for automatic GPU KV sizing. A manual cap must be a positive multiple of 64. The per-request limit stays at 524,288. |
| `MAX_RUNNING_REQUESTS` | 7 at TP1, 4 at TP2 | Maximum number of active requests. |
| `MAX_MAMBA_CACHE_SIZE` | 36 at TP1, 24 at TP2 | Device slots for recurrent state. |
| `SGLANG_HICACHE_NIXL_MAX_CACHE_GB` | 0 (no cap) | Soft byte budget for the NIXL FILE cache, in GiB. This is a cleanup target (cleanup aims for 90% of the budget), not a hard quota, and it covers the active namespace only. **0 means uncapped, not disabled** — disabling is `NIXL=off`. Only meaningful while the disk tier is mounted. |
| `NIXL` | `on` | Disk tier. `off` keeps the GPU radix cache and the RAM HiCache tier and deletes nothing; the NIXL root, config and storage arguments simply are not used. In the container, the choice must agree with `run.sh` (`--no-nixl` skips the `/nixl` mount). [Startup caching](#startup-caching) under `CACHE_BASE` is separate and stays on with `NIXL=off`. |
| `PENNY_PLE_BACKEND` | `ram` | Flash-Next PLE table placement: RAM residency or an `nvme` snapshot streamed from SSD ([NVME-PLE.md](docs/configuration/NVME-PLE.md)). Independent of `NIXL`; combining NVMe PLE with `NIXL=off` needs `run.sh --nvme-ple` for the io_uring permission. |
| `PENNY_PLE_NVME_MODEL` | unset | Path to the prepared NVMe PLE snapshot. |

### Adjust the host Mamba pool

By default, HiCache divides RAM in proportion to the GPU pool sizes in bytes.
If [NIXL writes fall short under load](docs/architecture/MEMORY-AND-PERSISTENCE.md#host-mamba-slots),
you can give host Mamba more room at the cost of fewer cached KV tokens.
The override leaves total HiCache RAM and GPU Mamba slots unchanged.

For Flash-Next, a positive value requests extra decimal GB per rank. The transfer stops
when KV and sparse index keys together have 16 GB left. If they already
have 16 GB or less, nothing moves. With a 16 GB HiCache budget, raise the
total first if you have RAM available.

In the [Flash-Next two-GPU example from #217](https://github.com/jpezzulli/pennyroyal/issues/217#issuecomment-7888411506),
each rank shifts 2 GB within its 20 GB budget. Total HiCache RAM is 40 GB.

On the native recipe, or after `--` in the matching Docker wrapper, pass
`--hicache-size 20 --hicache-mamba-extra-gb 2` to use these values for
one launch. The same settings can be saved as follows.

**Native.** Put both lines in the file passed to `./run-penny --config`.
For the [direct recipe](RUN.md#launch-flash-next-with-fr-spec), export both
variables in the launching shell.

```dotenv
PENNY_HICACHE_SIZE_GB=20
SGLANG_HICACHE_MAMBA_EXTRA_GB=2
```

**Docker with `run.sh`.** Replace the existing size line in the mounted
[`config/start-flash-next-frspec.sh`](docker/pennyroyal/launch/config/start-flash-next-frspec.sh)
with these two lines. The script passes the size as a flag and must export
the override to the server.

```bash
HICACHE_SIZE_GB=20
export SGLANG_HICACHE_MAMBA_EXTRA_GB=2
```

**Compose.** Set `PENNY_HICACHE_SIZE_GB=20` in `.env`. The supplied Compose
file does not forward the Mamba override from `.env`. Add
`SGLANG_HICACHE_MAMBA_EXTRA_GB: "2"` to the `pennyroyal` service’s
[`environment` mapping](docker/pennyroyal/compose.yaml).

## GPUs, TP and media

| Setting | Default | Use |
|---|---|---|
| `GPU` in native setup, `NVIDIA_GPU` in Compose, `--gpu` in Docker | `0` | Select the visible GPU. For the direct native recipe use `CUDA_VISIBLE_DEVICES`. |
| `TP_SIZE` | 1 | Number of inference GPUs to use. |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` at TP1, `expandable_segments:False` at TP2 | A nonempty override takes precedence. |
| `NCCL_P2P_DISABLE` | unset | Optional override for two-card hosts with peer-to-peer issues. |

### Two-GPU setup

Expose both cards and tell the recipe to use two ranks. Set
`CUDA_VISIBLE_DEVICES=0,1` before the native command and pass `--tp-size 2`.
For Docker, use `./run.sh --gpu 0,1 -- --tp-size 2`. For Compose, set
`TP_SIZE=2` and `device_ids: ["0", "1"]` in the device reservation.
Remove any saved Flash-Next packed-scale override.
The [community reports](COMMUNITY-RESULTS.md#flash-next-on-two-gpus) cover
earlier two-GPU builds. The 3.5.0 two-GPU launch checks ran on CPU.

### CUDA memory allocation

The [two-GPU startup report](https://github.com/jpezzulli/pennyroyal/issues/161)
traced a CUDA graph capture failure to a memory-sharing path that could
not export expandable segments. Penny disables them by default above TP1.
An unset or empty override keeps the topology default. An explicit value,
including a compound setting, passes through unchanged.

On one GPU, @lordfist reported a WSL2 workaround in
[issue #177](https://github.com/jpezzulli/pennyroyal/issues/177).
We checked that the setting reaches the process. The WSL2 result comes
from the reporter. Choose the route you use.

- Native launches accept `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False ./run-penny`.
- For `./run.sh`, export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`
  first. Update both `run.sh` and the mounted startup file. A direct
  `docker run` can pass the variable with `-e`.
- For Compose, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` in
  `.env` and pair the updated Compose file with its matching image.

This controls PyTorch’s GPU allocator. `SGLANG_HICACHE_TORCH_PINNED_ALLOC`
controls the pinned HiCache pool in host RAM.

### Image preprocessing device

The default is `cpu`. This is the path tested on both models for 3.5.0.
For GPU preprocessing, use the matching Rust extension and select a visible device.

In the Flash-Next [launch command](configs/pennyroyal/flash-next.sh.example),
set `--mm-preprocess-device cpu` or `--mm-preprocess-device cuda:N`.
The switch overrides `SGLANG_MM_PREPROCESS_DEVICE`. CUDA indices follow
the order in `CUDA_VISIBLE_DEVICES`. For example, with two visible GPUs
and `--tp-size 1`, select `cuda:1` to prepare images on the second GPU.
The model and vision encoder stay on the first GPU. Features return
through host memory. Selecting a model GPU also uses some of its VRAM.

For a separate image GPU, leave `SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS`
off (the default). Turning it on hides the other cards from each worker
and renumbers its one visible GPU to zero. With isolation on, GPU image
preprocessing requires `cuda:0`, a model starting on logical GPU zero
and no data parallelism.

The worker pool shares up to 64 MiB of reusable GPU scratch space between
images. Larger images can use more memory while processing. The pool
releases excess scratch after the work finishes. CUDA and decoder
allocations are separate from this budget.

Flash-Next uses nvJPEG for supported JPEGs on CUDA. Other images decode
on the CPU. The selected GPU resizes, normalizes and packs the pixels.
LeChonk Nano uses the same environment setting and
keeps its CPU image decoder. Its selected GPU resizes and normalizes the
pixels. The native Nano recipe enables vision.

An explicit CUDA selection requires a visible device and the CUDA driver
and NVRTC libraries. Flash-Next also needs nvJPEG. Check the Rust startup
log for the selected device. If initialization fails, correct the device
or library setup or select `cpu` explicitly.

### Shared image preprocessing cache

The Rust image cache defaults off. Set `--rust-mm-cache-size-mb` on the
Flash-Next launcher to give it a host memory budget in MiB.
`PENNY_MM_PREPROCESS_CACHE_DIR` and `PENNY_MM_PREPROCESS_CACHE_SIZE_MB`
configure the separate Python cache. Leave both blank for a new Rust
installation. A saved directory requires a positive budget in MiB.

### Image URLs

Flash-Next accepts inline PNG, JPEG, GIF and WebP in Chat Completions,
Responses, Messages and Messages token counting. Animated images contribute
their first frame. Nano also accepts images on all four routes.
Use an inline data URL or an HTTP or HTTPS URL reachable from the server.

By default the server allows downloads from any host and limits each
file to 64 MiB. To restrict downloads, insert the two lines below before
`--model-path` in the server command and restart. On native, edit the
`exec "$SGLANG_EXE" serve` command in the selected recipe. For mounted Docker
edit the `launch_args=(serve ...)` array in `config/start-flash-next-frspec.sh`.
These options go directly to the server, so keep the trailing backslashes.

```text
  --allowed-media-domains images.example.org cdn.example.org \
  --media-url-max-file-size-mb 32 \
```

Replace the example names with exact hostnames, without schemes, paths or
ports. Each redirect must also point to an allowed host. The size setting
is in MiB per file. A value of `0` removes that cap. The request still has
a total download limit.

If the server uses a proxy, a nonblank `no_proxy` takes precedence over
`NO_PROXY`. Penny uses the uppercase list only when the lowercase value
is missing or blank. It checks each redirect separately.
For IPv6, use a bare address such as `2001:db8::1` to bypass the proxy on
all ports, or `[2001:db8::1]:8443` to match that explicit port only.

### Video input

A [native build with video support](BUILD.md#optional-video-support)
accepts `video_url` in user messages on `/v1/chat/completions`. Replace
the example URL with an MP4 or WebM the server can reach.

```json
{
  "model": "pennyroyal",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "video_url", "video_url": {"url": "https://media.example.org/clip.mp4"}},
      {"type": "text", "text": "What happens in this clip?"}
    ]
  }]
}
```

Use HTTP, HTTPS or an inline `data:video/mp4;base64,` or
`data:video/webm;base64,` URL. Local paths are rejected. The
[image download policy](#image-urls) applies. Requests with video have
additional limits across all images and clips combined. Send at most
64 items, 64 MiB per file and 256 MiB of encoded media in total.
Processed features must fit within 512 MiB and the prompt must fit the
model context.

The worker samples about two frames per second across the clip, including
the first and last frames. It selects an even count from 2 to 768 and
ignores audio. Times use frame indices and average frame rate, so they can
be approximate on variable-rate clips. Flash-Next sees timestamped frame
pairs. LeChonk Nano sees individual timestamped stills in order.

For Flash-Next video, omit the `video` section of `--mm-process-config`
or leave it empty. Leave `VIDEO_MAX_PIXELS` unset or set it to the
default `90316800`. A nonempty video configuration or a different finite
pixel limit disables video with a warning and keeps images available.
An invalid value such as `bad`, `nan` or `inf` can prevent the Qwen
processor from loading at startup. Unset the variable before restarting.

Video follows the [image preprocessing device](#image-preprocessing-device).
The default is CPU. Selecting `cuda:1`, for example, requires NVDEC support
for the clip on the second visible GPU. Unsupported clips fail on that
device. Sampled frames pass through host memory for color conversion and
Flash-Next's initial resize. The selected GPU handles the final pixel
transforms. The 3.5.0 tests used CPU video decoding.

## Speculation and precision escape hatches

| Setting | Default | Notes |
|---|---|---|
| `SGLANG_SM120_ONLINE_MXFP8` | unset (automatic) | Eligible Flash-Next SM120 launches select the accepted rowwise-FP8 path themselves. `false` pins the original checkpoint precision; `true` forces the conversion. A saved private compatibility override, not everyday tuning — see [FP8.md](docs/configuration/FP8.md). |
| `FLASHINFER_GDN_FP16_ACCUM_MMA` | `1` | FP16 accumulation in patched SM12x GDN prefill. Set to `0` to opt out. Each mode has its own NIXL namespace. |

**Experimental NVFP4 KV** is separate from the model’s NVFP4 weights.
It is off by default and has no configurator option. The [experimental
instructions](docs/qsa-nvfp4-kv.md) require one SM120 GPU, FlashInfer
attention and NIXL off. The 3.5.0 qualification used FP8 KV.

## Reasoning and request behaviour

**Nano and structured output.** With strict thinking off, a `json_object` or `json_schema` request can omit the thinking budget. Nano can then reason first or start the JSON immediately. A budget of zero or one left too little room for our counting task even though the JSON was valid. [Budget examples and results](releases/3.5.3/qualification.md#structured-output)

To reserve space for the answer, give a single reasoning block a soft target and set a larger total output limit. The closing markers can take one or two more tokens than the thinking target. The total output limit remains firm. [3.5.2 request checks](releases/3.5.2/qualification.md#tools-vision-and-reasoning-budgets)

| API | Example request fields |
|---|---|
| Chat Completions | `"custom_params": {"thinking_budget": 1024}` |
| Responses | `"max_thinking_tokens": 1024` |
| Anthropic Messages | `"thinking": {"type": "enabled", "budget_tokens": 1024}` |

Messages requires at least 1,024 tokens in enabled mode. Omit the budget for adaptive thinking.

For Flash-Next, `PENNY_REASONING_EFFORT` defaults to `medium`. Choose `none`, `minimal`, `low`,
`medium`, `high`, `xhigh` or `max`. An explicit Chat `reasoning_effort` or
Responses `reasoning.effort` takes precedence. The launch uses the bundled
[Froggeric template](configs/pennyroyal/templates/README.md).

LeChonk Nano uses the checkpoint’s v15 format and defaults to `xhigh`.
Requesting `reasoning_effort=none` on Nano returns HTTP 400.

The launcher exports `SGLANG_FORWARD_UNKNOWN_TOOLS=true` for Python tool
detection. The Rust server uses its own parser. A client that executes
tools should check each name and argument against its allowed tools.

### Codex and Claude Code

Use the model ID returned by `/v1/models`. The default is `pennyroyal`.
Codex uses the Responses API at `/v1/responses`. Set its provider base URL
to the server URL ending in `/v1`. Keep history on the client with
`store=false`. Set `web_search = "disabled"` in the Codex profile you use
with Penny. Codex can otherwise advertise a hosted OpenAI search tool that
Penny cannot run. A client-side search tool such as Tavily still works.

Claude Code uses the server root as its base URL. For a server that requires
a key, supply the key through `ANTHROPIC_AUTH_TOKEN` using your normal secret
management. The Rust listener checks the Bearer header. Run these settings
in a separate shell for Penny and adjust the URL and token limit to your
deployment.

```bash
export ANTHROPIC_BASE_URL=http://localhost:8001
export ANTHROPIC_MODEL=pennyroyal
export ANTHROPIC_DEFAULT_OPUS_MODEL=pennyroyal
export ANTHROPIC_DEFAULT_SONNET_MODEL=pennyroyal
export ANTHROPIC_DEFAULT_HAIKU_MODEL=pennyroyal
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=524288
claude --model pennyroyal
```

Keep the model name exact. Adding `[1m]` changes the requested model ID.
See [Claude Code model configuration](https://code.claude.com/docs/en/model-config)
and [gateway credentials](https://code.claude.com/docs/en/llm-gateway-connect).

On Flash-Next, both adapters accept images in user messages and tool results.
Responses uses `input_image` with a data URL or an [image URL](#image-urls).
Messages uses an `image` block with a `base64` or `url` source. File
references are unsupported.

**LeChonk Nano.** Codex can resume a conversation containing page images,
selections and tool results. Each image stays with the result that supplied
it when parallel replies arrive in reverse order. Keep the original call IDs and send each
result once. The v15 prompt format leaves parallel result blocks unlabelled.
Use sequential calls when the distinction between outputs matters.

Claude Code can use a JPEG returned by Read on both models. For Messages,
compare `/v1/messages/count_tokens` with `input_tokens` plus cache reads
and any cache creation tokens when cache reporting is enabled. Responses
already includes cached tokens in its input total. [Measured examples](RESULTS.md#image-token-accounting)

Messages can constrain a text response to a JSON schema or
apply a tool constraint. Send those requests separately. With
`thinking.display` set to `omitted` or `updates`, Penny keeps reasoning
private. Flash-Next does not generate separate progress summaries.

## Metrics and Grafana Live

The Rust server exposes Prometheus metrics at `/metrics`. For the optional
[Grafana Live dashboard](configs/pennyroyal/GRAFANA-LIVE.md), pass
`--grafana-live-url` and `--grafana-live-token-file`. Saved settings use
`PENNY_GRAFANA_LIVE_URL` and `PENNY_GRAFANA_LIVE_TOKEN_FILE`. The second
value is a path to a file the server can read. In Docker, mount the file
read-only and use its container path. Leave both settings blank to keep
Live off. Published stall diagnostics also default off.

By default the Rust access log groups repeated successful metrics polls.
Add `--suppress-metrics-access-log` to a native recipe to silence successful
GETs to `/metrics` and `/metrics/`, including queries. Collection continues.
Errors and requests to other routes still follow the normal logging settings.
The mounted Docker startup script does not accept this switch.

### CPU reservation

The direct `sglang serve --scheduler-launch-cores N` option reserves CPUs
from the process’s allowed set for scheduler launch with the embedded Rust
server. Use a positive count that leaves room for the other workers. The
native Nano command requests eight. Check CPU affinity if startup rejects
the reservation.

## Host and build controls

| Setting | Default | Notes |
|---|---|---|
| `SGLANG_HICACHE_TORCH_PINNED_ALLOC` | `false` | WSL2 workaround: allocate the HiCache host pool as pinned memory to survive WSL2's CUDA host-pointer aliasing. Leave off on native Linux. In a saved config it beats a shell export; in Compose set it in `.env`. |
| `PENNY_BUILD_JOBS` | 4 | Build/JIT job budget (`MAX_JOBS`, CMake, Cargo, FlashInfer ninja, Inductor threads). Affects compilation and first-start warmup only. |
| `NIXL_PREFIX` | unset | Adds `$NIXL_PREFIX/lib64` to `LD_LIBRARY_PATH` for non-system NIXL installs. |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | 4 | Host thread caps for the launched process; set larger to retain a deliberate configuration. |
| `NUMPY_MADVISE_HUGEPAGE` | `0` | Avoids observed huge-page compaction stalls during CPU image-array allocation; `1` restores NumPy's default. Read at import, so changing it needs a restart. System huge-page policy and GPU pools are untouched. |

<a id="startup-caching"></a>

### Startup caching

On one GPU, FR-Spec automatically saves two kinds of startup data. Keep the
same writable `$CACHE_BASE/sglang` directory across native restarts. In Docker,
keep the same writable `/cache` mount. The files live under `/cache/sglang`.

| Directory | What Penny reuses | Space on the tested Flash-Next checkpoint |
|---|---|---:|
| `bulk_plan` | The plan for placing expert weights in GPU memory | 16 MiB |
| `packed_scales` | Validated packed expert scales for 48 layers | 3.88 GiB |

The first start builds these files. Later starts validate them and rebuild
missing or invalid entries. The model’s default FP8 expert scales skip
`packed_scales`.

The same one-GPU FR-Spec launch also loads the expert weights in bulk, and it
starts reading the RAM PLE table while the target weights load. Bulk placement
reads checkpoint bytes through the system page cache when the host's free-RAM
guard reports room, and with direct I/O on a host that cannot afford the pages.
If a filesystem rejects direct I/O at open, the loader logs the switch once and
continues bulk placement with aligned buffered reads. A plan declined before
placement leaves the launch on the ordinary loader path. These loader defaults
have no public settings.

NIXL uses separate writable storage for reusable prefix state. Turning it off
leaves both startup caches active. If you use `run.sh --no-nixl`, also set
`NIXL=off` in the mounted startup file.

### Flash-Next FR-Spec settings

| Setting | Default | Notes |
|---|---|---|
| `PENNY_MOE_RUNNER_BACKEND` | `flashinfer_sm12x_nvfp4_penny` at TP1, `flashinfer_sm12x_nvfp4` at FR-Spec TP2 | The unset default packs FP8 expert scales losslessly at startup on the single-GPU FR-Spec launch, freeing GPU memory for the KV pool. Select `flashinfer_sm12x_nvfp4` at TP1 to use the model’s default FP8 expert scales. TP2 already uses them. Use `flashinfer_cutlass` for the TP2 control. The first start creates packed scales. Later starts can [reuse them](#startup-caching). Packed scales refuse CPU offload, the CUDA IPC weight cache, and weight updates on the running server. TP2 refuses the packed selector. Changing the selector requires a restart and preserves the prefix-cache format. |
| `TOKENIZERS_PARALLELISM` | `true` | Enables the tokenizer's parallel path for eligible long text prompts. Set `false` to use serial tokenization, then restart. |

Both settings can be exported for a native launch, saved through the container configurator, or set in the Compose `.env`.

### Container routing settings

| Setting | Default | Notes |
|---|---|---|
| `PENNYROYAL_IMAGE` / `--image` | `ghcr.io/jpezzulli/pennyroyal:v3.5.4` | Use matching launch files. You can pin the release image by digest. An explicit image pin survives setup saves. Update that pin when upgrading. In a hand-edited `run.sh`, keep the `IMAGE=` assignment. In saved setup settings or Compose’s `.env`, removing the pin follows the launcher default. |
| `PENNYROYAL_PORT` / `--port` | 8001 | Published API port. |
| `PENNYROYAL_USER` / `--user`, `USER_ID`/`GROUP_ID` | `1000:1000` | Numeric identity that must own the writable cache mounts. |
| `PENNYROYAL_STARTUP` / `--startup` | `config/start-flash-next-frspec.sh` | Selected host startup file; the whole directory is mounted read-only at `/config`. |
| `PENNYROYAL_NIXL_CONFIG` / `--nixl-config` | empty | Overrides the TOML the startup file names; omit to keep the one your startup script selects. |

Container saved setup settings pass these recipe keys into the container
environment when you set them: `SGLANG_HICACHE_NIXL_MAX_CACHE_GB`,
`SGLANG_HICACHE_TORCH_PINNED_ALLOC`, `SGLANG_SM120_ONLINE_MXFP8`,
`SGLANG_FORWARD_UNKNOWN_TOOLS`, `PENNY_PLE_NVME_MODEL`, `MAX_TOTAL_TOKENS`,
`PENNY_REASONING_EFFORT`, `NCCL_P2P_DISABLE`,
`FLASHINFER_GDN_FP16_ACCUM_MMA`, `PENNY_MOE_RUNNER_BACKEND`,
`TOKENIZERS_PARALLELISM`, and the four wide verification overrides. The
disk-tier-only key is dropped entirely
from a launch generated with `NIXL=off`.

## Interactions worth knowing

- With NIXL off in Docker, use `./run.sh --no-nixl -- --nixl off` or save
  `NIXL=off` in the startup file and pass `--no-nixl` to `run.sh`.
  If you stream PLE from NVMe, also pass `--nvme-ple` before `--`.
- Keep `CACHE_BASE` writable even with NIXL off. The startup caches and
  compiled kernels still use it.
- To adopt the defaults for a new GPU count, [clear the saved policy,
  request and slot overrides](CONFIGURE.md#update-the-setup-files).

## Restarts and cache effects

Restart after changing launch settings. NIXL uses a separate storage
namespace for each compatible configuration. The checkpoint, template,
FR-Spec map, width policy, GPU count, media settings and GDN accumulation
mode all contribute to that identity.

When the namespace changes, the first request recomputes its prefix.
Older namespaces stay on disk. Check which one each server uses before
[reclaiming disk space](docs/architecture/MEMORY-AND-PERSISTENCE.md#disk-cleanup).
