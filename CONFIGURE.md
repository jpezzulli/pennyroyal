# Penny Royal beta configurator

`./configure-penny` prepares **Flash-Next** native settings or a Docker launch folder.
It is **optional and open for testing**. The manual
[native instructions](RUN.md) and [container instructions](docker/pennyroyal/README.md)
work without it. Please [report problems](https://github.com/jpezzulli/pennyroyal/issues)
if you try it.

Setup asks for the checkpoint path, GPUs and cache settings. It shows your
choices before saving and prints the command to run. It does not download models,
install packages or start a server. Generated files work best with the matching
runtime or image.

## Before you start

Have Python 3 and a Penny Royal checkout. For native use, finish the
[installation](BUILD.md) and download your checkpoint. For container use,
prepare Docker/NVIDIA support and model/cache directories as described in the
[container guide](docker/pennyroyal/README.md).

The 3.5.0 configurator prepares the `next` profile for Flash-Next ModelOpt NVFP4
with the model’s native NEXTN head and FR-Spec on one or two RTX PRO 6000
Blackwell GPUs. Setup shows the profile and goes straight to its settings.
For Nano, use the [native launcher](configs/pennyroyal/LECHONK.md) or
[select the Nano startup file](docker/pennyroyal/README.md#lechonk-nano) with `run.sh`.

## Upgrading from 3.3.1

| How you start Penny | What to do on 3.5.0 |
|---|---|
| Native `./run-penny --config` | Keep the saved `next` file. After the [native rebuild](BUILD.md#from-331-or-330), run the same command with `--check`. |
| Native script you maintain | Follow the [before and after example](RUN.md#before-and-after). The new recipe accepts options directly. |
| Docker folder from setup | [Update any image pin and regenerate the folder](#update-the-setup-files). Use the new folder's `run.sh` and `config/` together. |
| Docker folder you maintain | Download the [3.5.0 files](docker/pennyroyal/README.md#get-the-launch-files) into a fresh folder and transfer your settings. |

On native installs, `run-penny` reads the saved file. Use the
[Flash-Next recipe](RUN.md#launch-flash-next-with-fr-spec) directly for
switches such as `--model-path` and `--hicache-size`.

## Native setup

Run this from the checkout.

```bash
./configure-penny
```

Review the choices and save. Each save creates a **new timestamped configuration**
and prints a launch command. Use the printed path in both commands below.
Add `--check` for the first run.

```bash
./run-penny --config /path/to/the-new-file.env --check
./run-penny --config /path/to/the-new-file.env
```

The check validates settings and paths without loading a model. Create missing
folders or correct the named setting, then run it again. You can inspect a
saved configuration with `./run-penny --config /path/to/file.env --show-config`.

For an external Python environment, check `VENV_PATH`, `PYTHON` and
`SGLANG_EXE` in your saved file. An explicit `SGLANG_EXE` selects the CLI.
Otherwise the runner takes `sglang` from the directory containing the
selected Python, or the configured environment's `bin` directory.
The checkout's `.venv` is the default.

## Container setup

```bash
./configure-penny --container
```

The default is `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.5.0`. To pin a specific build, enter its full [image reference](docker/pennyroyal/README.md#start-and-verify) under **Advanced** (`PENNYROYAL_IMAGE`).

Saving writes a new timestamped settings file alongside the selected file.
Its `LAUNCH_DIR` points to a separate timestamped folder containing `run.sh`
and the mounted startup script. With NIXL on, the folder also contains
the disk cache configuration. Use the printed command to launch that folder
with Docker. Keep the settings file for `--check` and future edits.

From that folder, use `./run.sh --help` for host options and
`./run.sh -- --help` for the image's recipe options. For example,
`./run.sh --port 9000 -- --reasoning-effort high` publishes port 9000
and overrides the saved reasoning effort for this run. The files stay unchanged.

Host model paths and container model paths differ: if `/srv/models` is mounted
at `/models`, `/srv/models/MyCheckpoint` is `/models/MyCheckpoint` inside the
container. The configurator asks for the appropriate paths.

## Changing an existing configuration

```bash
./configure-penny --config /path/to/saved.env
```

For a container configuration, include `--container`. The selected file supplies
starting values. Saving writes a new timestamped output; it does not overwrite,
rename or back up the old one. Choose the new printed launch command, or rename
and manage the files yourself. Restart the server to apply changed settings.

## What the settings mean

| Setting | One GPU | Two GPUs |
|---|---|---|
| GPUs | `0` | `0,1` and `TP_SIZE=2` in Advanced |
| Expert scales | Packed | Model’s default scales |
| Verification policy | `fixed-w4` | `tiered` |
| Active requests / device Mamba slots | 7 / 36 | 4 / 24 |
| Host cache | 32 GB | 32 GB per rank, 64 GB total |

Check the GPU IDs with `nvidia-smi -L`. For two GPUs, clear any saved
`PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4_penny` selection. Packed
scales require one GPU. Strict thinking stays on across both GPU counts
and all [width policies](CONFIGURATION.md#speculation-width-policy).

- Leave `MAX_TOTAL_TOKENS` blank for automatic GPU cache sizing. A manual
  cap must be a positive multiple of 64.
- HiCache uses decimal GB of **system RAM**. The RAM-backed PLE embedding
  table uses about 48 GiB more. You can move [PLE to NVMe](NVME-PLE.md)
  independently of the conversation cache.
- NIXL saves conversation state to disk by default. Its optional budget
  uses GiB. Zero removes the byte cap. Choose `NIXL=off` to disable disk
  caching and keep the GPU and RAM tiers.
- [Grafana Live](configs/pennyroyal/GRAFANA-LIVE.md) is optional. In
  Advanced, enter the push URL and the path to the token file. Enter
  `none` for the destination to clear a saved pair.
- The Rust chat server accepts [inline and remote images](CONFIGURATION.md#image-urls).
  The Python preprocessing options do not control the Rust image cache.
  Enter `none` at both Python cache prompts to clear old overrides.

See the [configuration reference](CONFIGURATION.md) for setting names,
override rules and cache effects.

<a id="update-the-setup-files"></a>

## Updating the setup files

Use the [3.5.0 checkout](BUILD.md#update-an-existing-install) and the
[matching container files](docker/pennyroyal/README.md#get-the-launch-files).
Existing `next` and `container:next` settings are accepted. Enter keeps
each displayed answer, including an old override. To adopt the new GPU
count's defaults, use a copy of the saved file and set these entries to
empty values before running setup with `--config`.

```dotenv
PENNY_MTP_POLICY=
MAX_RUNNING_REQUESTS=
MAX_MAMBA_CACHE_SIZE=
```

For Docker, set `PENNYROYAL_IMAGE=` in that copy to use the release image
even if your shell exports an older pin. Run this from the 3.5.0 checkout.

```bash
./configure-penny --container --config /path/to/copied.env
```

Save into a fresh folder and launch its `./run.sh`. Keep the old folder for rollback.
Changing a saved answer such as `NIXL` alone leaves the old mounted script in place.
Regenerate before using `--check` so the host mounts agree with the script.

If your file selects `27b`, `next-dflash2` or `next-plain`, setup stops
and leaves the file untouched. Start a fresh setup with a supported
Flash-Next checkpoint or keep the [3.2.2 release](https://github.com/jpezzulli/pennyroyal/releases/tag/pennyroyal-v3.2.2)
and its matching files. Check for an exported `PENNYROYAL_PROFILE` if a
retired name appears when no profile is saved.

To check a generated Docker folder, use its saved settings path.

```bash
./configure-penny --container --check --config /path/to/saved.env
```

This checks the saved settings and selected values in the generated files.
For a hand-edited folder, also check that [the disk mount and the recipe's
NIXL setting agree](docker/pennyroyal/README.md#optional-disk-caching).
Regenerate a missing folder or one that selects a retired launcher.

<!-- Compatibility anchors for earlier versions of this guide. -->
<a id="configure-pennyroyal-with-configure-penny"></a>
<a id="container-configure-check-then-run-what-setup-printed"></a>
<a id="native-configure-check-then-launch"></a>
<a id="saved-settings-changes-and-restarts"></a>
<a id="separate-saved-configurations"></a>
<a id="two-cache-sizes-two-different-units"></a>
<a id="what-it-asks-you"></a>
