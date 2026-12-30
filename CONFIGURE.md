# Guided setup for Penny Royal

On `dev`, [build the native preview](BUILD.md#development-checkouts) and run
the wizard from this checkout. Native startup reports `Penny Royal DEV` with
the source revision. Docker uses the [published 3.5.4 image](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-main-sm120-final/docker/pennyroyal/README.md)
by default.

Run `./configure-penny` for a native installation or
`./configure-penny --container` for Docker. Choose the model family, then
point setup at the directory containing your weights.

| Choose | Checkpoint | Disk cache default |
|---|---|---|
| Flash-Next (`next`) | [Qwen3.8 Flash-Next ModelOpt NVFP4](BUILD.md#reference-and-measured-checkpoints) | On |
| LeChonk (`lechonk`) | [Mistral 5 Nano in the native MXFP4 layout](configs/pennyroyal/LECHONK.md#what-you-need), including Heretic | Off |

Setup asks about GPUs and cache space, shows your choices, then prints
the command to start Penny. You can save separate files for as many
checkpoints as you like. The wizard is optional and in beta.
[Report a setup problem](https://github.com/jpezzulli/pennyroyal/issues)

## Before you start

Have Python 3 and a Penny Royal checkout. For native use, finish the
[installation](BUILD.md) and download your checkpoint. For container use,
prepare Docker/NVIDIA support and model/cache directories as described in the
[container guide](docker/pennyroyal/README.md).

<a id="upgrading-from-352"></a>

## Upgrading from 3.5.3

The same steps apply to 3.5.2. Keep your checkpoint, map and cache sizes. For an [editable native install](BUILD.md#from-353), switch to the new tag and rebuild `mem_cache.so` before restarting. For Docker, [regenerate your launch folder](#update-the-setup-files) with the updated setup tool and change any saved image pin to `ghcr.io/jpezzulli/pennyroyal:v3.5.4`. An explicit pin takes precedence over the default.

Both profiles select Rust HTTP and Rust TreeCore. If you used server certificate options in a custom launch command, move TLS to a reverse proxy before the upgrade.

## Upgrading from 3.5.1

Keep a copy of your configuration and [rebuild both Rust modules](BUILD.md#from-351) or [regenerate your Docker folder](#update-the-setup-files) with the 3.5.4 setup files. An old image pin still selects that image. For Nano, the [default draft settings](configs/pennyroyal/LECHONK.md#qualified-profile) include the coding map and rejection sampling. Check saved overrides before starting.

## Upgrading from 3.5.0

Use the wizard from the [3.5.4 source archive](https://github.com/jpezzulli/pennyroyal/archive/refs/tags/pennyroyal-v3.5.4.zip)
or the checkout used for your [native upgrade](BUILD.md#update-an-existing-install).
It includes both model profiles and accepts image pins by tag or digest.

- **LeChonk on two GPUs.** A request for 32 GB gave you 64 GB in 3.5.0.
  Keep 32 or leave the field blank for 32 GB total. If you saved 16 as
  a workaround to get 32 GB, put it back to 32.
- **Docker.** Clear the old image pin to follow the new default, or replace
  it with a pin for the new package. [Regenerate the launch folder](#update-the-setup-files)
  so the saved settings and the scripts you actually run agree.
- **Staying on 3.5.0?** Keep your old image and its
  [matching wizard](https://github.com/jpezzulli/pennyroyal/archive/a2e1a5ffb6596b25ba24fcc304c829f9dc7bad73.zip).

## Upgrading from 3.3.1

| How you start Penny | What to do on 3.5.4 |
|---|---|
| Native `./run-penny --config` | Keep the saved `next` file. After the [native rebuild](BUILD.md#from-331-or-330), run the same command with `--check`. |
| Native script you maintain | Follow the [before and after example](RUN.md#before-and-after). The new recipe accepts options directly. |
| Docker folder from setup | [Update any image pin and regenerate the folder](#update-the-setup-files). Use the new folder's `run.sh` and `config/` together. |
| Docker folder you maintain | Download the [3.5.4 files](docker/pennyroyal/README.md#get-the-launch-files) into a fresh folder and transfer your settings. |

On native installs, `run-penny` reads the saved file. To pass switches
such as `--model-path` and `--hicache-size` directly, use the
[Flash-Next recipe](RUN.md#launch-flash-next-with-fr-spec) or
[LeChonk recipe](configs/pennyroyal/LECHONK.md#launch-options).

## Native setup

Run this from the checkout.

```bash
./configure-penny
```

To go straight to LeChonk, run `./configure-penny --profile lechonk`.
For either Nano or Heretic, enter the directory with `params.json`,
`tekken.json`, the index and all four weight shards.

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

To go straight to LeChonk, run `./configure-penny --container --profile lechonk`.
Both profiles default to `ghcr.io/jpezzulli/pennyroyal:v3.5.4`.

To keep a specific build, enter the full image reference under **Advanced**
(`PENNYROYAL_IMAGE`). Use the full image name with its `@sha256:` digest. See the [container guide](docker/pennyroyal/README.md#start-and-verify).
Both profiles accept the same digest. Setup checks the format locally. Docker
checks availability when you pull the image.

When you change the pin, [regenerate the launch folder](#update-the-setup-files).
The generated `run.sh` keeps its own `IMAGE` value. Editing the saved settings
alone leaves the old launch folder unchanged.

Saving writes a new timestamped settings file alongside the selected file.
Its `LAUNCH_DIR` points to a separate timestamped folder containing `run.sh`
and the mounted startup script. With NIXL on, the folder also contains
the disk cache configuration. Use the printed command to launch that folder
with Docker. Keep the settings file for `--check` and future edits.

From that folder, use `./run.sh --help` for host options and
`./run.sh -- --help` for the image's recipe options. For example,
`./run.sh --port 9000 -- --hicache-size 40` publishes port 9000
and allocates 40 GB total to Nano or 40 GB per rank to Flash-Next for this run.

If your model lives at `/srv/models/Heretic` and you mount `/srv/models`
at `/models`, the checkpoint path inside Docker is `/models/Heretic`.
The LeChonk loader checks the path it sees inside the container. The host
folder can contain brackets, for example `/srv/models[archive]`. Keep
`*`, `?`, `[` and `]` out of the checkpoint path inside Docker and out
of native checkpoint paths.

**Changing LeChonk context length.** Rerun the wizard with your saved
file and set the context and token cap together in **Advanced**.
Leave the cap blank for automatic sizing. An explicit cap must be a
multiple of 64 and cover the full context. A saved `--context-length`
in `run.sh` takes precedence over `CONTEXT_LENGTH` in
`config/start-lechonk.sh`. Editing just the startup file can leave the
old context in effect.

## Changing an existing configuration

```bash
./configure-penny --config /path/to/saved.env
```

For a container configuration, include `--container`. The selected file supplies
starting values. Saving writes a new timestamped copy. Keep the old file for
rollback and use the new printed command when you restart Penny.

Some older native files contain both `GPU` and `CUDA_VISIBLE_DEVICES`.
The saved `CUDA_VISIBLE_DEVICES` list takes precedence, including its order.
For example, `1,0` puts the first rank on GPU 1. A blank list lets the
recipe choose the devices. Press Enter to keep the current selection or
choose a different one. The new copy saves a single device setting.

## What the settings mean

HiCache uses decimal GB of system RAM. For two GPUs, check their IDs with
`nvidia-smi -L`. Choose manual GPU entry, type both IDs (for example,
`0,1`), then select **Advanced** and set `TP_SIZE` to `2`. On two GPUs, Nano
defaults to 32 GB total and Flash-Next to 32 GB per rank (64 GB total).
Leave `MAX_TOTAL_TOKENS` blank for automatic GPU cache sizing.

### LeChonk

| Setting | One GPU | Two GPUs |
|---|---|---|
| Default verification policy | Fixed W4 | Fixed W4 |
| Active requests / device Mamba slots | 8 / 40 | 8 / 40 |
| Host cache | 48 GB | 32 GB total |

The Nano profile includes the 65,536-entry [coding map](configs/pennyroyal/LECHONK.md#lechonk-64k-map) and enables rejection sampling at fixed W4. The draft uses the checkpoint’s own NEXTN head.

| To use | In guided setup | In the settings file |
| --- | --- | --- |
| Bundled coding map | Leave a new field blank or type `clear` to remove a saved path | `SPECULATIVE_TOKEN_MAP=` |
| Another 64K map | Enter the path visible to the launcher | `SPECULATIVE_TOKEN_MAP=/models/my-map.pt` |
| Full draft vocabulary | Type `full` | `SPECULATIVE_TOKEN_MAP=none` |

For guided Docker setup, put custom maps and adaptive policy files under the host models directory. Enter their paths under `/models/` so setup can check the files before starting Docker. Pressing Enter keeps the displayed selection. To keep a map and disable rejection sampling, set `SPECULATIVE_USE_REJECTION_SAMPLING=false`.

To reuse cached prefixes after a restart, turn on NIXL and choose a
writable directory. Keep conversation history in your client.

### Flash-Next

| Setting | One GPU | Two GPUs |
|---|---|---|
| GPUs | `0` | `0,1` and `TP_SIZE=2` in Advanced |
| Expert scales | Packed | Model’s default scales |
| Verification policy | `fixed-w4` | `tiered` |
| Active requests / device Mamba slots | 7 / 36 | 4 / 24 |
| Host cache | 32 GB | 32 GB per rank, 64 GB total |

For two GPUs, clear any saved `PENNY_MOE_RUNNER_BACKEND=flashinfer_sm12x_nvfp4_penny` selection. Packed
scales require one GPU. Strict thinking stays on across both GPU counts
and all [width policies](CONFIGURATION.md#speculation-width-policy).

- A manual GPU token cap must be a positive multiple of 64.
- The RAM-backed PLE embedding table uses about 48 GiB more.
  You can move [PLE to NVMe](docs/configuration/NVME-PLE.md)
  independently of the conversation cache.
- NIXL caches prefixes on disk by default. Its optional budget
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

Use the [updated checkout](#before-you-start) and the
[matching container files](docker/pennyroyal/README.md#get-the-launch-files).
Existing `next` and `container:next` settings are accepted. Enter keeps
each displayed answer, including an old override. If you change the number
of GPUs on Flash-Next, you can restore its defaults by clearing these
entries in a copy of the file before running setup with `--config`.

```dotenv
PENNY_MTP_POLICY=
MAX_RUNNING_REQUESTS=
MAX_MAMBA_CACHE_SIZE=
```

For Docker, set `PENNYROYAL_IMAGE=` in that copy to use the release image
even if your shell exports an older pin. Run this from the 3.5.4 checkout or extracted 3.5.4 archive.

```bash
./configure-penny --container --config /path/to/copied.env
```

Save into a fresh folder and launch its `./run.sh`. Keep the old folder for rollback.
Changing a saved answer such as `NIXL` alone leaves the old mounted script in place.
Regenerate before using `--check` so the host mounts agree with the script.

If your file selects `27b`, `next-dflash2` or `next-plain`, setup stops
and leaves the file untouched. Start a fresh setup with a supported
checkpoint or keep the [3.2.2 release](https://github.com/jpezzulli/pennyroyal/releases/tag/pennyroyal-v3.2.2)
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
