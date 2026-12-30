<a id="build-sglang-for-nvidia-rtx-pro-6000-blackwell-sm120"></a>

# Build Penny Royal for NVIDIA RTX PRO 6000 Blackwell (SM120)

Build Penny Royal for Flash-Next ModelOpt NVFP4 or
[LeChonk Nano](configs/pennyroyal/LECHONK.md) on RTX PRO 6000 Blackwell. Choose a [fresh install](#fresh-install) or
[update an existing install](#update-an-existing-install).

Install Penny Royal 3.5.4 from the `pennyroyal-v3.5.4` ref used below.
[Release notes](releases/3.5.4/README.md) · [Release record](releases/3.5.4/release.json)

If you maintain your own startup script, see [the launcher changes](RUN.md#upgrading-your-launcher).
The [guided setup](CONFIGURE.md#before-you-start) handles both models.

Penny Royal 3.5.4 uses four compiled modules. Set
`SGLANG_BUILD_RUST_EXTS=_server` before the first editable install to
build the Rust HTTP server. Two more scripts install the Rust cache tree
and the pair of W4 sampling libraries. Both installation paths below include
[checks for all four](#native-extensions-for-the-release).

The [prebuilt container](docker/pennyroyal/README.md) includes the compiled
modules and the NIXL POSIX plugin for both models. Checkpoints, launch
settings and writable caches stay on the host.
The rest of this guide covers native installation.

## Prerequisites

Use Linux with a working NVIDIA driver for RTX PRO 6000 Blackwell (SM120).
Install Git, `uv`, CUDA 13.4, GCC/G++ 15, Make, Rust, Cargo, CMake, NASM, Meson and
`pkg-config`. The fresh install below adds Ninja for FlashInfer. Keep the
OpenSSL development headers installed. HiCache compiles a helper on first
use and links it against `libcrypto`.

Check the [tested versions](#qualified-environment) and
[host memory and disk requirements](RUN.md#host-memory-and-first-start).
The [NIXL POSIX installation](#nixl-posix) below is optional. It serves the disk
tier, enabled by default for Flash-Next and disabled by default for Nano.
With `--nixl off`, the GPU radix cache and the
host-RAM HiCache tier need no NIXL packages.

### Optional video support

For [video in Chat Completions](CONFIGURATION.md#video-input), install
FFmpeg development headers **before** building the native Rust server.
On Debian or Ubuntu the packages are `libavformat-dev`, `libavcodec-dev`,
`libavutil-dev` and `libswscale-dev`. Check what the build can find with

```bash
pkg-config --modversion libavformat libavcodec libavutil libswscale
```

For headers outside the standard search paths, set `C_INCLUDE_PATH` to
the directory containing `libavformat/` and its siblings before building.
The worker loads the matching shared library major versions on video
requests. It never runs an FFmpeg executable. Codec support depends on
the installed libraries.

Without headers, the server builds with video disabled. Text and images
remain available. If you add headers later or change library majors,
rebuild the Rust extension using the [native steps](#native-build-steps)
with a fresh Cargo target directory.

### Existing native environments

Penny Royal builds libjpeg-turbo from the source bundled in the locked
Rust dependency. The shared server links it statically for LeChonk JPEG
decoding. Rebuilding the server requires CMake even for Flash-Next users.
On x86-64, install NASM before building to enable SIMD. The build also
supports a scalar fallback. No system JPEG development package is needed.

A fresh installation includes `mistral-common==1.13.0` on Linux x86-64
with Python 3.12. LeChonk needs it to read the v15 settings in `tekken.json`.
If you already have Penny installed, follow the [upgrade steps](#update-an-existing-install)
for your version. The editable rebuild needs an explicit tokenizer update.

## Fresh install

For the **stable release**, check out the release tag in Bash, then continue
with the native build steps in the same shell.

```bash
RELEASE_REF='pennyroyal-v3.5.4'
git clone https://github.com/jpezzulli/pennyroyal.git pennyroyal
cd pennyroyal
git fetch origin tag "$RELEASE_REF"
git switch --detach "$RELEASE_REF"
```

### Native build steps

Start in the directory you just cloned. These
commands build the checked-out revision in its own Python environment.

```bash
uv python install 3.12.13
uv venv --python 3.12.13 .venv
source .venv/bin/activate
uv pip install pip "setuptools>=61.0" "setuptools-rust>=1.10" \
  "setuptools-scm>=8.0" wheel build ninja

source scripts/pennyroyal/build-env.sh
export SGLANG_BUILD_RUST_EXTS=_server   # the editable install builds the Rust HTTP module

uv pip install --prerelease=allow --index-strategy unsafe-best-match \
  --extra-index-url https://docs.sglang.ai/whl/cu130/ \
  --no-build-isolation -e python

# The `-e python` step above resolves FastSafetensors, the accepted loader the
# Flash-Next launchers select: it is declared for the supported platform (Linux
# x86_64) in python/pyproject.toml, so there is no separate install step.

.venv/bin/python scripts/pennyroyal/flashinfer/install.py

# Build the Rust tree core and both W4 sampling modules.
.venv/bin/python scripts/pennyroyal/rust_tree/install.py
.venv/bin/python scripts/pennyroyal/w4_sampler/install.py
```

The editable installation resolves FastSafetensors 0.5.0 on Linux x86_64. Keep the checkout in place while using this environment.

The FlashInfer command packages the accepted FlashInfer SM120 source into the
FlashInfer installation of that same environment and compiles the fused-MoE
module from it; see
[FlashInfer SM120 source integration](#flashinfer-sm120-source-integration).
It compiles once per environment, needs the CUDA 13.4 compiler and Ninja, and
uses the shared job budget below. Users of the prebuilt image run nothing: the
image contains the module its own build compiled from these sources.

The last two commands build the Rust tree core and the W4 sampler pair; see
[Native extensions for the release](#native-extensions-for-the-release) for what
they are and how to verify all four modules. A fresh install has run them once
by now, so do not build them again.

For the [opt-in LeChonk Nano](configs/pennyroyal/LECHONK.md),
follow its checkpoint and launch instructions. If you enable the disk tier,
complete [NIXL POSIX](#nixl-posix) first.

For Flash-Next, complete [NIXL POSIX](#nixl-posix) if you use the disk tier and it is not
already installed, [download your checkpoints](#reference-and-measured-checkpoints),
then follow [RUN.md](RUN.md#configure-and-run) to save your settings and start the
server. Skip NIXL when you launch with `NIXL=off`. The build helper uses four
parallel jobs by default. Set `PENNY_BUILD_JOBS` before sourcing it to change
that; compiler paths can also be overridden.

## Update an existing install

Stop the server using this checkout and save any local edits. The commands
assume your public remote is named `origin`. Run these common steps, then follow the section for
your installed version. For releases older than 3.1.7,
[start with a fresh environment](#fresh-install).

```bash
cd /path/to/pennyroyal
RELEASE_REF='pennyroyal-v3.5.4'
git fetch origin tag "$RELEASE_REF"
git switch --detach "$RELEASE_REF"
source .venv/bin/activate

source scripts/pennyroyal/build-env.sh
export SGLANG_BUILD_RUST_EXTS=_server   # the editable rebuild builds the Rust HTTP module
```

For upgrades that require a rebuild, use the [fresh install prerequisites](#prerequisites).
From 3.5.3 or 3.5.2, [rebuild the Rust cache module](#from-353) before restarting.

From 3.5.1 or 3.5.0, [rebuild both Rust modules](#from-351). For older installations, install
the tokenizer package explicitly because the editable rebuild skips dependency resolution.

```bash
uv pip install --python .venv/bin/python 'mistral-common==1.13.0'
```

<a id="from-352"></a>

### From 3.5.3

The same steps apply to 3.5.2. Both models need a new **Rust cache module**. It tells the cache which checkpoints ended a prompt. A previous `mem_cache.so` lacks that operation even if Python can import it.

After the [common checkout steps](#update-an-existing-install), run these commands in the same checkout and virtual environment. Keep the Rust HTTP server, W4 sampler pair and FlashInfer module.

```bash
test "$(cat configs/pennyroyal/pennyroyal.version)" = 3.5.4
.venv/bin/python scripts/pennyroyal/rust_tree/install.py
.venv/bin/python scripts/pennyroyal/rust_tree/install.py --check
.venv/bin/python -c 'import pathlib, torch, sglang, sglang.srt.rust_extensions._server as http; print(pathlib.Path(sglang.__file__).resolve(), http.__file__)'
```

Check that both paths point into the updated checkout. [Restart Penny](#restart-penny) and look for **Penny Royal 3.5.4** and **Tree Core: RustUnifiedTreeCore**. If you moved the checkout or changed environments, use the [fresh installation steps](#fresh-install).

<a id="from-350"></a>

### From 3.5.1

The same steps apply to 3.5.0. After the [common checkout steps](#update-an-existing-install), rebuild the Rust HTTP server and cache tree. The Python package pins, compact sampler and FlashInfer binaries carry over when you keep the same checkout and environment. For video, keep the matching [FFmpeg development headers](#optional-video-support) installed during the rebuild.

```bash
test "$(cat configs/pennyroyal/pennyroyal.version)" = 3.5.4
export SGLANG_BUILD_RUST_EXTS=_server
uv pip install --no-build-isolation --no-deps --reinstall-package sglang -e python
.venv/bin/python -c 'import pathlib, torch, sglang, sglang.srt.rust_extensions._server as http; print(pathlib.Path(sglang.__file__).resolve(), http.__file__)'
.venv/bin/python scripts/pennyroyal/rust_tree/install.py
.venv/bin/python scripts/pennyroyal/rust_tree/install.py --check
.venv/bin/python scripts/pennyroyal/w4_sampler/install.py --check
.venv/bin/python scripts/pennyroyal/flashinfer/install.py --check
```

Check the printed module paths against the updated checkout. If you moved directories or a check fails, follow the [fresh installation steps](#fresh-install). Keep your old environment with its original checkout for rollback.

Refresh any copied launcher and [check your saved setup](CONFIGURE.md#update-the-setup-files). For Nano, keep the model and map, check the [host budget](configs/pennyroyal/LECHONK.md#two-gpus) and expect a fresh [disk namespace](configs/pennyroyal/LECHONK.md#data-and-cache-restarts). [Restart Penny](#restart-penny), allow new kernels to compile on first use and check the **Penny Royal 3.5.4** banner.

### From 3.3.1 or 3.3.0

Install CMake and NASM first. For video, install the [FFmpeg development
headers](#optional-video-support) before rebuilding. Keep the existing
FlashInfer SM120 build and W4 sampler libraries. Rebuild **both** Rust
modules. The HTTP server handles the new client and media formats. The
cache tree must recognize the scale counts returned on disk restores,
including a zero count on Flash-Next.

```bash
uv pip install --no-build-isolation --no-deps --reinstall-package sglang -e python
.venv/bin/python scripts/pennyroyal/rust_tree/install.py
.venv/bin/python scripts/pennyroyal/rust_tree/install.py --check
.venv/bin/python scripts/pennyroyal/w4_sampler/install.py --check
.venv/bin/python scripts/pennyroyal/flashinfer/install.py --check
.venv/bin/python -c "import torch, sglang.srt.rust_extensions._server"
```

**Update how you start Penny.** Keep your weights, cache paths and chosen
limits. The 3.5 recipes call `sglang serve` and accept command-line options.

- If you use `./run-penny`, keep your saved `next` file and run
  `./run-penny --config /path/to/saved.env --check`.
- If your script exports variables and calls the recipe in the checkout,
  those inputs still work. You can [move them into the command](RUN.md#upgrading-your-launcher)
  one at a time.
- If you copied the old recipe or edited it in place, start with the
  [3.5 example](configs/pennyroyal/flash-next.sh.example). Transfer your
  settings and point your service at the new script. The recipe and its
  helper files stay together in the checkout.

For an external environment, set `SGLANG_EXE` to its `bin/sglang`. With
only `PYTHON` set, the recipe uses the adjacent `sglang`. Otherwise it uses
the checkout’s `.venv`. [Restart Penny](#restart-penny) and check the
**Penny Royal 3.5.4** banner and the [effective settings](RUN.md#startup-checks).

### From 3.2.2

3.5.4 keeps the same FlashInfer `0.7.5.post1` pin and the same SM120 module a
3.2.2 build already compiled, so no FlashInfer step is needed. What is new is
the set of native modules a 3.2.2 build did not carry: rebuild the editable
package so it picks up the Rust HTTP module (`SGLANG_BUILD_RUST_EXTS` was
exported in the common steps above), then follow
[Native extensions for the release](#native-extensions-for-the-release) for the
tree core and the W4 sampler pair.

```bash
uv pip install --no-build-isolation --no-deps -e python
```

### From 3.2.1

Both releases use FlashInfer `0.7.5.post1`. Reinstall its Python wheel to clear
the previous release’s patches, then apply these patches. A working 3.2.1
installation can reuse its compiled SM120 module.

```bash
uv pip install --no-build-isolation --no-deps -e python
uv pip install --no-deps --reinstall-package flashinfer-python 'flashinfer-python==0.7.5.post1'
.venv/bin/python scripts/pennyroyal/flashinfer/install.py --apply-only
.venv/bin/python scripts/pennyroyal/flashinfer/install.py --check
```

If the compiled module is missing, run `.venv/bin/python scripts/pennyroyal/flashinfer/install.py`
to rebuild it, then repeat `--check`. Then follow
[Native extensions for the release](#native-extensions-for-the-release).

### From 3.2.0 or 3.1.7

```bash
uv pip install --no-build-isolation --no-deps -e python

# Align FlashInfer and its SM120 JIT provider before compiling.
uv pip install --reinstall-package flashinfer-python --prerelease=allow --index-strategy unsafe-best-match \
  --extra-index-url https://docs.sglang.ai/whl/cu130/ \
  'flashinfer-python[cu13]==0.7.5.post1'
uv pip install --no-deps --index-url https://flashinfer.ai/whl/cu130 \
  'flashinfer-jit-cache==0.7.5.post1+cu130' \
  'flashinfer-jit-cache-sm120f==0.7.5.post1+cu130'
# Upgrade the weight loader and remove the old optional 3.1.7 cubin.
uv pip install 'fastsafetensors==0.5.0'
uv pip uninstall --python .venv/bin/python flashinfer-cubin

# The SM12x runner is a CuTe DSL kernel, so the DSL family moves with it. Let the
# resolver bring the DSL's own dependencies (portalocker is new to the baseline
# with 4.8.0) and keep the exact pin: 4.7.x has no sm12x NVFP4 module.
uv pip install 'nvidia-cutlass-dsl[cu13]==4.8.0' 'nvidia-cudnn-frontend>=1.32,<1.33'

.venv/bin/python scripts/pennyroyal/flashinfer/install.py
```

This upgrade retains the 3.1.7 PyTorch, SGLang kernel and NIXL packages. It aligns FlashInfer and its JIT provider, FastSafetensors, CuTe DSL and cuDNN frontend with the 3.2 runtime. The SM12x target uses CuTe kernels. The native NEXTN head uses the SM120f provider and the package-local CUTLASS module. The optional `flashinfer-cubin` wheel is absent from the tested stack.

Run `scripts/pennyroyal/flashinfer/install.py --check` with the environment’s Python after packaging to verify the installed family and local module.

### Native extensions for the release

For upgrades from 3.2.2 or earlier, the editable install builds the Rust
HTTP module. Run the following two installers for the Rust cache tree and
the two W4 sampler libraries. A fresh installation already runs both.
For 3.3.x, rebuild the cache tree and retain the working W4 pair as described above.

```bash
# The Rust tree core (mem_cache.so), then the W4 sampler pair
# (compact_air.so and compact_chain.so).
.venv/bin/python scripts/pennyroyal/rust_tree/install.py
.venv/bin/python scripts/pennyroyal/w4_sampler/install.py
```

Verify all four modules. The installers check the three they build, and the Rust
HTTP module is the editable install's own output:

```bash
.venv/bin/python scripts/pennyroyal/rust_tree/install.py --check
.venv/bin/python scripts/pennyroyal/w4_sampler/install.py --check
.venv/bin/python -c "import torch, sglang.srt.rust_extensions._server"
```

3.5.4 keeps the FlashInfer `0.7.5.post1` family and patches used by 3.3.0.
The [3.3.0 performance measurements](RESULTS.md#penny-royal-33) used CUDA 13.4.92.

Continue with [Restart Penny](#restart-penny).

### Restart Penny

If you use NVMe PLE, also refresh the [isolated reader](#optional-nvme-ple-reader)
for the new source version. The prepared PLE overlay can be reused.

Restart using your existing model paths and the [launch guide](RUN.md).
The namespace helper chooses a fresh NIXL cache identity for changed source;
do not manually point it at an older namespace.

## NIXL POSIX

NIXL provides the disk tier of the conversation cache. Flash-Next enables it
by default. [Nano](configs/pennyroyal/LECHONK.md#data-and-cache-restarts)
defaults to off. With `NIXL=off` the GPU and RAM tiers remain active and you
can skip the native NIXL install and package check. The [container](docker/pennyroyal/README.md#optional-disk-caching)
already includes the POSIX plugin.

The native NIXL build used upstream commit
`aecbc3846d92c34c7507a58d776e1fda50ff4fba`, release mode, the supported RTX
SM86/89/120 targets, and the POSIX plugin. Fetch it separately from its
upstream repository.

Its source build requires Linux, a C++20 compiler, CMake, Meson, Ninja,
`pkg-config`, and the POSIX plugin's Linux AIO development package
(`libaio-devel` on Fedora or `libaio-dev` on Debian/Ubuntu). The pinned NIXL
source can build liburing through its Meson wrap when a system copy is absent.
The configuration below enables io_uring. Choose an install prefix writable by
the installing operator; `/opt/nvidia/nvda_nixl` was the build prefix but
normally requires administrator preparation.

```bash
cd /path/to/build-workspace
git clone https://github.com/ai-dynamo/nixl.git
cd nixl
git checkout aecbc3846d92c34c7507a58d776e1fda50ff4fba
export NIXL_PREFIX=/opt/nvidia/nvda_nixl
python -m pip install tomlkit
python -m pip install .
./contrib/tomlutil.py --wheel-name nixl-cu13 pyproject.toml
meson setup build-posix --buildtype=release \
  --prefix="$NIXL_PREFIX" --libdir=lib64 \
  -Denable_plugins=POSIX -Dnixl_cuda_arch_list=86,89,120
ninja -C build-posix -j "${PENNY_BUILD_JOBS:-4}" install
python -m pip install build-posix/src/bindings/python/nixl-meta/nixl-*-py3-none-any.whl
export LD_LIBRARY_PATH="$NIXL_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Persist that library path in the account or service environment used to run
Pennyroyal when the prefix is not already covered by the system dynamic-linker
configuration. The NIXL storage root itself must be writable by that same
runtime identity and reside on a filesystem suitable for the selected
O_DIRECT/io_uring configuration.

The recorded `nixl-cu13==1.4.0` wheel SHA-256 was
`b2d618bc9593bf78120b44f9d573af8807e83716ae8c539b0f1532cc55a55ad8`.

## Reference and measured checkpoints

Both models include their own NEXTN head. For Mistral 5 Nano, follow the
[official and Heretic checkpoint instructions](configs/pennyroyal/LECHONK.md#what-you-need).
For Flash-Next, download **one** of the models below. Pass its directory
as `--model-path` or set `TARGET_MODEL` in a saved configuration.

The December 3 qualification used the [OrcaRouter ModelOpt NVFP4 conversion](https://huggingface.co/jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4).

```bash
hf download jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4 --revision f24d2b68ff2814f24455ae86717be276619b5664 --local-dir /path/to/flash-next
```

The recipes also support the [RadixArk reference checkpoint](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4).

```bash
hf download RadixArk/Qwen3.8-Flash-Next-NVFP4 --revision 7b719225242aacd3dbd3f9407468c2ee9a9d2594 --local-dir /path/to/flash-next
```

Check the model card and license for your chosen weights. The [3.1.7 checkpoint list](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.1.7/BUILD.md#reference-and-measured-checkpoints) retains download details for legacy recipes.

## Optional NVMe PLE reader

Skip this section when using the default RAM-backed PLE. NVMe-backed PLE needs
an additional isolated reader and a prepared local-SSD model overlay:

```bash
cd /path/to/pennyroyal
PYTHON="$PWD/.venv/bin/python" bash tools/ple_nvme/install.sh

.venv/bin/python scripts/pennyroyal/prepare_ple_nvme.py \
  --source /path/to/original-flash-next-checkpoint \
  --output /path/on/local-nvme/flash-next-ple
```

The reader installs under `.ple-nvme` by default and does not alter the main
environment. It requires Rust/Cargo and `uv`; build tools may download
dependencies. The prepared overlay requires approximately 48 GiB plus
filesystem overhead and retains links to the original immutable checkpoint.
When replacing a reader, set `PENNY_PLE_PLUGIN_DIR` to an unused directory before running the installer and use that path at launch. The prepared overlay can be reused when its integrity checks pass. The container includes its matching reader.

See [NVME-PLE.md](docs/configuration/NVME-PLE.md) for overrides, launch variables, integrity
checks, upstream license/NOTICE credit and the measured memory/performance
tradeoff. Online FP8 needs no separate package; it is automatic on eligible SM120 launches, as described
in [FP8.md](docs/configuration/FP8.md).

## Build verification

Check the installed package identities from the activated environment:

```bash
python - <<'PY'
import importlib.metadata as m
for name in ("sglang", "torch", "flashinfer-python", "mistral-common"):
    print(name, m.version(name))
PY
nvcc --version
gcc-15 --version
.venv/bin/python scripts/pennyroyal/flashinfer/install.py --check
.venv/bin/python scripts/pennyroyal/rust_tree/install.py --check
.venv/bin/python scripts/pennyroyal/w4_sampler/install.py --check
.venv/bin/python -c "import torch, sglang.srt.rust_extensions._server"
```

The last three lines confirm all four native modules the Flash-Next launch uses;
see [Native extensions for the release](#native-extensions-for-the-release).

The FlashInfer `install.py --check` command above prints the accepted source commits, the installed SM120
module path, size and SHA-256, and the state of the optional flashinfer-cubin
payload (pruned, or absent when the wheel is not installed). It fails on a
stock FlashInfer source tree, on an unexpected FlashInfer version, on an
environment where the module was never built, and on a cubin wheel that still
carries the unsupported trtllm-gen payload the packaging step prunes; rerun
the step itself to prune it.

On an installation that uses the disk tier, check the NIXL packages the same way:

```bash
python - <<'PY'
import importlib.metadata as m
for name in ("nixl", "nixl-cu13"):
    print(name, m.version(name))
PY
```

A native install launched with `NIXL=off` can omit that second check, whether or
not the packages are installed. The container keeps its strict parity gate
with both entries pinned.

Then start a real profile with [RUN.md](RUN.md). Confirm the resolved backends,
KV dtypes, state pools, and CUDA graphs before measuring. `/health` verifies the
API process; RUN lists the functional startup checks. Focused source regressions
are recorded in [CHANGES.md](CHANGES.md).

## Advanced details

### Development checkouts

For a development build, use a separate checkout of `dev` and follow the
[native build steps](#native-build-steps) from its root. The startup
banner prints `Penny Royal DEV` and the short revision. Include the output
of `git rev-parse HEAD` and any local edits in bug reports.

<a id="qualified-environment"></a>

### Build environment

| Component | Version |
|---|---|
| OS | Fedora 44, x86-64 |
| GPU | RTX PRO 6000 Blackwell Workstation Edition, 96 GB, SM120 |
| NVIDIA driver | `620.85.02` |
| Python | `3.12.13` |
| CUDA / NVCC | `13.4` / `13.4.92` |
| GCC / Rust / Cargo | `15.3.1` / `1.100.0` / `1.100.0` |
| PyTorch | `2.13.0+cu130` |
| FlashInfer | `0.7.5.post1`, plus the accepted SM120 source below |
| NIXL | `1.4.0` |
| mistral-common / Transformers | `1.13.0` / `5.12.1` |
| `sglang-kernel` | `0.4.6.post1` |
| FastSafetensors / CuTe DSL | `0.5.0` / `4.8.0` |
| Triton / XGrammar | `3.7.1` / `0.2.1` |

These are the versions used for the release. A fresh native install can
resolve newer versions of unpinned packages. Use the release container for
the packaged environment.

The [3.5.0 dependency baseline](docker/pennyroyal/native-baseline.json) covers
232 distributions. The image excludes 14 development tools and adds the
pinned `types-PyYAML` package. See the [release record](releases/3.5.4/release.json).

<a id="operator-tuning"></a>

### Operator tuning and wide verification

The Flash-Next recipes enable four wider verification paths on one GPU. The two-GPU FR-Spec recipe enables them too. `QWEN_J_WIDE_FP8LIN`, `QWEN_EP_HC_WIDE`, `QWEN_I_WIDE_LMHEAD`, and `QWEN_A_MQA_DEC_GRP` control dense projections, HyperConnection mix, the output head, and grouped QSA index scoring respectively. Each accepts an explicit override.

The qualified single-GPU FR-Spec launch selects `SGLANG_TRITON_PDL` and
`SGLANG_ADAPTIVE_TARGET_AUTOTUNE` as part of the packed fixed-W4 recipe; both
default off on every other launch. A native launch can export either to override
that, and a container sets it in the mounted startup file or passes it in the
container environment. [Backend guide](docs/architecture/BACKENDS.md)

The December 3 measurement run set both explicitly on one GPU.
[Measurement settings](RESULTS.md#penny-royal-32-december-3-2026)

<a id="dependency-baseline"></a>

### Dependency baseline and image parity

The release container installs exact versions instead of resolving them.
The [manifest in this checkout](docker/pennyroyal/native-baseline.json)
records the qualified native versions, including local build identifiers.
It separates runtime and build packages, native development tools, the
source-built NIXL wheels and the image-only `types-PyYAML` package. The
image derives its editable SGLang package version from its checkout.
The Penny Royal startup banner identifies the release separately.
FastSafetensors is a runtime pin. The optional `flashinfer-cubin` wheel is absent from the baseline. The packaging gate checks its version and prunes it when installed. Excluding a tool is a claim that nothing
installed asks for it: `pyelftools` looks like a development tool and ships, because
the retained Humming wheel requires it unconditionally.

`scripts/pennyroyal/dependency_parity.py` turns that list into the frozen install:
`requirements` prints arbitrary-equality (`===`) pins, grouped by the one index that
publishes each exact build so a base version cannot admit a local-tagged sibling,
and `indexes` names those indexes. `check` verifies an environment, and `refresh`
re-derives the list from a qualified environment.

Set `NATIVE_INVENTORY` to a new JSON file path in the release evidence
directory. Capture the qualified environment once and review the manifest
diff before accepting the pins.

```bash
(set -C; .venv/bin/python -m pip list --format=json > "$NATIVE_INVENTORY") &&
  sha256sum "$NATIVE_INVENTORY" &&
  .venv/bin/python scripts/pennyroyal/dependency_parity.py refresh --write < "$NATIVE_INVENTORY" &&
  git diff -- docker/pennyroyal/native-baseline.json
```

`refresh` updates the package list and count only. Before the release build,
use the same retained native capture to update `inspected`, `sglang_source`
and `package_list_sha256` under `qualified`. Record the source
actually imported and hash the exact `pip list` output used for the refresh.
Verify the interpreter, Python version and platform, then replace the pending
note with the qualification details. Update the matching capture checks in
[`test_dependency_parity.py`](scripts/pennyroyal/test_dependency_parity.py).

Read `pip list --format=json` rather than a freeze: the cubin and NIXL wheels are
direct installs, and a freeze omits the bootstrap tools. A name the list has never
seen comes back `unclassified` and blocks the build until it is classified, so no
release version is chosen at build time. The image runs both dependency gates
before the FlashInfer compile, naming NIXL as the one entry it still owes, and both
again once NIXL is built; `pennyroyal --check` reruns the parity gate in the
finished image. Interpreter, missing, extra, version and build-tag drift all fail
it. The requirement check forgives exactly two things: the five FlashInfer providers
this target cannot load, and the recorded Humming pair (0.1.12 asked, 0.1.10
qualified, upgrade deferred).

### Compiler and build jobs

The examples and launchers default to four build jobs and one NVCC thread.
For a larger machine, set `export PENNY_BUILD_JOBS=8` before running either
sequence or launching. On a memory-constrained host, use 1 or 2 instead.
Individual tool settings such as `MAX_JOBS` take precedence when already set;
unset old overrides if you want the shared budget to apply.

Our machine used 24 jobs and four NVCC threads. These limits control compilation, not
inference threads or GPU token-pool sizes. Keep the GCC 15 compiler variables
consistent: `CXX` participates in both NVCC host-compiler selection and the
JIT fingerprint. The FlashInfer JIT build reads its host compiler from `CC`, so
export `CUDAHOSTCXX` as well if you want a specific one there -- the packaging
step maps it onto `CC` for that build; see
[FlashInfer SM120 source integration](#flashinfer-sm120-source-integration).

### Optional wheel packaging

The install sequences above are sufficient to run SGLang. Use this only if
you also want a standalone wheel, for example to move the package out of an
editable checkout. Activate the build environment and retain the compiler
settings above:

```bash
cd /path/to/pennyroyal/python
WHEEL_OUT="$(mktemp -d)"
python -m build --wheel --no-isolation --outdir "$WHEEL_OUT"
python -m pip install --force-reinstall --no-deps "$WHEEL_OUT"/sglang-*.whl
```

The fresh output directory avoids accidentally selecting an older wheel in
`python/dist`. The generated package version depends on the checked-out Git
revision. Model weights and separately installed runtime dependencies are not
bundled in this wheel.

<a id="flashinfer-sm120-source-integration"></a>

### FlashInfer SM120 source integration

`scripts/pennyroyal/flashinfer/install.py` is the one packaging step behind both
sequences above and the container image build. It takes the released
`flashinfer_python-0.7.5.post1` wheel sources, applies three already accepted
patches plus one build-only compatibility guard, and builds the SM120 CUTLASS
fused-MoE module from the result:

| Input | Contents | Attribution |
|---|---|---|
| `patches/moe-source.patch` | Three commits through `2a4d8d3a9501bf3b3fe3b78d7c6bad38bfc76064`; two C++ headers | Penny `<Pennyroyal@agentmail.to>`, port of the `aiueo52/flash-next-rtxpro6000` donor patches at `524af49abcca` and `e0fa9fa9fc3c` |
| `patches/gdn-source.patch` | `0b0ba4c2b18173303b46dd8ec381735e1615b313`; four Python files | aa24aa `<2496788660@qq.com>`, upstream FlashInfer #6227 |
| `patches/sm12x-csf-source.patch` | Four commits through `b43f5318bf36af9c4a307d59e7129b16a488c2c5` covering the SM12x CuTe DSL runner and packed expert kernels | Penny `<Pennyroyal@agentmail.to>`, local to this packaging (config 28 of the `sm12x_csf` experiment); not an upstream change |
| `patches/asan-include-compat.patch` | `c84ae2ff261d08bb212f5d72867185876d9d71e7`; one stock `.cu` file | Penny `<Pennyroyal@agentmail.to>`, local to this packaging; not an upstream change |

Each mailbox keeps its original author, date, subject and commit message; the
diff payload moved with the pin, and `accepted-sources.json` records what had to
change in each one. Only the install paths are otherwise adapted. The
MoE mailbox names the `csrc/` tree of the FlashInfer source repository, which
the wheel ships as `flashinfer/data/csrc`, and the GDN mailbox names the
importable `flashinfer/` package, and the SM12x MoE mailbox the same package's
`fused_moe/` tree. All four are rebased onto stock 0.7.5.post1
sources (FlashInfer base `61f84d72101563f78f51598dc4d9d82c24197055`, wheel
`flashinfer_python-0.7.5.post1-py3-none-any.whl`, SHA-256
`aadc64681cca35e1ef4e0471a46ec49190a5e32f15d74b48b06bd2972ed5dd61`); the GDN
mailbox is the only one whose constants moved, and `accepted-sources.json` names
why.
`accepted-sources.json` records the digest of every file before and after the
patch, which is how the step tells stock, accepted and unexpected source apart
and why a repeat run is a no-op instead of a double patch. The module is
compiled with `FLASHINFER_CUDA_ARCH_LIST=12.0f` (the SM12x MoE mailbox changes no
build input: its CuTe-DSL kernels are compiled by the runtime on first use, so an
update that only changes it needs the source step, not a new `.so`) -- `TORCH_CUDA_ARCH_LIST` alone
is ignored here -- through the JIT spec's own Ninja build, and installed at
`flashinfer/data/aot/fused_moe_120/fused_moe_120.so` inside the package, the
first place FlashInfer looks. The stock provider wheels can stay for the other
kernels; the loader prefers the package-local module. No kernel source is
redesigned, and no host binary or private overlay is copied into the image.

After the module is installed the same step prunes the optional
`flashinfer-cubin` wheel through the sibling `prune_cubins.py`: it removes only
the pinned 0.7.5.post1 trtllm-gen cubins whose pinned runners dispatch on SM100,
SM103 or SM107 alone (`fmhaSm100a|fmhaSm100f|fmhaSm103a|fmhaSm107a...`,
`..._sm100a|_sm100f|_sm103a|_sm107a.cubin`), which no SM86/89/120 target can
load, and drops exactly those lines from the distribution RECORD; deep-gemm
cubins, `checksums.txt`, metadata and licenses are retained untouched. A wheel
at another version, a changed payload or an unexpected layout fails before the
first deletion, a repeat run changes nothing, and `--check` verifies the result
read-only (`prune_cubins.py --site DIR` runs the step on its own).

The build keeps your job budget (`MAX_JOBS`) and your `CXX`, and it honours
`CUDAHOSTCXX` for nvcc's host compiler. That honouring is a mapping, not a
pass-through: FlashInfer builds nvcc's `-ccbin` from `CC` and never reads
`CUDAHOSTCXX`, so a host compiler named only in `CUDAHOSTCXX` would be ignored and
nvcc would bind whatever `CC` the environment carried. The step sets `CC` from
`CUDAHOSTCXX` in the build subprocess environment alone, which leaves your shell
and the C++/link compiler as they were, and keeps FlashInfer's own `CC` behaviour
when `CUDAHOSTCXX` is unset. A build failure names the host compiler that was
really used and repeats the build's own output, labelled `stdout`/`stderr` and
trimmed to the last 40 lines of each, because FlashInfer merges the compiler log
into stderr normally but leaves it on stdout, with only its own traceback on
stderr, when `FLASHINFER_JIT_VERBOSE=1` is inherited; either way the fatal
diagnostic survives underneath Ninja's `build stopped` summary. This is what lets
`CC=/usr/bin/gcc CUDAHOSTCXX=/usr/bin/g++-15` mean what it says on a CUDA 13.4
host whose default GCC is too new for the toolkit.

The third input is not one of the fixes. Stock
`flashinfer/data/csrc/nv_internal/cpp/common/memoryUtils.cu` asks for
`<sanitizer/asan_interface.h>` unconditionally while using its macros only under
the ASAN detection the file itself makes a few lines later, and compiler packages
do not universally install that header: Fedora 44's gcc-15.3.1 package, which is
the same package set the image installs, does not, and the SM120 compile stops at
`common_memoryUtils.cuda.o`. The guard asks for the header under the condition the
macros are used under, so a non-ASAN build needs nothing new while an ASAN build
still requires, and still receives, the real header. It is carried as its own
mailbox so the two accepted ones stay as reviewed, and it comes out when the pin
ships the guard upstream or the build environment is defined to always install the
sanitizer development headers.

The MoE changes are the accepted fused-routing prologue and the two folded
finalize/expansion passes, with `FLASHINFER_MOE_FUSED_PROLOGUE=0` as their
kill switch. The native and container launchers enable FP16 accumulation
in the patched SM12x GDN prefill kernels with `FLASHINFER_GDN_FP16_ACCUM_MMA=1`.
This leaves FlashInfer’s own default and the online FP8 selection unchanged.

### Reusing the compiled SM120 module

The container workflow reuses the patched SM120 module from
`$IMAGE:flashinfer-sm120-cache`. This separate registry artifact is available
across release tags and hosted runners. A missing artifact causes a cold build.
The first build with this mechanism must compile; older images have no input
record and are not automatically trusted as cache seeds.

After resolving dependencies, the installer fingerprints the generated Ninja
flags and sources, include trees, linked libraries, CUDA toolchain, actual NVCC
and host compiler with their resolved shared libraries, Python/Torch/TVM FFI
binaries, and the accepted patches and
installer. It compares installed bytes, not just dependency declarations or
version strings. Temporary workspace paths and the SGLang release revision are
excluded. The image still checks out the exact requested release source and runs
its existing package, content and version checks.

A matching input record and artifact digest skip compilation. Missing, malformed
or incompatible entries cause a rebuild; incomplete input identification prevents
reuse. A miss removes the module's old Ninja build directory before compiling,
so previous object files cannot be relinked under a new fingerprint.

The cache keeps at most two modules and their records. It uses `.aot` filenames
for transport, then restores the loader's `.so` path. The Dockerfile's
`flashinfer-artifact` target exports only `/cache`; wheels, environments and Ninja
objects remain outside the artifact. Registry retention controls older image
versions separately. Cache publication failure is reported without blocking the
already-checked release image.

`--build-cache DIR` or `PENNY_FLASHINFER_BUILD_CACHE=DIR` selects this optional
installer cache. Without either, the existing uncached build is unchanged.
Bump `CACHE_SCHEMA` if the artifact format changes. Input records explain which
sections changed when reuse is declined; no fingerprint check is added to serving
startup.

### Source and earlier wheels

The exact executable source of each release is recorded in
[PROVENANCE.md](docs/development/PROVENANCE.md). Releases that carry the FlashInfer SM120
integration above use the pinned 0.7.0.post1 or 0.7.5.post1 dependency set; no new prebuilt
wheel is distributed. The optional NVMe reader is a separate
isolated install and is not included in the main SGLang wheel.

The earlier v2.1.2/v2.3 wheel from source `836206a0ad` has SHA-256
`96cb28701ac6f2ad1523e5607218f4fa68d9f9bb26041d6f36f36e2a39362542`.
It does not contain the later maintenance changes. See
[PROVENANCE.md](docs/development/PROVENANCE.md) for source history.
