#!/usr/bin/env bash
# 3.5next LeChonk bring-up: one Mistral-format checkpoint, one GPU, text only.
#
# An opt-in second launch path, not a variant of serve-flash-next-frspec.sh: it
# sources no QFN execution helper, no FR-Spec launcher and no width-policy
# selector, so the Flash-Next qualification cannot leak into it and it cannot drift
# when that profile moves. One model is selected at boot, from TARGET_MODEL
# (mistralai/NemoChonk-Nano-95B-A7B-Preview or
# synthetic0x/NemoChonk-Nano-95B-A7B-Heretic, as released), with no download and no
# second checkpoint, and the eager BF16 text-only line below is what a first load
# is measured against.
#
# The Rust HTTP server is the embedded one, reached through the ordinary
# `sglang serve` CLI; BUILD_MODE=never keeps a missing prebuilt extension a startup
# failure rather than a Cargo question. Nothing here installs, builds or fetches: a
# checkpoint that is not on disk is an error, not a download.
#
# Nothing selects this file: it is a path an operator (or a service unit) names.
#   TARGET_MODEL=/models/NemoChonk-Nano-95B-A7B-Preview CACHE_BASE=/cache \
#     configs/pennyroyal/serve-lechonk.sh
set -euo pipefail
# Source credit for the checkpoint format: Mistral's native consolidated release
# (params.json / tekken.json / consolidated.safetensors.index.json).

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
# The install owns the CLI and the interpreter, exactly as the configurator's
# native plan resolves them: the venv's `sglang`, and the `python` beside it.
SGLANG_EXE="${SGLANG_EXE:-$REPO_ROOT/.venv/bin/sglang}"
PYTHON="${PYTHON:-$(dirname "$SGLANG_EXE")/python}"
TARGET_MODEL="${TARGET_MODEL:?Set TARGET_MODEL to the LeChonk checkpoint directory}"
CACHE_BASE="${CACHE_BASE:?Set CACHE_BASE to the durable compiler-cache root}"
# The checkpoint path is used exactly as it was given -- no realpath, no symlink
# resolution, no renaming -- except that its trailing separators are trimmed. The
# loader joins the index's shard names onto the path it is handed and compares that
# against the files it globbed (python/sglang/srt/model_loader/loader.py and
# model_loader/weight_utils.py), so a doubled separator there drops every weight
# even when the full release is on disk, and one plain spelling is what this
# launch's own report can then be read against. The root stays the root.
while [[ "$TARGET_MODEL" == */ && "$TARGET_MODEL" != "/" ]]; do
  TARGET_MODEL="${TARGET_MODEL%/}"
done

# Every name the Flash-Next launch exports is a selection of its own qualified
# stack: the SM12x expert scales, the wide verify paths, the bulk-load plan, the
# Rust tree core and the rendered-token reuse. A startup environment carried over
# from that launch would hand them to this one as choices it never made, so the
# whole export surface of configs/pennyroyal/qfn-execution.sh -- that file, and
# nothing else -- is cleared here, and the two names this launch does require are
# stated after the clear, assigned rather than defaulted: an ambient value for
# either would be a silent fallback to the old HTTP server, or to a Cargo build of
# an extension this image is expected to carry. Every generic launcher name stays
# the operator's: TARGET_MODEL, CACHE_BASE, PYTHON, CUDA_VISIBLE_DEVICES, the
# capacity settings below, and SGLANG_MAMBA_CONV_DTYPE.
qfn_profile_exports=(
  PENNY_MEM_FRACTION_STATIC
  PENNY_MOE_RUNNER_BACKEND
  QWEN_A_MQA_DEC_GRP
  QWEN_EP_HC_WIDE
  QWEN_I_WIDE_LMHEAD
  QWEN_J_WIDE_FP8LIN
  SGLANG_ADAPTIVE_TARGET_AUTOTUNE
  SGLANG_EXPERIMENTAL_CPP_RADIX_TREE
  SGLANG_MOE_BULK_LOAD
  SGLANG_MOE_BULK_PAGE_CACHE
  SGLANG_PENNY_EARLY_DRAFT_SHARE
  SGLANG_PENNY_GDN_BA_C1
  SGLANG_PENNY_GDN_BA_C2
  SGLANG_PENNY_M16_BOTH
  SGLANG_PENNY_QSA_DIRECT
  SGLANG_PENNY_RUST_TOKEN_REUSE
  SGLANG_PENNY_SHARE_MOE_4096
  SGLANG_PENNY_W4_SAMPLER_DIR
  SGLANG_PLE_EARLY_READ
  SGLANG_QSA_META_PAGE_PARALLEL
  SGLANG_RUST_BUILD_MODE
  SGLANG_RUST_SERVER
  SGLANG_SM12X_PACKED_SCALE_CACHE
  SGLANG_TRITON_PDL
  SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND
)
unset "${qfn_profile_exports[@]}"
export SGLANG_RUST_SERVER=1
export SGLANG_RUST_BUILD_MODE=never

# Name the release and its source before any preflight step can fail.
source "$SCRIPT_DIR/startup-summary.sh"
pennyroyal_version_banner

# A single-device baseline. An exported TP_SIZE is honored only while it says the
# same thing this file does, so a startup environment carried over from the
# two-card launch cannot ask for ranks this recipe never passes.
if [[ -n "${TP_SIZE:-}" && "$TP_SIZE" != 1 ]]; then
  echo "This launch is TP1: one model, one GPU. Got TP_SIZE=$TP_SIZE." >&2
  exit 1
fi
# Modest starting limits for a functional boot. Every one of them yields to the
# name the other launch paths already use, so the service can pick its own
# capacity without editing this file; the page size is part of the baseline
# (64, with the radix cache off below) rather than a knob.
#
# Omit --max-total-tokens when the setting is empty so the runtime can
# size the KV pool from available memory after loading weights.
PAGE_SIZE=64
CONTEXT_LENGTH="${CONTEXT_LENGTH:-8192}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-2}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-2048}"
WATCHDOG_TIMEOUT="${WATCHDOG_TIMEOUT:-1800}"
# The recurrent conv state stays BF16 (the runtime's own default) while the SSM
# state is asked for in FP32 on the launch line; the accepted spellings are the
# runtime's (python/sglang/srt/configs/mamba_utils.py reads
# SGLANG_MAMBA_CONV_DTYPE and ignores anything else), so an unusable choice is
# refused here rather than dropped between this report and the server.
MAMBA_CONV_DTYPE="${SGLANG_MAMBA_CONV_DTYPE:-bfloat16}"
case "$MAMBA_CONV_DTYPE" in
  bfloat16 | float16 | float32) ;;
  *) echo "SGLANG_MAMBA_CONV_DTYPE must be bfloat16, float16 or float32, got '$MAMBA_CONV_DTYPE'" >&2; exit 1 ;;
esac
for limit_name in CONTEXT_LENGTH MAX_RUNNING_REQUESTS PREFILL_CHUNK_SIZE WATCHDOG_TIMEOUT; do
  if [[ ! ${!limit_name} =~ ^[1-9][0-9]*$ ]]; then
    echo "$limit_name must be a positive integer, got '${!limit_name}'" >&2
    exit 1
  fi
done
MAX_TOTAL_TOKENS_ARGS=()
if [[ -n "$MAX_TOTAL_TOKENS" ]]; then
  if [[ ! "$MAX_TOTAL_TOKENS" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_TOTAL_TOKENS must be a positive integer, got '$MAX_TOTAL_TOKENS'" >&2
    exit 1
  fi
  # An explicit cap must fit one full request in whole pages.
  if (( MAX_TOTAL_TOKENS % PAGE_SIZE )); then
    echo "MAX_TOTAL_TOKENS must be aligned to the page size $PAGE_SIZE, got '$MAX_TOTAL_TOKENS'" >&2
    exit 1
  fi
  if (( MAX_TOTAL_TOKENS < CONTEXT_LENGTH )); then
    echo "MAX_TOTAL_TOKENS ($MAX_TOTAL_TOKENS) cannot hold one request of CONTEXT_LENGTH ($CONTEXT_LENGTH)" >&2
    exit 1
  fi
  MAX_TOTAL_TOKENS_ARGS=(--max-total-tokens "$MAX_TOTAL_TOKENS")
fi
# Prefill chunks must be page-aligned even with automatic pool sizing.
if (( PREFILL_CHUNK_SIZE % PAGE_SIZE )); then
  echo "PREFILL_CHUNK_SIZE must be aligned to the page size $PAGE_SIZE, got '$PREFILL_CHUNK_SIZE'" >&2
  exit 1
fi

[[ -x "$SGLANG_EXE" ]] || { echo "Required executable missing: $SGLANG_EXE" >&2; exit 1; }
[[ -x "$PYTHON" ]] || { echo "Required executable missing: $PYTHON" >&2; exit 1; }
# The mistral load format globs `consolidated*.safetensors` with the checkpoint
# path unescaped (python/sglang/srt/model_loader/loader.py), so a directory name
# holding glob magic matches no weights -- or another directory's -- and the server
# reports an empty checkpoint from deep inside the load. The checkpoint name is the
# one the loader globs, so only it is refused here: the cache root is quoted through
# mkdir and never reaches a weight glob, and a durable cache directory named like
# 'cache [nvme]' is an operator's own choice.
case "$TARGET_MODEL" in
  *[*?[]*)
    echo "TARGET_MODEL cannot contain the glob characters * ? or [: $TARGET_MODEL" >&2
    exit 1
    ;;
esac
[[ -d "$TARGET_MODEL" ]] || { echo "LeChonk checkpoint directory missing: $TARGET_MODEL" >&2; exit 1; }
# The native release this baseline is measured on, and nothing else: the Mistral
# config, the tekken tokenizer, and the consolidated index the loader reads.
for asset_name in params.json tekken.json consolidated.safetensors.index.json; do
  if [[ ! -f "$TARGET_MODEL/$asset_name" ]]; then
    echo "LeChonk checkpoint is not a native Mistral release: missing $asset_name under $TARGET_MODEL" >&2
    exit 1
  fi
done
# A tokenizer.json beside tekken.json is not a second tokenizer to choose from: the
# runtime reports such a directory as a non-bare checkpoint
# (python/sglang/srt/utils/hf_transformers/mistral_utils.py, same answer from the
# Rust tokenizer) and loads that file instead, whose converted ids do not line up
# with tekken's, so generation would run on shifted tokens without saying so.
if [[ -f "$TARGET_MODEL/tokenizer.json" ]]; then
  echo "LeChonk checkpoint must ship tekken.json without a tokenizer.json beside it: $TARGET_MODEL" >&2
  exit 1
fi
# The released layout is the index's answer, not a glob of whatever is on disk: a
# four-shard consolidated release, mapped entry by entry, with every mapped shard
# present. A value the index states that is not one of those names (or no value at
# all) is a different release, and a file the index names that is not there is a
# partial download; both are refused before the server starts, and neither is
# repaired here.
shard_count="$("$PYTHON" - "$TARGET_MODEL" <<'LECHONK_INDEX'
import json
import os
import sys

model_dir = sys.argv[1]
shards = [f"consolidated-{index:05d}-of-00004.safetensors" for index in range(1, 5)]
try:
    with open(
        os.path.join(model_dir, "consolidated.safetensors.index.json"), encoding="utf-8"
    ) as handle:
        weight_map = json.load(handle)["weight_map"]
except (OSError, ValueError, KeyError, TypeError) as error:
    raise SystemExit(f"cannot read the consolidated index: {error}")
if not isinstance(weight_map, dict) or not weight_map:
    raise SystemExit("cannot read the consolidated index: it maps no weight")
mapped = set()
for weight, shard in weight_map.items():
    if not isinstance(shard, str) or shard not in shards:
        raise SystemExit(
            f"unexpected shard in the consolidated index: {weight} -> {shard!r}"
        )
    mapped.add(shard)
if mapped != set(shards):
    raise SystemExit(
        "the consolidated index maps only: " + ", ".join(sorted(mapped))
    )
for shard in shards:
    if not os.path.isfile(os.path.join(model_dir, shard)):
        raise SystemExit(f"shard named by the consolidated index is missing: {shard}")
print(len(shards))
LECHONK_INDEX
)" || {
  echo "LeChonk checkpoint is not the released four-shard layout: $TARGET_MODEL" >&2
  exit 1
}

# Durable caches, all under one root, as every other Penny launch keeps them.
mkdir -p "$CACHE_BASE"/{huggingface,torch,torchinductor,triton,cuda,flashinfer,sglang/jit}
export HF_HOME="$CACHE_BASE/huggingface" XDG_CACHE_HOME="$CACHE_BASE"
export TORCH_HOME="$CACHE_BASE/torch" TORCHINDUCTOR_CACHE_DIR="$CACHE_BASE/torchinductor"
export TRITON_CACHE_DIR="$CACHE_BASE/triton" CUDA_CACHE_PATH="$CACHE_BASE/cuda"
export FLASHINFER_WORKSPACE_BASE="$CACHE_BASE/flashinfer"
export SGLANG_CACHE_DIR="$CACHE_BASE/sglang" SGLANG_JIT_CACHE_DIR="$CACHE_BASE/sglang/jit"
# One device, so the arch list is the one this launch runs on rather than the
# fat binary a multi-device image builds.
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then CUDA_VISIBLE_DEVICES=0; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDACXX="${CUDACXX:-$CUDA_HOME/bin/nvcc}"
export CC="${CC:-/usr/bin/gcc-15}" CXX="${CXX:-/usr/bin/g++-15}"
export CUDAHOSTCXX="${CUDAHOSTCXX:-$CXX}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0+PTX}"
export PENNY_BUILD_JOBS="${PENNY_BUILD_JOBS:-4}"
export MAX_JOBS="${MAX_JOBS:-$PENNY_BUILD_JOBS}" CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$PENNY_BUILD_JOBS}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
: "${PYTORCH_CUDA_ALLOC_CONF:=expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF
export SGLANG_NUMA_BIND_V2=false SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_MAMBA_CONV_DTYPE="$MAMBA_CONV_DTYPE"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

# The host and served-model convention of every Penny launch: 0.0.0.0:8001, and
# SERVED_MODEL_NAME (default pennyroyal) as the ID API clients use. The host and
# port are assigned, not defaulted, because this recipe is a fixed bring-up
# baseline.
HOST=0.0.0.0
PORT=8001
SERVED_MODEL="${SERVED_MODEL_NAME:-pennyroyal}"
# --language-model-only is admitted by the runtime for one composite architecture
# only, so for this checkpoint the same switch reaches the config through the JSON
# override, which the mistral parser applies after it has parsed params.json.
MODEL_OVERRIDES='{"language_model_only":true}'
printf 'Pennyroyal profile: LeChonk text bring-up\n  runtime: %s\n  target: %s (%s shards)\n  cache root: %s\n' \
  "$SGLANG_EXE" "$TARGET_MODEL" "$shard_count" "$CACHE_BASE"

launch_args=(serve
  --model-path "$TARGET_MODEL" \
  --tokenizer-path "$TARGET_MODEL" \
  --model-config-parser mistral \
  --load-format mistral \
  --json-model-override-args "$MODEL_OVERRIDES" \
  --served-model-name "$SERVED_MODEL" \
  --host "$HOST" --port "$PORT" \
  --enable-metrics \
  --tp-size 1 \
  --dtype bfloat16 --enable-fp32-lm-head \
  --quantization mistral5_mxfp4 \
  --moe-runner-backend triton \
  --attention-backend flashinfer \
  --page-size "$PAGE_SIZE" --kv-cache-dtype auto \
  --mamba-ssm-dtype float32 \
  --reasoning-parser mistral --tool-call-parser mistral \
  --context-length "$CONTEXT_LENGTH" --max-running-requests "$MAX_RUNNING_REQUESTS" \
  "${MAX_TOTAL_TOKENS_ARGS[@]}" --chunked-prefill-size "$PREFILL_CHUNK_SIZE" \
  # Bring-up guards, not permanent policy: the mamba no_buffer strategy the
  # default radix cache would select accepts only page 1 and no overlap schedule,
  # so the cache is off for this launch and page 64 stands; captured graphs are
  # off in both phases while the kernels this line asks for are still being
  # brought up.
  --disable-radix-cache --disable-overlap-schedule \
  --disable-prefill-cuda-graph --disable-decode-cuda-graph \
  --watchdog-timeout "$WATCHDOG_TIMEOUT")

# Compact and true: what this boot asked for, in the words the launch line uses,
# with no secrets and nothing that was not passed.
printf '\nPennyroyal startup — LeChonk text bring-up\n'
printf '  Model: %s (served as %s) | TP: 1 | eager, text only\n' \
  "$TARGET_MODEL" "$SERVED_MODEL"
printf '  Endpoint: http://%s:%s | runtime: %s | Rust server: on, prebuilt only\n' \
  "$HOST" "$PORT" "$SGLANG_EXE"
printf '  Weights: dtype bfloat16 | quantization mistral5_mxfp4 | MoE runner triton | attention flashinfer\n'
printf '  States: mamba SSM float32 | mamba conv %s | KV dtype auto | page size %s\n' \
  "$MAMBA_CONV_DTYPE" "$PAGE_SIZE"
printf '  Limits: context %s | total tokens %s | requests %s | chunked prefill %s | watchdog %s\n' \
  "$CONTEXT_LENGTH" "${MAX_TOTAL_TOKENS:-auto}" "$MAX_RUNNING_REQUESTS" "$PREFILL_CHUNK_SIZE" "$WATCHDOG_TIMEOUT"
printf '  Cache root: %s\n' "$CACHE_BASE"
printf '  Guards: radix cache, overlap schedule and both CUDA graphs off\n\n'

exec "$SGLANG_EXE" "${launch_args[@]}"
