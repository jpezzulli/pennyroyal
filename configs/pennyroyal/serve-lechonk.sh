#!/usr/bin/env bash
# 3.5next LeChonk bring-up: one Mistral-format checkpoint, one GPU, text only.
#
# An opt-in second launch path, not a variant of serve-flash-next-frspec.sh: it
# sources no QFN execution helper, no FR-Spec launcher and no width-policy
# selector, so the Flash-Next qualification cannot leak into it and it cannot drift
# when that profile moves. One model is selected at boot, from --model-path or
# TARGET_MODEL (mistralai/NemoChonk-Nano-95B-A7B-Preview or
# synthetic0x/NemoChonk-Nano-95B-A7B-Heretic, as released), with no download and no
# second checkpoint, and the eager BF16 text-only line below is what a first load
# is measured against.
#
# The Rust HTTP server is the embedded one, reached through the ordinary
# `sglang serve` CLI; BUILD_MODE=never keeps a missing prebuilt extension a startup
# failure rather than a Cargo question. Nothing here installs, builds or fetches: a
# checkpoint that is not on disk is an error, not a download.
#
# Nothing selects this file: it is a path an operator (or a service unit) names,
# and the settings it boots with are named on the same line, as long options.
#   configs/pennyroyal/serve-lechonk.sh \
#     --model-path /models/NemoChonk-Nano-95B-A7B-Preview --cache-base /cache
# The environment spellings still work, and --help lists the whole set.
set -euo pipefail
# Source credit for the checkpoint format: Mistral's native consolidated release
# (params.json / tekken.json / consolidated.safetensors.index.json).

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
# The install owns the CLI and the interpreter, exactly as the configurator's
# native plan resolves them: the venv's `sglang`, and the `python` beside it.
SGLANG_EXE="${SGLANG_EXE:-$REPO_ROOT/.venv/bin/sglang}"
PYTHON="${PYTHON:-$(dirname "$SGLANG_EXE")/python}"

# Name the release and its source before any step can fail -- including the
# argument check below, so a refused command line still says what refused it.
source "$SCRIPT_DIR/startup-summary.sh"
pennyroyal_version_banner

pennyroyal_usage() {
  cat <<'LECHONK_USAGE'
Usage: configs/pennyroyal/serve-lechonk.sh [long options]

Use --option VALUE or --option=VALUE. Command-line values override the
environment settings shown below. Each option takes one nonempty value.
Use ./ for relative paths that start with a dash.

To let the runtime size the KV pool, omit --max-total-tokens and leave
MAX_TOTAL_TOKENS unset or empty. An inherited cap still applies when you
set --mem-fraction-static.

  --model-path DIR            checkpoint directory (TARGET_MODEL)
  --cache-base DIR            durable compiler-cache root (CACHE_BASE, this recipe only)
  --served-model-name NAME    model id API clients use (SERVED_MODEL_NAME, default pennyroyal)
  --context-length N          tokens per request (CONTEXT_LENGTH, default 8192)
  --max-running-requests N    simultaneous requests (MAX_RUNNING_REQUESTS, default 2)
  --max-total-tokens N        KV pool ceiling in tokens, a multiple of the 64-token page
                              (MAX_TOTAL_TOKENS, default: sized by the runtime)
  --chunked-prefill-size N    prefill chunk in tokens, a multiple of the 64-token page
                              (PREFILL_CHUNK_SIZE, default 2048)
  --mem-fraction-static F     GPU memory fraction for weights and KV pool, e.g. 0.9
                              (no environment setting, default: sized by the runtime)
  --kv-cache-dtype TYPE       auto (BF16, the default) or fp8_e4m3
                              (no environment setting)
  --dsa-indexer CHOICE        sparse index selection: auto (the default, the
                              selection already in this tree) or b12x (the
                              indexer bundled in this source, TP1 Nano only,
                              see configs/pennyroyal/LECHONK.md)
                              (no environment setting)
  --moe-prefill-backend CHOICE
                              grouped expert prefill compute: triton (the
                              default, the packed MXFP4 path this beta was
                              measured on) or mxfp8 (native dynamic MXFP8
                              activations, SM120 TP1 Nano only, opt-in, see
                              configs/pennyroyal/LECHONK.md)
                              (no environment setting)

WATCHDOG_TIMEOUT, SGLANG_MAMBA_CONV_DTYPE and TP_SIZE remain environment
settings. This beta uses one device, 64-token pages, BF16 with MXFP4 experts,
eager execution and port 8001 on all interfaces. Radix caching, scheduler
overlap and CUDA graphs are off.
LECHONK_USAGE
}

# One option name, one value. Nothing is forwarded from here: the launch line
# below is still written out flag by flag, so a name this file does not know is
# an error rather than a suggestion, and the recipe-only --cache-base can never
# reach the CLI among the arguments of this source. A missing, empty or
# dash-leading value is refused in both spellings rather than read as "not
# chosen": an operator who writes --model-path= beside a valid export means the
# one thing, and a silently chosen other thing is a boot nobody asked for -- the
# same reason --cache-base=-x is refused instead of becoming an option to mkdir.
declare -A cli_option=()
pennyroyal_take_option() {
  local name="$1" value="$2"
  case "$name" in
    --model-path | --cache-base | --served-model-name | --context-length \
      | --max-running-requests | --max-total-tokens | --chunked-prefill-size \
      | --mem-fraction-static | --kv-cache-dtype | --dsa-indexer \
      | --moe-prefill-backend) ;;
    *)
      printf '%s is not an option of this recipe.\n\n' "$name" >&2
      pennyroyal_usage >&2
      exit 1
      ;;
  esac
  if [[ -z "$value" || "$value" == -* ]]; then
    # A relative path is a value like any other, because one starts with a dot
    # (./models, ../models); a dash is the start of the next option.
    printf '%s needs a value, and not an empty one or one starting with -\n\n' "$name" >&2
    pennyroyal_usage >&2
    exit 1
  fi
  if [[ -n ${cli_option[$name]+set} ]]; then
    printf '%s was given more than once; one value per option.\n' "$name" >&2
    exit 1
  fi
  cli_option[$name]="$value"
}
while (( $# )); do
  argument="$1"
  shift
  case "$argument" in
    -h | --help)
      pennyroyal_usage
      exit 0
      ;;
    --*=*)
      pennyroyal_take_option "${argument%%=*}" "${argument#*=}"
      ;;
    --*)
      # With nothing left after the option, the empty value is what gets refused.
      value=""
      if (( $# )); then
        value="$1"
        shift
      fi
      pennyroyal_take_option "$argument" "$value"
      ;;
    *)
      printf 'Unexpected argument: %s\n\n' "$argument" >&2
      pennyroyal_usage >&2
      exit 1
      ;;
  esac
done

# The options above always carry a value, so a setting this file reads from the
# command line is the operator's answer and the environment is only consulted
# where no option named that setting.
TARGET_MODEL="${cli_option[--model-path]:-${TARGET_MODEL:-}}"
CACHE_BASE="${cli_option[--cache-base]:-${CACHE_BASE:-}}"
[[ -n "$TARGET_MODEL" ]] || {
  echo "Set TARGET_MODEL or pass --model-path to the LeChonk checkpoint directory" >&2
  exit 1
}
[[ -n "$CACHE_BASE" ]] || {
  echo "Set CACHE_BASE or pass --cache-base to the durable compiler-cache root" >&2
  exit 1
}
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
# the operator's, exported or named as one of the long options above: TARGET_MODEL,
# CACHE_BASE, PYTHON, CUDA_VISIBLE_DEVICES, the capacity settings below, and
# SGLANG_MAMBA_CONV_DTYPE.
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

# A single-device baseline. An exported TP_SIZE is honored only while it says the
# same thing this file does, so a startup environment carried over from the
# two-card launch cannot ask for ranks this recipe never passes.
if [[ -n "${TP_SIZE:-}" && "$TP_SIZE" != 1 ]]; then
  echo "This launch is TP1: one model, one GPU. Got TP_SIZE=$TP_SIZE." >&2
  exit 1
fi
# Modest starting limits for a functional boot. Every one of them yields to the
# long option above, and to the name the other launch paths already use, so the
# service can pick its own capacity without editing this file; the page size is
# part of the baseline (64, with the radix cache off below) rather than a knob.
#
# Omit --max-total-tokens when the setting is empty so the runtime can
# size the KV pool from available memory after loading weights.
PAGE_SIZE=64
CONTEXT_LENGTH="${cli_option[--context-length]:-${CONTEXT_LENGTH:-8192}}"
MAX_RUNNING_REQUESTS="${cli_option[--max-running-requests]:-${MAX_RUNNING_REQUESTS:-2}}"
MAX_TOTAL_TOKENS="${cli_option[--max-total-tokens]:-${MAX_TOTAL_TOKENS:-}}"
PREFILL_CHUNK_SIZE="${cli_option[--chunked-prefill-size]:-${PREFILL_CHUNK_SIZE:-2048}}"
WATCHDOG_TIMEOUT="${WATCHDOG_TIMEOUT:-1800}"
# Two settings are only ever asked for on the command line, so they have no
# environment spelling to preserve and no default number of their own: the KV
# cache format is the runtime's auto (the BF16 this baseline was measured on,
# because the weights are BF16) and the memory fraction is left to the runtime.
KV_CACHE_DTYPE="${cli_option[--kv-cache-dtype]:-auto}"
MEM_FRACTION_STATIC="${cli_option[--mem-fraction-static]:-}"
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
# A chosen memory fraction stays a fraction: it reaches the CLI as
# --mem-fraction-static and is never turned into a token ceiling here, so the
# pool the runtime profiles is still the runtime's to size, and the two settings
# can be named together. The fraction has no environment spelling and no preset
# of its own, because this bring-up measures what the launch states.
MEM_FRACTION_ARGS=()
if [[ -n "$MEM_FRACTION_STATIC" ]]; then
  if [[ ! "$MEM_FRACTION_STATIC" =~ ^0\.[0-9]*[1-9][0-9]*$ ]]; then
    echo "--mem-fraction-static must be a fraction below 1 spelled 0.N, got '$MEM_FRACTION_STATIC'" >&2
    exit 1
  fi
  MEM_FRACTION_ARGS=(--mem-fraction-static "$MEM_FRACTION_STATIC")
fi
# The two KV cache formats this recipe is measured on, and no new capacity with
# either: fp8_e4m3 stores attention keys and values in FP8 while the checkpoint
# weights are loaded exactly as they are for auto (configs/pennyroyal/LECHONK.md,
# "Optional FP8 KV cache"). Every other format the runtime knows is refused here
# rather than booted unmeasured on this checkpoint.
case "$KV_CACHE_DTYPE" in
  auto | fp8_e4m3) ;;
  *)
    echo "--kv-cache-dtype must be auto or fp8_e4m3, got '$KV_CACHE_DTYPE'" >&2
    exit 1
    ;;
esac
# Which sparse index selection this boot runs. `auto` is the selection already in
# this tree -- the stock scoring, or the external b12x donor where one is
# installed; `b12x` names the indexer bundled in this source instead, and the
# runtime refuses it for any shape its kernels are not written for. The
# choice is a launch line, not a checkpoint fact, so it travels in the model
# override map below rather than in a new server argument: an out-of-range
# selection is refused here, before the CLI is reached, like every other value
# this file cannot honor.
DSA_INDEXER="${cli_option[--dsa-indexer]:-auto}"
case "$DSA_INDEXER" in
  auto | b12x) ;;
  *)
    echo "--dsa-indexer must be auto or b12x, got '$DSA_INDEXER'" >&2
    exit 1
    ;;
esac
# Which compute the grouped routed-expert prefill runs on. `triton` is the
# default, the packed MXFP4 path this beta was measured on; `mxfp8` asks for the
# native expert kernel, which quantizes the activations to MXFP8 as they arrive
# and keeps the BF16 control path around them, and is refused by the runtime for
# any shape it is not written for. The MoE runner backend stays triton either
# way, and only the grouped ordinary prefill moves: the small Strata fast path,
# decode and the packed checkpoint weights are untouched. Like the indexer
# selection this is a launch line and not a checkpoint fact, so it travels in the
# model override map below rather than in a new server argument.
MOE_PREFILL_BACKEND="${cli_option[--moe-prefill-backend]:-triton}"
case "$MOE_PREFILL_BACKEND" in
  triton | mxfp8) ;;
  *)
    echo "--moe-prefill-backend must be triton or mxfp8, got '$MOE_PREFILL_BACKEND'" >&2
    exit 1
    ;;
esac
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
    echo "TARGET_MODEL (--model-path) cannot contain the glob characters * ? or [: $TARGET_MODEL" >&2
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
SERVED_MODEL="${cli_option[--served-model-name]:-${SERVED_MODEL_NAME:-pennyroyal}}"
# --language-model-only is admitted by the runtime for one composite architecture
# only, so for this checkpoint the same switch reaches the config through the JSON
# override, which the mistral parser applies after it has parsed params.json. The
# indexer selection rides the same map, and with the default `auto` the key is
# absent from it rather than spelled out, so the default launch line stays the
# line this beta already boots.
MODEL_OVERRIDES='{"language_model_only":true}'
if [[ "$DSA_INDEXER" == b12x ]]; then
  MODEL_OVERRIDES='{"language_model_only":true,"pennyroyal_dsa_indexer":"b12x"}'
fi
# The expert prefill selection is one more key of that one map, added to whatever
# the indexer choice left behind rather than written as a third line: the map the
# CLI is handed keeps both keys when both were opted into, in whichever order the
# two options were named, and neither choice can drop the other.
if [[ "$MOE_PREFILL_BACKEND" == mxfp8 ]]; then
  MODEL_OVERRIDES="${MODEL_OVERRIDES%\}},\"pennyroyal_moe_prefill\":\"mxfp8\"}"
fi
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
  --page-size "$PAGE_SIZE" --kv-cache-dtype "$KV_CACHE_DTYPE" \
  --mamba-ssm-dtype float32 \
  --reasoning-parser mistral --tool-call-parser mistral \
  --context-length "$CONTEXT_LENGTH" --max-running-requests "$MAX_RUNNING_REQUESTS" \
  "${MAX_TOTAL_TOKENS_ARGS[@]}" "${MEM_FRACTION_ARGS[@]}" \
  --chunked-prefill-size "$PREFILL_CHUNK_SIZE" \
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
printf '  Weights: dtype bfloat16 | quantization mistral5_mxfp4 | MoE runner triton | expert prefill %s\n' "$MOE_PREFILL_BACKEND"
printf '  Attention: flashinfer | DSA indexer %s\n' "$DSA_INDEXER"
printf '  States: mamba SSM float32 | mamba conv %s | KV dtype %s | page size %s\n' \
  "$MAMBA_CONV_DTYPE" "$KV_CACHE_DTYPE" "$PAGE_SIZE"
printf '  Limits: context %s | total tokens %s | memory fraction %s | requests %s | chunked prefill %s | watchdog %s\n' \
  "$CONTEXT_LENGTH" "${MAX_TOTAL_TOKENS:-auto}" "${MEM_FRACTION_STATIC:-auto}" "$MAX_RUNNING_REQUESTS" "$PREFILL_CHUNK_SIZE" "$WATCHDOG_TIMEOUT"
printf '  Cache root: %s\n' "$CACHE_BASE"
printf '  Guards: radix cache, overlap schedule and both CUDA graphs off\n\n'

exec "$SGLANG_EXE" "${launch_args[@]}"
