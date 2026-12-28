#!/usr/bin/env bash
# LeChonk Nano for the prebuilt image. The image supplies the runtime/helpers.
# ./run.sh mounts this directory at /config. Use container paths here.
# Default: TP1 on SM120, bundled NEXTN, 8 requests/40 Mamba slots, automatic KV.
# NIXL=off pairs with ./run.sh --no-nixl. For NIXL=on, use --nixl-root and
# pass --nixl on after --. The bundled 64K map is the default; use
# --speculative-token-map none after -- for full vocabulary.
set -euo pipefail

# --- Saved settings ---------------------------------------------------------
TARGET_MODEL="/models/NemoChonk-Nano-95B-A7B-Preview"
# The entrypoint defaults CACHE_BASE to /cache. Use --cache-base /cache/nano
# for a subdirectory instead of saving a different cache root here.
# For TP2, grant both devices and select two ranks: --gpu 0,1 ... -- --tp 2
TP_SIZE="${TP_SIZE:-1}"
# Total host cache in decimal GB. If unset, the image selects 48 for TP1
# or 32 for TP2 after parsing --tp-size. An explicit --hicache-size wins.
# PENNY_HICACHE_SIZE_GB=20
SGLANG_MM_PREPROCESS_DEVICE=cpu
NIXL=off
NIXL_STORAGE_BASE=/nixl
MAX_RUNNING_REQUESTS=8
MAX_MAMBA_CACHE_SIZE=40
# Blank leaves checkpoint context and automatic KV pool sizing unchanged.
CONTEXT_LENGTH=
MAX_TOTAL_TOKENS=
# -----------------------------------------------------------------------------

CONFIG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-/opt/pennyroyal}"
IMAGE_CONFIGS="$REPO_ROOT/configs/pennyroyal"
# The mounted file is external; all helper and native preflight paths remain in
# the image. native-setup.sh also uses SCRIPT_DIR for its bundled assets.
SCRIPT_DIR="$IMAGE_CONFIGS"
source "$SCRIPT_DIR/lechonk-setup.sh"

# GPU placement and compiler caches must be set before importing Torch.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0+PTX}"
export SGLANG_HICACHE_MAMBA_EXTRA_GB="${SGLANG_HICACHE_MAMBA_EXTRA_GB:-2.34}"
# The native Mistral loader takes these choices together as model overrides.
DSA_INDEXER=b12x
MOE_PREFILL_BACKEND=mxfp8
# Keep the editable external config unless run.sh or a recipe switch overrides it.
NIXL_CONFIG="${NIXL_CONFIG:-$CONFIG_DIR/nixl-posix-frspec.toml}"

# The entrypoint derives TileLang's directory before the recipe switches are
# parsed. Drop only that derived value, then let native-setup rederive it from
# the effective CACHE_BASE. An explicitly supplied TILELANG_CACHE_DIR wins.
if [[ -n "${PENNYROYAL_DERIVED_TILELANG_DIR:-}" &&
      "${TILELANG_CACHE_DIR:-}" == "$PENNYROYAL_DERIVED_TILELANG_DIR" ]]; then
  unset TILELANG_CACHE_DIR
fi
unset PENNYROYAL_DERIVED_TILELANG_DIR
pennyroyal_prepare_lechonk "$@"
# Only mapped drafts can share the hot vocabulary before KV sizing.
for option in "${SERVER_OVERRIDES[@]}"; do
  if [[ "$option" == --speculative-token-map ]]; then
    export SGLANG_PENNY_EARLY_DRAFT_SHARE=1
    break
  fi
done

# The native helper has resolved saved settings and CLI overrides. Refuse an
# enabled disk tier when run.sh used --no-nixl, before SGLang can use the
# image's unmounted /nixl default.
if [[ "$NIXL" == on && "${PENNYROYAL_LAUNCH_NIXL:-on}" != on ]]; then
  echo "LeChonk NIXL=on requires run.sh --nixl-root; remove --no-nixl." >&2
  exit 1
fi

# Keep this command aligned with configs/pennyroyal/serve-lechonk.sh. The native
# helper selects the cache identity and performs checkpoint, media and NIXL
# preflights; SERVER_OVERRIDES carries explicit switches plus resolved defaults.
exec "$SGLANG_EXE" serve \
  --model-path "$TARGET_MODEL" \
  --tokenizer-path "$TARGET_MODEL" \
  --served-model-name "${SERVED_MODEL_NAME:-pennyroyal}" \
  --host 0.0.0.0 \
  --port 8001 \
  --enable-metrics \
  --device cuda \
  --tp-size "$TP_SIZE" \
  --scheduler-launch-cores 8 \
  --model-config-parser mistral \
  --load-format mistral \
  --json-model-override-args "$MODEL_OVERRIDES" \
  --dtype bfloat16 \
  --quantization mistral5_mxfp4 \
  --enable-fp32-lm-head \
  --moe-runner-backend triton \
  --attention-backend flashinfer \
  --image-processor-backend "$IMAGE_PROCESSOR_BACKEND" \
  "${PENNY_MM_PREPROCESS_CACHE_ARGS[@]}" \
  --page-size 64 \
  --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm NEXTN \
  --speculative-draft-kv-cache-dtype fp8_e4m3 \
  --mamba-ssm-dtype float32 \
  --mamba-radix-cache-strategy extra_buffer \
  --mamba-track-interval 256 \
  --max-running-requests "${MAX_RUNNING_REQUESTS:-8}" \
  --max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE:-40}" \
  ${CONTEXT_LENGTH:+--context-length "$CONTEXT_LENGTH"} \
  ${MAX_TOTAL_TOKENS:+--max-total-tokens "$MAX_TOTAL_TOKENS"} \
  --mem-fraction-static 0.95 \
  --chunked-prefill-size "${PREFILL_CHUNK_SIZE:-5888}" \
  --prefill-decode-interval 16 \
  --enable-hierarchical-cache \
  --hicache-size "$PENNY_HICACHE_SIZE_GB" \
  --hicache-host-memory-mode cache \
  --hicache-write-policy write_through \
  --hicache-io-backend kernel \
  --hicache-mem-layout page_first \
  "${HICACHE_STORAGE_ARGS[@]}" \
  --reasoning-parser mistral \
  --tool-call-parser mistral \
  --default-chat-template-kwargs '{"reasoning_effort":"xhigh"}' \
  --watchdog-timeout "${WATCHDOG_TIMEOUT:-1800}" \
  "${SERVER_OVERRIDES[@]}"
