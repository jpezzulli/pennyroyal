#!/usr/bin/env bash
# LeChonk Nano. Supply --model-path and --cache-base. Leave context and the
# total KV limit unset to use the checkpoint context and automatic pool sizing.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/lechonk-setup.sh"

# GPU placement and compiler caches must be set before importing Torch.
TP_SIZE="${TP_SIZE:-1}"
SGLANG_MM_PREPROCESS_DEVICE="${SGLANG_MM_PREPROCESS_DEVICE:-cpu}"
NIXL="${NIXL:-off}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0+PTX}"
export SGLANG_HICACHE_MAMBA_EXTRA_GB="${SGLANG_HICACHE_MAMBA_EXTRA_GB:-2.34}"
# The native Mistral loader takes these choices together as model overrides.
DSA_INDEXER=b12x
MOE_PREFILL_BACKEND=mxfp8
pennyroyal_prepare_lechonk "$@"
# Only mapped drafts can share the hot vocabulary before KV sizing.
for option in "${SERVER_OVERRIDES[@]}"; do
  if [[ "$option" == --speculative-token-map ]]; then
    export SGLANG_PENNY_EARLY_DRAFT_SHARE=1
    break
  fi
done

# NEXTN uses this checkpoint. Supply --speculative-token-map only for a
# matching LeChonk map. The runtime chooses graph sizes and admission limits.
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
