#!/usr/bin/env bash
# Flash-Next. Supply --model-path and --cache-base, plus --nixl-storage-base
# for disk. The default KV token limit is automatic. See --help for overrides.
# Original recipe: https://github.com/gabrielolympie/sglang-flashnext-sm120
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/flash-next-options.sh"
pennyroyal_launch_options native "$@"

# Edit GPU placement here, before CUDA starts. TP2 changes the allocator,
# expert scales and width policy together with the device grant.
TP_SIZE="${TP_SIZE:-1}"
SGLANG_MM_PREPROCESS_DEVICE="${SGLANG_MM_PREPROCESS_DEVICE:-cpu}"
NIXL="${NIXL:-on}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6 8.9 12.0+PTX}"
export FLASHINFER_GDN_FP16_ACCUM_MMA="${FLASHINFER_GDN_FP16_ACCUM_MMA:-1}"
source "$SCRIPT_DIR/flash-next-setup.sh"

# TP1 defaults to 7 requests / 36 states, fixed W4 and 0.97. TP2 uses
# 4 / 24, tiered width and 0.94. Both limits are independently editable.
exec "$SGLANG_EXE" serve \
  --model-path "$TARGET_MODEL" \
  --load-format fastsafetensors \
  --served-model-name "${SERVED_MODEL_NAME:-pennyroyal}" \
  --host 0.0.0.0 \
  --port 8001 \
  --tp "$TP_SIZE" \
  --dtype bfloat16 \
  --quantization modelopt_fp4 \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static "$PENNY_MEM_FRACTION_STATIC" \
  "${TOKEN_CAP_ARGS[@]}" \
  --warmups=structured_output \
  --context-length 524288 \
  --json-model-override-args "$TARGET_OVERRIDES" \
  --page-size 64 \
  --max-running-requests "$MAX_RUNNING_REQUESTS" \
  --sleep-on-idle \
  --chunked-prefill-size 4096 \
  --mamba-radix-cache-strategy extra_buffer \
  --mamba-ssm-dtype bfloat16 \
  --max-mamba-cache-size "$MAX_MAMBA_CACHE_SIZE" \
  --gdn-mtp-cache-mode none \
  --linear-attn-decode-backend flashinfer \
  --linear-attn-prefill-backend flashinfer \
  --moe-runner-backend "$PENNY_MOE_RUNNER_BACKEND" \
  --mamba-track-interval 64 \
  --enable-hierarchical-cache \
  --hicache-size "${PENNY_HICACHE_SIZE_GB:-32}" \
  --hicache-host-memory-mode cache \
  --hicache-write-policy write_through \
  --hicache-io-backend kernel \
  --hicache-mem-layout page_first \
  "${HICACHE_STORAGE_ARGS[@]}" \
  "${PLE_ARGS[@]}" \
  --trust-remote-code \
  --chat-template "$CHAT_TEMPLATE" \
  --image-processor-backend "$IMAGE_PROCESSOR_BACKEND" \
  "${PENNY_MM_PREPROCESS_CACHE_ARGS[@]}" \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  "${PENNY_FRSPEC_TESTED_ARGS[@]}" \
  --enable-request-time-stats-logging \
  --enable-metrics \
  --default-chat-template-kwargs "$DEFAULT_CHAT_TEMPLATE_KWARGS" \
  --speculative-algorithm NEXTN \
  --speculative-num-steps "$PENNY_MTP_SPEC_STEPS" \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens "$PENNY_MTP_DRAFT_TOKENS" \
  --speculative-adaptive \
  --speculative-adaptive-config "$ADAPTIVE_CONFIG" \
  --speculative-draft-model-quantization unquant \
  --speculative-token-map "$SCRIPT_DIR/frspec/flash-next-64k.pt" \
  --watchdog-timeout 1800 \
  "${SERVER_OVERRIDES[@]}"
