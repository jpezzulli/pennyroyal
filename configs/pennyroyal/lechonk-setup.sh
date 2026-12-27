# Native Nano checkpoint and startup requirements. The server owns sizing.
pennyroyal_lechonk_help() {
  cat <<'HELP'
Usage: serve-lechonk.sh --model-path DIR --cache-base DIR [options]

LeChonk Nano uses vision and bundled NEXTN on one or two SM120 GPUs.
Switches override saved settings and environment values. Grant both GPUs for TP2
with CUDA_VISIBLE_DEVICES or run.sh --gpu 0,1 before the -- separator.
  --model-path DIR                  local Mistral checkpoint (TARGET_MODEL)
  --cache-base DIR                  compiler cache (CACHE_BASE)
  --served-model-name NAME          client model name (default pennyroyal)
  --tp-size N, --tp N               model ranks (TP_SIZE, default 1)
  --max-running-requests N           concurrent requests (default 8)
  --max-mamba-cache-size N           independent device state slots (default 40)
  --context-length N                defaults to checkpoint context
  --max-total-tokens N              automatic when omitted, 64-token pages
  --mem-fraction-static F           default 0.95
  --chunked-prefill-size N          default 5888
  --kv-cache-dtype TYPE             fp8_e4m3 (default) or auto
  --speculative-adaptive            vary NEXTN width on TP1 or TP2 (default off)
  --speculative-adaptive-config PATH
                                    JSON policy for adaptive NEXTN
  --speculative-num-steps N         NEXTN draft steps, 1–7 (fixed default 3)
  --speculative-eagle-topk N        use 1 for the bundled draft
  --speculative-num-draft-tokens N  fixed width, one more than the step count
  --dsa-indexer b12x|auto           default b12x
  --moe-prefill-backend mxfp8|triton  default mxfp8
  --speculative-token-map PATH      optional LeChonk map
  --speculative-use-rejection-sampling
                                    sample draft proposals (default off)
                                    with a 64K map, use fixed NEXTN W4 on TP1 or TP2
  --mm-preprocess-device cpu|cuda:N default cpu
  --hicache-size GB                 total host cache in decimal GB (PENNY_HICACHE_SIZE_GB)
                                    default 48 on TP1, 32 across both GPUs on TP2
  --hicache-mamba-extra-gb GB       extra Mamba share within that total (default 2.34)
  --nixl on|off                     optional FILE disk tier (default off)
  --nixl-storage-base DIR           required with --nixl on
  --nixl-config PATH                default nixl-posix-frspec.toml
  --nixl-max-cache-gb GiB           soft quota, zero means unlimited
  --suppress-metrics-access-log     silence successful metrics polls
  --mm-preprocess-cache-dir DIR     shared processor cache (requires a budget)
  --mm-preprocess-cache-size-mb N   processor cache budget in MiB

For fixed NEXTN, omit all three settings for W4 or supply all three together.
Use 1–7 steps, top-k 1 and one more draft token than steps. For W2 use

  --speculative-num-steps 1 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 2

For adaptive NEXTN, pass both adaptive flags together. The built-in policy
exceeds the default launch width. Set --speculative-num-steps to the largest
candidate in your policy so every width fits the allocated buffers.

  --speculative-adaptive \
  --speculative-adaptive-config /path/to/policy.json \
  --speculative-num-steps 3

This example policy uses W4 for 1–3 requests and W2 for 4 or more.
  {"1":{"candidate_steps":[3]},"4":{"candidate_steps":[1]}}
HELP
}

pennyroyal_lechonk_check_fixed_width() {
  # The option parser already split --name=value and rejected duplicates.
  # Adaptive NEXTN resolves its own launch width from the policy.
  local steps='' topk='' width=''
  while (( $# )); do
    case "$1" in
      --speculative-adaptive) return 0 ;;
      --speculative-num-steps) steps="$2" ;;
      --speculative-eagle-topk) topk="$2" ;;
      --speculative-num-draft-tokens) width="$2" ;;
    esac
    shift
  done
  [[ -n "$steps$topk$width" ]] || return 0
  [[ "$steps" == [1-7] && "$topk" == 1 && "$width" == "$((steps + 1))" ]] && return 0
  echo 'Fixed NEXTN requires all three settings together (1–7 steps, top-k 1, width = steps + 1). Omit all three for W4.' >&2
  echo 'For W2 use --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2.' >&2
  return 2
}

pennyroyal_prepare_lechonk() {
  # Clear inherited Flash-Next kernel switches before selecting Mistral.
  unset QWEN_A_MQA_DEC_GRP QWEN_EP_HC_WIDE QWEN_I_WIDE_LMHEAD QWEN_J_WIDE_FP8LIN \
    SGLANG_ADAPTIVE_TARGET_AUTOTUNE SGLANG_MOE_BULK_LOAD SGLANG_MOE_BULK_PAGE_CACHE \
    SGLANG_PENNY_EARLY_DRAFT_SHARE SGLANG_PENNY_GDN_BA_C1 SGLANG_PENNY_GDN_BA_C2 \
    SGLANG_PENNY_M16_BOTH SGLANG_PENNY_QSA_DIRECT SGLANG_PENNY_RUST_TOKEN_REUSE \
    SGLANG_PENNY_SHARE_MOE_4096 SGLANG_PENNY_W4_SAMPLER_DIR SGLANG_PLE_EARLY_READ \
    SGLANG_QSA_META_PAGE_PARALLEL SGLANG_SM12X_PACKED_SCALE_CACHE SGLANG_TRITON_PDL \
    PENNY_MEM_FRACTION_STATIC PENNY_MOE_RUNNER_BACKEND SGLANG_EXPERIMENTAL_CPP_RADIX_TREE \
    SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND SGLANG_RUST_SERVER SGLANG_RUST_BUILD_MODE
  source "$SCRIPT_DIR/flash-next-options.sh"
  pennyroyal_launch_options lechonk "$@"
  pennyroyal_lechonk_check_fixed_width "${SERVER_OVERRIDES[@]}" || return $?
  # Pass the whole host budget to the server. TP2 uses Rust TreeCore for
  # coordinated restores. TP1 keeps the default Python tree.
  case "$TP_SIZE" in
    1) : "${PENNY_HICACHE_SIZE_GB:=48}" ;;
    2)
      : "${PENNY_HICACHE_SIZE_GB:=32}"
      export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust
      ;;
    *) echo 'LeChonk requires TP_SIZE=1 or 2' >&2; return 1 ;;
  esac
  # The native weight loader glob-matches the checkpoint directory.
  while [[ "${TARGET_MODEL:-}" == */ && "$TARGET_MODEL" != / ]]; do TARGET_MODEL="${TARGET_MODEL%/}"; done
  case "${TARGET_MODEL:-}" in
    *[*?[]*) echo 'TARGET_MODEL cannot contain glob characters' >&2; return 1 ;;
  esac
  source "$SCRIPT_DIR/native-setup.sh"
  local asset
  for asset in params.json tekken.json consolidated.safetensors.index.json consolidated-0000{1,2,3,4}-of-00004.safetensors; do
    [[ -f "$TARGET_MODEL/$asset" ]] || { echo "Missing $asset under $TARGET_MODEL" >&2; return 1; }
  done
  [[ ! -f "$TARGET_MODEL/tokenizer.json" ]] || { echo "LeChonk requires tekken.json without tokenizer.json" >&2; return 1; }

  MODEL_OVERRIDES='{"pennyroyal_fp8_lm_head":true'
  case "$DSA_INDEXER" in
    b12x) MODEL_OVERRIDES+=',"pennyroyal_dsa_indexer":"b12x"' ;;
    auto) ;;
    *) echo '--dsa-indexer must be b12x or auto' >&2; return 2 ;;
  esac
  case "$MOE_PREFILL_BACKEND" in
    mxfp8) MODEL_OVERRIDES+=',"pennyroyal_moe_prefill":"mxfp8"' ;;
    triton) ;;
    *) echo '--moe-prefill-backend must be mxfp8 or triton' >&2; return 2 ;;
  esac
  MODEL_OVERRIDES+='}'
}
