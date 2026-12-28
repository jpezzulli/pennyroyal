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
                                    optional JSON policy for adaptive NEXTN
                                    (built-in adaptive needs no config)
  --speculative-num-steps N         NEXTN draft steps, 1–7 (fixed default 3)
  --speculative-eagle-topk N        use 1 for the bundled draft
  --speculative-num-draft-tokens N  fixed width, one more than the step count
  --dsa-indexer b12x|auto           default b12x
  --moe-prefill-backend mxfp8|triton  default mxfp8
  --speculative-token-map PATH      bundled 64K map by default; none = full vocabulary
  --speculative-use-rejection-sampling[=true|false]
                                    on for mapped fixed W4; =false disables
                                    mapped rejection requires fixed W4, adaptive off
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
uses 7 steps when omitted. A custom policy must use its largest candidate_steps
as --speculative-num-steps (inferred when omitted); an adaptive config without
--speculative-adaptive is refused.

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
  if [[ "$steps" != [1-7] || "$topk" != 1 || "$width" != [2-8] ]]; then
    echo 'Fixed NEXTN requires all three settings together (1–7 steps, top-k 1, width = steps + 1). Omit all three for W4.' >&2
    return 2
  fi
  [[ "$width" == "$((steps + 1))" ]] && return 0
  echo 'Fixed NEXTN requires all three settings together (1–7 steps, top-k 1, width = steps + 1). Omit all three for W4.' >&2
  echo 'For W2 use --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2.' >&2
  return 2
}

# Print the widest candidate in an adaptive JSON policy. This is deliberately
# stdlib-only: the launch must not import torch just to size its launch width.
pennyroyal_lechonk_adaptive_max() {
  local config="$1"
  [[ -f "$config" && -r "$config" ]] || {
    echo "LeChonk adaptive config is missing or unreadable: $config" >&2
    return 1
  }
  "${PYTHON:-python3}" - "$config" <<'PY'
import json
import sys

path = sys.argv[1]
try:
    with open(path, encoding="utf-8") as stream:
        policy = json.load(stream)
    if not isinstance(policy, dict):
        raise ValueError("top-level JSON value must be an object")
    steps = set()
    for key, entry in policy.items():
        if not key.isdigit():
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"BS {key}: entry must be an object")
        values = entry.get("candidate_steps")
        if (
            not isinstance(values, list)
            or not values
            or not all(
                isinstance(value, int) and not isinstance(value, bool) and value >= 0
                for value in values
            )
        ):
            raise ValueError(
                f"BS {key}: candidate_steps must be a nonempty list of non-negative integers"
            )
        steps.update(values)
    if not steps:
        raise ValueError("policy has no integer batch-size entries with candidate_steps")
    widest = max(steps)
    if not 1 <= widest <= 7:
        raise ValueError(f"widest candidate_steps {widest} is outside the Nano range 1–7")
    print(widest)
except Exception as exc:
    print(f"Invalid LeChonk adaptive config {path}: {exc}", file=sys.stderr)
    raise SystemExit(2)
PY
}

# Resolve Nano speculation after the shared option parser. CLI values win over
# environment/saved values; defaults are appended only when no explicit value
# exists. The full-vocabulary sentinel is removed before the native early-share
# loop and before sglang sees the arguments.
pennyroyal_lechonk_resolve_spec() {
  local bundled="$SCRIPT_DIR/frspec/lechonk-coding-64k.pt"
  local map_value="${SPECULATIVE_TOKEN_MAP-}"
  local rejection_value="${SPECULATIVE_USE_REJECTION_SAMPLING-}"
  local adaptive_value="${SPECULATIVE_ADAPTIVE-}"
  local adaptive_config_value="${SPECULATIVE_ADAPTIVE_CONFIG-}"
  local steps="${SPECULATIVE_NUM_STEPS-}"
  local topk="${SPECULATIVE_EAGLE_TOPK-}"
  local width="${SPECULATIVE_NUM_DRAFT_TOKENS-}"
  local map_explicit=0 rejection_explicit=0 adaptive_explicit=0 config_explicit=0
  local steps_explicit=0 topk_explicit=0 width_explicit=0
  local mapped=1 fixed_present=0 fixed_w4=0
  local adaptive_max option value i=0
  local -a resolved=()
  LECHONK_BUNDLED_MAP_SELECTED=0

  while (( i < ${#SERVER_OVERRIDES[@]} )); do
    option="${SERVER_OVERRIDES[$i]}"
    case "$option" in
      --speculative-token-map)
        value="${SERVER_OVERRIDES[$((i + 1))]:-}"
        map_explicit=1
        map_value="$value"
        [[ "${value,,}" == none || "${value,,}" == full ]] || resolved+=("$option" "$value")
        ((i += 2))
        ;;
      --speculative-use-rejection-sampling)
        rejection_explicit=1
        rejection_value=true
        resolved+=("$option")
        ((i += 1))
        ;;
      --speculative-use-rejection-sampling=*)
        rejection_explicit=1
        rejection_value="${option#*=}"
        [[ "${rejection_value,,}" == 0 || "${rejection_value,,}" == false || "${rejection_value,,}" == no || "${rejection_value,,}" == n || "${rejection_value,,}" == off ]] || resolved+=("--speculative-use-rejection-sampling")
        ((i += 1))
        ;;
      --speculative-adaptive)
        adaptive_explicit=1
        adaptive_value=true
        resolved+=("$option")
        ((i += 1))
        ;;
      --speculative-adaptive=*)
        adaptive_explicit=1
        adaptive_value="${option#*=}"
        [[ "${adaptive_value,,}" == 0 || "${adaptive_value,,}" == false || "${adaptive_value,,}" == no || "${adaptive_value,,}" == n || "${adaptive_value,,}" == off ]] || resolved+=("--speculative-adaptive")
        ((i += 1))
        ;;
      --speculative-adaptive-config)
        value="${SERVER_OVERRIDES[$((i + 1))]:-}"
        config_explicit=1
        adaptive_config_value="$value"
        case "${value,,}" in
          none|off|clear) ;;
          *) resolved+=("$option" "$value") ;;
        esac
        ((i += 2))
        ;;
      --speculative-num-steps|--speculative-eagle-topk|--speculative-num-draft-tokens)
        value="${SERVER_OVERRIDES[$((i + 1))]:-}"
        case "$option" in
          --speculative-num-steps) steps_explicit=1; steps="$value" ;;
          --speculative-eagle-topk) topk_explicit=1; topk="$value" ;;
          --speculative-num-draft-tokens) width_explicit=1; width="$value" ;;
        esac
        resolved+=("$option" "$value")
        ((i += 2))
        ;;
      --suppress-metrics-access-log)
        resolved+=("$option")
        ((i += 1))
        ;;
      *)
        resolved+=("$option" "${SERVER_OVERRIDES[$((i + 1))]:-}")
        ((i += 2))
        ;;
    esac
  done

  case "${map_value,,}" in
    none|full)
      map_value=none
      mapped=0
      ;;
    '')
      map_value="$bundled"
      ;;
  esac
  case "${adaptive_config_value,,}" in
    none|off|clear) adaptive_config_value='' ;;
  esac
  case "${rejection_value,,}" in
    '') ;;
    1|true|yes|y|on) rejection_value=true ;;
    0|false|no|n|off) rejection_value=false ;;
    *) echo "Invalid SPECULATIVE_USE_REJECTION_SAMPLING value: $rejection_value" >&2; return 2 ;;
  esac
  case "${adaptive_value,,}" in
    ''|0|false|no|n|off) adaptive_value=false ;;
    1|true|yes|y|on) adaptive_value=true ;;
    *) echo "Invalid SPECULATIVE_ADAPTIVE value: $adaptive_value" >&2; return 2 ;;
  esac
  if [[ -n "$steps" && "$steps" != [1-7] ]]; then
    echo 'SPECULATIVE_NUM_STEPS must be from 1 to 7' >&2
    return 2
  fi
  if [[ -n "$topk" && "$topk" != 1 ]]; then
    echo 'SPECULATIVE_EAGLE_TOPK must be 1 for the bundled Nano draft' >&2
    return 2
  fi
  if [[ -n "$width" && "$width" != [2-8] ]]; then
    echo 'SPECULATIVE_NUM_DRAFT_TOKENS must be steps + 1 (2 through 8)' >&2
    return 2
  fi
  if [[ "$adaptive_value" != true && -n "$adaptive_config_value" ]]; then
    echo 'SPECULATIVE_ADAPTIVE_CONFIG requires --speculative-adaptive' >&2
    return 2
  fi

  if [[ -n "$steps$topk$width" ]]; then fixed_present=1; fi
  if [[ "$adaptive_value" == true ]]; then
    if [[ -n "$adaptive_config_value" ]]; then
      adaptive_max="$(pennyroyal_lechonk_adaptive_max "$adaptive_config_value")" || return $?
    else
      adaptive_max=7
    fi
    if [[ -z "$steps" ]]; then
      steps="$adaptive_max"
    elif [[ "$steps" != "$adaptive_max" ]]; then
      echo "Adaptive NEXTN requires --speculative-num-steps $adaptive_max, the widest candidate in ${adaptive_config_value:-the built-in policy}; got $steps" >&2
      return 2
    fi
  else
    if (( ! fixed_present )); then
      steps=3
      topk=1
      width=4
      fixed_w4=1
    elif [[ "$steps" == 3 && "$topk" == 1 && "$width" == 4 ]]; then
      fixed_w4=1
    fi
  fi

  if [[ -z "$rejection_value" && "$mapped" == 1 && "$adaptive_value" != true && "$fixed_w4" == 1 ]]; then
    rejection_value=true
  fi
  if (( ! map_explicit )) && [[ "$mapped" == 1 ]]; then
    resolved+=(--speculative-token-map "$map_value")
  fi
  if [[ "$rejection_value" == true ]] && (( ! rejection_explicit )); then
    resolved+=(--speculative-use-rejection-sampling)
  fi
  if [[ "$adaptive_value" == true ]] && (( ! adaptive_explicit )); then
    resolved+=(--speculative-adaptive)
  fi
  if [[ -n "$adaptive_config_value" ]] && (( ! config_explicit )); then
    resolved+=(--speculative-adaptive-config "$adaptive_config_value")
  fi
  if [[ -n "$steps" ]] && (( ! steps_explicit )); then
    resolved+=(--speculative-num-steps "$steps")
  fi
  if [[ -n "$topk" ]] && (( ! topk_explicit )); then
    resolved+=(--speculative-eagle-topk "$topk")
  fi
  if [[ -n "$width" ]] && (( ! width_explicit )); then
    resolved+=(--speculative-num-draft-tokens "$width")
  fi
  SERVER_OVERRIDES=("${resolved[@]}")
  pennyroyal_lechonk_check_fixed_width "${SERVER_OVERRIDES[@]}" || return $?
  if [[ "$rejection_value" == true && "$mapped" == 1 && ( "$adaptive_value" == true || "$fixed_w4" != 1 ) ]]; then
    echo 'Mapped rejection sampling requires fixed NEXTN W4 with adaptive NEXTN off; use --speculative-token-map none for full vocabulary or disable rejection sampling.' >&2
    return 2
  fi

  local map_identity="$map_value" bundled_identity="$bundled"
  if [[ "$map_value" != none && "$map_value" != "$bundled" ]] && command -v realpath >/dev/null 2>&1; then
    map_identity="$(realpath -m -- "$map_value" 2>/dev/null)" || map_identity="$map_value"
    bundled_identity="$(realpath -m -- "$bundled" 2>/dev/null)" || bundled_identity="$bundled"
  fi
  if [[ "$map_identity" == "$bundled_identity" ]]; then
    LECHONK_BUNDLED_MAP_SELECTED=1
  fi
  return 0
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
  pennyroyal_lechonk_resolve_spec || return $?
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
  if [[ "${LECHONK_BUNDLED_MAP_SELECTED:-0}" == 1 &&
        ( ! -f "$SCRIPT_DIR/frspec/lechonk-coding-64k.pt" ||
          ! -r "$SCRIPT_DIR/frspec/lechonk-coding-64k.pt" ) ]]; then
    echo "LeChonk bundled speculative token map is missing or unreadable: $SCRIPT_DIR/frspec/lechonk-coding-64k.pt" >&2
    return 1
  fi
}
