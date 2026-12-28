#!/usr/bin/env bash
# Compatibility for the shipped recipe switches. Keep the mounted caller strict.
# Native-only switches are forwarded to sglang serve for validation.

pennyroyal_flash_next_help() {
  cat <<'HELP'
Usage: serve-flash-next-frspec.sh [--option VALUE | --option=VALUE] ...
       Container: next [same options]

Give each setting once. Switches override existing environment inputs, then
the recipe supplies its defaults. Use ./ for a path starting with a dash.
The mounted startup file supplies its own saved settings before switches.

Checkpoint and placement
  --model-path DIR             Flash-Next checkpoint (TARGET_MODEL, required)
  --cache-base DIR             compiler caches (CACHE_BASE, required natively)
  --served-model-name NAME     API model name (SERVED_MODEL_NAME, pennyroyal)
  --tp-size N, --tp N          model ranks (TP_SIZE, 1). Does not grant devices.
  --auto-numa-bind on|off      automatic CPU binding (SGLANG_AUTO_NUMA_BIND, on)
  --ple-backend ram|nvme       PLE placement (PENNY_PLE_BACKEND, ram)
  --ple-nvme-model DIR         prepared snapshot for nvme (PENNY_PLE_NVME_MODEL)

Capacity and storage
  --max-running-requests N     MAX_RUNNING_REQUESTS (7 at TP1, otherwise 4)
  --max-mamba-cache-size N     MAX_MAMBA_CACHE_SIZE (36 at TP1, otherwise 24)
  --max-total-tokens N         optional KV ceiling, positive multiple of 64
                               within the signed 64-bit integer range
                               (MAX_TOTAL_TOKENS). Omit and leave the variable
                               unset or empty for automatic sizing.
  --hicache-size GB            whole decimal GB (PENNY_HICACHE_SIZE_GB, 32)
  --hicache-mamba-extra-gb GB  shift part of that budget to Mamba, e.g. 6.77
                               (SGLANG_HICACHE_MAMBA_EXTRA_GB, 0)
  --hicache-torch-pinned-alloc on|off
                               SGLANG_HICACHE_TORCH_PINNED_ALLOC (off)
  --nixl on|off                disk tier (NIXL, on). Off keeps host HiCache.
  --nixl-storage-base DIR      disk root (NIXL_STORAGE_BASE, required when on)
  --nixl-config PATH           readable file (NIXL_CONFIG, bundled
                               nixl-posix-frspec.toml)
  --nixl-max-cache-gb GiB      soft GiB quota (SGLANG_HICACHE_NIXL_MAX_CACHE_GB,
                               0 = unlimited, a quota in the TOML takes priority)

Generation and media
  --reasoning-effort LEVEL     PENNY_REASONING_EFFORT (medium). Choose none,
                               minimal, low, medium, high, xhigh or max.
  --mtp-policy POLICY          PENNY_MTP_POLICY (fixed-w4 at TP1, tiered
                               otherwise). Also accepts adaptive.
  --online-fp8 auto|on|off     default auto (SGLANG_SM120_ONLINE_MXFP8)
  --forward-unknown-tools on|off
                               Python tool parser (SGLANG_FORWARD_UNKNOWN_TOOLS,
                               default on). Does not change the Rust parser.
  --moe-runner-backend NAME    PENNY_MOE_RUNNER_BACKEND. Defaults by TP
                               1: flashinfer_sm12x_nvfp4_penny (TP1 only)
                               2: flashinfer_sm12x_nvfp4
                               3+: flashinfer_cutlass
  --mm-preprocess-device DEV   SGLANG_MM_PREPROCESS_DEVICE (cpu or cuda:N,
                               default cpu)
  --rust-mm-cache-size-mb N    Rust worker cache in MiB (SGL_MM_RS_CACHE_BYTES,
                               converted to bytes, 0 = off, default off)
  --mm-preprocess-cache-size-mb N
                               Python processor budget in MiB (default off,
                               PENNY_MM_PREPROCESS_CACHE_SIZE_MB)
  --mm-preprocess-cache-dir DIR
                               shared Python cache, absolute path, requires
                               positive budget (PENNY_MM_PREPROCESS_CACHE_DIR)

Monitoring
  --qsa-stall-diagnostics on|off   SGLANG_QSA_STALL_DIAGNOSTICS (off)
  --grafana-live-url URL           ws(s)://HOST/api/live/push/CHANNEL
                                   (PENNY_GRAFANA_LIVE_URL, default off)
  --grafana-live-token-file PATH   absolute path to a readable regular file
                                   (PENNY_GRAFANA_LIVE_TOKEN_FILE)
                                   Give both settings. Never pass the token.
  --suppress-metrics-access-log    native only, silence successful metrics polls
  -h, --help                   show this help without loading a model or CUDA

Flash-Next keeps 524288 context, 4096-token prefill chunks, FP8 E4M3 KV,
and a static memory fraction of 0.94 at TP2 or 0.97 otherwise.

Example:
  configs/pennyroyal/serve-flash-next-frspec.sh \
    --model-path /models/Flash-Next \
    --cache-base /cache \
    --nixl off
HELP
}

pennyroyal_flash_next_options() {
  pennyroyal_launch_options mounted "$@"
}

pennyroyal_launch_options() {
  local caller="$1" name value
  shift
  SERVER_OVERRIDES=()
  local -A seen=()
  while (( $# )); do
    case "$1" in
      -h|--help)
        if [[ "$caller" == lechonk ]]; then pennyroyal_lechonk_help; else pennyroyal_flash_next_help; fi
        exit 0 ;;
      --speculative-adaptive)
        [[ "$caller" == lechonk ]] || { echo "Unknown option: $1" >&2; return 2; }
        if [[ -n "${seen[$1]+set}" ]]; then
          echo "$1 was given more than once" >&2; return 2
        fi
        seen[$1]=1
        SERVER_OVERRIDES+=("$1")
        export SPECULATIVE_ADAPTIVE=true
        shift
        continue ;;
      --speculative-adaptive=*)
        [[ "$caller" == lechonk ]] || { echo "Unknown option: $1" >&2; return 2; }
        [[ -z "${seen[--speculative-adaptive]+set}" ]] || {
          echo '--speculative-adaptive was given more than once' >&2; return 2
        }
        seen[--speculative-adaptive]=1
        value="${1#*=}"
        case "${value,,}" in
          1|true|yes|y|on)
            SERVER_OVERRIDES+=("--speculative-adaptive")
            export SPECULATIVE_ADAPTIVE=true
            ;;
          0|false|no|n|off)
            export SPECULATIVE_ADAPTIVE=false
            ;;
          *)
            echo '--speculative-adaptive accepts true or false' >&2
            return 2
            ;;
        esac
        shift
        continue ;;
      --suppress-metrics-access-log)
        [[ "$caller" != mounted ]] || { echo "Unknown option: $1" >&2; return 2; }
        SERVER_OVERRIDES+=("$1")
        shift
        continue ;;
      --speculative-use-rejection-sampling)
        [[ "$caller" == lechonk ]] || { echo "Unknown option: $1" >&2; return 2; }
        [[ -z "${seen[--speculative-use-rejection-sampling]+set}" ]] || {
          echo "$1 was given more than once" >&2; return 2
        }
        seen[--speculative-use-rejection-sampling]=1
        SERVER_OVERRIDES+=("$1")
        export SPECULATIVE_USE_REJECTION_SAMPLING=true
        shift
        continue ;;
      --speculative-use-rejection-sampling=*)
        [[ "$caller" == lechonk ]] || { echo "Unknown option: $1" >&2; return 2; }
        [[ -z "${seen[--speculative-use-rejection-sampling]+set}" ]] || {
          echo '--speculative-use-rejection-sampling was given more than once' >&2; return 2
        }
        seen[--speculative-use-rejection-sampling]=1
        value="${1#*=}"
        case "${value,,}" in
          1|true|yes|y|on)
            SERVER_OVERRIDES+=("--speculative-use-rejection-sampling")
            export SPECULATIVE_USE_REJECTION_SAMPLING=true
            ;;
          0|false|no|n|off)
            export SPECULATIVE_USE_REJECTION_SAMPLING=false
            ;;
          *)
            echo '--speculative-use-rejection-sampling accepts true or false' >&2
            return 2
            ;;
        esac
        shift
        continue ;;
      --*=*) name="${1%%=*}"; value="${1#*=}"; shift ;;
      --*)
        name="$1"; value="${2-}"; shift
        if (( $# )); then shift; fi ;;
      *) echo 'Unexpected positional argument. See --help.' >&2; return 2 ;;
    esac
    # Never echo a value here: a mistyped Grafana option can contain a secret.
    if [[ ! "$name" =~ ^--[a-z0-9-]+$ ]]; then
      echo 'Invalid option name. See --help.' >&2; return 2
    fi
    if [[ "$name" == --tp ]]; then name=--tp-size; fi
    if [[ -n "${seen[$name]+set}" ]]; then
      echo "$name was given more than once" >&2; return 2
    fi
    seen[$name]=1
    if [[ ! "$value" =~ [^[:space:]] || "$value" == -* || "$value" == *[$'\r\n']* ]]; then
      echo "Unknown option or invalid value for $name. Give a nonempty value that does not start with '-'. See --help." >&2
      return 2
    fi
    if [[ "$caller" == lechonk ]]; then
      case "$name" in
        --dsa-indexer) DSA_INDEXER="$value"; continue ;;
        --moe-prefill-backend) MOE_PREFILL_BACKEND="$value"; continue ;;
        --mtp-policy|--online-fp8|--ple-*|--reasoning-effort|--qsa-stall-diagnostics)
          echo "$name is a Flash-Next option" >&2; return 2 ;;
        --moe-runner-backend) SERVER_OVERRIDES+=("$name" "$value"); continue ;;
        --speculative-adaptive-config|--speculative-num-steps|--speculative-eagle-topk|--speculative-num-draft-tokens)
          SERVER_OVERRIDES+=("$name" "$value"); continue ;;
      esac
    fi
    case "$name" in
      --model-path) TARGET_MODEL="$value" ;;
      --cache-base) CACHE_BASE="$value" ;;
      --served-model-name) SERVED_MODEL_NAME="$value" ;;
      --tp-size) TP_SIZE="$value" ;;
      --max-running-requests) MAX_RUNNING_REQUESTS="$value" ;;
      --max-mamba-cache-size) MAX_MAMBA_CACHE_SIZE="$value" ;;
      --max-total-tokens) MAX_TOTAL_TOKENS="$value" ;;
      --reasoning-effort) PENNY_REASONING_EFFORT="$value" ;;
      --mtp-policy) PENNY_MTP_POLICY="$value" ;;
      --moe-runner-backend) PENNY_MOE_RUNNER_BACKEND="$value" ;;
      --ple-backend) PENNY_PLE_BACKEND="$value" ;;
      --ple-nvme-model) PENNY_PLE_NVME_MODEL="$value" ;;
      --hicache-size)
        # Native reads the compatibility input, while the editable mounted
        # startup stores its saved budget directly in HICACHE_SIZE_GB.
        PENNY_HICACHE_SIZE_GB="$value"
        HICACHE_SIZE_GB="$value" ;;
      --hicache-mamba-extra-gb|--nixl-max-cache-gb)
        [[ "$value" =~ ^[0-9]+([.][0-9]+)?$ ]] || {
          echo "$name needs a nonnegative decimal value" >&2; return 2
        }
        if [[ "$name" == --hicache-mamba-extra-gb ]]; then
          export SGLANG_HICACHE_MAMBA_EXTRA_GB="$value"
        else
          export SGLANG_HICACHE_NIXL_MAX_CACHE_GB="$value"
        fi ;;
      --nixl) NIXL="$value" ;;
      --nixl-storage-base) NIXL_STORAGE_BASE="$value" ;;
      --nixl-config) NIXL_CONFIG="$value" ;;
      --mm-preprocess-device)
        [[ "$value" =~ ^(cpu|cuda:(0|[1-9][0-9]*))$ ]] || {
          echo "$name needs cpu or cuda:N" >&2; return 2
        }
        export SGLANG_MM_PREPROCESS_DEVICE="$value" ;;
      --mm-preprocess-cache-dir) PENNY_MM_PREPROCESS_CACHE_DIR="$value" ;;
      --mm-preprocess-cache-size-mb) PENNY_MM_PREPROCESS_CACHE_SIZE_MB="$value" ;;
      --rust-mm-cache-size-mb)
        # Bash arithmetic uses signed 64-bit integers. Check before converting.
        if [[ ! "$value" =~ ^[0-9]{1,13}$ ]] || (( 10#$value > 9223372036854775807 / 1048576 )); then
          echo "$name needs a nonnegative whole MiB budget" >&2; return 2
        fi
        export SGL_MM_RS_CACHE_BYTES=$((10#$value * 1048576)) ;;
      --online-fp8)
        case "$value" in
          auto) export SGLANG_SM120_ONLINE_MXFP8="" ;;
          on) export SGLANG_SM120_ONLINE_MXFP8=true ;;
          off) export SGLANG_SM120_ONLINE_MXFP8=false ;;
          *) echo "$name needs auto, on or off" >&2; return 2 ;;
        esac ;;
      --auto-numa-bind|--hicache-torch-pinned-alloc|--qsa-stall-diagnostics|--forward-unknown-tools)
        case "$value" in
          on|true|1) value=true ;;
          off|false|0) value=false ;;
          *) echo "$name needs on or off" >&2; return 2 ;;
        esac
        case "$name" in
          --auto-numa-bind) export SGLANG_AUTO_NUMA_BIND="$value" ;;
          --forward-unknown-tools) export SGLANG_FORWARD_UNKNOWN_TOOLS="$value" ;;
          --hicache-torch-pinned-alloc) export SGLANG_HICACHE_TORCH_PINNED_ALLOC="$value" ;;
          --qsa-stall-diagnostics) export SGLANG_QSA_STALL_DIAGNOSTICS="$value" ;;
        esac ;;
      --grafana-live-url) export PENNY_GRAFANA_LIVE_URL="$value" ;;
      --grafana-live-token-file) export PENNY_GRAFANA_LIVE_TOKEN_FILE="$value" ;;
      --port|--host|--context-length|--chunked-prefill-size|--mem-fraction-static|--kv-cache-dtype|--speculative-token-map|--scheduler-launch-cores|--prefill-decode-interval|--watchdog-timeout)
        [[ "$caller" != mounted ]] || { echo "Unknown option: $name. See --help." >&2; return 2; }
        SERVER_OVERRIDES+=("$name" "$value") ;;
      *) echo "Unknown option: $name. See --help." >&2; return 2 ;;
    esac
  done

  if [[ "$caller" != lechonk && -n "${seen[--moe-runner-backend]+set}" ]]; then
    case "$PENNY_MOE_RUNNER_BACKEND" in
      flashinfer_cutlass|flashinfer_sm12x_nvfp4_penny) ;;
      flashinfer_sm12x_nvfp4)
        [[ "${TP_SIZE:-1}" == 1 || "${TP_SIZE:-1}" == 2 ]] || {
          echo '--moe-runner-backend flashinfer_sm12x_nvfp4 requires TP1 or TP2' >&2; return 2
        } ;;
      *) echo 'Unsupported --moe-runner-backend. See --help.' >&2; return 2 ;;
    esac
  fi
  if [[ -n "${seen[--grafana-live-url]+set}${seen[--grafana-live-token-file]+set}" ]]; then
    local url='^wss?://([a-zA-Z0-9_][a-zA-Z0-9._-]*|\[[0-9a-fA-F:.]+\])(:[1-9][0-9]{0,4})?(/[a-zA-Z0-9._~%+-]+)*/api/live/push/[a-zA-Z0-9_-]+$'
    if [[ ! "${PENNY_GRAFANA_LIVE_URL:-}" =~ $url ]] ||
       [[ -n "${BASH_REMATCH[2]:-}" && "${BASH_REMATCH[2]#:}" -gt 65535 ]]; then
      echo '--grafana-live-url needs a ws(s)://host/api/live/push/channel URL without credentials, query or fragment' >&2
      return 2
    fi
    # Check metadata only. The publisher owns opening and parsing the secret.
    local token_file="${PENNY_GRAFANA_LIVE_TOKEN_FILE:-}"
    [[ "$token_file" == /* && -f "$token_file" && -r "$token_file" ]] || {
      echo '--grafana-live-token-file needs an absolute path to a readable regular file' >&2
      return 2
    }
  fi
}
