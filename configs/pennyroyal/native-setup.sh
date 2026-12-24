# Sourced before sglang serve. Torch, FlashInfer and CUDA read these on import.
REPO_ROOT="${REPO_ROOT:-$(cd -- "$SCRIPT_DIR/../.." && pwd)}"
# PYTHON can select an external virtualenv. Keep the symlink's directory:
# resolving it would select the system installation instead of that venv.
if [[ -z "${SGLANG_EXE:-}" ]]; then
  PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
  [[ -x "$PYTHON" ]] || { echo "Required executable missing: $PYTHON" >&2; exit 1; }
  SGLANG_EXE="$(dirname -- "$PYTHON")/sglang"
else
  PYTHON="${PYTHON:-$(dirname -- "$SGLANG_EXE")/python}"
fi
source "$SCRIPT_DIR/startup-summary.sh"
pennyroyal_version_banner
: "${TARGET_MODEL:?Set TARGET_MODEL or use --model-path}"
: "${CACHE_BASE:?Set CACHE_BASE or use --cache-base}"
[[ -x "$SGLANG_EXE" ]] || { echo "Required executable missing: $SGLANG_EXE" >&2; exit 1; }
[[ -d "$TARGET_MODEL" ]] || { echo "Checkpoint directory missing: $TARGET_MODEL" >&2; exit 1; }

# The requested rank count and media device determine CUDA visibility and the
# allocator before Torch starts. Never widen an explicit device grant.
source "$SCRIPT_DIR/tp-devices.sh"
case "$SGLANG_MM_PREPROCESS_DEVICE" in
  cpu) IMAGE_PROCESSOR_BACKEND=pil ;;
  cuda:*) IMAGE_PROCESSOR_BACKEND=torchvision ;;
  *) echo "Choose --mm-preprocess-device cpu or cuda:N" >&2; exit 1 ;;
esac
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  required="$(pennyroyal_required_devices "$TP_SIZE" "$SGLANG_MM_PREPROCESS_DEVICE")"
  CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((required - 1)))"
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES SGLANG_MM_PREPROCESS_DEVICE TP_SIZE
# TP2's CUDA IPC graph registration needs non-expandable segments.
: "${PYTORCH_CUDA_ALLOC_CONF:=${PENNYROYAL_LAUNCH_CUDA_ALLOC_CONF:-}}"
if (( TP_SIZE > 1 )); then
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
else
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
fi

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDACXX="${CUDACXX:-$CUDA_HOME/bin/nvcc}"
export CC="${CC:-/usr/bin/gcc-15}" CXX="${CXX:-/usr/bin/g++-15}"
export CUDAHOSTCXX="${CUDAHOSTCXX:-$CXX}" LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PENNY_BUILD_JOBS="${PENNY_BUILD_JOBS:-4}"
export MAX_JOBS="${MAX_JOBS:-$PENNY_BUILD_JOBS}" CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$PENNY_BUILD_JOBS}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-$PENNY_BUILD_JOBS}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMPY_MADVISE_HUGEPAGE="${NUMPY_MADVISE_HUGEPAGE:-0}" TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export HF_HOME="$CACHE_BASE/huggingface" XDG_CACHE_HOME="$CACHE_BASE"
export TORCH_HOME="$CACHE_BASE/torch" TORCHINDUCTOR_CACHE_DIR="$CACHE_BASE/torchinductor"
export TRITON_CACHE_DIR="$CACHE_BASE/triton" CUDA_CACHE_PATH="$CACHE_BASE/cuda"
export FLASHINFER_WORKSPACE_BASE="$CACHE_BASE/flashinfer"
export SGLANG_CACHE_DIR="$CACHE_BASE/sglang" SGLANG_JIT_CACHE_DIR="$CACHE_BASE/sglang/jit"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-$CACHE_BASE/tilelang}"
mkdir -p -- "$CACHE_BASE"/{huggingface,torch,torchinductor,triton,cuda,flashinfer,sglang/jit} "$TILELANG_CACHE_DIR"
export SGLANG_FORWARD_UNKNOWN_TOOLS="${SGLANG_FORWARD_UNKNOWN_TOOLS:-true}"
export SGLANG_MAMBA_CONV_DTYPE="${SGLANG_MAMBA_CONV_DTYPE:-bfloat16}"
export SGLANG_NUMA_BIND_V2=false SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1

# Use this checkout even if the entry point belongs to a shared interpreter.
export PENNYROYAL_NATIVE_ROOT="$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/python:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${PENNY_HICACHE_SIZE_GB:-}" && ! "$PENNY_HICACHE_SIZE_GB" =~ ^[1-9][0-9]*$ ]]; then
  echo "PENNY_HICACHE_SIZE_GB must be a positive integer number of GB" >&2
  exit 1
fi
source "$SCRIPT_DIR/mm-preprocess-cache.sh"
# The path check uses Unicode line separators, including in a minimal service environment.
LC_ALL=C.UTF-8 pennyroyal_mm_preprocess_cache_args

# The mounted image owns its namespace. Native startup derives one only for
# an enabled disk tier, using the actual parsed server arguments.
unset SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR
HICACHE_STORAGE_ARGS=()
case "$NIXL" in
  off) unset NIXL_STORAGE_BASE ;;
  on)
    : "${NIXL_STORAGE_BASE:?Set NIXL_STORAGE_BASE or use --nixl-storage-base}"
    export NIXL_STORAGE_BASE
    NIXL_CONFIG="${NIXL_CONFIG:-$SCRIPT_DIR/nixl-posix-frspec.toml}"
    [[ -f "$NIXL_CONFIG" && -r "$NIXL_CONFIG" ]] || {
      echo "NIXL config missing or not a readable regular file: $NIXL_CONFIG" >&2
      exit 1
    }
    HICACHE_STORAGE_ARGS=(
      --hicache-storage-backend nixl
      --hicache-storage-prefetch-policy timeout
      --hicache-storage-backend-extra-config "@$NIXL_CONFIG"
    ) ;;
  *) echo 'NIXL must be on or off' >&2; exit 1 ;;
esac
