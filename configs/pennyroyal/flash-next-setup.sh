# Flash-Next uses the same qualified topology helpers as the mounted image.
[[ "$TP_SIZE" =~ ^[1-9][0-9]*$ ]] || { echo 'TP_SIZE must be a positive integer' >&2; exit 1; }
source "$SCRIPT_DIR/native-setup.sh"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-$PENNY_BUILD_JOBS}"
export FLASHINFER_NINJA_JOBS="${FLASHINFER_NINJA_JOBS:-$PENNY_BUILD_JOBS}" FLASHINFER_NVCC_THREADS="${FLASHINFER_NVCC_THREADS:-1}"
[[ -f "$TARGET_MODEL/config.json" && -f "$TARGET_MODEL/model.safetensors.index.json" ]] || {
  echo "Incomplete target checkpoint: $TARGET_MODEL" >&2; exit 1
}
[[ -f "$TARGET_MODEL/tokenizer.json" ]] || { echo "Target tokenizer missing: $TARGET_MODEL/tokenizer.json" >&2; exit 1; }
[[ -f "$SCRIPT_DIR/frspec/flash-next-64k.pt" ]] || { echo "Bundled FR-Spec map missing" >&2; exit 1; }

source "$SCRIPT_DIR/qfn-execution.sh"
pennyroyal_frspec_tp1_defaults "$TP_SIZE"
source "$SCRIPT_DIR/request-capacity.sh"
source "$SCRIPT_DIR/mtp-policy.sh"
pennyroyal_select_wide_verify "$TP_SIZE" frspec
pennyroyal_frspec_moe_runner "$TP_SIZE" frspec
pennyroyal_frspec_mem_fraction "$TP_SIZE"
pennyroyal_frspec_tested_settings "$TP_SIZE"
source "$SCRIPT_DIR/chat-template.sh"
source "$SCRIPT_DIR/reasoning-effort.sh"

# The NVMe preflight needs the compiler caches already set. The overlay
# replaces TARGET_MODEL before the final command and cache identity are read.
PAGE_SIZE=64
source "$SCRIPT_DIR/ple-backend.sh"
if [[ "$PENNY_PLE_BACKEND" == nvme ]]; then export PLE_MANIFEST_SHA; fi
pennyroyal_frspec_qualified_load "$TP_SIZE" "$PENNY_PLE_BACKEND"
configure_max_total_tokens
TARGET_OVERRIDES='{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}'
