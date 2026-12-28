#!/usr/bin/env python3
"""Penny Royal device checks and native FILE cache identity.

The native recipes call sglang serve directly. Only the standalone helper
accepts the original pre-parsed namespace fields.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

if __package__:
    from . import derive_namespace as namespace
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import derive_namespace as namespace

USAGE = (
    "usage: frspec_launch.py --tp-size N [--base-root DIR --slug SLUG --git-repo DIR"
    " --token-map PATH --model NAME=PATH --field NAME=VALUE ...] -- serve ARGS..."
)
NIXL_STORAGE_DIR_ENV = "SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR"
SINGLE_VALUE_FLAGS = {
    "--tp-size": "tp_size",
    "--base-root": "base_root",
    "--slug": "slug",
    "--git-repo": "git_repo",
    "--token-map": "token_map",
}
APPEND_FLAGS = {"--model": "models", "--field": "fields"}
# The two identities the runtime itself reports for the online-FP8 path; a
# probe that cannot answer falls back to the saved explicit choice, as the
# recipe's own probe did.
KNOWN_PRECISIONS = ("rowwise_fp8", "false")


def parse_args(argv: list[str]) -> tuple[dict[str, Any], list[str]]:
    if "--" not in argv:
        raise SystemExit(f"{USAGE}\nthe server arguments go after '--'")
    at = argv.index("--")
    options: dict[str, Any] = {
        "tp_size": "",
        "base_root": "",
        "slug": "",
        "git_repo": "",
        "token_map": "",
        "models": [],
        "fields": [],
    }
    index = 0
    while index < at:
        flag = argv[index]
        name = SINGLE_VALUE_FLAGS.get(flag) or APPEND_FLAGS.get(flag)
        if name is None:
            raise SystemExit(f"{USAGE}\nunknown option: {flag}")
        if index + 1 == at:
            raise SystemExit(f"{USAGE}\n{flag} needs a value")
        value = argv[index + 1]
        if name in APPEND_FLAGS.values():
            options[name].append(value)
        elif options[name]:
            raise SystemExit(f"{USAGE}\n{flag} given twice")
        else:
            options[name] = value
        index += 2
    if not options["tp_size"].isdigit() or int(options["tp_size"]) < 1:
        raise SystemExit(
            f"TP_SIZE must be a positive integer, got '{options['tp_size']}'"
        )
    if options["base_root"]:
        for flag in ("--slug", "--git-repo", "--token-map"):
            if not options[SINGLE_VALUE_FLAGS[flag]]:
                raise SystemExit(f"{USAGE}\n{flag} is needed to derive the namespace")
        if not target_model(options):
            raise SystemExit(f"{USAGE}\n--model target=PATH is needed to derive it")
    return options, argv[at + 1 :]


def target_model(options: dict[str, Any]) -> str:
    for value in options["models"]:
        label, _, path = value.partition("=")
        if label == "target":
            return path
    return ""


def required_devices(tp_size: int, preprocess: str) -> int:
    """Model ranks, plus a dedicated media device outside the model range."""
    if preprocess.startswith("cuda:"):
        index = preprocess.split(":", 1)[1]
        if index.isdigit() and int(index) >= tp_size:
            return int(index) + 1
    return tp_size


def check_visible_devices(options: dict[str, Any]) -> None:
    """Refuse a short GPU grant here, before the checkpoint is read.

    The same torch view the server gets, so a grant narrowed by
    CUDA_VISIBLE_DEVICES and one narrowed by the container runtime are both
    counted as what this launch can actually use.
    """
    import torch

    from sglang.srt.utils import resolve_mm_preprocess_device

    tp_size = int(options["tp_size"])
    preprocess = os.environ.get("SGLANG_MM_PREPROCESS_DEVICE", "").strip().lower()
    required = required_devices(tp_size, preprocess or "cpu")
    visible = torch.cuda.device_count()
    if visible < required:
        raise SystemExit(
            f"TP_SIZE={tp_size} needs at least {required} visible CUDA device(s),"
            f" but only {visible} is visible (CUDA_VISIBLE_DEVICES="
            f"'{os.environ.get('CUDA_VISIBLE_DEVICES', '')}',"
            f" SGLANG_MM_PREPROCESS_DEVICE={preprocess or 'cpu'}).\n"
            "TP_SIZE does not grant GPU access: name every device the launch needs"
            " in CUDA_VISIBLE_DEVICES (native) or in the device reservation of"
            " docker/pennyroyal/compose.yaml / run.sh --gpu, or lower TP_SIZE."
        )
    # The runtime owns the media-device rules (an index that is not a logical
    # device, a spelling torch rejects, a CUDA choice with no CUDA); say its
    # reason rather than raising through it.
    try:
        resolve_mm_preprocess_device()
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"frspec_launch: {exc}")


def saved_choice_precision() -> str:
    value = os.environ.get("SGLANG_SM120_ONLINE_MXFP8", "")
    return "rowwise_fp8" if value == "true" else "false"


def online_fp8_precision(model_path: str) -> str:
    """The EFFECTIVE precision, from the same eligibility logic the runtime
    applies, so a direct launch and a recipe launch cannot name two caches for
    one representation."""
    try:
        from sglang.kernels.ops.gemm.sm120_online_fp8 import launch_precision
    except ImportError:
        return saved_choice_precision()
    precision = launch_precision(model_path)
    return precision if precision in KNOWN_PRECISIONS else saved_choice_precision()


def nixl_namespace(options: dict[str, Any], *, native: bool = False) -> tuple[str, str]:
    """Derive and prepare the namespace, in-process, as the helper CLI did."""
    # NIXL splits a comma-separated list of roots. This launcher creates a
    # single manifest, so even a comma introduced by a symlink is unsafe.
    base = Path(options["base_root"]).resolve()
    if "," in str(base):
        raise SystemExit(
            "NIXL FILE requires a single resolved directory without commas"
        )

    import torch

    precision = online_fp8_precision(target_model(options))
    fields = [
        *options["fields"],
        f"online_mxfp8={precision}",
        f"torch_version={torch.__version__}",
    ]
    if options["token_map"]:
        digest = namespace._sha256_file(Path(options["token_map"]))
        fields.append(f"draft_token_map_sha256={digest}")
    runtime = namespace.git_identity(options["git_repo"])
    identity = namespace.canonical_identity(
        namespace.parse_fields(fields),
        namespace.parse_models(options["models"]),
        runtime,
    )
    slug = options["slug"]
    if native:
        slug += "_" + runtime["head"][:10]
    name, digest = namespace.namespace_name(slug, identity)
    root = base / name
    namespace.ensure_manifest(root, identity, digest)
    return str(root), precision


def check_native_inputs(args) -> None:
    """Check only constraints specific to the shipped startup paths."""
    if not math.isfinite(args.watchdog_timeout) or args.watchdog_timeout <= 0:
        raise SystemExit("--watchdog-timeout must be finite and positive")
    if args.tp_size != int(os.environ["TP_SIZE"]):
        raise SystemExit(
            "Set TP_SIZE before CUDA setup or pass --tp-size to the launcher"
        )
    if args.speculative_algorithm != "NEXTN":
        raise SystemExit("The native recipes require bundled NEXTN")
    if args.model_config_parser == "mistral":
        if args.tp_size not in (1, 2) or args.page_size != 64:
            raise SystemExit("LeChonk requires TP1 or TP2 with 64-token pages")
        if args.kv_cache_dtype not in ("auto", "fp8_e4m3"):
            raise SystemExit("LeChonk --kv-cache-dtype must be auto or fp8_e4m3")
        if not 0 < args.mem_fraction_static < 1:
            raise SystemExit("--mem-fraction-static must be between zero and one")
        if os.environ["SGLANG_MAMBA_CONV_DTYPE"] not in (
            "float32",
            "float16",
            "bfloat16",
        ):
            raise SystemExit("Invalid SGLANG_MAMBA_CONV_DTYPE")
        if args.max_running_requests < 1 or args.max_mamba_cache_size < 1:
            raise SystemExit("Request and Mamba capacities must be positive")
        if args.chunked_prefill_size <= 0 or args.chunked_prefill_size % args.page_size:
            raise SystemExit("LeChonk prefill chunks must be positive multiples of 64")
        if args.context_length is not None and args.context_length < 1:
            raise SystemExit("--context-length must be positive")
        if args.max_total_tokens is not None:
            cap = args.max_total_tokens
            if cap <= 0 or cap % args.page_size or cap < (args.context_length or 0):
                raise SystemExit(
                    "The token cap must cover the requested context in whole pages"
                )
        # Reject an incomplete checkpoint before the weight loader starts.
        index = Path(args.model_path) / "consolidated.safetensors.index.json"
        try:
            shards = set(json.loads(index.read_text())["weight_map"].values())
        except (OSError, ValueError, KeyError, AttributeError, TypeError) as error:
            raise SystemExit(f"Cannot read the consolidated index: {error}") from error
        if shards != {
            f"consolidated-{i:05d}-of-00004.safetensors" for i in range(1, 5)
        }:
            raise SystemExit(
                "The consolidated index must reference the four released shards"
            )
    check_visible_devices({"tp_size": args.tp_size})


def native_namespace(cfg, repo: Path, lechonk: bool) -> str:
    """Use the resolved launch values, including the bytes of any selected map."""
    base = os.environ.get("NIXL_STORAGE_BASE")
    if not base:
        raise SystemExit("NIXL FILE requires --nixl on and --nixl-storage-base")
    if cfg.speculative_draft_model_path != cfg.model_path:
        raise SystemExit("The native cache requires the bundled NEXTN draft")

    # Both recipes serve NEXTN. The resolver calls the same algorithm EAGLE.
    # Keep the original Flash-Next spelling for mounted/native cache parity.
    fields = {
        "context_length": cfg.context_length or cfg.get_model_config().context_len,
        "tp_size": cfg.tp_size,
        "page_size": cfg.page_size,
        "compute_dtype": cfg.dtype,
        "target_kv_dtype": cfg.kv_cache_dtype,
        "speculative_algorithm": "NEXTN",
        "speculative_num_steps": cfg.speculative_num_steps,
        "speculative_eagle_topk": cfg.speculative_eagle_topk,
        "speculative_num_draft_tokens": cfg.speculative_num_draft_tokens,
        "speculative_adaptive": cfg.speculative_adaptive,
        "speculative_draft_quantization": cfg.speculative_draft_model_quantization
        or "unquant",
        "hicache_io_backend": cfg.hicache_io_backend,
        "hicache_mem_layout": cfg.hicache_mem_layout,
        "mamba_ssm_dtype": cfg.mamba_ssm_dtype,
        "mamba_conv_dtype": os.environ["SGLANG_MAMBA_CONV_DTYPE"],
        "max_mamba_cache_size": cfg.max_mamba_cache_size,
        "max_running_requests": cfg.max_running_requests,
        "mamba_radix_cache_strategy": cfg.mamba_radix_cache_strategy,
        "mamba_track_interval": cfg.mamba_track_interval,
        "chunked_prefill_size": cfg.chunked_prefill_size,
        "image_processor_backend": cfg.image_processor_backend,
        "mm_preprocess_device": os.environ["SGLANG_MM_PREPROCESS_DEVICE"],
        "target_model_overrides": cfg.json_model_override_args,
        "cuda_arch": "12.0",
    }
    if lechonk:
        for key in (
            "speculative_num_steps",
            "speculative_num_draft_tokens",
            "speculative_adaptive",
        ):
            fields.pop(key)
        slug = "lechonk_nano_nextn"
        fields.update(
            target=cfg.quantization,
            draft_kv_dtype=cfg.speculative_draft_kv_cache_dtype or cfg.kv_cache_dtype,
            cache_layout="packed_kv_gdp_index_kv_exp8_v2",
            tokenizer_sha256=namespace._sha256_file(
                Path(cfg.tokenizer_path) / "tekken.json"
            ),
            params_sha256=namespace._sha256_file(Path(cfg.model_path) / "params.json"),
        )
    else:
        slug = "qwen3_8_flash_next_frspec_524k_nextn"
        fields.update(
            chat_template_sha256=namespace._sha256_file(Path(cfg.chat_template)),
            speculative_adaptive_policy_sha256=namespace._sha256_file(
                Path(cfg.speculative_adaptive_config)
            ),
            gdn_mtp_cache_mode=cfg.gdn_mtp_cache_mode,
            gdn_fp16_accum_mma=(
                "on"
                if os.environ.get("FLASHINFER_GDN_FP16_ACCUM_MMA") == "1"
                else "off"
            ),
            linear_attn_decode_backend=cfg.linear_attn_decode_backend,
            linear_attn_prefill_backend=cfg.linear_attn_prefill_backend,
            ple_offload_embedding=bool(cfg.ple_offload_embedding),
            qsa_compressed_hicache=True,
        )
        if os.environ.get("PENNY_PLE_BACKEND") == "nvme":
            fields.update(
                ple_backend="nvme",
                ple_manifest_sha256=os.environ["PLE_MANIFEST_SHA"],
                ple_reader_version="0.2.0+pennyroyal2",
            )

    def field(key, value):
        return f"{key}={str(value).lower() if isinstance(value, bool) else value}"

    options = {
        "base_root": base,
        "git_repo": str(repo),
        "slug": slug,
        "token_map": cfg.speculative_token_map,
        "models": [f"target={cfg.model_path}"],
        "fields": [field(k, v) for k, v in fields.items()],
    }
    root, precision = nixl_namespace(options, native=True)
    if not lechonk:
        print(f"Online FP8 precision: {precision}")
    return root


def prepare_native(cfg, repo: str) -> None:
    """Run once in the native HTTP process before workers inherit the disk root."""
    lechonk = cfg.model_config_parser == "mistral"
    label = "LeChonk Nano" if lechonk else "Flash-Next FR-Spec"
    os.environ.pop(NIXL_STORAGE_DIR_ENV, None)
    root = "off"
    if cfg.hicache_storage_backend == "nixl":
        root = native_namespace(cfg, Path(repo), lechonk)
        os.environ[NIXL_STORAGE_DIR_ENV] = root
    env = os.environ
    cache_bytes = (
        env.get("SGL_MM_RS_CACHE_BYTES", env.get("SGLANG_MM_RS_CACHE_BYTES")) or "0"
    )
    grafana = (
        "configured"
        if env.get("PENNY_GRAFANA_LIVE_URL")
        and env.get("PENNY_GRAFANA_LIVE_TOKEN_FILE")
        else "off"
    )
    print(
        f"Penny Royal {label} | Served name: {cfg.served_model_name} | http://{cfg.host}:{cfg.port} | TP {cfg.tp_size}\n"
        f"  Model: {cfg.model_path} | {cfg.quantization} | {cfg.moe_runner_backend} | "
        f"Context: {cfg.context_length or cfg.get_model_config().context_len} | Mamba: {cfg.mamba_ssm_dtype}\n"
        f"  Requests: {cfg.max_running_requests} | Mamba slots: {cfg.max_mamba_cache_size} | "
        f"KV cap: {cfg.max_total_tokens or 'automatic'} | KV: {cfg.kv_cache_dtype}\n"
        f"  Prefill chunk: {cfg.chunked_prefill_size} | Static memory fraction: {cfg.mem_fraction_static} | "
        f"NEXTN: {cfg.speculative_num_steps} steps, {cfg.speculative_num_draft_tokens} tokens | "
        f"FR-Spec: {cfg.speculative_token_map or 'off'}\n"
        f"  Host tier: {cfg.hicache_size:g} GB | Extra Mamba share within host budget: {env.get('SGLANG_HICACHE_MAMBA_EXTRA_GB', '0')} GB | "
        f"Storage backend: {cfg.hicache_storage_backend or 'none'} | NIXL FILE: {root}\n"
        f"  Media: {env['SGLANG_MM_PREPROCESS_DEVICE']} | Rust image cache: {cache_bytes} bytes | "
        f"Processor cache: {cfg.mm_preprocess_cache_dir or 'per-worker'}, {cfg.mm_preprocess_cache_size_mb or 0} MiB\n"
        f"  Grafana Live: {grafana} | Auto NUMA binding: {env.get('SGLANG_AUTO_NUMA_BIND', 'on')} | "
        f"Torch pinned allocation: {env.get('SGLANG_HICACHE_TORCH_PINNED_ALLOC', 'off')}",
        flush=True,
    )
    if cfg.hicache_storage_backend == "nixl":
        print(
            f"  NIXL quota input: {env.get('SGLANG_HICACHE_NIXL_MAX_CACHE_GB') or '0'} GiB (config takes priority)"
        )
    if not lechonk:
        print(
            f"  Reasoning effort: {(cfg.default_chat_template_kwargs or {}).get('reasoning_effort', 'default')} | "
            f"PLE: {env.get('PENNY_PLE_BACKEND', 'ram')} | "
            f"QSA stall diagnostics: {env.get('SGLANG_QSA_STALL_DIAGNOSTICS', 'off')}",
            flush=True,
        )


def main(argv: list[str]) -> int:
    options, server_args = parse_args(argv)
    check_visible_devices(options)
    if options["base_root"]:
        root, precision = nixl_namespace(options)
        # Set here, once: the worker ranks this launch spawns inherit the
        # already selected path instead of each deriving one.
        os.environ[NIXL_STORAGE_DIR_ENV] = root
        print(f"Online FP8 precision: {precision}")
        print(f"NIXL FILE namespace: {root}", flush=True)
    sys.argv = ["sglang", *server_args]
    from sglang.cli.main import main as cli_main

    cli_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
