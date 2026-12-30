"""Run the native LeChonk recipe up to the real CLI boundary on CPU.

Record every argument and inherited profile setting without starting a server.
The registered launch tests exercise the SGLang parser and native preflight
on this same recipe. This script also runs with just the standard library.
"""

import json
import os
import re
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "pennyroyal"
RECIPE = CONFIGS / "serve-lechonk.sh"
QFN_HELPER = CONFIGS / "qfn-execution.sh"
ENVIRON = ROOT / "python" / "sglang" / "srt" / "environ.py"
VERSION = (CONFIGS / "pennyroyal.version").read_text().strip()

# The released consolidated layout this baseline is measured on: four shards, and
# the index has to name exactly these. The checks that break the index speak for
# the real release files.
LECHONK_SHARDS = tuple(
    f"consolidated-{index:05d}-of-00004.safetensors" for index in range(1, 5)
)
CHECKPOINT_NAME = "lechonk checkpoint (baseline)"
# The QFN profile's own export surface, read from the helper rather than a copy of
# its list, so a name added there has to be answered here.
QFN_EXPORTS = tuple(
    sorted(set(re.findall(r"export ([A-Z0-9_]+)", QFN_HELPER.read_text())))
)
CACHE_DIRS = (
    ("HF_HOME", "huggingface"),
    ("TORCH_HOME", "torch"),
    ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"),
    ("TRITON_CACHE_DIR", "triton"),
    ("CUDA_CACHE_PATH", "cuda"),
    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
    ("SGLANG_CACHE_DIR", "sglang"),
    ("SGLANG_JIT_CACHE_DIR", "sglang/jit"),
)
REPORTED_ENV = tuple(
    sorted(
        set(QFN_EXPORTS)
        | {
            "SGLANG_MAMBA_CONV_DTYPE",
            "CUDA_VISIBLE_DEVICES",
            "TORCH_CUDA_ARCH_LIST",
            "PENNYROYAL_NATIVE_ROOT",
            "NIXL_STORAGE_BASE",
            "TP_SIZE",
            "SGLANG_MM_PREPROCESS_DEVICE",
            "SGLANG_HICACHE_MAMBA_EXTRA_GB",
        }
        | {"MAX_JOBS"}
        | {name for name, _ in CACHE_DIRS}
    )
)


def default_argv(checkpoint: str) -> list[str]:
    """The qualified beta request. Graph sizes, context and pool capacity are automatic."""
    return [
        "serve",
        "--model-path",
        checkpoint,
        "--tokenizer-path",
        checkpoint,
        "--served-model-name",
        "pennyroyal",
        "--host",
        "0.0.0.0",
        "--port",
        "8001",
        "--enable-metrics",
        "--device",
        "cuda",
        "--tp-size",
        "1",
        "--scheduler-launch-cores",
        "8",
        "--model-config-parser",
        "mistral",
        "--load-format",
        "mistral",
        "--json-model-override-args",
        '{"pennyroyal_fp8_lm_head":true,"pennyroyal_dsa_indexer":"b12x","pennyroyal_moe_prefill":"mxfp8"}',
        "--dtype",
        "bfloat16",
        "--quantization",
        "mistral5_mxfp4",
        "--enable-fp32-lm-head",
        "--moe-runner-backend",
        "triton",
        "--attention-backend",
        "flashinfer",
        "--image-processor-backend",
        "pil",
        "--page-size",
        "64",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--speculative-algorithm",
        "NEXTN",
        "--speculative-draft-kv-cache-dtype",
        "fp8_e4m3",
        "--mamba-ssm-dtype",
        "float32",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--mamba-track-interval",
        "256",
        "--max-running-requests",
        "8",
        "--max-mamba-cache-size",
        "40",
        "--mem-fraction-static",
        "0.95",
        "--chunked-prefill-size",
        "5888",
        "--prefill-decode-interval",
        "16",
        "--enable-hierarchical-cache",
        "--hicache-size",
        "48",
        "--hicache-host-memory-mode",
        "cache",
        "--hicache-write-policy",
        "write_through",
        "--hicache-io-backend",
        "kernel",
        "--hicache-mem-layout",
        "page_first",
        "--reasoning-parser",
        "mistral",
        "--tool-call-parser",
        "mistral",
        "--default-chat-template-kwargs",
        '{"reasoning_effort":"xhigh"}',
        "--watchdog-timeout",
        "1800",
        "--speculative-token-map",
        str(CONFIGS / "frspec" / "lechonk-coding-64k.pt"),
        "--speculative-use-rejection-sampling",
        "--speculative-num-steps",
        "3",
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        "4",
    ]


class LechonkRecipeLaunchTest(unittest.TestCase):
    def _fixture(self, temp: Path, name: str = CHECKPOINT_NAME) -> Path:
        """One Mistral-format release directory, path with a space included."""
        model = temp / name
        model.mkdir(exist_ok=True)
        (model / "params.json").write_text('{"max_position_embeddings": 8192}')
        (model / "tekken.json").write_text('{"version": 1}')
        self._write_index(model)
        # A side-car file the index does not name is not part of this launch.
        (model / "consolidated.00.00.pt").write_text("side-car")
        return model

    def _write_index(
        self, model: Path, weight_map: dict | None = None, text: str | None = None
    ) -> None:
        mapping = (
            {
                f"layers.{index}.w": LECHONK_SHARDS[index % len(LECHONK_SHARDS)]
                for index in range(12)
            }
            if weight_map is None
            else weight_map
        )
        index_path = model / "consolidated.safetensors.index.json"
        index_path.write_text(
            text
            if text is not None
            else json.dumps({"metadata": {"total_size": 4}, "weight_map": mapping})
        )
        for shard in {v for v in mapping.values() if isinstance(v, str)}:
            # A tiny safetensors header lets the real FILE identity reader hash
            # all four shards without loading a checkpoint.
            header = b'{"w":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
            (model / shard).write_bytes(
                len(header).to_bytes(8, "little") + header + b"\0\0"
            )

    def _launch(
        self,
        temp: Path,
        presets: dict[str, str] = {},
        unset: tuple[str, ...] = (),
        model: Path | None = None,
        args: tuple[str, ...] = (),
        cwd: Path | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, str], list[str], list[str]]:
        """Intercept exec. Any separate Python probe fails and is recorded."""
        bin_dir = temp / "bin"
        bin_dir.mkdir(exist_ok=True)
        capture = temp / "capture"
        capture.unlink(missing_ok=True)
        (bin_dir / "python").write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"CAP={shlex.quote(str(capture))}\n"
            'printf "python\\0%s\\0" "$*" >> "$CAP"\n'
            "exit 7\n"
        )
        (bin_dir / "sglang").write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"CAP={shlex.quote(str(capture))}\n"
            "for name in " + " ".join(REPORTED_ENV) + "; do\n"
            '  printf "env\\0%s\\0%s\\0" "$name" "${!name-__absent__}" >> "$CAP"\n'
            "done\n"
            'for argument in "$@"; do\n'
            '  printf "argv\\0%s\\0" "$argument" >> "$CAP"\n'
            "done\n"
        )
        for tool in ("python", "sglang"):
            (bin_dir / tool).chmod(0o755)
        checkpoint = model if model is not None else self._fixture(temp)
        cache = temp / "cache root"
        cache.mkdir(exist_ok=True)
        (temp / "home").mkdir(exist_ok=True)
        environment = {
            "PATH": os.pathsep.join((str(bin_dir), "/usr/bin", "/bin")),
            "HOME": str(temp / "home"),
            "REPO_ROOT": str(ROOT),
            "PYTHON": str(bin_dir / "python"),
            "SGLANG_EXE": str(bin_dir / "sglang"),
            "TARGET_MODEL": str(checkpoint),
            "CACHE_BASE": str(cache),
            **presets,
        }
        for name in unset:
            environment.pop(name, None)
        run = subprocess.run(
            ["bash", str(RECIPE), *args],
            env=environment,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        served: dict[str, str] = {}
        argv: list[str] = []
        probes: list[str] = []
        if capture.exists():
            recorded = capture.read_bytes().split(b"\0")
            index = 0
            while index + 1 < len(recorded):
                kind = recorded[index].decode()
                if kind == "env":
                    served[recorded[index + 1].decode()] = recorded[index + 2].decode()
                    index += 3
                    continue
                value = recorded[index + 1].decode()
                (probes if kind == "python" else argv).append(value)
                index += 2
        return run, served, argv, probes

    @staticmethod
    def _flag(argv: list[str], flag: str) -> str:
        assert flag in argv, argv
        # Native server overrides follow the editable defaults.
        last = max(i for i, arg in enumerate(argv) if arg == flag)
        return argv[last + 1]

    def _refused(
        self,
        temp: Path,
        label: str,
        presets: dict[str, str] = {},
        unset: tuple[str, ...] = (),
        model: Path | None = None,
        args: tuple[str, ...] = (),
    ) -> str:
        run, _, argv, _ = self._launch(temp, presets, unset, model, args)
        self.assertNotEqual(run.returncode, 0, label)
        self.assertEqual(argv, [], f"{label} reached the CLI anyway")
        self.assertTrue(run.stderr.strip(), run.stdout)
        return run.stderr

    def test_the_recipe_is_executable_and_uses_the_native_cli(self):
        self.assertTrue(RECIPE.is_file(), f"launch recipe missing: {RECIPE}")
        self.assertTrue(os.access(RECIPE, os.X_OK), "the recipe lost its exec bit")
        syntax = subprocess.run(
            ["bash", "-n", str(RECIPE)], capture_output=True, text=True
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)
        self.assertIn('exec "$SGLANG_EXE" serve', RECIPE.read_text())

    def test_a_default_boot_requests_native_vision_and_nextn(self):
        with tempfile.TemporaryDirectory() as raw:
            run, served, argv, probes = self._launch(Path(raw))
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(probes, [], "the launch ran an extra interpreter step")
            checkpoint = self._flag(argv, "--model-path")
            self.assertEqual(Path(checkpoint).name, CHECKPOINT_NAME)
            self.assertEqual(
                argv,
                default_argv(checkpoint),
                "\n".join(shlex.quote(argument) for argument in argv),
            )
            self.assertNotIn("--max-total-tokens", argv)
            self.assertNotIn("--context-length", argv)
            self.assertEqual(served["SGLANG_PENNY_EARLY_DRAFT_SHARE"], "1")
            self.assertEqual(served["PENNYROYAL_NATIVE_ROOT"], str(ROOT))
            self.assertEqual(served["SGLANG_HICACHE_MAMBA_EXTRA_GB"], "2.34")
            self.assertEqual(self._flag(argv, "--tokenizer-path"), checkpoint)
            self.assertNotIn("--language-model-only", argv, argv)
            self.assertNotIn("--trust-remote-code", argv, argv)
            self.assertEqual(served["SGLANG_MAMBA_CONV_DTYPE"], "bfloat16")
            self.assertEqual(served["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(served["TORCH_CUDA_ARCH_LIST"], "12.0+PTX")
            # The conv-state name is spelled as this source declares it, and the
            # release identity is printed before any preflight step can fail.
            self.assertIn("SGLANG_MAMBA_CONV_DTYPE", ENVIRON.read_text())
            self.assertRegex(
                run.stdout, rf"Penny Royal (?:DEV|{re.escape(VERSION)}) \|"
            )
            # The side-car the index does not name did not reach the launch.
            self.assertNotIn("consolidated.00.00.pt", run.stdout)

    def test_flash_next_exports_are_cleared_before_native_runtime_selection(self):
        # A startup file or service unit carried over from the Flash-Next launch
        # exports its whole qualified stack, and the fallback spellings of the
        # server choice too. Nano selects Rust TreeCore and mapped draft
        # sharing itself. Only the generic launcher settings pass through.
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            presets = {name: "1" for name in QFN_EXPORTS}
            presets |= {
                "SGLANG_RUST_SERVER": "0",
                "SGLANG_RUST_BUILD_MODE": "auto",
                "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
                "SGLANG_EXPERIMENTAL_CPP_RADIX_TREE": "1",
                "SGLANG_MOE_BULK_LOAD": "1",
                "CUDA_VISIBLE_DEVICES": "3",
                "MAX_JOBS": "9",
            }
            run, served, argv, _ = self._launch(temp, presets)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue(argv, "the launch never reached the CLI")
            for name in QFN_EXPORTS:
                if name == "SGLANG_PENNY_EARLY_DRAFT_SHARE":
                    self.assertEqual(served[name], "1")
                elif name == "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND":
                    self.assertEqual(served[name], "rust")
                else:
                    self.assertEqual(served[name], "__absent__", name)
            self.assertEqual(served["CUDA_VISIBLE_DEVICES"], "3")
            self.assertEqual(served["MAX_JOBS"], "9")

    def test_full_vocabulary_and_rejection_opt_outs(self):
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            run, served, argv, _ = self._launch(
                temp,
                {"SGLANG_PENNY_EARLY_DRAFT_SHARE": "1"},
                args=("--speculative-token-map", "none"),
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue(argv, "the launch never reached the CLI")
            option_names = {arg.split("=", 1)[0] for arg in argv}
            self.assertNotIn("--speculative-token-map", option_names)
            self.assertNotIn("--speculative-use-rejection-sampling", option_names)
            self.assertEqual(served["SGLANG_PENNY_EARLY_DRAFT_SHARE"], "__absent__")

            run, served, argv, _ = self._launch(
                temp, args=("--speculative-use-rejection-sampling=false",)
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(
                self._flag(argv, "--speculative-token-map"),
                str(CONFIGS / "frspec" / "lechonk-coding-64k.pt"),
            )
            option_names = {arg.split("=", 1)[0] for arg in argv}
            self.assertNotIn("--speculative-use-rejection-sampling", option_names)
            self.assertEqual(served["SGLANG_PENNY_EARLY_DRAFT_SHARE"], "1")

    def test_the_durable_caches_all_live_under_the_one_cache_root(self):
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            run, served, argv, _ = self._launch(temp)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue(argv, "the launch never reached the CLI")
            cache_base = temp / "cache root"
            for name, suffix in CACHE_DIRS:
                self.assertEqual(served[name], str(cache_base / suffix), name)
                self.assertTrue((cache_base / suffix).is_dir(), suffix)

    def test_an_operator_may_move_the_limits_without_editing_the_recipe(self):
        with tempfile.TemporaryDirectory() as raw:
            run, served, argv, _ = self._launch(
                Path(raw),
                {
                    "CONTEXT_LENGTH": "32768",
                    "MAX_TOTAL_TOKENS": "65536",
                    "MAX_RUNNING_REQUESTS": "4",
                    "PREFILL_CHUNK_SIZE": "4096",
                    "WATCHDOG_TIMEOUT": "3600",
                    "SERVED_MODEL_NAME": "lechonk test",
                    "SGLANG_MAMBA_CONV_DTYPE": "float16",
                },
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            for flag, value in (
                ("--context-length", "32768"),
                ("--max-total-tokens", "65536"),
                ("--max-running-requests", "4"),
                ("--chunked-prefill-size", "4096"),
                ("--watchdog-timeout", "3600"),
                ("--served-model-name", "lechonk test"),
                ("--mamba-ssm-dtype", "float32"),
            ):
                self.assertEqual(self._flag(argv, flag), value, flag)
            self.assertEqual(served["SGLANG_MAMBA_CONV_DTYPE"], "float16")
            # The baseline itself does not move with them.
            for flag, value in (
                ("--tp-size", "1"),
                ("--page-size", "64"),
                ("--model-config-parser", "mistral"),
                ("--load-format", "mistral"),
                ("--reasoning-parser", "mistral"),
                ("--tool-call-parser", "mistral"),
                ("--moe-runner-backend", "triton"),
                ("--attention-backend", "flashinfer"),
                ("--kv-cache-dtype", "fp8_e4m3"),
                ("--dtype", "bfloat16"),
            ):
                self.assertEqual(self._flag(argv, flag), value, flag)

    def test_the_operator_controls_are_long_options_and_the_command_line_wins(self):
        # Every control the environment can name is a long option too, in the
        # spelling sglang serve uses, and the command line is the later answer for
        # the setting it names. What is exported here is the carry-over a service
        # unit would have, down to the fraction and the cache format the other
        # launch paths select for themselves.
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            model = self._fixture(temp, "second checkpoint (nvme)")
            cache_base = temp / "cache root (tiered)"
            run, _, argv, probes = self._launch(
                temp,
                {
                    "TARGET_MODEL": str(temp / "an exported checkpoint (beta)"),
                    "CACHE_BASE": str(temp / "cache from the environment"),
                    "CONTEXT_LENGTH": "4096",
                    "MAX_RUNNING_REQUESTS": "8",
                    "MAX_TOTAL_TOKENS": "131072",
                    "PREFILL_CHUNK_SIZE": "1024",
                    "SERVED_MODEL_NAME": "from the environment",
                    "PENNY_MEM_FRACTION_STATIC": "0.97",
                    "MEM_FRACTION_STATIC": "0.97",
                    "KV_CACHE_DTYPE": "fp8_e5m2",
                },
                model=model,
                args=(
                    "--model-path",
                    str(model),
                    f"--cache-base={cache_base}",
                    "--served-model-name=lechonk test",
                    "--context-length",
                    "32768",
                    "--max-running-requests=4",
                    "--max-total-tokens",
                    "65536",
                    "--chunked-prefill-size=4096",
                    "--mem-fraction-static",
                    "0.9",
                    "--kv-cache-dtype",
                    "auto",
                ),
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(probes, [], "the launch ran an extra interpreter step")
            for option, expected in (
                ("--model-path", str(model)),
                ("--tokenizer-path", str(model)),
                ("--served-model-name", "lechonk test"),
                ("--context-length", "32768"),
                ("--max-running-requests", "4"),
                ("--max-total-tokens", "65536"),
                ("--chunked-prefill-size", "4096"),
                ("--mem-fraction-static", "0.9"),
                ("--kv-cache-dtype", "auto"),
                ("--speculative-draft-kv-cache-dtype", "fp8_e4m3"),
            ):
                self.assertEqual(self._flag(argv, option), expected)
            self.assertNotIn("--cache-base", argv)
            self.assertTrue((cache_base / "sglang/jit").is_dir())

    def test_the_model_and_the_cache_root_can_be_named_without_exporting_them(self):
        # The two settings that were only ever environment variables, with the
        # quoting and the trailing separators of the path handled the same way the
        # exported spelling always was.
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            model = self._fixture(temp, "lechonk checkpoint (nvme)")
            cache_base = temp / "cache root (tiered)"
            run, served, argv, _ = self._launch(
                temp,
                {},
                unset=("TARGET_MODEL", "CACHE_BASE"),
                model=model,
                args=(
                    "--model-path",
                    f"{model}///",
                    "--cache-base",
                    str(cache_base),
                ),
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(self._flag(argv, "--model-path"), str(model))
            self.assertEqual(self._flag(argv, "--tokenizer-path"), str(model))
            for name, suffix in CACHE_DIRS:
                self.assertEqual(served[name], f"{cache_base}/{suffix}", name)
                self.assertTrue((cache_base / suffix).is_dir(), suffix)

    def test_a_memory_fraction_stays_a_fraction_and_the_cache_formats_stay_two(self):
        # An opted-in fraction is the fraction and nothing else: it never becomes a
        # token ceiling, so the pool is still the runtime's to size. The fraction
        # the other launch paths export is not a choice this launch can inherit --
        # the option is the only way to name it, and it has no environment spelling.
        with tempfile.TemporaryDirectory() as raw:
            run, _, argv, _ = self._launch(
                Path(raw), args=("--mem-fraction-static=0.94",)
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(self._flag(argv, "--mem-fraction-static"), "0.94")
            self.assertNotIn("--max-total-tokens", argv)
        for exported in ("PENNY_MEM_FRACTION_STATIC", "MEM_FRACTION_STATIC"):
            with self.subTest(setting=exported):
                with tempfile.TemporaryDirectory() as raw:
                    run, _, argv, _ = self._launch(Path(raw), {exported: "0.94"})
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(self._flag(argv, "--mem-fraction-static"), "0.95")
        # The two cache formats this bring-up is measured on, weights unchanged.
        for kv_dtype in ("auto", "fp8_e4m3"):
            with self.subTest(kv_cache_dtype=kv_dtype):
                with tempfile.TemporaryDirectory() as raw:
                    run, _, argv, _ = self._launch(
                        Path(raw), args=("--kv-cache-dtype", kv_dtype)
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(self._flag(argv, "--kv-cache-dtype"), kv_dtype)

    def test_help_names_every_option_without_a_model_or_a_cache(self):
        # An operator's first call has to answer "what can I set?" before any of it
        # is set, so usage needs no checkpoint, no cache root and no server.
        for spelling in ("--help", "-h"):
            with self.subTest(option=spelling):
                with tempfile.TemporaryDirectory() as raw:
                    run, _, argv, _ = self._launch(
                        Path(raw),
                        unset=("TARGET_MODEL", "CACHE_BASE"),
                        args=(spelling,),
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(argv, [], f"{spelling} started a server")
                    for option in (
                        "--model-path",
                        "--cache-base",
                        "--served-model-name",
                        "--context-length",
                        "--max-running-requests",
                        "--max-total-tokens",
                        "--chunked-prefill-size",
                        "--mem-fraction-static",
                        "--kv-cache-dtype",
                        "--max-mamba-cache-size",
                        "--hicache-size",
                        "--nixl",
                        "--dsa-indexer",
                        "--moe-prefill-backend",
                        "--speculative-token-map",
                        "fp8_e4m3",
                    ):
                        self.assertIn(option, run.stdout, run.stdout)

    def test_a_command_line_this_recipe_cannot_honor_is_refused_before_the_cli(self):
        for label, args, phrase in (
            ("a typo", ("--contxt-length", "4096"), "Unknown option"),
            ("more than two ranks", ("--tp-size=3",), "TP_SIZE=1 or 2"),
            ("positional", ("serve",), "Unexpected positional"),
            ("missing value", ("--context-length",), "invalid value"),
            ("Flash-Next option", ("--mtp-policy", "tiered"), "Flash-Next option"),
            ("invalid indexer", ("--dsa-indexer", "unknown"), "--dsa-indexer"),
            (
                "invalid prefill",
                ("--moe-prefill-backend", "unknown"),
                "--moe-prefill-backend",
            ),
            (
                "the same option twice",
                ("--context-length", "4096", "--context-length", "8192"),
                "more than once",
            ),
        ):
            with self.subTest(refusal=label):
                with tempfile.TemporaryDirectory() as raw:
                    stderr = self._refused(Path(raw), label, args=args)
                self.assertIn(phrase, stderr)
        # The checkpoint path is refused for the glob characters the loader cannot
        # escape, whichever line it was named on.
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            stderr = self._refused(
                temp,
                "glob magic",
                model=self._fixture(temp, "lechonk checkpoint [baseline]"),
                args=("--model-path", str(temp / "lechonk checkpoint [baseline]")),
            )
            self.assertIn("TARGET_MODEL", stderr)
            self.assertIn("glob", stderr)
        # An explicit empty value names nothing, and a value that starts with a
        # dash is the next option: both are refused for every option, in both
        # spellings, even where a valid export sits behind them -- which is what
        # an operator who writes --model-path= next to a real TARGET_MODEL means,
        # and why --served-model-name=--help and --cache-base=-x/never are too.
        for option in (
            "--model-path",
            "--cache-base",
            "--served-model-name",
            "--context-length",
            "--max-running-requests",
            "--max-total-tokens",
            "--chunked-prefill-size",
            "--mem-fraction-static",
            "--kv-cache-dtype",
        ):
            for label, args in (
                ("empty", (f"{option}=",)),
                ("blank", (option, "")),
                ("a following option", (f"{option}=--help",)),
                ("a dash-leading value", (option, "-x/nested")),
            ):
                with self.subTest(option=option, value=label):
                    with tempfile.TemporaryDirectory() as raw:
                        stderr = self._refused(
                            Path(raw),
                            option,
                            {
                                "CONTEXT_LENGTH": "16384",
                                "MAX_TOTAL_TOKENS": "32768",
                                "MEM_FRACTION_STATIC": "0.94",
                                "KV_CACHE_DTYPE": "fp8_e4m3",
                            },
                            args=args,
                        )
                    self.assertIn("invalid value", stderr)

    def test_a_relative_path_named_on_the_command_line_is_used_as_it_says(self):
        # A value that starts with a dot is a value: the loader gets the spelling
        # it was handed, with no realpath and no rename, from this line as from
        # the export.
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            run, _, argv, _ = self._launch(
                temp,
                cwd=temp,
                args=(
                    "--model-path",
                    f"./{CHECKPOINT_NAME}",
                    "--cache-base",
                    "./cache root",
                ),
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(self._flag(argv, "--model-path"), f"./{CHECKPOINT_NAME}")
            self.assertEqual(
                self._flag(argv, "--tokenizer-path"), f"./{CHECKPOINT_NAME}"
            )

    def test_an_explicit_kv_cap_is_an_opt_in_ceiling_and_a_blank_one_is_auto(self):
        # An explicit context length alone must never set the KV ceiling.
        for label, presets, cap in (
            ("unset", {}, ""),
            ("blank", {"MAX_TOTAL_TOKENS": ""}, ""),
            ("1,048,576 tokens of context, no cap", {"CONTEXT_LENGTH": "1048576"}, ""),
            ("explicit nondefault", {"MAX_TOTAL_TOKENS": "1048576"}, "1048576"),
        ):
            with self.subTest(cap=label):
                with tempfile.TemporaryDirectory() as raw:
                    run, _, argv, _ = self._launch(Path(raw), presets)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    if cap:
                        self.assertEqual(self._flag(argv, "--max-total-tokens"), cap)
                    else:
                        self.assertNotIn("--max-total-tokens", argv)
                    if "CONTEXT_LENGTH" in presets:
                        self.assertEqual(
                            self._flag(argv, "--context-length"),
                            presets["CONTEXT_LENGTH"],
                        )
                    else:
                        self.assertNotIn("--context-length", argv)

    def test_beta_backend_choices_remain_independent(self):
        with tempfile.TemporaryDirectory() as raw:
            for indexer in ("auto", "b12x"):
                for prefill in ("triton", "mxfp8"):
                    with self.subTest(indexer=indexer, prefill=prefill):
                        run, _, argv, _ = self._launch(
                            Path(raw),
                            args=(
                                "--dsa-indexer",
                                indexer,
                                "--moe-prefill-backend",
                                prefill,
                            ),
                        )
                        self.assertEqual(run.returncode, 0, run.stderr)
                        expected = {"pennyroyal_fp8_lm_head": True}
                        if indexer == "b12x":
                            expected["pennyroyal_dsa_indexer"] = "b12x"
                        if prefill == "mxfp8":
                            expected["pennyroyal_moe_prefill"] = "mxfp8"
                        self.assertEqual(
                            json.loads(self._flag(argv, "--json-model-override-args")),
                            expected,
                        )

    def test_a_missing_native_asset_is_refused_before_the_cli(self):
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            model = self._fixture(temp)
            for asset in (
                "params.json",
                "tekken.json",
                "consolidated.safetensors.index.json",
                LECHONK_SHARDS[1],
            ):
                with self.subTest(asset=asset):
                    victim = model / asset
                    saved = victim.read_text()
                    victim.unlink()
                    stderr = self._refused(temp, asset, model=model)
                    victim.write_text(saved)
                    self.assertIn(Path(asset).name, stderr)

    def test_a_conflicting_tokenizer_is_refused_before_the_cli(self):
        # The runtime treats a directory holding both files as a non-bare
        # checkpoint and loads the converted tokenizer.json, whose ids do not line
        # up with tekken's; the boot would run on shifted tokens silently.
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            model = self._fixture(temp)
            (model / "tokenizer.json").write_text('{"added_tokens": []}')
            stderr = self._refused(temp, "tokenizer.json", model=model)
            self.assertIn("tokenizer.json", stderr)
            self.assertIn("tekken.json", stderr)

    def test_a_checkpoint_path_the_loader_cannot_glob_is_refused(self):
        # The mistral load format globs the checkpoint path unescaped, so the glob
        # characters find no weights at all. Only the path the loader globs is
        # refused: a space and parentheses are fine, and every other check here runs
        # on a path that carries one.
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            for name in (
                "lechonk checkpoint [baseline]",
                "lechonk checkpoint *baseline",
                "lechonk checkpoint ?baseline",
            ):
                with self.subTest(path=name):
                    stderr = self._refused(
                        temp,
                        name,
                        model=self._fixture(temp, name),
                    )
                    self.assertIn("TARGET_MODEL", stderr)
                    self.assertIn("glob", stderr)

    def test_the_checkpoint_root_keeps_its_own_spelling_without_a_trailing_slash(
        self,
    ):
        # The loader joins the index's shard names onto the path it is handed, and a
        # doubled separator there loses every weight even with the full release on
        # disk, so the launch carries the plain spelling of the directory it was
        # given. Nothing is resolved: the symlink below stays a symlink, the name
        # stays the name, and the root stays the root.
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            model = self._fixture(temp)
            linked = temp / "heretic mount (nvme)"
            linked.symlink_to(model, target_is_directory=True)
            for suffix in ("", "/", "//", "///", "////"):
                with self.subTest(suffix=suffix):
                    run, _, argv, _ = self._launch(
                        temp, {"TARGET_MODEL": str(linked) + suffix}, model=linked
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                    for flag in ("--model-path", "--tokenizer-path"):
                        self.assertEqual(self._flag(argv, flag), str(linked), flag)
            # The one path whose only separator has to survive: the refusal names
            # the root, not an empty string it trimmed past it.
            stderr = self._refused(
                temp, "the root", {"TARGET_MODEL": "/"}, model=linked
            )
            self.assertIn("under /", stderr)

    def test_a_literal_cache_root_holding_glob_characters_is_not_a_problem(self):
        # The cache root is quoted into mkdir and into the cache environment, and the
        # weight loader never sees it, so a directory named like the operator's host
        # calls it is a choice, not an error.
        for cache_name in (
            "cache [nvme]",
            "cache root (tiered)",
            "cache root * 1",
            "cache root // nested",
        ):
            with self.subTest(cache=cache_name):
                with tempfile.TemporaryDirectory() as raw:
                    temp = Path(raw)
                    cache_base = temp / cache_name
                    run, served, argv, _ = self._launch(
                        temp, {"CACHE_BASE": str(cache_base)}
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertTrue(argv, "the launch never reached the CLI")
                    for name, suffix in CACHE_DIRS:
                        self.assertEqual(served[name], f"{cache_base}/{suffix}", name)
                        self.assertTrue((cache_base / suffix).is_dir(), suffix)

    def test_a_bad_path_or_missing_setting_is_refused_before_the_cli(self):
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            model = self._fixture(temp)
            for label, presets, missing in (
                (
                    "a checkpoint that is not there",
                    {"TARGET_MODEL": str(temp / "no such checkpoint")},
                    (),
                ),
                ("no checkpoint named at all", {}, ("TARGET_MODEL",)),
                ("no cache root named at all", {}, ("CACHE_BASE",)),
                (
                    "no interpreter",
                    {"PYTHON": str(temp / "gone-python")},
                    ("SGLANG_EXE",),
                ),
                ("no CLI", {"SGLANG_EXE": str(temp / "gone-sglang")}, ()),
            ):
                with self.subTest(refusal=label):
                    self._refused(temp, label, presets, missing, model=model)

    def test_model_ranks_select_the_cache_tree_and_per_rank_budget(self):
        for tp_size in ("3", "eight"):
            with self.subTest(tp_size=tp_size):
                with tempfile.TemporaryDirectory() as raw:
                    self._refused(Path(raw), f"TP_SIZE={tp_size}", {"TP_SIZE": tp_size})

        for presets, args, ranks, budget in (
            ({"TP_SIZE": "1"}, (), "1", "48"),
            ({"TP_SIZE": "2"}, (), "2", "32"),
            ({"TP_SIZE": "1"}, ("--tp-size=2",), "2", "32"),
            ({"TP_SIZE": "2"}, ("--tp", "1"), "1", "48"),
            ({"PENNY_HICACHE_SIZE_GB": "24"}, ("--tp", "2"), "2", "24"),
            (
                {"TP_SIZE": "2", "PENNY_HICACHE_SIZE_GB": "24"},
                ("--hicache-size", "40"),
                "2",
                "40",
            ),
        ):
            with self.subTest(presets=presets, args=args):
                with tempfile.TemporaryDirectory() as raw:
                    run, served, argv, _ = self._launch(Path(raw), presets, args=args)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(self._flag(argv, "--tp-size"), ranks)
                self.assertEqual(served["TP_SIZE"], ranks)
                self.assertEqual(self._flag(argv, "--hicache-size"), budget)
                self.assertEqual(
                    served["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"], "rust"
                )
                self.assertEqual(
                    served["CUDA_VISIBLE_DEVICES"], "0,1" if ranks == "2" else "0"
                )


if __name__ == "__main__":
    unittest.main()
