"""CPU-only checks for the opt-in LeChonk native launch recipe.

configs/pennyroyal/serve-lechonk.sh boots one Mistral-format text checkpoint on
one GPU through the ordinary SGLang CLI and the prebuilt embedded Rust server.
These checks pin the launch line the recipe hands the CLI, the two Rust-server
exports it must carry, every Flash-Next (QFN) profile export it must not carry
even when the calling environment preaches them, and the refusals that must
happen before the CLI is reached at all.

Every check runs the real recipe in a throwaway workspace against a stand-in
install: a `sglang` that records the environment it was exec'd with and the argv
it was handed, and a `python` that answers only the consolidated-index probe, so
an extra interpreter step anywhere else in the launch is a failure. The recipe is
run both with a bare environment and with real argv, because the operator's
controls are long options as well as settings, and an argument the recipe does
not understand has to be refused rather than dropped. The environment is built
rather than inherited, so nothing a developer's shell exports can decide what a
check sees, and every success-path fixture path carries a space to prove the
quoting.
"""

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "pennyroyal"
RECIPE = CONFIGS / "serve-lechonk.sh"
QFN_HELPER = CONFIGS / "qfn-execution.sh"
SERVER_ARGS = ROOT / "python" / "sglang" / "srt" / "server_args.py"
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
PINNED_RUST = {"SGLANG_RUST_SERVER": "1", "SGLANG_RUST_BUILD_MODE": "never"}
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
        | {"SGLANG_MAMBA_CONV_DTYPE", "CUDA_VISIBLE_DEVICES", "TORCH_CUDA_ARCH_LIST"}
        | {"MAX_JOBS"}
        | {name for name, _ in CACHE_DIRS}
    )
)


def expected_argv(
    checkpoint: str,
    cap: str = "",
    context: str = "8192",
    served: str = "pennyroyal",
    requests: str = "2",
    chunk: str = "2048",
    kv_dtype: str = "auto",
    fraction: str = "",
) -> list[str]:
    """The one launch line this recipe is allowed to produce, in order.

    The KV pool carries no preset, so ``--max-total-tokens`` appears only when a
    check exports a cap: unset or blank MAX_TOTAL_TOKENS leaves the flag off the
    line entirely and the runtime sizes the pool from the memory it has. The
    memory fraction is the same kind of opt-in, and an opted-in fraction is only
    ever the fraction.
    """
    return [
        "serve",
        "--model-path",
        checkpoint,
        "--tokenizer-path",
        checkpoint,
        "--model-config-parser",
        "mistral",
        "--load-format",
        "mistral",
        "--json-model-override-args",
        '{"language_model_only":true}',
        "--served-model-name",
        served,
        "--host",
        "0.0.0.0",
        "--port",
        "8001",
        "--enable-metrics",
        "--tp-size",
        "1",
        "--dtype",
        "bfloat16",
        "--enable-fp32-lm-head",
        "--quantization",
        "mistral5_mxfp4",
        "--moe-runner-backend",
        "triton",
        "--attention-backend",
        "flashinfer",
        "--page-size",
        "64",
        "--kv-cache-dtype",
        kv_dtype,
        "--mamba-ssm-dtype",
        "float32",
        "--reasoning-parser",
        "mistral",
        "--tool-call-parser",
        "mistral",
        "--context-length",
        context,
        "--max-running-requests",
        requests,
        *(["--max-total-tokens", cap] if cap else []),
        *(["--mem-fraction-static", fraction] if fraction else []),
        "--chunked-prefill-size",
        chunk,
        "--disable-radix-cache",
        "--disable-overlap-schedule",
        "--disable-prefill-cuda-graph",
        "--disable-decode-cuda-graph",
        "--watchdog-timeout",
        "1800",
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
            (model / shard).write_text("weight bytes")

    def _launch(
        self,
        temp: Path,
        presets: dict[str, str] = {},
        unset: tuple[str, ...] = (),
        model: Path | None = None,
        args: tuple[str, ...] = (),
        cwd: Path | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, str], list[str], list[str]]:
        """Run the recipe in one workspace, and report what the server was given.

        The interpreter answers the index probe by handing the script to the
        interpreter running this check, and refuses every other call; the CLI
        records the environment it was exec'd with and each argument it got, and
        tells an unset name from an empty one. An empty argv therefore means the
        launch was refused before the CLI.
        """
        bin_dir = temp / "bin"
        bin_dir.mkdir(exist_ok=True)
        capture = temp / "capture"
        capture.unlink(missing_ok=True)
        (bin_dir / "python").write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"CAP={shlex.quote(str(capture))}\n"
            'if [[ "${1:-}" == "-" ]]; then exec '
            f'{shlex.quote(sys.executable)} "$@"; fi\n'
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
        return argv[argv.index(flag) + 1]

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

    def test_the_recipe_is_an_executable_bash_recipe_and_stands_alone(self):
        self.assertTrue(RECIPE.is_file(), f"launch recipe missing: {RECIPE}")
        self.assertTrue(os.access(RECIPE, os.X_OK), "the recipe lost its exec bit")
        syntax = subprocess.run(
            ["bash", "-n", str(RECIPE)], capture_output=True, text=True
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)
        # It may read the shared release identity, and nothing else: no QFN
        # execution helper, no width selector, no FR-Spec launcher, no disk tier.
        text = RECIPE.read_text()
        self.assertEqual(
            re.findall(r'source "([^"]+)"', text), ["$SCRIPT_DIR/startup-summary.sh"]
        )
        self.assertIn("pennyroyal_version_banner", text)
        for foreign in (
            "frspec_launch.py",
            "NIXL_STORAGE_BASE",
            "--hicache",
            "--speculative",
            "--enable-strict-thinking",
            "PENNY_MTP",
        ):
            self.assertNotIn(foreign, text, foreign)
        # The QFN opt-outs are exactly the helper's export surface, listed rather
        # than sourced, so a new selection there has to be answered here.
        cleared = re.search(r"qfn_profile_exports=\(([^)]*)\)", text, re.S)
        self.assertIsNotNone(cleared, "the recipe lost its QFN clear list")
        self.assertEqual(sorted(set(cleared.group(1).split())), list(QFN_EXPORTS))

    def test_a_default_boot_hands_the_cli_the_text_only_launch_line(self):
        with tempfile.TemporaryDirectory() as raw:
            run, served, argv, probes = self._launch(Path(raw))
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(probes, [], "the launch ran an extra interpreter step")
            checkpoint = self._flag(argv, "--model-path")
            self.assertEqual(Path(checkpoint).name, CHECKPOINT_NAME)
            self.assertEqual(
                argv,
                expected_argv(checkpoint),
                "\n".join(shlex.quote(argument) for argument in argv),
            )
            # No KV pool preset: the sizing the runtime profiles from the free
            # memory is in charge, and the report says so rather than a number
            # this launch never passed.
            self.assertNotIn("--max-total-tokens", argv, argv)
            self.assertIn("total tokens auto", run.stdout, run.stdout)
            # One selected model, local, text-only, one device.
            self.assertEqual(self._flag(argv, "--tokenizer-path"), checkpoint)
            self.assertNotIn("--language-model-only", argv, argv)
            self.assertNotIn("--trust-remote-code", argv, argv)
            self.assertEqual(served["SGLANG_MAMBA_CONV_DTYPE"], "bfloat16")
            self.assertEqual(served["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(served["TORCH_CUDA_ARCH_LIST"], "12.0+PTX")
            # The conv-state name is spelled as this source declares it, and the
            # release identity is printed before any preflight step can fail.
            self.assertIn("SGLANG_MAMBA_CONV_DTYPE", ENVIRON.read_text())
            self.assertIn(f"Penny Royal {VERSION} |", run.stdout)
            # The side-car the index does not name did not reach the launch.
            self.assertNotIn("consolidated.00.00.pt", run.stdout)

    def test_a_preached_qfn_environment_stays_out_and_the_rust_choice_stays_pinned(
        self,
    ):
        # A startup file or service unit carried over from the Flash-Next launch
        # exports its whole qualified stack, and the fallback spellings of the
        # server choice too: none of them may reach the process that serves, while
        # the generic launcher names still have to pass through untouched.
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
                if name in PINNED_RUST:
                    self.assertEqual(served[name], PINNED_RUST[name], name)
                else:
                    self.assertEqual(served[name], "__absent__", name)
            self.assertEqual(served["CUDA_VISIBLE_DEVICES"], "3")
            self.assertEqual(served["MAX_JOBS"], "9")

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
            run, _, argv, _ = self._launch(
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
            self.assertIn("mamba conv float16", run.stdout)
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
                ("--kv-cache-dtype", "auto"),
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
                    "fp8_e4m3",
                ),
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(probes, [], "the launch ran an extra interpreter step")
            self.assertEqual(
                argv,
                expected_argv(
                    str(model),
                    cap="65536",
                    context="32768",
                    served="lechonk test",
                    requests="4",
                    chunk="4096",
                    kv_dtype="fp8_e4m3",
                    fraction="0.9",
                ),
                "\n".join(shlex.quote(argument) for argument in argv),
            )
            # One value per option, and the option this recipe keeps for itself
            # never reaches the CLI at all.
            for option in (
                "--model-path",
                "--served-model-name",
                "--context-length",
                "--max-running-requests",
                "--max-total-tokens",
                "--chunked-prefill-size",
                "--mem-fraction-static",
                "--kv-cache-dtype",
            ):
                self.assertEqual(argv.count(option), 1, option)
            self.assertNotIn("--cache-base", argv, argv)
            # The tokenizer is the checkpoint, from whichever source named it.
            self.assertEqual(self._flag(argv, "--tokenizer-path"), str(model))
            # The report says what this boot asked for, in the same words.
            for phrase in (
                "KV dtype fp8_e4m3",
                "context 32768",
                "total tokens 65536",
                "memory fraction 0.9",
                "requests 4",
                "chunked prefill 4096",
                "served as lechonk test",
            ):
                self.assertIn(phrase, run.stdout, run.stdout)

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
            self.assertIn(f"{model} (4 shards)", run.stdout, run.stdout)
            self.assertIn(str(cache_base), run.stdout, run.stdout)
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
            self.assertEqual(
                argv,
                expected_argv(self._flag(argv, "--model-path"), fraction="0.94"),
            )
            self.assertNotIn("--max-total-tokens", argv, argv)
            self.assertIn("memory fraction 0.94", run.stdout, run.stdout)
            self.assertIn("total tokens auto", run.stdout, run.stdout)
        for exported in ("PENNY_MEM_FRACTION_STATIC", "MEM_FRACTION_STATIC"):
            with self.subTest(setting=exported):
                with tempfile.TemporaryDirectory() as raw:
                    run, _, argv, _ = self._launch(Path(raw), {exported: "0.94"})
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertNotIn("--mem-fraction-static", argv, argv)
                    self.assertIn("memory fraction auto", run.stdout, run.stdout)
        # The two cache formats this bring-up is measured on, weights unchanged.
        for kv_dtype in ("auto", "fp8_e4m3"):
            with self.subTest(kv_cache_dtype=kv_dtype):
                with tempfile.TemporaryDirectory() as raw:
                    run, _, argv, _ = self._launch(
                        Path(raw), args=("--kv-cache-dtype", kv_dtype)
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(
                        argv,
                        expected_argv(
                            self._flag(argv, "--model-path"), kv_dtype=kv_dtype
                        ),
                    )
                    self.assertIn(f"KV dtype {kv_dtype}", run.stdout, run.stdout)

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
                        "fp8_e4m3",
                    ):
                        self.assertIn(option, run.stdout, run.stdout)

    def test_a_command_line_this_recipe_cannot_honor_is_refused_before_the_cli(self):
        # An argument that is not understood is an error, not a hint: nothing is
        # forwarded to the server unfiltered, a value that cannot be honored is
        # refused by the same guard that has always refused it from the
        # environment, and a value that names nothing at all is refused rather
        # than quietly replaced by the export behind it.
        for label, args, phrase in (
            ("a typo", ("--contxt-length", "4096"), "not an option"),
            ("a flag of the server alone", ("--tp-size=2",), "not an option"),
            ("an argument that is not an option", ("serve",), "Unexpected argument"),
            ("nothing after the option", ("--context-length",), "needs a value"),
            (
                "an option where a value belongs",
                ("--context-length", "--max-running-requests", "4"),
                "needs a value",
            ),
            (
                "the same option twice",
                ("--context-length", "4096", "--context-length", "8192"),
                "more than once",
            ),
            ("a count, not a number", ("--context-length", "abc"), "CONTEXT_LENGTH"),
            (
                "requests below one",
                ("--max-running-requests", "0"),
                "MAX_RUNNING_REQUESTS",
            ),
            (
                "a ceiling off the page grid",
                ("--max-total-tokens", "16032"),
                "page size",
            ),
            (
                "a ceiling that cannot hold a request",
                ("--context-length", "32768", "--max-total-tokens", "16384"),
                "CONTEXT_LENGTH",
            ),
            (
                "a chunk off the page grid",
                ("--chunked-prefill-size", "2049"),
                "PREFILL_CHUNK_SIZE",
            ),
            (
                "a percent rather than a fraction",
                ("--mem-fraction-static", "94"),
                "0.N",
            ),
            ("the whole card", ("--mem-fraction-static", "1"), "0.N"),
            (
                "a format nobody measured here",
                ("--kv-cache-dtype", "fp8_e5m2"),
                "auto or fp8_e4m3",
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
                    self.assertIn("needs a value", stderr)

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
        # Every spelling of "no cap" reaches the same launch line as no cap at
        # all, and an exported one is still the only thing that can put the flag
        # on the line or decide the number in the report.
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
                    expected = expected_argv(
                        self._flag(argv, "--model-path"),
                        cap,
                        presets.get("CONTEXT_LENGTH", "8192"),
                    )
                    self.assertEqual(argv, expected, expected)
                    reported = cap if cap else "auto"
                    self.assertIn(f"total tokens {reported}", run.stdout, run.stdout)
        # A cap that is there but cannot be what the server divides by the page
        # size, cannot hold one request, or is not a count at all is refused
        # before the CLI, with the setting the operator set named in the message.
        for label, presets, phrase in (
            ("not a count", {"MAX_TOTAL_TOKENS": "16k"}, "positive integer"),
            ("negative", {"MAX_TOTAL_TOKENS": "-131072"}, "positive integer"),
            ("zero", {"MAX_TOTAL_TOKENS": "0"}, "positive integer"),
            ("not page aligned", {"MAX_TOTAL_TOKENS": "1048600"}, "page size"),
            (
                "below one request",
                {"CONTEXT_LENGTH": "1048576", "MAX_TOTAL_TOKENS": "524288"},
                "CONTEXT_LENGTH",
            ),
            # And the prefill chunk is checked on its own, with no cap in sight.
            ("prefill alone", {"PREFILL_CHUNK_SIZE": "100"}, "PREFILL_CHUNK_SIZE"),
        ):
            with self.subTest(refusal=label):
                with tempfile.TemporaryDirectory() as raw:
                    stderr = self._refused(Path(raw), label, presets)
                self.assertIn(phrase, stderr)

    def test_every_flag_the_recipe_passes_is_a_server_argument_of_this_source(self):
        # Every long option is the dashed form of a ServerArgs field, so the launch
        # line cannot name a flag this source has never heard of.
        source = SERVER_ARGS.read_text()
        with tempfile.TemporaryDirectory() as raw:
            run, _, argv, _ = self._launch(Path(raw))
        self.assertEqual(run.returncode, 0, run.stderr)
        for argument in argv:
            if not argument.startswith("--"):
                continue
            self.assertIn(f"\n    {argument[2:].replace('-', '_')}: ", source, argument)
        # And the flag the recipe deliberately does not pass exists, so the JSON
        # override is a choice rather than a workaround for a missing name.
        self.assertIn("\n    language_model_only: ", source)
        # And the one option this recipe takes for itself is not a server argument:
        # --cache-base is the launcher's own setting, never a pass-through.
        self.assertNotIn("\n    cache_base: ", source)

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

    def test_an_index_that_is_not_the_released_layout_is_refused_before_the_cli(self):
        # The released layout is four shards and the index maps every weight to
        # exactly those names: nothing missing, nothing extra, nothing unnamed.
        with tempfile.TemporaryDirectory() as raw:
            temp = Path(raw)
            model = self._fixture(temp)
            released = {
                f"layers.{index}.w": LECHONK_SHARDS[index % len(LECHONK_SHARDS)]
                for index in range(12)
            }
            for label, weight_map, text, phrase in (
                ("an index naming no weight", {}, None, "maps no weight"),
                ("an index with no weight map", None, "{}", "cannot read"),
                ("an index that is not json", None, '{"weight_map": ', "cannot read"),
                (
                    "a shard mapped by nothing",
                    {k: v for k, v in released.items() if v != LECHONK_SHARDS[3]},
                    None,
                    "maps only",
                ),
                (
                    "a shard replaced by an extra file",
                    {
                        k: ("extra.safetensors" if v == LECHONK_SHARDS[3] else v)
                        for k, v in released.items()
                    },
                    None,
                    "unexpected shard",
                ),
                (
                    "a null entry beside the released four",
                    dict(released, extra_w=None),
                    None,
                    "unexpected shard",
                ),
                (
                    "a fifth shard name",
                    dict(
                        released,
                        layers_9="consolidated-00005-of-00005.safetensors",
                    ),
                    None,
                    "unexpected shard",
                ),
            ):
                with self.subTest(refusal=label):
                    self._write_index(model, weight_map, text)
                    stderr = self._refused(temp, label, model=model)
                    self.assertIn(CHECKPOINT_NAME, stderr)
                    self.assertIn(phrase, stderr)
                    for stray in (
                        *LECHONK_SHARDS,
                        "extra.safetensors",
                        "consolidated-00005-of-00005.safetensors",
                    ):
                        (model / stray).unlink(missing_ok=True)
                    self._write_index(model)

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
                    self.assertIn(f"{linked} (4 shards)", run.stdout)
                    self.assertNotIn(f"{linked}/ ", run.stdout)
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
                    self.assertIn(str(cache_base), run.stdout)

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
                ("no interpreter", {"PYTHON": str(temp / "gone-python")}, ()),
                ("no CLI", {"SGLANG_EXE": str(temp / "gone-sglang")}, ()),
            ):
                with self.subTest(refusal=label):
                    self._refused(temp, label, presets, missing, model=model)

    def test_an_impossible_capacity_choice_is_refused_before_the_cli(self):
        refusals = {
            "MAX_TOTAL_TOKENS": ("16032", "page size"),
            "PREFILL_CHUNK_SIZE": ("2049", "page size"),
            "CONTEXT_LENGTH": ("abc", "CONTEXT_LENGTH"),
            "MAX_RUNNING_REQUESTS": ("0", "MAX_RUNNING_REQUESTS"),
            "WATCHDOG_TIMEOUT": ("soon", "WATCHDOG_TIMEOUT"),
            "SGLANG_MAMBA_CONV_DTYPE": ("float8", "SGLANG_MAMBA_CONV_DTYPE"),
        }
        for name, (value, phrase) in refusals.items():
            with self.subTest(setting=name):
                with tempfile.TemporaryDirectory() as raw:
                    stderr = self._refused(Path(raw), name, {name: value})
                self.assertIn(phrase, stderr)
        # One request has to fit the pool the launch asks for, and a wider
        # topology belongs to the Flash-Next launch, not this one.
        with tempfile.TemporaryDirectory() as raw:
            stderr = self._refused(
                Path(raw),
                "pool",
                {"CONTEXT_LENGTH": "32768", "MAX_TOTAL_TOKENS": "16384"},
            )
        self.assertIn("MAX_TOTAL_TOKENS", stderr)
        for tp_size in ("2", "eight"):
            with self.subTest(tp_size=tp_size):
                with tempfile.TemporaryDirectory() as raw:
                    self._refused(Path(raw), f"TP_SIZE={tp_size}", {"TP_SIZE": tp_size})
        with tempfile.TemporaryDirectory() as raw:
            run, _, argv, _ = self._launch(Path(raw), {"TP_SIZE": "1"})
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(self._flag(argv, "--tp-size"), "1")

    def test_the_startup_report_is_compact_and_names_nothing_it_did_not_pass(self):
        with tempfile.TemporaryDirectory() as raw:
            run, _, _, _ = self._launch(Path(raw))
        self.assertEqual(run.returncode, 0, run.stderr)
        report = run.stdout
        self.assertLessEqual(len(report.splitlines()), 20, report)
        for phrase in (
            "mistral5_mxfp4",
            "flashinfer",
            "(4 shards)",
            "context 8192",
            "requests 2",
            "http://0.0.0.0:8001",
            CHECKPOINT_NAME,
        ):
            self.assertIn(phrase, report, report)
        # Nothing the Flash-Next launch has an answer for is claimed here, and no
        # environment dump can hide a credential in the service journal.
        for phrase in ("FR-Spec", "HiCache", "NIXL", "draft", "HF_HOME", "TOKEN"):
            self.assertNotIn(phrase, report, report)


if __name__ == "__main__":
    unittest.main()
