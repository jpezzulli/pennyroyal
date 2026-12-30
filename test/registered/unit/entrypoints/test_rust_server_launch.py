"""CPU unit tests for Rust-only serving.

Proves the embedded Rust recipe dispatches without importing the Python
HTTP app (whose FastAPI ``app`` is constructed at import time -- asserted in
a fresh interpreter child so prior collection cannot skew the proof), that
the real generation warmup still runs -- with the api_key Authorization
header -- before readiness is announced, that warmup/launch errors
propagate with no runtime fallback, that incompatible routes are refused,
and that the launch-time server_args logs redact API keys.
"""

import inspect
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import requests

from sglang.launch_server import run_server
from sglang.srt.entrypoints import rust_launch
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HTTP_SERVER_MODULE = "sglang.srt.entrypoints.http_server"
READY_MESSAGE = "The server is fired up and ready to roll!"
API_KEY_HEADER = {"Authorization": "Bearer penny-test-key"}
_CHILD_ENV = "SGLANG_TEST_RUST_DISPATCH_CHILD"
_CHILD_METHOD = "test_a1_child_keeps_app_module_absent"
_CALLER_BACKENDS = {
    "SGLANG_RUST_SERVER": "0",
    "SGLANG_RUST_BUILD_MODE": "auto",
    "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
    "SGLANG_EXPERIMENTAL_CPP_RADIX_TREE": "1",
}


def _backend_settings():
    return {key: os.getenv(key) for key in _CALLER_BACKENDS}


def _fake_server_args(**overrides):
    fields = dict(
        encoder_only=False,
        smg_grpc_mode=False,
        grpc_mode=False,
        use_ray=False,
        api_key="penny-test-key",
        skip_tokenizer_init=False,
        language_only=False,
        language_model_only=False,
        debug_tensor_dump_input_file=None,
    )
    fields.update(overrides)
    args = SimpleNamespace(**fields)
    args.resolve_once = lambda: None
    args.url = lambda: "http://127.0.0.1:30000"
    args.ssl_verify = lambda: False
    return args


class _Response:
    status_code = 200
    text = ""

    def json(self):
        return {"is_generation": True, "has_image_understanding": False}


class _WarmupPatchMixin:
    """Stubs the process/HTTP edges around the real dispatch and warmup."""

    def _install_context(self):
        override = get_context().override_server_args(
            skip_server_warmup=False, disaggregation_mode="null", dp_size=1
        )
        override.install()
        self.addCleanup(override.restore)

    def _patch_launch(self, events):
        scheduler_init_result = SimpleNamespace(
            block_until_scheduler_exits=lambda: events.append("block")
        )

        def fake_launch_subprocesses(**kwargs):
            events.append("launch")
            self.assertEqual(
                sorted(kwargs),
                [
                    "init_tokenizer_manager_func",
                    "run_detokenizer_process_func",
                    "run_scheduler_process_func",
                    "server_args",
                ],
            )
            return (None, None, None, scheduler_init_result, None, None)

        return patch.object(
            rust_launch.Engine,
            "_launch_subprocesses",
            staticmethod(fake_launch_subprocesses),
        )


class TestRustServerLaunch(_WarmupPatchMixin, unittest.TestCase):
    def test_a_rust_dispatch_never_imports_python_http_app(self):
        # Fresh interpreter: the only proof immune to sibling tests that
        # import the real app during collection. The child runs the single
        # dispatch method below; nothing real is launched.
        child_env = dict(os.environ, **{_CHILD_ENV: "1"})
        python_path = [p for p in sys.path if p]
        if child_env.get("PYTHONPATH"):
            python_path += child_env["PYTHONPATH"].split(os.pathsep)
        child_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(python_path))
        proc = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "-v",
                f"TestRustServerLaunch.{_CHILD_METHOD}",
            ],
            env=child_env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"child stdout:\n{proc.stdout[-2000:]}\nchild stderr:\n{proc.stderr[-2000:]}",
        )

    @unittest.skipUnless(
        os.environ.get(_CHILD_ENV) == "1",
        f"fresh-interpreter proof; run by test_a as a child ({_CHILD_ENV}=1)",
    )
    def test_a1_child_keeps_app_module_absent(self):
        # After all test/dispatch imports: the app module is not loaded.
        self.assertNotIn(HTTP_SERVER_MODULE, sys.modules)

        events = []

        def fake_get(url, **kwargs):
            events.append("model_info")
            self.assertEqual(url, "http://127.0.0.1:30000/model_info")
            self.assertEqual(kwargs["headers"], API_KEY_HEADER)
            return _Response()

        def fake_post(url, **kwargs):
            events.append("warmup")
            self.assertEqual(url, "http://127.0.0.1:30000/generate")
            self.assertEqual(kwargs["headers"], API_KEY_HEADER)
            # Readiness must not have been announced before the warmup returns.
            self.assertFalse(any(READY_MESSAGE in line for line in logs.output))
            return _Response()

        self._install_context()
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            self._patch_launch(events),
            patch.object(rust_launch.time, "sleep", lambda _s: None),
            patch.object(rust_launch.requests, "get", fake_get),
            patch.object(rust_launch.requests, "post", fake_post),
            self.assertLogs(rust_launch.logger, "INFO") as logs,
        ):
            run_server(_fake_server_args())

        self.assertEqual(events, ["launch", "model_info", "warmup", "block"])
        self.assertTrue(any(READY_MESSAGE in line for line in logs.output))
        # After the real dispatch: still no Python HTTP app anywhere.
        self.assertNotIn(HTTP_SERVER_MODULE, sys.modules)

    def test_b_launch_callback_runs_between_warmup_and_blocking(self):
        events = []

        def fake_get(url, **kwargs):
            events.append("model_info")
            return _Response()

        def fake_post(url, **kwargs):
            events.append("warmup")
            return _Response()

        self._install_context()
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            self._patch_launch(events),
            patch.object(rust_launch.time, "sleep", lambda _s: None),
            patch.object(rust_launch.requests, "get", fake_get),
            patch.object(rust_launch.requests, "post", fake_post),
        ):
            rust_launch.launch_rust_server(
                _fake_server_args(), launch_callback=lambda: events.append("callback")
            )

        self.assertEqual(
            events, ["launch", "model_info", "warmup", "callback", "block"]
        )

    def test_c_warmup_failure_kills_process_tree_no_fallback(self):
        def broken_get(url, **kwargs):
            raise requests.exceptions.ConnectionError("not listening")

        self._install_context()
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            patch.object(rust_launch.time, "sleep", lambda _s: None),
            patch.object(rust_launch.requests, "get", broken_get),
            patch.object(rust_launch, "kill_process_tree") as kill,
        ):
            warmed = rust_launch._execute_server_warmup(_fake_server_args())

        self.assertFalse(warmed)
        kill.assert_called_once_with(os.getpid())

    def test_d_launch_error_propagates(self):
        self._install_context()
        with (
            envs.SGLANG_RUST_SERVER.override(True),
            patch.object(
                rust_launch.Engine,
                "_launch_subprocesses",
                staticmethod(
                    lambda **kwargs: (_ for _ in ()).throw(RuntimeError("boom"))
                ),
            ),
        ):
            with self.assertRaises(RuntimeError):
                rust_launch.launch_rust_server(_fake_server_args())

    def test_e_incompatible_routes_are_refused_before_dispatch(self):
        routes = {
            "encoder_only": "sglang.srt.disaggregation.encoder.http_server",
            "smg_grpc_mode": "sglang.srt.entrypoints.grpc_server",
            "grpc_mode": "sglang.srt.entrypoints.grpc_server",
            "use_ray": "sglang.srt.ray.http_server",
        }
        with (
            patch.dict(os.environ, _CALLER_BACKENDS),
            patch.dict(
                sys.modules, dict.fromkeys((*routes.values(), HTTP_SERVER_MODULE))
            ),
            patch.object(rust_launch, "launch_rust_server") as dispatch,
        ):
            os.environ.pop("PENNYROYAL_NATIVE_ROOT", None)
            for field in routes:
                with self.subTest(field=field):
                    option = "--" + field.replace("_", "-")
                    with self.assertRaisesRegex(ValueError, option):
                        run_server(_fake_server_args(**{field: True}))
                    self.assertEqual(_backend_settings(), _CALLER_BACKENDS)

            # A complete certificate pair must not reach a plaintext listener.
            tls = _fake_server_args(ssl_certfile="cert.pem", ssl_keyfile="key.pem")
            with self.assertRaisesRegex(ValueError, "--ssl-certfile"):
                run_server(tls)
            self.assertEqual(_backend_settings(), _CALLER_BACKENDS)
            dispatch.assert_not_called()

    def test_f_direct_launch_overrides_conflicts_then_restores_caller(self):
        required = {
            "SGLANG_RUST_SERVER": "1",
            "SGLANG_RUST_BUILD_MODE": "never",
            "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "rust",
            "SGLANG_EXPERIMENTAL_CPP_RADIX_TREE": "0",
        }

        def check_backends(*_):
            self.assertEqual(_backend_settings(), required)

        args = _fake_server_args()
        with (
            patch.dict(os.environ, _CALLER_BACKENDS),
            patch.dict(sys.modules, {HTTP_SERVER_MODULE: None}),
            patch.object(args, "resolve_once", side_effect=check_backends) as resolve,
            patch.object(rust_launch, "launch_rust_server") as dispatch,
        ):
            os.environ.pop("PENNYROYAL_NATIVE_ROOT", None)
            dispatch.side_effect = check_backends
            run_server(args)
            resolve.assert_called_once_with()
            dispatch.assert_called_once_with(args)
            self.assertEqual(_backend_settings(), _CALLER_BACKENDS)

            dispatch.side_effect = RuntimeError("dispatch failed")
            with self.assertRaisesRegex(RuntimeError, "dispatch failed"):
                run_server(args)
            self.assertEqual(_backend_settings(), _CALLER_BACKENDS)

    def test_g_launch_logs_redact_credentials(self):
        from sglang.srt.entrypoints import engine as engine_module

        creds = {
            "api_key": "sk-synthetic-api",
            "admin_api_key": "sk-synthetic-admin",
            "model_path": "/synthetic/model",
        }
        fake_args = SimpleNamespace(resolved_dict=lambda: dict(creds))
        with self.assertLogs(engine_module.logger, "INFO") as logs:
            engine_module.logger.info(
                f"server_args={engine_module._redacted_server_args_for_log(fake_args)}"
            )
        line = logs.output[0]
        self.assertNotIn("sk-synthetic-api", line)
        self.assertNotIn("sk-synthetic-admin", line)
        self.assertIn("***", line)
        self.assertIn("/synthetic/model", line)
        self.assertEqual(creds["api_key"], "sk-synthetic-api")
        self.assertEqual(creds["admin_api_key"], "sk-synthetic-admin")

        # Unset credentials are left alone (no bogus masking noise).
        bare = SimpleNamespace(resolved_dict=lambda: {"api_key": None})
        self.assertIsNone(engine_module._redacted_server_args_for_log(bare)["api_key"])

        # Both INFO launch logs go through the redactor; the /server_info
        # readback projection is untouched.
        src = inspect.getsource(engine_module)
        self.assertEqual(
            src.count("server_args={_redacted_server_args_for_log(server_args)}"), 2
        )
        self.assertNotIn("server_args={server_args.resolved_dict()}", src)
        self.assertIn("**self.tokenizer_manager.server_args.resolved_dict()", src)


if __name__ == "__main__":
    unittest.main()
