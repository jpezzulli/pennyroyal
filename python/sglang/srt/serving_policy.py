"""Serving-only backend policy for Penny Royal LLM launches."""

import os
from contextlib import contextmanager

_launch_active = False
_launch_pid = None


def rust_serving_enabled() -> bool:
    """Whether the exact four-value serving selection is effective."""
    return (
        os.environ.get("SGLANG_RUST_SERVER") == "1"
        and os.environ.get("SGLANG_RUST_BUILD_MODE") == "never"
        and os.environ.get("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND") == "rust"
        and os.environ.get("SGLANG_EXPERIMENTAL_CPP_RADIX_TREE") == "0"
    )


def validate_rust_serving_routes(server_args) -> None:
    """Reject selectors that would bypass the required Rust serving path."""
    if server_args is None:
        return
    incompatible = [
        name
        for selected, name in (
            (getattr(server_args, "encoder_only", False), "--encoder-only"),
            (
                getattr(server_args, "smg_grpc_mode", False)
                or getattr(server_args, "grpc_mode", False),
                "--smg-grpc-mode/--grpc-mode",
            ),
            (getattr(server_args, "use_ray", False), "--use-ray"),
            (getattr(server_args, "ssl_certfile", False), "--ssl-certfile"),
            (getattr(server_args, "ssl_keyfile", False), "--ssl-keyfile"),
            (getattr(server_args, "ssl_ca_certs", False), "--ssl-ca-certs"),
            (
                getattr(server_args, "ssl_keyfile_password", False),
                "--ssl-keyfile-password",
            ),
            (
                getattr(server_args, "enable_ssl_refresh", False),
                "--enable-ssl-refresh",
            ),
        )
        if selected
    ]
    if incompatible:
        raise ValueError(
            "Penny Royal Rust serving does not support "
            + ", ".join(incompatible)
            + "; use the standard LLM HTTP launch."
        )


@contextmanager
def rust_serving(server_args=None, *, cache_decision=False):
    """Pin Rust serving for one launch and restore the caller's environment."""
    global _launch_active, _launch_pid

    nested = _launch_active and _launch_pid == os.getpid()
    if rust_serving_enabled() and (nested or cache_decision):
        validate_rust_serving_routes(server_args)
        yield
        return

    # Import lazily: cache construction imports this module before common.py.
    from sglang.srt.utils.common import temp_set_env

    if not nested:
        _launch_active = True
        _launch_pid = os.getpid()
    try:
        with temp_set_env(
            allow_sglang=True,
            SGLANG_RUST_SERVER=1,
            SGLANG_RUST_BUILD_MODE="never",
            SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="rust",
            SGLANG_EXPERIMENTAL_CPP_RADIX_TREE=0,
        ):
            validate_rust_serving_routes(server_args)
            yield
    finally:
        if not nested:
            _launch_active = False
            _launch_pid = None
