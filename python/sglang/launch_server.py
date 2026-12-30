"""Launch the inference server."""

import os
import sys
import warnings

from sglang.srt.arg_groups.overrides import resolving_view

# Native launch inspections use this module's envs alias.
from sglang.srt.environ import envs  # noqa: F401
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import prepare_server_args
from sglang.srt.serving_policy import rust_serving
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.common import suppress_noisy_warnings

suppress_noisy_warnings()


def run_server(server_args):
    """Run the server based on the gRPC flags and server_args.encoder_only."""
    # The context covers native preflight, resolution, dispatch and errors;
    # worker processes inherit these values while the launch is active.
    with rust_serving(server_args):
        # Only native Penny Royal launches supply a checkout for the bundled assets.
        native_root = os.environ.get("PENNYROYAL_NATIVE_ROOT")
        if native_root:
            from scripts.pennyroyal import frspec_launch

            frspec_launch.check_native_inputs(server_args)

        # The flags dispatched on below are decided by resolution (`--grpc-mode`
        # folds into `smg_grpc_mode`), and `prepare_server_args` returns raw input.
        server_args.resolve_once()
        cfg = resolving_view(server_args)
        with rust_serving(cfg):
            if native_root:
                frspec_launch.prepare_native(cfg, native_root)
            # Dispatch before importing the Python FastAPI app. The Rust server
            # serves api-server, tokenizer, detokenizer and every scheduler rank.
            from sglang.srt.entrypoints.rust_launch import launch_rust_server

            launch_rust_server(server_args)


if __name__ == "__main__":
    warnings.warn(
        "'python -m sglang.launch_server' is still supported, but "
        "'sglang serve' is the recommended entrypoint.\n"
        "  Example: sglang serve --model-path <model> [options]",
        UserWarning,
        stacklevel=1,
    )

    load_plugins()

    server_args = prepare_server_args(sys.argv[1:])

    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
