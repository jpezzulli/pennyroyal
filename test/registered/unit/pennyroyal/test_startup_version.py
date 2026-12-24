"""CPU-only checks for the Penny Royal identity printed at startup.

The startup banner has to name DEV or the Penny Royal release and the source it
runs, in every launch route. Nothing here can come from Git tags -- the published
container is a shallow single-commit checkout with no tags at all -- and nothing
may borrow SGLang's own package version, whose 0.5.x number (and 0.0.0.dev0
setuptools-scm fallback) is not a Penny Royal release. A locally modified
checkout says so instead of claiming a clean release.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]
CONFIGS = REPO / "configs" / "pennyroyal"
SUMMARY = CONFIGS / "startup-summary.sh"
NATIVE_RECIPES = (
    CONFIGS / "serve-flash-next-frspec.sh",
    CONFIGS / "serve-lechonk.sh",
)
LAUNCH_PATHS = (
    *NATIVE_RECIPES,
    REPO / "docker" / "pennyroyal" / "launch" / "config" / "start-flash-next-frspec.sh",
)
VERSION = (CONFIGS / "pennyroyal.version").read_text().strip()


def checkout(
    tmp_path: Path, tags: tuple[str, ...] = (), version: str = VERSION
) -> Path:
    """Use a private stamp so release and preview cases can run in either tree."""
    root = tmp_path / "opt pennyroyal"
    configs = root / "configs" / "pennyroyal"
    configs.mkdir(parents=True)
    (configs / "pennyroyal.version").write_text(f"{version}\n")
    for command in (
        ["git", "init", "-q", str(root)],
        ["git", "-C", str(root), "config", "user.email", "t@example.com"],
        ["git", "-C", str(root), "config", "user.name", "T"],
        ["git", "-C", str(root), "add", "configs/pennyroyal/pennyroyal.version"],
        ["git", "-C", str(root), "commit", "-qm", "one commit, no tags"],
    ):
        subprocess.run(command, check=True, capture_output=True, text=True)
    for tag in tags:
        subprocess.run(
            ["git", "-C", str(root), "tag", tag],
            check=True,
            capture_output=True,
            text=True,
        )
    return root


def banner(root: Path | None) -> str:
    env = {**os.environ, "REPO_ROOT": str(root) if root else "/nonexistent-root"}
    return subprocess.check_output(
        ["bash", "-c", 'source "$1"; pennyroyal_version_banner', "bash", str(SUMMARY)],
        env=env,
        text=True,
    )


def test_the_version_asset_is_dev_or_a_penny_royal_release():
    asset = (CONFIGS / "pennyroyal.version").read_text()
    assert re.fullmatch(r"(?:DEV|[1-9][0-9]*\.[0-9]+\.[0-9]+)\n", asset), asset


@pytest.mark.parametrize("version", ["DEV", "3.3.1"])
def test_native_recipes_on_detached_head(tmp_path, version):
    root = checkout(tmp_path, version=version)
    subprocess.run(["git", "-C", root, "switch", "--detach", "-q"], check=True)
    revision = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "--short=10", "HEAD"], text=True
    ).strip()
    # Exercise the actual preflight without loading a model or starting a server.
    missing = str(root / "missing")
    for recipe in NATIVE_RECIPES:
        run = subprocess.run(
            ["bash", recipe],
            env={
                "PATH": os.environ["PATH"],
                "REPO_ROOT": str(root),
                "TARGET_MODEL": missing,
                "CACHE_BASE": str(root / "cache"),
                "NIXL": "off",
                "PYTHON": missing,
                "SGLANG_EXE": missing,
            },
            capture_output=True,
            text=True,
        )
        assert run.returncode == 1
        assert f"Required executable missing: {missing}" in run.stderr
        assert run.stdout == f"Penny Royal {version} | source {revision}\n"


def test_a_tagless_shaped_checkout_names_release_and_commit(tmp_path):
    root = checkout(tmp_path)
    assert (
        subprocess.run(  # no tag can be the source of the number
            ["git", "-C", str(root), "tag", "-l"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        == ""
    )
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--short=10", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert banner(root) == f"Penny Royal {VERSION} | source {revision}\n"


def test_a_stray_tag_does_not_become_the_release(tmp_path):
    root = checkout(tmp_path, ("v9.9.9",))
    assert banner(root).split()[2] == VERSION


def test_local_modifications_are_named_rather_than_hidden(tmp_path):
    root = checkout(tmp_path, version="3.3.1")
    (root / "configs" / "pennyroyal" / "pennyroyal.version").write_text("DEV\n")
    assert re.fullmatch(
        r"Penny Royal DEV \| source [0-9a-f]{10,}, locally modified\n", banner(root)
    )


def test_a_source_without_git_still_names_the_release(tmp_path):
    # No repository at all (a copied tree, or git refusing the path): the
    # release line survives and the revision is admitted to be unknown.
    assert banner(root=None) == f"Penny Royal {VERSION} | source revision unavailable\n"


def test_every_launch_path_prints_the_identity_before_its_preflight():
    for path in LAUNCH_PATHS:
        text = path.read_text()
        if path in NATIVE_RECIPES:
            setup = (
                "lechonk-setup.sh"
                if path.name == "serve-lechonk.sh"
                else "flash-next-setup.sh"
            )
            assert f'source "$SCRIPT_DIR/{setup}"' in text
            assert (
                'source "$SCRIPT_DIR/native-setup.sh"' in (CONFIGS / setup).read_text()
            )
            text = (CONFIGS / "native-setup.sh").read_text()
        assert "pennyroyal_version_banner" in text, path
        configs = (
            "$IMAGE_CONFIGS" if "IMAGE_CONFIGS/tp-devices.sh" in text else "$SCRIPT_DIR"
        )
        assert f'source "{configs}/startup-summary.sh"\npennyroyal_version_banner' in (
            text
        ), path
        # Once: the identity is stated ahead of the settings summary, not twice.
        assert text.count("pennyroyal_version_banner") == 1, path
        assert text.index("pennyroyal_version_banner") < text.index("mkdir -p "), path


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
