"""No tracked package, test or script file hard-codes a cluster storage path."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# Split so this file does not match itself.
FORBIDDEN = (b"/n/" + b"STORAGE", b"/n/" + b"SCRATCH")
EXCLUDED = ("scripts/slurm/",)


def _tracked_files() -> list[str]:
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("needs a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", "myosuite", "scripts"],
        cwd=REPO,
        check=True,
        capture_output=True,
    ).stdout
    return [f for f in out.decode().split("\0") if f and not f.startswith(EXCLUDED)]


def test_no_cluster_paths() -> None:
    files = _tracked_files()
    assert files
    hits = [
        f
        for f in files
        if (REPO / f).is_file() and any(p in (REPO / f).read_bytes() for p in FORBIDDEN)
    ]
    assert not hits, (
        "hard-coded cluster paths; use reference_data.biomech_refs_root() or a "
        f"placeholder such as $SCRATCH: {hits}"
    )
