"""No tracked package, test or script file names a cluster path, account or user."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# Lower-case, and split so this file does not match itself.
FORBIDDEN = (
    b"/n/" + b"home",
    b"holy" + b"lfs",
    b"net" + b"scratch",
    b"olvec" + b"zky",
    b"pehle" + b"van",
    b"kemp" + b"ner",
    b"charles" + b"zhang",
    b"sapph" + b"ire",
)


def _tracked_files() -> list[str]:
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("needs a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", "myosuite", "scripts"],
        cwd=REPO,
        check=True,
        capture_output=True,
    ).stdout
    return [f for f in out.decode().split("\0") if f]


def test_no_cluster_paths() -> None:
    files = _tracked_files()
    assert files
    hits = [
        f
        for f in files
        if (REPO / f).is_file()
        and any(p in (REPO / f).read_bytes().lower() for p in FORBIDDEN)
    ]
    assert not hits, (
        "cluster paths, accounts or user names; use environment variables "
        f"(see scripts/slurm/fullbody_v2/README.md): {hits}"
    )
