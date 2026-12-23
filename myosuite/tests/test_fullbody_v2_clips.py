"""The staged myofullbody_v2 reference clips load on the current v2 bodies.

The clips live in the external reference folder (``clips/``, listed in
``clips/manifest.json``). A clip stores qpos fitted to one body; a default-body
change that alters the kinematic fingerprint (joints, body tree, couplings,
landmark poses, foot collision geoms) makes the task refuse it. Entries carrying
``superseded_by`` are kept for the record and not checked.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from myosuite.biomechanics.retarget import check_refit_meta, read_refit_meta
from myosuite.core.fullbody_v2 import reference_data as rd
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    V2_MODEL,
    V2_NATIVE_MODEL,
    V2_RIGID_MODEL,
    kinematic_fingerprint,
    model_version,
)

pytest.importorskip("myo_sim")

MANIFEST = "clips/manifest.json"
pytestmark = [pytest.mark.tier2, pytest.mark.biomech_refs(MANIFEST)]


def _clips_root() -> Path:
    return rd.biomech_refs_path("clips")


def _entries() -> list[dict[str, Any]]:
    return json.loads(rd.biomech_refs_path(MANIFEST).read_text())["clips"]


def _path(entry: dict[str, Any]) -> Path:
    path = Path(entry["path"])
    return path if path.is_absolute() else _clips_root() / path


DEFAULT_NOT_REFIT = pytest.mark.xfail(
    strict=True,
    reason="the staged myofullbody_v2 clips carry the rigid body's fingerprint "
    "5c12d6cdd05920de, not the default's a65195c2b04a06ec (toe range and windlass "
    "pulley since 2026-12-13; thoracic spine, carpal rows, forefoot contacts and "
    "clavicle length since 2026-12-14; toe axis since 2026-12-16; midfoot joint since "
    "2026-12-22); not refit yet",
)


@pytest.mark.parametrize(
    ("variant", "model"),
    [
        pytest.param(V2_MODEL, V2_MODEL, marks=DEFAULT_NOT_REFIT, id=V2_MODEL),
        # staged as myofullbody_v2 before 2026-12-13, when that name was the rigid body
        pytest.param(V2_MODEL, V2_RIGID_MODEL, id=V2_RIGID_MODEL),
        pytest.param(V2_NATIVE_MODEL, V2_NATIVE_MODEL, id=V2_NATIVE_MODEL),
    ],
)
def test_staged_clips_match_the_current_body(variant: str, model: str) -> None:
    """Every current clip staged for *variant* carries *model*'s kinematic fingerprint."""
    current = [
        e for e in _entries()
        if e["model_variant"] == variant and "superseded_by" not in e
    ]  # fmt: skip
    assert current, f"no current clips for {variant} in {MANIFEST}"
    fingerprint, version = kinematic_fingerprint(model), model_version(model)
    stale = []
    for entry in current:
        path = _path(entry)
        meta = read_refit_meta(path)
        assert meta is not None, path
        assert meta["model_fingerprint"] == entry["model_fingerprint"], path
        if meta["model_fingerprint"] != fingerprint:
            stale.append(f"{path.name} ({meta['model_fingerprint']})")
            continue
        check_refit_meta(path, V2_MODEL, version, fingerprint)
    assert not stale, (
        f"{len(stale)}/{len(current)} {model} clips were fitted to another body "
        f"than the current one ({fingerprint}): {', '.join(stale)}"
    )


def test_every_staged_clip_is_in_the_manifest() -> None:
    listed = {_path(e).resolve() for e in _entries()}
    on_disk = {p.resolve() for p in _clips_root().rglob("*.npz")}
    assert on_disk <= listed, sorted(map(str, on_disk - listed))
