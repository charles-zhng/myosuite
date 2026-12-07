"""P2.9 hands audit (``enable_fingers=True``): what the audit found that must stay true.

The finger collision proxies of adjacent fingers overlap geometrically by up to
17 mm (e.g. ``proxph3_coll``/``proxph4_coll`` at the neutral pose), so hand
self-collision must stay off: these tests pin that no hand geom can collide
with another hand geom, and that the hands are mirrored.
"""

from __future__ import annotations

import mujoco
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.contacts import mirror_asymmetries
from myosuite.core.fullbody_v2.symmetry import check_symmetry

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

FINGERS = FullbodyV2SpecConfig(enable_fingers=True)


@pytest.fixture(scope="module")
def spec() -> mujoco.MjSpec:
    return build_fullbody_v2_spec(FINGERS)


@pytest.fixture(scope="module")
def model(spec: mujoco.MjSpec) -> mujoco.MjModel:
    return spec.compile()


def _hand_geoms(m: mujoco.MjModel, side: str) -> list[int]:
    root = m.body(f"lunate_{side}").id
    out = []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        while b and b != root:
            b = int(m.body_parentid[b])
        if b == root and (m.geom_contype[g] or m.geom_conaffinity[g]):
            out.append(g)
    return out


def test_counts(model: mujoco.MjModel) -> None:
    base = build_fullbody_v2_spec().compile()
    assert model.nv == base.nv + 40 and model.nu == base.nu + 62


def test_mirrored(spec: mujoco.MjSpec, model: mujoco.MjModel) -> None:
    assert mirror_asymmetries(spec) == []
    check_symmetry(model)


@pytest.mark.parametrize("side", ["r", "l"])
def test_hand_geoms_never_collide_with_each_other(
    spec: mujoco.MjSpec, model: mujoco.MjModel, side: str
) -> None:
    geoms = _hand_geoms(model, side)
    assert len(geoms) == 24
    for i, a in enumerate(geoms):
        for b in geoms[i + 1 :]:
            bits = (model.geom_contype[a] & model.geom_conaffinity[b]) | (
                model.geom_contype[b] & model.geom_conaffinity[a]
            )
            assert bits == 0, (model.geom(a).name, model.geom(b).name)
    names = {model.geom(g).name for g in geoms}
    assert not [p for p in spec.pairs if p.geomname1 in names and p.geomname2 in names]
