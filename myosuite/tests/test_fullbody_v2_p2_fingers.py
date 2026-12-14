"""P2.9 hand pass (``enable_fingers=True``, ``fix_hands``): names, ranges, self-collision, strength.

Each check also runs on a known-bad variant (the base hand, or the pass with one
edit undone) to show it would catch the defect.
"""

from __future__ import annotations

import dataclasses
import json

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import hand_strength as hs
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import anatomy_fingers as af
from myosuite.core.fullbody_v2.contacts import SIDES, mirror_asymmetries
from myosuite.core.fullbody_v2.reference_data import biomech_refs_path
from myosuite.core.fullbody_v2.symmetry import check_symmetry

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")

pytestmark = pytest.mark.tier2

FINGERS = FullbodyV2SpecConfig(
    enable_fingers=True,
    fix_wrist_range=False,
    fix_wrist_wraps=False,
    enable_arm_inertia=False,
)
"""Fingers on the default body without its wrist and arm fixes (they add the proximal
carpal row's joints below the lunate); :data:`DEFAULT_FINGERS` has them."""
DEFAULT_FINGERS = FullbodyV2SpecConfig(enable_fingers=True)
UNFIXED = dataclasses.replace(FINGERS, fix_hands=False)
HAND_COORDINATE_MAP = "opensim_models/derived/second_hand/coordinate_map_myo_sim.json"
PENETRATION_LIMIT = 0.002
"""Largest hand-hand penetration [m] allowed in the held scenario poses."""
SCENARIOS = ("fist", "pinch", "grip", "floor")


@pytest.fixture(scope="module")
def spec() -> mujoco.MjSpec:
    return build_fullbody_v2_spec(FINGERS)


@pytest.fixture(scope="module")
def model(spec: mujoco.MjSpec) -> mujoco.MjModel:
    return spec.compile()


@pytest.fixture(scope="module")
def unfixed() -> mujoco.MjModel:
    return build_fullbody_v2_spec(UNFIXED).compile()


def _hand_joints(m: mujoco.MjModel) -> list[str]:
    """Joints below the wrist (the ``lunate`` subtrees, ``lunate`` itself excluded)."""
    roots = {m.body(f"lunate_{s}").id for s in SIDES}

    def below(b: int) -> bool:
        while b:
            b = int(m.body_parentid[b])
            if b in roots:
                return True
        return False

    return [m.joint(j).name for j in range(m.njnt) if below(int(m.jnt_bodyid[j]))]


def _hand_contacts(m: mujoco.MjModel, d: mujoco.MjData) -> list[tuple[str, str, float]]:
    hand = set(af.hand_geom_ids(m, "r")) | set(af.hand_geom_ids(m, "l"))
    return [
        (m.geom(int(g1)).name, m.geom(int(g2)).name, float(dist))
        for g1, g2, dist in zip(d.contact.geom1, d.contact.geom2, d.contact.dist)
        if int(g1) in hand and int(g2) in hand
    ]


# ------------------------------------------------------------------ structure


def test_counts(model: mujoco.MjModel) -> None:
    base = build_fullbody_v2_spec().compile()
    assert model.nv == base.nv + 40 and model.nu == base.nu + 62


def test_fingers_off_is_bit_identical_with_the_pass_on() -> None:
    """Without fingers the pass is a no-op (digest at 431b3d0c, myo_sim 0.3.0,
    mujoco 4.1.0: ``6bbbf9c9...``, the same with this pass)."""
    on = build_fullbody_v2_spec(FullbodyV2SpecConfig()).compile()
    off = build_fullbody_v2_spec(FullbodyV2SpecConfig(fix_hands=False)).compile()
    assert scaling.model_digest(on) == scaling.model_digest(off)


def test_mirrored(spec: mujoco.MjSpec, model: mujoco.MjModel) -> None:
    assert mirror_asymmetries(spec) == []
    check_symmetry(model)


def test_every_hand_joint_is_side_suffixed(
    model: mujoco.MjModel, unfixed: mujoco.MjModel
) -> None:
    joints = _hand_joints(model)
    assert len(joints) == 40
    assert all(j.endswith(("_r", "_l")) for j in joints), joints
    assert sum(j.endswith("_r") for j in joints) == 20
    bad = [j for j in _hand_joints(unfixed) if not j.endswith(("_r", "_l"))]
    assert sorted(bad) == sorted(af.renames())


@pytest.mark.biomech_refs(HAND_COORDINATE_MAP)
def test_parity_coordinate_maps_resolve_every_hand_joint(model: mujoco.MjModel) -> None:
    from myosuite.biomechanics.fullbody_parity import resolve_joint

    cmap = biomech_refs_path(HAND_COORDINATE_MAP)
    recipes = json.loads(cmap.read_text())["pose_recipe"]
    names = {j for r in recipes.values() for j in r["myo_sim_joints"]}
    assert set(af.renames()) <= names
    assert [n for n in names if resolve_joint(model, n) < 0] == []


# ------------------------------------------------------------------ ranges


def test_ranges_follow_the_data(model: mujoco.MjModel, unfixed: mujoco.MjModel) -> None:
    ranges = af.joint_ranges()
    assert len(ranges) == 16
    for stem, (lo, hi) in ranges.items():
        for side in SIDES:
            j = model.joint(f"{stem}_{side}").id
            assert model.jnt_limited[j]
            np.testing.assert_allclose(model.jnt_range[j], [lo, hi], atol=1e-12)
    deg = {k: np.degrees(v) for k, v in ranges.items()}
    np.testing.assert_allclose(deg["mcp2_flexion"], [-45.0, 90.0])
    np.testing.assert_allclose(deg["pm3_flexion"], [0.0, 100.0])
    np.testing.assert_allclose(deg["ip_flexion"], [-80.0, 20.0])
    np.testing.assert_allclose(deg["mp_flexion"], [-50.0, 0.0])
    assert unfixed.jnt_range[unfixed.joint("mcp2_flexion_r").id][0] == 0.0


def _dlength_dq(m: mujoco.MjModel, act: int, joint: str) -> float:
    d = mujoco.MjData(m)
    adr = m.jnt_qposadr[m.joint(joint).id]
    out = []
    for dq in (-1e-4, 1e-4):
        d.qpos[:] = m.qpos0
        d.qpos[adr] += dq
        mujoco.mj_fwdPosition(m, d)
        out.append(d.actuator_length[act])
    return (out[1] - out[0]) / 2e-4


# (muscle, joint stem, sign of dL/dq): positive finger coordinates flex (the
# flexor shortens); thumb MCP/IP/CMC flexion are negative (FPL lengthens with +q);
# positive cmc_abduction abducts (APL shortens). The ranges in the data rely on these.
SIGNS = [
    *[
        (f"FDP{d}", f"{j}{d}_flexion", -1)
        for d in range(2, 6)
        for j in ("mcp", "pm", "md")
    ],
    *[(f"EDC{d}", f"mcp{d}_flexion", 1) for d in range(2, 6)],
    ("FPL", "mp_flexion", 1),
    ("FPL", "ip_flexion", 1),
    ("FPL", "cmc_flexion", 1),
    ("APL", "cmc_abduction", -1),
]


@pytest.mark.parametrize("side", SIDES)
def test_sign_conventions(model: mujoco.MjModel, side: str) -> None:
    wrong = []
    for stem, joint, sign in SIGNS:
        r = _dlength_dq(model, hs.muscle(model, stem, side), f"{joint}_{side}")
        if np.sign(r) != sign:
            wrong.append((stem, joint, r))
    assert wrong == []


@pytest.mark.parametrize("side", SIDES)
def test_thumb_cmc_clinical_excursions(model: mujoco.MjModel, side: str) -> None:
    """At the CMC limits metacarpal 1 has moved by White et al. (2018)'s means
    (flexion 21.7, extension 19.5, abduction 51.1 deg) from neutral."""
    d = mujoco.MjData(model)

    def angles(flex: float, abd: float) -> tuple[float, float]:
        d.qpos[:] = model.qpos0
        d.qpos[model.jnt_qposadr[model.joint(f"cmc_flexion_{side}").id]] = flex
        d.qpos[model.jnt_qposadr[model.joint(f"cmc_abduction_{side}").id]] = abd
        mujoco.mj_kinematics(model, d)
        return af.thumb_cmc_angles(model, d, side)

    fl = model.jnt_range[model.joint(f"cmc_flexion_{side}").id]
    ab = model.jnt_range[model.joint(f"cmc_abduction_{side}").id]
    r0, p0 = angles(0.0, 0.0)
    assert angles(fl[0], 0.0)[0] - r0 == pytest.approx(-21.7, abs=0.1)
    assert angles(fl[1], 0.0)[0] - r0 == pytest.approx(19.5, abs=0.1)
    assert angles(0.0, ab[1])[1] - p0 == pytest.approx(51.1, abs=0.1)
    # myo_sim's range overshoots the norm: the check sees it.
    assert angles(np.radians(40.1), 0.0)[0] - r0 > 30.0


# ------------------------------------------------------------------ collision


def test_hand_geoms_collide_with_each_other_and_the_floor_only(
    model: mujoco.MjModel,
) -> None:
    hand = set(af.hand_geom_ids(model, "r")) | set(af.hand_geom_ids(model, "l"))
    assert len(hand) == 48

    def bits(a: int, b: int) -> int:
        return int(
            (model.geom_contype[a] & model.geom_conaffinity[b])
            | (model.geom_contype[b] & model.geom_conaffinity[a])
        )

    floor = model.geom("floor").id
    body = [
        g
        for g in range(model.ngeom)
        if g not in hand
        and model.geom_bodyid[g] != 0
        and (model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    for h in hand:
        assert bits(h, floor)
        assert all(bits(h, g) == 0 for g in body), model.geom(h).name
    assert all(bits(a, b) for a in hand for b in hand if a != b)


def test_proximal_phalanges_are_not_excluded(
    model: mujoco.MjModel, unfixed: mujoco.MjModel
) -> None:
    """myo_sim excludes neighbouring proximal phalanges; the pass deletes those."""

    def pairs(m: mujoco.MjModel) -> set[frozenset[str]]:
        sig = m.exclude_signature
        return {
            frozenset((m.body(int(s) >> 16).name, m.body(int(s) & 0xFFFF).name))
            for s in sig
        }

    proxph = {
        frozenset((f"{a}_{s}", f"{b}_{s}"))
        for s in SIDES
        for a, b in (
            ("2proxph", "3proxph"),
            ("3proxph", "4proxph"),
            ("4proxph", "5proxph"),
        )
    }
    assert not pairs(model) & proxph
    assert proxph <= pairs(unfixed)


def test_neutral_pose_has_no_hand_contacts(spec: mujoco.MjSpec) -> None:
    """No hand-hand contact (within the 2 mm pair margin) at ``qpos0``; myo_sim's
    proximal-phalanx radii would overlap."""
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert _hand_contacts(m, d) == []
    bad = spec.copy()
    for stem in af.proxy_radii():
        for side in SIDES:
            g = bad.geom(f"{stem}_{side}")
            g.size = [
                {"proxph3_coll": 0.009, "proxph4_coll": 0.0085}.get(stem, 0.008),
                *g.size[1:],
            ]
    mb = bad.compile()
    db = mujoco.MjData(mb)
    mujoco.mj_forward(mb, db)
    pen = {frozenset(c[:2]) for c in _hand_contacts(mb, db) if c[2] < 0}
    assert frozenset(("proxph3_coll_r", "proxph4_coll_r")) in pen


# ------------------------------------------------------------------ scenarios


@pytest.fixture(scope="module")
def scenarios() -> dict[str, hs.ScenarioResult]:
    return {s: hs.run_scenario(FINGERS, s) for s in SCENARIOS}


@pytest.mark.parametrize("name", SCENARIOS)
def test_scenario_penetration_and_buffers(
    scenarios: dict[str, hs.ScenarioResult], name: str
) -> None:
    r = scenarios[name]
    assert r.finite and not r.overflow, r
    assert r.pose_self_penetration < PENETRATION_LIMIT, r
    assert r.max_contacts < FINGERS.nconmax and r.max_constraints < FINGERS.njmax, r


def test_scenarios_make_hand_contacts(scenarios: dict[str, hs.ScenarioResult]) -> None:
    assert scenarios["fist"].max_hand_contacts > 0
    assert scenarios["pinch"].force > 0.0
    assert scenarios["floor"].force == pytest.approx(hs.FLOOR_PUSH, rel=0.1)


@pytest.mark.xfail(
    strict=True,
    reason="g94: with enable_fingers on the default body (wrist range and wraps, arm "
    "inertia) the pinch scenario makes 0 N; it pinches without those fixes",
)
def test_default_body_pinches() -> None:
    assert hs.run_scenario(DEFAULT_FINGERS, "pinch").force > 0.0


def test_pinch_needs_hand_self_collision() -> None:
    """With the pass off the thumb passes through the index: no pinch force."""
    assert hs.run_scenario(UNFIXED, "pinch").force == 0.0


def test_grip_and_key_pinch_are_measured() -> None:
    """Reported against Mathiowetz et al. (1985); the muscles are not rescaled.

    The key pinch reads 0 N: without adductor pollicis and FPB the thumb (FPL,
    OP) curls into the palm under the held index instead of onto its side.
    """
    rep = hs.strength_report(FINGERS)
    print(json.dumps({k: v for k, v in rep.items() if not k.endswith("result")}))
    finger, palm = rep["grip_halves_n"]["r"]
    assert finger > 0.0 and palm > 0.0
    assert rep["grip_per_side_n"]["r"] == pytest.approx(np.mean([finger, palm]))
    assert rep["key_pinch_n"] >= 0.0
    assert rep["grip_result"]["pose_self_penetration"] < PENETRATION_LIMIT
