"""P2.11 lumbar spine pass: rhythm, ranges, compliant levels, wrap body, ligaments."""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import anatomy_spine as asp
from myosuite.core.fullbody_v2.builder import enabled_passes
from myosuite.core.fullbody_v2.data import ligament_params as lp
from myosuite.core.fullbody_v2.data.spine_params import (
    AXES,
    LEVELS,
    load_spine_params,
)
from myosuite.core.fullbody_v2.symmetry import check_symmetry

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

SPINE = FullbodyV2SpecConfig(enable_flexible_spine=True)
COUPLED = dataclasses.replace(SPINE, spine_compliant_axes=())
COUPLED_LIG = dataclasses.replace(COUPLED, spine_ligaments=True)
FLEX_FE = dataclasses.replace(SPINE, spine_compliant_axes=("FE",))
WRAP = dataclasses.replace(SPINE, spine_wrap_body=True)
COUPLED_WRAP = dataclasses.replace(COUPLED, spine_wrap_body=True)

YAMAMOTO_10NM = {
    "L1_L2": (5.8, 4.3, 2.3, 4.9),
    "L2_L3": (6.5, 4.3, 2.6, 7.0),
    "L3_L4": (7.5, 3.7, 2.6, 5.7),
    "L4_L5": (8.9, 5.8, 2.2, 5.7),
    "L5_S1": (10.0, 7.8, 1.4, 5.5),
}
"""Yamamoto et al. 1989 (Spine 14:1256) ROM [deg] at 10 N m: flexion, extension,
axial rotation (one side), lateral bending (one side)."""

REF = Path(
    "$MYOSUITE_BIOMECH_REFS/opensim_models/"
    "derived/christophy2012_lumbar_c210"
)

P = load_spine_params()


def _model(cfg: FullbodyV2SpecConfig) -> mujoco.MjModel:
    return build_fullbody_v2_spec(cfg).compile()


@pytest.fixture(scope="module")
def coupled() -> mujoco.MjModel:
    return _model(COUPLED)


@pytest.fixture(scope="module")
def compliant() -> mujoco.MjModel:
    return _model(SPINE)


def _qadr(m: mujoco.MjModel, joint: str) -> int:
    return int(m.jnt_qposadr[m.joint(joint).id])


# --------------------------------------------------------------------- config


def test_default_build_does_not_run_the_pass() -> None:
    cfg = FullbodyV2SpecConfig()
    assert not cfg.enable_flexible_spine
    assert "anatomy_spine" not in {e.module for e, _ in enabled_passes(cfg)}
    other = dataclasses.replace(cfg, spine_compliant_axes=(), spine_wrap_body=True)
    a, b = _model(cfg), _model(other)
    assert (a.nq, a.nv, a.neq, a.ntendon) == (b.nq, b.nv, b.neq, b.ntendon)
    np.testing.assert_array_equal(a.jnt_range, b.jnt_range)
    np.testing.assert_array_equal(a.eq_data, b.eq_data)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spine_compliant_axes": ("FE", "XX")},
        {"spine_compliant_axes": ("FE", "FE")},
        {"spine_reconcile_kinematics": False},
        {
            "spine_reconcile_kinematics": False,
            "spine_compliant_axes": (),
            "spine_wrap_body": True,
        },
        {"spine_ligaments": True},
        {"spine_ligaments": True, "spine_compliant_axes": ("FE",)},
    ],
)
def test_invalid_spine_configs_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        FullbodyV2SpecConfig(enable_flexible_spine=True, **kwargs)


# ----------------------------------------------------------------------- data


def test_params_are_cited_and_consistent() -> None:
    for axis in AXES:
        assert sum(P.share(axis, lv) for lv in LEVELS) == pytest.approx(1.0, abs=1e-12)
        lo, hi = P.range_of(axis)
        assert lo < 0 < hi
        for lv in LEVELS:
            records = [
                P.rhythm[axis][lv],
                *P.stiffness[axis][lv],
                P.damping[axis][lv],
                *P.compliant_range[axis][lv],
            ]
            for c in records:
                assert c.citation and c.status in lp.STATUSES
            k1, k2, k3 = (k.value for k in P.stiffness[axis][lv])
            # Monotonic spring: dM/dq = k1 + 2 k2 q + 3 k3 q^2 > 0 for every q.
            assert k1 > 0 and k3 >= 0 and k2**2 < 3 * k1 * k3 + 1e-12
    assert P.segment_range_margin.value >= 1.0


def test_rhythm_matches_myo_sim_slopes() -> None:
    """myo_sim's dependent couplings carry Christophy's slopes, so share_i x scale
    is myo_sim's coefficient (rounded to its 4 significant digits)."""
    for axis in AXES:
        scale = P.source_coordinate_scale[axis].value
        for lv in LEVELS[:-1]:
            base = asp.BASE_COUPLINGS[asp.coupling_name(lv, axis)]
            assert P.share(axis, lv) * scale == pytest.approx(base, abs=6e-5)
    assert P.abdomen_ratio.value == pytest.approx(
        asp.BASE_COUPLINGS["Abs_r3_con"], abs=1e-4
    )


def test_rhythm_matches_christophy_coordinate_map() -> None:
    path = REF / "coordinate_map_myo_sim.json"
    if not path.exists():
        pytest.skip("OpenSim reference tables not available")
    recipe = json.loads(path.read_text())["pose_recipe"]
    names = {"FE": "flex_extension", "LB": "lat_bending", "AR": "axial_rotation"}
    for axis, coord in names.items():
        joints = recipe[coord]["myo_sim_joints"]
        for lv in LEVELS:
            slope = joints[asp.level_joint(lv, axis)]
            assert asp.source_total(axis, 1.0) * P.share(axis, lv) == pytest.approx(
                slope, rel=1e-5
            )
    assert P.abdomen_ratio.value == pytest.approx(
        recipe["flex_extension"]["myo_sim_joints"]["Abs_r3"], rel=1e-5
    )


# -------------------------------------------------------------- kinematics


@pytest.mark.parametrize("axis", AXES)
def test_coupled_levels_follow_the_rhythm(coupled: mujoco.MjModel, axis: str) -> None:
    r5 = P.share(axis, "L5_S1")
    for total in np.linspace(*P.range_of(axis), 7):
        q = lp.coupled_qpos(coupled, {asp.MASTER_JOINTS[axis]: r5 * total})
        assert asp.total_angle(coupled, q, axis) == pytest.approx(total, abs=1e-9)
        for name, value in asp.rhythm_pose(coupled, axis, float(total)).items():
            assert q[_qadr(coupled, name)] == pytest.approx(value, abs=1e-9)


@pytest.mark.parametrize("axis", AXES)
def test_ranges_are_consistent(coupled: mujoco.MjModel, axis: str) -> None:
    """The driver's range is its share of the total range; every coupled level's
    range contains what the driver's range maps to (no limit-coupling fight)."""
    lo, hi = P.range_of(axis)
    master = coupled.joint(asp.MASTER_JOINTS[axis]).id
    r5 = P.share(axis, "L5_S1")
    np.testing.assert_allclose(coupled.jnt_range[master], [r5 * lo, r5 * hi])
    for lv in LEVELS[:-1]:
        j = coupled.joint(asp.level_joint(lv, axis)).id
        s = P.share(axis, lv)
        assert coupled.jnt_range[j, 0] < s * lo and coupled.jnt_range[j, 1] > s * hi


def test_compliant_levels_have_springs_and_no_couplings(
    compliant: mujoco.MjModel,
) -> None:
    coupled_ids = {
        int(compliant.eq_obj1id[e])
        for e in range(compliant.neq)
        if int(compliant.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT)
    }
    for axis in AXES:
        for lv in LEVELS:
            j = compliant.joint(asp.level_joint(lv, axis)).id
            assert j not in coupled_ids
            k1, k2, k3 = (k.value for k in P.stiffness[axis][lv])
            assert compliant.jnt_stiffness[j] == pytest.approx(k1)
            np.testing.assert_allclose(compliant.jnt_stiffnesspoly[j][:2], [k2, k3])
            dof = compliant.jnt_dofadr[j]
            assert compliant.dof_damping[dof] == pytest.approx(
                P.damping[axis][lv].value
            )


def test_flexion_only_variant_keeps_other_axes_coupled() -> None:
    m = _model(FLEX_FE)
    names = {m.eq(e).name for e in range(m.neq)}
    for lv in LEVELS[:-1]:
        assert asp.coupling_name(lv, "FE") not in names
        assert asp.coupling_name(lv, "LB") in names
        assert asp.coupling_name(lv, "AR") in names


def _equality_residual(m: mujoco.MjModel, qpos: np.ndarray, name: str) -> float:
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    eq = m.eq(name).id
    rows = np.flatnonzero(
        (d.efc_type[: d.nefc] == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY))
        & (d.efc_id[: d.nefc] == eq)
    )
    return float(np.abs(d.efc_pos[rows]).max())


@pytest.mark.parametrize("cfg", [COUPLED_WRAP, WRAP], ids=["coupled", "compliant"])
def test_followers_track_total_flexion(cfg: FullbodyV2SpecConfig) -> None:
    """``Abs_r3`` and the wrap body follow the total flexion (joint or tendon equality)."""
    m = _model(cfg)
    total = np.radians(-40.0)
    q = asp.rhythm_qpos(m, "FE", total)
    for name in ("Abs_r3_con", "LB_wrapjnt_r3_con", "LB_wrapjnt_t1_con"):
        assert _equality_residual(m, q, name) < 1e-9
    assert q[_qadr(m, "LB_wrapjnt_r3")] == pytest.approx(0.6 * total)
    q[_qadr(m, "Abs_r3")] += 0.01
    assert _equality_residual(m, q, "Abs_r3_con") == pytest.approx(0.01, abs=1e-9)


def test_wrap_body_carries_the_cylinder() -> None:
    m = _model(WRAP)
    body = m.body(asp.WRAP_BODY).id
    assert m.body_parentid[body] == m.body("sacrum").id
    g = m.geom(asp.WRAP_GEOM).id
    assert m.geom_bodyid[g] == body
    np.testing.assert_allclose(
        m.geom_pos[g], [c.value for c in P.wrap_cylinder_pos], atol=1e-12
    )
    sides = [
        m.site(s).id
        for s in range(m.nsite)
        if m.site(s).name.startswith("back_cylinder_s_")
    ]
    assert len(sides) == 14
    assert all(m.site_bodyid[s] == body for s in sides)


def test_pass_is_idempotent() -> None:
    from myosuite.core.fullbody_v2 import anatomy_spine

    for cfg in (COUPLED_LIG, WRAP):
        spec = build_fullbody_v2_spec(cfg)
        a = spec.compile()
        anatomy_spine.apply(spec, cfg)
        b = spec.compile()
        assert (a.nbody, a.njnt, a.neq, a.ntendon, a.nsite) == (
            b.nbody,
            b.njnt,
            b.neq,
            b.ntendon,
            b.nsite,
        )
        for field in (
            "jnt_range",
            "jnt_stiffness",
            "eq_data",
            "dof_damping",
            "tendon_lengthspring",
            "geom_pos",
        ):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


# ----------------------------------------------------------- pure moments


def _pure_moment(m: mujoco.MjModel, axis: str, moment: float) -> dict[str, float]:
    """Level angles [deg] under a pure moment on L1, sacrum fixed, no gravity or muscles."""
    from scipy.optimize import fsolve

    joints = [asp.level_joint(lv, a) for a in AXES for lv in LEVELS]
    qadr = np.array([_qadr(m, j) for j in joints])
    dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in joints])
    d = mujoco.MjData(m)
    b = m.body("lumbar1").id
    mujoco.mj_forward(m, d)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, d.xquat[b])
    tau = moment * rot.reshape(3, 3)[:, {"FE": 2, "LB": 0, "AR": 1}[axis]]
    jr = np.zeros((3, m.nv))

    def resid(x: np.ndarray) -> np.ndarray:
        d.qpos[:] = m.qpos0
        d.qpos[qadr] = x
        mujoco.mj_forward(m, d)
        mujoco.mj_jacBody(m, d, None, jr, b)
        return (d.qfrc_spring + jr.T @ tau)[dadr]

    x = fsolve(resid, np.zeros(len(joints)), xtol=1e-12)
    assert np.abs(resid(x)).max() < 1e-8
    return {
        lv: float(np.degrees(x[joints.index(asp.level_joint(lv, axis))]))
        for lv in LEVELS
    }


@pytest.mark.parametrize(
    ("axis", "moment", "column"),
    [("FE", -10.0, 0), ("FE", 10.0, 1), ("AR", 10.0, 2), ("LB", 10.0, 3)],
)
def test_pure_moment_reproduces_yamamoto(
    compliant: mujoco.MjModel, axis: str, moment: float, column: int
) -> None:
    """At 10 N m each level rotates by Yamamoto et al.'s ROM, inside its limits.

    The springs are fitted to these points, so this checks the implementation
    (spring sign, polynomial, axes, series loading), not the data."""
    m = compliant
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_GRAVITY) | int(
        mujoco.mjtDisableBit.mjDSBL_ACTUATION
    )
    try:
        angles = _pure_moment(m, axis, moment)
    finally:
        m.opt.disableflags &= ~(
            int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)
            | int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
        )
    for lv, deg in angles.items():
        assert abs(deg) == pytest.approx(YAMAMOTO_10NM[lv][column], abs=0.02), lv
        assert np.sign(deg) == np.sign(moment)
        j = m.joint(asp.level_joint(lv, axis)).id
        lo, hi = np.degrees(m.jnt_range[j])
        assert lo < deg < hi, lv


# ------------------------------------------------------------- ligaments


def test_spine_ligaments() -> None:
    """ISL/SSL engage only past half the flexion range, stay below the SSL's
    lowest failure strain (Pintar et al. 1992: 70%), and are slack in extension."""
    m = _model(COUPLED_LIG)
    d = mujoco.MjData(m)
    by_name = {s.name: s for s in lp.LIGAMENTS}
    lo, hi = P.range_of("FE")
    assert set(P.ligaments) == {n for n in by_name if n.startswith(("ISL_", "SSL_"))}
    for name, slack in P.ligaments.items():
        s = by_name[name]
        assert s.group == "lumbar" and not s.enabled
        t = m.tendon("lig_" + name).id
        np.testing.assert_allclose(m.tendon_lengthspring[t], [0.0, slack.value])

        def strain(total: float) -> float:
            d.qpos[:] = asp.rhythm_qpos(m, "FE", total)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_tendon(m, d)
            return float(d.ten_length[t] / slack.value - 1.0)

        assert strain(0.5 * lo) == pytest.approx(0.0, abs=1e-5)
        assert strain(0.45 * lo) < 0 < strain(lo) < 0.70
        assert strain(hi) < 0 and strain(0.0) < 0


# --------------------------------------------------------------- symmetry


@pytest.mark.parametrize(
    "cfg", [COUPLED_LIG, FLEX_FE, WRAP], ids=["coupled_lig", "flex_fe", "full_wrap"]
)
def test_symmetry(cfg: FullbodyV2SpecConfig) -> None:
    check_symmetry(_model(cfg))


# ------------------------------------------------------------- dynamics


@pytest.mark.parametrize("cfg", [COUPLED, SPINE], ids=["coupled", "compliant"])
def test_passive_drop_is_stable(cfg: FullbodyV2SpecConfig) -> None:
    from myosuite.biomechanics.fullbody_parity import rollout_stats

    s = rollout_stats(_model(cfg), duration=1.0, excitation="none")
    assert s["stable"], s
    assert s["eq_resid_max_m"] < 1e-4


# ---------------------------------------------------- Christophy moment arms


def _christophy_rows(coordinate: str) -> list[dict]:
    path = REF / "moment_arms.csv"
    if not path.exists():
        pytest.skip("OpenSim reference tables not available")
    with path.open() as f:
        return [
            r
            for r in csv.DictReader(f)
            if r["pose_id"] == "default" and r["coordinate"] == coordinate
        ]


KNOWN_GEOMETRY = ("EO1_", "EO2_", "EO3_", "EO4_", "IO1_", "IO2_", "IO3_", "LTpT_T12_l")
"""Muscles whose myo_sim path differs from Lumbar_C_210 whatever the kinematics
(EO1-4/IO1-3 paths; LTpT_T12_l is on the right side in the .osim and mirrored by P0.2)."""


@pytest.mark.parametrize(
    ("coordinate", "axis"),
    [("flex_extension", "FE"), ("lat_bending", "LB"), ("axial_rotation", "AR")],
)
def test_moment_arms_match_christophy(
    coupled: mujoco.MjModel, coordinate: str, axis: str
) -> None:
    """With the reconciled rhythm, the moment arm about Christophy's coordinate is
    ``-dL/dq`` along the driver ``share_L5S1 * scale * q``: median error < 0.5 mm."""
    rows = [
        r
        for r in _christophy_rows(coordinate)
        if not r["muscle"].startswith(KNOWN_GEOMETRY)
    ]
    m = coupled
    d = mujoco.MjData(m)
    r5 = P.share(axis, "L5_S1")
    h = 1e-4

    def lengths(q_source: float) -> np.ndarray:
        total = asp.source_total(axis, q_source)
        d.qpos[:] = lp.coupled_qpos(m, {asp.MASTER_JOINTS[axis]: r5 * total})
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_tendon(m, d)
        mujoco.mj_transmission(m, d)
        return d.actuator_length.copy()

    cache: dict[float, np.ndarray] = {}
    err = []
    for r in rows:
        a = float(r["angle_rad"])
        if a not in cache:
            cache[a] = -(lengths(a + h) - lengths(a - h)) / (2 * h)
        err.append(cache[a][m.actuator(r["muscle"]).id] - float(r["moment_arm_fd_m"]))
    err = np.abs(np.array(err))
    assert np.median(err) < 5e-4
