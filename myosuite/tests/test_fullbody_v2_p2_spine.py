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
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
from myosuite.core.fullbody_v2.symmetry import check_symmetry
from myosuite.tests.support.fullbody_v2_fixes import without_fixes

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

LUMPED = without_fixes()
"""The default without its anatomy fixes, with myo_sim's lumbar spine and muscle paths:
the base the flexible spine replaces and Christophy's arms are compared on."""
SPINE = dataclasses.replace(LUMPED, enable_flexible_spine=True)
COUPLED = dataclasses.replace(SPINE, spine_compliant_axes=())
COUPLED_LIG = dataclasses.replace(COUPLED, spine_ligaments=True)
FLEX_FE = dataclasses.replace(SPINE, spine_compliant_axes=("FE",))
WRAP = dataclasses.replace(SPINE, spine_wrap_body=True)
COUPLED_WRAP = dataclasses.replace(COUPLED, spine_wrap_body=True)
FIXED = dataclasses.replace(LUMPED, fix_lumbar_range=True)

YAMAMOTO_10NM = {
    "L1_L2": (5.8, 4.3, 2.3, 4.9),
    "L2_L3": (6.5, 4.3, 2.6, 7.0),
    "L3_L4": (7.5, 3.7, 2.6, 5.7),
    "L4_L5": (8.9, 5.8, 2.2, 5.7),
    "L5_S1": (10.0, 7.8, 1.4, 5.5),
}
"""Yamamoto et al. 1989 (Spine 14:1256) ROM [deg] at 10 N m: flexion, extension,
axial rotation (one side), lateral bending (one side)."""

REF_REL = "opensim_models/derived/christophy2012_lumbar_c210"
REF = biomech_refs_root() / REF_REL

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


def test_lumped_build_does_not_run_the_pass() -> None:
    cfg = LUMPED
    assert not FullbodyV2SpecConfig().enable_flexible_spine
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
        dataclasses.replace(SPINE, **kwargs)


def test_thoracic_needs_flexible_spine() -> None:
    with pytest.raises(ValueError, match="enable_flexible_spine"):
        dataclasses.replace(LUMPED, spine_thoracic=True)
    assert dataclasses.replace(SPINE, spine_thoracic=True)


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


@pytest.mark.biomech_refs(f"{REF_REL}/coordinate_map_myo_sim.json")
def test_rhythm_matches_christophy_coordinate_map() -> None:
    path = REF / "coordinate_map_myo_sim.json"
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


def test_fix_lumbar_range_excludes_the_flexible_spine() -> None:
    with pytest.raises(ValueError, match="fix_lumbar_range"):
        FullbodyV2SpecConfig(fix_lumbar_range=True, enable_flexible_spine=True)


@pytest.fixture(scope="module")
def fixed() -> mujoco.MjModel:
    return _model(FIXED)


def test_fix_lumbar_range_keeps_the_lumped_structure(fixed: mujoco.MjModel) -> None:
    base = _model(LUMPED)
    for field in ("nq", "nv", "nu", "na", "njnt", "neq", "ntendon", "nsensor"):
        assert getattr(fixed, field) == getattr(base, field), field
    for kind in ("joint", "actuator", "sensor"):
        n = getattr(base, f"n{kind}" if kind != "joint" else "njnt")
        names = [getattr(base, kind)(i).name for i in range(n)]
        assert [getattr(fixed, kind)(i).name for i in range(n)] == names, kind
    # Abs_r3_con is re-created by the pass, so only the set of equalities is kept.
    assert {fixed.eq(e).name for e in range(fixed.neq)} == {
        base.eq(e).name for e in range(base.neq)
    }


@pytest.mark.parametrize("axis", AXES)
def test_fix_lumbar_range_has_the_coupled_flexible_kinematics(
    fixed: mujoco.MjModel, coupled: mujoco.MjModel, axis: str
) -> None:
    """Ranges and couplings are those of the reconciled coupled spine."""
    for j in (*asp.level_joints(axis), "Abs_r3"):
        np.testing.assert_allclose(
            fixed.jnt_range[fixed.joint(j).id], coupled.jnt_range[coupled.joint(j).id]
        )
    for name in [asp.coupling_name(lv, axis) for lv in LEVELS[:-1]] + ["Abs_r3_con"]:
        np.testing.assert_allclose(fixed.eq(name).data, coupled.eq(name).data)


def test_fix_lumbar_range_levels_have_the_compliant_springs(
    fixed: mujoco.MjModel,
) -> None:
    for axis in AXES:
        for lv in LEVELS:
            j = fixed.joint(asp.level_joint(lv, axis)).id
            k1, k2, k3 = (k.value for k in P.stiffness[axis][lv])
            assert fixed.jnt_stiffness[j] == pytest.approx(k1)
            np.testing.assert_allclose(fixed.jnt_stiffnesspoly[j][:2], [k2, k3])
            assert fixed.qpos_spring[fixed.jnt_qposadr[j]] == 0.0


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

    for cfg in (COUPLED_LIG, WRAP, FIXED):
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
    "cfg",
    [COUPLED_LIG, FLEX_FE, WRAP, FIXED],
    ids=["coupled_lig", "flex_fe", "full_wrap", "fixed"],
)
def test_symmetry(cfg: FullbodyV2SpecConfig) -> None:
    check_symmetry(_model(cfg))


# ------------------------------------------------------------- dynamics


@pytest.mark.parametrize(
    "cfg", [COUPLED, SPINE, FIXED], ids=["coupled", "compliant", "fixed"]
)
def test_passive_drop_is_stable(cfg: FullbodyV2SpecConfig) -> None:
    from myosuite.biomechanics.fullbody_parity import rollout_stats

    s = rollout_stats(_model(cfg), duration=1.0, excitation="none")
    assert s["stable"], s
    assert s["eq_resid_max_m"] < 1e-4


# ---------------------------------------------------- Christophy moment arms


def _christophy_rows(coordinate: str) -> list[dict]:
    path = REF / "moment_arms.csv"
    with path.open() as f:
        return [
            r
            for r in csv.DictReader(f)
            if r["pose_id"] == "default" and r["coordinate"] == coordinate
        ]


KNOWN_GEOMETRY = ("EO1_", "EO2_", "EO3_", "EO4_", "IO1_", "IO2_", "IO3_", "LTpT_T12_l")
"""Muscles whose myo_sim path differs from Lumbar_C_210 whatever the kinematics
(EO1-4/IO1-3 paths; LTpT_T12_l is on the right side in the .osim and mirrored by P0.2)."""


@pytest.mark.biomech_refs(f"{REF_REL}/moment_arms.csv")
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


# ------------------------------------------------------------- thoracic joint

THORACIC = dataclasses.replace(SPINE, spine_thoracic=True)
THORACIC_COUPLED = dataclasses.replace(COUPLED, spine_thoracic=True)
T = P.thoracic

BRUNO_REL = "opensim_models/derived/bruno2015_thoracolumbar"
BRUNO = biomech_refs_root() / BRUNO_REL

LIEBSCH_ROM_2NM = {"FE": 10.5, "LB": 14.9, "AR": 20.4}
"""Liebsch et al. 2017 (PLoS ONE 12:e0178733, Table 1): T1-T12 range of motion
[deg] with intact rib cage under +-2 N m (full range)."""


@pytest.fixture(scope="module")
def thoracic() -> mujoco.MjModel:
    return _model(THORACIC)


def _actuator_lengths(m: mujoco.MjModel, d: mujoco.MjData, q: np.ndarray):
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_tendon(m, d)
    mujoco.mj_transmission(m, d)
    return d.actuator_length.copy()


def test_thoracic_split_never_runs_when_off(monkeypatch) -> None:
    """With the field off the thorax code is never reached, so the model is the
    one built before the field existed (digests compared in
    ``scripts/fullbody_v2/thoracic_validation.py --stage digest``)."""
    assert not FullbodyV2SpecConfig().spine_thoracic

    def boom(*_args) -> None:
        raise AssertionError("_split_thorax ran")

    monkeypatch.setattr(asp, "_split_thorax", boom)
    for cfg in (SPINE, COUPLED_LIG, WRAP):
        assert build_fullbody_v2_spec(cfg).body(asp.LOWER_BODY) is None
    with pytest.raises(AssertionError, match="_split_thorax ran"):
        build_fullbody_v2_spec(THORACIC)


def test_thoracic_split_inertia_conserves_mass_com_inertia() -> None:
    rng = np.random.default_rng(0)
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    inertia = rot @ np.diag([0.132, 0.12, 0.1]) @ rot.T  # myo_sim torso, rotated
    com = rng.normal(size=3)
    lo, hi = asp.split_inertia(14.9, com, inertia, 0.5025)
    m = lo[0] + hi[0]
    c = (lo[0] * lo[1] + hi[0] * hi[1]) / m
    total = np.zeros((3, 3))
    for mass, ci, ii in (lo, hi):
        d = ci - c
        total += ii + mass * (d @ d * np.eye(3) - np.outer(d, d))
        w = np.sort(np.linalg.eigvalsh(ii))
        assert w[0] > 0 and w[0] + w[1] >= w[2] - 1e-12
    assert lo[0] == pytest.approx(0.5025 * 14.9, abs=1e-12)
    assert m == pytest.approx(14.9, abs=1e-12)
    np.testing.assert_allclose(c, com, atol=1e-12)
    np.testing.assert_allclose(total, inertia, atol=1e-12)
    assert lo[1][1] < hi[1][1]


@pytest.mark.parametrize("cfg", [SPINE, COUPLED], ids=["compliant", "coupled"])
def test_thoracic_split_keeps_the_neutral_pose(cfg: FullbodyV2SpecConfig) -> None:
    """At ``qpos0`` every named site and geom keeps its world pose; total mass,
    COM, whole-body (root) inertia, tendon lengths and contact pairs unchanged."""
    off = _model(cfg)
    on = _model(dataclasses.replace(cfg, spine_thoracic=True))
    da, db = mujoco.MjData(off), mujoco.MjData(on)
    mujoco.mj_forward(off, da)
    mujoco.mj_forward(on, db)
    assert (on.nv, on.nbody) == (off.nv + 3, off.nbody + 1)
    for kind in ("site", "geom"):
        names = [getattr(off, kind)(i).name for i in range(getattr(off, "n" + kind))]
        assert sorted(names) == sorted(
            getattr(on, kind)(i).name for i in range(getattr(on, "n" + kind))
        )
        for i, name in enumerate(names):
            if not name:
                continue
            j = getattr(on, kind)(name).id
            for f in ("xpos", "xmat"):
                np.testing.assert_allclose(
                    getattr(db, f"{kind}_{f}")[j],
                    getattr(da, f"{kind}_{f}")[i],
                    atol=1e-10,
                    err_msg=f"{kind} {name}",
                )
    ma, mb = np.zeros((off.nv, off.nv)), np.zeros((on.nv, on.nv))
    mujoco.mj_fullM(off, da, ma)
    mujoco.mj_fullM(on, db, mb)
    assert on.body_subtreemass[1] == pytest.approx(off.body_subtreemass[1], abs=1e-12)
    np.testing.assert_allclose(db.subtree_com[1], da.subtree_com[1], atol=1e-12)
    np.testing.assert_allclose(mb[:6, :6], ma[:6, :6], atol=1e-10)
    np.testing.assert_allclose(db.ten_length, da.ten_length, atol=1e-12)

    def pairs(m: mujoco.MjModel) -> set[frozenset[str]]:
        g1, g2 = m.pair_geom1, m.pair_geom2
        return {
            frozenset((m.geom(g1[p]).name, m.geom(g2[p]).name)) for p in range(m.npair)
        }

    assert pairs(on) == pairs(off)


def test_thoracic_joint_parameters(thoracic: mujoco.MjModel) -> None:
    m = thoracic
    torso, lower = m.body(asp.UPPER_BODY).id, m.body(asp.LOWER_BODY).id
    lumbar1 = m.body("lumbar1").id
    assert m.body_parentid[torso] == lumbar1 == m.body_parentid[lower]
    assert m.body_jntnum[lower] == 0
    coupled = {int(m.eq_obj1id[e]) for e in range(m.neq)} | {
        int(m.eq_obj2id[e]) for e in range(m.neq)
    }
    for axis in AXES:
        j = m.joint(asp.THORACIC_JOINTS[axis]).id
        assert m.jnt_bodyid[j] == torso and j not in coupled
        np.testing.assert_allclose(m.jnt_pos[j], T.center())
        np.testing.assert_allclose(m.jnt_axis[j], asp.AXIS_VECTORS[axis])
        np.testing.assert_allclose(m.jnt_range[j], T.range_of(axis))
        assert m.jnt_stiffness[j] == pytest.approx(T.stiffness[axis].value)
        assert m.dof_damping[m.jnt_dofadr[j]] == pytest.approx(T.damping[axis].value)
        assert m.qpos_spring[m.jnt_qposadr[j]] == 0.0
        assert T.range_of(axis)[0] < 0 < T.range_of(axis)[1]
    for c in (*T.joint_center, T.lower_mass_fraction, *T.stiffness.values()):
        assert c.citation and c.status in lp.STATUSES
    assert m.body_mass[lower] / (m.body_mass[lower] + m.body_mass[torso]) == (
        pytest.approx(T.lower_mass_fraction.value)
    )
    # both bodies share the torso frame: lower COM below the joint, upper above
    y = T.center()[1]
    assert m.body_ipos[lower][1] < y - 0.04 and m.body_ipos[torso][1] > y + 0.04


def _bruno_half(body: str) -> str | None:
    import re

    if body == "sternum":
        return "upper"
    match = re.match(r"(thoracic|rib)(\d+)", body)
    if match is None:
        return None
    return "upper" if int(match.group(2)) <= 7 else "lower"


@pytest.mark.biomech_refs(f"{BRUNO_REL}/path_points.csv")
def test_thoracic_attachments_match_bruno(thoracic: mujoco.MjModel) -> None:
    """Thorax path points of muscles both models share lie on the half of Bruno
    et al. 2015's vertebra/rib (path order when the counts match, else the
    insertion)."""
    path = BRUNO / "path_points.csv"
    bruno: dict[str, list[str]] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if _bruno_half(r["body"]):
                bruno.setdefault(r["muscle"], []).append(r["body"])
    m = thoracic
    halves = {m.body(asp.UPPER_BODY).id: "upper", m.body(asp.LOWER_BODY).id: "lower"}
    site = int(mujoco.mjtWrap.mjWRAP_SITE)
    checked = 0
    for a in range(m.nu):
        ref = bruno.get(m.actuator(a).name.replace(".", "_"), [])
        t = int(m.actuator_trnid[a, 0])
        sites = [
            int(m.wrap_objid[w])
            for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t])
            if int(m.wrap_type[w]) == site
            and int(m.site_bodyid[m.wrap_objid[w]]) in halves
        ]
        if not ref or not sites:
            continue
        pairs = zip(sites, ref) if len(ref) == len(sites) else [(sites[-1], ref[-1])]
        for s, b in pairs:
            got = halves[int(m.site_bodyid[s])]
            assert got == _bruno_half(b), (m.site(s).name, b)
            checked += 1
    assert checked >= 20


@pytest.mark.biomech_refs(f"{BRUNO_REL}/moment_arms.csv")
def test_thoracic_moment_arms_against_bruno(thoracic: mujoco.MjModel) -> None:
    """``-dL/dq`` about ``T7_T8_*`` at 0 against Bruno et al. 2015's OpenSim moment
    arms. FE: same sign for every shared muscle, correlation > 0.99, ours 40-90%
    of Bruno's (measured median ~0.6). LB: correlation > 0.7 (myo_sim's
    rect_abd_r insertion lies across the midline)."""
    path = BRUNO / "moment_arms.csv"
    ref = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            c = r["coordinate"]
            if c.startswith("T7_T8_") and abs(float(r["angle_rad"])) < 1e-9:
                ref[(r["muscle"], c[-2:])] = float(r["moment_arm_m"])
    m = thoracic
    d = mujoco.MjData(m)
    h = 1e-5
    for axis, corr_min in (("FE", 0.99), ("LB", 0.7)):
        dq = np.zeros(m.nq)
        dq[_qadr(m, asp.THORACIC_JOINTS[axis])] = h
        r = -(
            _actuator_lengths(m, d, m.qpos0 + dq)
            - _actuator_lengths(m, d, m.qpos0 - dq)
        ) / (2 * h)
        keys = [(m.actuator(a).name.replace(".", "_"), axis) for a in range(m.nu)]
        idx = [a for a, k in enumerate(keys) if k in ref]
        ours, theirs = r[idx], np.array([ref[keys[a]] for a in idx])
        assert len(idx) >= 30
        assert np.corrcoef(ours, theirs)[0, 1] > corr_min
        if axis == "FE":
            assert (np.sign(ours) == np.sign(theirs)).all()
            assert 0.4 < np.median(ours / theirs) < 0.9


@pytest.mark.parametrize("axis", AXES)
def test_thoracic_path_lengths_are_continuous(
    thoracic: mujoco.MjModel, axis: str
) -> None:
    """Steps of range/400 change every path length by < 1 mm (measured < 0.2 mm);
    a wrap side site on the wrong body would flip a wrap and jump."""
    m = thoracic
    d = mujoco.MjData(m)
    adr = _qadr(m, asp.THORACIC_JOINTS[axis])
    lengths = []
    for v in np.linspace(*T.range_of(axis), 401):
        q = m.qpos0.copy()
        q[adr] = v
        lengths.append(_actuator_lengths(m, d, q))
    steps = np.abs(np.diff(np.array(lengths), axis=0))
    assert steps.max() < 1e-3, m.actuator(int(np.argmax(steps.max(axis=0)))).name


def _thoracic_pure_moment(
    m: mujoco.MjModel, axis: str, moment: float
) -> tuple[float, float]:
    """(lumbar total, thoracic) angle [rad] under a pure moment on the upper thorax:
    springs only, sacrum fixed."""
    from scipy.optimize import fsolve

    joints = [asp.level_joint(lv, a) for a in AXES for lv in LEVELS] + list(
        asp.THORACIC_JOINTS.values()
    )
    qadr = np.array([_qadr(m, j) for j in joints])
    dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in joints])
    d = mujoco.MjData(m)
    b = m.body(asp.UPPER_BODY).id
    mujoco.mj_forward(m, d)
    col = {"FE": 2, "LB": 0, "AR": 1}[axis]
    tau = moment * d.xmat[b].reshape(3, 3)[:, col]
    jr = np.zeros((3, m.nv))

    def resid(x: np.ndarray) -> np.ndarray:
        d.qpos[:] = m.qpos0
        d.qpos[qadr] = x
        mujoco.mj_forward(m, d)
        mujoco.mj_jacBody(m, d, None, jr, b)
        return (d.qfrc_spring + jr.T @ tau)[dadr]

    x = fsolve(resid, np.zeros(len(joints)), xtol=1e-12)
    assert np.abs(resid(x)).max() < 1e-8
    lumbar = sum(x[joints.index(asp.level_joint(lv, axis))] for lv in LEVELS)
    return lumbar, x[joints.index(asp.THORACIC_JOINTS[axis])]


@pytest.mark.parametrize("axis", AXES)
def test_thoracic_pure_moment_reproduces_liebsch(
    thoracic: mujoco.MjModel, axis: str
) -> None:
    """At +-2 N m the lumped joint turns by half of Liebsch et al.'s T1-T12 range
    (within 3%: the fixed world moment loses a little to the lumbar rotation). In
    axial rotation the lumbar spine takes 10-30% of the thoracolumbar total
    (Fujii et al. 2007: 17%)."""
    for sign in (-1.0, 1.0):
        lumbar, thor = _thoracic_pure_moment(thoracic, axis, sign * 2.0)
        expected = sign * np.radians(LIEBSCH_ROM_2NM[axis] / 2)
        assert thor == pytest.approx(expected, rel=0.03)
        if axis == "AR":
            assert 0.1 < lumbar / (lumbar + thor) < 0.3


@pytest.mark.parametrize(
    "cfg", [THORACIC, THORACIC_COUPLED], ids=["compliant", "coupled"]
)
def test_thoracic_passive_drop_is_stable(cfg: FullbodyV2SpecConfig) -> None:
    from myosuite.biomechanics.fullbody_parity import rollout_stats

    s = rollout_stats(_model(cfg), duration=1.0, excitation="none")
    assert s["stable"], s
    assert s["eq_resid_max_m"] < 1e-4


def test_thoracic_symmetry_and_idempotence() -> None:
    cfg = dataclasses.replace(THORACIC, spine_wrap_body=True)
    check_symmetry(_model(cfg))
    spec = build_fullbody_v2_spec(cfg)
    a = spec.compile()
    asp.apply(spec, cfg)
    b = spec.compile()
    assert (a.nbody, a.njnt, a.ngeom, a.nsite) == (b.nbody, b.njnt, b.ngeom, b.nsite)
    for field in (
        "jnt_range",
        "jnt_stiffness",
        "body_mass",
        "body_inertia",
        "site_pos",
    ):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def test_thoracic_mimic_task_builds_and_steps(tmp_path: Path) -> None:
    """``myoMimicFullbodyV2-v0`` on the thoracic body, on a clip that holds the
    thoracic joint at neutral (no fitted clip has thoracic data, and the
    kinematic fingerprint rejects v2 clips)."""
    from myosuite import make_env
    from myosuite.core.config import EnvConfig
    from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_V2_ENV_ID
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        compiled_body,
        kinematic_fingerprint,
        resolve_model,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip

    name = resolve_model("myofullbody_v2", THORACIC)
    assert kinematic_fingerprint(name) != kinematic_fingerprint(
        resolve_model("myofullbody_v2", SPINE)
    )
    m = compiled_body(name)
    clip = tmp_path / "clip.npz"
    write_synthetic_clip(clip, m, 1.5, 1.0, 0.3, 0, model_name=name)
    data = dict(np.load(clip, allow_pickle=False))
    for adr in asp.thoracic_qpos_addresses(m).values():
        data["qpos"][:, adr] = 0.0
    np.savez(clip, **data)
    tk = {"overrides": {"motion.clips": str(clip)}, "body": THORACIC}
    env = make_env(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk))
    u = env.unwrapped
    assert set(asp.THORACIC_JOINTS.values()) <= set(u.info.indep_names)
    obs, _ = env.reset(seed=0)
    for _ in range(5):
        obs, rew, *_ = env.step(np.full(u.action_space.shape, 0.1))
    assert np.isfinite(obs).all() and np.isfinite(rew)
    env.close()
