"""Articulated thoracic spine (``enable_thoracic_spine``) against its contract and in vivo data.

Gating references only (sources, samples and spreads in
:mod:`myosuite.biomechanics.trunk_neck_refs`). Every body is built from explicit
options through :func:`_config`: the anatomy checks gate on the elastic body
(``enable_elastic_muscles``) and are repeated on ``pre1214``, the default before
2026-12-14 (calibrated, anatomy fixes off).
"""

from __future__ import annotations

import dataclasses
from functools import cache

import mujoco
import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("elastic", "pre1214")
AXES = ("FE", "LB", "AR")
# "pre1214" is the default before 2026-12-14 (without_fixes: calibrated with
# ref_male_calf_elastic, anatomy fixes off), plus the lumbar and thoracic options under test.

TRUNK_FLEXION = pytest.mark.xfail(
    strict=True,
    reason="g76: thorax-to-pelvis flexion 92.3 deg (lumbar 71.6 on Troke 2005's skin-surface "
    "73 + thoracic 20.7) against Hajibozorgi 2016's 70.7 (T1-T12 20.5 + lumbar 50.2, "
    "tolerance 25 %): the lumbar range follows Troke, the IMU lumbar ranges are 50-55 deg",
)

STANDING_LOAD = pytest.mark.xfail(
    strict=True,
    reason="g76: standing L4-L5 compression 1999 N (elastic) and 1898 N (pre1214) against "
    "445-1000 N (582 and 662 N without the thoracic spine): no muscle has an extensor "
    "moment arm worth the name about T1-T6 (peak 0.6-4.6 N m per level against a gravity "
    "moment of 6-11 N m; LTpT_T1-T5 run straight from the chest wrap on T9), so static "
    "optimisation saturates the erector slips (activation 1) and the psoas balances them",
)
FLEXED_RATIO = pytest.mark.xfail(
    strict=True,
    reason="g76: flexed/standing L4-L5 load 2576/1999 = 1.29 (elastic) and 1884/1898 = 0.99 "
    "(pre1214) against >= 2 (Wilke, Rohlmann, Nachemson); the standing load is inflated by the "
    "saturated thoracic extensors (STANDING_LOAD)",
)
CALF_FLEXION = pytest.mark.xfail(
    strict=True,
    reason="g70/g76: pre1214 body trunk flexion 159.0 N m with and without the thoracic spine "
    "against Sheikhzadeh 2008's 120 +/- 37 (+1.05 SD): the lumbar moment arms are unchanged",
)


def _config(body: str, thoracic: bool = True, **extra: object):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    opts = {
        "fix_lumbar_range": True,
        "enable_thoracic_spine": thoracic,
        "enable_jrf_sensors": True,
        **extra,
    }
    if body == "elastic":
        return FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True, **opts)
    if body == "pre1214":
        from myosuite.tests.support.fullbody_v2_fixes import without_fixes  # noqa: PLC0415

        return without_fixes(**opts)
    raise ValueError(body)


@cache
def _spec(body: str, thoracic: bool = True):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body, thoracic))


@cache
def _model(body: str, thoracic: bool = True) -> mujoco.MjModel:
    return _spec(body, thoracic).copy().compile()


@cache
def _trunk_model(body: str, thoracic: bool = True) -> mujoco.MjModel:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    return tn.trunk_spec(_spec(body, thoracic), tn.is_trunk_body).compile()


def _forward(m: mujoco.MjModel) -> mujoco.MjData:
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return d


def _thoracic_range(m: mujoco.MjModel, axis: str, sign: int) -> float:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    out = tn.kinematic_range(
        m, axis, sign, master=ts.master_joint(axis), joints=ts.level_joints(axis)
    )
    return abs(out["total_deg"])


# ------------------------------------------------------------------ contract


def test_needs_fix_lumbar_range() -> None:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    with pytest.raises(ValueError, match="fix_lumbar_range"):
        FullbodyV2SpecConfig(fix_lumbar_range=False, fix_thoracic_erector_paths=False)


def test_off_builds_no_thoracic_levels() -> None:
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    assert not ts.has_thoracic_spine(_model("elastic", thoracic=False))
    assert ts.has_thoracic_spine(_model("elastic"))


@pytest.mark.parametrize("body", BODIES)
def test_neutral_pose_is_unchanged(body: str) -> None:
    """Every named site, geom and body keeps its world position at ``qpos0``;
    tendon lengths, sensors, whole-body mass, COM and root inertia are unchanged."""
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    off, on = _model(body, False), _model(body)
    da, db = _forward(off), _forward(on)
    for kind, pos in (("site", "site_xpos"), ("geom", "geom_xpos"), ("body", "xpos")):
        for i in range(getattr(off, "n" + kind)):
            name = getattr(off, kind)(i).name
            if not name or name == ts.RIB_CAGE_GEOM:
                continue
            j = getattr(on, kind)(name).id
            np.testing.assert_allclose(
                getattr(db, pos)[j], getattr(da, pos)[i], atol=1e-12, err_msg=name
            )
    np.testing.assert_allclose(db.ten_length, da.ten_length, atol=1e-12)
    assert [on.sensor(i).name for i in range(on.nsensor)] == [
        off.sensor(i).name for i in range(off.nsensor)
    ]
    # force and torque sensors read the falling body's dynamic reactions, which the
    # new joints change; every kinematic sensor must agree
    dynamic = {
        int(getattr(mujoco.mjtSensor, f"mjSENS_{k}"))
        for k in ("FORCE", "TORQUE", "ACCELEROMETER", "FRAMELINACC", "FRAMEANGACC")
    }
    for i in range(off.nsensor):
        if int(off.sensor_type[i]) in dynamic:
            continue
        a, n = off.sensor_adr[i], off.sensor_dim[i]
        np.testing.assert_allclose(
            db.sensordata[a : a + n],
            da.sensordata[a : a + n],
            atol=1e-9,
            err_msg=off.sensor(i).name,
        )
    assert on.body_subtreemass[1] == pytest.approx(off.body_subtreemass[1], abs=1e-9)
    np.testing.assert_allclose(db.subtree_com[1], da.subtree_com[1], atol=1e-12)
    ma, mb = np.zeros((off.nv, off.nv)), np.zeros((on.nv, on.nv))
    mujoco.mj_fullM(off, da, ma)
    mujoco.mj_fullM(on, db, mb)
    np.testing.assert_allclose(mb[:6, :6], ma[:6, :6], atol=1e-9)


@pytest.mark.parametrize("body", BODIES)
def test_neutral_contacts_are_unchanged(body: str) -> None:
    """The rib cage collision proxies stay with T1 and the shoulder girdle: the
    contacts at ``qpos0`` join the same geoms and bodies."""

    def contacts(m: mujoco.MjModel) -> set[tuple[str, str]]:
        d = _forward(m)
        return {
            tuple(sorted((m.geom(c.geom1).name, m.geom(c.geom2).name)))
            for c in d.contact[: d.ncon]
        } | {
            tuple(
                sorted(
                    (
                        m.body(m.geom_bodyid[c.geom1]).name,
                        m.body(m.geom_bodyid[c.geom2]).name,
                    )
                )
            )
            for c in d.contact[: d.ncon]
        }

    assert contacts(_model(body)) == contacts(_model(body, False))


@pytest.mark.parametrize("body", BODIES)
def test_lumbar_moment_arms_unchanged_at_neutral(body: str) -> None:
    from myosuite.core.fullbody_v2 import anatomy_spine as asp  # noqa: PLC0415

    off, on = _model(body, False), _model(body)
    da, db = _forward(off), _forward(on)

    def arms(m: mujoco.MjModel, d: mujoco.MjData, joint: str) -> np.ndarray:
        mom = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(
            mom, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
        )
        return mom[:, m.jnt_dofadr[m.joint(joint).id]]

    for axis in AXES:
        for joint in asp.level_joints(axis):
            np.testing.assert_allclose(
                arms(on, db, joint), arms(off, da, joint), atol=1e-12, err_msg=joint
            )


def test_mass_follows_the_trunk_slices() -> None:
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    off, on = _model("elastic", False), _model("elastic")
    shares = ts.load_thoracic_params().mass_shares()
    total = off.body(ts.TORSO).mass[0]
    for k in range(1, 13):
        assert on.body(ts.vertebra_body(k)).mass[0] == pytest.approx(
            shares[k] * total, rel=1e-9
        )


def test_levels_follow_the_measured_shares() -> None:
    """Coupled levels move by their segmental share; the master's limit is the
    total range, the others' sit the lumbar margin beyond their share."""
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415
    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    m = _model("elastic")
    p = ts.load_thoracic_params()
    for axis in AXES:
        q = m.qpos0.copy()
        q[m.jnt_qposadr[m.joint(ts.master_joint(axis)).id]] = 0.01
        project_joint_couplings(JointCouplings.from_model(m), q)
        total = ts.total_angle(m, q, axis)
        for lv, s in p.shares(axis).items():
            adr = m.jnt_qposadr[m.joint(ts.level_joint(lv, axis)).id]
            assert q[adr] / total == pytest.approx(s, rel=1e-9), (axis, lv)
        master = m.joint(ts.master_joint(axis)).id
        share = p.shares(axis)[p.master()]
        np.testing.assert_allclose(
            m.jnt_range[master] / share, p.range_of(axis), rtol=1e-9
        )


@pytest.mark.parametrize("body", BODIES)
def test_symmetry(body: str) -> None:
    from myosuite.core.fullbody_v2.symmetry import check_symmetry  # noqa: PLC0415

    check_symmetry(_model(body))


def test_pass_is_idempotent() -> None:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    cfg = _config("elastic")
    spec = build_fullbody_v2_spec(cfg)
    a = spec.copy().compile()
    ts.apply(spec, cfg)
    b = spec.compile()
    assert (a.nbody, a.njnt, a.neq, a.ngeom, a.nsite) == (
        b.nbody,
        b.njnt,
        b.neq,
        b.ngeom,
        b.nsite,
    )
    for field in ("jnt_range", "jnt_stiffness", "jnt_pos", "eq_data", "body_mass"):
        np.testing.assert_allclose(getattr(a, field), getattr(b, field), atol=1e-12)


def test_survives_subject_scaling() -> None:
    """Scaled bodies keep the thoracic chain; joint centres scale with the trunk."""
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415
    from myosuite.core.fullbody_v2.builder import unscaled_config  # noqa: PLC0415

    ref = _model("elastic")
    scales = {ref.body(b).name: 0.9 for b in range(1, ref.nbody)}
    cfg = dataclasses.replace(_config("elastic"), scales=scales)
    assert unscaled_config(cfg).enable_thoracic_spine
    m = build_fullbody_v2_spec(cfg).compile()
    for axis in AXES:
        for j in ts.level_joints(axis):
            np.testing.assert_allclose(
                m.joint(j).pos, 0.9 * ref.joint(j).pos, atol=1e-9, err_msg=j
            )
            np.testing.assert_allclose(m.joint(j).range, ref.joint(j).range)


@pytest.mark.parametrize(
    "extra",
    [
        {"enable_neck": True},
        {"enable_midfoot": True},
        {"enable_leg_inertia": True},
        {"enable_arm_inertia": True},
        {"enable_scapula_glide": True},
        {"enable_knee_capsule": True, "enable_hip_capsule": True},
        {"enable_fingers": True, "fix_hands": True},
        {"fix_symmetry": True, "fix_couplings": True, "fix_phantom_inertia": True},
    ],
    ids=lambda e: "+".join(e),
)
def test_builds_with_other_options(extra: dict) -> None:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    m = build_fullbody_v2_spec(_config("elastic", **extra)).compile()
    assert ts.has_thoracic_spine(m)
    d = _forward(m)
    for _ in range(20):
        mujoco.mj_step(m, d)
    assert np.isfinite(d.qpos).all()


@pytest.mark.parametrize("body", BODIES)
def test_passive_drop_is_stable(body: str) -> None:
    """5 s passive drop from 5 cm: stable, couplings held, no velocity spike."""
    from myosuite.biomechanics.fullbody_parity import rollout_stats  # noqa: PLC0415

    s = rollout_stats(_model(body), duration=5.0, excitation="none")
    assert s["stable"], s
    assert s["eq_resid_max_m"] < 1e-4


# ------------------------------------------------------------- in vivo data


def _range_cases() -> list:
    return [
        pytest.param(body, direction, id=f"{body}-{direction}")
        for body in BODIES
        for direction in (
            "flexion",
            "flexion_extension",
            "lateral_bending",
            "axial_rotation",
        )
    ]


@pytest.mark.parametrize(("body", "direction"), _range_cases())
def test_thoracic_range_within_measured(body: str, direction: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    m = _model(body)
    deg = {
        "flexion": _thoracic_range(m, "FE", -1),
        "flexion_extension": _thoracic_range(m, "FE", -1) + _thoracic_range(m, "FE", 1),
        "lateral_bending": _thoracic_range(m, "LB", 1),
        "axial_rotation": _thoracic_range(m, "AR", 1),
    }[direction]
    for ref in tn.THORACIC_ROM_DEG[direction]:
        if ref.grade == "gating":
            assert tn.within(deg, ref), (ref.source, round(deg, 1), ref.mean)


@pytest.mark.parametrize(
    ("body", "index"),
    [
        pytest.param(b, i, marks=TRUNK_FLEXION if i == 1 else (), id=f"{b}-{i}")
        for b in BODIES
        for i in (0, 1)
    ],
)
def test_trunk_flexion_within_measured(body: str, index: int) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    m = _model(body)
    deg = abs(tn.kinematic_range(m, "FE", -1)["total_deg"]) + _thoracic_range(
        m, "FE", -1
    )
    ref = tn.TRUNK_FLEXION_DEG[index]
    assert tn.within(deg, ref), (ref.source, round(deg, 1), ref.mean)


@pytest.mark.parametrize(("body", "axis"), [(b, a) for b in BODIES for a in AXES])
def test_neutral_stiffness_thorax_to_pelvis_within_pooled_in_vivo(
    body: str, axis: str
) -> None:
    """Watt 2022 measured thorax to pelvis: lumbar and thoracic rotation in series."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    k = tn.neutral_stiffness(_trunk_model(body), axis)
    _, lo, hi = tn.IN_VIVO_NEUTRAL_STIFFNESS_NM_PER_DEG[axis]
    assert lo <= k <= hi, (axis, round(k, 3), (lo, hi))


@pytest.mark.parametrize("body", BODIES)
def test_trunk_strength_unchanged(body: str) -> None:
    """The lumbar moment arms are unchanged at neutral, so the calibrated trunk
    moments are too."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    acts = (
        "trunk_flexion",
        "trunk_extension",
        "trunk_lateral_bending",
        "trunk_axial_rotation",
    )
    on = tn.coupled_trunk_moments(_model(body), acts)
    off = tn.coupled_trunk_moments(_model(body, False), acts)
    for a in acts:
        assert on[a] == pytest.approx(off[a], rel=1e-9), a


@cache
def _load(body: str, case: str) -> float:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    cases = {
        "standing": tn.LoadCase("standing"),
        # about 40 deg trunk inclination: 26 deg lumbar flexion, 14 deg pelvic tilt
        "flexed": tn.LoadCase("flexed", 26.0, 14.0),
    }
    return tn.lumbar_load(_trunk_model(body), cases[case])["compression_n"]


@pytest.mark.parametrize("body", [pytest.param(b, marks=STANDING_LOAD) for b in BODIES])
def test_standing_l4_l5_compression_within_measured(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    lo, hi = tn.STANDING_LOAD_BAND_N
    f = _load(body, "standing")
    assert lo <= f <= hi, (body, round(f, 1))


@pytest.mark.parametrize("body", [pytest.param(b, marks=FLEXED_RATIO) for b in BODIES])
def test_flexed_over_standing_l4_l5_load(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    ratio = _load(body, "flexed") / _load(body, "standing")
    assert ratio >= tn.FLEXED_RATIO_MIN, (body, round(ratio, 2))


@pytest.mark.parametrize(
    "body", ["elastic", pytest.param("pre1214", marks=CALF_FLEXION)]
)
def test_trunk_flexion_moment_within_sheikhzadeh2008(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    ref, person = next(
        r for r in tn.TRUNK_MOMENT_NM["flexion"] if r[0].source == tn.SHEIKHZADEH2008
    )
    model = tn.coupled_trunk_moments(_model(body), ("trunk_flexion",))["trunk_flexion"]
    scale = tn.scaled(ref, person) / ref.mean
    assert tn.within(model, ref, scale), (round(model, 1), round(ref.mean * scale, 1))


# -------------------------------------------------------------- clip fitting


def test_trunk_fill_shares_the_trunk_by_regional_range() -> None:
    """Holding the thorax's world pitch drives the lumbar and thoracic masters
    together, the regional totals in the ratio of their measured ranges."""
    from myosuite.biomechanics import unmeasured_joints as uj  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import anatomy_spine as asp  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415
    from myosuite.core.fullbody_v2.data.spine_params import (  # noqa: PLC0415
        load_spine_params,
    )

    m = _model("elastic")
    d = _forward(m)
    # walk forward while the pelvis pitches about the flexion axis
    lateral = d.xaxis[m.joint("flex_extension").id].copy()
    lateral[2] = 0.0
    lateral /= np.linalg.norm(lateral)
    forward = np.cross(lateral, [0.0, 0.0, 1.0])
    n = 100
    t = np.linspace(0.0, 2.0, n, endpoint=False)
    q = np.tile(m.qpos0, (n, 1))
    q[:, 0:2] += 1.2 * t[:, None] * forward[:2]
    tilt = np.zeros(4)
    for k, a in enumerate(np.radians(5.0) * np.sin(2 * np.pi * t)):
        mujoco.mju_axisAngle2Quat(tilt, lateral, a)
        mujoco.mju_mulQuat(q[k, 3:7], tilt, m.qpos0[3:7].copy())
    out, info = uj.hold_thorax_orientation(m, q, ("pitch",))
    assert info["pitch"]["thorax_sd_deg_before"] > 1.0
    assert info["pitch"]["thorax_sd_deg_after"] < 1e-2
    lum = np.array([asp.total_angle(m, row, "FE") for row in out])
    tho = np.array([ts.total_angle(m, row, "FE") for row in out])
    ratio = (
        np.diff(ts.load_thoracic_params().range_of("FE"))[0]
        / np.diff(load_spine_params().range_of("FE"))[0]
    )
    big = np.abs(lum) > np.radians(0.5)
    np.testing.assert_allclose(tho[big] / lum[big], ratio, rtol=1e-6)
