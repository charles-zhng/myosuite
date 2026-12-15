"""P2.12 sensor pass on ``myofullbody_v2`` (CPU): structure, no dynamics change, standing.

The standing tests hold a flat-footed posture with stiff springs on the independent
joints (no muscle activity), the ankles set so the whole-body CoM is over the middle
of the feet and the arms hanging just clear of the torso.
"""

from __future__ import annotations

import dataclasses
import functools

import mujoco
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.spatial import Delaunay

from myosuite.biomechanics import joint_loads as jl
from myosuite.biomechanics import plantar
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import sensors
from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos

pytestmark = pytest.mark.tier2

OFF = FullbodyV2SpecConfig.rigid()
"""Rigid muscles: the stance below is stepped without the elastic-muscle callbacks."""
ON = dataclasses.replace(OFF, enable_jrf_sensors=True)
GROUPS = {
    "joint_loads": dataclasses.replace(ON, jrf_sensor_groups=("joint_loads",)),
    "plantar": dataclasses.replace(ON, jrf_sensor_groups=("plantar",)),
}
GRAVITY = 9.81


@functools.cache
def model(cfg: FullbodyV2SpecConfig) -> mujoco.MjModel:
    """Compiled model of *cfg* (cached; copy before editing)."""
    return build_fullbody_v2_spec(cfg).compile()


def body_weight(m: mujoco.MjModel) -> float:
    return float(m.body_subtreemass[1]) * GRAVITY


def sensor_row(m: mujoco.MjModel, d: mujoco.MjData, name: str) -> np.ndarray:
    s = m.sensor(name)
    return d.sensordata[s.adr[0] : s.adr[0] + s.dim[0]].copy()


def plantar_rows(m: mujoco.MjModel, d: mujoco.MjData, side: str) -> np.ndarray:
    """``(7, 10)`` region rows of *side*."""
    return np.stack(
        [
            sensor_row(m, d, sensors.plantar_name(r.name, side))
            for r in sensors.PLANTAR_REGIONS
        ]
    )


def foot_row(m: mujoco.MjModel, d: mujoco.MjData, side: str) -> np.ndarray:
    return sensor_row(m, d, sensors.plantar_name(sensors.FOOT_TOTAL, side))


# --------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------


def _names(objs) -> set[str]:
    return {o.name for o in objs}


def _wrap_names(m: mujoco.MjModel) -> list[tuple[str, str | None]]:
    """Wrap objects and their side sites by name (site ids shift when sites are added)."""
    site = int(mujoco.mjtWrap.mjWRAP_SITE)
    out = []
    for t, i, prm in zip(m.wrap_type, m.wrap_objid, m.wrap_prm):
        if int(t) == site:
            out.append((m.site(int(i)).name, None))
        else:
            side = m.site(int(prm)).name if prm >= 0 else None
            out.append((m.geom(int(i)).name, side))
    return out


def test_pass_adds_only_its_sites_sensors_and_numeric() -> None:
    off, on = build_fullbody_v2_spec(OFF), build_fullbody_v2_spec(ON)
    new_sites = _names(on.sites) - _names(off.sites)
    expected_sites = {sensors.joint_site(c) for c in sensors.JOINT_CUTS} | {
        sensors.plantar_name(r.name, s)
        for r in sensors.PLANTAR_REGIONS
        for s in sensors.SIDES
    }
    assert new_sites == expected_sites
    assert _names(off.sites) <= _names(on.sites)
    assert _names(on.sensors) - _names(off.sensors) == set(sensors.sensor_names(ON))
    assert (
        on.numeric("contact_sensor_maxmatch").data[0] == sensors.CONTACT_SENSOR_MAXMATCH
    )
    m_off, m_on = model(OFF), model(ON)
    assert (
        m_on.nsensordata - m_off.nsensordata
        == len(sensors.JOINT_CUTS) * 6 + 16 * sensors.CONTACT_SENSOR_DIM
    )
    for field in (
        "body_mass", "body_inertia", "body_ipos", "body_pos", "jnt_pos", "jnt_axis",
        "jnt_stiffness", "dof_damping", "dof_armature", "geom_size", "geom_pos",
        "geom_friction", "geom_condim", "tendon_stiffness", "tendon_lengthspring",
        "actuator_gainprm", "actuator_biasprm", "eq_data", "wrap_type",
    ):  # fmt: skip
        np.testing.assert_array_equal(
            getattr(m_on, field), getattr(m_off, field), field
        )
    assert _wrap_names(m_on) == _wrap_names(m_off)  # site ids shift, names do not
    assert m_on.opt.timestep == m_off.opt.timestep
    assert int(m_on.opt.cone) == int(m_off.opt.cone)


@pytest.mark.parametrize("group", list(GROUPS))
def test_sensor_groups_are_separable(group: str) -> None:
    m = model(GROUPS[group])
    names = {m.sensor(i).name for i in range(m.nsensor)}
    has_joint = sensors.joint_force_sensor(sensors.JOINT_CUTS[0]) in names
    has_plantar = sensors.plantar_name(sensors.FOOT_TOTAL, "r") in names
    assert (has_joint, has_plantar) == (group == "joint_loads", group == "plantar")


def test_pass_is_idempotent() -> None:
    spec = build_fullbody_v2_spec(ON)
    counts = (len(spec.sites), len(spec.sensors), len(spec.numerics))
    sensors.apply(spec, ON)
    assert (len(spec.sites), len(spec.sensors), len(spec.numerics)) == counts
    spec.compile()


def test_partial_sensors_raise() -> None:
    spec = build_fullbody_v2_spec(ON)
    spec.delete(spec.sensor(sensors.plantar_name("hallux", "l")))
    with pytest.raises(ValueError, match="Some P2.12 sensors"):
        sensors.apply(spec, ON)


def test_mutation_moved_foot_geom_is_caught() -> None:
    spec = build_fullbody_v2_spec(OFF)
    geom = spec.geom("foot_col4_r")
    geom.pos = [0.13, 0.02, 0.0]  # arch ellipsoid moved into the forefoot band
    with pytest.raises(ValueError, match="midfoot_r holds 0"):
        sensors.apply(spec, ON)


def test_mutation_missing_joint_is_caught() -> None:
    spec = build_fullbody_v2_spec(OFF)
    spec.delete(spec.joint("L4_L5_FE"))
    with pytest.raises(ValueError, match="l4_l5"):
        sensors.apply(spec, ON)


def test_sites_are_mirrored() -> None:
    m = model(ON)
    flip = np.array([1.0, 1.0, -1.0])
    for c in sensors.JOINT_CUTS:
        if not c.name.endswith("_r"):
            continue
        r, l_ = (
            m.site(sensors.joint_site(c)).id,
            m.site(sensors.joint_site(c)[:-1] + "l").id,
        )
        np.testing.assert_allclose(m.site_pos[l_], m.site_pos[r] * flip, atol=1e-12)
    for region in sensors.PLANTAR_REGIONS:
        r = m.site(sensors.plantar_name(region.name, "r")).id
        l_ = m.site(sensors.plantar_name(region.name, "l")).id
        np.testing.assert_allclose(m.site_pos[l_], m.site_pos[r] * flip, atol=1e-12)
        np.testing.assert_allclose(m.site_size[l_], m.site_size[r], atol=1e-12)


def test_joint_sites_are_at_the_joint_centres() -> None:
    m = model(ON)
    for c in sensors.JOINT_CUTS:
        site = m.site(sensors.joint_site(c))
        assert m.body(site.bodyid[0]).name == c.child
        np.testing.assert_array_equal(site.pos, m.joint(c.anchor).pos)
        np.testing.assert_array_equal(site.quat, [1.0, 0.0, 0.0, 0.0])


def test_regions_tile_each_foot_body() -> None:
    """Every point of the calcaneus' sole slab behind the metatarsal-head band lies in
    exactly one calcaneus region, and every point of the toe-joint frame's slab ahead
    of the heads' rear bound in exactly one toe-axis region."""
    rng = np.random.default_rng(0)
    m = model(OFF)
    for side in sensors.SIDES:
        frame = sensors.toe_axis_frame(m, side)
        for axis_frame, lo in (
            (False, -0.2),
            (True, frame.bounds[sensors.HEADS_REAR]),
        ):
            hi = sensors.MIDFOOT_FOREFOOT_X if not axis_frame else 0.2
            regions = [r for r in sensors.PLANTAR_REGIONS if r.toe_axis == axis_frame]
            pts = rng.uniform([lo, -0.09, -0.2], [hi, 0.09, 0.2], (20000, 3))
            inside = np.zeros(len(pts), int)
            for r in regions:
                c, h = sensors.region_box(r, side, frame)
                inside += np.all(np.abs(pts - c) < h, axis=1)
            assert np.all(inside == 1), (side, axis_frame, np.unique(inside))


FOREFOOT = FullbodyV2SpecConfig.rigid(
    enable_elliptic_contacts=True,
    fix_toe_range=True,
    fix_forefoot_contacts=True,
    enable_jrf_sensors=True,
    jrf_sensor_groups=("plantar",),
)
"""The rigid body with the levelled toe capsule, the measured toe range, the
metatarsal-head capsule and the plantar sensors."""


def _place_right_foot(
    m: mujoco.MjModel, toe_deg: float, heel_rise: bool, depth: float = 0.001
) -> mujoco.MjData:
    """Data with the right toes dorsiflexed *toe_deg* and the right sole *depth* into
    the floor: over flat toes (the body turned about the MTP axis, the toes where they
    are at ``qpos0``) if *heel_rise*, else with the hindfoot flat and the toes lifted."""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    toes = m.body("toes_r").id
    p0, r0 = d.xpos[toes].copy(), d.xmat[toes].reshape(3, 3).copy()
    q = m.qpos0.copy()
    q[m.joint("mtp_angle_r").qposadr[0]] = -np.radians(toe_deg)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    if heel_rise:
        assert m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
        b = m.jnt_bodyid[0]
        rel = r0 @ d.xmat[toes].reshape(3, 3).T
        root = np.zeros(4)
        mujoco.mju_mat2Quat(root, (rel @ d.xmat[b].reshape(3, 3)).ravel())
        q[:3] = rel @ (d.xpos[b] - d.xpos[toes]) + p0
        q[3:7] = root
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
    feet = {m.body("calcn_r").id, toes}
    low = min(
        _lowest(m, d, g)
        for g in range(m.ngeom)
        if m.geom_bodyid[g] in feet and m.geom_contype[g]
    )
    d.qpos[2] -= low + depth
    mujoco.mj_forward(m, d)
    return d


def _lowest(m: mujoco.MjModel, d: mujoco.MjData, g: int) -> float:
    mat = d.geom_xmat[g].reshape(3, 3)
    size = m.geom_size[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(d.geom_xpos[g][2] - abs(mat[2, 2]) * size[1] - size[0])
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return float(d.geom_xpos[g][2] - np.linalg.norm(mat[2] * size))
    raise ValueError(f"unsupported foot geom type {m.geom_type[g]}")


@pytest.mark.parametrize(
    ("toe_deg", "heel_rise"),
    [(0.0, True), (30.0, True), (60.0, True), (30.0, False), (60.0, False)],
    ids=["flat", "heel_rise_30", "heel_rise_60", "toes_up_30", "toes_up_60"],
)
def test_metatarsal_head_load_reads_as_metatarsal(
    toe_deg: float, heel_rise: bool
) -> None:
    """The metatarsal-head capsule's floor load reads in ``met_medial`` /
    ``met_lateral`` whichever body carries it, the toe capsules' in ``hallux`` /
    ``lesser_toes``, and the regions sum to the foot's total contact force, with the
    toes dorsiflexed 0-60 deg over a raised heel or under a flat hindfoot."""
    from myosuite.core.fullbody_v2.anatomy_midfoot_neck import metatarsal_head_geom

    m = model(FOREFOOT)
    d = _place_right_foot(m, toe_deg, heel_rise)
    cap = m.geom(metatarsal_head_geom("r")).id
    toes = m.body("toes_r").id
    calcn = m.body("calcn_r").id
    by: dict[str, float] = {"cap": 0.0, "toes": 0.0, "heads": 0.0, "rear": 0.0}
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if m.body_weldid[b1] == 0 and b2 in (calcn, toes):
            g = c.geom2
        elif m.body_weldid[b2] == 0 and b1 in (calcn, toes):
            g = c.geom1
        else:
            continue
        f6 = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, f6)
        fz = abs(float((c.frame.reshape(3, 3).T @ f6[:3])[2]))
        local = d.xmat[calcn].reshape(3, 3).T @ (c.pos - d.xpos[calcn])
        key = (
            "cap"
            if g == cap
            else "toes"
            if m.geom_bodyid[g] == toes
            else "heads"
            if local[0] >= sensors.MIDFOOT_FOREFOOT_X
            else "rear"
        )
        by[key] += fz
    rows = plantar_rows(m, d, "r")
    reg = {r.name: float(rows[k, 3]) for k, r in enumerate(sensors.PLANTAR_REGIONS)}
    total = float(foot_row(m, d, "r")[3])
    print(toe_deg, heel_rise, {k: round(v, 2) for k, v in by.items()}, reg)
    tol = 1e-9 * body_weight(m)
    assert sum(by.values()) > 0.01 * body_weight(m)
    assert sum(reg.values()) == pytest.approx(total, abs=tol)
    assert total == pytest.approx(sum(by.values()), abs=tol)
    assert reg["met_medial"] + reg["met_lateral"] == pytest.approx(
        by["cap"] + by["heads"], abs=tol
    )
    assert reg["hallux"] + reg["lesser_toes"] == pytest.approx(by["toes"], abs=tol)
    if heel_rise:
        assert by["cap"] > 0.0


# --------------------------------------------------------------------------
# The pass does not change dynamics
# --------------------------------------------------------------------------


def rollout(m: mujoco.MjModel, q0: np.ndarray, steps: int) -> np.ndarray:
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    rng = np.random.default_rng(0)
    out = np.empty((steps, m.nq))
    for i in range(steps):
        if i % 10 == 0:
            d.ctrl[:] = rng.uniform(0.0, 1.0, m.nu)
        mujoco.mj_step(m, d)
        out[i] = d.qpos
    return out


@pytest.mark.parametrize("cfg", [ON, *GROUPS.values()], ids=["all", *GROUPS])
def test_qpos_trajectories_are_identical(cfg: FullbodyV2SpecConfig) -> None:
    """Bitwise-equal qpos over 1 s of random excitation, dropped onto the floor."""
    q0 = held_stance_qpos(model(OFF))
    q0[2] += 0.05
    np.testing.assert_array_equal(
        rollout(model(cfg), q0, 500), rollout(model(OFF), q0, 500)
    )


# --------------------------------------------------------------------------
# Standing
# --------------------------------------------------------------------------


def _capsule_ends_world(m: mujoco.MjModel, d: mujoco.MjData, geom: str) -> np.ndarray:
    g = m.geom(geom).id
    axis = d.geom_xmat[g].reshape(3, 3)[:, 2]
    return d.geom_xpos[g] + np.outer([-1.0, 1.0], axis) * m.geom_size[g, 1]


STANCE_SHOULDER_ELV = 0.1
"""``shoulder_elv`` of the stance [rad]: off its lower limit (0) and clear of the
torso. At 0.05 rad the humerus still touches the torso and the contact presses
51 N·m against the holding spring (shoulder 0.34 BW); from 0.08 rad it is clear."""


def _pose(
    m: mujoco.MjModel, ankle: float, pitch: float
) -> tuple[np.ndarray, mujoco.MjData]:
    q = coupled_qpos(
        m,
        {
            **{f"ankle_angle_{s}": ankle for s in sensors.SIDES},
            **{f"shoulder_elv_{s}": STANCE_SHOULDER_ELV for s in sensors.SIDES},
        },
    )
    mujoco.mju_axisAngle2Quat(q[3:7], np.array([1.0, 0.0, 0.0]), pitch)
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    return q, d


def _sole(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    names = [f"{g}_{s}" for s in sensors.SIDES for g in ("foot_col1", "foot_col3")]
    return np.concatenate([_capsule_ends_world(m, d, n) for n in names])


@functools.cache
def _stance(m: mujoco.MjModel) -> tuple[float, float]:
    def pitch_for(ankle: float) -> float:
        def tilt(p: float) -> float:
            sole = _sole(m, *_pose(m, ankle, p)[1:])
            return sole[0::2, 2].mean() - sole[1::2, 2].mean()

        return brentq(tilt, -0.5, 0.5)

    def com_offset(ankle: float) -> float:
        _, d = _pose(m, ankle, pitch_for(ankle))
        return d.subtree_com[1][1] - _sole(m, d)[:, 1].mean()

    ankle = brentq(com_offset, -0.1, 0.2)
    return ankle, pitch_for(ankle)


def held_stance_qpos(m: mujoco.MjModel) -> np.ndarray:
    """Flat feet 1 mm above the floor, the CoM over the middle of the feet."""
    ankle, pitch = _stance(m)
    q, d = _pose(m, ankle, pitch)
    q[2] += 0.001 - (_sole(m, d)[:, 2].min() - 0.02)
    return q


def coupled_joints(m: mujoco.MjModel) -> set[int]:
    """Joints driven by an active joint equality (the coupled side)."""
    return {
        int(m.eq_obj1id[e])
        for e in range(m.neq)
        if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT) and m.eq_active0[e]
    }


def held_joints(m: mujoco.MjModel) -> list[int]:
    """Joints the stance springs hold: every independent joint but the root."""
    coupled = coupled_joints(m)
    return [
        j
        for j in range(m.njnt)
        if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE) and j not in coupled
    ]


SETTLE_QVEL = 1e-4
"""Settled when ``max|qvel|`` stays below this [rad/s, m/s] for :data:`SETTLE_HOLD`.
The body sways fore-aft on the soft foot contacts with a period of about 2 s and
settles at about 9.8 s, with the CoM accelerating at 3.5e-4 m/s² (horizontal GRF
3.6e-5 BW)."""
SETTLE_HOLD = 0.5
"""Seconds the velocity criterion must hold. Without it the criterion fires at a sway
turning point (3.7 s, horizontal GRF 2.6e-3 BW)."""
SETTLE_MAX = 30.0
"""Seconds after which an unsettled stance is an error."""


def held_stance(cfg: FullbodyV2SpecConfig = ON) -> tuple:
    """Model copy with stiff springs about the stance on the independent joints, and
    its data settled to :data:`SETTLE_QVEL`.

    Joints set by a coupling equality get no spring, so springs and equalities do
    not fight (:func:`test_holding_springs_do_not_fight_the_couplings`).
    """
    m = build_fullbody_v2_spec(cfg).compile()
    q = held_stance_qpos(m)
    m.qpos_spring[:] = q
    for j in held_joints(m):
        slide = int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE)
        m.jnt_stiffness[j] = 1e6 if slide else 1e4
        m.dof_damping[m.jnt_dofadr[j]] = 0.02 * m.jnt_stiffness[j]
    d = mujoco.MjData(m)
    d.qpos[:] = q
    hold, still = int(round(SETTLE_HOLD / m.opt.timestep)), 0
    for _ in range(int(round(SETTLE_MAX / m.opt.timestep))):
        mujoco.mj_step(m, d)
        still = still + 1 if np.abs(d.qvel).max() < SETTLE_QVEL else 0
        if still >= hold:
            break
    else:
        raise RuntimeError(f"stance did not settle in {SETTLE_MAX} s")
    mujoco.mj_forward(m, d)
    return m, d


def foot_contacts(m: mujoco.MjModel, d: mujoco.MjData, side: str) -> tuple:
    """Positions and floor forces (on the foot, world) of the contacts of a foot."""
    feet = {m.body(f"calcn_{side}").id, m.body(f"toes_{side}").id}
    pos, frc = [], []
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b2 not in feet and b1 not in feet:
            continue
        f6 = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, f6)
        f = c.frame.reshape(3, 3).T @ f6[:3]
        pos.append(c.pos.copy())
        frc.append(f if b2 in feet else -f)
    return np.array(pos), np.array(frc)


@pytest.fixture(scope="module")
def stance() -> tuple:
    return held_stance()


def test_standing_settles_on_both_feet(stance: tuple) -> None:
    m, d = stance
    assert np.abs(d.qvel).max() < SETTLE_QVEL
    for side in sensors.SIDES:
        pos, _ = foot_contacts(m, d, side)
        assert len(pos) >= 3


def test_vertical_grf_equals_body_weight(stance: tuple) -> None:
    """At rest the floor carries the weight with no net horizontal force.

    A fixed 4 s settle left the body mid-sway on the soft foot contacts: 1.11 N
    fore-aft (1.3e-3 BW), the CoM accelerating at 0.013 m/s².
    """
    m, d = stance
    total = sum(foot_row(m, d, s)[1:4] for s in sensors.SIDES)
    print("GRF / BW", total / body_weight(m))
    assert total[2] == pytest.approx(body_weight(m), rel=1e-3)
    assert np.hypot(total[0], total[1]) < 1e-3 * body_weight(m)
    # Every other load is internal (tendons, self-contacts), so the floor's force is
    # also the sum of MuJoCo's external body forces.
    np.testing.assert_allclose(
        d.cfrc_ext[:, 3:].sum(0), total, atol=1e-9 * body_weight(m)
    )


def test_regions_sum_to_the_foot_and_match_the_contact_array(stance: tuple) -> None:
    m, d = stance
    for side in sensors.SIDES:
        _, force, torque, pos = plantar.split_contact_data(plantar_rows(m, d, side))
        f_reg, m_reg = plantar.wrench_about_origin(force, torque, pos)
        _, f1, t1, p1 = plantar.split_contact_data(foot_row(m, d, side))
        f_foot, m_foot = plantar.wrench_about_origin(f1[None], t1[None], p1[None])
        np.testing.assert_allclose(f_reg, f_foot, atol=1e-9 * body_weight(m))
        np.testing.assert_allclose(m_reg, m_foot, atol=1e-9 * body_weight(m))
        cpos, cfrc = foot_contacts(m, d, side)
        np.testing.assert_allclose(f_foot, cfrc.sum(0), atol=1e-9 * body_weight(m))
        assert foot_row(m, d, side)[0] == len(cpos)


def test_cop_is_inside_the_support_polygon(stance: tuple) -> None:
    m, d = stance
    wrenches = []
    for side in sensors.SIDES:
        _, f, t, p = plantar.split_contact_data(foot_row(m, d, side))
        force, moment = plantar.wrench_about_origin(f[None], t[None], p[None])
        cop = plantar.center_of_pressure(force, moment)
        cpos, _ = foot_contacts(m, d, side)
        assert Delaunay(cpos[:, :2]).find_simplex(cop[:2]) >= 0, side
        wrenches.append((force, moment))
        tz = plantar.free_moment(force, moment, cop)
        print(side, "CoP", cop, "T_z", tz)
        assert abs(tz) < 1.0
    force = wrenches[0][0] + wrenches[1][0]
    moment = wrenches[0][1] + wrenches[1][1]
    cop = plantar.center_of_pressure(force, moment)
    allpos = np.concatenate([foot_contacts(m, d, s)[0] for s in sensors.SIDES])
    assert Delaunay(allpos[:, :2]).find_simplex(cop[:2]) >= 0
    com = d.subtree_com[1]
    assert np.hypot(*(cop[:2] - com[:2])) < 0.005


def test_joint_loads_are_plausible_in_quiet_standing(stance: tuple) -> None:
    """Order of magnitude only: no gait controller, so no walking loads.

    With no activation the leg and lumbar joints carry the weight above them plus
    the passive muscle and ligament tension across them (the sensors exclude tendon
    forces, so those compress the joint). In-vivo walking peaks are 2.6 BW at the
    hip and 2.3-2.7 BW at the knee (Bergmann et al. 2014/2016, ``published_peaks.csv``).
    The hanging arm's glenohumeral load is its weight plus passive muscle tension,
    about 0.06 BW. (With every joint sprung and ``shoulder_elv`` at its lower limit
    the shoulder read about 3 BW: the humerus was pressed into the torso and the
    springs fought the shoulder-rhythm equalities.)
    """
    m, d = stance
    bw = body_weight(m)
    loads = {}
    for c in sensors.JOINT_CUTS:
        f = sensor_row(m, d, sensors.joint_force_sensor(c))
        loads[c.name] = np.linalg.norm(f) / bw
        print(f"{c.name}: |F| = {loads[c.name]:.3f} BW, F = {f.round(1)} N")
    legs = sum(m.body_subtreemass[m.body(f"femur_{s}").id] for s in sensors.SIDES)
    above_hips = (m.body_subtreemass[1] - legs) * GRAVITY / 2 / bw
    for side in sensors.SIDES:
        assert loads[f"hip_{side}"] > above_hips
        for joint in ("hip", "knee", "ankle"):
            assert 0.2 < loads[f"{joint}_{side}"] < 2.0
        arm = m.body_subtreemass[m.body(f"scapphant_{side}").id] * GRAVITY / bw
        assert arm < loads[f"shoulder_{side}"] < 0.2
    assert loads["hip_r"] == pytest.approx(loads["hip_l"], rel=1e-3)
    for joint in ("l5_s1", "l4_l5"):
        assert 0.3 < loads[joint] < 2.0


def _equality_qfrc(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    """``(nv,)`` generalised force of the equality constraint rows."""
    jac = np.zeros((d.nefc, m.nv))
    mujoco.mju_sparse2dense(
        jac, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind
    )
    rows = d.efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    return jac[rows].T @ d.efc_force[rows]


def test_holding_springs_do_not_fight_the_couplings(stance: tuple) -> None:
    """At the settled pose no holding spring works against a coupling equality.

    Coupled joints carry no holding spring, and the equalities only carry the
    coupled bodies to their drivers (< 10 N·m). The springs on ``shoulder_elv``
    carry only the arm's weight moment, with no humerus-torso contact pushing back.
    The old protocol (every joint sprung, ``shoulder_elv`` at 0) put 312 N·m on its
    holding spring and 154 N·m on its equalities.
    """
    m, d = stance
    base = model(ON)
    coupled = coupled_joints(m)
    assert coupled
    for j in coupled:
        assert m.jnt_stiffness[j] == base.jnt_stiffness[j], m.joint(j).name
    drivers = {
        int(m.eq_obj2id[e])
        for e in range(m.neq)
        if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT)
        and m.eq_active0[e]
        and m.eq_obj2id[e] >= 0
    }
    eq = _equality_qfrc(m, d)
    for j in drivers:
        assert abs(eq[m.jnt_dofadr[j]]) < 10.0, m.joint(j).name
    contact_bodies = set(m.geom_bodyid[d.contact.geom1]) | set(
        m.geom_bodyid[d.contact.geom2]
    )
    for side in sensors.SIDES:
        j = m.joint(f"shoulder_elv_{side}").id
        a = m.jnt_qposadr[j]
        hold = m.jnt_stiffness[j] * (m.qpos_spring[a] - d.qpos[a])
        print(f"shoulder_elv_{side}: holding torque {hold:.2f} N·m")
        assert abs(hold) < 5.0
        assert m.body(f"humerus_{side}").id not in contact_bodies


def test_cfrc_fallback_matches_the_sensors(stance: tuple) -> None:
    m, d = stance
    for c in sensors.JOINT_CUTS:
        site = m.site(sensors.joint_site(c)).id
        body = m.site_bodyid[site]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, d.site_xmat[site])
        force, moment = jl.joint_wrench_from_cfrc(
            d.cfrc_int[body],
            d.subtree_com[m.body_rootid[body]],
            d.site_xpos[site],
            quat,
        )
        np.testing.assert_allclose(
            force, sensor_row(m, d, sensors.joint_force_sensor(c)), atol=1e-8
        )
        np.testing.assert_allclose(
            moment, sensor_row(m, d, sensors.joint_torque_sensor(c)), atol=1e-8
        )


def test_slip_speed_of_a_sliding_and_spinning_body(stance: tuple) -> None:
    """Give the settled body a horizontal and a vertical-axis velocity: every region in
    contact slips at ``|v + w x r|`` before friction acts."""
    m, d0 = stance
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = d0.qpos, 0.0
    d.qvel[:3] = [0.2, -0.1, 0.0]
    d.qvel[5] = 0.5  # root angular velocity about its z axis (body frame = world here)
    mujoco.mj_forward(m, d)
    root = d.xpos[1]
    for side in sensors.SIDES:
        rows = plantar_rows(m, d, side)
        found, _, _, pos = plantar.split_contact_data(rows)
        calcn = m.body(f"calcn_{side}").id
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, calcn, vel, 0)
        toes = m.body(f"toes_{side}").id
        vel_t = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, toes, vel_t, 0)
        for k, region in enumerate(sensors.PLANTAR_REGIONS):
            b, v = (calcn, vel) if region.body == "calcn" else (toes, vel_t)
            speed = plantar.slip_speed(pos[k], d.xpos[b], v[3:], v[:3], found[k])
            if found[k] == 0:
                assert np.isnan(speed)
                continue
            w = np.cross(d.xmat[1].reshape(3, 3) @ [0, 0, 0.5], pos[k] - root)
            assert speed == pytest.approx(np.hypot(0.2 + w[0], -0.1 + w[1]), rel=1e-9)
