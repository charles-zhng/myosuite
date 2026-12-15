"""Joint contact loads: what MuJoCo's force/torque sensors include, and the metric functions.

The toy is one hinged body under gravity with a muscle on a spatial tendon (optionally
wrapping a cylinder), a pull-only ligament tendon, joint springs/damping/armature/limits
and an applied force. Its joint contact force is solved by hand from Newton-Euler on the
child; the sensors must equal it. The full-body comparison against OpenSim JointReaction
reads the tables of ``scripts/fullbody_v2/opensim_joint_reaction.py``.
"""

from __future__ import annotations

import csv
import functools
import json

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import joint_loads as jl
from myosuite.biomechanics import plantar
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root

pytestmark = pytest.mark.tier2

TOY_XML = """
<mujoco>
  <option gravity="0 0 -9.81" timestep="0.001"/>
  <worldbody>
    <body name="parent" pos="0 0 1">
      <site name="p_att" pos="0.08 0 0.12"/>
      <site name="lp_att" pos="-0.06 0 0.08"/>
      <body name="child">
        <joint name="hinge" type="hinge" axis="0 1 0" {joint}/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.6" size="0.03" mass="2"/>
        <geom name="wrapcyl" type="cylinder" pos="0 0 -0.05" size="0.04 0.02"
              euler="90 0 0" contype="0" conaffinity="0" mass="0"/>
        <site name="jc"/>
        <site name="c_att" pos="0.03 0 -0.25"/>
        <site name="l_att" pos="-0.03 0 -0.1"/>
        <site name="side" pos="0.1 0 -0.05"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="mus" {tendon}>
      <site site="p_att"/>{wrap}
      <site site="c_att"/>
    </spatial>
    <spatial name="lig" stiffness="{lig_k}" springlength="0 0.15">
      <site site="lp_att"/>
      <site site="l_att"/>
    </spatial>
  </tendon>
  <actuator>
    <muscle name="m" tendon="mus" force="300" lengthrange="0.1 0.5"/>
  </actuator>
  <sensor>
    <force site="jc"/>
    <torque site="jc"/>
  </sensor>
</mujoco>
"""
WRAP = '\n      <geom geom="wrapcyl" sidesite="side"/>'

TOY_CASES = {
    "muscle": dict(),
    "muscle_moving": dict(qvel=2.0),
    "muscle_wrapping": dict(wrap=WRAP, qpos=-0.3),
    "muscle_and_ligament": dict(lig_k=2000.0, qpos=-0.6),
    "joint_spring_damper": dict(joint='stiffness="20" damping="3"', qvel=1.0),
    "joint_armature": dict(joint='armature="0.05"'),
    "joint_limit": dict(joint='range="-0.2 0.2" limited="true"'),
    # A lower spring length > 0: MuJoCo >= 4.1 gives "0 L" cables a smooth pull-only
    # spring-damper, not the linear damper tendon_tension() models.
    "tendon_spring_damper": dict(
        tendon='stiffness="500" damping="10" springlength="0.05 0.2"', qvel=1.0
    ),
    "applied_force": dict(xfrc=(5.0, 1.0, -3.0, 0.2, 0.0, 0.1)),
}


def toy_model(
    joint: str = "", tendon: str = "", wrap: str = "", lig_k: float = 0.0
) -> mujoco.MjModel:
    """The toy with optional joint/tendon attributes, wrap and ligament stiffness."""
    xml = TOY_XML.format(joint=joint, tendon=tendon, wrap=wrap, lig_k=lig_k)
    return mujoco.MjModel.from_xml_string(xml)


def toy_state(
    case: dict, model: mujoco.MjModel | None = None
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Toy model and forwarded data of a :data:`TOY_CASES` entry."""
    keys = ("joint", "tendon", "wrap", "lig_k")
    model = model or toy_model(**{k: case[k] for k in keys if k in case})
    data = mujoco.MjData(model)
    data.qpos[0] = case.get("qpos", 0.4)
    data.qvel[0] = case.get("qvel", 0.0)
    data.act[0] = data.ctrl[0] = 0.7
    if "xfrc" in case:
        data.xfrc_applied[model.body("child").id] = case["xfrc"]
    mujoco.mj_forward(model, data)
    return model, data


def tendon_tension(model: mujoco.MjModel, data: mujoco.MjData, tendon: int) -> float:
    """Tension [N] of a tendon: actuators plus linear/polynomial spring and damper.

    Pull positive. Not the smooth cable law of MuJoCo >= 4.1 for damped
    ``springlength="0 L"`` tendons, so use it on those only at zero velocity.
    """
    tension = -sum(
        data.actuator_force[a] * model.actuator_gear[a, 0]
        for a in range(model.nu)
        if model.actuator_trnid[a, 0] == tendon
    )
    lo, hi = model.tendon_lengthspring[tendon]
    length = data.ten_length[tendon]
    stretch = max(length - hi, 0.0) + min(length - lo, 0.0)
    p2, p3 = model.tendon_stiffnesspoly[tendon]
    spring = (
        model.tendon_stiffness[tendon] * stretch
        + p2 * stretch * abs(stretch)
        + p3 * stretch**3
    )
    return tension + spring + model.tendon_damping[tendon] * data.ten_velocity[tendon]


def tendon_wrench_on(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tendon: int,
    body: int | set[int],
    point: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Force and moment about *point* of a tendon on *body* (or a set of bodies).

    Built from the tendon's path in ``wrap_xpos`` (sites, and the two tangent points
    of each active wrap geom), each segment pulling its two ends towards each other.
    """
    members = {body} if isinstance(body, (int, np.integer)) else body
    adr, num = data.ten_wrapadr[tendon], data.ten_wrapnum[tendon]
    pts = data.wrap_xpos.reshape(-1, 3)[adr : adr + num]
    objs = data.wrap_obj.ravel()[adr : adr + num]
    span = range(
        model.tendon_adr[tendon], model.tendon_adr[tendon] + model.tendon_num[tendon]
    )
    sites = [
        model.wrap_objid[k]
        for k in span
        if model.wrap_type[k] == mujoco.mjtWrap.mjWRAP_SITE
    ]
    bodies, k = [], 0
    for obj in objs:
        if obj == -1:
            bodies.append(model.site_bodyid[sites[k]])
            k += 1
        else:
            bodies.append(model.geom_bodyid[obj])
    tension = tendon_tension(model, data, tendon)
    force, moment = np.zeros(3), np.zeros(3)
    for i in range(num - 1):
        u = pts[i + 1] - pts[i]
        length = np.linalg.norm(u)
        if length < 1e-12:  # a wrap whose tangent points coincide
            continue
        u = tension * u / length
        if bodies[i] in members:
            force += u
            moment += np.cross(pts[i] - point, u)
        if bodies[i + 1] in members:
            force -= u
            moment -= np.cross(pts[i + 1] - point, u)
    return force, moment


def analytic_toy(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
    """Newton-Euler of the child about the joint centre (world frame).

    ``net`` is every load through the joint, tendons included; ``contact`` subtracts
    the tendon forces on the child.
    """
    child = model.body("child").id
    c = data.xpos[child]
    r = data.xipos[child] - c
    w = np.array([0.0, data.qvel[0], 0.0])
    alpha = np.array([0.0, data.qacc[0], 0.0])
    a_com = np.cross(alpha, r) + np.cross(w, np.cross(w, r))
    rot = data.ximat[child].reshape(3, 3)
    inertia = rot @ np.diag(model.body_inertia[child]) @ rot.T
    mass, g = model.body_mass[child], model.opt.gravity
    ext_f = data.xfrc_applied[child, :3]
    ext_m = data.xfrc_applied[child, 3:] + np.cross(r, ext_f)
    net_f = mass * a_com - mass * g - ext_f
    net_m = (
        inertia @ alpha
        + np.cross(w, inertia @ w)
        + np.cross(r, mass * a_com)
        - np.cross(r, mass * g)
        - ext_m
    )
    ten_f, ten_m = np.zeros(3), np.zeros(3)
    for t in range(model.ntendon):
        f, m = tendon_wrench_on(model, data, t, child, c)
        ten_f += f
        ten_m += m
    return {"net": np.r_[net_f, net_m], "contact": np.r_[net_f - ten_f, net_m - ten_m]}


def toy_sensor_world(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Toy force and torque sensors in the world frame."""
    rot = data.site_xmat[model.site("jc").id].reshape(3, 3)
    return np.r_[rot @ data.sensordata[:3], rot @ data.sensordata[3:6]]


@pytest.mark.parametrize("case", list(TOY_CASES))
def test_sensors_read_the_joint_contact_force(case: str) -> None:
    model, data = toy_state(TOY_CASES[case])
    sensed = toy_sensor_world(model, data)
    expected = analytic_toy(model, data)
    np.testing.assert_allclose(sensed, expected["contact"], atol=1e-9)
    tendon_load = np.linalg.norm(expected["net"][:3] - expected["contact"][:3])
    assert tendon_load > 50.0  # the muscle's pull is excluded, and it is large


@pytest.mark.parametrize(
    "case", ["joint_spring_damper", "joint_armature", "joint_limit"]
)
def test_joint_space_forces_are_the_axial_torque(case: str) -> None:
    """The hinge-axis torque is the joint's own generalized force: spring, damper,
    limit and armature reaction, without the muscle's moment."""
    model, data = toy_state(TOY_CASES[case])
    axial = toy_sensor_world(model, data)[4]
    joint_space = (
        data.qfrc_passive[0]
        + data.qfrc_constraint[0]
        - model.dof_armature[0] * data.qacc[0]
    )
    assert abs(joint_space) > 1.0
    assert axial == pytest.approx(joint_space, abs=1e-9)
    assert abs(axial - (joint_space + data.qfrc_actuator[0])) > 1.0


def test_toy_without_tendon_force_equals_net_load() -> None:
    model, data = toy_state({"qvel": 0.5})
    data.act[0] = data.ctrl[0] = 0.0
    model.actuator_gainprm[0, 2] = 0.0  # no force at zero activation
    model.actuator_biasprm[0, :] = 0.0
    mujoco.mj_forward(model, data)
    expected = analytic_toy(model, data)
    np.testing.assert_allclose(expected["net"], expected["contact"], atol=1e-12)
    np.testing.assert_allclose(
        toy_sensor_world(model, data), expected["net"], atol=1e-9
    )


def test_joint_wrench_from_cfrc_matches_sensors() -> None:
    model, data = toy_state(TOY_CASES["muscle_wrapping"])
    child = model.body("child").id
    site = model.site("jc").id
    force, moment = jl.joint_wrench_from_cfrc(
        data.cfrc_int[child],
        data.subtree_com[model.body_rootid[child]],
        data.site_xpos[site],
        data.site_xquat[site] if hasattr(data, "site_xquat") else _mat2quat(data, site),
    )
    np.testing.assert_allclose(np.r_[force, moment], data.sensordata[:6], atol=1e-9)


def _mat2quat(data: mujoco.MjData, site: int) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site])
    return quat


# --------------------------------------------------------------------------
# Metric functions: NumPy and torch, frames
# --------------------------------------------------------------------------


def _random_quat(rng: np.random.Generator, n: int) -> np.ndarray:
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def test_quat_rotation_matches_mujoco() -> None:
    rng = np.random.default_rng(0)
    q, v = _random_quat(rng, 20), rng.normal(size=(20, 3))
    expected = np.zeros_like(v)
    for i in range(20):
        mujoco.mju_rotVecQuat(expected[i], v[i], q[i])
    np.testing.assert_allclose(jl.quat_rotate(q, v), expected, atol=1e-12)
    np.testing.assert_allclose(jl.quat_rotate_inverse(q, expected), v, atol=1e-12)


def test_functions_match_between_numpy_and_torch() -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    q, v, w = _random_quat(rng, 8), rng.normal(size=(8, 3)), rng.normal(size=(8, 3))
    t = {k: torch.as_tensor(x) for k, x in dict(q=q, v=v, w=w).items()}
    pairs = [
        (jl.quat_rotate(q, v), jl.quat_rotate(t["q"], t["v"])),
        (jl.shift_moment(v, w, v), jl.shift_moment(t["v"], t["w"], t["v"])),
        (
            jl.body_to_implant_frame(v, "l", 0.1),
            jl.body_to_implant_frame(t["v"], "l", 0.1),
        ),
        (
            jl.knee_compartment_forces(v, w, "r")[0],
            jl.knee_compartment_forces(t["v"], t["w"], "r")[0],
        ),
    ]
    force = np.c_[v[:, :2], np.abs(v[:, 2]) * 100]
    pairs.append(
        (
            plantar.center_of_pressure(force, w),
            plantar.center_of_pressure(torch.as_tensor(force), t["w"]),
        )
    )
    for a, b in pairs:
        assert type(b).__module__.startswith("torch")
        np.testing.assert_allclose(a, b.numpy(), atol=1e-12, equal_nan=True)


def test_implant_frame_mirrors_left_to_right() -> None:
    f_right = np.array([10.0, -500.0, 30.0])  # anterior, compressive, lateral (right)
    f_left = f_right * [1.0, 1.0, -1.0]  # the same load on the left knee
    np.testing.assert_allclose(
        jl.body_to_implant_frame(f_right, "r"), jl.body_to_implant_frame(f_left, "l")
    )
    np.testing.assert_allclose(
        jl.body_to_implant_frame(f_right, "r"), [30.0, 10.0, -500.0]
    )
    m_right = np.array([5.0, 2.0, -1.0])
    m_left = m_right * [-1.0, -1.0, 1.0]
    np.testing.assert_allclose(
        jl.body_to_implant_frame(m_right, "r", moment=True),
        jl.body_to_implant_frame(m_left, "l", moment=True),
    )


def test_knee_compartments_recover_two_point_loads() -> None:
    """Two compressive point loads either side of the reference point, both knees."""
    d = 0.05
    for side, medial_z in (("r", -d / 2), ("l", d / 2)):
        f_med, f_lat = 700.0, 300.0
        force = np.array([0.0, -(f_med + f_lat), 0.0])
        moment = np.cross([0, 0, medial_z], [0, -f_med, 0]) + np.cross(
            [0, 0, -medial_z], [0, -f_lat, 0]
        )
        med, lat = jl.knee_compartment_forces(force, moment, side, d)
        assert (med, lat) == pytest.approx((f_med, f_lat))


def test_cop_and_free_moment_of_point_loads() -> None:
    """Two point loads plus a pure vertical couple on a raised floor."""
    h = 0.02
    points = np.array([[0.1, 0.2, h], [0.3, -0.1, h]])
    forces = np.array([[5.0, 2.0, 300.0], [-1.0, 4.0, 100.0]])
    couple = np.array([0.0, 0.0, 1.5])
    torque = np.zeros((2, 3))
    torque[0] = couple
    total, moment = plantar.wrench_about_origin(forces, torque, points)
    cop = plantar.center_of_pressure(total, moment, plane_height=h)
    expected = (points * forces[:, 2:]).sum(0) / forces[:, 2].sum()
    np.testing.assert_allclose(cop[:2], expected[:2], atol=1e-12)
    rel = points - cop
    tz = couple[2] + (rel[:, 0] * forces[:, 1] - rel[:, 1] * forces[:, 0]).sum()
    assert plantar.free_moment(total, moment, cop) == pytest.approx(tz)
    unloaded = plantar.center_of_pressure(np.array([0.0, 0.0, 1.0]), np.zeros(3))
    assert np.isnan(unloaded).all()


def test_slip_speed_of_a_spinning_foot() -> None:
    point = np.array([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]])
    speed = plantar.slip_speed(
        point,
        np.zeros(3),
        np.array([0.3, 0.0, 0.0]),
        np.array([0.0, 0.0, 2.0]),
        np.array([1, 0]),
    )
    assert speed[0] == pytest.approx(np.hypot(0.3, 0.2))
    assert np.isnan(speed[1])


# --------------------------------------------------------------------------
# Full body against OpenSim JointReaction (Rajagopal legs, static poses)
# --------------------------------------------------------------------------

OPENSIM_REL = "opensim_models/derived/rajagopal2016/joint_reaction"
OPENSIM_DIR = biomech_refs_root() / OPENSIM_REL
needs_opensim = pytest.mark.biomech_refs(OPENSIM_REL)
LEG_COORDS = (
    "hip_flexion",
    "hip_adduction",
    "hip_rotation",
    "knee_angle",
    "ankle_angle",
    "subtalar_angle",
    "mtp_angle",
)
OPENSIM_JOINTS = {"hip": "hip", "walker_knee": "knee", "ankle": "ankle"}
OPENSIM_GRAVITY = 9.80665
LEG_BODIES = ("pelvis", "femur", "tibia", "patella", "talus", "calcn", "toes")
GATED_FORCE_ERROR_BW = {"hip": 0.08, "knee": 0.09, "ankle": 0.005}
"""Largest force error per joint over all poses and load cases, Rajagopal inertias
[body weights of v2, 826.6 N]. Measured 2026-12-07: hip 0.070 (glmax1 wrap at 45 deg
hip flexion), knee 0.083 (gastrocnemius wrap near extension), ankle 0.0004."""


def _read_rows(name: str) -> list[dict[str, str]]:
    with (OPENSIM_DIR / name).open() as fh:
        return list(csv.DictReader(fh))


@functools.cache
def _opensim_tables() -> tuple[dict, dict, dict, dict]:
    cols = ("fx", "fy", "fz", "mx", "my", "mz")
    reaction = {
        (r["pose_id"], r["load_case"], r["joint"]): np.array(
            [float(r[c]) for c in cols]
        )
        for r in _read_rows("joint_reaction.csv")
    }
    inertia = {r["body"]: r for r in _read_rows("body_inertia.csv")}
    poses = json.loads((OPENSIM_DIR / "poses.json").read_text())
    cases = json.loads((OPENSIM_DIR / "load_cases.json").read_text())
    return reaction, inertia, poses, cases


def comparison_model(opensim_inertia: bool) -> mujoco.MjModel:
    """v2 with joint-load sensors, no contacts and no ligament springs (Rajagopal has none),
    without the default's anatomy fixes, which change the paths and masses Rajagopal's
    loads were computed on."""
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec
    from myosuite.tests.support.fullbody_v2_fixes import without_fixes

    cfg = without_fixes(enable_jrf_sensors=True, jrf_sensor_groups=("joint_loads",))
    model = build_fullbody_v2_spec(cfg).compile()
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    actuated = set(model.actuator_trnid[:, 0].tolist())
    for t in range(model.ntendon):
        if t not in actuated:
            model.tendon_stiffness[t] = 0.0
            model.tendon_stiffnesspoly[t] = 0.0
    if opensim_inertia:
        _, inertia, _, _ = _opensim_tables()
        for name, row in inertia.items():
            if not name.startswith(LEG_BODIES):
                continue
            b = model.body(name).id
            assert max(abs(float(row[k])) for k in ("ixy", "ixz", "iyz")) < 1e-12
            model.body_mass[b] = float(row["mass"])
            model.body_ipos[b] = [float(row[k]) for k in ("com_x", "com_y", "com_z")]
            model.body_inertia[b] = [float(row[k]) for k in ("ixx", "iyy", "izz")]
            model.body_iquat[b] = [1.0, 0.0, 0.0, 0.0]
    return model


def static_joint_loads(
    model: mujoco.MjModel, coords: dict[str, float], tensions: dict[str, float]
) -> dict[str, np.ndarray]:
    """Joint contact loads of a pose held static with prescribed tendon tensions.

    The pose (couplings projected) is forwarded at zero velocity; then ``qacc = 0``
    and the actuator forces of the tensions are written and ``mj_rnePostConstraint``
    and the sensors are re-evaluated, which is inverse dynamics with the generalized
    holding forces implicit in the joints, as OpenSim's residual actuators are.
    Gravity is along the pelvis's -y, as in OpenSim's default pose.

    Returns:
        Force and moment about the child body origin, child body frame, per
        OpenSim joint name (``hip_r``, ``walker_knee_r``, ...).
    """
    from myosuite.core.fullbody_v2 import sensors
    from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos

    data = mujoco.MjData(model)
    data.qpos[:] = coupled_qpos(model, coords)
    mujoco.mj_kinematics(model, data)
    up = np.zeros(3)
    mujoco.mju_rotVecQuat(
        up, np.array([0.0, 1.0, 0.0]), data.xquat[model.body("pelvis").id]
    )
    model.opt.gravity[:] = -OPENSIM_GRAVITY * up
    mujoco.mj_forward(model, data)
    data.qacc[:] = 0.0
    data.actuator_force[:] = 0.0
    for name, tension in tensions.items():
        a = model.actuator(name).id
        data.actuator_force[a] = -tension / model.actuator_gear[a, 0]
    mujoco.mj_rnePostConstraint(model, data)
    mujoco.mj_sensorAcc(model, data)
    out = {}
    for cut in sensors.JOINT_CUTS:
        stem, side = cut.name.rsplit("_", 1)
        osim = next((k for k, v in OPENSIM_JOINTS.items() if v == stem), None)
        if osim is None:
            continue
        f = data.sensordata[model.sensor(sensors.joint_force_sensor(cut)).adr[0] :][:3]
        m = data.sensordata[model.sensor(sensors.joint_torque_sensor(cut)).adr[0] :][:3]
        site = model.site_pos[model.site(sensors.joint_site(cut)).id]
        out[f"{osim}_{side}"] = np.r_[f, jl.shift_moment(m, f, -site)]
    return out


def compare_to_opensim(opensim_inertia: bool) -> list[tuple]:
    """Rows ``(pose, case, joint, |dF| [N], |dM| [N m], |F_opensim| [N])``."""
    reaction, _, poses, cases = _opensim_tables()
    model = comparison_model(opensim_inertia)
    rows = []
    for pose_id, pose in poses.items():
        coords = {f"{c}_{s}": pose[f"{c}_{s}"] for c in LEG_COORDS for s in "rl"}
        for case_id, tensions in cases.items():
            loads = static_joint_loads(model, coords, tensions)
            for joint, value in loads.items():
                ref = reaction[(pose_id, case_id, joint)]
                rows.append(
                    (
                        pose_id,
                        case_id,
                        joint,
                        float(np.linalg.norm(value[:3] - ref[:3])),
                        float(np.linalg.norm(value[3:] - ref[3:])),
                        float(np.linalg.norm(ref[:3])),
                    )
                )
    return rows


@needs_opensim
def test_gravity_loads_match_opensim_with_its_inertias() -> None:
    """With Rajagopal's masses the construction and kinematics agree exactly."""
    rows = [r for r in compare_to_opensim(True) if r[1] == "gravity"]
    assert len(rows) == 5 * 6
    worst = max(rows, key=lambda r: r[3])
    print("gravity worst", worst)
    assert worst[3] < 0.1
    assert max(r[4] for r in rows) < 0.01


@needs_opensim
def test_muscle_loads_match_opensim() -> None:
    """Prescribed tendon tensions: errors come from muscle paths (wrapping), per joint."""
    bw = float(comparison_model(False).body_subtreemass[1]) * jl.STANDARD_GRAVITY
    for inertia in (True, False):
        rows = compare_to_opensim(inertia)
        for joint, gate in GATED_FORCE_ERROR_BW.items():
            sel = [
                r for r in rows if r[2].rsplit("_", 1)[0] in (joint, f"walker_{joint}")
            ]
            worst = max(sel, key=lambda r: r[3])
            print(
                f"opensim_inertia={inertia} {joint}: worst |dF| {worst[3]:.1f} N "
                f"({worst[3] / bw:.3f} BW) at {worst[:3]}, |F| {worst[5]:.0f} N; "
                f"median {np.median([r[3] for r in sel]):.2f} N; worst |dM| "
                f"{max(r[4] for r in sel):.2f} N m"
            )
            if inertia:
                assert worst[3] / bw < gate


@needs_opensim
def test_mutation_net_load_is_not_the_contact_load() -> None:
    """Adding the muscle forces back (net intersegmental load) breaks the agreement."""
    reaction, _, poses, cases = _opensim_tables()
    model = comparison_model(True)
    pose = poses["knee30_hip20"]
    coords = {f"{c}_{s}": pose[f"{c}_{s}"] for c in LEG_COORDS for s in "rl"}
    contact = static_joint_loads(model, coords, cases["stance"])["walker_knee_r"]
    gravity = static_joint_loads(model, coords, {})["walker_knee_r"]
    ref = reaction[("knee30_hip20", "stance", "walker_knee_r")]
    assert np.linalg.norm(contact[:3] - ref[:3]) < 0.01 * np.linalg.norm(ref[:3])
    assert np.linalg.norm(gravity[:3] - ref[:3]) > 0.9 * np.linalg.norm(ref[:3])


def subtree(model: mujoco.MjModel, root: int) -> set[int]:
    """Bodies of the subtree of *root*."""
    out = {root}
    for b in range(root + 1, model.nbody):
        if model.body_parentid[b] in out:
            out.add(b)
    return out


def test_full_body_sensors_are_subtree_statics_without_tendons() -> None:
    """``myofullbody_v2_rigid`` held static with active muscles and taut ligaments.

    At every joint cut, the sensed force and moment equal the statics of the child's
    subtree: minus its weight and minus every tendon's path forces on it (muscles with
    their sphere/cylinder wraps, ligaments). Gravity and tendons are the only loads
    (no contacts, ``qvel = qacc = 0``).
    """
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
    from myosuite.core.fullbody_v2 import sensors

    cfg = FullbodyV2SpecConfig.rigid(
        enable_jrf_sensors=True, jrf_sensor_groups=("joint_loads",)
    )
    model = build_fullbody_v2_spec(cfg).compile()
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    joints = {
        "knee_angle_r": 0.0,
        "knee_angle_l": 0.6,
        "hip_flexion_l": 0.5,
        "shoulder_elv_r": 0.3,
        "flex_extension": -0.2,
    }
    from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos

    data = mujoco.MjData(model)
    data.qpos[:] = coupled_qpos(model, joints)
    data.act[:] = np.random.default_rng(0).uniform(0.0, 0.3, model.na)
    mujoco.mj_forward(model, data)
    data.qacc[:] = 0.0
    mujoco.mj_rnePostConstraint(model, data)
    mujoco.mj_sensorAcc(model, data)
    actuated = set(model.actuator_trnid[:, 0].tolist())
    taut = [
        t
        for t in range(model.ntendon)
        if t not in actuated and data.ten_length[t] > model.tendon_lengthspring[t, 1]
    ]
    assert len(taut) >= 4
    worst = 0.0
    for cut in sensors.JOINT_CUTS:
        site = model.site(sensors.joint_site(cut)).id
        p = data.site_xpos[site]
        bodies = subtree(model, model.site_bodyid[site])
        force = -sum(model.body_mass[b] * model.opt.gravity for b in bodies)
        moment = -sum(
            np.cross(data.xipos[b] - p, model.body_mass[b] * model.opt.gravity)
            for b in bodies
        )
        tendon_load = 0.0
        for t in range(model.ntendon):
            f, m = tendon_wrench_on(model, data, t, bodies, p)
            force, moment = force - f, moment - m
            tendon_load += np.linalg.norm(f)
        rot = data.site_xmat[site].reshape(3, 3)
        f_sensor = (
            rot
            @ data.sensordata[model.sensor(sensors.joint_force_sensor(cut)).adr[0] :][
                :3
            ]
        )
        m_sensor = (
            rot
            @ data.sensordata[model.sensor(sensors.joint_torque_sensor(cut)).adr[0] :][
                :3
            ]
        )
        scale = max(np.linalg.norm(force), 1.0)
        worst = max(worst, np.linalg.norm(f_sensor - force) / scale)
        print(
            f"{cut.name}: |F| {np.linalg.norm(force):.1f} N, tendons {tendon_load:.0f} N, "
            f"|dF| {np.linalg.norm(f_sensor - force):.2e} N, |dM| {np.linalg.norm(m_sensor - moment):.2e} N m"
        )
        np.testing.assert_allclose(f_sensor, force, atol=1e-6 * scale)
        np.testing.assert_allclose(m_sensor, moment, atol=1e-6 * scale)
        assert tendon_load > 0.05 * scale
