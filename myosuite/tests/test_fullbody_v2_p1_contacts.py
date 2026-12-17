"""P1.8 contact pass: friction-cone isotropy, torsion, stance slip, CoP travel, buffers.

The foot tests run the built model's own foot geoms on a rig: one rigid body
carrying the calcaneus and toe geoms (``mtp_angle = 0``) and the body weight,
on a plane with myo_sim's floor parameters.
"""

from __future__ import annotations

import copy
import dataclasses
import functools

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import contacts
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")

pytestmark = pytest.mark.tier2

ON = FullbodyV2SpecConfig.rigid(enable_elliptic_contacts=True)
"""Rigid muscles: the Warp stability runs step without the elastic-muscle callbacks."""
OFF = dataclasses.replace(ON, enable_elliptic_contacts=False)
GRAVITY = 9.81
_CAPSULE = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
_ELLIPSOID = int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)
_SPHERE = int(mujoco.mjtGeom.mjGEOM_SPHERE)
_PYRAMIDAL = int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
_ELLIPTIC = int(mujoco.mjtCone.mjCONE_ELLIPTIC)

# --------------------------------------------------------------------------
# Foot rig
# --------------------------------------------------------------------------


@functools.cache
def full_model(cfg: FullbodyV2SpecConfig) -> mujoco.MjModel:
    """Compiled full body of *cfg* (cached)."""
    return build_fullbody_v2_spec(cfg).compile()


def body_weight(cfg: FullbodyV2SpecConfig = ON) -> float:
    """Whole-body weight [N]."""
    return float(full_model(cfg).body_subtreemass[1]) * GRAVITY


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, float), np.asarray(q, float))
    return out


def _axis_quat(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), angle)
    return q


# calcaneus frame (x anterior, y up, z right) -> rig frame (x anterior, z up).
_CALCN_TO_RIG = _axis_quat((1.0, 0.0, 0.0), np.pi / 2)


def foot_geoms(model: mujoco.MjModel, side: str = "r") -> list[dict]:
    """Collision geoms of the calcaneus and toes of *side*, posed in the calcaneus frame."""
    calcn, toes = model.body(f"calcn_{side}").id, model.body(f"toes_{side}").id
    out = []
    for g in range(model.ngeom):
        body = model.geom_bodyid[g]
        if body not in (calcn, toes) or not model.geom_contype[g]:
            continue
        pos, quat = model.geom_pos[g].copy(), model.geom_quat[g].copy()
        if body == toes:
            pos = model.body_pos[toes] + _rotate(model.body_quat[toes], pos)
            quat = _quat_mul(model.body_quat[toes], quat)
        out.append(
            dict(
                name=model.geom(g).name,
                type=int(model.geom_type[g]),
                size=model.geom_size[g].copy(),
                pos=pos,
                quat=quat,
                condim=int(model.geom_condim[g]),
                friction=model.geom_friction[g].copy(),
                priority=int(model.geom_priority[g]),
                solref=model.geom_solref[g].copy(),
                solimp=model.geom_solimp[g].copy(),
                margin=float(model.geom_margin[g]),
                gap=float(model.geom_gap[g]),
            )
        )
    return out


@functools.cache
def flat_pitch(cfg: FullbodyV2SpecConfig) -> float:
    """Pitch [rad] at which the heel and the toe geoms touch a plane together.

    Zero once the pass levels ``bofoot_col2`` onto the sole plane; myo_sim's
    sits 2 mm below it.
    """

    def gap(pitch: float) -> float:
        model, data = foot_rig(cfg, "", pitch=pitch)
        low = {
            model.geom(g).name: _lowest_point(model, data, g)
            for g in range(1, model.ngeom)
        }
        return low["foot_col1_r"] - min(low["bofoot_col1_r"], low["bofoot_col2_r"])

    if abs(gap(0.0)) < 1e-9:
        return 0.0
    lo, hi = 0.0, np.deg2rad(10.0)
    assert gap(lo) > 0 > gap(hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def foot_rig(
    cfg: FullbodyV2SpecConfig,
    joints: str = "xyz",
    *,
    pitch: float | None = None,
    mass: float | None = None,
    single_point: bool = False,
    cone: int | None = None,
    condim: int | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """A rigid right foot loaded by *mass* on myo_sim's floor, at rest on it.

    Args:
        cfg: Full-body config the geoms, floor and solver options come from.
        joints: Rig DoFs: any of ``x``, ``y``, ``z`` (slides) and ``w`` (yaw).
        pitch: Foot pitch [rad] about the lateral axis; positive lifts the
            toes. Default :func:`flat_pitch` (heel and toes on the floor).
        mass: Load [kg]; default the whole-body mass.
        single_point: Replace the foot by one sphere (r = 2 cm) with the
            ``foot_col1_r`` contact parameters.
        cone: Override the friction cone.
        condim: Override the foot geoms' ``condim``.

    Returns:
        Model and data, with the lowest foot point 0.5 mm above the floor.
    """
    full = full_model(cfg)
    mass = float(full.body_subtreemass[1]) if mass is None else mass
    pitch = flat_pitch(cfg) if pitch is None else pitch
    geoms = foot_geoms(full)
    if single_point:
        ref = next(g for g in geoms if g["name"] == "foot_col1_r")
        geoms = [
            dict(
                ref,
                type=_SPHERE,
                size=np.array([0.02, 0, 0]),
                pos=np.zeros(3),
                quat=np.array([1.0, 0, 0, 0]),
            )
        ]
    floor = full.geom("floor").id
    spec = mujoco.MjSpec()
    opt, src = spec.option, full.opt
    opt.timestep = float(src.timestep)
    opt.integrator = int(src.integrator)
    opt.cone = int(src.cone) if cone is None else cone
    opt.impratio = float(src.impratio)
    opt.iterations = int(src.iterations)
    opt.ls_iterations = int(src.ls_iterations)
    opt.disableflags = int(src.disableflags)
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        condim=int(full.geom_condim[floor]),
        friction=full.geom_friction[floor].copy(),
        priority=int(full.geom_priority[floor]),
        solref=full.geom_solref[floor].copy(),
        solimp=full.geom_solimp[floor].copy(),
        margin=float(full.geom_margin[floor]),
    )
    body = spec.worldbody.add_body(name="foot")
    body.explicitinertial = True
    body.mass = mass
    body.inertia = [1.5, 1.5, 1.5]
    for axis in joints:
        if axis == "w":
            body.add_joint(name="yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
        else:
            vec = [float(axis == a) for a in "xyz"]
            body.add_joint(name=axis, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=vec)
    rig = _quat_mul(_axis_quat((0.0, 1.0, 0.0), -pitch), _CALCN_TO_RIG)
    for g in geoms:
        body.add_geom(
            name=g["name"],
            type=g["type"],
            size=g["size"],
            pos=_rotate(rig, g["pos"]),
            quat=_quat_mul(rig, g["quat"]),
            condim=g["condim"] if condim is None else condim,
            friction=g["friction"],
            priority=g["priority"],
            solref=g["solref"],
            solimp=g["solimp"],
            margin=g["margin"],
            gap=g["gap"],
            density=0.0,
        )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    lowest = min(_lowest_point(model, data, g) for g in range(1, model.ngeom))
    if "z" in joints:
        data.qpos[model.joint("z").qposadr[0]] = 5e-4 - lowest
    mujoco.mj_forward(model, data)
    return model, data


def _lowest_point(model: mujoco.MjModel, data: mujoco.MjData, g: int) -> float:
    R = data.geom_xmat[g].reshape(3, 3)
    c, s, t = data.geom_xpos[g], model.geom_size[g], int(model.geom_type[g])
    if t == _CAPSULE:
        return c[2] - abs(R[2, 2]) * s[1] - s[0]
    if t == _ELLIPSOID:
        return c[2] - float(np.sqrt(np.sum((R[2] * s) ** 2)))
    if t == _SPHERE:
        return c[2] - s[0]
    raise ValueError(f"unexpected foot geom type {t}")


def _dof(model: mujoco.MjModel, joint: str) -> int:
    return int(model.joint(joint).dofadr[0])


def _settle(model: mujoco.MjModel, data: mujoco.MjData, seconds: float) -> None:
    for _ in range(int(round(seconds / model.opt.timestep))):
        mujoco.mj_step(model, data)


def friction_capacity(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    heading: float,
    seconds: float = 2.0,
    mu: float = contacts.SLIDING_FRICTION,
) -> tuple[float, float]:
    """Static friction ratio under a slow push at *heading* [rad].

    The push ramps from 0 to 1.3 x (weight x *mu*) over *seconds*.
    The ratio is the largest horizontal over vertical contact force before the
    foot slides faster than 5 cm/s.

    Returns:
        ``(friction ratio, final sliding speed)``.
    """
    _settle(model, data, 0.3)
    weight = float(model.body_mass[1]) * GRAVITY
    target = 1.3 * weight * mu
    dx, dy, dz = _dof(model, "x"), _dof(model, "y"), _dof(model, "z")
    direction = np.array([np.cos(heading), np.sin(heading)])
    steps = int(round(seconds / model.opt.timestep))
    peak, sliding = 0.0, False
    for k in range(steps):
        data.xfrc_applied[1, :2] = target * (k + 1) / steps * direction
        mujoco.mj_step(model, data)
        sliding = sliding or float(np.hypot(*data.qvel[[dx, dy]])) > 0.05
        if not sliding and data.qfrc_constraint[dz] > 0.5 * weight:
            tangential = float(np.hypot(*data.qfrc_constraint[[dx, dy]]))
            peak = max(peak, tangential / float(data.qfrc_constraint[dz]))
    return peak, float(np.hypot(*data.qvel[[dx, dy]]))


def torsion_capacity(
    model: mujoco.MjModel, data: mujoco.MjData, max_torque: float, seconds: float = 2.0
) -> tuple[float, float]:
    """Largest contact moment about the vertical under a torque ramp to *max_torque*.

    Returns:
        ``(capacity [N m], final spin rate [rad/s])``.
    """
    _settle(model, data, 0.3)
    dw = _dof(model, "yaw")
    steps = int(round(seconds / model.opt.timestep))
    peak, spinning = 0.0, False
    for k in range(steps):
        data.xfrc_applied[1, 5] = max_torque * (k + 1) / steps
        mujoco.mj_step(model, data)
        spinning = spinning or abs(float(data.qvel[dw])) > 0.2
        if not spinning:
            peak = max(peak, abs(float(data.qfrc_constraint[dw])))
    return peak, abs(float(data.qvel[dw]))


def stance_slip(
    model: mujoco.MjModel, data: mujoco.MjData, shear: float, heading: float = 0.0
) -> float:
    """Mean horizontal slip speed [m/s] over 2 s under a constant shear [N]."""
    _settle(model, data, 0.3)
    dx, dy = _dof(model, "x"), _dof(model, "y")
    data.xfrc_applied[1, :2] = shear * np.array([np.cos(heading), np.sin(heading)])
    _settle(model, data, 0.5)
    start = data.qpos[[dx, dy]].copy()
    _settle(model, data, 2.0)
    return float(np.linalg.norm(data.qpos[[dx, dy]] - start) / 2.0)


def center_of_pressure(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """World CoP of the floor contacts (normal-force-weighted contact points)."""
    force = np.zeros(6)
    total, moment = 0.0, np.zeros(3)
    for i in range(data.ncon):
        mujoco.mj_contactForce(model, data, i, force)
        fz = abs(float(data.contact[i].frame[2] * force[0]))
        total += fz
        moment += fz * data.contact[i].pos
    return moment / total


def foot_extent(cfg: FullbodyV2SpecConfig) -> tuple[float, float]:
    """Heel-most and toe-most x [m] of the right foot geoms in the calcaneus frame."""
    lo, hi = np.inf, -np.inf
    for g in foot_geoms(full_model(cfg)):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, g["quat"])
        R = R.reshape(3, 3)
        s, c = g["size"], g["pos"]
        if g["type"] == _CAPSULE:
            half = abs(R[0, 2]) * s[1] + s[0]
        else:
            half = float(np.sqrt(np.sum((R[0] * s) ** 2)))
        lo, hi = min(lo, c[0] - half), max(hi, c[0] + half)
    return lo, hi


def cop_sweep(
    cfg: FullbodyV2SpecConfig, pitches: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """CoP along the foot (calcaneus x [m]) and contact-patch width at each pitch."""
    cops, widths = [], []
    for pitch in pitches:
        model, data = foot_rig(cfg, "z", pitch=float(pitch))
        _settle(model, data, 0.5)
        cop = center_of_pressure(model, data)
        axis = np.array([np.cos(pitch), 0.0, np.sin(pitch)])
        origin = data.xpos[1]
        cops.append(float((cop - origin) @ axis))
        ys = [data.contact[i].pos[1] for i in range(data.ncon)]
        widths.append(float(np.ptp(ys)) if ys else 0.0)
    return np.array(cops), np.array(widths)


# --------------------------------------------------------------------------
# Pass edits
# --------------------------------------------------------------------------


def test_contact_pairs_and_excludes_are_mirrored() -> None:
    spec = myo_sim.load_spec("myofullbody")
    assert contacts.mirror_asymmetries(spec) == []
    pairs = {frozenset((p.geomname1, p.geomname2)) for p in spec.pairs}
    for side in contacts.SIDES:
        assert frozenset((f"humerus_coll_{side}", "thorax_coll1")) in pairs
    assert len(spec.pairs) == 75 and len(spec.excludes) == 10


def test_mutation_missing_mirror_is_caught() -> None:
    spec = myo_sim.load_spec("myofullbody")
    pair = next(
        p
        for p in spec.pairs
        if {p.geomname1, p.geomname2} == {"humerus_coll_l", "thorax_coll1"}
    )
    spec.delete(pair)
    assert contacts.mirror_asymmetries(spec) == [
        "pair ['humerus_coll_r', 'thorax_coll1'] has no mirror"
    ]
    with pytest.raises(ValueError, match="humerus_coll_r"):
        contacts.apply(spec, ON)
    spec = myo_sim.load_spec("myofullbody")
    spec.pairs[0].condim = 6
    assert any("condim" in p for p in contacts.mirror_asymmetries(spec))


def _body_geom_ids(model: mujoco.MjModel) -> list[int]:
    named = set(contacts.side_names(contacts.FOOT_GEOMS + contacts.HAND_GEOMS))
    return [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] != 0
        and (model.geom_contype[g] or model.geom_conaffinity[g])
        and model.geom(g).name not in named
    ]


def _changed_rows(a: np.ndarray, b: np.ndarray) -> set[int]:
    return set(np.flatnonzero(np.any(np.reshape(a != b, (len(a), -1)), axis=1)))


def test_only_named_elements_change() -> None:
    before, after = full_model(OFF), full_model(ON)
    named = sorted(
        after.geom(n).id
        for n in contacts.side_names(contacts.FOOT_GEOMS + contacts.HAND_GEOMS)
    )
    others = _body_geom_ids(after)
    assert len(others) == 27
    allowed = {
        "geom_condim": set(named),
        "geom_friction": set(named),
        "geom_priority": set(named) | set(others),
        "geom_solref": set(named) | set(others),
        "geom_solimp": set(named) | set(others),
    }
    for field, rows in allowed.items():
        changed = _changed_rows(getattr(before, field), getattr(after, field))
        assert changed <= rows, field
    toes = [after.geom(f"{contacts.TOE_CAPSULE}_{s}").id for s in contacts.SIDES]
    assert _changed_rows(before.geom_pos, after.geom_pos) == set(toes)
    np.testing.assert_allclose(
        after.geom_pos[toes] - before.geom_pos[toes], 0.0, atol=2e-3
    )
    np.testing.assert_array_equal(
        after.geom_pos[toes][:, [0, 2]], before.geom_pos[toes][:, [0, 2]]
    )
    # The toes bodies' bounding-volume hierarchy follows the moved capsule.
    bvh = set()
    for side in contacts.SIDES:
        b = after.body(f"toes_{side}").id
        bvh |= set(
            range(after.body_bvhadr[b], after.body_bvhadr[b] + after.body_bvhnum[b])
        )
    assert _changed_rows(before.bvh_aabb, after.bvh_aabb) <= bvh
    np.testing.assert_array_equal(after.geom_priority[named], contacts.CONTACT_PRIORITY)
    np.testing.assert_array_equal(after.geom_priority[others], contacts.BODY_PRIORITY)
    for g in named + others:
        np.testing.assert_allclose(after.geom_solref[g], contacts.CONTACT_SOLREF)
        np.testing.assert_allclose(after.geom_solimp[g], contacts.CONTACT_SOLIMP)
    floor = after.geom("floor").id
    np.testing.assert_array_equal(after.geom_solref[floor], before.geom_solref[floor])
    np.testing.assert_array_equal(after.pair_solref, before.pair_solref)
    for n in contacts.side_names(contacts.FOOT_GEOMS):
        g = after.geom(n).id
        assert after.geom_condim[g] == contacts.FOOT_CONDIM
        np.testing.assert_allclose(after.geom_friction[g], contacts.FOOT_FRICTION)
    for n in contacts.side_names(contacts.HAND_GEOMS):
        g = after.geom(n).id
        assert after.geom_condim[g] == contacts.HAND_CONDIM
        np.testing.assert_allclose(after.geom_friction[g], contacts.HAND_FRICTION)
    assert int(before.opt.cone) == _PYRAMIDAL and int(after.opt.cone) == _ELLIPTIC
    assert after.opt.impratio == contacts.IMPRATIO
    skip = set(allowed) | {"geom_pos", "bvh_aabb"}
    for field in dir(before):
        value = getattr(before, field)
        if field.startswith("_") or field in skip or not isinstance(value, np.ndarray):
            continue
        np.testing.assert_array_equal(value, getattr(after, field), err_msg=field)
    fields = (
        "geom_condim",
        "geom_friction",
        "geom_priority",
        "geom_solref",
        "geom_solimp",
    )
    for stem in contacts.FOOT_GEOMS + contacts.HAND_GEOMS:
        r, l_ = after.geom(f"{stem}_r").id, after.geom(f"{stem}_l").id
        for field in fields:
            np.testing.assert_array_equal(
                getattr(after, field)[r], getattr(after, field)[l_], err_msg=stem
            )


def test_contacts_keep_the_model_symmetric() -> None:
    from myosuite.core.fullbody_v2.symmetry import check_symmetry  # noqa: PLC0415

    check_symmetry(full_model(ON))


def test_kinematics_are_unchanged() -> None:
    """No body, joint or site moves: reference clips and markers are unaffected."""
    before, after = full_model(OFF), full_model(ON)
    for field in (
        "body_pos",
        "body_quat",
        "jnt_pos",
        "jnt_axis",
        "site_pos",
        "site_quat",
        "qpos0",
    ):
        np.testing.assert_array_equal(
            getattr(before, field), getattr(after, field), err_msg=field
        )
    for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
        np.testing.assert_array_equal(
            getattr(before, field), getattr(after, field), err_msg=field
        )


def test_pass_is_idempotent() -> None:
    once = contacts.apply(myo_sim.load_spec("myofullbody"), ON)
    twice = contacts.apply(contacts.apply(myo_sim.load_spec("myofullbody"), ON), ON)
    assert scaling.model_digest(once.compile()) == scaling.model_digest(twice.compile())


def test_pass_raises_on_missing_geom() -> None:
    spec = myo_sim.load_spec("myofullbody")
    spec.geom("bofoot_col2_l").name = "renamed"
    with pytest.raises(ValueError, match="bofoot_col2_l"):
        contacts.apply(spec, ON)


# --------------------------------------------------------------------------
# Sole geometry
# --------------------------------------------------------------------------


def test_toe_capsule_is_levelled_onto_the_sole_plane() -> None:
    """myo_sim's proximal toe capsule sits 2.0 mm below the sole; the pass lifts it.

    Only its ``pos`` y changes, by the same amount on both feet, and the sole
    plane (heel and metatarsal-head capsule ends) does not move.
    """
    base = myo_sim.load_spec("myofullbody")
    built = contacts.apply(myo_sim.load_spec("myofullbody"), ON)
    for side in contacts.SIDES:
        assert contacts.sole_height(base, side) == pytest.approx(-0.020, abs=1e-12)
        assert contacts.sole_height(built, side) == pytest.approx(-0.020, abs=1e-12)
        assert contacts.toe_capsule_offset(base, side) == pytest.approx(
            -0.002, abs=1e-12
        )
        assert contacts.toe_capsule_offset(built, side) == pytest.approx(0.0, abs=1e-12)
        name = f"{contacts.TOE_CAPSULE}_{side}"
        moved = np.asarray(built.geom(name).pos) - np.asarray(base.geom(name).pos)
        np.testing.assert_allclose(moved, [0.0, 0.002, 0.0], atol=1e-12)
    model = full_model(ON)
    r, l_ = (model.geom(f"{contacts.TOE_CAPSULE}_{s}").id for s in contacts.SIDES)
    np.testing.assert_allclose(
        model.geom_pos[l_], model.geom_pos[r] * [1.0, 1.0, -1.0], atol=1e-12
    )


def test_mutation_unlevelled_toe_capsule_is_caught() -> None:
    spec = myo_sim.load_spec("myofullbody")
    spec.geom("bofoot_col2_l").alt.zaxis = [0.58, 0.05, 0.81]
    with pytest.raises(ValueError, match="bofoot_col2_l is not horizontal"):
        contacts.apply(spec, ON)
    spec = myo_sim.load_spec("myofullbody")
    geom = spec.geom("bofoot_col2_l")
    geom.pos = [geom.pos[0], geom.pos[1] + 0.001, geom.pos[2]]
    with pytest.raises(ValueError, match="toe capsules of the two feet differ"):
        contacts.apply(spec, ON)
    spec = myo_sim.load_spec("myofullbody")
    spec.geom("foot_col3_r").fromto = [0.14, 0.001, 0.03, 0.01, 0.0, 0.01]
    with pytest.raises(ValueError, match="not coplanar"):
        contacts.apply(spec, ON)


STANCE = dataclasses.replace(
    ON, enable_jrf_sensors=True, jrf_sensor_groups=("plantar",), enable_midfoot=False
)


def _sole_points(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """World end-sphere centres of both feet's heel-to-metatarsal capsules."""
    out = []
    for side in contacts.SIDES:
        for stem in contacts.SOLE_CAPSULES:
            g = model.geom(f"{stem}_{side}").id
            axis = data.geom_xmat[g].reshape(3, 3)[:, 2]
            out += list(
                data.geom_xpos[g] + np.outer([-1, 1], axis) * model.geom_size[g, 1]
            )
    return np.array(out)


def _stance_qpos(model: mujoco.MjModel) -> np.ndarray:
    """Flat feet 1 mm above the floor, the whole-body CoM over the middle of the soles."""
    from scipy.optimize import brentq  # noqa: PLC0415

    from myosuite.core.fullbody_v2.data.ligament_params import (  # noqa: PLC0415
        coupled_qpos,
    )

    def pose(ankle: float, pitch: float) -> tuple[np.ndarray, mujoco.MjData]:
        q = coupled_qpos(model, {f"ankle_angle_{s}": ankle for s in contacts.SIDES})
        mujoco.mju_axisAngle2Quat(q[3:7], np.array([1.0, 0.0, 0.0]), pitch)
        data = mujoco.MjData(model)
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        return q, data

    def pitch_for(ankle: float) -> float:
        def tilt(p: float) -> float:
            sole = _sole_points(model, pose(ankle, p)[1])
            return sole[0::2, 2].mean() - sole[1::2, 2].mean()

        return brentq(tilt, -0.5, 0.5)

    def com_offset(ankle: float) -> float:
        _, data = pose(ankle, pitch_for(ankle))
        return data.subtree_com[1][1] - _sole_points(model, data)[:, 1].mean()

    ankle = brentq(com_offset, -0.1, 0.2)
    q, data = pose(ankle, pitch_for(ankle))
    q[2] += 0.001 - (_sole_points(model, data)[:, 2].min() - 0.02)
    return q


def quiet_stance(toe_drop: float = 0.0, toe_axis: bool = False) -> dict[str, float]:
    """Regional plantar load [% of body weight] and MTP angle [deg] in held stance.

    Every joint but the MTPs is held by a stiff spring at :func:`_stance_qpos`;
    the MTPs keep their passive properties. *toe_drop* lowers ``bofoot_col2``
    [m] after the build (``0.002`` restores myo_sim's geometry); *toe_axis* is
    ``fix_toe_axis``.
    """
    from myosuite.core.fullbody_v2 import sensors  # noqa: PLC0415

    spec = build_fullbody_v2_spec(dataclasses.replace(STANCE, fix_toe_axis=toe_axis))
    for side in contacts.SIDES:
        geom = spec.geom(f"{contacts.TOE_CAPSULE}_{side}")
        geom.pos = [geom.pos[0], geom.pos[1] - toe_drop, geom.pos[2]]
    model = spec.compile()
    q = _stance_qpos(model)
    model.qpos_spring[:] = q
    mtp = {model.joint(f"mtp_angle_{s}").id for s in contacts.SIDES}
    for j in range(1, model.njnt):
        if j in mtp:
            continue
        slide = model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
        model.jnt_stiffness[j] = 1e6 if slide else 1e4
        model.dof_damping[model.jnt_dofadr[j]] = 0.02 * model.jnt_stiffness[j]
    data = mujoco.MjData(model)
    data.qpos[:] = q
    _settle(model, data, 3.0)
    mujoco.mj_forward(model, data)
    weight = float(model.body_subtreemass[1]) * GRAVITY
    out = {}
    for region in sensors.PLANTAR_REGIONS:
        fz = 0.0
        for side in contacts.SIDES:
            sensor = model.sensor(sensors.plantar_name(region.name, side))
            fz += float(data.sensordata[sensor.adr[0] + 3])
        out[region.name] = 100.0 * fz / weight
    out["heel"] = out["heel_medial"] + out["heel_lateral"]
    out["metatarsal"] = out["met_medial"] + out["met_lateral"]
    out["toes"] = out["hallux"] + out["lesser_toes"]
    out["mtp_deg"] = float(np.rad2deg(data.qpos[model.joint("mtp_angle_r").qposadr[0]]))
    out["qvel"] = float(np.abs(data.qvel).max())
    floor = model.geom("floor").id
    out["depth_mm"] = 1e3 * max(
        -float(data.contact[i].dist)
        for i in range(data.ncon)
        if floor in (data.contact[i].geom1, data.contact[i].geom2)
    )
    return out


@pytest.mark.parametrize(
    ("levelled", "toe_axis"),
    [(True, False), (False, False), (True, True)],
    ids=["levelled", "myo_sim", "levelled_toe_axis"],
)
def test_quiet_stance_loads_heel_and_metatarsal_heads(
    levelled: bool, toe_axis: bool
) -> None:
    """Quiet stance: heel 60%, midfoot 8%, forefoot 28%, toes the ~4% rest.

    Cavanagh et al. 1987 (Foot Ankle 7:262; 107 feet, abstract read). The model
    has no midfoot contact in stance (the arch ellipsoid is 5 mm up), so its
    share goes to the heel and the metatarsal heads. With myo_sim's toe capsule
    (2 mm low) the metatarsal heads carry nothing, the toes 38%, and the MTP is
    pushed into 4.8 deg of dorsiflexion.
    """
    load = quiet_stance(0.0 if levelled else 0.002, toe_axis)
    print(
        "levelled" if levelled else "myo_sim", {k: round(v, 2) for k, v in load.items()}
    )
    assert load["qvel"] < 0.01
    total = load["heel"] + load["midfoot"] + load["metatarsal"] + load["toes"]
    assert total == pytest.approx(100.0, rel=1e-3)
    # The geoms' 1 mm margin holds the sole just above the floor at rest.
    assert load["depth_mm"] < 1.0
    if levelled:
        assert 50.0 < load["heel"] < 65.0
        assert load["metatarsal"] > 30.0
        assert load["toes"] < 10.0
        assert abs(load["mtp_deg"]) < 1.0
    else:
        assert load["metatarsal"] < 1.0
        assert load["toes"] > 30.0
        assert load["mtp_deg"] < -3.0


# --------------------------------------------------------------------------
# Foot mechanics
# --------------------------------------------------------------------------

HEADINGS = np.deg2rad([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0])


def rig_sliding_friction(model: mujoco.MjModel) -> float:
    """Sliding friction of the rig's foot-floor contacts (priority wins, else the max)."""
    floor, foot = 0, 1
    if model.geom_priority[foot] != model.geom_priority[floor]:
        top = foot if model.geom_priority[foot] > model.geom_priority[floor] else floor
        return float(model.geom_friction[top, 0])
    return float(max(model.geom_friction[floor, 0], model.geom_friction[foot, 0]))


def capacities(
    cfg: FullbodyV2SpecConfig, cone: int | None, single_point: bool
) -> tuple[np.ndarray, float]:
    """Static friction ratio of the loaded foot at each of :data:`HEADINGS`, and mu."""
    out = []
    for heading in HEADINGS:
        model, data = foot_rig(cfg, "xyz", cone=cone, single_point=single_point)
        mu = rig_sliding_friction(model)
        ratio, speed = friction_capacity(model, data, float(heading), mu=mu)
        assert speed > 0.1, "the foot never slid"
        out.append(ratio)
    return np.array(out), mu


def pyramidal_reference(single_point: bool) -> tuple[np.ndarray, float]:
    """The cone of the model as myo_sim ships it (contacts pass off).

    Pyramidal, ``impratio`` 1, MuJoCo's default contact ``solref``/``solimp``
    and myo_sim's friction (1.0). The contact parameters of the pass (soft
    normal impedance, ``impratio`` 4) move the pyramid off its analytic shape,
    so it is measured on the unmodified model.
    """
    assert int(full_model(OFF).opt.cone) == _PYRAMIDAL
    assert full_model(OFF).opt.impratio == 1.0
    return capacities(OFF, None, single_point)


def test_single_contact_friction_cone_shape() -> None:
    """One contact: elliptic holds mu at every heading; the pyramid mu / (|cos| + |sin|).

    The pyramid's edges lie along the contact-frame tangents (world x, y for a
    plane), so it is weakest on their diagonal, mu / sqrt(2).
    """
    elliptic, mu = capacities(ON, _ELLIPTIC, single_point=True)
    pyramidal, mu_ref = pyramidal_reference(single_point=True)
    print(
        "single contact: elliptic", elliptic.round(4), "pyramidal", pyramidal.round(4)
    )
    assert mu == contacts.SLIDING_FRICTION
    np.testing.assert_allclose(elliptic, mu, rtol=1e-3)
    expected = mu_ref / (np.abs(np.cos(HEADINGS)) + np.abs(np.sin(HEADINGS)))
    np.testing.assert_allclose(pyramidal, expected, rtol=0.02)
    assert pyramidal.min() / pyramidal.max() == pytest.approx(1 / np.sqrt(2), rel=0.01)


def test_foot_friction_is_isotropic_with_the_elliptic_cone() -> None:
    """The whole foot (several contacts at different frames) at 7 headings.

    Measured: elliptic 0.800 at every heading; the unmodified model's pyramid
    (friction 1.0) 0.831-0.947 (min at 45 deg), i.e. a 12% spread and 5-17%
    below its friction.
    """
    elliptic, mu = capacities(ON, _ELLIPTIC, single_point=False)
    pyramidal, mu_ref = pyramidal_reference(single_point=False)
    print("foot: elliptic", elliptic.round(4), "pyramidal", pyramidal.round(4))
    assert mu == contacts.SLIDING_FRICTION
    np.testing.assert_allclose(elliptic, mu, rtol=1e-3)
    assert np.ptp(pyramidal) / mu_ref > 0.08
    assert pyramidal.min() < 0.9 * mu_ref
    assert pyramidal.max() < 0.97 * mu_ref


def test_single_point_spins_at_torsional_friction_times_load() -> None:
    weight = body_weight()
    expected = contacts.TORSIONAL_FRICTION * weight
    model, data = foot_rig(ON, "zw", single_point=True)
    capacity, spin = torsion_capacity(model, data, 2.0 * expected)
    print(f"single point: capacity {capacity:.3f} N m, expected {expected:.3f}")
    assert capacity == pytest.approx(expected, rel=0.02)
    assert spin > 1.0
    model, data = foot_rig(ON, "zw", single_point=True, condim=3)
    capacity, spin = torsion_capacity(model, data, 2.0 * expected)
    assert capacity < 0.01 * expected and spin > 1.0


@pytest.mark.parametrize(
    ("pitch_deg", "min_gain"),
    # Flat foot: spread contacts already resist spin by sliding (measured
    # 61.6 -> 62.4 N m). Heel only (two points 2 cm apart): 3.4 -> 12.8 N m.
    [(None, 0.5), (30.0, 8.0)],
    ids=["flat", "heel_only"],
)
def test_foot_resists_spin(pitch_deg: float | None, min_gain: float) -> None:
    """Loaded foot: condim 4 adds up to mu_t W of spin resistance to condim 3.

    The flat foot must also exceed the free moment of walking (under 10 N m;
    Holden & Cavanagh 1991, Li et al. 2001), so a planted foot does not pivot.
    """
    weight = body_weight()
    pitch = None if pitch_deg is None else np.deg2rad(pitch_deg)
    caps = {}
    for condim in (3, 4):
        model, data = foot_rig(ON, "xyzw", pitch=pitch, condim=condim)
        caps[condim], spin = torsion_capacity(model, data, 150.0)
        assert spin > 1.0
    gain = caps[4] - caps[3]
    print(f"pitch {pitch_deg}: condim 3 {caps[3]:.2f} N m, condim 4 {caps[4]:.2f}")
    assert min_gain < gain <= contacts.TORSIONAL_FRICTION * weight * 1.02
    if pitch_deg is None:
        assert caps[4] > 10.0


@pytest.mark.parametrize("shear", [0.2, 0.5, 0.7])
@pytest.mark.parametrize("heading", [0.0, np.pi / 4], ids=["forward", "diagonal"])
def test_loaded_foot_holds_under_stance_shear(heading: float, shear: float) -> None:
    """A body-weight-loaded foot under 0.2 W shear (peak walking shear) holds.

    Soft-constraint creep is linear in shear and in 1 / impratio; it must stay
    below 1 mm/s per 0.2 W, far below the plan's 2 cm/s closed-loop bound.
    Measured at 0.2 W: 0.35 mm/s (MuJoCo's default contact parameters 0.34;
    the contact parameters at impratio 1, 1.38).
    """
    weight = body_weight()
    model, data = foot_rig(ON, "xyz")
    slip = stance_slip(model, data, shear * weight, heading)
    print(
        f"stance slip at {shear} W, {np.rad2deg(heading):.0f} deg: "
        f"{slip * 1e3:.4f} mm/s"
    )
    assert slip < 1e-3 * shear / 0.2


def test_mutation_impratio_one_lets_the_soft_foot_creep() -> None:
    weight = body_weight()
    model, data = foot_rig(ON, "xyz")
    model.opt.impratio = 1.0
    slip = stance_slip(model, data, 0.2 * weight)
    print(f"impratio 1: stance slip {slip * 1e3:.4f} mm/s")
    assert slip > 1e-3


def test_cop_travels_heel_to_toe() -> None:
    """Rolling the rigid foot from heel to toe tips moves the CoP along the sole.

    The reachable span must cover gait: barefoot walking moves the mean CoP
    from -7.5% (initial contact) to 70.6% (late propulsion) of foot length
    (Jeon & Cho 2020, IJERPH 17:7845), ~78%. Measured: 94.7% of the 0.279 m
    foot (heel contact at the posterior sole, toe-tip at the hallux capsule),
    forefoot contact width 6.5 cm (metatarsal heads 1-5).
    """
    lo, hi = foot_extent(ON)
    length = hi - lo
    pitches = np.deg2rad([30.0, 15.0, 5.0, 0.0, -15.0, -30.0, -45.0])
    cops, widths = cop_sweep(ON, pitches)
    print(
        "foot length", round(length, 4), "cop", cops.round(4), "width", widths.round(4)
    )
    travel = (cops.max() - cops.min()) / length
    assert np.all(np.diff(cops) > 0)
    assert 0.78 <= travel <= 1.0
    assert 0.05 <= widths[3] <= 0.10


# --------------------------------------------------------------------------
# Whole body: buffers and stability
# --------------------------------------------------------------------------


def _set(model: mujoco.MjModel, qpos: np.ndarray, joint: str, value: float) -> None:
    qpos[model.joint(joint).qposadr[0]] = value


POSES = (
    "standing",
    "supine",
    "prone",
    "side",
    "supine_arms_folded",
    "kneeling",
    "all_fours",
    "sitting",
)


def _at_floor(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """*qpos* with the couplings projected and the lowest collision geom 1 cm up."""
    project_joint_couplings(JointCouplings.from_model(model), qpos)
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    body_geoms = np.flatnonzero((model.geom_bodyid > 0) & (model.geom_contype > 0))
    lowest = float(
        (data.geom_xpos[body_geoms, 2] - model.geom_rbound[body_geoms]).min()
    )
    qpos[2] += 0.01 - lowest
    return qpos


def pose_qpos(model: mujoco.MjModel, pose: str) -> np.ndarray:
    """A worst-case contact pose, 1 cm above the floor (dropped onto it).

    ``supine``/``prone``/``side`` lie down; ``supine_arms_folded`` crosses the
    forearms over the chest (arm-thorax and arm-arm pairs); ``kneeling`` rests
    on knees and toes; ``all_fours`` adds the hands; ``sitting`` is long sitting.
    Coupled joints follow their masters (unprojected, the shoulder rhythm starts
    up to 1.6 rad off and the 0.5 ms coupling equalities snap it shut).
    """
    qpos = model.qpos0.copy()
    root = np.array([1.0, 0, 0, 0])
    arms_folded = pose == "supine_arms_folded"
    if pose in ("supine", "supine_arms_folded"):
        root = _axis_quat((1, 0, 0), -np.pi / 2)
    elif pose in ("prone", "all_fours"):
        root = _axis_quat((1, 0, 0), np.pi / 2)
    elif pose == "side":
        root = _axis_quat((0, 1, 0), np.pi / 2)
    for side in contacts.SIDES:
        if pose in ("kneeling", "all_fours"):
            _set(model, qpos, f"knee_angle_{side}", 1.6)
            _set(model, qpos, f"ankle_angle_{side}", -0.6)
        if pose == "all_fours":
            _set(model, qpos, f"hip_flexion_{side}", 1.57)
            _set(model, qpos, f"shoulder_elv_{side}", 1.57)
            _set(model, qpos, f"elv_angle_{side}", 1.4)
        if pose == "sitting":
            _set(model, qpos, f"hip_flexion_{side}", 1.57)
        if arms_folded:
            _set(model, qpos, f"elv_angle_{side}", 1.57)
            _set(model, qpos, f"shoulder_elv_{side}", 1.2)
            _set(model, qpos, f"shoulder_rot_{side}", 1.0)
            _set(model, qpos, f"elbow_flexion_{side}", 2.2)
    qpos[3:7] = root
    return _at_floor(model, qpos)


def random_qpos(model: mujoco.MjModel, rng: np.random.Generator) -> np.ndarray:
    """Uniform joint angles within range and a uniform root orientation, at the floor.

    Coupled joints are then projected onto their masters.
    """
    qpos = model.qpos0.copy()
    for j in range(1, model.njnt):
        if model.jnt_limited[j]:
            qpos[model.jnt_qposadr[j]] = rng.uniform(*model.jnt_range[j])
    quat = rng.normal(size=4)
    qpos[3:7] = quat / np.linalg.norm(quat)
    return _at_floor(model, qpos)


def rollout_peaks(
    model: mujoco.MjModel, qpos: np.ndarray, seconds: float = 1.0, excite: bool = False
) -> dict[str, float]:
    """Peak contacts, constraint rows and |qvel| of a passive drop from *qpos*."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    rng = np.random.default_rng(0)
    peak = dict(ncon=0, nefc=0, qvel=0.0)
    for step in range(int(round(seconds / model.opt.timestep))):
        if excite and step % 10 == 0:
            data.ctrl[:] = rng.uniform(0.0, 1.0, model.nu)
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qvel)):
            peak["qvel"] = np.inf
            break
        usage = contacts.cpu_buffer_usage(data)
        assert usage.ok, usage
        peak["ncon"] = max(peak["ncon"], usage.max_contacts)
        peak["nefc"] = max(peak["nefc"], usage.max_constraints)
        peak["qvel"] = max(peak["qvel"], float(np.abs(data.qvel).max()))
    peak["badqacc"] = data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
    return peak


@pytest.mark.parametrize("fingers", [False, True], ids=["no_fingers", "fingers"])
def test_worst_case_poses_fit_the_buffers(fingers: bool) -> None:
    cfg = dataclasses.replace(ON, enable_fingers=fingers)
    model = full_model(cfg)
    worst = dict(ncon=0, nefc=0)
    for pose in POSES:
        peak = rollout_peaks(model, pose_qpos(model, pose))
        print(pose, peak)
        worst = {k: max(worst[k], peak[k]) for k in worst}
    print("worst", worst, "buffers", cfg.nconmax, cfg.njmax)
    assert 2 * worst["ncon"] <= cfg.nconmax
    assert 2 * worst["nefc"] <= cfg.njmax


INTEGRATORS = ("euler", "implicitfast", "discrete")


@pytest.mark.parametrize("integrator", INTEGRATORS)
@pytest.mark.parametrize("pose", ["standing", "supine_arms_folded", "all_fours"])
def test_contacts_are_stable_under_each_integrator(integrator: str, pose: str) -> None:
    """Passive drop at 2 ms with Newton (Euler keeps implicit joint damping)."""
    cfg = dataclasses.replace(ON, integrator=integrator)
    model = full_model(cfg)
    assert int(model.opt.solver) == int(mujoco.mjtSolver.mjSOL_NEWTON)
    peak = rollout_peaks(model, pose_qpos(model, pose), seconds=2.0, excite=True)
    assert peak["badqacc"] == 0
    assert peak["qvel"] < 50.0


# --------------------------------------------------------------------------
# Contact stiffness
# --------------------------------------------------------------------------


def _classes(model: mujoco.MjModel) -> dict[str, set[int]]:
    """Geom ids of the feet and of the head, trunk and limbs."""
    feet = {model.geom(n).id for n in contacts.side_names(contacts.FOOT_GEOMS)}
    return {"feet": feet, "body": set(_body_geom_ids(model))}


def _default_contact_params(model: mujoco.MjModel) -> mujoco.MjModel:
    """A copy of *model* with MuJoCo's default contact solref/solimp on every geom."""
    model = copy.copy(model)
    model.geom_solref[:] = (0.02, 1.0)
    model.geom_solimp[:] = (0.9, 0.95, 0.001, 0.5, 2.0)
    return model


def drop_penetration(
    model: mujoco.MjModel, pose: str, seconds: float
) -> dict[str, float]:
    """Deepest floor penetration [m] per class in a passive drop from *pose*, 4 cm up."""
    qpos = pose_qpos(model, pose)
    qpos[2] += 0.03
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    floor = model.geom("floor").id
    ids = _classes(model)
    deepest = dict.fromkeys(ids, 0.0)
    for _ in range(int(round(seconds / model.opt.timestep))):
        mujoco.mj_step(model, data)
        for i in range(data.ncon):
            c = data.contact[i]
            if floor not in (c.geom1, c.geom2):
                continue
            g = c.geom2 if c.geom1 == floor else c.geom1
            for k, v in ids.items():
                if g in v:
                    deepest[k] = max(deepest[k], -float(c.dist))
    return deepest


@pytest.mark.parametrize("pose", ["standing", "supine"])
def test_contacts_do_not_sink_on_impact(pose: str) -> None:
    """Passive drop: the feet, or the back and head, land within millimetres.

    With MuJoCo's default contact parameters (20 ms time constant) the same
    drop sinks them centimetres deep.
    """
    model = full_model(ON)
    key = "feet" if pose == "standing" else "body"
    ours = drop_penetration(model, pose, 0.5)[key]
    default = drop_penetration(_default_contact_params(model), pose, 0.5)[key]
    print(f"{pose}: {key} {ours * 1e3:.2f} mm, default params {default * 1e3:.2f} mm")
    assert ours < 0.006
    assert default > 2.0 * ours
