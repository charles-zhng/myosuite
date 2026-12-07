"""P1.8 contact pass: friction-cone isotropy, torsion, stance slip, CoP travel, buffers.

The foot tests run the built model's own foot geoms on a rig: one rigid body
carrying the calcaneus and toe geoms (``mtp_angle = 0``) and the body weight,
on a plane with myo_sim's floor parameters.
"""

from __future__ import annotations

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

ON = FullbodyV2SpecConfig(enable_elliptic_contacts=True)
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

    At ``mtp_angle = 0`` the toe capsules sit ~4 mm below the heel capsules.
    """

    def gap(pitch: float) -> float:
        model, data = foot_rig(cfg, "", pitch=pitch)
        low = {
            model.geom(g).name: _lowest_point(model, data, g)
            for g in range(1, model.ngeom)
        }
        return low["foot_col1_r"] - min(low["bofoot_col1_r"], low["bofoot_col2_r"])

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
    model: mujoco.MjModel, data: mujoco.MjData, heading: float, seconds: float = 2.0
) -> tuple[float, float]:
    """Static friction ratio under a slow push at *heading* [rad].

    The push ramps from 0 to 1.3 x (weight x sliding friction) over *seconds*.
    The ratio is the largest horizontal over vertical contact force before the
    foot slides faster than 5 cm/s.

    Returns:
        ``(friction ratio, final sliding speed)``.
    """
    _settle(model, data, 0.3)
    weight = float(model.body_mass[1]) * GRAVITY
    target = 1.3 * weight * contacts.SLIDING_FRICTION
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


def test_only_named_elements_change() -> None:
    before, after = full_model(OFF), full_model(ON)
    named = sorted(
        after.geom(n).id
        for n in contacts.side_names(contacts.FOOT_GEOMS + contacts.HAND_GEOMS)
    )
    for field in ("geom_condim", "geom_friction", "geom_priority"):
        a, b = getattr(before, field), getattr(after, field)
        changed = np.flatnonzero(np.any(np.reshape(a != b, (len(a), -1)), axis=1))
        assert set(changed) <= set(named), field
    np.testing.assert_array_equal(after.geom_priority[named], contacts.CONTACT_PRIORITY)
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
    skip = {"geom_condim", "geom_friction", "geom_priority"}
    for field in dir(before):
        value = getattr(before, field)
        if field.startswith("_") or field in skip or not isinstance(value, np.ndarray):
            continue
        np.testing.assert_array_equal(value, getattr(after, field), err_msg=field)
    for stem in contacts.FOOT_GEOMS + contacts.HAND_GEOMS:
        r, l_ = after.geom(f"{stem}_r").id, after.geom(f"{stem}_l").id
        for field in ("geom_condim", "geom_friction", "geom_priority"):
            np.testing.assert_array_equal(
                getattr(after, field)[r], getattr(after, field)[l_], err_msg=stem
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
# Foot mechanics
# --------------------------------------------------------------------------

HEADINGS = np.deg2rad([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0])


def capacities(cone: int, single_point: bool) -> np.ndarray:
    """Static friction ratio of the loaded foot at each of :data:`HEADINGS`."""
    out = []
    for heading in HEADINGS:
        model, data = foot_rig(ON, "xyz", cone=cone, single_point=single_point)
        mu, speed = friction_capacity(model, data, float(heading))
        assert speed > 0.1, "the foot never slid"
        out.append(mu)
    return np.array(out)


def test_single_contact_friction_cone_shape() -> None:
    """One contact: elliptic holds mu at every heading; the pyramid mu / (|cos| + |sin|).

    The pyramid's edges lie along the contact-frame tangents (world x, y for a
    plane), so it is weakest on their diagonal, mu / sqrt(2).
    """
    mu = contacts.SLIDING_FRICTION
    elliptic = capacities(_ELLIPTIC, single_point=True)
    pyramidal = capacities(_PYRAMIDAL, single_point=True)
    print(
        "single contact: elliptic", elliptic.round(4), "pyramidal", pyramidal.round(4)
    )
    np.testing.assert_allclose(elliptic, mu, rtol=1e-3)
    expected = mu / (np.abs(np.cos(HEADINGS)) + np.abs(np.sin(HEADINGS)))
    np.testing.assert_allclose(pyramidal, expected, rtol=0.02)
    assert pyramidal.min() / pyramidal.max() == pytest.approx(1 / np.sqrt(2), rel=0.01)


def test_foot_friction_is_isotropic_with_the_elliptic_cone() -> None:
    """The whole foot (several contacts at different frames) at 7 headings.

    Measured: elliptic 0.800 at every heading; pyramidal 0.693-0.765 (min at
    30 deg), i.e. a 9% spread and 4-13% below the set friction.
    """
    mu = contacts.SLIDING_FRICTION
    elliptic = capacities(_ELLIPTIC, single_point=False)
    pyramidal = capacities(_PYRAMIDAL, single_point=False)
    print("foot: elliptic", elliptic.round(4), "pyramidal", pyramidal.round(4))
    np.testing.assert_allclose(elliptic, mu, rtol=1e-3)
    assert np.ptp(pyramidal) / mu > 0.08
    assert pyramidal.min() < 0.9 * mu
    assert pyramidal.max() < 0.97 * mu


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
    # 54.9 -> 55.8 N m). Heel only (two points 2 cm apart): 3.8 -> 12.9 N m.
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


@pytest.mark.parametrize("heading", [0.0, np.pi / 4], ids=["forward", "diagonal"])
def test_loaded_foot_holds_under_stance_shear(heading: float) -> None:
    """A body-weight-loaded foot under 0.2 W shear (peak walking shear) holds.

    Measured: 0.67 mm/s at either heading (soft-constraint creep, linear in
    shear and in 1 / impratio), far below the plan's 2 cm/s closed-loop bound.
    The pyramid creeps 1.08 mm/s.
    """
    weight = body_weight()
    model, data = foot_rig(ON, "xyz")
    slip = stance_slip(model, data, 0.2 * weight, heading)
    print(f"stance slip at {np.rad2deg(heading):.0f} deg: {slip * 1e3:.4f} mm/s")
    assert slip < 1e-3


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
