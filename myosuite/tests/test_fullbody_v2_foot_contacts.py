# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Where myofullbody_v2's sole can bear load: the metatarsal heads, and the toes beyond them.

The metatarsophalangeal (MTP) joint is the articulation of each metatarsal head with
its proximal phalanx, so the heads lie on the toe-joint axis. In walking the centre of
pressure reaches the metatarsal heads at about heel rise and stays under them while
the heel rises, before passing onto the toes (Cavanagh et al. 1987, Foot Ankle
7:262; Jamshidi et al. 2010, Gait Posture 32:46, abstract and figures: the CoP crosses
the metatarsal heads to the hallux). The sole must therefore bear load up to the MTP
axis on the segment that carries the metatarsals, with the foot flat and with the heel
raised over flat toes, and the toes must bear it beyond.

Tests use a static tilt: the foot is posed with the heel raised by ``theta`` about the
MTP axis and the toes flat on the floor (the floor is the sole plane at qpos0), and the
lowest points of every foot contact geom within :data:`TOUCH_TOL` of the floor are the
region that can carry load.
"""

from __future__ import annotations

import functools

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.physics.elastic_muscle import compile_spec

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("default", "rigid")
"""The default body and :meth:`~myosuite.core.fullbody_v2.FullbodyV2SpecConfig.rigid`. Their
contact geometry is the same: it depends neither on strength nor on the toe range or the
(non-colliding) windlass pulley."""
TOUCH_TOL = 1e-3
"""Height [m] above the floor within which a geom's lowest point counts as touching."""
AXIS_TOL = 3e-3
"""Largest distance [m] of the metatarsal segment's front support from the MTP axis."""
HEEL_RISE_DEG = (5.0, 10.0, 20.0, 30.0)
"""Heel-rise angles of the tilt; walking rotates the foot about 20-30 deg over the toes
before toe-off."""
SAMPLES = 41
"""Points along each capsule axis."""
DEFECT = pytest.mark.xfail(
    strict=True,
    reason="myo_sim's sole capsules end 18 mm (lateral) to 26 mm (medial) behind the "
    "MTP axis; with the heel raised 5-30 deg over flat toes the metatarsal segment "
    "touches nothing within 1 mm of the floor",
)


@functools.cache
def _model(body: str = "default", **fields: bool) -> mujoco.MjModel:
    make = FullbodyV2SpecConfig.rigid if body == "rigid" else FullbodyV2SpecConfig
    return compile_spec(build_fullbody_v2_spec(make(**fields)))


def foot_geoms(model: mujoco.MjModel, side: str) -> dict[str, list[int]]:
    """Colliding geoms under the metatarsals (``"mt"``: the segment carrying them and
    the metatarsal-head capsule, whichever body carries it) and under the toes."""
    from myosuite.core.fullbody_v2.anatomy_midfoot_neck import metatarsal_head_geom

    toes = model.body(f"toes_{side}").id
    parent = int(model.body_parentid[toes])
    out: dict[str, list[int]] = {"mt": [], "toes": []}
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        b = int(model.geom_bodyid[g])
        if model.geom(g).name == metatarsal_head_geom(side):
            out["mt"].append(g)
        elif b == toes:
            out["toes"].append(g)
        elif b == parent:
            out["mt"].append(g)
    return out


def lowest_points(
    model: mujoco.MjModel, pos: np.ndarray, mat: np.ndarray, g: int, up: np.ndarray
) -> np.ndarray:
    """``(k, 3)`` candidate lowest points of geom *g* at pose ``(pos, mat)`` along *up*."""
    size = model.geom_size[g]
    kind = model.geom_type[g]
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        t = np.linspace(-1.0, 1.0, SAMPLES)[:, None]
        return pos + t * mat[:, 2] * size[1] - size[0] * up
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return (pos - size[0] * up)[None]
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        m = mat @ np.diag(size**2) @ mat.T
        return (pos - m @ up / np.sqrt(up @ m @ up))[None]
    raise ValueError(f"unsupported foot geom type {kind}")


@functools.cache
def tilt_support(
    body: str, fields: tuple[tuple[str, bool], ...], side: str, theta_deg: float
) -> dict[str, np.ndarray]:
    """Floor-touching points (world, at the qpos0 foot frame) with the heel raised *theta_deg*.

    The foot is turned about the MTP axis by *theta_deg* (toes dorsiflexed by the same
    angle), then moved rigidly so the toes are where they are at qpos0: the floor is the
    qpos0 sole plane. Returns ``{"mt": points, "toes": points, "up", "forward",
    "lateral", "axis_point", "axis", "lowest"}`` (``lowest``: least height of any foot geom above
    the floor, negative if one sinks into it).
    """
    model = _model(body, **dict(fields))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    calcn = model.body(f"calcn_{side}").id
    toes = model.body(f"toes_{side}").id
    forward, up, lateral = data.xmat[calcn].reshape(3, 3).T.copy()
    if side == "l":
        lateral = -lateral
    jid = model.joint(f"mtp_angle_{side}").id
    axis_point, axis = data.xanchor[jid].copy(), data.xaxis[jid].copy()
    p0, r0 = data.xpos[toes].copy(), data.xmat[toes].reshape(3, 3).copy()
    groups = foot_geoms(model, side)
    floor = min(
        float(
            lowest_points(
                model, data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3), g, up
            ).min(0)
            @ up
        )
        for g in groups["mt"] + groups["toes"]
    )
    q = model.qpos0.copy()
    q[model.jnt_qposadr[jid]] = -np.radians(theta_deg)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    rel = r0 @ data.xmat[toes].reshape(3, 3).T
    p = data.xpos[toes].copy()
    out: dict[str, np.ndarray] = {"lowest": np.array(np.inf)}
    for key, ids in groups.items():
        pts = []
        for g in ids:
            pos = rel @ (data.geom_xpos[g] - p) + p0
            mat = rel @ data.geom_xmat[g].reshape(3, 3)
            low = lowest_points(model, pos, mat, g, up)
            height = low @ up - floor
            out["lowest"] = np.minimum(out["lowest"], height.min())
            pts.append(low[height <= TOUCH_TOL])
        out[key] = np.concatenate(pts) if pts else np.zeros((0, 3))
    out.update(
        up=up, forward=forward, lateral=lateral, axis_point=axis_point, axis=axis
    )
    return out


def axis_gap(sup: dict[str, np.ndarray], pts: np.ndarray) -> np.ndarray:
    """Distance [m] behind the MTP axis (along the foot, at each point's side position)."""
    f, a, c = sup["forward"], sup["axis"], sup["axis_point"]
    lat = np.cross(sup["up"], f)
    s = ((pts - c) @ lat) / (a @ lat)
    on_axis = c + s[:, None] * a
    return (on_axis - pts) @ f


def _key(fields: dict) -> tuple[tuple[str, bool], ...]:
    return tuple(sorted(fields.items()))


TOE_AXIS_DEFECT = pytest.mark.xfail(
    strict=True,
    reason="with the MTP axis in the metatarsal heads (fix_toe_axis) myo_sim's sole "
    "capsules reach under the heads on the hindfoot: the lateral one ends 7.4 mm behind "
    "the axis, and with the heel raised 5-10 deg points up to 8.3 mm behind it stay "
    "within 1 mm of the floor",
)
PLATE_LIMIT = pytest.mark.xfail(
    strict=True,
    reason="heel raised 5 deg: the sole capsules, which end where the plantar plate "
    "begins (19 mm plate, Johnston 1994 / Deland 1995, from the phalanx base one head "
    "radius in front of the axis: 8.7 mm medial, 9.7 mm lateral behind it), are "
    "0.77-0.86 mm above the floor, within the 1 mm touch tolerance, 9.6-10.7 mm behind "
    "the axis against the 3 mm criterion; clearing 1 mm at 5 deg needs 11.3 mm",
)
VARIANTS = (
    ("plain", {"fix_forefoot_contacts": False, "fix_toe_axis": False}),
    ("fix_forefoot_contacts", {"fix_forefoot_contacts": True, "fix_toe_axis": False}),
    (
        "fix_forefoot_contacts_midfoot",
        {"fix_forefoot_contacts": True, "enable_midfoot": True, "fix_toe_axis": False},
    ),
    ("plain_toe_axis", {"fix_forefoot_contacts": False, "fix_toe_axis": True}),
    (
        "fix_forefoot_contacts_toe_axis",
        {"fix_forefoot_contacts": True, "fix_toe_axis": True},
    ),
    (
        "fix_forefoot_contacts_midfoot_toe_axis",
        {"fix_forefoot_contacts": True, "enable_midfoot": True, "fix_toe_axis": True},
    ),
)


def _marks(name: str, theta: float | None) -> tuple:
    """Expected failures of variant *name* (``theta``: heel rise, ``None`` for flat)."""
    if name == "plain":
        return (DEFECT,)
    if name == "plain_toe_axis" and (theta is None or theta <= 10.0):
        return (TOE_AXIS_DEFECT,)
    if name.endswith("_toe_axis") and name != "plain_toe_axis" and theta == 5.0:
        return (PLATE_LIMIT,)
    return ()


FIELDS = [
    pytest.param(body, fields, marks=_marks(name, None), id=f"{body}-{name}")
    for body in BODIES
    for name, fields in VARIANTS
]
HEEL_RISE_FIELDS = [
    pytest.param(
        body, fields, theta, marks=_marks(name, theta), id=f"{theta:g}-{body}-{name}"
    )
    for body in BODIES
    for name, fields in VARIANTS
    for theta in HEEL_RISE_DEG
]


@pytest.mark.parametrize(("body", "fields"), FIELDS)
@pytest.mark.parametrize("side", ["r", "l"])
def test_flat_sole_reaches_the_metatarsal_heads(
    body: str, fields: dict, side: str
) -> None:
    """Foot flat: the metatarsal segment's support reaches the MTP axis at both its
    medial and lateral ends."""
    sup = tilt_support(body, _key(fields), side, 0.0)
    gap = axis_gap(sup, sup["mt"])
    lat = (sup["mt"] - sup["axis_point"]) @ sup["lateral"]
    medial, lateral = gap[lat <= np.median(lat)], gap[lat > np.median(lat)]
    print(
        f"{side}: front of support {medial.min() * 1e3:.1f} mm (medial), "
        f"{lateral.min() * 1e3:.1f} mm (lateral) behind the MTP axis"
    )
    assert medial.min() <= AXIS_TOL and lateral.min() <= AXIS_TOL


@pytest.mark.parametrize(("body", "fields", "theta"), HEEL_RISE_FIELDS)
@pytest.mark.parametrize("side", ["r", "l"])
def test_metatarsal_heads_bear_load_while_the_heel_rises(
    body: str, fields: dict, theta: float, side: str
) -> None:
    """Heel raised over flat toes: the metatarsal segment still touches the floor, at
    the MTP axis."""
    sup = tilt_support(body, _key(fields), side, theta)
    mt = sup["mt"]
    print(f"{side} {theta:g} deg: {len(mt)} metatarsal-segment points on the floor")
    assert sup["lowest"] >= -TOUCH_TOL
    assert len(mt) > 0
    assert np.abs(axis_gap(sup, mt)).max() <= AXIS_TOL


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize(
    "fields",
    [
        {"fix_forefoot_contacts": False, "fix_toe_axis": False},
        {"fix_forefoot_contacts": True, "fix_toe_axis": False},
        {"fix_forefoot_contacts": False, "fix_toe_axis": True},
        {"fix_forefoot_contacts": True, "fix_toe_axis": True},
    ],
)
@pytest.mark.parametrize("theta", (0.0, *HEEL_RISE_DEG))
def test_toes_bear_load_beyond_the_metatarsal_heads(
    body: str, fields: dict, theta: float
) -> None:
    """The toes touch the floor distal to the MTP axis, up to the toe tips, at every
    heel-rise angle."""
    sup = tilt_support(body, _key(fields), "r", theta)
    ahead = -axis_gap(sup, sup["toes"])
    assert len(ahead) > 0 and ahead.min() >= 0.0
    assert ahead.max() >= 0.05


@pytest.mark.parametrize("toe_axis", [False, True], ids=["myo_sim_axis", "toe_axis"])
@pytest.mark.parametrize("body", BODIES)
def test_forefoot_contacts_change_only_the_contact_geometry(
    body: str, toe_axis: bool
) -> None:
    base = _model(body, fix_forefoot_contacts=False, fix_toe_axis=toe_axis)
    fixed = _model(body, fix_forefoot_contacts=True, fix_toe_axis=toe_axis)
    for attr in ("nq", "nv", "nu", "ntendon", "njnt", "nbody"):
        assert getattr(base, attr) == getattr(fixed, attr), attr
    assert fixed.ngeom == base.ngeom + 2
    np.testing.assert_array_equal(base.jnt_range, fixed.jnt_range)
    np.testing.assert_allclose(base.body_mass, fixed.body_mass)
    np.testing.assert_allclose(base.body_inertia, fixed.body_inertia)
    np.testing.assert_allclose(base.qpos0, fixed.qpos0)
    for side in "rl":
        sb = tilt_support(
            body,
            _key({"fix_forefoot_contacts": False, "fix_toe_axis": toe_axis}),
            side,
            0.0,
        )
        sf = tilt_support(
            body,
            _key({"fix_forefoot_contacts": True, "fix_toe_axis": toe_axis}),
            side,
            0.0,
        )
        # Same sole plane, so the standing pose on a floor is unchanged.
        np.testing.assert_allclose(
            (sb["mt"] @ sb["up"]).min(), (sf["mt"] @ sf["up"]).min(), atol=1e-6
        )


MTP_HEIGHT = 0.02
"""Height [m] of the MTP axis above the sole in :func:`_rising_feet`."""


def _rising_feet() -> mujoco.MjModel:
    """Two feet on a floor, each hindfoot hinged at its MTP axis to a carrier on three
    slides, with the foot contact parameters of the ``contacts`` pass and the
    ``fix_forefoot_contacts`` capsule added by its builder pass. Position servos turn
    the hindfoot by ``pitch`` and the toes by ``mtp``."""
    from myosuite.core.fullbody_v2 import anatomy_midfoot_neck, contacts

    h = MTP_HEIGHT
    sole = (
        f'condim="{contacts.FOOT_CONDIM}" priority="{contacts.CONTACT_PRIORITY}" '
        f'friction="{" ".join(map(str, contacts.FOOT_FRICTION))}" '
        f'solref="{" ".join(map(str, contacts.CONTACT_SOLREF))}" '
        f'solimp="{" ".join(map(str, contacts.CONTACT_SOLIMP))}"'
    )
    servo = 'kp="5000" kv="50"'
    foot = f"""<body name="carrier_{{s}}" pos="0 {{y}} {h}">
      <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
      <joint type="slide" axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1e-3 1e-3 1e-3"/>
      <body name="calcn_{{s}}" pos="-0.15 0 0" quat="0.7071068 0.7071068 0 0">
        <joint name="pitch_{{s}}" pos="0.15 0 0" axis="0 0 1" armature="0.05"/>
        <geom name="foot_col1_{{s}}" type="capsule" size="0.01" {sole}
          fromto="0 {-h + 0.01} 0.02 0.12 {-h + 0.01} 0.02"/>
        <geom name="foot_col3_{{s}}" type="capsule" size="0.01" {sole}
          fromto="0 {-h + 0.01} -0.02 0.1 {-h + 0.01} -0.02"/>
        <body name="toes_{{s}}" pos="0.15 0 0">
          <joint name="mtp_angle_{{s}}" axis="0 0 1" armature="0.05"/>
          <geom name="bofoot_col1_{{s}}" type="capsule" size="0.009" {sole}
            fromto="0.02 {-h + 0.009} 0 0.06 {-h + 0.009} 0"/>
        </body>
      </body>
    </body>"""
    spec = mujoco.MjSpec.from_string(
        f"""<mujoco><option integrator="implicitfast" cone="elliptic"
        impratio="{contacts.IMPRATIO}"/>
        <worldbody><geom name="floor" type="plane" size="0 0 0.01"/>
        {foot.format(s="l", y=0.2)}{foot.format(s="r", y=-0.2)}</worldbody>
        <actuator><position joint="pitch_l" {servo}/><position joint="mtp_angle_l" {servo}/>
        <position joint="pitch_r" {servo}/><position joint="mtp_angle_r" {servo}/>
        </actuator></mujoco>"""
    )
    cfg = FullbodyV2SpecConfig(
        fix_toe_range=False,
        fix_windlass_pulley=False,
        fix_forefoot_contacts=True,
        fix_toe_axis=False,
    )
    anatomy_midfoot_neck.apply(spec, cfg)
    return spec.compile()


def test_heel_rise_does_not_slide_the_metatarsal_heads() -> None:
    """Heel rising at 3 rad/s over flat toes loaded with 800 N: the floor contact under
    the metatarsal heads does not slide and puts no friction moment on the MTP axis.

    The metatarsal heads roll on the plantar plate and sesamoids, which stay with the
    proximal phalanges (``fix_forefoot_contacts``: the capsule "stays there while the
    heel rises over flat toes"), so the skin under them does not slide on the floor. A
    capsule on the hindfoot turns in place instead: its contact slides at ``r omega``
    and friction (up to ``mu N r``) resists the heel rise about the MTP axis."""
    from myosuite.core.fullbody_v2.anatomy_midfoot_neck import metatarsal_head_geom

    m = _rising_feet()
    d = mujoco.MjData(m)
    floor, cap = m.geom("floor").id, m.geom(metatarsal_head_geom("r")).id
    carrier, jid = m.body("carrier_r").id, m.joint("mtp_angle_r").id
    load, omega, dt = 800.0, 3.0, m.opt.timestep
    f6, jac = np.zeros(6), np.zeros((3, m.nv))
    slip, ratio = [], []
    for k in range(int(0.35 / dt)):
        theta = omega * max(k * dt - 0.15, 0.0)
        d.ctrl[:] = [-theta, theta, -theta, theta]
        d.xfrc_applied[[carrier, m.body("carrier_l").id], 2] = -load
        mujoco.mj_step(m, d)
        if theta < 0.15:
            continue
        for i in range(d.ncon):
            c = d.contact[i]
            if {int(c.geom[0]), int(c.geom[1])} != {floor, cap}:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            sign = 1.0 if c.geom[0] == floor else -1.0
            f = sign * np.asarray(c.frame).reshape(3, 3).T @ f6[:3]
            moment = np.cross(c.pos - d.xanchor[jid], f) @ d.xaxis[jid]
            mujoco.mj_jac(m, d, jac, None, c.pos, int(m.geom_bodyid[cap]))
            slip.append(np.linalg.norm((jac @ d.qvel)[:2]))
            ratio.append(abs(moment) / (m.geom_friction[cap, 0] * f[2] * MTP_HEIGHT))
    assert slip, "the metatarsal-head capsule never touched the floor"
    print(f"slip {max(slip):.4f} m/s, friction moment {max(ratio):.3f} mu N r")
    assert max(slip) < 1e-3
    assert max(ratio) < 0.02
