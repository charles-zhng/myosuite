# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P3.14 (research prototype): scapulothoracic gliding.

myo_sim's shoulder is MoBL-ARMS (Holzbaur et al. 2005): ``thorax -> clavicle
(sternoclavicular r2, r3) -> clavphant (unrotscap r3, r2) -> scapula
(acromioclavicular r2, r3, r1) -> scapphant (unrothum r1, r3, r2) -> humphant
(elv_angle) -> humphant1 (shoulder_elv, shoulder1_r2) -> humerus
(shoulder_rot)``. Ten joint equalities make every clavicle/scapula joint a
linear function of ``shoulder_elv`` (the de Groot & Brand 2001 regression), and
each ``unrot*`` joint the negative of its clavicle/scapula joint, so the
phantom frames undo the girdle rotation: the humerus is oriented by
thoracohumeral angles while the glenohumeral centre moves with the scapula.

The five girdle joints per side are already DoFs; the rhythm only constrains
them. This pass:

* re-points every ``unrot*`` equality from ``shoulder_elv`` to its girdle joint
  (``unrot = -girdle``), which is the same constraint while the girdle follows
  the rhythm and keeps the thoracohumeral coordinates when it does not;
* ``"coupled"`` mode: nothing else, so the kinematics are the base model's;
* ``"spring"`` / ``"free"``: deletes the five rhythm equalities, widens the
  girdle ranges by ``free_range_margin``, and (spring) adds one fixed-tendon
  spring ``q - c q_elv`` per girdle joint;
* adds the scapulothoracic constraint of ``scapula_thorax_constraint`` (not in
  coupled mode): ``"contact"`` puts spheres on the medial-border landmarks
  (``TS``, ``AI``) and a thorax ellipsoid on the torso, paired frictionlessly,
  with sphere radii equal to each landmark's gap to the ellipsoid at rest;
  ``"tendon"`` holds each landmark at its rest distance from the ellipsoid
  centre with a tendon equality (a bilateral sphere, not the ellipsoid).

No DoF is added in any mode. Names added: ``scapglide_*``.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.scapula_params import load_scapula_params

PREFIX = "scapglide_"
SIDES = ("r", "l")
MASTER = "shoulder_elv"
GIRDLE: tuple[tuple[str, str], ...] = (
    ("sternoclavicular_r2", "unrotscap_r2"),
    ("sternoclavicular_r3", "unrotscap_r3"),
    ("acromioclavicular_r1", "unrothum_r1"),
    ("acromioclavicular_r2", "unrothum_r2"),
    ("acromioclavicular_r3", "unrothum_r3"),
)
"""(girdle joint, phantom joint that undoes it), without the side suffix."""

MASTER_RANGE = (0.0, np.pi)
"""``shoulder_elv`` range over which the rhythm sets the base girdle ranges."""

_EQ_JOINT = int(mujoco.mjtEq.mjEQ_JOINT)


def _eq_of(spec: mujoco.MjSpec, dependent: str) -> mujoco.MjsEquality | None:
    for e in spec.equalities:
        if int(e.type) == _EQ_JOINT and e.name1 == dependent:
            return e
    return None


def rhythm_coefficients(spec: mujoco.MjSpec, side: str) -> dict[str, float]:
    """Slope ``c`` of each girdle joint on ``shoulder_elv`` (``q = c q_elv``).

    Read from the base equalities, or from the spring tendons once freed.

    Raises:
        ValueError: If a girdle joint is neither linearly coupled to
            ``shoulder_elv`` nor carried by this pass's spring tendon.
    """
    out = {}
    master = f"{MASTER}_{side}"
    for girdle, _ in GIRDLE:
        name = f"{girdle}_{side}"
        eq = _eq_of(spec, name)
        if eq is not None:
            data = np.asarray(eq.data[:5], dtype=float)
            if eq.name2 != master or data[0] != 0 or np.any(data[2:]):
                raise ValueError(f"{name}: expected a linear coupling to {master}")
            out[girdle] = float(data[1])
            continue
        ten = spec.tendon(PREFIX + name)
        if ten is None:
            raise ValueError(f"{name} has no rhythm coupling and no spring tendon")
        out[girdle] = float(ten.info.split("=")[1])
    return out


def _check_and_retarget_undo(spec: mujoco.MjSpec, side: str) -> None:
    master = f"{MASTER}_{side}"
    for girdle, undo in GIRDLE:
        g, u = f"{girdle}_{side}", f"{undo}_{side}"
        if spec.joint(g) is None or spec.joint(u) is None:
            raise ValueError(f"Girdle joint {g} or {u} missing")
        eq = _eq_of(spec, u)
        if eq is None:
            raise ValueError(f"{u} is not coupled")
        data = np.asarray(eq.data[:5], dtype=float)
        if eq.name2 == g and np.allclose(data, [0, -1, 0, 0, 0]):
            continue
        geq = _eq_of(spec, g)
        if eq.name2 != master or geq is None or geq.name2 != master:
            raise ValueError(f"{u}: unexpected coupling {eq.name2}")
        if not np.allclose(data, -np.asarray(geq.data[:5])):
            raise ValueError(f"{u} does not undo {g}")
        eq.name2 = g
        eq.data[:5] = [0.0, -1.0, 0.0, 0.0, 0.0]


def _free(spec: mujoco.MjSpec, side: str, cfg: FullbodyV2SpecConfig) -> None:
    params = load_scapula_params()
    coef = rhythm_coefficients(spec, side)
    margin = float(params.free_range_margin.value)
    k = float(params.rhythm_stiffness.value)
    for girdle, undo in GIRDLE:
        name = f"{girdle}_{side}"
        eq = _eq_of(spec, name)
        if eq is not None:
            spec.delete(eq)
        ends = sorted(coef[girdle] * np.array(MASTER_RANGE))
        lo, hi = ends[0] - margin, ends[1] + margin
        spec.joint(name).range = [lo, hi]
        spec.joint(f"{undo}_{side}").range = [-hi, -lo]
        ten = spec.tendon(PREFIX + name)
        if cfg.scapula_glide_mode == "spring":
            if ten is None:
                ten = spec.add_tendon(name=PREFIX + name)
                ten.wrap_joint(name, 1.0)
                ten.wrap_joint(f"{MASTER}_{side}", -coef[girdle])
            ten.stiffness = [k, 0.0, 0.0]
            ten.springlength = [0.0, 0.0]
            ten.info = f"c={coef[girdle]!r}"
        elif ten is not None:
            spec.delete(ten)


def ellipsoid_gap(p: np.ndarray, center: np.ndarray, radii: np.ndarray) -> float:
    """Signed distance [m] of *p* from an axis-aligned ellipsoid (negative inside)."""
    q = np.abs(np.asarray(p, float) - center)
    r2 = radii**2
    inside = np.sum((q / radii) ** 2) < 1.0

    def f(t: float) -> float:
        return float(np.sum((radii * q / (t + r2)) ** 2) - 1.0)

    if inside:
        # interior points with q_i = 0 on a short axis are not handled exactly
        lo, hi = -r2[q > 0].min() * (1 - 1e-12), 0.0
    else:
        lo, hi = 0.0, 1.0
        while f(hi) > 0:
            hi *= 2.0
    t = brentq(f, lo, hi, xtol=1e-14)
    x = r2 * q / (t + r2)
    dist = float(np.linalg.norm(q - x))
    return -dist if inside else dist


def _rest_landmarks(spec: mujoco.MjSpec, side: str) -> dict[str, np.ndarray]:
    """Landmarks in the torso frame at the coupled ``qpos0``."""
    model = spec.copy().compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    tor, sc = model.body("torso").id, model.body(f"scapula_{side}").id
    rt, rs = data.xmat[tor].reshape(3, 3), data.xmat[sc].reshape(3, 3)
    params = load_scapula_params()
    return {
        n: rt.T @ (rs @ params.landmark(n, side) + data.xpos[sc] - data.xpos[tor])
        for n in params.landmarks
    }


def _add_thorax_constraint(
    spec: mujoco.MjSpec, side: str, kind: str, rest: dict[str, np.ndarray]
) -> None:
    params = load_scapula_params()
    center, radii = params.ellipsoid(side)
    torso, scap = spec.body("torso"), spec.body(f"scapula_{side}")
    if kind == "contact":
        ell = PREFIX + f"thorax_{side}"
        if spec.geom(ell) is None:
            torso.add_geom(
                name=ell,
                type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                size=radii.tolist(),
                pos=center.tolist(),
                contype=0,
                conaffinity=0,
                density=0.0,
                group=5,
                rgba=[0.6, 0.6, 0.9, 0.3],
            )
        for lm in params.contact_landmarks:
            name = PREFIX + f"{lm}_{side}"
            gap = ellipsoid_gap(rest[lm], center, radii)
            if gap <= 0:
                raise ValueError(f"{lm}_{side} is inside the thorax ellipsoid at rest")
            if spec.geom(name) is None:
                scap.add_geom(
                    name=name,
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[gap, 0.0, 0.0],
                    pos=params.landmark(lm, side).tolist(),
                    contype=0,
                    conaffinity=0,
                    density=0.0,
                    group=5,
                    rgba=[0.9, 0.6, 0.6, 0.3],
                )
                spec.add_pair(name=name, geomname1=ell, geomname2=name, condim=1)
    elif kind == "tendon":
        csite = PREFIX + f"center_{side}"
        if spec.site(csite) is None:
            torso.add_site(name=csite, pos=center.tolist(), group=5)
        for lm in params.contact_landmarks:
            name = PREFIX + f"{lm}_{side}"
            if spec.tendon(name) is not None:
                continue
            scap.add_site(name=name, pos=params.landmark(lm, side).tolist(), group=5)
            ten = spec.add_tendon(name=name)
            ten.wrap_site(csite)
            ten.wrap_site(name)
            spec.add_equality(
                name=name,
                type=mujoco.mjtEq.mjEQ_TENDON,
                name1=name,
                data=np.zeros(12).tolist(),
            )


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Re-express or free the MoBL-ARMS shoulder rhythm in place (see module doc).

    Idempotent. Touches only the ten girdle/phantom joint equalities and ranges
    per side, and adds ``scapglide_*`` tendons, geoms, sites, pairs and
    equalities.

    Args:
        spec: Uncompiled full-body spec (before ``passive_params``, which then
            treats freed girdle joints as independent DoFs).
        cfg: Builder config; reads ``scapula_glide_mode`` and
            ``scapula_thorax_constraint``.

    Returns:
        *spec*.

    Raises:
        ValueError: If the girdle joints or their couplings are not myo_sim's,
            or for an unknown mode.
    """
    mode, kind = cfg.scapula_glide_mode, cfg.scapula_thorax_constraint
    if mode not in ("coupled", "spring", "free"):
        raise ValueError(f"Unknown scapula_glide_mode {mode!r}")
    if kind not in ("contact", "tendon", "none"):
        raise ValueError(f"Unknown scapula_thorax_constraint {kind!r}")
    for side in SIDES:
        _check_and_retarget_undo(spec, side)
    if mode == "coupled":
        return spec
    rest = {side: _rest_landmarks(spec, side) for side in SIDES}
    for side in SIDES:
        _free(spec, side, cfg)
        if kind != "none":
            _add_thorax_constraint(spec, side, kind, rest[side])
    return spec


# -------------------------------------------------------------------- analysis


def landmarks_in_torso(
    model: mujoco.MjModel, data: mujoco.MjData, side: str = "r"
) -> dict[str, np.ndarray]:
    """``AI``, ``TS``, ``AA`` in the torso frame (after kinematics), left mirrored to right."""
    params = load_scapula_params()
    tor, sc = model.body("torso").id, model.body(f"scapula_{side}").id
    rt, rs = data.xmat[tor].reshape(3, 3), data.xmat[sc].reshape(3, 3)
    flip = np.array([1.0, 1.0, -1.0]) if side == "l" else np.ones(3)
    return {
        n: flip
        * (rt.T @ (rs @ params.landmark(n, side) + data.xpos[sc] - data.xpos[tor]))
        for n in params.landmarks
    }


def isb_scapula_angles(points: dict[str, np.ndarray]) -> np.ndarray:
    """Scapula-to-thorax angles [deg]: internal rotation, upward rotation, posterior tilt.

    ISB (Wu et al. 2005) scapula frame from ``AA``, ``TS``, ``AI`` and a
    Y-X'-Z'' sequence relative to the torso frame (taken as the ISB thorax
    frame: x anterior, y up, z right), signed as Ludewig et al. (2009) report
    the right side.

    Args:
        points: Landmarks in the (right-handed, right-side) torso frame.
    """
    z = points["AA"] - points["TS"]
    z /= np.linalg.norm(z)
    x = np.cross(points["AI"] - points["AA"], points["TS"] - points["AA"])
    x /= np.linalg.norm(x)
    if x[0] < 0:
        x = -x
    y = np.cross(z, x)
    ry, rx, rz = Rotation.from_matrix(np.stack([x, y, z], axis=1)).as_euler(
        "YXZ", degrees=True
    )
    return np.array([ry, -rx, rz])


def thorax_gaps(
    model: mujoco.MjModel, data: mujoco.MjData, side: str = "r"
) -> dict[str, float]:
    """Signed distance [m] of each contact landmark from the thorax ellipsoid."""
    params = load_scapula_params()
    center, radii = params.ellipsoid("r")
    pts = landmarks_in_torso(model, data, side)
    return {n: ellipsoid_gap(pts[n], center, radii) for n in params.contact_landmarks}
