# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Wrist tendons ride on the proximal carpal row (opt-in, ``fix_wrist_wraps``;
also on with ``fix_wrist_range``).

MoBL-ARMS distributes wrist flexion between the radiocarpal and midcarpal joints,
half each, and carries every wrist wrap object (the FCR, FCU, ECRL and ECRB tori,
the PL ellipsoid) on its ``proximal_row`` body (Holzbaur et al. 2005: "Wrist motion
is distributed between the proximal and distal rows of carpal bones"). myo_sim
lumps both joints into one at the lunate and keeps the wraps (as via spheres) on the
lunate, which carries the whole hand: each wrist tendon then crosses the joint as one
segment from a forearm point to a point that turns with the hand, and the two come
into line with the flexion axis at about half MoBL-ARMS's angle. The moment arm falls
through zero there: FCR 4.6 mm at 55 deg of flexion, -7.9 mm at 70 deg; ECRL -1.3 mm
at -65 deg. Measured flexion-extension moment arms of these tendons stay about
constant over the whole range (Horii et al. 1993, 7 cadaver wrists; Brand & Hollister
1999; Garland et al. 2018, 10 cadaver wrists, tendon excursion).

This pass adds, on each arm, a light body ``proximal_row_<side>`` at the wrist
centre, inside the lunate, with a hinge about the flexion axis coupled to
``ROW_SHARE - 1`` times ``flexion_<side>``: it turns with the radius plus the full
deviation and :data:`ROW_SHARE` of the flexion. The hand keeps its kinematics. FCR,
FCU, ECRL and ECRB then pass a via point on that body where they cross the wrist: a
lunate wrap sphere that the neutral path only grazes (FCR, ECRL, ECRB: its entry and
exit points coincide) is replaced by a site there, and FCU's pisiform point (a
proximal-row bone) moves to the new body.

ECU crosses from a wrap sphere on the radius (a via point at neutral, made a site)
straight to the fifth metacarpal. A proximal-row via point would reverse its deviation
moment arm at about 12 deg of ulnar deviation, because the row follows the full
deviation. Its flexion moment arm instead falls to -0.1 mm at 75 deg as the tendon
cuts across the dorsal carpus, which the bone prevents: a cylinder coaxial with the
flexion axis, fixed to the hand, of radius :data:`ECU_FLOOR_MM`, holds the tendon off
it where the straight path would pass nearer the axis.

Every new via point is on the neutral path and the floor does not touch it there, so
neutral-pose path lengths, and with them the tendon slack lengths of
:mod:`~myosuite.core.fullbody_v2.muscle_params`, are kept. Muscles whose paths now
sweep beyond their ``lengthrange`` get it widened with their optimal fibre and tendon
lengths kept (as :mod:`~myosuite.core.fullbody_v2.wrist_range` does). PL keeps its
path: no measured moment arm away from the neutral wrist was found for it. Upstream,
the proximal row belongs in myo_sim's ``myoarm_r_chain.xml`` and the mirrored left arm.
"""

from __future__ import annotations

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.couplings import BASE_SOLREF, DAMPRATIO
from myosuite.core.fullbody_v2.wrapping import (
    PathElement,
    rewrite_tendon_paths,
    tendon_path,
)

ROW_SHARE = 0.5
"""Share of wrist flexion at the radiocarpal joint (the proximal row's rotation).

Lunate rotation over capitate rotation: 46 % in flexion and 68 % in extension in vivo
(Wolfe, Neu & Crisco 2000, J Hand Surg 25A:860, CT of 20 wrists of 10 adults); 50 %
and 52 % in vitro (Kaufmann et al. 2006, J Hand Surg 31A:1142, 8 cadaver wrists);
MoBL-ARMS's 0.5 lies within both.
"""

ROW_MUSCLES: tuple[str, ...] = ("FCR", "FCU", "ECRL", "ECRB")
"""Muscles routed over a proximal-row via point."""
MUSCLES: tuple[str, ...] = (*ROW_MUSCLES, "ECU")

ECU_FLOOR_MM = 5.6
"""Radius [mm] of ECU's dorsal floor: the mean of its measured flexion-extension moment
arms with the forearm mid-prone, 4.0 (Garland et al. 2018, Table 1, tendon excursion,
10 cadaver wrists, SD 0.9), 5.7 (Brand & Hollister) and 7.1 (Loren et al. 1996), the
last two as plotted by Gonzalez et al. 1997 at neutral."""

SIDES: tuple[str, ...] = ("r", "l")
PROXIMAL_ROW_BONES: tuple[str, ...] = ("scaphoid", "lunate", "triquetrum", "pisiform")
"""myo_sim bodies of the proximal carpal row (stems)."""

ROW_MASS = 1e-3
"""Mass [kg] of the proximal-row body (it carries only via points)."""
ROW_INERTIA = 1e-7
"""Principal inertia [kg m^2] of the proximal-row body."""

_SITE = int(mujoco.mjtWrap.mjWRAP_SITE)
_SPHERE = int(mujoco.mjtWrap.mjWRAP_SPHERE)
_CYLINDER = int(mujoco.mjtWrap.mjWRAP_CYLINDER)
_VIA_TOL = 1e-3
"""Largest gap [m] between a replaced sphere's entry and exit points at neutral."""


def row_body(side: str) -> str:
    """Name of the proximal-row body on *side*."""
    return f"proximal_row_{side}"


def row_joint(side: str) -> str:
    """Name of the proximal-row hinge on *side*."""
    return f"proximal_row_flexion_{side}"


def floor_geom(side: str) -> str:
    """Name of ECU's dorsal floor cylinder on *side*."""
    return f"ECU_wrist_floor_{side}"


def via_site(muscle: str, side: str) -> str:
    """Name of *muscle*'s via point on the proximal row."""
    return f"{muscle}_proximal_row_{side}"


def _actuator(muscle: str, side: str) -> str:
    return muscle if side == "r" else f"{muscle}_l"


def _subtree(model: mujoco.MjModel, root: int) -> set[int]:
    out = {root}
    for b in range(root + 1, model.nbody):
        if model.body_parentid[b] in out:
            out.add(b)
    return out


def _element_body(model: mujoco.MjModel, wtype: int, name: str | None) -> int:
    if name is None:
        raise ValueError("wrist tendon path element has no object")
    if wtype == _SITE:
        return int(model.site_bodyid[model.site(name).id])
    return int(model.geom_bodyid[model.geom(name).id])


def _neutral_data(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    for side in SIDES:
        for j in (f"flexion_{side}", f"deviation_{side}"):
            data.qpos[model.jnt_qposadr[model.joint(j).id]] = 0.0
    mujoco.mj_forward(model, data)
    return data


def _path_points(data: mujoco.MjData, tendon: int) -> np.ndarray:
    """World points of a tendon's path (sites and wrap tangent points)."""
    adr, num = data.ten_wrapadr[tendon], data.ten_wrapnum[tendon]
    return data.wrap_xpos.reshape(-1, 3)[adr : adr + num]


def _crossing(model: mujoco.MjModel, path: list[PathElement], side: str) -> int:
    """Index of the first path element on the hand (the previous one is on the forearm)."""
    if any(w[0] not in (_SITE, _SPHERE, _CYLINDER) for w in path):
        raise ValueError("wrist tendon path has a non-spatial element")
    hand = _subtree(model, model.body(f"lunate_{side}").id)
    on_hand = [_element_body(model, w[0], w[1]) in hand for w in path]
    k = on_hand.index(True)
    if k == 0 or not all(on_hand[k:]):
        raise ValueError("wrist tendon path does not cross the wrist once")
    return k


def _point(
    model: mujoco.MjModel, data: mujoco.MjData, tendon: int, w: PathElement
) -> np.ndarray:
    """World point of a path element at neutral (a grazed sphere's touch point)."""
    if w[0] == _SITE:
        return data.site_xpos[model.site(w[1]).id].copy()
    gid = model.geom(w[1]).id
    pts = _path_points(data, tendon)
    gap = np.linalg.norm(pts - data.geom_xpos[gid], axis=1)
    pts = pts[np.abs(gap - model.geom_size[gid, 0]) < 1e-6]
    if len(pts) != 2 or np.linalg.norm(pts[0] - pts[1]) > _VIA_TOL:
        raise ValueError(
            f"{w[1]} is not a via point of its tendon at the neutral wrist"
        )
    return 0.5 * (pts[0] + pts[1])


def _closest_on_segment(
    a: np.ndarray, b: np.ndarray, centre: np.ndarray, axis: np.ndarray
) -> np.ndarray:
    """Point of segment ``a b`` closest to the line ``centre + t axis``."""
    pa, pb = (p - centre - axis * ((p - centre) @ axis) for p in (a, b))
    d = pb - pa
    t = float(np.clip(-(pa @ d) / (d @ d), 0.0, 1.0))
    return a + t * (b - a)


def _plan(
    spec: mujoco.MjSpec, model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[list[tuple[str, str, np.ndarray]], dict[str, list[PathElement]]]:
    """New sites ``(body, name, world point)`` and the new tendon paths."""
    sites: list[tuple[str, str, np.ndarray]] = []
    paths: dict[str, list[PathElement]] = {}
    row_bones = {f"{b}_{s}" for b in PROXIMAL_ROW_BONES for s in SIDES}
    for side in SIDES:
        lunate = model.body(f"lunate_{side}").id
        joint = model.joint(f"flexion_{side}").id
        axis = data.xmat[lunate].reshape(3, 3) @ model.jnt_axis[joint]
        centre = data.xanchor[joint].copy()
        for muscle in MUSCLES:
            tid = int(model.actuator(_actuator(muscle, side)).trnid[0])
            tname = model.tendon(tid).name
            path = tendon_path(spec.tendon(tname))
            k = _crossing(model, path, side)
            a, b = path[k - 1], path[k]
            pa, pb = _point(model, data, tid, a), _point(model, data, tid, b)
            body = model.body(_element_body(model, b[0], b[1])).name
            if muscle in ROW_MUSCLES:
                if not (
                    (b[0] == _SPHERE and body == f"lunate_{side}")
                    or (b[0] == _SITE and body in row_bones)
                ):
                    raise ValueError(f"{tname} does not cross onto the proximal row")
                name = via_site(muscle, side)
                sites.append((row_body(side), name, pb))
                path[k] = (_SITE, name, None, None, None)
            else:
                if a[0] == _SPHERE:
                    fore = f"{muscle}_wrist_via_{side}"
                    host = model.body(_element_body(model, a[0], a[1])).name
                    sites.append((host, fore, pa))
                    path[k - 1] = (_SITE, fore, None, None, None)
                side_site = f"{floor_geom(side)}_side"
                near = _closest_on_segment(pa, pb, centre, axis)
                sites.append((f"lunate_{side}", side_site, near))
                path.insert(k, (_CYLINDER, floor_geom(side), side_site, None, None))
            paths[tname] = path
    return sites, paths


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the proximal carpal row and ECU's floor, and route the wrist tendons.

    Idempotent: a spec that already has the proximal-row bodies is returned as it is.

    Args:
        spec: Uncompiled full-body spec (after the muscle-parameter pass).
        cfg: Builder config: ``fix_couplings`` and ``coupling_timeconst`` set the
            coupling's ``solref`` as :mod:`~myosuite.core.fullbody_v2.couplings`
            does; ``solimp`` is that of myo_sim's joint couplings.

    Returns:
        *spec*.

    Raises:
        ValueError: If a wrist tendon does not cross the wrist once, does not cross
            onto a lunate wrap sphere or proximal-row bone (FCR, FCU, ECRL, ECRB), or
            a wrap sphere bounding its crossing segment is more than a via point at
            neutral.
    """
    from myosuite.core.fullbody_v2.wrist_range import (  # noqa: PLC0415
        widen_length_ranges,
    )

    if all(spec.body(row_body(s)) is not None for s in SIDES):
        return spec
    solimp = next(
        list(e.solimp) for e in spec.equalities if e.type == mujoco.mjtEq.mjEQ_JOINT
    )
    before = spec.copy().compile()
    data = _neutral_data(before)
    sites, paths = _plan(spec, before, data)
    solref = (
        [float(cfg.coupling_timeconst), DAMPRATIO]
        if cfg.fix_couplings
        else list(BASE_SOLREF)
    )
    for side in SIDES:
        joint = before.joint(f"flexion_{side}").id
        lunate = spec.body(f"lunate_{side}")
        body = lunate.add_body(name=row_body(side), pos=before.jnt_pos[joint].tolist())
        body.mass = ROW_MASS
        body.ipos = [0.0, 0.0, 0.0]
        body.inertia = [ROW_INERTIA] * 3
        body.explicitinertial = True
        hinge = body.add_joint(
            name=row_joint(side),
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=before.jnt_axis[joint].tolist(),
            pos=[0.0, 0.0, 0.0],
        )
        hinge.limited = mujoco.mjtLimited.mjLIMITED_FALSE
        hinge.damping = [0.0, 0.0, 0.0]
        hinge.stiffness = [0.0, 0.0, 0.0]
        eq = spec.add_equality(
            name=f"{row_joint(side)}_con",
            type=mujoco.mjtEq.mjEQ_JOINT,
            name1=row_joint(side),
            name2=f"flexion_{side}",
            objtype=mujoco.mjtObj.mjOBJ_JOINT,
        )
        eq.data = [0.0, ROW_SHARE - 1.0, 0.0, 0.0, 0.0] + [0.0] * (len(eq.data) - 5)
        eq.solref = solref
        eq.solimp = solimp
        quat = np.zeros(4)
        mujoco.mju_quatZ2Vec(quat, before.jnt_axis[joint])
        lunate.add_geom(
            name=floor_geom(side),
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[ECU_FLOOR_MM / 1e3, 0.01, 0.0],
            pos=before.jnt_pos[joint].tolist(),
            quat=quat.tolist(),
            contype=0,
            conaffinity=0,
            group=3,
            density=0.0,
            rgba=[0.19, 0.83, 0.78, 0.2],
        )
    for host, name, point in sites:
        if host.startswith("proximal_row_"):
            # the row body sits at the joint centre with the lunate's orientation
            lunate = before.body(f"lunate_{host.rsplit('_', 1)[1]}").id
            joint = before.joint(f"flexion_{host.rsplit('_', 1)[1]}").id
            origin = data.xanchor[joint]
            rot = data.xmat[lunate].reshape(3, 3)
        else:
            bid = before.body(host).id
            origin, rot = data.xpos[bid], data.xmat[bid].reshape(3, 3)
        spec.body(host).add_site(
            name=name, pos=((point - origin) @ rot).tolist(), group=3
        )
    rewrite_tendon_paths(spec, paths)
    after = spec.copy().compile()
    acts = [after.actuator(_actuator(m, s)).id for s in SIDES for m in MUSCLES]
    return widen_length_ranges(spec, before, after, acts)
