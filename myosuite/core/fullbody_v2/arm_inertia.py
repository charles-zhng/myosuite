# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""de Leva 1996 arm segment centres of mass and radii of gyration (opt-in).

myo_sim's arms carry MoBL-ARMS's inertial parameters. Against de Leva (1996, Table 4,
males; joint-centre lengths), at ``qpos0``, per side:

* upper arm (``humerus``; the shoulder phantoms carry 1 g each): centre of mass at
  48.5 % of the shoulder-elbow length (de Leva 57.72 %), longitudinal radius of
  gyration 12.6 % (15.8 %);
* forearm (``ulna`` + ``radius``): transverse and longitudinal radii 30.6 % and 15.3 %
  (26.5 %, 12.1 %);
* hand (``lunate`` subtree, to the third MCP): centre of mass at 37.6 % of the
  wrist-MCP3 length (79.0 %, to MET3), radii 96-90 % (62.8, 51.3, 40.1 %).

Their masses (2.37, 1.59 and 0.53 % of body mass against 2.71, 1.62 and 0.61 %) are
within the spread of the norm and are kept, so the body's mass distribution and total
are unchanged. With ``enable_arm_inertia`` each segment gets de Leva's centre of
mass (on the line between its joint centres) and radii of gyration about it
(sagittal about the flexion axis, ``elbow_flexion`` or wrist ``flexion``, made normal
to the segment; transverse; longitudinal), as
:mod:`~myosuite.core.fullbody_v2.leg_inertia` does for the legs. Within a segment the
bodies that move against its root (the radius, articulated fingers) keep their
centres of mass; the root's rigid group (the root and the bodies welded to it) gets
one common centre of mass that puts the segment's at de Leva's. Every body then gets
its mass share of the segment inertia left after the parallel-axis terms, so the
segment totals are exact at ``qpos0``. The bodies' own inertia is not kept because
most of it is placeholder: myo_sim gives the radius ``1e-3`` kg m^2 on every axis
(MoBL-ARMS 4.4e-4, 8.9e-5 longitudinal, 4.0e-4) and each carpal, metacarpal and
phalanx ``1e-4`` (a 20 g bone with a 71 mm radius of gyration), which puts the hand's
radii at 90-97 % of its length. Joints, geometry, muscles and the trunk and neck
bodies are untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.leg_inertia import _set_inertia


@dataclass(frozen=True)
class ArmSegment:
    """de Leva's parameters of one arm segment and the model bodies that carry it.

    Attributes:
        root: Proximal body of the segment (without side suffix).
        stop: First body past the segment, or ``None`` for the whole subtree.
        proximal: Joint whose anchor is the proximal joint centre.
        distal: Joint whose anchor (or body whose origin) is the distal end.
        flexion: Joint whose axis is the flexion axis.
        com_fraction: Centre of mass from the proximal end, fraction of the length.
        gyration: Radii of gyration (sagittal, transverse, longitudinal), fractions
            of the length.
    """

    root: str
    stop: str | None
    proximal: str
    distal: str
    flexion: str
    com_fraction: float
    gyration: tuple[float, float, float]


DE_LEVA_ARM: dict[str, ArmSegment] = {
    "upper_arm": ArmSegment(
        "humerus", "ulna", "shoulder_elv", "elbow_flexion", "elbow_flexion",
        0.5772, (0.285, 0.269, 0.158),
    ),
    "forearm": ArmSegment(
        "ulna", "lunate", "elbow_flexion", "flexion", "elbow_flexion",
        0.4574, (0.276, 0.265, 0.121),
    ),
    "hand": ArmSegment(
        "lunate", None, "flexion", "3proxph", "flexion",
        0.7900, (0.628, 0.513, 0.401),
    ),
}  # fmt: skip
"""de Leva 1996 Table 4, males (hand: wrist joint centre to MET3, the third MCP)."""

TRIANGLE_MARGIN = 1e-3
"""Relative margin of the triangle inequality on the inertia left for the bodies.
With articulated fingers (``enable_fingers``) the extended fingers' parallel-axis
terms leave the hand's two smaller principal moments short of the largest; they are
raised just enough for a valid body inertia, which puts the hand's transverse and
longitudinal radii of gyration 1.4 % and 2.4 % above de Leva's."""


def _subtree(model: mujoco.MjModel, root: int, stop: int | None) -> list[int]:
    out = []
    for b in range(model.nbody):
        a = b
        while a > 0 and a != root and a != stop:
            a = model.body_parentid[a]
        if a == root and b != stop:
            out.append(b)
    return out


def _rigid_group(model: mujoco.MjModel, bodies: list[int], root: int) -> list[int]:
    """Bodies of *bodies* welded to *root* (no joint between them and it)."""
    out = []
    for b in bodies:
        a = b
        while a != root and model.body_jntnum[a] == 0:
            a = model.body_parentid[a]
        if a == root:
            out.append(b)
    return out


def _end(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0:
        return data.xanchor[model.joint(name).id].copy()
    return data.xpos[model.body(name).id].copy()


def _shift(d: np.ndarray) -> np.ndarray:
    return d @ d * np.eye(3) - np.outer(d, d)


def target_inertia(
    seg: ArmSegment, prox: np.ndarray, dist: np.ndarray, flex: np.ndarray, mass: float
) -> tuple[np.ndarray, np.ndarray]:
    """de Leva centre of mass and inertia tensor about it, in the world frame.

    Args:
        seg: Segment parameters.
        prox: Proximal joint centre [m].
        dist: Distal end [m].
        flex: Flexion axis (unit).
        mass: Segment mass [kg].

    Returns:
        ``(com, inertia)``: ``(3,)`` [m] and ``(3, 3)`` [kg m^2].
    """
    length = float(np.linalg.norm(dist - prox))
    u = (dist - prox) / length
    f = flex - (flex @ u) * u
    f /= np.linalg.norm(f)
    axes = np.stack([f, np.cross(u, f), u], 1)
    radii = np.asarray(seg.gyration) * length
    return prox + seg.com_fraction * (dist - prox), axes @ np.diag(
        mass * radii**2
    ) @ axes.T


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Give each arm segment de Leva's centre of mass and radii of gyration, masses kept.

    Idempotent: a second application finds the segments at their targets.

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config (unused; the pass has no parameters).

    Returns:
        *spec*.

    Raises:
        ValueError: If an arm body is missing, or the segment inertia left after
            the parallel-axis terms is not a valid body inertia.
    """
    del cfg
    model = spec.copy().compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    for side in ("r", "l"):
        for seg in DE_LEVA_ARM.values():
            names = [seg.root] + ([seg.stop] if seg.stop else [])
            missing = [n for n in names if spec.body(f"{n}_{side}") is None]
            if missing:
                raise ValueError(f"arm bodies {missing} ({side}) not found")
            root = model.body(f"{seg.root}_{side}").id
            stop = model.body(f"{seg.stop}_{side}").id if seg.stop else None
            bodies = _subtree(model, root, stop)
            rigid = [
                b for b in _rigid_group(model, bodies, root) if model.body_mass[b] > 0
            ]
            moving = [b for b in bodies if b not in rigid and model.body_mass[b] > 0]
            mass = float(model.body_mass[bodies].sum())
            com, inertia = target_inertia(
                seg,
                _end(model, data, f"{seg.proximal}_{side}"),
                _end(model, data, f"{seg.distal}_{side}"),
                data.xaxis[model.joint(f"{seg.flexion}_{side}").id],
                mass,
            )
            mr = float(model.body_mass[rigid].sum())
            moment = mass * com - sum(
                model.body_mass[b] * data.xipos[b] for b in moving
            )
            centre = {b: moment / mr for b in rigid}
            centre.update({b: data.xipos[b] for b in moving})
            rest = inertia - sum(
                model.body_mass[b] * _shift(c - com) for b, c in centre.items()
            )
            w, v = np.linalg.eigh(rest)
            if w[0] <= 0:
                raise ValueError(
                    f"{seg.root}_{side}: remainder inertia {w} is not positive"
                )
            # spread fingers can leave the two smaller moments short of the largest
            gap = (1 + TRIANGLE_MARGIN) * w[2] - w[0] - w[1]
            if gap > 0:
                rest = rest + 0.5 * gap * (v[:, :2] @ v[:, :2].T)
            for b, c in centre.items():
                rot = data.xmat[b].reshape(3, 3)
                body = spec.body(model.body(b).name)
                body.fullinertia = [np.nan] * 6
                _set_inertia(
                    body,
                    float(model.body_mass[b]),
                    rot.T @ (c - data.xpos[b]),
                    rot.T @ (model.body_mass[b] / mass * rest) @ rot,
                )
    return spec
