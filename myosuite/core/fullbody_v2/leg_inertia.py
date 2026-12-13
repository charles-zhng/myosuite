# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""de Leva 1996 leg segment inertia (opt-in).

myo_sim's ``myofullbody`` legs do not follow any published anthropometry. Per side,
against de Leva (1996, Table 4, males; joint-centre segment lengths) at the body's
84.3 kg and its own segment lengths:

* thigh (``femur`` + ``patella``) 8.43 kg, 10.0 % of body mass (de Leva 14.16 %;
  Rajagopal 2016 12.3 %; Camargo's gait2392 subject models 12.4 %); centre of mass at
  0.484 of the hip-knee length from the hip (de Leva 0.410, Rajagopal 0.417);
* shank radius of gyration about the flexion axis 0.356 of its length (de Leva
  0.251, Rajagopal 0.293, gait2392 0.27): twice de Leva's moment of inertia;
* trunk 51.9 % of body mass (de Leva 43.5 %), which holds the thighs' deficit.

With ``enable_leg_inertia`` each thigh and shank gets de Leva's mass fraction, centre
of mass on the line between its joint centres (at ``qpos0``) and radii of gyration
(sagittal about the flexion axis, transverse, longitudinal); each foot (the
``talus`` subtree) is rescaled to de Leva's 1.37 %. The leg mass change is taken from
the trunk bodies in proportion to their masses (their centres of mass and radii of
gyration kept), so the total mass is unchanged and the trunk lands at 44.1 %. Joints,
geometry and muscles are untouched, so clips fitted to the default body stay valid.
The pass runs before subject scaling, which keeps the mass distribution.

de Leva P (1996) Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters.
J Biomech 29(9):1223-1230, doi:10.1016/0021-9290(95)00178-6.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite.biomechanics.fullbody_parity import SEGMENT_ROOTS
from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig


@dataclass(frozen=True)
class SegmentInertia:
    """de Leva's parameters of one long-bone segment.

    Attributes:
        body: Model body that carries the segment (without side suffix).
        distal: Child body at the distal joint centre.
        mass_fraction: Segment mass over body mass.
        com_fraction: Centre of mass from the proximal joint centre, fraction of the
            joint-centre length.
        gyration: Radii of gyration as fractions of the length: sagittal (about the
            flexion axis), transverse (about the anteroposterior axis), longitudinal.
    """

    body: str
    distal: str
    mass_fraction: float
    com_fraction: float
    gyration: tuple[float, float, float]


DE_LEVA_MALE: dict[str, SegmentInertia] = {
    "thigh": SegmentInertia("femur", "tibia", 0.1416, 0.4095, (0.329, 0.329, 0.149)),
    "shank": SegmentInertia("tibia", "talus", 0.0433, 0.4395, (0.251, 0.246, 0.102)),
}
"""de Leva 1996 Table 4, males (shank: knee to ankle joint centre)."""

FOOT_MASS_FRACTION = 0.0137
"""de Leva 1996 Table 4, male foot."""

FOOT_ROOT = "talus"
"""The foot is this body's subtree."""

_LIMB_ROOTS = re.compile(rf"^(?:{'|'.join(p for _, p in SEGMENT_ROOTS)})$")
"""Bodies that start a non-trunk segment (``fullbody_parity.SEGMENT_ROOTS``)."""


def _children(spec: mujoco.MjSpec) -> dict[str, list[mujoco.MjsBody]]:
    out: dict[str, list[mujoco.MjsBody]] = {}
    stack = [spec.worldbody]
    while stack:
        b = stack.pop()
        out[b.name] = list(b.bodies)
        stack.extend(out[b.name])
    return out


def _subtree(children: dict[str, list[mujoco.MjsBody]], root: mujoco.MjsBody,
             stop: str | None = None) -> list[mujoco.MjsBody]:  # fmt: skip
    out, stack = [], [root]
    while stack:
        b = stack.pop()
        if stop is not None and b.name == stop:
            continue
        out.append(b)
        stack.extend(children[b.name])
    return out


def _bare(name: str) -> str:
    return "_".join(t for t in name.split("_") if t not in ("r", "l"))


def trunk_bodies(spec: mujoco.MjSpec) -> list[mujoco.MjsBody]:
    """Bodies outside every limb and head segment."""
    children = _children(spec)
    out, stack = [], list(children[spec.worldbody.name])
    while stack:
        b = stack.pop()
        if _LIMB_ROOTS.match(_bare(b.name)):
            continue
        out.append(b)
        stack.extend(children[b.name])
    return out


def set_inertia(
    body: mujoco.MjsBody, mass: float, com: np.ndarray, inertia: np.ndarray
) -> None:
    """Set a body's mass, centre of mass and full inertia matrix (body frame)."""
    w, R = np.linalg.eigh(inertia)
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    body.explicitinertial = True
    body.mass = float(mass)
    body.ipos = [float(x) for x in com]
    body.iquat = [float(x) for x in q]
    body.inertia = [float(x) for x in w]


def _scale(body: mujoco.MjsBody, model: mujoco.MjModel, k: float) -> None:
    """Scale a body's compiled mass and inertia by *k* (made explicit)."""
    i = model.body(body.name).id
    body.explicitinertial = True
    body.mass = float(model.body_mass[i] * k)
    body.ipos = [float(x) for x in model.body_ipos[i]]
    body.iquat = [float(x) for x in model.body_iquat[i]]
    body.inertia = [float(x * k) for x in model.body_inertia[i]]


def segment_inertia(
    seg: SegmentInertia, distal_pos: np.ndarray, mass: float
) -> tuple[np.ndarray, np.ndarray]:
    """Centre of mass and inertia tensor (body frame) of a de Leva segment.

    Args:
        seg: Segment parameters.
        distal_pos: Distal joint centre in the segment body's frame [m] (the proximal
            one is the body origin).
        mass: Segment mass [kg].

    Returns:
        ``(com, inertia)``: ``(3,)`` [m] and ``(3, 3)`` about the centre of mass
        [kg m^2]; the body's z axis is taken as the flexion axis.
    """
    length = float(np.linalg.norm(distal_pos))
    u = distal_pos / length
    z = np.array([0.0, 0.0, 1.0]) - u[2] * u
    z /= np.linalg.norm(z)
    x = np.cross(u, z)
    r_sag, r_trans, r_long = (g * length for g in seg.gyration)
    axes = np.stack([x, u, z], 1)
    inertia = axes @ np.diag(mass * np.array([r_trans, r_long, r_sag]) ** 2) @ axes.T
    return seg.com_fraction * distal_pos, inertia


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Give the thighs, shanks and feet de Leva's inertia, the trunk the difference.

    Idempotent: a second application finds the legs at their targets and moves no
    mass.

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config (unused; the pass has no parameters).

    Returns:
        *spec*.

    Raises:
        ValueError: If a leg body is missing.
    """
    del cfg
    model = spec.copy().compile()
    mass_of = {
        model.body(i).name: float(model.body_mass[i]) for i in range(model.nbody)
    }
    children = _children(spec)
    total = float(model.body_subtreemass[0])
    before = after = 0.0
    for side in ("r", "l"):
        for seg in DE_LEVA_MALE.values():
            body, distal = (
                spec.body(f"{seg.body}_{side}"),
                spec.body(f"{seg.distal}_{side}"),
            )
            if body is None or distal is None:
                raise ValueError(
                    f"leg body {seg.body}_{side} or {seg.distal}_{side} not found"
                )
            others = [
                b for b in _subtree(children, body, distal.name) if b.name != body.name
            ]
            rest = sum(mass_of[b.name] for b in others)
            before += mass_of[body.name]
            mass = seg.mass_fraction * total - rest
            com, inertia = segment_inertia(
                seg, np.asarray(distal.pos, dtype=float), mass
            )
            set_inertia(body, mass, com, inertia)
            after += mass
        foot = _subtree(children, spec.body(f"{FOOT_ROOT}_{side}"))
        fm = sum(mass_of[b.name] for b in foot)
        k = FOOT_MASS_FRACTION * total / fm
        before += fm
        after += fm * k
        if not np.isclose(k, 1.0, rtol=1e-12):
            for b in foot:
                if mass_of[b.name] > 0:
                    _scale(b, model, k)
    trunk = [b for b in trunk_bodies(spec) if mass_of[b.name] > 0]
    tm = sum(mass_of[b.name] for b in trunk)
    k = (tm - (after - before)) / tm
    if not np.isclose(k, 1.0, rtol=1e-12):
        for b in trunk:
            _scale(b, model, k)
    return spec
