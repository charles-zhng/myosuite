# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Gastrocnemius paths over the posterior femoral condyles (``fix_gastrocnemius_condyles``, opt-in).

Rajagopal 2016 places both gastrocnemius origins inside the distal femur (the medial
head 16 mm anterior of the knee centre) and routes them out with
``Gastroc_at_condyles``, a 25 mm cylinder centred 13 mm anterior of the knee centre
that contains the medial origin, so OpenSim's own length derivative gives the medial
head -0.4 mm about the knee at full extension. myo_sim drops that wrap: near
extension the straight path then runs about 29 mm deep through the medial condyle,
and the medial head's knee flexion moment arm is 10.3 mm at 0 deg and 14.7 mm at
10 deg, below every measurement (Buford et al. 1997, Spoor & van Leeuwen 1992,
Wretenberg et al. 1996, via Chen & Franklin 2025's compilation; 18.5-42 mm).

Both heads arise from the posterior surfaces of the femoral condyles and lie on
them near extension. This pass wraps each head over a cylinder on its femur,
coaxial with the knee flexion axis through the knee centre (where the posterior
condyle surfaces are circular), with a radius equal to the mean distance of the
femur mesh's posterior condyle surface in that head's medio-lateral plane
(:func:`condyle_cylinder`; 15.4 mm medial, 14.5 mm lateral on the reference body).
MuJoCo chains two geom wraps only with parallel axes, so the condyle cylinder takes
the place of Rajagopal's oblique shank cylinder: origin, condyle cylinder (posterior
side site), calcaneus.

The path is about 7 mm shorter at every knee angle, so each head's tendon slack
length is re-solved: the fibre length at Arnold et al.'s (2010) tendon-slack
posture for the muscles crossing the ankle (:data:`SLACK_POSTURE_DEG`; there the
model matches Ward et al.'s 2009 cadaver fibre lengths) is what it was with the
original path. Peak forces and strength multipliers are unchanged.

Runs after scaling and the elastic-muscle pass, on native or elastic muscles, so the
cylinder follows the scaled femur. The unscaled reference body that the elastic pass
derives its parameters from is built without it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import mujoco
import numpy as np

from myosuite.core.fullbody_v2 import wrapping
from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos
from myosuite.core.muscle_strength import adjust_muscle_mechanics_spec
from myosuite.physics import elastic_muscle as em

SIDES = ("r", "l")

HEADS: Mapping[str, str] = {
    "gasmed": "GasMed_at_shank_wrap",
    "gaslat": "GasLat_at_shank_wrap",
}
"""Gastrocnemius head -> Rajagopal shank cylinder it loses (suffix ``_r``/``_l``)."""

SLACK_POSTURE_DEG: Mapping[str, float] = {
    "hip_flexion": -7.0,
    "hip_adduction": -2.0,
    "knee_angle": 0.0,
    "ankle_angle": -20.0,
}
"""Posture at which the fibre length is kept [deg]: Ward et al.'s mean cadaver posture
(7 deg hip extension, 2 deg abduction, knee extended) with the ankle at 20 deg
plantarflexion, which Arnold et al. 2010 (Ann Biomed Eng 38:269) used for the tendon
slack lengths of every muscle crossing the ankle."""

SLAB_HALF_WIDTH = 0.015
"""Half-width of the medio-lateral slab around a head's origin whose condyle surface sets the
radius [femur lengths, hip to knee centre; 6 mm on the reference body]."""
SLAB_HALF_HEIGHT = 0.075
"""Proximo-distal half-height of that slab around the knee centre [femur lengths]."""
CYLINDER_HALF_LENGTH = 0.075
"""Half-length of each condyle cylinder along the knee axis [femur lengths]."""

_SITE = int(mujoco.mjtWrap.mjWRAP_SITE)
_CYLINDER = int(mujoco.mjtWrap.mjWRAP_CYLINDER)


def geom_name(head: str, side: str) -> str:
    """Name of a head's condyle cylinder."""
    return f"{head}_condyle_wrap_{side}"


def side_site_name(head: str, side: str) -> str:
    """Name of a head's posterior side site."""
    return f"{head}_condyle_side_{side}"


def _femur_frame(
    model: mujoco.MjModel, data: mujoco.MjData, side: str
) -> tuple[np.ndarray, np.ndarray]:
    b = model.body(f"femur_{side}").id
    return data.xmat[b].reshape(3, 3), data.xpos[b]


def femur_mesh_vertices(model: mujoco.MjModel, side: str) -> np.ndarray:
    """Vertices of the femur bone mesh in the femur body frame [m] (default pose)."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    r, p = _femur_frame(model, data, side)
    g = model.geom(f"femur_{side}").id
    mid = model.geom_dataid[g]
    v = model.mesh_vert[
        model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]
    ]
    world = v.astype(float) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
    return (world - p) @ r


def condyle_cylinder(
    model: mujoco.MjModel, head: str, side: str
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Centre, axis (femur frame), radius [m] and femur length [m] of a head's condyle cylinder.

    The centre is the knee joint centre at the default pose, moved along the knee
    axis into the plane of the head's origin; the radius is the mean distance from
    the axis of the femur-mesh vertices posterior of the centre, within
    :data:`SLAB_HALF_HEIGHT` of it and :data:`SLAB_HALF_WIDTH` of the origin plane.
    The femur length is the distance from the hip joint centre (femur frame origin)
    to the knee joint centre.

    Args:
        model: Compiled model with the original gastrocnemius origins.
        head: ``"gasmed"`` or ``"gaslat"``.
        side: ``"r"`` or ``"l"``.
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    r, p = _femur_frame(model, data, side)
    j = model.joint(f"knee_angle_{side}").id
    knee = r.T @ (data.xanchor[j] - p)
    femur_length = float(np.linalg.norm(knee))
    axis = r.T @ data.xaxis[j]
    origin = model.site_pos[model.site(f"{head}-P1_{side}").id]
    centre = knee + axis * float((origin - knee) @ axis)
    v = femur_mesh_vertices(model, side)
    rel = v - centre
    along = rel @ axis
    radial = rel - np.outer(along, axis)
    keep = (
        (np.abs(along) < SLAB_HALF_WIDTH * femur_length)
        & (rel[:, 0] < 0)
        & (np.abs(rel[:, 1]) < SLAB_HALF_HEIGHT * femur_length)
    )
    if keep.sum() < 3:
        raise ValueError(f"too few condyle vertices for {head}_{side}")
    return (
        centre,
        axis,
        float(np.linalg.norm(radial[keep], axis=1).mean()),
        femur_length,
    )


def slack_posture_lengths(model: mujoco.MjModel, names: list[str]) -> np.ndarray:
    """Actuator lengths [m] of *names* at :data:`SLACK_POSTURE_DEG` (both sides, couplings applied)."""
    data = mujoco.MjData(model)
    side_q = {}
    for side in SIDES:
        for stem, deg in SLACK_POSTURE_DEG.items():
            side_q[f"{stem}_{side}"] = math.radians(deg)
    data.qpos[:] = coupled_qpos(model, side_q)
    mujoco.mj_fwdPosition(model, data)
    return np.array([data.actuator_length[model.actuator(n).id] for n in names])


def _optimal_length(model: mujoco.MjModel, a: int, elastic: bool) -> float:
    if elastic:
        return float(model.actuator_gainprm[a, 1])
    lr = model.actuator_lengthrange[a]
    rng = model.actuator_gainprm[a, :2]
    return float((lr[1] - lr[0]) / max(rng[1] - rng[0], mujoco.mjMINVAL))


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Wrap both gastrocnemius heads over the posterior femoral condyles (both sides).

    Args:
        spec: Uncompiled spec after scaling and the muscle-model passes.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.

    Raises:
        ValueError: If a head's path is not myo_sim's ``origin, shank cylinder,
            calcaneus`` (already edited or changed upstream).
    """
    del cfg
    before = em.compile_spec(spec.copy())
    names = [f"{h}_{s}" for s in SIDES for h in HEADS]
    old_len = slack_posture_lengths(before, names)
    paths = {}
    for side in SIDES:
        for head, shank in HEADS.items():
            tendon = spec.tendon(f"{head}_{side}_tendon")
            path = wrapping.tendon_path(tendon)
            kinds = [(w[0] == _SITE, w[1]) for w in path]
            want = [
                (True, f"{head}-P1_{side}"),
                (False, f"{shank}_{side}"),
                (True, f"{head}-P2_{side}"),
            ]
            if kinds != want:
                raise ValueError(f"{tendon.name} path is {kinds}, not {want}")
            centre, axis, radius, femur_length = condyle_cylinder(before, head, side)
            template = spec.geom(f"{shank}_{side}")
            quat = np.zeros(4)
            mujoco.mju_quatZ2Vec(quat, axis)
            femur = spec.body(f"femur_{side}")
            femur.add_geom(
                name=geom_name(head, side),
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[radius, CYLINDER_HALF_LENGTH * femur_length, 0.0],
                pos=centre.tolist(),
                quat=quat.tolist(),
                contype=template.contype,
                conaffinity=template.conaffinity,
                group=template.group,
                rgba=list(template.rgba),
            )
            femur.add_site(
                name=side_site_name(head, side),
                pos=(centre + np.array([-2.0 * radius, 0.0, 0.0])).tolist(),
                group=template.group,
            )
            paths[tendon.name] = [
                path[0],
                (
                    _CYLINDER,
                    geom_name(head, side),
                    side_site_name(head, side),
                    None,
                    None,
                ),
                path[2],
            ]
    wrapping.rewrite_tendon_paths(spec, paths)
    after = em.compile_spec(spec.copy())
    delta = slack_posture_lengths(after, names) - old_len
    elastic = em.elastic_actuator_mask(after)
    shifts = np.zeros(after.nu)
    for n, dl in zip(names, delta, strict=True):
        a = after.actuator(n).id
        shifts[a] = dl / _optimal_length(after, a, bool(elastic[a]))
    return adjust_muscle_mechanics_spec(spec, slack_shifts=shifts)
