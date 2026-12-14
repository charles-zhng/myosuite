# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Clavicles at the measured adult male length (opt-in, ``fix_clavicle_length``).

myo_sim's clavicle (MoBL-ARMS) is 131 mm end to end, where CT of 50 men of mean
stature 171.1 cm gives 156 +/- 9 mm (Yang et al. 2017) and radiographs of 18-year-old
men 161 +/- 11 mm (McGraw et al. 2009). The short clavicle holds the scapula and arm
medial: the centroid of the scapular landmarks lies 103 mm lateral of the sternal
notch against 138.5 +/- 11.0 mm in 200 standing shoulders (upright CT, Matsumura et
al. 2020). Clavicle orientation, scapular orientation and the acromioclavicular angles
are within the measured ranges and are left as they are (see
:mod:`~myosuite.biomechanics.shoulder_girdle_refs`).

On both sides this pass scales the clavicle body along its frame's z axis (within 10
deg of the bone's long axis at the reference posture) so that the mesh is
:data:`TARGET_LENGTH_M` long: the mesh, the clavicle's sites and the
acromioclavicular joint (the child body's position) move with the bone, so the
scapula and the arm move laterally as one, and every bone shape and joint angle
beyond the clavicle is kept. Muscles whose neutral path length changes get their
tendon slack length shifted by the same amount, so the fibre length at the neutral
pose (arms hanging, couplings projected) is unchanged, and their length range is
widened where the new path leaves it.

Runs before subject scaling, which then scales the new clavicle with the body.
"""

from __future__ import annotations

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

MEASURED_LENGTH_M = 0.156
"""Mean end-to-end clavicle length [m] of 50 men (CT 3D models; Yang et al. 2017,
BioMed Res Int, SD 9 mm)."""

MEASURED_STATURE_M = 1.7114
"""Mean stature [m] of the same men."""

MODEL_STATURE_M = 1.70
"""Stature [m] of the reference body (Rajagopal 2016's generic model)."""

TARGET_LENGTH_M = MEASURED_LENGTH_M * MODEL_STATURE_M / MEASURED_STATURE_M
"""Clavicle length [m] of the reference body: the measured mean at the model's stature
(clavicle length correlates with stature, r = 0.84, in the same study)."""

SIDES: tuple[str, ...] = ("r", "l")

_TOL = 1e-5
"""Length tolerance [m]; also the change of neutral path length that counts."""

_ITERATIONS = 3
"""Refinements of the factor (the extreme vertex pair can change with the scale)."""


def _length(model: mujoco.MjModel, side: str) -> float:
    from myosuite.biomechanics.shoulder_girdle_refs import (  # noqa: PLC0415
        clavicle_length,
    )

    return clavicle_length(model, side)


def _factor(model: mujoco.MjModel) -> float:
    """Factor along the right clavicle frame's z that gives :data:`TARGET_LENGTH_M`.

    The length is measured between the two extreme end vertices; scaling z by ``k``
    turns their offset ``(x, y, z)`` into ``(x, y, k z)``.
    """
    from myosuite.biomechanics.shoulder_girdle_refs import (  # noqa: PLC0415
        mesh_points,
        reference_data,
    )

    data = reference_data(model)
    b = model.body("clavicle_r").id
    rot, origin = data.xmat[b].reshape(3, 3), data.xpos[b]
    v = (mesh_points(model, data, "clavicle_r") - origin) @ rot
    ac = model.body_pos[model.body("clavphant_r").id]
    s = v @ (ac / np.linalg.norm(ac))
    prox, dist = v[s < s.min() + 0.01], v[s > s.max() - 0.01]
    d = dist[None, :, :] - prox[:, None, :]
    i, j = np.unravel_index(np.argmax(np.linalg.norm(d, axis=-1)), d.shape[:2])
    x, y, z = d[i, j]
    return float(np.sqrt((TARGET_LENGTH_M**2 - x * x - y * y) / (z * z)))


def _neutral_lengths(model: mujoco.MjModel) -> np.ndarray:
    from myosuite.biomechanics.fullbody_parity import KinematicProbe  # noqa: PLC0415

    probe = KinematicProbe(model)
    probe.set(probe.default_qpos())
    return probe.data.actuator_length.copy()


def _optimal_length(model: mujoco.MjModel, a: int) -> float:
    lr = model.actuator_lengthrange[a]
    rng = model.actuator_gainprm[a, :2]
    return float((lr[1] - lr[0]) / (rng[1] - rng[0]))


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Lengthen both clavicles to :data:`TARGET_LENGTH_M` (see the module docstring).

    Idempotent: a spec whose clavicles already have the target length is returned
    as it is.

    Args:
        spec: Uncompiled full-body spec with native muscles (after the
            muscle-parameter pass, before scaling).
        cfg: Builder config (unused beyond the toggle).

    Returns:
        The edited spec (a new spec object when the clavicles are scaled).

    Raises:
        ValueError: If the two clavicles differ in length before the pass.
    """
    from myosuite.core.body_scaling import scale_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2.wrist_range import (  # noqa: PLC0415
        widen_length_ranges,
    )
    from myosuite.core.muscle_strength import (  # noqa: PLC0415
        adjust_muscle_mechanics_spec,
    )

    del cfg
    before = spec.copy().compile()
    lengths = [_length(before, side) for side in SIDES]
    if abs(lengths[0] - lengths[1]) > _TOL:
        raise ValueError(f"clavicles differ in length: {lengths}")
    if abs(lengths[0] - TARGET_LENGTH_M) < _TOL:
        return spec
    source, k, after = spec, 1.0, before
    for _ in range(_ITERATIONS):
        k *= _factor(after)
        spec = scale_spec(source, {f"clavicle_{side}": [1.0, 1.0, k] for side in SIDES})
        after = spec.copy().compile()
        if abs(_length(after, "r") - TARGET_LENGTH_M) < _TOL:
            break
    muscles = after.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
    # scale_spec scales each length range with its path (subject scaling); the bone
    # alone changes here, so fibre architecture is restored and only slack moves
    for m in np.flatnonzero(muscles):
        spec.actuators[int(m)].lengthrange = before.actuator_lengthrange[m].tolist()
    delta = _neutral_lengths(after) - _neutral_lengths(before)
    acts = [int(a) for a in np.flatnonzero(muscles & (np.abs(delta) > _TOL))]
    shifts = np.zeros(after.nu)
    for a in acts:
        shifts[a] = delta[a] / _optimal_length(before, a)
    adjust_muscle_mechanics_spec(spec, slack_shifts=shifts)
    shifted = spec.copy().compile()
    return widen_length_ranges(spec, shifted, shifted, acts)
