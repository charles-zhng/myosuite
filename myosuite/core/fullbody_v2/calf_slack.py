# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Medial gastrocnemius tendon slack from its measured in-vivo slack angle (``fix_calf_slack``, opt-in).

Rajagopal 2016's medial gastrocnemius (kept by the condyle wrap of
:mod:`~myosuite.core.fullbody_v2.knee_geometry`) reaches its slack length, where the
relaxed fibre is at the onset of its passive curve and the tendon at its slack length,
at -6.8 deg of ankle angle with the knee at 20 deg and at -16.3 deg with the knee
extended (plantarflexion negative). Two independent in-vivo methods put it further
into plantarflexion:

* Wang et al. 2021 (Biomed Res Int 2021:8899699, Table 1; 10 adults, prone, knee
  20 deg; dynamometer torque with ultrasound of the muscle-tendon junction):
  -10.96 +/- 3.48 deg;
* shear-wave elastography with the knee extended: Hirata et al. 2015 (J Biomech
  48:1210; 9 adults) -20.7 +/- 6.7 deg, Miyamoto et al. 2018 (Sci Rep 8:8274,
  Table 1; 20 men, 21 women) -22.1 +/- 7.4 and -21.6 +/- 6.1 deg.

With ``fix_calf_slack`` the tendon slack length of both medial gastrocnemii is
re-solved so that the right one reaches its slack length at Wang's posture
(:data:`SLACK_POSTURE_DEG`); the left takes the same shift. Nothing else changes: the
path, optimal fibre length, peak force, curves and the other muscles are untouched,
and the same shift puts the knee-extended slack angle at -20.0 deg, close to the
elastography means. Lateral gastrocnemius and soleus already reach slack within the
measured ranges and are not changed.

Runs after scaling, the elastic-muscle pass and the condyle wrap, on the final path;
native muscles shift their ``lengthrange``
(:func:`~myosuite.core.fullbody_v2.knee_geometry.shift_slack`). The unscaled reference
body of a build is made without it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos
from myosuite.core.fullbody_v2.knee_geometry import shift_slack
from myosuite.physics import elastic_muscle as em

MUSCLE = "gasmed"
"""The muscle (no side suffix) whose tendon slack is re-solved."""

SIDES = ("r", "l")

SLACK_POSTURE_DEG: Mapping[str, float] = {
    "hip_flexion": 0.0,
    "hip_adduction": 0.0,
    "knee_angle": 20.0,
    "ankle_angle": -10.96,
}
"""Wang et al. 2021's posture (prone, knee flexed 20 deg) at their mean medial
gastrocnemius slack angle [deg]."""


def posture_length(model: mujoco.MjModel, name: str) -> float:
    """MTU length [m] of actuator *name* at :data:`SLACK_POSTURE_DEG` (both sides, couplings applied)."""
    data = mujoco.MjData(model)
    q = {
        f"{k}_{s}": math.radians(v) for s in SIDES for k, v in SLACK_POSTURE_DEG.items()
    }
    data.qpos[:] = coupled_qpos(model, q)
    mujoco.mj_fwdPosition(model, data)
    return float(data.actuator_length[model.actuator(name).id])


def slack_length(model: mujoco.MjModel, name: str) -> float:
    """MTU length [m] at which actuator *name* starts to bear passive force.

    Elastic muscles: tendon slack length plus the fibre at the onset of its passive
    curve, projected on the tendon. Native muscles: the length where the fibre is at
    its optimal length (MuJoCo's passive onset).
    """
    a = model.actuator(name).id
    if em.elastic_actuator_mask(model)[a]:
        p = em.ElasticMuscleParams.from_model(model, [a])
        onset = 1.0 + float(p.passive_fiber_strain_at_zero[0])
        sin_a = float(p.sin_alpha_0[0]) / onset
        return float(p.l_ts[0] + p.l_opt[0] * onset * math.sqrt(1.0 - sin_a**2))
    lr, rng = model.actuator_lengthrange[a], model.actuator_gainprm[a, :2]
    l0 = (lr[1] - lr[0]) / (rng[1] - rng[0])
    return float(lr[0] - rng[0] * l0 + l0)


def slack_shift(model: mujoco.MjModel) -> float:
    """Tendon slack change [m] that puts the right muscle's slack length at the posture."""
    name = f"{MUSCLE}_r"
    return posture_length(model, name) - slack_length(model, name)


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Re-solve both medial gastrocnemius tendon slack lengths from the slack angle.

    Idempotent: a muscle already at its measured slack angle gets a zero shift.

    Args:
        spec: Uncompiled spec after scaling and the muscle-model passes.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.

    Raises:
        ValueError: If the two sides have different slack lengths before the shift.
    """
    del cfg
    model = em.compile_spec(spec.copy())
    right, left = (slack_length(model, f"{MUSCLE}_{s}") for s in SIDES)
    if not np.isclose(right, left, rtol=0.0, atol=1e-9):
        raise ValueError(
            f"{MUSCLE}: left slack length {left} differs from right {right}"
        )
    dl = slack_shift(model)
    return shift_slack(spec, {f"{MUSCLE}_{s}": dl for s in SIDES})


__all__ = [
    "MUSCLE",
    "SIDES",
    "SLACK_POSTURE_DEG",
    "apply",
    "posture_length",
    "slack_length",
    "slack_shift",
]
