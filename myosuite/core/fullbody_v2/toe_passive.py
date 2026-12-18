# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Passive toe moment of the unloaded foot at its measured value (``fix_toe_passive_moment``, opt-in).

Without the midfoot joint the plantar-fascia strand (``lig_PF``) runs from the rigid
calcaneus to the toes and acts on the toe (MTP) hinge only. The ligament pass makes it
taut at ``mtp_angle = 0`` (an estimate) with the isolated aponeurosis' tensile stiffness
(Kitaoka et al. 1994). With the arch unable to rise, toe dorsiflexion then stretches the
fascia alone: 4.6 N m of passive moment at 20 deg and 9.1 N m at 50 deg, ankle neutral,
where relaxed toes measure 0.03 and 1.1 N m (hallux plus lesser toes, Wisdish et al.
2025), and swing-phase toe dorsiflexion needs more extensor moment than EDL and EHL
can give.

This pass refits the strand, after scaling and the muscle passes, so that the body's
passive toe moment at ankle neutral is the measured one: slack up to the lesser toes'
measured slack angle, then a polynomial ``F = a x + b x^2 + c x^3`` (non-negative
coefficients, as the ligament pass) through the measured hallux-plus-lesser-toe moment
minus the moment the body's other passive structures (muscles, ligaments, joint
springs) already give there, divided by the fascia's moment arm. Values and citations:
``data/toe_passive_params.json``. Sole, contacts, joints and every other tendon are
unchanged.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import nnls

from myosuite.core.fullbody_v2.anatomy_midfoot_neck import (
    PLANTAR_FASCIA,
    TOE_JOINT,
    tendon_jacobian,
)
from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.physics import elastic_muscle as em

SIDES = ("r", "l")
PARAMS_FILE = Path(__file__).resolve().parent / "data" / "toe_passive_params.json"


@cache
def params() -> dict:
    """Parsed ``data/toe_passive_params.json``."""
    return json.loads(PARAMS_FILE.read_text())


def measured_moment(
    dorsiflexion_deg: np.ndarray, slack_shift_sd: float = 0.0
) -> np.ndarray:
    """Measured passive toe moment [N m] of hallux plus lesser toes, ankle neutral.

    Each group's figure points (moment over Tmax at angle over its optimal angle) are
    joined linearly from zero at the group's slack angle and extended with the last
    segment's slope.

    Args:
        dorsiflexion_deg: Toe dorsiflexion [deg], positive.
        slack_shift_sd: Shift of each group's curve along the angle, in SDs of that
            group's slack angle (positive = later onset).
    """
    th = np.asarray(dorsiflexion_deg, dtype=float)
    total = np.zeros_like(th)
    for c in params()["curves"].values():
        opt, tmax = c["theta_opt_deg"]["value"], c["tmax_nm"]["value"]
        slack = c["slack_angle_deg"]
        pts = np.array([[slack["value"] / opt, 0.0], *c["points"]["value"]])
        x = (th - slack_shift_sd * slack["sd"]) / opt
        slope = (pts[-1, 1] - pts[-2, 1]) / (pts[-1, 0] - pts[-2, 0])
        y = np.interp(x, pts[:, 0], pts[:, 1], left=0.0)
        y = np.where(x > pts[-1, 0], pts[-1, 1] + slope * (x - pts[-1, 0]), y)
        total += tmax * y
    return total


def _other_passive(model: mujoco.MjModel, side: str, angles: np.ndarray) -> np.ndarray:
    """Passive toe moment [N m] of everything but the fascia, ankle neutral."""
    from myosuite.biomechanics import joint_moment_curves as jc  # noqa: PLC0415

    t = model.tendon(f"{PLANTAR_FASCIA}_{side}").id
    saved = (model.tendon_stiffness[t].copy(), model.tendon_stiffnesspoly[t].copy())
    model.tendon_stiffness[t], model.tendon_stiffnesspoly[t] = 0.0, 0.0
    try:
        cond = jc.Condition.make("passive", TOE_JOINT, {"ankle_angle": 0.0})
        return jc.condition_torque(model, cond, (-angles).tolist(), side=side)
    finally:
        model.tendon_stiffness[t], model.tendon_stiffnesspoly[t] = saved


def _fascia_geometry(
    model: mujoco.MjModel, side: str, angles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fascia length [m] and moment arm [m] (plantarflexing positive) at the angles."""
    data = mujoco.MjData(model)
    t = model.tendon(f"{PLANTAR_FASCIA}_{side}").id
    j = model.joint(f"{TOE_JOINT}_{side}").id
    qadr, dof = model.jnt_qposadr[j], model.jnt_dofadr[j]
    length, arm = np.zeros(len(angles)), np.zeros(len(angles))
    for k, a in enumerate(angles):
        data.qpos[:] = model.qpos0
        data.qpos[qadr] = -np.radians(a)
        mujoco.mj_fwdPosition(model, data)
        length[k] = data.ten_length[t]
        arm[k] = -tendon_jacobian(model, data, t)[dof]
    return length, arm


def fascia_fit(
    model: mujoco.MjModel, side: str
) -> tuple[float, tuple[float, float, float]]:
    """Slack length [m] and ``(a, b, c)`` of the refitted fascia strand on *side*.

    Args:
        model: Compiled body with the ligament pass's fascia.
        side: ``"r"`` or ``"l"``.
    """
    lo, hi, step = params()["fit_angles_deg"]["value"]
    angles = np.arange(lo, hi + 0.5 * step, step)
    length, arm = _fascia_geometry(model, side, angles)
    if np.any(arm <= 0):
        raise ValueError(f"{PLANTAR_FASCIA}_{side} does not plantarflex the toes")
    target = np.maximum(
        measured_moment(angles) - _other_passive(model, side, angles), 0.0
    )
    x = length - length[0]
    coef, _ = nnls(np.stack([x, x**2, x**3], axis=1), target / arm)
    return float(length[0]), (float(coef[0]), float(coef[1]), float(coef[2]))


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Refit both plantar-fascia strands to the measured unloaded toe moment.

    Args:
        spec: Uncompiled spec after scaling and the muscle passes.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.
    """
    del cfg
    model = em.compile_spec(spec.copy())
    for side in SIDES:
        slack, coef = fascia_fit(model, side)
        tendon = spec.tendon(f"{PLANTAR_FASCIA}_{side}")
        tendon.stiffness = list(coef)
        tendon.springlength = [0.0, slack]
    return spec
