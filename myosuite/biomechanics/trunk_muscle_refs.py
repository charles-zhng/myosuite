# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured trunk muscle moment arms and architecture about the lumbar spine.

Each value is a published summary statistic (mean and SD) with its source and
sample. ``grade`` is ``"gating"`` where at least two independent measurements
agree (the test suite checks those), ``"informational"`` otherwise. Moment
arms are flexion-extension distances of the muscle centroid from the disc
centre [cm]; the model quantity is the peak-force-weighted mean of
``-dL/dq`` over the group's fascicles that cross the level
(:func:`group_arm`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import mujoco
import numpy as np

from myosuite.biomechanics.trunk_neck_refs import MCGILL1988, Reference

LEVELS: tuple[str, ...] = ("L1_L2", "L2_L3", "L3_L4", "L4_L5", "L5_S1")

KUMAR1988 = (
    "Kumar 1988, Clin Biomech 3:137 (as tabulated by Jorgensen et al. 2005, Table 2)"
)
JORGENSEN2003 = "Jorgensen, Marras, Gupta & Waters 2003, Spine J 3:363"
JORGENSEN2005 = "Jorgensen, Marras & Gupta 2005, Clin Biomech 20:242"
BROWN2011 = "Brown, Ward, Cook & Lieber 2011, Spine 36:355"

RA_FE_L4L5_CM: tuple[Reference, ...] = (
    Reference(MCGILL1988, "13 men, CT supine, L4/L5", 10.28, 2.07, "cm", "gating"),
    Reference(
        KUMAR1988,
        "CT, L5",
        10.6,
        2.8,
        "cm",
        "gating",
        note="women of mean age 57 per Jorgensen 2005, men and women per Anderson 2012",
    ),
    Reference(
        JORGENSEN2005,
        "women, MRI upright, L4/L5 (mean of sides)",
        8.75,
        0.4,
        "cm",
        note="female and small sample; upright arms exceed supine ones by 38 % here",
    ),
)
"""Rectus abdominis flexion moment arm at L4-L5."""

ES_FE_CM: Mapping[str, tuple[Reference, ...]] = {
    "L1_L2": (
        Reference(
            JORGENSEN2003, "12 men, MRI lateral recumbent, neutral", 5.26, 0.44, "cm"
        ),
    ),
    "L2_L3": (
        Reference(
            JORGENSEN2003, "12 men, MRI lateral recumbent, neutral", 5.46, 0.42, "cm"
        ),
    ),
    "L3_L4": (
        Reference(
            JORGENSEN2003, "12 men, MRI lateral recumbent, neutral", 5.74, 0.34, "cm"
        ),
    ),
    "L4_L5": (
        Reference(MCGILL1988, "13 men, CT supine", 5.90, 0.52, "cm", "gating"),
        Reference(
            JORGENSEN2003,
            "12 men, MRI lateral recumbent, neutral",
            5.90,
            0.44,
            "cm",
            "gating",
        ),
    ),
    "L5_S1": (
        Reference(
            JORGENSEN2003, "12 men, MRI lateral recumbent, neutral", 6.40, 0.43, "cm"
        ),
    ),
}
"""Erector spinae plus multifidus flexion moment arm per level (Jorgensen 2003,
Table 3, scan plane parallel to the disc)."""

SARCOMERE_NEUTRAL_UM: Mapping[str, Reference] = {
    "rectus_abdominis": Reference(BROWN2011, "11 cadavers, 52-94 yr", 3.29, 0.22, "um"),
    "external_oblique": Reference(BROWN2011, "11 cadavers, 52-94 yr", 3.18, 0.37, "um"),
    "internal_oblique": Reference(BROWN2011, "11 cadavers, 52-94 yr", 2.61, 0.21, "um"),
}
"""Sarcomere length in the neutral cadaver posture (optimum 2.70 um)."""


def gating(refs: tuple[Reference, ...]) -> list[Reference]:
    """The gating references of *refs*."""
    return [r for r in refs if r.grade == "gating"]


def level_moment_arms(
    model: mujoco.MjModel, qpos: np.ndarray | None = None
) -> dict[str, dict[str, np.ndarray]]:
    """``r = -dL/dq`` ``(nu,)`` [m] about each lumbar hinge, per level and axis."""
    from myosuite.biomechanics.trunk_neck_refs import actuator_moment  # noqa: PLC0415
    from myosuite.core.fullbody_v2.anatomy_spine import level_joint  # noqa: PLC0415

    q = model.qpos0.copy() if qpos is None else qpos
    mom = actuator_moment(model, q)
    return {
        lv: {
            ax: -mom[:, model.jnt_dofadr[model.joint(level_joint(lv, ax)).id]]
            for ax in ("FE", "LB", "AR")
        }
        for lv in LEVELS
    }


def crossing_mask(level_arms: Mapping[str, np.ndarray]) -> np.ndarray:
    """Actuators with a flexion or lateral-bending moment arm at a level."""
    return (np.abs(level_arms["FE"]) + np.abs(level_arms["LB"])) > 1e-6


def group_arm(
    model: mujoco.MjModel, arms: np.ndarray, pattern: str, crossing: np.ndarray
) -> float:
    """Peak-force-weighted mean of *arms* over the actuators matching *pattern* that
    cross the level (*crossing*, a boolean ``(nu,)`` mask) [m]."""
    from myosuite.biomechanics.fullbody_parity import peak_isometric_force  # noqa: PLC0415

    rx = re.compile(pattern)
    ids = [
        a for a in range(model.nu) if rx.match(model.actuator(a).name) and crossing[a]
    ]
    f = np.array([peak_isometric_force(model, a) for a in ids])
    return float(np.dot(f, arms[ids]) / f.sum())


def group_arm_cm(model: mujoco.MjModel, pattern: str, level: str) -> float:
    """Flexion :func:`group_arm` of *pattern* at *level* at ``qpos0`` [cm]."""
    a = level_moment_arms(model)[level]
    return 100.0 * group_arm(model, a["FE"], pattern, crossing_mask(a))
