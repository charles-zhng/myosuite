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


ANDERSON2012 = (
    "Anderson, D'Agostino, Bruno, Manoharan & Bouxsein 2012, J Biomech 45:66, Table 4"
)
MCGILL1993 = (
    "McGill, Santaguida & Stevens 1993, Clin Biomech 8:171 (as tabulated by Pai et al. "
    "2021, Table 5)"
)
PAI2021 = (
    "Pai S, Zhang, Street, Wilson, Brown & Oxland 2021, JOR Spine 4:e1139, Table 5"
)
KUMAR1988_T7 = (
    "Kumar 1988, Clin Biomech 3:137 (as tabulated by Pai et al. 2021, Table 5)"
)


ANDERSON_ES_MA_Y: Mapping[int, tuple[float, float, float, float, float]] = {
    6: (-1.98, 7.73e-2, 5.79e-3, -1.20e-2, -1.11e-2),
    7: (-1.93, 7.54e-2, 5.65e-3, -1.17e-2, -1.08e-2),
    8: (-1.49, 0.13, 4.48e-3, -1.59e-2, -8.38e-3),
    9: (-1.58, 0.21, 5.66e-3, -1.77e-2, -7.28e-3),
    10: (-1.10, 0.16, 1.72e-3, -2.02e-2, -6.65e-3),
    11: (1.40, 0.17, -3.14e-3, -3.83e-2, 3.44e-3),
    12: (1.44, 0.18, -3.23e-3, -3.95e-2, 3.54e-3),
}
"""Erector spinae moment arm about the medial-lateral axis (MA-Y, cm; negative:
posterior of the vertebral body centroid) at mid-vertebral body of ``Tk``:
``C1 + CS sex + CA age + CH height[cm] + CM mass[kg]``. Anderson et al. 2012
(Framingham QCT, 51 men and 49 women, supine), Table 4; MA-Y is the measured
distance times the cosine of the line of action. T6 and T12 were scaled from the
adjacent level by the authors (not measured)."""

ANDERSON_MALE_MEAN = (0.0, 59.4, 177.6, 86.3)
"""Sex (0 male), age [yr], height [cm] and mass [kg] of Anderson 2012's men (Table 1)."""

ANDERSON_SEE_CM: Mapping[int, float] = {7: 0.31, 8: 0.35, 9: 0.32, 10: 0.37, 11: 0.44}
"""Standard error of the estimate of each MA-Y regression (Table 4)."""


def anderson_es_cm(
    k: int, person: tuple[float, float, float, float] = ANDERSON_MALE_MEAN
) -> float:
    """Anderson 2012's erector distance behind the T*k* body [cm] (positive)."""
    c = ANDERSON_ES_MA_Y[k]
    return -(c[0] + sum(ci * xi for ci, xi in zip(c[1:], person, strict=True)))


VERTEBRA_POSTERIOR_CM: Mapping[int, float] = {
    4: 5.0,
    5: 5.0,
    **{k: anderson_es_cm(k) for k in range(6, 13)},
}
"""Erector centroid behind the vertebral body centroid [cm] at mid-vertebra ``Tk``.
T4: Pai et al. 2021 (upright open MRI, 6 young adults), erector spinae 50 +/- 4 mm
in the supine scan (Table 5). T5: McGill, Santaguida & Stevens 1993 (MRI, 15 young
men), erector mass 50 +/- 3 mm, as tabulated by Pai et al. 2021 (Table 5), who
measured 50-51 +/- 3-4 mm. T6-T12: :func:`anderson_es_cm` at the men's mean."""

THORACIC_ROUTED_LEVELS: tuple[str, ...] = (
    "T4_T5",
    "T5_T6",
    "T6_T7",
    "T7_T8",
    "T8_T9",
    "T9_T10",
    "T10_T11",
    "T11_T12",
)
"""Thoracic discs with an erector distance for both neighbouring vertebrae."""


def thoracic_level_target_cm(level: str) -> float:
    """Erector distance behind the disc of *level* [cm]: the mean of its two vertebrae."""
    upper, lower = (int(s[1:]) for s in level.split("_"))
    return 0.5 * (VERTEBRA_POSTERIOR_CM[upper] + VERTEBRA_POSTERIOR_CM[lower])


def _thoracic_es_refs() -> dict[str, tuple[Reference, ...]]:
    out: dict[str, tuple[Reference, ...]] = {}
    for lv in THORACIC_ROUTED_LEVELS:
        upper, lower = (int(s[1:]) for s in lv.split("_"))
        mean = thoracic_level_target_cm(lv)
        if upper in ANDERSON_SEE_CM and lower in ANDERSON_SEE_CM:
            sd = max(ANDERSON_SEE_CM[upper], ANDERSON_SEE_CM[lower])
            refs = (
                Reference(
                    ANDERSON2012,
                    "51 men (59 yr, 178 cm, 86 kg) and 49 women, QCT supine, men's mean",
                    mean,
                    sd,
                    "cm",
                    "gating",
                    note="SD is the regression SEE",
                ),
            )
        else:
            refs = (
                Reference(
                    f"{PAI2021}; {MCGILL1993}; {ANDERSON2012}",
                    "T4 Pai (6 adults); T5 McGill (15 young men) and Pai; T6 and "
                    "T12 Anderson's scaled regressions",
                    mean,
                    0.4,
                    "cm",
                    note="one neighbouring vertebra is not measured in a large sample",
                ),
            )
        out[lv] = refs
    return out


THORACIC_ES_FE_CM: Mapping[str, tuple[Reference, ...]] = _thoracic_es_refs()
"""Erector extension moment arm at each routed thoracic disc [cm]: the mean of the
measured erector distances behind its two vertebral bodies (centroid distances at
mid-vertebra). Gating where both vertebrae are measured in Anderson 2012's
large-sample norm (T7-T11); the SD is the larger regression SEE of the two."""


THORACIC_ES_EXTRA: Mapping[str, tuple[Reference, ...]] = {
    "T7": (Reference(KUMAR1988_T7, "CT, men and women, mean age 59", 4.9, 0.4, "cm"),),
    "T8": (
        Reference(MCGILL1993, "MRI, 15 young men, erector mass", 5.15, 0.3, "cm"),
        Reference(PAI2021, "upright MRI, 6 young adults, supine scan", 5.65, 0.3, "cm"),
    ),
    "T9": (
        Reference(MCGILL1993, "MRI, 15 young men, erector mass", 5.15, 0.3, "cm"),
        Reference(PAI2021, "upright MRI, 6 young adults, supine scan", 5.75, 0.3, "cm"),
    ),
}
"""Further erector distances behind the vertebral body [cm], informational
(mean of the right and left sides)."""


def thoracic_level_moment_arms(
    model: mujoco.MjModel, qpos: np.ndarray | None = None
) -> dict[str, dict[str, np.ndarray]]:
    """``r = -dL/dq`` ``(nu,)`` [m] about each thoracic hinge, per level and axis."""
    from myosuite.biomechanics.trunk_neck_refs import actuator_moment  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    q = model.qpos0.copy() if qpos is None else qpos
    mom = actuator_moment(model, q)
    return {
        lv: {
            ax: -mom[:, model.jnt_dofadr[model.joint(ts.level_joint(lv, ax)).id]]
            for ax in ("FE", "LB", "AR")
        }
        for lv in ts.LEVELS
    }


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
