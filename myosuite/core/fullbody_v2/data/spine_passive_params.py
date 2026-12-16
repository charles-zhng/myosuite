# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Published intervertebral moment-rotation curves for ``fix_spine_passive``, with citations.

:data:`ZHANG2020` holds Zhang et al. (2020)'s meta-regressed fixed effects for every
joint from C0-C1 to L5-S1 (in vitro, 45 studies, about 1648 joints from 518
cadavers, mean age 54, 16-95 y); :data:`LIEBSCH2017_INTACT_DEG` the intact-rib-cage
thoracic range that sets the rib-cage factor (:func:`rib_cage_factor`). Angles in
Zhang's convention: flexion, right bending and left rotation positive.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from scipy.optimize import brentq

ZHANG2020_CITATION = (
    "Zhang C, Mannen EM, Sis HL, Cadel ES, Wong BM, Wang W, Cheng B, Friis EA, "
    "Anderson DE (2020) J Biomech 100:109579, doi:10.1016/j.jbiomech.2019.109579, "
    "Tables 3-5 (PMC7026905)"
)

ZHANG2020: Mapping[str, Mapping[str, tuple[float, float, float, float]]] = {
    "FE": {
        "C0_C1": (0.0079, 0.0, 0.0, 0.00265),
        "C1_C2": (0.0050, 0.0, 0.0, 0.0017),
        "C2_C3": (0.0044, -0.0159, 0.1664, 0.0016),
        "C3_C4": (0.0023, 0.0006, 0.1472, 0.0014),
        "C4_C5": (0.0102, 0.0, 0.1860, 0.0127),
        "C5_C6": (0.0027, -0.0142, 0.1189, 0.0090),
        "C6_C7": (0.0041, 0.0099, 0.2986, 0.0132),
        "C7_T1": (0.0016, -0.0047, 0.5545, 0.0088),
        "T1_T2": (0.0289, -0.1326, 0.9931, 0.0039),
        "T2_T3": (0.0184, 0.0089, 1.7695, 0.0078),
        "T3_T4": (0.0105, 0.0082, 1.2793, 0.0059),
        "T4_T5": (0.0235, 0.0124, 2.3370, 0.0083),
        "T5_T6": (0.0195, 0.0, 1.5497, 0.0050),
        "T6_T7": (0.0136, -0.0203, 1.6246, 0.0048),
        "T7_T8": (0.0354, 0.0, 2.4302, 0.0070),
        "T8_T9": (0.0535, 0.0157, 2.6546, 0.0111),
        "T9_T10": (0.0362, 0.0, 2.8543, 0.0033),
        "T10_T11": (0.0402, 0.0161, 3.5467, 0.0040),
        "T11_T12": (0.0481, 0.0, 1.8074, 0.0014),
        "T12_L1": (0.1189, 0.0, 2.9845, 0.0046),
        "L1_L2": (0.0439, -0.1877, 1.5430, 0.0035),
        "L2_L3": (0.0459, -0.1786, 1.4028, 0.0036),
        "L3_L4": (0.0435, -0.2375, 1.5417, 0.0034),
        "L4_L5": (0.0327, -0.2705, 1.4169, 0.0033),
        "L5_S1": (0.0219, -0.1119, 0.7957, 0.0035),
    },
    "LB": {
        "C0_C1": (0.0097, 0.0, 0.0, 0.0082),
        "C1_C2": (0.0204, 0.0, 0.0, 0.0104),
        "C2_C3": (0.0032, 0.0, 0.0281, 0.0025),
        "C3_C4": (0.0061, 0.0, 0.0, 0.0018),
        "C4_C5": (0.0171, 0.0, 0.0, 0.0014),
        "C5_C6": (0.0297, 0.0, 0.0, 0.0038),
        "C6_C7": (0.0698, 0.0, 0.0, 0.0077),
        "C7_T1": (0.0250, 0.0, 0.9383, 0.0173),
        "T1_T2": (0.0170, 0.0, 0.6790, 0.0201),
        "T2_T3": (0.0391, 0.0, 2.2284, 0.0286),
        "T3_T4": (0.0275, 0.0, 2.6938, 0.0283),
        "T4_T5": (0.0343, 0.0, 1.7906, 0.0280),
        "T5_T6": (0.0226, 0.0, 1.7074, 0.0124),
        "T6_T7": (0.0355, 0.0, 1.5426, 0.0116),
        "T7_T8": (0.0753, 0.0, 2.1761, 0.0170),
        "T8_T9": (0.0582, 0.0, 1.5789, 0.0171),
        "T9_T10": (0.0309, 0.0, 1.7941, 0.0188),
        "T10_T11": (0.0428, 0.0, 2.1769, 0.0225),
        "T11_T12": (0.0590, 0.0, 0.8898, 0.0045),
        "T12_L1": (0.1272, 0.0, 1.0250, 0.0),
        "L1_L2": (0.0534, 0.0, 1.0523, 0.0020),
        "L2_L3": (0.0495, 0.0, 0.7777, 0.0022),
        "L3_L4": (0.0398, 0.0, 0.7595, 0.0023),
        "L4_L5": (0.0392, 0.0, 0.6889, 0.0019),
        "L5_S1": (0.0808, 0.0, 1.0112, 0.0),
    },
    "AR": {
        "C0_C1": (0.0024, 0.0, 0.0359, 0.000809),
        "C1_C2": (0.0000341, 0.0, 0.0, 0.00103),
        "C2_C3": (0.0988, 0.0, 0.0, 0.0148),
        "C3_C4": (0.0270, 0.0, 0.0, 0.0124),
        "C4_C5": (0.0111, 0.0, 0.1823, 0.0079),
        "C5_C6": (0.0077, 0.0, 0.3219, 0.0094),
        "C6_C7": (0.0178, 0.0, 0.5199, 0.0057),
        "C7_T1": (0.0213, 0.0, 0.5552, 0.0136),
        "T1_T2": (0.0345, 0.0, 0.4289, 0.0023),
        "T2_T3": (0.0282, 0.0, 1.3704, 0.0036),
        "T3_T4": (0.0194, 0.0, 0.9176, 0.0029),
        "T4_T5": (0.0320, 0.0, 1.0593, 0.0026),
        "T5_T6": (0.0257, 0.0, 0.8930, 0.0021),
        "T6_T7": (0.0194, 0.0, 0.8440, 0.0020),
        "T7_T8": (0.0311, 0.0, 1.0855, 0.0028),
        "T8_T9": (0.0208, 0.0, 1.2817, 0.0019),
        "T9_T10": (0.0344, 0.0, 1.1738, 0.0016),
        "T10_T11": (0.0546, 0.0, 1.8013, 0.0022),
        "T11_T12": (0.0555, 0.0, 1.8377, 0.0028),
        "T12_L1": (1.4126, 0.0, 8.1936, 0.0),
        "L1_L2": (0.2147, 0.0, 3.8112, 0.0037),
        "L2_L3": (0.0991, 0.0, 4.5417, 0.0019),
        "L3_L4": (0.0, 0.0, 4.0346, 0.0024),
        "L4_L5": (0.0, 0.0, 4.0186, 0.0052),
        "L5_S1": (0.1454, 0.0, 5.3837, 0.0072),
    },
}
"""Zhang et al. 2020 fixed effects ``(C3, C2, C1, Cf)`` per axis and level: C3
[N m/deg^3], C2 [N m/deg^2], C1 [N m/deg], Cf [m/deg]; terms the paper dropped are 0.
C0-C1 flexion-extension is fitted piecewise in the paper (C3 0.0111 in flexion,
0.0047 in extension, Cf 0.0040 / 0.0013); a hinge spring cannot change cubic
coefficient with sign, so their means are used. T6-T7 C2 is printed as
"-0.020(3" in the PMC copy and read as -0.0203."""

LIEBSCH2017_INTACT_DEG: Mapping[str, float] = {"FE": 10.5, "LB": 14.9, "AR": 20.4}
"""Liebsch, Graf, Appelt & Wilke 2017 (PLoS ONE 12:e0178733, Table 1): T1-T12 range
of motion with the intact rib cage under +/- 2 N m [deg], 6 specimens (SD 4.0, 3.9,
7.4 deg); the target of the rib-cage factors."""

LIEBSCH2017_MOMENT_NM = 2.0

RIB_LEVELS: tuple[str, ...] = (
    "T1_T2",
    "T2_T3",
    "T3_T4",
    "T4_T5",
    "T5_T6",
    "T6_T7",
    "T7_T8",
    "T8_T9",
    "T9_T10",
    "T10_T11",
)
"""Thoracic levels whose ribs reach the sternum (true ribs, and false ribs 8-10
through the costal cartilage); T11-T12 and T12-L1 carry only floating ribs, and
Liebsch et al. found no range increase at T11-T12 after rib cage removal."""

DEG = 180.0 / math.pi
AXES = ("FE", "LB", "AR")


def zhang_moment(
    axis: str, level: str, theta_deg: float, preload_n: float = 0.0
) -> float:
    """Zhang et al.'s moment [N m] at *theta_deg* (their sign convention)."""
    c3, c2, c1, cf = ZHANG2020[axis][level]
    t = theta_deg
    return c3 * t**3 + c2 * t**2 + (c1 + cf * preload_n) * t


def zhang_rotation(
    axis: str, level: str, moment: float, preload_n: float = 0.0
) -> float:
    """Rotation [deg] (Zhang's convention) of *level* under *moment* [N m]."""
    return float(
        brentq(lambda t: zhang_moment(axis, level, t, preload_n) - moment, -90.0, 90.0)
    )


def level_polynomial(
    axis: str, level: str, preload_n: float = 0.0, factor: float = 1.0
) -> tuple[float, float, float]:
    """MuJoCo polynomial stiffness ``(k1, k2, k3)`` [N m/rad^n] of a level hinge.

    The hinge's coordinate is +extension (FE), +right bending (LB), +left rotation
    (AR), so only the FE quadratic term changes sign.
    """
    c3, c2, c1, cf = ZHANG2020[axis][level]
    sign = -1.0 if axis == "FE" else 1.0
    return (
        factor * (c1 + cf * preload_n) * DEG,
        factor * sign * c2 * DEG**2,
        factor * c3 * DEG**3,
    )


def spring_moment(k: tuple[float, float, float], q: float) -> float:
    """Moment [N m] that holds a hinge with polynomial spring *k* at *q* [rad]."""
    return k[0] * q + k[1] * q**2 + k[2] * q**3


def rib_cage_factor(axis: str) -> float:
    """Factor on the rib levels' curves that gives the coupled thoracic column
    Liebsch et al.'s intact T1-T12 range at +/- 2 N m (no preload)."""
    from myosuite.core.fullbody_v2.data.thoracic_params import (  # noqa: PLC0415
        load_thoracic_params,
    )

    shares = load_thoracic_params().shares(axis)

    def column(total: float, r: float) -> float:
        return sum(
            s
            * spring_moment(
                level_polynomial(axis, lv, factor=r if lv in RIB_LEVELS else 1.0),
                s * total,
            )
            for lv, s in shares.items()
        )

    def span(r: float) -> float:
        hi = brentq(lambda t: column(t, r) - LIEBSCH2017_MOMENT_NM, 0.0, 3.0)
        lo = brentq(lambda t: column(t, r) + LIEBSCH2017_MOMENT_NM, -3.0, 0.0)
        return math.degrees(hi - lo)

    target = LIEBSCH2017_INTACT_DEG[axis]
    return float(brentq(lambda r: span(r) - target, 0.05, 50.0))
