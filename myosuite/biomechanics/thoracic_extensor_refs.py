# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured size and position of the thoracic paraspinal muscles, per vertebra.

Two groups, as the imaging studies segment them: the transversospinalis (TS:
semispinalis, multifidus and rotatores, between the transverse and spinous
processes) and the erector spinae (ES: iliocostalis, longissimus and spinalis).
Values are per side, for the vertebral level of a transverse slice through the
vertebral body (``k`` = 1-12 for T1-T12, 13-14 for L1-L2):

* Anderson, D'Agostino, Bruno, Manoharan & Bouxsein 2012, J Biomech 45:66,
  Table 3: QCT, 51 men (59.4 yr, 177.6 cm, 86.3 kg) and 49 women, supine;
  regressions ``C_I + C_S sex + C_A age + C_H height[cm] + C_M mass[kg]`` of the
  cross-sectional area (CSA), the medio-lateral (ML-d) and antero-posterior
  (AP-d, negative: posterior) distance of the muscle centroid from the vertebral
  body centroid. Evaluated at the men's mean (:data:`ANDERSON_MALE_MEAN`). T6,
  T12 and L1 are the authors' scaled regressions (not measured).
* Pai, Zhang, Street, Wilson, Brown & Oxland 2021, JOR Spine 4:e1139, Table 3:
  upright open MRI, 6 young adults (5 men; 26 +/- 6 yr, 177 cm, 75 kg), average
  of supine, standing, flexed and sitting; CSA of both sides, centroid radius
  from the vertebral body centroid and its angle from the body-canal line.
* Marras, Jorgensen, Granata & Wiand 2001, Clin Biomech 16:38, Table 2: supine
  MRI, 10 young men, fibre-angle corrected areas; their "erector spinae" holds
  ES and TS (Anderson 2012, Discussion).
* Bayoglu, Geeraedts, Groenen, Verdonschot, Koopman & Homminga 2017, J Biomech
  58:52, Table 1: dissection of one embalmed man (79 yr, 154 cm, 51 kg; right
  side), per muscle element. The longissimus thoracis and iliocostalis lumborum
  are in a companion paper that was not read.

``grade`` follows the repository rule: gating where two independent
measurements agree (within the smaller SD) or one large-sample norm exists.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from myosuite.biomechanics.trunk_neck_refs import Reference

ANDERSON2012 = (
    "Anderson, D'Agostino, Bruno, Manoharan & Bouxsein 2012, J Biomech 45:66, Table 3"
)
PAI2021 = (
    "Pai S, Zhang, Street, Wilson, Brown & Oxland 2021, JOR Spine 4:e1139, Table 3"
)
MARRAS2001 = "Marras, Jorgensen, Granata & Wiand 2001, Clin Biomech 16:38, Table 2"

ANDERSON_MALE_MEAN = (0.0, 59.4, 177.6, 86.3)
"""Sex (0 male), age [yr], height [cm] and mass [kg] of Anderson 2012's men."""

_Row = tuple[float, float, float, float, float, float | None]

ANDERSON_TS: Mapping[str, Mapping[int, _Row]] = {
    "csa": {
        6: (0.59, -0.48, -2.02e-2, 1.74e-2, 4.97e-3, None),
        7: (0.52, -0.43, -1.79e-2, 1.55e-2, 4.41e-3, 0.55),
        8: (1.82, -0.52, -2.18e-2, 1.16e-2, -2.21e-3, 0.51),
        9: (1.19, -0.32, -1.42e-2, 9.50e-3, 4.31e-3, 0.63),
        10: (1.00, -0.46, -1.36e-2, 1.02e-2, 8.07e-3, 0.62),
        11: (-1.01, -0.50, -3.36e-3, 1.81e-2, 1.05e-2, 0.63),
        12: (-1.07, -0.52, -3.54e-3, 1.91e-2, 1.11e-2, None),
        13: (-4.46, -0.73, -9.67e-3, 5.17e-2, -5.02e-3, None),
        14: (-5.23, -0.86, -1.13e-2, 6.06e-2, -5.89e-3, 1.12),
    },
    "ml": {
        6: (6.77e-2, -0.10, 3.15e-3, 6.89e-3, -1.21e-4, None),
        7: (6.04e-2, -8.94e-2, 2.81e-3, 6.15e-3, -1.08e-4, 0.18),
        8: (0.42, -7.92e-2, -1.33e-3, 5.05e-3, -7.70e-4, 0.16),
        9: (0.66, -4.05e-2, -6.21e-4, 1.80e-3, 2.27e-3, 0.16),
        10: (0.86, -8.84e-2, 2.26e-4, 5.38e-4, 1.75e-3, 0.14),
        11: (1.85, -0.23, 1.07e-3, -6.21e-3, 4.83e-3, 0.16),
        12: (1.90, -0.24, 1.10e-3, -6.40e-3, 4.97e-3, None),
        13: (-0.59, -1.48e-2, 2.90e-3, 8.49e-3, 2.34e-3, None),
        14: (-0.62, -1.56e-2, 3.07e-3, 8.98e-3, 2.47e-3, 0.14),
    },
    "ap": {
        6: (-1.46, 0.10, 8.56e-4, -1.32e-2, -5.16e-3, None),
        7: (-1.47, 0.10, 8.63e-4, -1.33e-2, -5.21e-3, 0.23),
        8: (-1.40, 0.13, 1.56e-3, -1.52e-2, -4.21e-3, 0.22),
        9: (-1.12, 0.15, 1.93e-3, -1.86e-2, -2.98e-3, 0.23),
        10: (-0.36, 0.11, -2.13e-3, -2.27e-2, -1.36e-3, 0.27),
        11: (0.35, 0.11, -1.32e-3, -2.87e-2, 1.46e-3, 0.31),
        12: (0.36, 0.11, -1.36e-3, -2.95e-2, 1.50e-3, None),
        13: (0.70, 3.11e-3, -1.02e-2, -2.86e-2, -1.88e-3, None),
        14: (0.75, 3.31e-3, -1.08e-2, -3.04e-2, -2.00e-3, 0.27),
    },
}
"""Anderson 2012 Table 3 transversospinalis rows ``(C_I, C_S, C_A, C_H, C_M, SEE)``:
CSA [cm2], ML-d and AP-d [cm]; SEE ``None`` for the scaled levels."""

ANDERSON_ES_CSA: Mapping[int, _Row] = {
    6: (3.48, -1.02, -2.90e-2, 4.94e-3, 2.31e-2, None),
    7: (3.60, -1.05, -3.00e-2, 5.11e-3, 2.39e-2, 1.16),
    8: (3.70, -1.14, -3.40e-2, 1.02e-2, 2.09e-2, 1.16),
    9: (6.36, -1.46, -4.31e-2, 2.72e-3, 1.83e-2, 1.16),
    10: (1.22, -1.07, -5.15e-2, 3.27e-2, 4.28e-2, 1.50),
    11: (-3.10, -0.90, -5.88e-2, 9.80e-2, -1.05e-2, 1.60),
    12: (-4.13, -1.20, -7.83e-2, 1.31e-1, -1.40e-2, None),
}
"""Anderson 2012 Table 3 erector spinae CSA rows [cm2]."""

PAI_TS: Mapping[int, tuple[float, float, float, float, float, float]] = {
    4: (524.0, 82.0, 44.0, 3.0, 15.0, 2.0),
    5: (438.0, 78.0, 44.0, 3.0, 15.0, 2.0),
    8: (467.0, 111.0, 47.0, 4.0, 14.0, 2.0),
    9: (520.0, 110.0, 48.0, 3.0, 13.0, 1.0),
}
"""Pai 2021 Table 3 transversospinalis: CSA of both sides [mm2] and SD, radius [mm]
and SD, angle [deg] and SD."""

PAI_ES_CSA_MM2: Mapping[int, tuple[float, float]] = {
    4: (1184.0, 232.0),
    5: (1321.0, 251.0),
    8: (2184.0, 449.0),
    9: (2413.0, 509.0),
}
"""Pai 2021 Table 3 erector spinae CSA of both sides [mm2] and SD."""

MARRAS_ES_CSA: Mapping[int, tuple[float, float]] = {
    8: (12.96, 2.1),
    9: (13.91, 2.5),
    10: (15.38, 2.9),
    11: (17.28, 2.8),
    12: (19.65, 3.0),
}
"""Marras 2001 Table 2, men, right "erector spinae" (ES with TS) [cm2] and SD."""


def anderson(row: _Row, person: tuple[float, ...] = ANDERSON_MALE_MEAN) -> float:
    """An Anderson 2012 regression evaluated for *person* (sex, age, height, mass)."""
    return float(row[0] + np.dot(row[1:5], person))


def _pai_ts(k: int) -> tuple[float, float, float]:
    """Pai 2021 TS per side: CSA [cm2], AP and ML distance [cm] of the centroid."""
    csa, _, r, _, ang, _ = PAI_TS[k]
    a = np.radians(ang)
    return csa / 200.0, 0.1 * r * float(np.cos(a)), 0.1 * r * float(np.sin(a))


def _ts_refs() -> dict[str, dict[int, tuple[Reference, ...]]]:
    out: dict[str, dict[int, tuple[Reference, ...]]] = {"csa": {}, "ap": {}, "ml": {}}
    anderson_sample = (
        "51 men (59 yr, 178 cm, 86 kg) and 49 women, QCT supine, men's mean"
    )
    pai_sample = "6 young adults (5 men, 26 yr), upright open MRI, mean of 4 postures"
    for k in range(4, 15):
        for q in ("csa", "ap", "ml"):
            refs: list[Reference] = []
            if k in ANDERSON_TS[q]:
                row = ANDERSON_TS[q][k]
                value = anderson(row)
                value = -value if q == "ap" else value
                scaled = row[5] is None
                refs.append(
                    Reference(
                        ANDERSON2012,
                        anderson_sample,
                        value,
                        row[5],
                        "cm2" if q == "csa" else "cm",
                        "informational" if scaled else "gating",
                        "scaled from the adjacent level by the authors"
                        if scaled
                        else "SD is the regression SEE",
                    )
                )
            if k in PAI_TS:
                csa, ap, ml = _pai_ts(k)
                sd = PAI_TS[k][1] / 200.0 if q == "csa" else 0.1 * PAI_TS[k][3]
                refs.append(
                    Reference(
                        PAI2021,
                        pai_sample,
                        {"csa": csa, "ap": ap, "ml": ml}[q],
                        sd,
                        "cm2" if q == "csa" else "cm",
                        note="AP = radius cos(angle), ML = radius sin(angle)",
                    )
                )
            if refs:
                out[q][k] = tuple(refs)
    return out


TS_REFS: Mapping[str, Mapping[int, tuple[Reference, ...]]] = _ts_refs()
"""Transversospinalis per vertebra ``k``: ``"csa"`` [cm2], ``"ap"`` (posterior
distance from the vertebral body centroid) and ``"ml"`` [cm]. Anderson's measured
levels (T7-T11, L2) are gating as a large-sample norm; at T8 and T9 Pai agrees
with it (2.34 / 2.39 and 2.60 / 2.41 cm2; 4.56 / 4.37 and 4.68 / 4.57 cm);
Pai's T4 and T5 and Anderson's scaled T6, T12 and L1 are informational."""


def ts_value(k: int, quantity: str) -> float:
    """Mean of the TS references of vertebra *k* (``"csa"``, ``"ap"`` or ``"ml"``)."""
    return float(np.mean([r.mean for r in TS_REFS[quantity][k]]))


def _es_refs() -> dict[int, tuple[Reference, ...]]:
    out: dict[int, tuple[Reference, ...]] = {}
    for k in range(6, 13):
        row = ANDERSON_ES_CSA[k]
        refs = [
            Reference(
                ANDERSON2012,
                "51 men and 49 women, QCT supine, men's mean; ES without TS",
                anderson(row),
                row[5],
                "cm2",
                note="older sample (59 yr); half the young-adult values",
            )
        ]
        if k in PAI_ES_CSA_MM2:
            csa, sd = PAI_ES_CSA_MM2[k]
            refs.append(
                Reference(
                    PAI2021,
                    "6 young adults, upright open MRI, ES without TS",
                    csa / 200.0,
                    sd / 200.0,
                    "cm2",
                )
            )
        out[k] = tuple(refs)
    return out


ES_CSA_CM2: Mapping[int, tuple[Reference, ...]] = _es_refs()
"""Erector spinae (without TS) per side at T6-T12 [cm2], informational: Anderson's
older adults and Pai's young adults differ by a factor of two."""


def _paraspinal_refs() -> dict[int, tuple[Reference, ...]]:
    out: dict[int, tuple[Reference, ...]] = {}
    for k in (8, 9):
        es, es_sd = PAI_ES_CSA_MM2[k]
        ts, ts_sd = PAI_TS[k][:2]
        out[k] = (
            Reference(
                MARRAS2001,
                "10 young men (26 yr), supine MRI, fibre-angle corrected",
                MARRAS_ES_CSA[k][0],
                MARRAS_ES_CSA[k][1],
                "cm2",
                "gating",
            ),
            Reference(
                PAI2021,
                "6 young adults, upright open MRI, ES + TS",
                (es + ts) / 200.0,
                float(np.hypot(es_sd, ts_sd)) / 200.0,
                "cm2",
                "gating",
                "SD combined as independent",
            ),
        )
    return out


PARASPINAL_CSA_CM2: Mapping[int, tuple[Reference, ...]] = _paraspinal_refs()
"""Erector spinae with transversospinalis per side at T8 and T9 [cm2] in young
adults: Marras and Pai agree (12.96 / 13.26 and 13.91 / 14.67 cm2), gating."""


BAYOGLU2017 = (
    "Bayoglu, Geeraedts, Groenen, Verdonschot, Koopman & Homminga 2017, "
    "J Biomech 58:52, Table 1"
)
BAYOGLU_PERSON = (0.0, 79.0, 154.0, 51.0)
"""Sex (0 male), age [yr], height [cm] and mass [kg] of Bayoglu 2017's cadaver."""


class DissectedElement(NamedTuple):
    """One muscle element of Bayoglu 2017's Table 1.

    ``upper`` and ``lower`` number the insertion and the origin: 1-12 for T1-T12 or
    the rib of that number, 13 for L1.
    """

    upper: int
    lower: int
    fibre_mm: float
    sarcomere_um: float
    optimal_fibre_mm: float
    tendon_mm: float
    pcsa_cm2: float


BAYOGLU_ELEMENTS: Mapping[str, tuple[DissectedElement, ...]] = {
    "iliocostalis_thoracis": (
        DissectedElement(5, 11, 147.5, 2.81, 141.6, 59.0, 0.19),
        DissectedElement(4, 10, 147.5, 2.81, 141.6, 88.5, 0.19),
        DissectedElement(3, 9, 147.5, 2.81, 141.6, 80.0, 0.19),
    ),
    "spinalis_thoracis": (
        DissectedElement(6, 12, 25.0, 3.55, 19.0, 110.0, 0.01),
        DissectedElement(5, 12, 54.0, 3.55, 41.1, 140.0, 0.07),
        DissectedElement(4, 13, 41.3, 3.55, 31.4, 186.0, 0.16),
        DissectedElement(4, 13, 47.0, 3.55, 35.8, 219.5, 0.21),
        DissectedElement(3, 13, 53.0, 3.55, 40.3, 224.0, 0.24),
        DissectedElement(7, 12, 20.0, 3.55, 15.2, 101.5, 0.02),
    ),
}
"""Iliocostalis thoracis (rib to rib) and spinalis thoracis (spinous process to
spinous process) of one side."""

BAYOGLU_RIB_LATERAL_MM: Mapping[int, float] = {
    3: 48.3,
    4: 54.4,
    5: 66.5,
    9: 68.4,
    10: 66.8,
    11: 65.9,
}
"""Distance of the iliocostalis thoracis attachments on each rib from the midline."""

BAYOGLU_SPINALIS_LATERAL_MM = 8.4
"""The same for the spinalis thoracis attachments (7.1-10.2 mm, mean of 12)."""

BAYOGLU_TS_DISC_CM2: tuple[float, ...] = (
    1.32, 1.47, 1.61, 1.56, 1.69, 1.71, 1.64, 1.73, 1.30, 1.31, 1.39, 1.29,
)  # fmt: skip
"""Summed PCSA of the same cadaver's semispinalis thoracis, multifidus and rotatores
elements crossing the disc below T1-T12 [cm2]."""


def dissected_disc_cm2(muscle: str) -> tuple[float, ...]:
    """Summed PCSA [cm2] of :data:`BAYOGLU_ELEMENTS`'s *muscle* crossing the disc
    below T1-T12."""
    return tuple(
        sum(e.pcsa_cm2 for e in BAYOGLU_ELEMENTS[muscle] if e.upper <= k < e.lower)
        for k in range(1, 13)
    )


__all__ = [
    "ANDERSON2012",
    "ANDERSON_ES_CSA",
    "ANDERSON_MALE_MEAN",
    "ANDERSON_TS",
    "BAYOGLU2017",
    "BAYOGLU_ELEMENTS",
    "BAYOGLU_PERSON",
    "BAYOGLU_RIB_LATERAL_MM",
    "BAYOGLU_SPINALIS_LATERAL_MM",
    "BAYOGLU_TS_DISC_CM2",
    "DissectedElement",
    "ES_CSA_CM2",
    "MARRAS2001",
    "MARRAS_ES_CSA",
    "PAI2021",
    "PAI_ES_CSA_MM2",
    "PAI_TS",
    "PARASPINAL_CSA_CM2",
    "TS_REFS",
    "anderson",
    "dissected_disc_cm2",
    "ts_value",
]
