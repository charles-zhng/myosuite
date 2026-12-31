# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Size of the back muscles in young adults, per vertebra, and the model's.

A scan measures the anatomical area: the muscle belly that a slice cuts. The model's
counterpart is volume per length (:func:`area_per_vertebra`): each fascicle's volume
(cross-section times optimal fibre length) lies along its belly, and what falls
between the discs above and below a vertebra is divided by the vertebra's height. The
sum of the cross-sections of all crossing fascicles is not comparable, because a long
fascicle crosses most levels with its tendon only.

Areas are per side, contain the fat inside the muscle, and hold every back muscle
between the spinous processes and the ribs (erector spinae, multifidus and
transversospinalis):

* Marras, Jorgensen, Granata & Wiand 2001, Clin Biomech 16:38, Table 2 (men, T8-L5).
* McGill, Santaguida & Stevens 1993, Clin Biomech 8:171: T8 and T9 as tabulated by Pai
  et al. 2021, Table 4; L1-L5 and the separate muscles as reproduced by Gungor 2013
  (dissertation, Auburn University), Tables 2.1 and 2.4.
* Pai et al. 2021, JOR Spine 4:e1139, Table 3 (T8, T9).

:data:`HELD_OUT` was not used to size the model
(:mod:`~myosuite.core.fullbody_v2.back_muscle_area`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import mujoco
import numpy as np

from myosuite.biomechanics.thoracic_extensor_refs import (
    PAI2021,
    PAI_ES_CSA_MM2,
    PAI_TS,
)
from myosuite.biomechanics.trunk_neck_refs import Reference
from myosuite.biomechanics.trunk_pcsa_refs import MARRAS2001_MASS_KG, REFERENCE_MASS_KG

MARRAS2001 = "Marras, Jorgensen, Granata & Wiand 2001, Clin Biomech 16:38, Table 2"
MCGILL1993 = (
    "McGill, Santaguida & Stevens 1993, Clin Biomech 8:171 (as reproduced by Pai et al. "
    "2021 and Gungor 2013)"
)
_MCGILL_MASS_KG = 81.5
_PAI_MASS_KG = 75.0

VERTEBRAE: tuple[str, ...] = (
    *(f"T{k}" for k in range(1, 13)),
    *(f"L{k}" for k in range(1, 6)),
)
"""T1 ... L5, the order of :func:`area_per_vertebra`."""
MEASURED: tuple[str, ...] = VERTEBRAE[7:]
"""Vertebrae with a scan (T8-L5)."""

_Sides = tuple[tuple[float, float], tuple[float, float]]
_MARRAS: Mapping[str, _Sides] = {
    "T8": ((12.96, 2.1), (13.09, 2.2)),
    "T9": ((13.91, 2.5), (13.97, 2.4)),
    "T10": ((15.38, 2.9), (15.94, 3.1)),
    "T11": ((17.28, 2.8), (17.92, 3.5)),
    "T12": ((19.65, 3.0), (19.84, 3.5)),
    "L1": ((22.49, 3.7), (22.53, 3.7)),
    "L2": ((25.60, 4.2), (25.41, 4.2)),
    "L3": ((25.03, 3.7), (25.21, 4.1)),
    "L4": ((20.08, 2.3), (20.15, 2.7)),
    "L5": ((4.95, 1.8), (5.17, 1.7)),
}
_MCGILL: Mapping[str, _Sides] = {
    "T8": ((10.49, 1.20), (11.29, 1.00)),
    "T9": ((14.13, 3.04), (14.71, 3.51)),
    "L1": ((26.15, 4.05), (27.23, 4.28)),
    "L2": ((28.54, 5.47), (28.33, 4.56)),
    "L3": ((28.31, 4.58), (29.33, 3.82)),
    "L4": ((21.51, 5.39), (22.34, 4.76)),
    "L5": ((9.05, 3.31), (9.86, 3.38)),
}
"""Right and left ``(mean, SD)`` [cm2] as published."""

_MCGILL_PARTS_CM2: Mapping[str, Mapping[str, tuple[float, float]]] = {
    "L1": {
        "longissimus": (12.48, 11.80),
        "iliocostalis": (11.81, 11.58),
        "multifidus": (2.90, 3.24),
    },
    "L2": {
        "longissimus": (11.75, 10.89),
        "iliocostalis": (11.04, 11.50),
        "multifidus": (3.43, 3.66),
    },
    "L3": {
        "longissimus": (7.47, 7.82),
        "iliocostalis": (13.68, 13.95),
        "multifidus": (4.47, 4.72),
    },
}


def _references() -> dict[str, tuple[Reference, ...]]:
    out = {}
    for v in MEASURED:
        refs = []
        for source, sample, table, mass in (
            (
                MARRAS2001,
                "10 men, 26.4 yr, supine MRI",
                _MARRAS,
                MARRAS2001_MASS_KG,
            ),
            (MCGILL1993, "15 men, 25.3 yr, supine MRI", _MCGILL, _MCGILL_MASS_KG),
        ):
            if v in table:
                mean, sd = REFERENCE_MASS_KG / mass * np.mean(table[v], axis=0)
                refs.append((source, sample, float(mean), float(sd)))
        k = int(v[1:])
        if v[0] == "T" and k in PAI_ES_CSA_MM2:
            (es, es_sd), (ts, ts_sd) = PAI_ES_CSA_MM2[k], PAI_TS[k][:2]
            s = REFERENCE_MASS_KG / _PAI_MASS_KG / 200.0
            refs.append(
                (
                    PAI2021,
                    "6 adults, 26 yr, upright MRI",
                    s * (es + ts),
                    s * float(np.hypot(es_sd, ts_sd)),
                )
            )
        grade = "gating" if len(refs) > 1 and v != "L5" else "informational"
        out[v] = tuple(
            Reference(*r, "cm2", grade, "x body mass to 84.3 kg") for r in refs
        )
    return out


BACK_AREA_CM2: Mapping[str, tuple[Reference, ...]] = _references()
"""Back-muscle area of young adults at each vertebra, carried to the reference person
by body mass. T10-T12 have one study; at L5 the two differ by more than an SD."""

PARTS_CM2: Mapping[str, Mapping[str, float]] = {
    v: {
        p: REFERENCE_MASS_KG / _MCGILL_MASS_KG * float(np.mean(a))
        for p, a in parts.items()
    }
    for v, parts in _MCGILL_PARTS_CM2.items()
}
"""McGill 1993's longissimus, iliocostalis and multifidus at L1-L3, reference person."""

HELD_OUT: Mapping[str, Reference] = {
    "lumbar_volume": Reference(
        "Crawford et al. 2016, AJNR 37:742",
        "40 men, 20-61 yr, 181.7 cm, 76.1 kg, Dixon MRI",
        REFERENCE_MASS_KG * 1.70 / (76.1 * 1.817) * 811.6,
        REFERENCE_MASS_KG * 1.70 / (76.1 * 1.817) * 98.9,
        "ml",
        note="multifidus and erector spinae, L1 to S1, both sides, x height x mass",
    ),
    "erector_spinae_l4": Reference(
        "Northern Finland Birth Cohort 1986, 2019, Sci Rep, "
        "doi:10.1038/s41598-019-56186-4",
        "156 men, 30.5 yr, MRI at the upper edge of L4",
        22.2,
        3.7,
        "cm2",
        note="per side, unscaled (body size at the scan not reported)",
    ),
    "multifidus_l4": Reference(
        "Northern Finland Birth Cohort 1986, 2019, Sci Rep, "
        "doi:10.1038/s41598-019-56186-4",
        "156 men, 30.5 yr, MRI at the upper edge of L4",
        7.5,
        1.4,
        "cm2",
        note="per side, unscaled",
    ),
    "erector_spinae_volume": Reference(
        "Riem et al. 2026, J Appl Physiol 140:1, Table 3",
        "49 men, 32 yr, 1.80 m, 76.8 kg, Dixon MRI",
        REFERENCE_MASS_KG * 1.70 / (76.8 * 1.80) * 552.13,
        REFERENCE_MASS_KG * 1.70 / (76.8 * 1.80) * 95.12,
        "ml",
        note="per side, x height x mass",
    ),
}
"""Sizes kept out of the design."""


def band_cm2(vertebra: str) -> tuple[float, float]:
    """Lowest mean - SD and highest mean + SD of the scans at *vertebra*."""
    refs = BACK_AREA_CM2[vertebra]
    return min(r.mean - r.sd for r in refs), max(r.mean + r.sd for r in refs)


BACK_PATTERN = r"^(IL_|LTp|MF_|TS_|ICT_|SPT_)"
"""Back muscles of the model, native or added by an option."""
LONGISSIMUS_UPPER_TENDON_M = 0.035
ILIOCOSTALIS_UPPER_TENDON_SHARE = 0.42
"""Tendon at the upper end of the fascicles to the thorax: 3-4 cm in the longissimus;
12-15 cm above and 18-19 cm below the belly in the iliocostalis (Macintosh & Bogduk
1987, Spine 12:658, as tabulated by Vasavada & Ward, Table 3-2)."""


def _discs(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    from myosuite.core.fullbody_v2 import anatomy_spine, thoracic_spine  # noqa: PLC0415

    joints = [thoracic_spine.level_joint(lv, "FE") for lv in thoracic_spine.LEVELS]
    joints += [
        anatomy_spine.level_joint(lv, "FE")
        for lv in ("L1_L2", "L2_L3", "L3_L4", "L4_L5", "L5_S1")
    ]
    c = np.array([data.xanchor[model.joint(j).id] for j in joints])
    up = np.vstack([2 * c[:1] - c[1:2], c[:-1]])
    down = np.vstack([c[1:], 2 * c[-1:] - c[-2:-1]])
    axis = (up - down) / np.linalg.norm(up - down, axis=1)[:, None]
    return c, axis


def vertebra_heights(model: mujoco.MjModel) -> np.ndarray:
    """``(17,)`` distance between the discs above and below T1 ... L5 [m] at ``qpos0``
    (T1 takes T2's)."""
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    h = np.linalg.norm(np.diff(_discs(model, data)[0], axis=0), axis=1)
    return np.r_[h[0], h]


def _upper_tendon(name: str, tendon: float) -> float:
    if name.startswith("LTpT_"):
        return min(LONGISSIMUS_UPPER_TENDON_M, tendon)
    share = ILIOCOSTALIS_UPPER_TENDON_SHARE if name.startswith("IL_R") else 0.5
    return share * tendon


def area_per_vertebra(
    model: mujoco.MjModel, force_per_area: float, side: str = "r", samples: int = 2000
) -> tuple[list[str], np.ndarray]:
    """Anatomical area of each back fascicle at every vertebra at ``qpos0``.

    Args:
        model: Compiled body with a thoracic spine and native back muscles.
        force_per_area: Peak force over cross-section of its back muscles [N/cm2].
        side: ``"r"`` or ``"l"``.
        samples: Points along each belly.

    Returns:
        Fascicle names without side suffix and their ``(17, n)`` areas [cm2]. The belly
        of a fascicle to the thorax starts below its measured upper tendon, every other
        belly lies in the middle of its path.
    """
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        peak_isometric_force,
    )

    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    discs, axis = _discs(model, data)
    height = vertebra_heights(model)
    names, columns = [], []
    for a in range(model.nu):
        name = model.actuator(a).name
        if not (re.match(BACK_PATTERN, name) and name.endswith(f"_{side}")):
            continue
        t = model.actuator_trnid[a, 0]
        adr, num = data.ten_wrapadr[t], data.ten_wrapnum[t]
        path = data.wrap_xpos.reshape(-1, 3)[adr : adr + num]
        if path[0, 2] < path[-1, 2]:
            path = path[::-1]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        lo, hi = model.actuator_lengthrange[a]
        r0, r1 = model.actuator_gainprm[a, :2]
        l0 = (hi - lo) / (r1 - r0)
        belly = min(data.actuator_length[a] - (lo - r0 * l0), s[-1])
        start = _upper_tendon(name, s[-1] - belly)
        x = start + belly * (np.arange(samples) + 0.5) / samples
        p = np.stack([np.interp(x, s, path[:, i]) for i in range(3)], axis=1)
        below = (((p[:, None] - discs) * axis).sum(2) < 0.0).sum(1)
        share = np.bincount(below, minlength=len(VERTEBRAE) + 1)[:-1] / samples
        volume_cm3 = peak_isometric_force(model, a) / force_per_area * 100.0 * l0
        names.append(name[:-2])
        columns.append(share * volume_cm3 / (100.0 * height))
    return names, np.array(columns).T


__all__ = [
    "BACK_AREA_CM2",
    "BACK_PATTERN",
    "HELD_OUT",
    "MEASURED",
    "PARTS_CM2",
    "VERTEBRAE",
    "area_per_vertebra",
    "band_cm2",
    "vertebra_heights",
]
