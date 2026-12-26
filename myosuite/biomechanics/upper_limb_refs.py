# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Shoulder, arm and hand of a full-body model against measured human data.

Published summary values (each with its source, sample and spread) and the model
quantities they are compared with: muscle architecture, maximal isometric moments,
moment arms, joint ranges, segment inertia and glenohumeral load. Joint moments
use the strength calibration's evaluator (agonists at full activation, the body
held, couplings projected, gravity excluded), so a check reproduces a
dynamometer test; staged strength tables are read from ``$MYOSUITE_BIOMECH_REFS``
(:func:`strength_rows`).

Model conventions (``myofullbody_v2``, MoBL-ARMS arm): right-arm muscles carry no
side suffix (``BIClong``), joints do (``elbow_flexion_r``); ``elbow_flexion`` +
flexion, ``pro_sup`` + pronation (-90 deg fully supinated), ``flexion`` + wrist
flexion, ``deviation`` + radial deviation, ``shoulder_elv`` thoracohumeral
elevation in the plane ``elv_angle`` (0 abduction, 90 deg flexion).

Grading (agent rules of the project): a reference is ``gating`` when at least
two independent measurements agree (their mean +/- 2 SD intervals overlap) or
one large-sample norm exists; otherwise ``informational``. A gating check passes
when the model lies within 2 SD of at least one of the agreeing measurements.
Isometric strength follows :data:`STRENGTH_GATES`: a study that does not state its
joint angles decides nothing, and the one that does then decides alone.
"""

from __future__ import annotations

import csv
import dataclasses
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import mujoco
import numpy as np

from myosuite.biomechanics import cmaes_calibration as cc
from myosuite.biomechanics import cmaes_calibration_refs as cr
from myosuite.biomechanics import fullbody_parity as fp

REF_MASS = 84.3
"""Mass [kg] of the reference person of the strength variants (the model's mass)."""

REF_HEIGHT = 1.70
"""Stature [m] of the reference person (Rajagopal 2016's generic model)."""


@dataclasses.dataclass(frozen=True)
class Measurement:
    """One published value.

    Attributes:
        mean: Mean (or median) [unit of the check].
        sd: Between-subject SD; ``nan`` where the source prints none.
        source: Short citation.
        sample: Who and how many, in vivo or cadaver.
        status: ``transcribed`` (read from a table or text), ``digitised``
            (read off a figure) or ``unverified`` (abstract or secondary source).
    """

    mean: float
    sd: float
    source: str
    sample: str
    status: str = "transcribed"

    def band(self, k: float = 2.0) -> tuple[float, float]:
        """``mean -/+ k SD`` (the mean alone when no SD is printed)."""
        s = 0.0 if math.isnan(self.sd) else k * self.sd
        return self.mean - s, self.mean + s


def agree(refs: Sequence[Measurement], k: float = 2.0) -> bool:
    """At least two measurements whose ``mean +/- k SD`` intervals all overlap."""
    if len(refs) < 2:
        return False
    lo = max(r.band(k)[0] for r in refs)
    hi = min(r.band(k)[1] for r in refs)
    return lo <= hi


def within_any(value: float, refs: Sequence[Measurement], k: float = 2.0) -> bool:
    """*value* within ``mean +/- k SD`` of at least one measurement."""
    return any(r.band(k)[0] <= value <= r.band(k)[1] for r in refs)


# ----------------------------------------------------------------- architecture

HOLZBAUR2007B = (
    "Holzbaur, Murray, Gold & Delp 2007, J Biomech 40:742, Table 2 "
    "(MRI, 10 young adults, 5 F / 5 M, 24-37 yr, 158-188 cm)"
)
RIEM2026 = (
    "Riem et al. 2026, J Appl Physiol 140:1, supplement Table S1 (MRI; "
    "sample size not read: paper not accessible; figshare doi:10.6084/m9.figshare.30371464, CC BY 4.0)"
)
MURRAY2000 = (
    "Murray, Buchanan & Delp 2000, J Biomech 33:943, Table 2 (10 cadaver arms, "
    "fascicle lengths normalised to 2.8 um sarcomeres)"
)

VOLUME_GROUPS: dict[str, tuple[str, ...]] = {
    "LAT": ("LAT1", "LAT2", "LAT3"),
    "PEC": ("PECM1", "PECM2", "PECM3"),
    "DELT": ("DELT1", "DELT2", "DELT3"),
    "SUPRA": ("SUPSP",),
    "INFRA+TMIN": ("INFSP", "TMIN"),
    "SUBSCAP": ("SUBSC",),
    "TMAJ": ("TMAJ",),
    "CORACO": ("CORB",),
    "TRI": ("TRIlong", "TRIlat", "TRImed"),
    "BIC": ("BIClong", "BICshort"),
    "BRA": ("BRA",),
    "BRD": ("BRD",),
    "ANC": ("ANC",),
    "SUP": ("SUP",),
    "PT": ("PT",),
    "PQ": ("PQ",),
    "ECR": ("ECRL", "ECRB"),
    "ECU": ("ECU",),
    "FCR+PL": ("FCR", "PL"),
    "FCU": ("FCU",),
}
"""Measured muscle (Riem 2026's grouping) -> model muscles (right arm, no fingers)."""

HOLZBAUR2007B_VOLUME_PCT: dict[str, tuple[float, float]] = {
    "LAT": (9.8, 1.5),
    "PEC": (10.7, 2.0),
    "DELT": (15.2, 1.0),
    "SUPRA": (2.0, 0.3),
    "INFRA": (4.8, 0.7),
    "TMIN": (1.1, 0.3),
    "SUBSCAP": (6.6, 0.8),
    "TMAJ": (1.3, 0.3),
    "CORACO": (0.9, 0.3),
    "TRI": (14.5, 0.7),
    "BIC": (5.6, 0.5),
    "BRA": (5.7, 0.7),
    "BRD": (2.5, 0.5),
    "ANC": (0.4, 0.1),
    "SUP": (0.8, 0.2),
    "PT": (1.5, 0.2),
    "PQ": (0.4, 0.1),
    "ECRB": (0.9, 0.2),
    "ECRL": (1.5, 0.2),
    "ECU": (0.7, 0.1),
    "FCR": (1.3, 0.2),
    "FCU": (1.5, 0.3),
    "PL": (0.4, 0.1),
}
"""Holzbaur 2007b Table 2: volume fraction [% of the 32 muscles], mean (SD)."""

HOLZBAUR2007B_PCSA_CM2: dict[str, tuple[float, float]] = {
    "LAT": (13.9, 6.5),
    "PEC": (15.9, 8.3),
    "DELT": (25.0, 8.7),
    "SUPRA": (4.8, 1.6),
    "INFRA": (11.9, 4.2),
    "TMIN": (3.7, 1.5),
    "SUBSCAP": (14.1, 4.4),
    "TMAJ": (2.5, 0.9),
    "CORACO": (2.4, 1.3),
    "TRI": (40.0, 15.4),
    "BIC": (8.2, 3.4),
    "BRA": (14.4, 5.9),
    "BRD": (3.9, 1.8),
    "ANC": (1.3, 0.6),
    "SUP": (2.3, 0.7),
    "PT": (6.5, 2.2),
    "PQ": (3.7, 1.9),
    "ECRB": (2.5, 0.7),
    "ECRL": (2.7, 1.2),
    "ECU": (2.3, 0.9),
    "FCR": (3.9, 1.6),
    "FCU": (6.6, 2.0),
    "PL": (1.4, 0.5),
}
"""Holzbaur 2007b Table 2: PCSA [cm^2] (MRI volume over cadaver-ratio fibre length),
mean (SD) over the 10 subjects (69.2 kg, 1.715 m mean)."""

HOLZBAUR2007B_MASS_KG = 69.2
"""Mean body mass of Holzbaur 2007b's subjects [kg] (Table 1)."""

HOLZBAUR2007B_HEIGHT_M = 1.715
"""Mean stature of Holzbaur 2007b's subjects [m] (Table 1)."""

HOLZBAUR2007B_VOLUME_CM3: dict[str, tuple[float, float]] = {
    "LAT": (262.3, 147.2),
    "PEC": (290.0, 169.0),
    "DELT": (380.5, 157.7),
    "SUPRA": (50.0, 20.4),
    "INFRA": (118.6, 46.7),
    "TMIN": (28.0, 13.9),
    "SUBSCAP": (164.5, 63.9),
    "TMAJ": (32.7, 16.3),
    "CORACO": (25.2, 16.6),
    "TRI": (372.1, 177.3),
    "BIC": (143.7, 68.7),
    "BRA": (143.7, 63.7),
    "BRD": (65.1, 36.0),
    "ANC": (10.8, 5.2),
    "SUP": (19.7, 8.4),
    "PT": (38.4, 17.2),
    "PQ": (11.2, 5.8),
    "ECRB": (21.6, 9.1),
    "ECRL": (37.5, 19.0),
    "ECU": (17.0, 7.4),
    "FCR": (34.8, 17.1),
    "FCU": (37.1, 13.6),
    "PL": (10.0, 3.9),
}
"""Holzbaur 2007b Table 2: muscle volume [cm^3], mean (SD) over the 10 subjects (dominant
arm; the SDs include the three-fold range of total volume, 1427-4426 cm^3)."""


def holzbaur_group_volumes_cm3() -> dict[str, float]:
    """Holzbaur 2007b mean volumes [cm^3] summed into :data:`VOLUME_GROUPS`."""
    out: dict[str, float] = {}
    for k, (v, _) in HOLZBAUR2007B_VOLUME_CM3.items():
        g = _HOLZBAUR_TO_GROUP.get(k, k)
        out[g] = out.get(g, 0.0) + v
    return {g: out[g] for g in VOLUME_GROUPS}


RIEM2026_VOLUME_PCT: dict[str, tuple[float, float]] = {
    "LAT": (14.68, 1.16),
    "PEC": (11.69, 1.22),
    "DELT": (14.65, 0.75),
    "SUPRA": (2.33, 0.34),
    "INFRA+TMIN": (5.94, 0.52),
    "SUBSCAP": (4.77, 0.61),
    "TMAJ": (0.96, 0.17),
    "CORACO": (1.06, 0.18),
    "TRI": (14.28, 0.97),
    "BIC": (5.66, 0.5),
    "BRA": (4.7, 0.5),
    "BRD": (2.28, 0.31),
    "ANC": (0.34, 0.06),
    "SUP": (0.58, 0.11),
    "PT": (1.28, 0.2),
    "PQ": (0.29, 0.07),
    "ECR": (2.05, 0.19),
    "ECU": (0.69, 0.13),
    "FCR+PL": (1.87, 0.27),
    "FCU": (1.42, 0.19),
}
"""Riem 2026 Table S1: volume fraction [% of their 25 upper-body muscles], mean +/- SD
(digit and deep forearm extensors, FDS, FDP and FPL not listed here: no model muscle
without fingers)."""

_HOLZBAUR_TO_GROUP = {
    "INFRA": "INFRA+TMIN",
    "TMIN": "INFRA+TMIN",
    "ECRB": "ECR",
    "ECRL": "ECR",
    "FCR": "FCR+PL",
    "PL": "FCR+PL",
}


def _renormalised(
    table: Mapping[str, tuple[float, float]], groups: Sequence[str]
) -> dict[str, tuple[float, float]]:
    """Fractions [%] over *groups* only; SDs scaled with the means."""
    merged: dict[str, list[float]] = {}
    for k, (m, s) in table.items():
        g = _HOLZBAUR_TO_GROUP.get(k, k)
        if g in groups:
            a = merged.setdefault(g, [0.0, 0.0])
            a[0] += m
            a[1] = math.hypot(a[1], s)
    total = sum(v[0] for v in merged.values())
    return {g: (100 * m / total, 100 * s / total) for g, (m, s) in merged.items()}


def volume_fraction_refs() -> dict[str, list[Measurement]]:
    """Measured volume fractions [%] of :data:`VOLUME_GROUPS`, renormalised to those groups."""
    groups = list(VOLUME_GROUPS)
    out: dict[str, list[Measurement]] = {g: [] for g in groups}
    for table, src, sample in (
        (HOLZBAUR2007B_VOLUME_PCT, HOLZBAUR2007B, "MRI, 10 young adults"),
        (RIEM2026_VOLUME_PCT, RIEM2026, "MRI, healthy adults (n not read)"),
    ):
        for g, (m, s) in _renormalised(table, groups).items():
            out[g].append(Measurement(m, s, src, sample))
    return out


MURRAY2000_FIBRE_CM: dict[str, tuple[float, float]] = {
    "BRD": (17.7, 3.0),
    "BIClong": (12.8, 3.2),
    "BICshort": (14.5, 3.2),
    "ECRL": (9.2, 1.8),
    "BRA": (9.9, 1.6),
    "PT": (5.5, 1.2),
    "TRIlong": (12.7, 2.1),
    "TRIlat": (9.3, 2.8),
}
"""Murray 2000 Table 2: optimal fascicle length [cm], mean (SD), 10 cadaver arms."""

AN1981_FIBRE_CM: dict[str, float] = {
    "BRD": 16.4,
    "BIClong": 13.6,
    "BICshort": 15.0,
    "ECRL": 7.8,
    "BRA": 9.0,
    "PT": 5.6,
    "TRIlong": 10.2,
    "TRIlat": 8.4,
}
"""An et al. 1981 (J Biomech 14:659; 4 cadavers) fibre lengths [cm] as tabulated in
Murray 2000 Table 3 (not normalised to a sarcomere length): the independent
measurement each Murray value is checked against."""

MURRAY2000_PCSA_CM2: dict[str, float] = {
    "BRD": 1.2,
    "BIClong": 2.5,
    "BICshort": 2.1,
    "ECRL": 1.5,
    "BRA": 5.4,
    "PT": 2.8,
    "TRIlong": 4.3,
    "TRIlat": 10.5,
}
"""Murray 2000 Table 2: cadaver PCSA [cm^2] (means; SDs 0.5-5.2 printed)."""


def muscle_architecture(model: mujoco.MjModel, names: Sequence[str]) -> dict[str, dict]:
    """Peak isometric force [N], optimal fibre length [m] and their product of muscles.

    Rigid muscles: ``L0 = (lmax - lmin) / (range1 - range0)``; elastic muscles
    their ``l_opt``.
    """
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    elastic = em.elastic_actuator_mask(model)
    out = {}
    for n in names:
        a = model.actuator(n).id
        if elastic[a]:
            p = em.ElasticMuscleParams.from_model(model, [a])
            f0, l0 = float(p.f_max[0]), float(p.l_opt[0])
        else:
            lo, hi = model.actuator_lengthrange[a]
            r0, r1 = model.actuator_gainprm[a, 0:2]
            f0, l0 = fp.peak_isometric_force(model, a), float((hi - lo) / (r1 - r0))
        out[n] = {"f0_n": f0, "l_opt_m": l0, "f0_l0": f0 * l0}
    return out


def model_volume_fractions(arch: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Volume fraction [%] of each :data:`VOLUME_GROUPS` group, taking volume
    proportional to ``F0 L0`` (one specific tension for every muscle)."""
    v = {g: sum(arch[m]["f0_l0"] for m in ms) for g, ms in VOLUME_GROUPS.items()}
    total = sum(v.values())
    return {g: 100 * x / total for g, x in v.items()}


# ---------------------------------------------------------------- moment arms

MURRAY2002 = (
    "Murray, Buchanan & Delp 2002, J Biomech 35:19, Table 3 (10 cadaver arms, "
    "tendon excursion, forearm neutral; same specimens as Murray 2000)"
)

MURRAY2002_PEAK_ARM: dict[str, tuple[float, float, float, tuple[float, float]]] = {
    "BRD": (77.0, 7.0, 108.0, (100.0, 118.0)),
    "BIC": (47.0, 4.0, 88.0, (80.0, 93.0)),
    "ECRL": (32.0, 5.0, 106.0, (99.0, 115.0)),
    "BRA": (26.0, 3.0, 88.0, (76.0, 102.0)),
    "PT": (17.0, 3.0, 100.0, (94.0, 113.0)),
    "TRI": (23.0, 3.0, 44.0, (31.0, 62.0)),
}
"""Murray 2002 Table 3: peak elbow moment arm [mm] mean, SD, angle of the peak
[deg flexion] and its range over specimens (triceps: extension arm)."""

ELBOW_ARM_MUSCLES = {
    "BRD": ("BRD",),
    "BIC": ("BIClong", "BICshort"),
    "ECRL": ("ECRL",),
    "BRA": ("BRA",),
    "PT": ("PT",),
    "TRI": ("TRIlong", "TRIlat", "TRImed"),
}
"""Measured muscle -> model muscles averaged (one distal tendon)."""

GONZALEZ1997 = (
    "Gonzalez, Buchanan & Delp 1997, J Biomech 30:705, Fig. 3 (digitised, about "
    "+/-1 mm): Brand & Hollister 1993 (Clinical Mechanics of the Hand, cadaver) and "
    "Loren et al. 1996 (J Hand Surg 21A:1, cadaver) at the neutral wrist"
)

WRIST_ARM_NEUTRAL_MM: dict[str, dict[str, dict[str, float]]] = {
    "ECRL": {
        "brand": {"flex": -10.0, "ulnar": -21.1},
        "loren": {"flex": -10.8, "ulnar": -20.8},
    },
    "ECRB": {
        "brand": {"flex": -13.8, "ulnar": -11.9},
        "loren": {"flex": -16.3, "ulnar": -15.4},
    },
    "ECU": {
        "brand": {"flex": -5.7, "ulnar": 25.0},
        "loren": {"flex": -7.1, "ulnar": 27.7},
    },
    "FCR": {"brand": {"flex": 17.7, "ulnar": -9.9}},
    "FCU": {
        "brand": {"flex": 18.5, "ulnar": 16.4},
        "loren": {"flex": 14.0, "ulnar": 23.3},
    },
    "PL": {"brand": {"flex": 21.6, "ulnar": -2.2}},
}
"""Wrist moment arms [mm] at neutral, flexion and ulnar deviation positive
(Gonzalez 1997 Fig. 3 read at 300 dpi; Loren's FCR and PL are hidden under other
markers). Specimen numbers are not printed in Gonzalez 1997."""

WRIST_ARM_TOLERANCE_MM = 3.0
"""Allowance [mm] around the two cadaver values of a wrist moment arm: the
digitising error (about 1 mm) plus typical inter-specimen spread of wrist tendon
moment arms (judgement; no SDs are printed in the figure)."""

GARLAND2018 = (
    "Garland, Shah & Kedgley 2018, J Biomech 68:136 (PMC5793998), Table 1: "
    "tendon excursion over each specimen's flexion-extension range, forearm mid-prone"
)

WRIST_FE_ARM_MM: dict[str, Measurement] = {
    "FCR": Measurement(12.2, 2.1, GARLAND2018, "10 cadaver wrists"),
    "FCU": Measurement(11.3, 2.1, GARLAND2018, "10 cadaver wrists"),
    "ECRL": Measurement(-6.6, 3.0, GARLAND2018, "10 cadaver wrists"),
    "ECRB": Measurement(-10.8, 2.8, GARLAND2018, "10 cadaver wrists"),
    "ECU": Measurement(-4.0, 0.9, GARLAND2018, "10 cadaver wrists"),
}
"""Flexion-extension moment arms [mm] (flexion positive) averaged over the measured
range. Garland et al. report these tendons' moment arms as about constant over the
range and their values within 2 SD of Brand & Hollister's, Horii et al. 1993's (7
wrists) and Loren et al. 1996's (5 wrists), so with :data:`WRIST_ARM_NEUTRAL_MM` a
moment arm is gating over the whole goniometric range: within 2 SD of Garland's or
within :data:`WRIST_ARM_TOLERANCE_MM` of a neutral cadaver value."""


def wrist_fe_arm_band(muscle: str) -> tuple[float, float]:
    """Union [mm] of Garland's ``mean +/- 2 SD`` and the neutral cadaver values
    ``+/-`` :data:`WRIST_ARM_TOLERANCE_MM` (the bands overlap for every muscle)."""
    lo, hi = WRIST_FE_ARM_MM[muscle].band()
    for ref in WRIST_ARM_NEUTRAL_MM[muscle].values():
        lo = min(lo, ref["flex"] - WRIST_ARM_TOLERANCE_MM)
        hi = max(hi, ref["flex"] + WRIST_ARM_TOLERANCE_MM)
    return lo, hi


ACKLAND2008 = (
    "Ackland, Pak, Richardson & Pandy 2008, J Anat 213:383, abstract "
    "(8 cadaver shoulders, tendon excursion)"
)

ACKLAND2008_SIGNS: dict[str, dict[str, int]] = {
    "abduction": {
        "DELT1": 1,
        "DELT2": 1,
        "TMAJ": -1,
        "LAT2": -1,
        "LAT3": -1,
        "PECM2": -1,
        "PECM3": -1,
    },
    "flexion": {
        "PECM1": 1,
        "SUPSP": 1,
        "DELT1": 1,
        "TMAJ": -1,
        "DELT3": -1,
        "PECM3": -1,
    },
}
"""Ackland 2008's named most effective abductors / adductors (coronal plane) and
flexors / extensors (sagittal plane): +1 elevating, -1 depressing (pectoralis
major inferior as an extensor)."""


def moment_arms(
    model: mujoco.MjModel,
    muscles: Sequence[str],
    joint: str,
    angles_deg: Sequence[float],
    posture_deg: Mapping[str, float] | None = None,
) -> np.ndarray:
    """``(angles, muscles)`` moment arms [mm] about the model coordinate *joint*.

    ``r = -dL/dq`` along the coupled direction of the coordinate (couplings
    projected), positive when the muscle moves the joint in its positive
    direction. *posture_deg* gives other joints (full names).
    """
    pose = {k: math.radians(v) for k, v in (posture_deg or {}).items()}
    samples = tuple(
        cc.TorqueSample(joint=joint, angle=math.radians(a), direction=1, posture=pose)
        for a in angles_deg
    )
    geom = cc.probe_protocol(
        model, cc.Protocol(samples=samples, muscles=tuple(muscles)), min_arm=0.0
    )
    order = [geom.names.index(m) for m in muscles]
    return 1e3 * geom.arm[:, order]


# ----------------------------------------------------------------- strength


@dataclasses.dataclass(frozen=True)
class StrengthCheck:
    """One measured maximal moment and how the model reproduces the test.

    Attributes:
        key: Row label.
        action: :data:`~myosuite.biomechanics.cmaes_calibration_refs.NORMATIVE_ACTIONS` key.
        angle_deg: Tested angle (anatomical convention).
        posture_deg: Other joints (stems), as in ``make_strength_variants.py``.
        velocity_deg_s: Concentric speed (0 isometric).
        folder: Staged table under ``joint_strength``.
        row_match: Column values selecting the row.
        role: ``fit`` (used by the strength calibration) or ``heldout``.
        peak_over_deg: For a mean of individual peak moments, the angle span
            [deg] over which the model's peak is taken (``angle_deg`` ignored).
    """

    key: str
    action: str
    angle_deg: float
    posture_deg: Mapping[str, float]
    folder: str
    row_match: Mapping[str, str]
    velocity_deg_s: float = 0.0
    role: str = "fit"
    peak_over_deg: tuple[float, float] | None = None


_HOLZ_SHOULDER = {"elbow_flexion": 0.0, "pro_sup": 0.0, "flexion": 0.0}
_HOLZ_ELBOW = {"shoulder_elv": 0.0, "pro_sup": -90.0, "flexion": 0.0}
_HOLZ_WRIST = {"shoulder_elv": 0.0, "elbow_flexion": 90.0, "pro_sup": 90.0}
DELP_POSTURE = {
    "elv_angle": 0.0,
    "shoulder_elv": 90.0,
    "elbow_flexion": 90.0,
    "pro_sup": 0.0,
}
"""Arm posture [deg] of Delp et al. 1996's wrist strength trials."""
_HARBO = {"shoulder_elv": 0.0, "elbow_flexion": 90.0, "pro_sup": 0.0}
PELEG_POSTURE = {"shoulder_elv": 0.0, "elbow_flexion": 70.0, "pro_sup": 0.0}
"""Arm posture [deg] of Peleg et al. 2025's wrist dynamometry."""


def _iso(folder: str, action: str, sex: str = "M", **extra: str) -> dict[str, str]:
    return {"joint_action": action, "contraction": "isometric", "sex": sex, **extra}


STRENGTH_CHECKS: tuple[StrengthCheck, ...] = (
    StrengthCheck(
        "shoulder_abduction/holzbaur",
        "shoulder_abduction",
        60.0,
        _HOLZ_SHOULDER,
        "holzbaur2007_upper_limb",
        _iso("", "shoulder_abduction"),
    ),
    StrengthCheck(
        "shoulder_abduction/harbo",
        "shoulder_abduction",
        0.0,
        _HARBO,
        "harbo2012",
        _iso("", "shoulder_abduction", age_group="<30"),
        role="heldout",
    ),
    StrengthCheck(
        "shoulder_adduction/holzbaur",
        "shoulder_adduction",
        60.0,
        _HOLZ_SHOULDER,
        "holzbaur2007_upper_limb",
        _iso("", "shoulder_adduction"),
    ),
    StrengthCheck(
        "elbow_flexion/holzbaur",
        "elbow_flexion",
        90.0,
        _HOLZ_ELBOW,
        "holzbaur2007_upper_limb",
        _iso("", "elbow_flexion"),
    ),
    StrengthCheck(
        "elbow_flexion/harbo",
        "elbow_flexion",
        90.0,
        _HARBO,
        "harbo2012",
        _iso("", "elbow_flexion", age_group="<30"),
        role="heldout",
    ),
    StrengthCheck(
        "elbow_extension/holzbaur",
        "elbow_extension",
        90.0,
        _HOLZ_ELBOW,
        "holzbaur2007_upper_limb",
        _iso("", "elbow_extension"),
    ),
    StrengthCheck(
        "wrist_flexion/holzbaur",
        "wrist_flexion",
        0.0,
        _HOLZ_WRIST,
        "holzbaur2007_upper_limb",
        _iso("", "wrist_flexion"),
    ),
    StrengthCheck(
        "wrist_flexion/harbo",
        "wrist_flexion",
        0.0,
        _HARBO,
        "harbo2012",
        _iso("", "wrist_flexion", age_group="<30"),
        role="heldout",
    ),
    StrengthCheck(
        "wrist_extension/holzbaur",
        "wrist_extension",
        0.0,
        _HOLZ_WRIST,
        "holzbaur2007_upper_limb",
        _iso("", "wrist_extension"),
    ),
    StrengthCheck(
        "wrist_flexion/delp_peak40",
        "wrist_flexion",
        40.0,
        {**DELP_POSTURE, "pro_sup": -90.0},
        "delp1996_wrist",
        _iso("", "wrist_flexion", tested_angle_deg="40", status="transcribed"),
        role="heldout",
    ),
    StrengthCheck(
        "wrist_extension/delp_peak",
        "wrist_extension",
        0.0,
        {**DELP_POSTURE, "pro_sup": -90.0},
        "delp1996_wrist",
        _iso("", "wrist_extension", tested_angle_deg="", status="transcribed"),
        role="heldout",
        peak_over_deg=(-45.0, 45.0),
    ),
    StrengthCheck(
        "wrist_radial_deviation/delp",
        "wrist_radial_deviation",
        0.0,
        DELP_POSTURE,
        "delp1996_wrist",
        _iso("", "wrist_radial_deviation", tested_angle_deg="0"),
    ),
    StrengthCheck(
        "wrist_ulnar_deviation/delp",
        "wrist_ulnar_deviation",
        0.0,
        DELP_POSTURE,
        "delp1996_wrist",
        _iso("", "wrist_ulnar_deviation", tested_angle_deg="0"),
    ),
    StrengthCheck(
        "shoulder_flexion/aronis90",
        "shoulder_flexion",
        90.0,
        {"elbow_flexion": 0.0, "pro_sup": 0.0},
        "aronis2026_shoulder_flexion",
        _iso("", "shoulder_flexion", tested_angle_deg="90"),
    ),
)
"""Isometric checks (postures as the strength calibration poses them)."""

STRENGTH_GATES: dict[str, tuple[str, ...]] = {
    "shoulder_abduction": ("shoulder_abduction/holzbaur",),
    "elbow_flexion": ("elbow_flexion/holzbaur",),
    "wrist_flexion": ("wrist_flexion/holzbaur",),
    "wrist_extension": ("wrist_extension/holzbaur", "wrist_extension/delp_peak"),
}
"""Action -> the checks with a stated posture that decide it (two must agree).

Harbo 2012 gives no joint angles ("neutral joint positions"): the ``/harbo`` postures
are assumed, so those checks are reported and decide nothing.
"""


def strength_rows(folder: str) -> list[dict[str, str]]:
    """Rows of the staged table ``joint_strength/<folder>/<folder>_strength.csv``."""
    from myosuite.core.fullbody_v2.reference_data import (  # noqa: PLC0415
        biomech_refs_path,
    )

    path = Path(biomech_refs_path("joint_strength", folder, f"{folder}_strength.csv"))
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def strength_measurement(check: StrengthCheck) -> Measurement:
    """The check's row, scaled to the reference person by ``m h`` (as the calibration does).

    Delp 1996 prints no anthropometry: Holzbaur 2007's male means (81.6 kg,
    1.778 m) are used, as in the calibration.
    """
    rows = [
        r
        for r in strength_rows(check.folder)
        if all(r.get(k) == v for k, v in check.row_match.items())
        and r["statistic"] in ("mean", "median")
    ]
    if len(rows) != 1:
        raise LookupError(f"{check.key}: {len(rows)} rows match {check.row_match}")
    r = rows[0]
    m = float(r["mean_mass_kg"] or 81.6)
    h = float(r["mean_height_m"] or 1.778)
    k = REF_MASS * REF_HEIGHT / (m * h)
    sd = float(r["torque_sd_nm"]) if r["torque_sd_nm"] else float("nan")
    return Measurement(
        float(r["torque_nm"]) * k,
        sd * k,
        f"{check.folder} ({r['source_location'][:60]})",
        f"{r['sex']}, n={r['n']}, {r['age_group']}",
        r["status"],
    )


def isometric_moment(
    model: mujoco.MjModel,
    action: str,
    angle_deg: float,
    posture_deg: Mapping[str, float],
    *,
    velocity_deg_s: float = 0.0,
    side: str = "r",
    measure: str = "total",
) -> float:
    """Model maximal moment [N m] of a dynamometer test, about the measured segment rotation.

    Agonists at activation 1; ``total`` adds the muscles' and joints' passive
    forces, ``active`` subtracts the zero-activation moment. Shoulder actions
    divide the coordinate's generalised force by the humerothoracic rotation per
    unit coordinate (:func:`~myosuite.biomechanics.cmaes_calibration_refs.segment_transmission`).
    """
    t = cr.StrengthTarget(action, angle_deg, 0.0, dict(posture_deg), velocity_deg_s)
    s = cr.target_sample(t, side=side)
    bodies = cr.NORMATIVE_ACTIONS[action][3]
    ratio = 1.0
    if bodies is not None:
        prox, dist = bodies
        ratio = cr.segment_transmission(
            model, s, prox, dist if dist == "torso" else f"{dist}_{side}"
        )
    proto = cc.Protocol(
        samples=(dataclasses.replace(s, torque=None),),
        include_joint_passive=measure == "total",
        active_only=measure == "active",
    )
    g = cc.probe_protocol(model, proto)
    ones = np.ones(g.n_muscles)
    tau = float(g.directions[0] * cc.torque_numpy(g, ones, ones)[0])
    return tau / ratio


# --------------------------------------------------------- range of motion

ROM_REFS: dict[str, list[Measurement]] = {
    "wrist_ulnar_deviation": [
        Measurement(
            35.0,
            float("nan"),
            "Delp, Grierson & Buchanan 1996, J Biomech 29:1371, Methods",
            "10 men, full ulnar deviation 30-40 deg (mean 35) reached by every subject",
        ),
        Measurement(
            40.0,
            float("nan"),
            "Peleg et al. 2025, J Funct Morphol Kinesiol 10:377, Sec. 2.3",
            "40 adults (20 M), isokinetic range 5 deg radial to 40 deg ulnar used by all",
        ),
    ],
    "wrist_radial_deviation": [
        Measurement(
            29.0,
            float("nan"),
            "Delp 1996, Methods",
            "10 men, full radial 20-40 deg (mean 29)",
        ),
    ],
    "wrist_flexion": [
        Measurement(
            70.0,
            float("nan"),
            "Delp 1996, Fig. 2 (n = 10 at 70 deg, 7 at 90)",
            "10 men tested at 70 deg flexion",
        ),
    ],
    "wrist_extension": [
        Measurement(
            70.0,
            float("nan"),
            "Delp 1996, Fig. 2 (n = 10 at 70 deg, 8 at 90)",
            "10 men tested at 70 deg extension",
        ),
    ],
    "shoulder_flexion": [
        Measurement(
            160.0,
            float("nan"),
            "Aronis et al. 2026, J Funct Morphol Kinesiol 11:20",
            "14 men tested at 160 deg standing elevation",
        ),
    ],
}
"""Joint angles [deg] that measured subjects reached: lower bounds on the range of
motion (the model's limit must be at least this)."""

BOONE1979 = (
    "Boone & Azen 1979, J Bone Joint Surg Am 61:756 (universal goniometer, active), "
    "values as reproduced in secondary goniometry tables (original table not read)"
)
KIM2014 = (
    "Kim et al. 2014, Ann Plast Surg 73:215, abstract (universal goniometer, active)"
)

WRIST_ROM_NORMS: dict[str, list[Measurement]] = {
    "wrist_ulnar_deviation": [
        Measurement(36.0, 3.8, BOONE1979, "109 men, 18 months-54 yr", "unverified"),
        Measurement(34.0, 3.7, KIM2014, "52 healthy adults"),
    ],
    "wrist_radial_deviation": [
        Measurement(21.5, 4.0, BOONE1979, "109 men, 18 months-54 yr", "unverified"),
        Measurement(19.7, 3.0, KIM2014, "52 healthy adults"),
    ],
    "wrist_flexion": [
        Measurement(76.4, 6.3, BOONE1979, "109 men, 18 months-54 yr", "unverified"),
        Measurement(74.2, 5.1, KIM2014, "52 healthy adults"),
    ],
    "wrist_extension": [
        Measurement(74.9, 6.4, BOONE1979, "109 men, 18 months-54 yr", "unverified"),
        Measurement(71.1, 4.9, KIM2014, "52 healthy adults"),
    ],
}
"""Goniometric wrist range-of-motion norms [deg] (mean, SD). The two studies agree in
every direction, so the limits are gating: a model limit must lie within 2 SD of both.
Ryu et al. 1991 (J Hand Surg Am 16:409, abstract; 20 men, 20 women) found daily tasks
need up to 40 deg ulnar and 17 deg radial deviation."""


def joint_limit_deg(model: mujoco.MjModel, action: str, side: str = "r") -> float:
    """Model limit [deg] in the direction of an action (anatomical convention)."""
    stem, sign, direction, _ = cr.NORMATIVE_ACTIONS[action]
    lo, hi = np.degrees(model.jnt_range[model.joint(f"{stem}_{side}").id])
    if action == "shoulder_flexion":
        return float(hi)
    return float(hi if sign * direction > 0 else -lo)


def _mesh_points(model: mujoco.MjModel, data: mujoco.MjData, body: str) -> np.ndarray:
    b = model.body(body).id
    pts = []
    for g in range(model.ngeom):
        if (
            model.geom_bodyid[g] != b
            or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
        ):
            continue
        m = model.geom_dataid[g]
        v = model.mesh_vert[
            model.mesh_vertadr[m] : model.mesh_vertadr[m] + model.mesh_vertnum[m]
        ]
        pts.append(v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
    if not pts:
        raise LookupError(f"no mesh on {body}")
    return np.concatenate(pts)


def hand_radial_angle_deg(
    model: mujoco.MjModel, deviation_deg: float, side: str = "r"
) -> float:
    """Angle [deg] of the third metacarpal toward the radius at a wrist deviation.

    Elbow at 90 deg, forearm neutral, wrist flexion 0. The radial direction runs from
    the distal end of the ulna mesh to that of the radius mesh (3 % most distal
    vertices), normal to the elbow-wrist line; positive angles point the hand to the
    thumb side.
    """
    data = mujoco.MjData(model)
    q = model.qpos0.copy()
    for j, v in (
        ("elbow_flexion", 90.0),
        ("pro_sup", 0.0),
        ("flexion", 0.0),
        ("deviation", deviation_deg),
    ):
        q[model.jnt_qposadr[model.joint(f"{j}_{side}").id]] = math.radians(v)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    elbow = data.xanchor[model.joint(f"elbow_flexion_{side}").id]
    wrist = data.xanchor[model.joint(f"deviation_{side}").id]
    u = (wrist - elbow) / np.linalg.norm(wrist - elbow)

    def distal(body: str) -> np.ndarray:
        p = _mesh_points(model, data, f"{body}_{side}")
        s = (p - elbow) @ u
        return p[s >= np.quantile(s, 0.97)].mean(0)

    lateral = distal("radius") - distal("ulna")
    lateral -= (lateral @ u) * u
    lateral /= np.linalg.norm(lateral)
    mc = data.xpos[model.body(f"thirdmc_{side}").id] - wrist
    return float(math.degrees(math.atan2(mc @ lateral, mc @ u)))


# ------------------------------------------------------- segments and bones

DE_LEVA1996 = (
    "de Leva 1996, J Biomech 29:1223, Table 4, male (adjusted Zatsiorsky-Seluyanov "
    "gamma-scan data, 100 young men), as reproduced in Table 1 of PMC5298648"
)

DE_LEVA_MASS_PCT = {"upper_arm": 2.71, "forearm": 1.62, "hand": 0.61}
"""Segment mass [% body mass], de Leva 1996 male."""

DE_LEVA_COM_PCT = {"upper_arm": 57.72, "forearm": 45.74, "hand": 79.00}
"""Centre of mass [% of the joint-centre length from the proximal joint]:
shoulder to elbow joint centre, elbow to wrist joint centre, wrist joint centre to
the third metacarpale (MET3; the hand's 36.24 % of the wrist-to-fingertip length in
PMC5298648 Table 1 is the same point)."""

DE_LEVA_GYRATION_PCT = {
    "upper_arm": (28.5, 26.9, 15.8),
    "forearm": (27.6, 26.5, 12.1),
    "hand": (62.8, 51.3, 40.1),
}
"""Radii of gyration about the centre of mass [% of the same lengths]: sagittal
(about the flexion axis), transverse, longitudinal; de Leva 1996 Table 4, male."""

SEGMENT_GYRATION_TOLERANCE = 0.15
"""Relative allowance on a de Leva radius of gyration (as the leg inertia checks)."""

SEGMENT_MASS_TOLERANCE = 0.25
"""Relative allowance on a de Leva mass fraction: a norm of means without printed
SDs; individual segment fractions vary about 10-20 % between men (judgement)."""

SEGMENT_COM_TOLERANCE_PCT = 5.0
"""Allowance [% of segment length] on a de Leva centre-of-mass position (judgement)."""

BONE_LENGTH_CM: dict[str, list[Measurement]] = {
    "humerus": [
        Measurement(
            33.2,
            2.5,
            HOLZBAUR2007B.replace("Table 2", "Table 1"),
            "MRI, 10 adults, 171.5 cm mean",
        ),
        Measurement(
            32.0,
            1.4,
            MURRAY2000.replace("Table 2", "Table 1"),
            "10 cadaver arms (mean and SD of the table)",
        ),
    ],
    "radius": [
        Measurement(
            24.0,
            1.8,
            HOLZBAUR2007B.replace("Table 2", "Table 1"),
            "MRI, 10 adults, 171.5 cm mean",
        ),
        Measurement(
            23.9, 1.3, MURRAY2000.replace("Table 2", "Table 1"), "10 cadaver arms"
        ),
    ],
    "ulna": [
        Measurement(
            26.6,
            2.0,
            HOLZBAUR2007B.replace("Table 2", "Table 1"),
            "MRI, 10 adults, 171.5 cm mean",
        ),
        Measurement(
            25.7, 1.4, MURRAY2000.replace("Table 2", "Table 1"), "10 cadaver arms"
        ),
    ],
}
"""Bone length (most proximal to most distal point) [cm]. Holzbaur's subjects average
171.5 cm, the model 170 cm; the cadavers' statures are not given."""

BONE_BODIES = {"humerus": "humerus", "radius": "radius", "ulna": "ulna"}


def bone_length(model: mujoco.MjModel, bone: str, side: str = "r") -> float:
    """Extent [m] of the bone's mesh geoms along its longest principal axis."""
    b = model.body(f"{BONE_BODIES[bone]}_{side}").id
    pts = []
    for g in range(model.ngeom):
        if (
            model.geom_bodyid[g] != b
            or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
        ):
            continue
        mid = model.geom_dataid[g]
        v = model.mesh_vert[
            model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]
        ]
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, model.geom_quat[g])
        pts.append(v @ r.reshape(3, 3).T + model.geom_pos[g])
    if not pts:
        raise LookupError(f"no mesh on {bone}_{side}")
    p = np.concatenate(pts)
    p = p - p.mean(axis=0)
    axis = np.linalg.svd(p, full_matrices=False)[2][0]
    x = p @ axis
    return float(x.max() - x.min())


SEGMENT_BODIES = {
    "upper_arm": ("humerus",),
    "forearm": ("ulna", "radius"),
}
HAND_STEMS = (
    "lunate",
    "scaphoid",
    "pisiform",
    "triquetrum",
    "capitate",
    "trapezium",
    "trapezoid",
    "hamate",
    "firstmc",
    "secondmc",
    "thirdmc",
    "fourthmc",
    "fifthmc",
    "proximal_thumb",
    "distal_thumb",
    "2proxph",
    "midph2",
    "distph2",
    "3proxph",
    "midph3",
    "distph3",
    "4proxph",
    "midph4",
    "distph4",
    "5proxph",
    "midph5",
    "distph5",
)


def segment_inertia(model: mujoco.MjModel, side: str = "r") -> dict[str, dict]:
    """Mass fraction [%], length [m], centre-of-mass position [% from the proximal
    joint centre] and radii of gyration of the upper arm, forearm and hand at ``qpos0``.

    Joint centres: the ``shoulder_elv`` anchor (glenohumeral), the
    ``elbow_flexion`` anchor and the wrist ``flexion`` anchor; the hand's distal
    end is the third MCP (``3proxph`` origin). Massless phantom bodies are
    ignored. ``gyration_pct`` holds the radii about the centre of mass [% of the
    length]: about the flexion axis (``elbow_flexion``; wrist ``flexion`` for the
    hand) made normal to the segment, about the axis normal to it and the segment,
    and about the segment line.
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    total = float(model.body_mass[1:].sum())
    jc = {
        k: data.xanchor[model.joint(f"{j}_{side}").id].copy()
        for k, j in (
            ("shoulder", "shoulder_elv"),
            ("elbow", "elbow_flexion"),
            ("wrist", "flexion"),
        )
    }
    jc["mcp3"] = data.xpos[model.body(f"3proxph_{side}").id].copy()
    ends = {
        "upper_arm": ("shoulder", "elbow"),
        "forearm": ("elbow", "wrist"),
        "hand": ("wrist", "mcp3"),
    }
    flex = {
        seg: data.xaxis[model.joint(f"{j}_{side}").id].copy()
        for seg, j in (
            ("upper_arm", "elbow_flexion"),
            ("forearm", "elbow_flexion"),
            ("hand", "flexion"),
        )
    }
    stems = {**SEGMENT_BODIES, "hand": HAND_STEMS}
    out = {}
    for seg, (a, b) in ends.items():
        ids = [
            model.body(f"{s}_{side}").id
            for s in stems[seg]
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_{side}") >= 0
        ]
        m = float(model.body_mass[ids].sum())
        com = (model.body_mass[ids, None] * data.xipos[ids]).sum(0) / m
        inertia = np.zeros((3, 3))
        for i in ids:
            rot = data.ximat[i].reshape(3, 3)
            d = data.xipos[i] - com
            inertia += rot @ np.diag(model.body_inertia[i]) @ rot.T
            inertia += model.body_mass[i] * (d @ d * np.eye(3) - np.outer(d, d))
        axis = jc[b] - jc[a]
        length = float(np.linalg.norm(axis))
        u = axis / length
        f = flex[seg] - (flex[seg] @ u) * u
        f /= np.linalg.norm(f)
        out[seg] = {
            "mass_kg": m,
            "mass_pct": 100 * m / total,
            "length_m": length,
            "com_pct": float(100 * (com - jc[a]) @ axis / length**2),
            "gyration_pct": tuple(
                float(100 * np.sqrt(v @ inertia @ v / m) / length)
                for v in (f, np.cross(u, f), u)
            ),
        }
    return out


# ------------------------------------------------------ glenohumeral load

BERGMANN = {
    "flexion90_noweight": Measurement(
        73.0,
        float("nan"),
        "Bergmann et al. 2011, J Biomech 44:1543 (search-engine excerpt of the "
        "full text; not read)",
        "6 shoulder hemiarthroplasty patients, slow forward flexion of the "
        "straight arm to 90 deg, peak; range 55-87 %BW",
        "unverified",
    ),
    "flexion90_2kg": Measurement(
        122.0,
        float("nan"),
        "Bergmann et al. 2011 (as above)",
        "5 patients, 2 kg in the hand",
        "unverified",
    ),
    "abduction45_noweight": Measurement(
        51.0,
        float("nan"),
        "Bergmann et al. 2007, J Biomech 40:2139 (search-engine excerpt)",
        "1 patient, 45 deg abduction",
        "unverified",
    ),
    "abduction45_2kg": Measurement(
        88.0,
        float("nan"),
        "Bergmann et al. 2007 (as above)",
        "1 patient, 2 kg in the hand",
        "unverified",
    ),
    "lift2kg_head_height": Measurement(
        98.3,
        float("nan"),
        "Westerhoff et al. 2009, J Biomech 42:1840, abstract",
        "4 patients, lifting 2 kg to head height (range 93-103.6 %BW)",
        "transcribed",
    ),
}
"""Instrumented-implant glenohumeral contact force [% body weight]. Every value
is from the Bergmann group (one implant type, older patients after arthroplasty):
informational."""


def glenohumeral_load(
    model: mujoco.MjModel,
    posture_deg: Mapping[str, float],
    *,
    hand_load_kg: float = 0.0,
    side: str = "r",
) -> dict[str, float]:
    """Glenohumeral contact force [N, %BW] in a held posture, by static optimisation.

    *model* must have the ``joint_loads`` sensors and rigid-tendon muscles only.
    The pose (other joints at ``qpos0``, couplings projected) is held still;
    :class:`~myosuite.biomechanics.static_optimization.StaticOptimizer` (sum of
    squared activations, reserves) balances gravity plus *hand_load_kg* at the
    third metacarpal; the free root carries the body's weight. The contact force
    is the ``jrf_shoulder`` force sensor (scapula on the arm) at
    ``qacc = 0`` with the optimised activations, contacts off.
    """
    from myosuite.biomechanics.static_optimization import StaticOptimizer  # noqa: PLC0415
    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    m = model
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    q = m.qpos0.copy()
    for k, v in posture_deg.items():
        q[m.jnt_qposadr[m.joint(f"{k}_{side}").id]] = math.radians(v)
    project_joint_couplings(JointCouplings.from_model(m), q)
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    ext = np.zeros(m.nv)
    hand = m.body(f"thirdmc_{side}").id
    if hand_load_kg:
        jac = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jac, None, d.xpos[hand], hand)
        ext = jac.T @ (hand_load_kg * m.opt.gravity)
    so = StaticOptimizer(m)
    res = so.solve(q, np.zeros(m.nv), np.zeros(m.nv), external_qfrc=ext)
    d.qpos[:] = q
    d.qvel[:] = 0.0
    d.ctrl[:] = res.activation
    for a in np.flatnonzero(m.actuator_actadr >= 0):
        d.act[m.actuator_actadr[a]] = res.activation[a]
    if hand_load_kg:
        d.xfrc_applied[hand, :3] = hand_load_kg * m.opt.gravity
    mujoco.mj_forward(m, d)
    # held still: zero accelerations; joint-coupling forces are joint-space and
    # do not enter the subtree wrench, so cfrc_int is gravity, hand load and the
    # spatial-tendon (muscle, ligament) forces
    d.qacc[:] = 0.0
    d.efc_force[:] = 0.0
    mujoco.mj_rnePostConstraint(m, d)
    mujoco.mj_sensorAcc(m, d)
    sid = m.sensor(f"jrf_shoulder_{side}_force").id
    adr = m.sensor_adr[sid]
    f = d.sensordata[adr : adr + 3].copy()
    weight = float(m.body_mass.sum() * -m.opt.gravity[2])
    arm = [m.actuator(n).id for n in VOLUME_GROUPS_FLAT]
    return {
        "force_n": float(np.linalg.norm(f)),
        "force_pct_bw": float(100 * np.linalg.norm(f) / weight),
        "force_vec_n": f.tolist(),
        "status": str(res.status),
        "reserve_max_nm": float(np.abs(res.reserve[6:]).max()),
        "max_arm_activation": float(res.activation[arm].max()),
        "top_activations": {
            m.actuator(int(i)).name: float(res.activation[i])
            for i in sorted(arm, key=lambda i: -res.activation[i])[:8]
        },
    }


VOLUME_GROUPS_FLAT = tuple(m for ms in VOLUME_GROUPS.values() for m in ms)
"""Every right-arm muscle of the model without fingers."""


# ------------------------------------------------ glenohumeral moment arms

HIK2019 = (
    "Hik & Ackland 2019, J Anat 234:1, doi:10.1111/joa.12903 (PMC6284439), Table 2 "
    "and Results: mean of the peak moment arms of the experimental studies, +/- SE"
)
"""Systematic review of 20 experimental studies (14 cadaver tendon-excursion or
geometric, 6 in vivo imaging); the cadaver studies fix the scapula and move the
humerus, so they report glenohumeral moment arms."""


@dataclasses.dataclass(frozen=True)
class PeakArm:
    """A pooled peak moment arm of one muscle in one plane of glenohumeral motion.

    Attributes:
        plane: ``coronal``, ``scaption`` (30 deg anterior to coronal), ``flexion``
            or ``rotation`` (axial rotation at about 0 deg elevation).
        muscles: Model muscles whose moment arms are averaged (sub-regions pooled,
            as the review pools them).
        direction: Primary action of the peak: ``+1`` elevating (abduction, flexion)
            or external rotation, ``-1`` depressing or internal rotation.
        ref: Mean of the studies' peaks [mm]; its ``sd`` is the between-study SD,
            ``SE sqrt(n)``.
        n: Number of studies pooled.
    """

    plane: str
    muscles: tuple[str, ...]
    direction: int
    ref: Measurement
    n: int


def _hik(mean: float, se: float, n: int, counted: bool = False) -> Measurement:
    how = "n counted in the review's figure" if counted else "n stated in the text"
    return Measurement(
        mean,
        se * math.sqrt(n),
        HIK2019,
        f"{n} studies ({how}); SD = SE sqrt(n) between studies",
    )


def _peak(
    plane: str,
    muscles: tuple[str, ...],
    direction: int,
    mean: float,
    se: float,
    n: int,
    counted: bool = False,
) -> PeakArm:
    return PeakArm(plane, muscles, direction, _hik(mean, se, n, counted), n)


GH_PEAK_ARMS: dict[str, PeakArm] = {
    "coronal/DELT1": _peak("coronal", ("DELT1",), 1, 36.2, 8.0, 4),
    "coronal/DELT2": _peak("coronal", ("DELT2",), 1, 26.8, 1.7, 3),
    "coronal/SUPSP": _peak("coronal", ("SUPSP",), 1, 28.2, 1.6, 3),
    "coronal/SUBSC": _peak("coronal", ("SUBSC",), -1, 8.1, 2.3, 4),
    "coronal/TMIN": _peak("coronal", ("TMIN",), 1, 6.4, 2.6, 4),
    "coronal/LAT": _peak("coronal", ("LAT1", "LAT2", "LAT3"), -1, 37.3, 1.7, 2),
    "coronal/TMAJ": _peak("coronal", ("TMAJ",), -1, 47.6, 1.5, 2, counted=True),
    "scaption/DELT1": _peak("scaption", ("DELT1",), 1, 33.9, 5.0, 5),
    "scaption/DELT2": _peak("scaption", ("DELT2",), 1, 33.4, 1.5, 6),
    "scaption/DELT3": _peak("scaption", ("DELT3",), -1, 16.9, 4.8, 6),
    "scaption/SUPSP": _peak("scaption", ("SUPSP",), 1, 26.4, 1.3, 10),
    "flexion/DELT1": _peak("flexion", ("DELT1",), 1, 35.5, 3.3, 3, counted=True),
    "flexion/DELT3": _peak("flexion", ("DELT3",), -1, 36.4, 10.5, 3),
    "flexion/TMAJ": _peak("flexion", ("TMAJ",), -1, 51.7, 2.7, 2, counted=True),
    "rotation/INFSP": _peak("rotation", ("INFSP",), 1, 24.5, 0.9, 3),
    "rotation/SUBSC": _peak("rotation", ("SUBSC",), -1, 20.6, 2.8, 3),
}
"""Peak glenohumeral moment arms [mm] pooled over independent studies (gating:
each pools at least two). Peaks are magnitudes in the muscle's primary
direction; the model's are taken over :data:`GH_ELEVATION_SPAN_DEG` (elevation)
or :data:`GH_ROTATION_SPAN_DEG` (rotation)."""

GH_PLANE_DEG = {"coronal": 0.0, "scaption": 30.0, "flexion": 90.0}
"""``elv_angle`` of each plane of glenohumeral elevation (Hik 2019's definitions)."""

GH_ELEVATION_SPAN_DEG = (15.0, 120.0)
"""Glenohumeral elevations [deg] the cadaver studies span (Hik 2019, Figs 2-6)."""

GH_ROTATION_SPAN_DEG = (-60.0, 60.0)
"""Axial rotations [deg] at the arm's side the rotation studies span (Fig. 8)."""

ACKLAND_KUECHLE_ANGLES_DEG = (15.0, 30.0, 45.0, 60.0, 75.0, 90.0)

ACKLAND_KUECHLE_CORONAL_MM: dict[str, dict[str, tuple[float, ...]]] = {
    "DELT1": {
        "ackland": (5, 10, 15, 20, 25, 27),
        "kuechle": (5, 10.5, 16, 21, 24.5, 26),
    },
    "DELT2": {
        "ackland": (15, 21, 25, 27.5, 30, 30),
        "kuechle": (19.5, 21, 24, 26, 27, 24),
    },
    "DELT3": {"ackland": (-10, -5, -3, -1, 0, 0), "kuechle": (7, 8, 11, 15, 21, 28)},
    "SUPSP": {
        "ackland": (23, 20, 19, 17, 15, 13),
        "kuechle": (26, 19.5, 16, 14, 11, 4),
    },
    "SUBSC": {
        "ackland": (1, -2, -5, -8, -11.5, -13.5),
        "kuechle": (1, -2.5, -5, -8, -9.5, -9),
    },
    "TMAJ": {
        "ackland": (-16, -26, -34, -40, -45, -46),
        "kuechle": (-43, -48, -49, -48, -46, -44),
    },
}
"""Coronal-plane abduction moment arms [mm] at :data:`ACKLAND_KUECHLE_ANGLES_DEG`
of glenohumeral abduction from Ackland et al. 2008 (8 cadaver shoulders) and
Kuechle et al. 1997 (12 cadaver shoulders), both tendon excursion with the scapula
fixed, digitised from Hik & Ackland 2019 Fig. 2 (means only, no spread:
informational)."""


def glenohumeral_moment_arms(
    model: mujoco.MjModel,
    muscles: Sequence[str],
    plane: str,
    angles_deg: Sequence[float],
    *,
    side: str = "r",
) -> np.ndarray:
    """``(angles, muscles)`` glenohumeral moment arms [mm], scapula held at rest.

    Reproduces the cadaver protocol: clavicle and scapula stay where the shoulder
    rhythm puts them with the arm at the side (couplings projected at
    ``shoulder_elv = 0`` and the ``elv_angle`` of *plane*), and the humerus alone
    is moved by its coordinate (``shoulder_elv`` in the elevation planes,
    ``shoulder_rot`` at the side for ``rotation``). ``r = -dL/dq`` with every other
    joint held, so it is the arm about that coordinate's glenohumeral axis.
    Elevation arms are positive when elevating, rotation arms when rotating
    externally (``shoulder_rot`` is internal-positive).

    Args:
        model: Compiled model.
        muscles: Right-arm muscle stems (``_l`` is appended for the left side).
        plane: Key of :data:`GH_PLANE_DEG`, or ``rotation``.
        angles_deg: Elevation, or axial rotation, angles [deg].
        side: ``r`` or ``l``.

    Returns:
        Moment arms [mm].
    """
    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    suffix = "" if side == "r" else "_l"
    elv = model.joint(f"shoulder_elv_{side}")
    rot = model.joint(f"shoulder_rot_{side}")
    moving, sign = (rot, -1.0) if plane == "rotation" else (elv, 1.0)
    q0 = model.qpos0.copy()
    if plane != "rotation":
        q0[model.joint(f"elv_angle_{side}").qposadr[0]] = math.radians(
            GH_PLANE_DEG[plane]
        )
    q0[elv.qposadr[0]] = 0.0
    project_joint_couplings(JointCouplings.from_model(model), q0)
    ids = [model.actuator(f"{m}{suffix}").id for m in muscles]
    data = mujoco.MjData(model)
    moment = np.zeros((model.nu, model.nv))
    out = np.zeros((len(angles_deg), len(ids)))
    for k, a in enumerate(angles_deg):
        data.qpos[:] = q0
        data.qpos[moving.qposadr[0]] = math.radians(a)
        mujoco.mj_fwdPosition(model, data)
        mujoco.mju_sparse2dense(
            moment,
            data.actuator_moment,
            data.moment_rownnz,
            data.moment_rowadr,
            data.moment_colind,
        )
        out[k] = -sign * 1e3 * moment[ids, moving.dofadr[0]]
    return out


def glenohumeral_peak(model: mujoco.MjModel, key: str, *, side: str = "r") -> float:
    """Model peak [mm] of the :data:`GH_PEAK_ARMS` entry *key*, in its primary direction.

    Sub-regions are averaged at each angle; the result is the largest
    ``direction * arm`` over the span (negative if the muscle never acts in its
    primary direction there).
    """
    ref = GH_PEAK_ARMS[key]
    span = GH_ROTATION_SPAN_DEG if ref.plane == "rotation" else GH_ELEVATION_SPAN_DEG
    angles = np.arange(span[0], span[1] + 1e-9, 5.0)
    arms = glenohumeral_moment_arms(model, ref.muscles, ref.plane, angles, side=side)
    return float((ref.direction * arms.mean(axis=1)).max())


# ------------------------------------------------ shoulder fibre lengths

VILA_DIEGUEZ2026 = (
    "Vila-Dieguez et al. 2026, Ann Anat 269:153367, doi:10.1016/j.aanat.2026.153367 "
    "(author manuscript PMC13814345), Table 1: fibre bundles normalised to 2.7 um "
    "sarcomeres (laser diffraction), arm fixed at 0 deg abduction, flexion and rotation"
)
ZHANG2024 = (
    "Zhang, Herbert, Bilston & Bolsterlee 2024, J Anat 245:258, doi:10.1111/joa.14050 "
    "(PMC11259750, CC BY 4.0), Table 2: diffusion-tensor MRI tractography, arm at the "
    "side, measured fascicle length (not normalised to a sarcomere length)"
)


@dataclasses.dataclass(frozen=True)
class FibreLength:
    """A published mean fibre (fascicle) length of one muscle.

    Attributes:
        mean_mm: Sample mean [mm].
        sd_mm: Between-subject SD [mm] (``SE sqrt(n)`` where the source prints SE).
        n: Sample size.
        source: Citation and method.
        sample: Who, how many, in vivo or cadaver.
        normalised: Normalised to an optimal sarcomere length (an optimal fibre
            length); ``False`` for a fascicle length at the scanned posture.
    """

    mean_mm: float
    sd_mm: float
    n: int
    source: str
    sample: str
    normalised: bool

    def mean_band(self, k: float = 2.0) -> tuple[float, float]:
        """``mean -/+ k SE``: where the population mean lies (the model is a mean person)."""
        s = k * self.sd_mm / math.sqrt(self.n)
        return self.mean_mm - s, self.mean_mm + s


def _vila(mean: float, se: float) -> FibreLength:
    return FibreLength(
        mean,
        se * math.sqrt(12),
        12,
        VILA_DIEGUEZ2026,
        "12 formalin-fixed donors, 50 +/- 6 yr, 7 M / 5 F; SD = SE sqrt(12)",
        True,
    )


def _zhang(mean: float, sd: float, n: int = 20) -> FibreLength:
    return FibreLength(
        mean,
        sd,
        n,
        ZHANG2024,
        f"{n} adults in vivo (of 20: 11 M / 9 F, 28 +/- 6 yr, 64 +/- 11 kg)",
        False,
    )


SHOULDER_FIBRE_REFS: dict[str, tuple[FibreLength, ...]] = {
    "SUBSC": (_vila(63.64, 3.67), _zhang(61.8, 8.7)),
    "SUPSP": (_vila(56.46, 2.78), _zhang(59.8, 7.2)),
    "INFSP": (_vila(75.98, 4.06), _zhang(69.7, 11.7, 16)),
    "TMIN": (_vila(72.45, 4.03), _zhang(41.9, 5.2, 16)),
    "TMAJ": (_vila(107.36, 8.26),),
    "DELT1": (_vila(121.42, 4.55),),
    "DELT2": (_vila(101.97, 8.29),),
    "DELT3": (_vila(113.91, 6.85),),
    "PECM1": (_vila(138.07, 8.27),),
}
"""Measured shoulder fibre lengths per model muscle (right arm, no suffix). Vila-Dieguez's
pectoralis major sternocostal part (162.96 +/- 7.83 mm SE) spans the model's PECM2 and
PECM3 and is not listed per head; latissimus dorsi and coracobrachialis were not
measured there."""


def fibre_means_agree(refs: Sequence[FibreLength], k: float = 2.0) -> bool:
    """At least two measurements whose ``mean +/- k SE`` intervals all overlap."""
    if len(refs) < 2:
        return False
    lo = max(r.mean_band(k)[0] for r in refs)
    hi = min(r.mean_band(k)[1] for r in refs)
    return lo <= hi


def gating_shoulder_fibres() -> tuple[str, ...]:
    """Muscles of :data:`SHOULDER_FIBRE_REFS` whose measured means agree (gating)."""
    return tuple(
        m for m, refs in SHOULDER_FIBRE_REFS.items() if fibre_means_agree(refs)
    )
