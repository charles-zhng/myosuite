# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""In-vivo trunk muscle cross-sections of young adult men, converted to the model.

Two MRI studies of young adults, per side, men only:

* Marras et al. 2001, Table 3: the largest fibre-angle-corrected anatomical
  cross-section over the scans through the vertebral bodies T8-S1 (their "PCSA").
  The fibre-angle correction removes the obliquity of the scan plane; the result is
  still an anatomical cross-section at one level, so it equals the PCSA only for a
  muscle whose fibres run its whole length (the rectus abdominis), and underestimates
  it for muscles of many short, staggered fascicles (the erector spinae).
* Riem et al. 2026, Table 3: whole-muscle MRI volume. PCSA = volume / optimal fibre
  length, here the cadaver optimal fibre lengths already used by the model
  (:data:`~myosuite.biomechanics.trunk_neck_refs.FIBRE_CM`).

Both are carried to the model's reference person (84.3 kg, 1.70 m,
:data:`~myosuite.core.fullbody_v2.muscle_pcsa.REFERENCE_MASS_KG`) as the leg and arm
cross-sections are: a volume by height x mass, a cross-section by mass. Both include
intramuscular fat (Riem: 9-14 % in these muscles), as the leg volumes do.

A group is ``"gating"`` when the two studies' estimates agree, i.e. their means
differ by less than the smaller of the two SDs (:func:`agree`); otherwise each
estimate is ``"informational"``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from myosuite.biomechanics.trunk_neck_refs import (
    BROWN2011,
    DELP2001,
    FIBRE_CM,
    REGEV2011,
    WARD2009,
    Reference,
)

REFERENCE_MASS_KG = 84.3
REFERENCE_HEIGHT_M = 1.70

MARRAS2001 = (
    "Marras, Jorgensen, Granata & Wiand 2001, Clin Biomech 16:38, Table 3 (largest "
    "fibre-angle-corrected cross-section T8-S1)"
)
MARRAS2001_SAMPLE = "10 men, 26.4 yr, 175.9 cm, 79.8 kg, supine MRI"
MARRAS2001_MASS_KG = 79.8
"""Mean mass of Marras' men (Table 1)."""

MARRAS2001_MALE_CM2: Mapping[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "rectus_abdominis": ((9.05, 2.3), (9.04, 2.3)),
    "external_oblique": ((10.60, 2.0), (10.59, 2.2)),
    "internal_oblique": ((10.26, 2.2), (10.54, 2.4)),
    "erector_spinae": ((25.95, 4.1), (26.00, 4.2)),
    "quadratus_lumborum": ((5.26, 1.6), (5.42, 1.9)),
    "psoas": ((19.49, 3.6), (19.76, 2.8)),
}
"""Men's mean (SD) of each side, ``(right, left)`` [cm2] (Table 3)."""

RIEM2026 = "Riem et al. 2026, J Appl Physiol 140:1, Table 3 (MRI volume)"
RIEM2026_SAMPLE = "49 men, 32 +/- 10 yr, 1.80 m, 76.8 kg, Dixon MRI"
RIEM2026_MASS_KG = 76.80
RIEM2026_HEIGHT_M = 1.80
"""Mean mass and stature of Riem's men (Table 1)."""

RIEM2026_MALE_ML: Mapping[str, tuple[float, float]] = {
    "rectus_abdominis": (278.53, 68.74),
    "external_oblique": (202.79, 34.12),
    "erector_spinae": (552.13, 95.12),
    "multifidus": (222.84, 32.90),
    "quadratus_lumborum": (66.97, 11.26),
    "psoas": (302.45, 52.07),
}
"""Men's mean (SD) volume of one muscle [mL] (Table 3; per side: the psoas and leg
volumes match the per-side volumes of other MRI studies). No internal oblique."""


def _mean_cm(refs: tuple[Reference, ...]) -> float:
    return float(np.mean([r.mean for r in refs]))


FIBRE_FOR_VOLUME: Mapping[str, tuple[float, str]] = {
    "rectus_abdominis": (
        _mean_cm(FIBRE_CM["rectus_abdominis"]),
        f"{DELP2001} 28.3 and {BROWN2011} 26.7 cm, mean",
    ),
    "external_oblique": (FIBRE_CM["external_oblique"][0].mean, f"{BROWN2011}"),
    "erector_spinae": (
        float(
            np.mean([FIBRE_CM["iliocostalis"][0].mean, FIBRE_CM["longissimus"][0].mean])
        ),
        f"{DELP2001}: iliocostalis 14.2 and longissimus 11.7 cm, mean",
    ),
    "multifidus": (FIBRE_CM["multifidus"][0].mean, f"{WARD2009}"),
    "psoas": (FIBRE_CM["psoas"][0].mean, f"{REGEV2011}"),
}
"""Cadaver optimal fibre length [cm] each volume is divided by, and its source. The
quadratus lumborum has none read, so its volume gives no cross-section here."""


def marras_cm2(group: str) -> Reference:
    """Marras 2001's cross-section of *group* at the reference person's mass."""
    (mr, sr), (ml, sl) = MARRAS2001_MALE_CM2[group]
    k = REFERENCE_MASS_KG / MARRAS2001_MASS_KG
    return Reference(
        MARRAS2001,
        MARRAS2001_SAMPLE,
        k * 0.5 * (mr + ml),
        k * 0.5 * (sr + sl),
        "cm2",
        note=f"mean of sides {mr} / {ml} cm2 x mass ratio {k:.4f}",
    )


def riem_cm2(group: str) -> Reference:
    """Riem 2026's volume of *group* over its cadaver fibre length, at the reference
    person's height x mass."""
    v, sd = RIEM2026_MALE_ML[group]
    lf, src = FIBRE_FOR_VOLUME[group]
    k = (REFERENCE_MASS_KG * REFERENCE_HEIGHT_M) / (
        RIEM2026_MASS_KG * RIEM2026_HEIGHT_M
    )
    return Reference(
        RIEM2026,
        RIEM2026_SAMPLE,
        k * v / lf,
        k * sd / lf,
        "cm2",
        note=f"{v} mL x {k:.4f} / {lf:.2f} cm ({src})",
    )


def agree(a: Reference, b: Reference) -> bool:
    """Whether two estimates' means differ by less than the smaller SD."""
    return abs(a.mean - b.mean) < min(a.sd, b.sd)


def _graded() -> dict[str, tuple[Reference, ...]]:
    out = {}
    for g in (
        *MARRAS2001_MALE_CM2,
        *(k for k in RIEM2026_MALE_ML if k not in MARRAS2001_MALE_CM2),
    ):
        refs = []
        if g in MARRAS2001_MALE_CM2:
            refs.append(marras_cm2(g))
        if g in FIBRE_FOR_VOLUME:
            refs.append(riem_cm2(g))
        grade = "gating" if len(refs) == 2 and agree(*refs) else "informational"
        out[g] = tuple(
            Reference(r.source, r.sample, r.mean, r.sd, r.unit, grade, r.note)
            for r in refs
        )
    return out


INVIVO_PCSA_CM2: Mapping[str, tuple[Reference, ...]] = _graded()
"""In-vivo cross-section estimates of each trunk group at the reference person [cm2],
graded (:func:`agree`)."""

NOT_ADOPTED: Mapping[str, str] = {
    "psoas": (
        "the measured psoas is shared between the lumbar fascicles (Ps_*) and the "
        "hip-crossing leg psoas, which already carries Handsfield 2014's volume, so no "
        "model cross-section corresponds to it"
    ),
}
"""Groups whose in-vivo estimate has no model counterpart to set, with the reason."""


def gating_groups() -> tuple[str, ...]:
    """Trunk groups whose two in-vivo estimates agree and that the model can take."""
    return tuple(
        g
        for g, refs in INVIVO_PCSA_CM2.items()
        if refs and all(r.grade == "gating" for r in refs) and g not in NOT_ADOPTED
    )


def invivo_pcsa_cm2(group: str) -> float:
    """Mean of the gating in-vivo estimates of *group* [cm2].

    Raises:
        ValueError: If *group* is not gating.
    """
    if group not in gating_groups():
        raise ValueError(f"{group} has no gating in-vivo cross-section")
    return _mean_cm(INVIVO_PCSA_CM2[group])


__all__ = [
    "FIBRE_FOR_VOLUME",
    "INVIVO_PCSA_CM2",
    "MARRAS2001",
    "MARRAS2001_MALE_CM2",
    "NOT_ADOPTED",
    "RIEM2026",
    "RIEM2026_MALE_ML",
    "agree",
    "gating_groups",
    "invivo_pcsa_cm2",
    "marras_cm2",
    "riem_cm2",
]
