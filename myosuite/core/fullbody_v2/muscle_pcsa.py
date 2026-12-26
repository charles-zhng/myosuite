# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured physiological cross-sections (PCSA) of the full-body model's muscles.

A strength variant with a ``specific_tension`` record
(:mod:`~myosuite.core.fullbody_v2.strength_variants`) sets every muscle's peak
force to ``sigma[region] x PCSA``; :func:`measured_pcsa` gives the PCSA of each
actuator by name, so any combination of builder options works. Values are for the
model's reference person (84.3 kg, 1.70 m; ``subject_bodies.REFERENCE_MASS_KG``).

* Legs: mean MRI volume of 24 young adults (Handsfield et al. 2014, J Biomech
  47:631, supplement Table 1) over the cadaver optimal fibre length of Ward et al.
  2009 (as listed by Arnold et al. 2010, Table 1:
  :data:`~myosuite.biomechanics.calibration_audit.WARD2009_FIBRE_CM`). The deep hip
  rotators take their pass's own volume and fibre length (Handsfield, Parvaresh et
  al. 2019); the plantar foot muscles their pass's MRI cross-sections (Kusagawa et
  al. 2023).
* Arms: mean MRI volume of 10 young adults (Holzbaur et al. 2007, J Biomech
  40:742, Table 2:
  :data:`~myosuite.biomechanics.upper_limb_refs.HOLZBAUR2007B_VOLUME_CM3`) over the
  optimal fibre length of the source arm model as built (Holzbaur 2005 /
  MoBL-ARMS, from cadaver fibre lengths), so that ``F0 L0`` is ``sigma x volume``
  as on the leg. Holzbaur's own PCSA (their fibre-length estimates) is in
  :data:`~myosuite.biomechanics.upper_limb_refs.HOLZBAUR2007B_PCSA_CM2`.
* Trunk: mean of the published cadaver and CT cross-sections of each group
  (:data:`~myosuite.biomechanics.trunk_neck_refs.PCSA_CM2`), unscaled (the samples'
  body sizes are not reported in the repository's transcriptions).

Size: a sample's mean volume is carried to the reference person by height x mass
(the form of Handsfield's regressions) and divided by the model's fibre length at
1.70 m. Fibre lengths follow bone length (``myo_sim`` scaling), so PCSA follows body
mass, the rule subject bodies apply to peak force (``strength_scale``).

A measured muscle the model splits into heads (``glmax1-3``, the four adductor
magnus heads, the deltoid ...) is shared in proportion to the heads' peak forces
as built, which keeps the source model's within-muscle split. Gluteus minimus,
tensor fasciae latae and piriformis have a measured volume but no fibre length
read here; they take the source model's (Rajagopal 2016) optimal fibre length
(:data:`SOURCE_FIBRE_CM`) and are listed in :data:`FLAGGED`. Actuators with no
entry (neck, fingers) keep their force.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

REFERENCE_MASS_KG = 84.3
"""Body mass of the reference person the values are for [kg]."""

REFERENCE_HEIGHT_M = 1.70
"""Stature of the reference person [m]."""

HANDSFIELD2014 = (
    "Handsfield, Meyer, Hart, Abel & Blemker 2014, J Biomech 47:631, supplement "
    "Table 1 (MRI, 24 young adults; mean volume)"
)

HANDSFIELD2014_MASS_HEIGHT = 123.8
"""Mean height x mass of Handsfield's sample [kg m], inferred from the supplement:
the mean volume minus the intercept over the slope of each volume-on-height-x-mass
regression (Table 3) gives 123.8 kg m for every large muscle (the paper itself was
not read; the mass regressions give 71.7 kg, so about 1.73 m)."""

HANDSFIELD2014_VOLUME_CM3: Mapping[str, float] = {
    "gluteus maximus": 849.0,
    "adductor magnus": 559.8,
    "gluteus medius": 323.2,
    "psoas": 274.8,
    "iliacus": 176.8,
    "sartorius": 163.7,
    "adductor longus": 162.1,
    "gluteus minimus": 104.5,
    "adductor brevis": 104.0,
    "gracilis": 104.0,
    "tensor fasciae latae": 64.9,
    "piriformis": 42.7,
    "vastus lateralis": 830.9,
    "vastus medialis": 432.6,
    "vastus intermedius": 270.5,
    "rectus femoris": 269.0,
    "semimembranosus": 245.4,
    "biceps femoris long head": 206.5,
    "semitendinosus": 186.0,
    "biceps femoris short head": 100.1,
    "soleus": 438.2,
    "medial gastrocnemius": 257.4,
    "lateral gastrocnemius": 150.0,
    "tibialis anterior": 135.2,
    "peroneals": 130.8,
    "tibialis posterior": 104.8,
    "extensors (EDL/EHL)": 102.3,
    "flexor hallucis longus": 78.8,
    "flexor digitorum longus": 30.0,
}
"""Handsfield 2014 mean volume of one leg [cm3] (supplement Table 1)."""

LEG_HEADS: Mapping[str, tuple[str, ...]] = {
    "gluteus maximus": ("glmax1", "glmax2", "glmax3"),
    "adductor magnus": ("addmagDist", "addmagIsch", "addmagMid", "addmagProx"),
    "gluteus medius": ("glmed1", "glmed2", "glmed3"),
    "psoas": ("psoas",),
    "iliacus": ("iliacus",),
    "sartorius": ("sart",),
    "adductor longus": ("addlong",),
    "gluteus minimus": ("glmin1", "glmin2", "glmin3"),
    "adductor brevis": ("addbrev",),
    "gracilis": ("grac",),
    "tensor fasciae latae": ("tfl",),
    "piriformis": ("piri",),
    "vastus lateralis": ("vaslat",),
    "vastus medialis": ("vasmed",),
    "vastus intermedius": ("vasint",),
    "rectus femoris": ("recfem",),
    "semimembranosus": ("semimem",),
    "biceps femoris long head": ("bflh",),
    "semitendinosus": ("semiten",),
    "biceps femoris short head": ("bfsh",),
    "soleus": ("soleus",),
    "medial gastrocnemius": ("gasmed",),
    "lateral gastrocnemius": ("gaslat",),
    "tibialis anterior": ("tibant",),
    "peroneals": ("perbrev", "perlong"),
    "tibialis posterior": ("tibpost",),
    "extensors (EDL/EHL)": ("edl", "ehl"),
    "flexor hallucis longus": ("fhl",),
    "flexor digitorum longus": ("fdl",),
}
"""Handsfield muscle -> model muscles (no side suffix)."""

SOURCE_FIBRE_CM: Mapping[str, float] = {
    "glmin1": 6.8,
    "glmin2": 5.6,
    "glmin3": 3.8,
    "tfl": 9.5,
    "piri": 2.6,
}
"""Optimal fibre length [cm] of the source leg model (Rajagopal et al. 2016) for the
measured muscles Ward 2009 did not dissect."""

FLAGGED: Mapping[str, str] = {
    "glmin1": "volume measured; fibre length from the source model",
    "glmin2": "volume measured; fibre length from the source model",
    "glmin3": "volume measured; fibre length from the source model",
    "tfl": "volume measured; fibre length from the source model",
    "piri": "volume measured; fibre length from the source model",
}
"""Muscles whose cross-section is only partly measured."""

ARM_HEADS: Mapping[str, tuple[str, ...]] = {
    "LAT": ("LAT1", "LAT2", "LAT3"),
    "PEC": ("PECM1", "PECM2", "PECM3"),
    "DELT": ("DELT1", "DELT2", "DELT3"),
    "SUPRA": ("SUPSP",),
    "INFRA": ("INFSP",),
    "TMIN": ("TMIN",),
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
    "ECRB": ("ECRB",),
    "ECRL": ("ECRL",),
    "ECU": ("ECU",),
    "FCR": ("FCR",),
    "FCU": ("FCU",),
    "PL": ("PL",),
}
"""Holzbaur 2007b muscle -> model muscles (no side suffix)."""

TRUNK_PATTERNS: Mapping[str, str] = {
    "rectus_abdominis": r"^rect_abd$",
    "external_oblique": r"^EO\d$",
    "internal_oblique": r"^IO\d$",
    "erector_spinae": r"^(IL_|LTp)",
    "multifidus": r"^MF_",
    "quadratus_lumborum": r"^QL_",
    "psoas": r"^Ps_",
}
"""Trunk group of :data:`~myosuite.biomechanics.trunk_neck_refs.PCSA_CM2` -> model
muscles (no side suffix). ``Ps_*`` are the lumbar fascicles of psoas major; the
hip-crossing leg muscle ``psoas`` carries the leg's psoas volume."""

_SIDE = re.compile(r"_(r|l)$")


@dataclass(frozen=True)
class MuscleGroup:
    """One measured muscle and the model muscles that share its cross-section.

    Attributes:
        region: ``"leg"``, ``"arm"`` or ``"trunk"``.
        name: Measured muscle.
        heads: Model muscles (no side suffix), or a regex for trunk groups.
        source: Citation and sample.
        pcsa_cm2: Cross-section of the reference person [cm2], shared among the
            heads by peak force; ``None`` when given as a volume.
        volume_cm3: Volume of the reference person [cm3], shared among the heads
            by peak force x fibre length; a head's PCSA is its volume over its
            fibre length.
        fibre_cm: Optimal fibre length of each head [cm]; ``None`` with a volume:
            the model's own optimal fibre length.
    """

    region: str
    name: str
    heads: tuple[str, ...] | str
    source: str
    pcsa_cm2: float | None = None
    volume_cm3: float | None = None
    fibre_cm: Mapping[str, float] | None = None


def _leg_groups() -> list[MuscleGroup]:
    from myosuite.biomechanics.calibration_audit import (  # noqa: PLC0415
        WARD2009_FIBRE_CM,
    )
    from myosuite.core.fullbody_v2 import deep_hip_rotators as dhr  # noqa: PLC0415
    from myosuite.core.fullbody_v2.foot_intrinsics import (  # noqa: PLC0415
        ARCHITECTURE as FOOT,
    )

    k = REFERENCE_MASS_KG * REFERENCE_HEIGHT_M / HANDSFIELD2014_MASS_HEIGHT
    out = []
    for name, heads in LEG_HEADS.items():
        fibre = {
            h: WARD2009_FIBRE_CM[h] if h in WARD2009_FIBRE_CM else SOURCE_FIBRE_CM[h]
            for h in heads
        }
        lf = "source-model" if set(heads) & set(SOURCE_FIBRE_CM) else "Ward 2009"
        out.append(
            MuscleGroup(
                "leg",
                name,
                heads,
                f"{HANDSFIELD2014} / {lf} fibre length",
                volume_cm3=k * HANDSFIELD2014_VOLUME_CM3[name],
                fibre_cm=fibre,
            )
        )
    for m, rot in dhr.ARCHITECTURE.items():
        out.append(
            MuscleGroup(
                "leg",
                m,
                (m,),
                "Handsfield 2014 volume / Parvaresh et al. 2019 fibre length",
                volume_cm3=k * rot.volume_cm3,
                fibre_cm={m: rot.fibre_cm},
            )
        )
    for m, foot in FOOT.items():
        out.append(
            MuscleGroup(
                "leg",
                m,
                (m,),
                "Kusagawa et al. 2023, J Foot Ankle Res 16:75 (MRI, 26 young men)",
                pcsa_cm2=foot.pcsa_cm2,
            )
        )
    return out


def _arm_groups() -> list[MuscleGroup]:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    k = (
        REFERENCE_MASS_KG
        * REFERENCE_HEIGHT_M
        / (ul.HOLZBAUR2007B_MASS_KG * ul.HOLZBAUR2007B_HEIGHT_M)
    )
    return [
        MuscleGroup(
            "arm",
            g,
            heads,
            f"{ul.HOLZBAUR2007B} volume / source-model fibre length",
            volume_cm3=k * ul.HOLZBAUR2007B_VOLUME_CM3[g][0],
        )
        for g, heads in ARM_HEADS.items()
    ]


def _trunk_groups() -> list[MuscleGroup]:
    from myosuite.biomechanics.trunk_neck_refs import PCSA_CM2  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import iliocostalis_spinalis  # noqa: PLC0415
    from myosuite.core.fullbody_v2.thoracic_extensors import (  # noqa: PLC0415
        muscle_group,
    )

    return [
        *(
            MuscleGroup(
                "trunk",
                g,
                pattern,
                "; ".join(
                    f"{r.source} ({r.sample}): {r.mean} cm2" for r in PCSA_CM2[g]
                ),
                pcsa_cm2=float(np.mean([r.mean for r in PCSA_CM2[g]])),
            )
            for g, pattern in TRUNK_PATTERNS.items()
        ),
        muscle_group(),
        *iliocostalis_spinalis.muscle_groups(),
    ]


def muscle_groups() -> list[MuscleGroup]:
    """Every measured muscle, legs, arms then trunk."""
    return [*_leg_groups(), *_arm_groups(), *_trunk_groups()]


def _members(
    g: MuscleGroup, stems: Sequence[str], sides: Sequence[str], side: str
) -> list[int]:
    if isinstance(g.heads, str):
        rx = re.compile(g.heads)
        return [
            i
            for i, (s, d) in enumerate(zip(stems, sides, strict=True))
            if d == side and rx.search(s)
        ]
    pos = {(s, d): i for i, (s, d) in enumerate(zip(stems, sides, strict=True))}
    idx = [pos[(h, side)] for h in g.heads if (h, side) in pos]
    return idx if len(idx) == len(g.heads) else []


def measured_pcsa(
    names: Sequence[str], f_max: ArrayLike, l_opt: ArrayLike
) -> tuple[np.ndarray, list[str]]:
    """Reference-person PCSA [cm2] and region of each named actuator.

    Args:
        names: Actuator names (``_r`` / ``_l`` suffixes; the right arm unsuffixed).
        f_max: Peak forces as built [N], to share a measured muscle among its heads.
        l_opt: Optimal fibre lengths as built [m], for the muscles measured by volume
            without a fibre length (the arm).

    Returns:
        ``(len(names),)`` PCSA, NaN for actuators without a measurement, and each
        actuator's region (``""`` without a measurement).
    """
    names = [str(n) for n in names]
    f0 = np.asarray(f_max, float)
    l0_cm = 100.0 * np.asarray(l_opt, float)
    pcsa = np.full(len(names), np.nan)
    region = [""] * len(names)
    stems = [_SIDE.sub("", n) for n in names]
    sides = [m.group(1) if (m := _SIDE.search(n)) else "" for n in names]
    for g in muscle_groups():
        for side in sorted(set(sides)):
            idx = _members(g, stems, sides, side)
            if not idx:
                continue
            w = f0[idx]
            if g.volume_cm3 is None:
                pcsa[idx] = g.pcsa_cm2 * w / w.sum()
            else:
                lf = (
                    l0_cm[idx]
                    if g.fibre_cm is None
                    else np.array([g.fibre_cm[stems[i]] for i in idx])
                )
                # volume shared by F0 x fibre length; PCSA = head volume / fibre length
                pcsa[idx] = g.volume_cm3 * w / np.dot(w, lf)
            for i in idx:
                region[i] = g.region
    return pcsa, region


__all__ = [
    "FLAGGED",
    "HANDSFIELD2014_MASS_HEIGHT",
    "HANDSFIELD2014_VOLUME_CM3",
    "REFERENCE_HEIGHT_M",
    "REFERENCE_MASS_KG",
    "SOURCE_FIBRE_CM",
    "MuscleGroup",
    "measured_pcsa",
    "muscle_groups",
]
