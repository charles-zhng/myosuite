# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Trunk and neck probes of a full-body model and published human measurements.

Every reference is a published summary value (mean, spread, sample) with its
citation, graded ``"gating"`` when at least two independent measurements agree or
one large-sample norm exists, otherwise ``"informational"``.

Probes (CPU MuJoCo, float64):

* :func:`muscle_groups`: summed peak isometric force and force-weighted optimal
  fibre length of trunk and neck muscle groups (right side).
* :func:`joint_moments`: maximal active moment of the muscles crossing one hinge,
  per direction (activation 1 on the agonists minus activation 0).
* :func:`coupled_trunk_moments`: maximal trunk moments in the calibration's
  convention (coupled lumbar coordinate, divided by ``dphi/dq``).
* :func:`moment_arms`: ``r = -dL/dq`` about one hinge, the other joints fixed.
* :func:`kinematic_range` and :func:`pure_moment_rotation`: lumbar (or, with
  the thoracic spine, thoracic) range of motion and passive rotation under a
  pure moment.
* :func:`lumbar_load`: L4-L5 joint contact force and lumbar erector activation from
  static optimisation; :func:`hang_arms` poses the arms for it.
* :func:`segment_mass`: trunk and head-neck mass fractions and the trunk centre
  of mass.

Model conventions: lumbar hinges have +FE extension, +LB toward the right and
+AR about the superior axis (:data:`~myosuite.core.fullbody_v2.anatomy_spine.AXIS_VECTORS`).
Moments are positive magnitudes [N m]; moment arms are signed [m].
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence

import mujoco
import numpy as np

from myosuite.biomechanics import fullbody_parity as fp
from myosuite.core.fullbody_v2 import anatomy_spine
from myosuite.physics import elastic_muscle as em
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings


@dataclasses.dataclass(frozen=True)
class Reference:
    """One published measurement.

    Attributes:
        source: Citation.
        sample: Who was measured and how.
        mean: Mean (or median, see *note*).
        sd: Standard deviation, ``None`` when not reported.
        unit: Unit of *mean* and *sd*.
        grade: ``"gating"`` or ``"informational"``.
        note: Conversions and caveats.
    """

    source: str
    sample: str
    mean: float
    sd: float | None
    unit: str
    grade: str = "informational"
    note: str = ""


# ------------------------------------------------------------- references

DELP2001 = "Delp, Suryanarayanan, Murray, Uhlir & Triolo 2001, J Biomech 34:371"
BROWN2011 = "Brown, Ward, Cook & Lieber 2011, Spine 36:355"
REGEV2011 = "Regev, Kim, Chen, Ward & Lieber 2011, Spine 36:E1666"
MCGILL1988 = "McGill, Patt & Norman 1988, J Biomech 21:329"
WARD2009 = "Ward, Kim, Eng, Gottschalk, Tomiya, Garfin & Lieber 2009, JBJS 91:176"
KAMIBAYASHI1998 = "Kamibayashi & Richmond 1998, Spine 23:1314 (as tabulated by Vasavada 2010, Table 3-3)"

PCSA_CM2: Mapping[str, tuple[Reference, ...]] = {
    "rectus_abdominis": (
        Reference(DELP2001, "5 cadavers", 2.6, 0.9, "cm2", "gating"),
        Reference(
            BROWN2011, "11 cadavers", 3.3, 1.7, "cm2", "gating", "SD from SEM 0.5"
        ),
    ),
    "psoas": (
        Reference(REGEV2011, "13 cadavers, 50 +/- 6 yr", 18.45, 4.7, "cm2", "gating"),
        Reference(
            MCGILL1988,
            "13 men, CT at L4/L5",
            17.6,
            4.0,
            "cm2",
            "gating",
            "physiological CSA from CT",
        ),
    ),
    "erector_spinae": (
        Reference(
            DELP2001,
            "5 cadavers",
            11.6,
            1.8,
            "cm2",
            note="iliocostalis + longissimus + spinalis",
        ),
        Reference(
            MCGILL1988,
            "13 men, CT at L4/L5",
            15.9,
            2.5,
            "cm2",
            note="sacrospinalis at L4/L5",
        ),
    ),
    "multifidus": (
        Reference(
            WARD2009, "8 cadavers, 84 +/- 3 yr", 23.9, 8.4, "cm2", note="SD from SE 3.0"
        ),
    ),
    "quadratus_lumborum": (Reference(DELP2001, "5 cadavers", 2.8, 0.5, "cm2"),),
    "external_oblique": (
        Reference(BROWN2011, "11 cadavers", 6.6, 3.0, "cm2", note="SD from SEM 0.9"),
    ),
    "internal_oblique": (
        Reference(BROWN2011, "11 cadavers", 8.6, 2.7, "cm2", note="SD from SEM 0.8"),
    ),
    "sternocleidomastoid": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 3.72, 0.91, "cm2"),
    ),
    "splenius": (
        Reference(
            KAMIBAYASHI1998, "10 cadavers", 4.26, 1.04, "cm2", note="capitis + cervicis"
        ),
    ),
    "semispinalis_capitis": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 5.40, 1.30, "cm2"),
    ),
    "scalenus_anterior": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 1.45, 1.23, "cm2"),
    ),
    "scalenus_medius": (Reference(KAMIBAYASHI1998, "10 cadavers", 2.00, 0.73, "cm2"),),
    "scalenus_posterior": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 1.55, 0.90, "cm2"),
    ),
    "levator_scapulae": (Reference(KAMIBAYASHI1998, "10 cadavers", 2.18, 0.80, "cm2"),),
    "longus_capitis": (Reference(KAMIBAYASHI1998, "10 cadavers", 0.92, 0.35, "cm2"),),
    "rectus_capitis_posterior_major": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 0.93, 0.33, "cm2"),
    ),
    "rectus_capitis_posterior_minor": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 0.50, 0.19, "cm2"),
    ),
    "obliquus_capitis_superior": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 1.03, 0.46, "cm2"),
    ),
    "obliquus_capitis_inferior": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 1.29, 0.54, "cm2"),
    ),
}
"""Physiological cross-sectional area of one side."""

FIBRE_CM: Mapping[str, tuple[Reference, ...]] = {
    "rectus_abdominis": (
        Reference(DELP2001, "5 cadavers", 28.3, 4.2, "cm", "gating"),
        Reference(
            BROWN2011, "11 cadavers", 26.7, 5.3, "cm", "gating", "SD from SEM 1.6"
        ),
    ),
    "psoas": (Reference(REGEV2011, "13 cadavers", 12.7, 2.0, "cm"),),
    "multifidus": (
        Reference(WARD2009, "8 cadavers", 5.66, 1.8, "cm", note="SD from SE 0.65"),
    ),
    "external_oblique": (
        Reference(BROWN2011, "11 cadavers", 14.6, 3.3, "cm", note="SD from SEM 1.0"),
    ),
    "internal_oblique": (
        Reference(BROWN2011, "11 cadavers", 7.8, 1.3, "cm", note="SD from SEM 0.4"),
    ),
    "iliocostalis": (
        Reference(
            DELP2001, "5 cadavers", 14.2, 2.1, "cm", note="iliocostalis lumborum"
        ),
    ),
    "longissimus": (
        Reference(DELP2001, "5 cadavers", 11.7, 2.1, "cm", note="longissimus thoracis"),
    ),
    "sternocleidomastoid": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 10.8, 0.9, "cm"),
    ),
    "splenius": (Reference(KAMIBAYASHI1998, "10 cadavers", 9.5, 2.3, "cm"),),
    "semispinalis_capitis": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 6.8, 1.7, "cm"),
    ),
    "scalenus_anterior": (Reference(KAMIBAYASHI1998, "10 cadavers", 4.2, 1.3, "cm"),),
    "scalenus_medius": (Reference(KAMIBAYASHI1998, "10 cadavers", 5.0, 0.8, "cm"),),
    "scalenus_posterior": (Reference(KAMIBAYASHI1998, "10 cadavers", 6.2, 2.1, "cm"),),
    "levator_scapulae": (Reference(KAMIBAYASHI1998, "10 cadavers", 11.3, 3.1, "cm"),),
    "longus_capitis": (Reference(KAMIBAYASHI1998, "10 cadavers", 3.8, 1.0, "cm"),),
    "rectus_capitis_posterior_major": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 3.7, 0.7, "cm"),
    ),
    "rectus_capitis_posterior_minor": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 1.0, 0.2, "cm"),
    ),
    "obliquus_capitis_superior": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 2.5, 0.5, "cm"),
    ),
    "obliquus_capitis_inferior": (
        Reference(KAMIBAYASHI1998, "10 cadavers", 3.8, 0.8, "cm"),
    ),
}
"""Optimal (sarcomere-normalised) fibre length."""

SPECIFIC_TENSION_BAND = (15.0, 100.0)
"""Implied specific tension [N/cm2] accepted for a group: the band the strength
calibration accepts for the leg groups (``make_strength_variants``), whose
reference is Rajagopal et al. 2016's 60 N/cm2."""

GROUP_PATTERNS: Mapping[str, str] = {
    "rectus_abdominis": r"^rect_abd_r$",
    "external_oblique": r"^EO\d_r$",
    "internal_oblique": r"^IO\d_r$",
    "erector_spinae": r"^(IL_|LTp).*_r$",
    "iliocostalis": r"^IL_.*_r$",
    "longissimus": r"^LTp.*_r$",
    "multifidus": r"^MF_.*_r$",
    "quadratus_lumborum": r"^QL_.*_r$",
    "psoas": r"^Ps_.*_r$",
    "psoas_hip": r"^psoas_r$",
    "sternocleidomastoid": r"^(stern_mast|cleid_mast|cleid_occ)_r$",
    "splenius": r"^splen_\w*_r$",
    "semispinalis_capitis": r"^semi_cap\w*_r$",
    "scalenus_anterior": r"^scalenus_ant_r$",
    "scalenus_medius": r"^scalenus_med_r$",
    "scalenus_posterior": r"^scalenus_post_r$",
    "levator_scapulae": r"^levator_scap_r$",
    "longus_capitis": r"^long_cap\w*_r$",
    "rectus_capitis_posterior_major": r"^rectcap_post_maj_r$",
    "rectus_capitis_posterior_minor": r"^rectcap_post_min_r$",
    "obliquus_capitis_superior": r"^obl_cap_sup_r$",
    "obliquus_capitis_inferior": r"^obl_cap_inf_r$",
}
"""Model actuators of each group (right side). ``erector_spinae`` is iliocostalis
plus longissimus (the model has no spinalis); ``psoas`` is the lumbar fascicles
(``Ps_*``) and ``psoas_hip`` the separate hip-crossing leg muscle; the
sternocleidomastoid has three heads in the neck model."""

MCNEILL1980 = "McNeill, Warwick, Andersson & Schultz 1980, Spine 5:529"
PEREZ2002 = "Perez & Nussbaum 2002, Ergonomics 45:96"
SHEIKHZADEH2008 = "Sheikhzadeh, Parnianpour & Nordin 2008, Clin Biomech 23:1218"
VASAVADA2001 = "Vasavada, Li & Delp 2001, Spine 26:1904"
JORDAN1999 = (
    "Jordan, Mehlsen, Bulow, Ostergaard & Danneskiold-Samsoe 1999, Spine 24:1343"
)

REFERENCE_PERSON = (84.3, 1.70)
"""Mass [kg] and stature [m] the strength targets are scaled to by ``m h``."""

TRUNK_MOMENT_NM: Mapping[
    str, tuple[tuple[Reference, tuple[float, float] | None], ...]
] = {
    "flexion": (
        (
            Reference(
                MCNEILL1980,
                "14 men <= 30 yr, upright, L5-S1",
                155.0,
                None,
                "N m",
                "gating",
                "calibration fit target",
            ),
            (78.1, 1.77),
        ),
        (
            Reference(
                PEREZ2002,
                "8 men, upright, L3-L4",
                197.5,
                98.5,
                "N m",
                "gating",
                "held out of the calibration",
            ),
            (78.7, 1.719),
        ),
        (
            Reference(
                SHEIKHZADEH2008,
                "15 adults pooled, no anthropometry",
                120.0,
                37.0,
                "N m",
                "gating",
                "unscaled",
            ),
            None,
        ),
    ),
    "extension": (
        (
            Reference(
                MCNEILL1980,
                "14 men <= 30 yr, upright, L5-S1",
                230.0,
                None,
                "N m",
                "gating",
                "calibration fit target",
            ),
            (78.1, 1.77),
        ),
        (
            Reference(
                PEREZ2002,
                "8 men, upright, L3-L4",
                211.0,
                104.3,
                "N m",
                "gating",
                "held out of the calibration",
            ),
            (78.7, 1.719),
        ),
        (
            Reference(
                SHEIKHZADEH2008,
                "15 adults pooled, no anthropometry",
                121.6,
                43.0,
                "N m",
                "informational",
                "unscaled",
            ),
            None,
        ),
    ),
    "lateral_bending": (
        (
            Reference(
                MCNEILL1980,
                "14 men <= 30 yr, upright, L5-S1",
                152.0,
                None,
                "N m",
                "gating",
                "calibration fit target; mean of left 153 and right 151",
            ),
            (78.1, 1.77),
        ),
        (
            Reference(
                PEREZ2002,
                "8 men, upright, L3-L4",
                131.8,
                70.6,
                "N m",
                "gating",
                "held out of the calibration",
            ),
            (78.7, 1.719),
        ),
    ),
    "axial_rotation": (
        (
            Reference(
                PEREZ2002,
                "8 men, upright, L3-L4",
                90.7,
                43.1,
                "N m",
                "gating",
                "calibration fit target",
            ),
            (78.7, 1.719),
        ),
        (
            Reference(
                SHEIKHZADEH2008,
                "15 adults pooled, right rotation",
                53.7,
                19.0,
                "N m",
                "gating",
                "unscaled",
            ),
            None,
        ),
    ),
}
"""Maximal isometric trunk moments, upright, with the sample's ``(mass, stature)``."""

GALLAGHER1997_EXTENSION = {22.5: 267.0, 45.0: 263.0, 67.5: 193.0}
"""Gallagher 1997 (Ergonomics 40:1163; 21 men, digitised medians, not gravity
corrected): trunk extension moment [N m] at trunk flexion [deg]."""

NECK_MOMENT_NM: Mapping[
    str, tuple[tuple[Reference, tuple[float, float] | None], ...]
] = {
    "extension": (
        (
            Reference(VASAVADA2001, "11 men, C7-T1", 52.0, 11.0, "N m", "gating"),
            (77.0, 1.77),
        ),
        (
            Reference(
                JORDAN1999,
                "50 healthy men (of 100 adults), C7-T1",
                55.0,
                14.0,
                "N m",
                "gating",
                "unscaled; secondary tabulation",
            ),
            None,
        ),
    ),
    "flexion": (
        (
            Reference(VASAVADA2001, "11 men, C7-T1", 30.0, 5.0, "N m", "gating"),
            (77.0, 1.77),
        ),
        (
            Reference(
                JORDAN1999,
                "50 healthy men (of 100 adults), C7-T1",
                30.0,
                9.0,
                "N m",
                "gating",
                "unscaled; secondary tabulation",
            ),
            None,
        ),
    ),
    "lateral_bending": (
        (Reference(VASAVADA2001, "11 men, C7-T1", 36.0, 8.0, "N m"), (77.0, 1.77)),
    ),
    "axial_rotation": (
        (Reference(VASAVADA2001, "11 men, C7-T1", 15.0, 4.0, "N m"), (77.0, 1.77)),
    ),
}
"""Maximal isometric neck moments at C7-T1, neutral posture. Vasavada 2001 resolves
them at the midpoint of the C7 spinous process and the sternal notch (upper T1
body); Jordan 1999's men's row (50 men) is as tabulated in Vasavada 2001, Table 2."""

NECK_FLEXION_OVER_EXTENSION = Reference(
    VASAVADA2001,
    "11 men, C7-T1, per-subject ratio",
    0.6,
    0.1,
    "-",
    "gating",
    "Jordan 1999's men's means give 30 / 55 = 0.55",
)
"""Maximal flexion over maximal extension moment at C7-T1."""

NECK_LOAD_SLOPE = {"extension": 0.519, "flexion": 0.584, "lateral_bending": 0.570}
"""Vasavada 2001 Table 3 (16 subjects pooled): slope ``b`` of ``M(y) / M(C7-T1) =
1 - b y``, with ``y`` the height between C7-T1 (0) and the mastoid processes
(1, about the skull-C1 joint). The intercept is 1 and axial rotation does not
vary with level (a force couple)."""

MOMENT_ARM_CM: Mapping[str, Mapping[str, Reference]] = {
    "FE": {
        "erector_spinae": Reference(
            MCGILL1988, "13 men, CT at L4/L5", 5.90, 0.52, "cm"
        ),
        "psoas": Reference(MCGILL1988, "13 men, CT at L4/L5", 0.58, 0.40, "cm"),
        "rectus_abdominis": Reference(
            MCGILL1988, "13 men, CT at L4/L5", 10.28, 2.07, "cm"
        ),
    },
    "LB": {
        "erector_spinae": Reference(
            MCGILL1988, "13 men, CT at L4/L5", 3.26, 0.36, "cm"
        ),
        "psoas": Reference(MCGILL1988, "13 men, CT at L4/L5", 4.88, 0.36, "cm"),
        "rectus_abdominis": Reference(
            MCGILL1988, "13 men, CT at L4/L5", 4.35, 1.31, "cm"
        ),
        "external_oblique": Reference(
            MCGILL1988, "13 men, CT at L4/L5", 12.86, 1.93, "cm", note="anterior part"
        ),
        "internal_oblique": Reference(
            MCGILL1988, "13 men, CT at L4/L5", 10.77, 2.02, "cm", note="anterior part"
        ),
    },
}
"""Absolute moment arms about the L4-L5 disc centre from CT (single source each)."""

TROKE2005 = "Troke, Moore, Maillardet & Cheek 2005, Clin Biomech 20:668"
LUMBAR_ROM_DEG: Mapping[str, Reference] = {
    "flexion": Reference(
        TROKE2005, "405 adults, youngest decade (16-24 yr)", 73.0, None, "deg", "gating"
    ),
    "extension": Reference(
        TROKE2005, "405 adults, youngest decade", 29.0, None, "deg", "gating"
    ),
    "lateral_bending": Reference(
        TROKE2005, "405 adults, youngest decade, one side", 28.0, None, "deg", "gating"
    ),
    "axial_rotation": Reference(
        TROKE2005, "405 adults, youngest decade, one side", 7.0, None, "deg", "gating"
    ),
}
"""Active lumbar range of motion (spinal motion analyser, T12-S1)."""

NARIMANI2018 = "Narimani & Arjmand 2018, J Biomech 69:169 (abstract)"
HAJIBOZORGI2016 = "Hajibozorgi & Arjmand 2016, J Biomech 49:913 (abstract)"
MADINEI2019 = "Madinei & Arjmand 2019, Scientia Iranica 26:1307 (abstract)"
MORITA2014 = "Morita, Yukawa, Nakashima et al. 2014, Eur Spine J 23:673 (abstract)"
FUJIMORI2012 = "Fujimori, Iwasaki, Nagamoto et al. 2012, Spine 37:E1318 (abstract)"
FUJIMORI2014 = "Fujimori, Iwasaki, Nagamoto et al. 2014, Spine J 14:1991 (abstract)"
THORACIC_ROM_DEG: Mapping[str, tuple[Reference, ...]] = {
    "flexion": (
        Reference(
            NARIMANI2018,
            "22 men, standing, skin IMUs at T1/T12/S1",
            19.9,
            6.4,
            "deg",
            "gating",
        ),
        Reference(
            HAJIBOZORGI2016,
            "40 adults, standing, skin IMUs T1-T12",
            20.5,
            6.5,
            "deg",
            "gating",
        ),
        Reference(
            MADINEI2019,
            "8 men, standing radiographs T1-T12",
            22.5,
            4.1,
            "deg",
            "gating",
        ),
    ),
    "extension": (
        Reference(NARIMANI2018, "22 men, standing, skin IMUs", 11.7, 3.4, "deg"),
    ),
    "flexion_extension": (
        Reference(
            MORITA2014,
            "50 patients (mean 55 yr), CT in flexion and extension, T1/L1",
            31.7,
            11.3,
            "deg",
            "gating",
        ),
        Reference(
            NARIMANI2018,
            "22 men, standing, skin IMUs",
            31.6,
            None,
            "deg",
            "gating",
            "flexion 19.9 + extension 11.7; no SD for the sum",
        ),
    ),
    "lateral_bending": (
        Reference(
            NARIMANI2018,
            "22 men, standing, one side",
            25.5,
            6.8,
            "deg",
            "gating",
            "left 24.5 +/- 7.4 and right 26.5 +/- 6.1 averaged",
        ),
        Reference(
            FUJIMORI2014,
            "15 men, supine CT, T1/L1, one side",
            15.6,
            6.3,
            "deg",
            "gating",
        ),
    ),
    "axial_rotation": (
        Reference(
            NARIMANI2018,
            "22 men, standing, one side",
            35.3,
            10.9,
            "deg",
            "gating",
            "left 33.5 +/- 10.0 and right 37.1 +/- 11.7 averaged",
        ),
        Reference(
            FUJIMORI2012,
            "13 volunteers, supine CT, T1/L1, one side",
            24.9,
            4.9,
            "deg",
            "gating",
        ),
    ),
}
"""Active thoracic (T1 to T12/L1) range of motion in vivo. Lateral bending and axial
rotation differ between standing skin sensors and supine CT; the gate is one SD of
both, which the pooled value (weights n/SD^2) the model uses satisfies."""

TRUNK_FLEXION_DEG = (
    Reference(
        NARIMANI2018,
        "22 men, standing, thoracic + lumbar",
        75.3,
        None,
        "deg",
        "gating",
        "thoracic 19.9 + lumbar 55.4; no SD for the sum",
    ),
    Reference(
        HAJIBOZORGI2016,
        "40 adults, standing, thoracic + lumbar",
        70.7,
        None,
        "deg",
        "gating",
        "T1-T12 20.5 + lumbar 50.2; no SD for the sum",
    ),
)
"""Thorax-to-pelvis (T1 to S1) active flexion from skin inertial sensors."""

L5S1_FLEX_EXT_DEG = (
    Reference(
        "Pearcy, Portek & Shepherd 1984, Spine 9:294",
        "11 young men, biplanar radiography, active",
        14.0,
        None,
        "deg",
        "gating",
        "flexion + extension per level, approximate",
    ),
    Reference(
        "Guan, Yoganandan, Moore et al. 2007, Clin Biomech 22:15",
        "10 cadaver T12-S1 columns, 4 N m",
        12.0,
        4.5,
        "deg",
        "gating",
        "flexion 7.37 +/- 3.69 + extension 4.62 +/- 2.56",
    ),
)
"""L5-S1 flexion-extension range."""

PEARCY1984 = "Pearcy, Portek & Shepherd 1984, Spine 9:294"
STAUB2015 = (
    "Staub et al. 2015, J Neurosurg Spine 23:731 (via the NCT03737227 protocol "
    "summary, secondary)"
)
LEVEL_FLEX_EXT_DEG: Mapping[str, tuple[Reference, ...]] = {
    lv: (
        Reference(
            PEARCY1984,
            "11 young men, biplanar radiography, active, from upright",
            pearcy,
            None,
            "deg",
            "gating",
            "flexion + extension (Table 1 means, 8/10/12/13/9 + 5/3/1/2/5, secondary)",
        ),
        Reference(
            STAUB2015,
            "162 asymptomatic adults, seated flexion-extension radiographs",
            staub,
            None,
            "deg",
            "gating",
        ),
    )
    for lv, pearcy, staub in (
        ("L1_L2", 13.0, 12.38),
        ("L2_L3", 13.0, 12.38),
        ("L3_L4", 13.0, 13.02),
        ("L4_L5", 15.0, 14.45),
        ("L5_S1", 14.0, 12.72),
    )
}
"""Active flexion-extension range per level."""

DVORAK1991_PASSIVE_DEG = {
    "L1_L2": 11.9,
    "L2_L3": 14.5,
    "L3_L4": 15.3,
    "L4_L5": 18.2,
    "L5_S1": 17.0,
}
"""Dvorak, Panjabi, Chang, Theiler & Grob 1991, Spine 16:562: passive
(examiner-assisted) flexion-extension per level, 41 healthy adults
(informational: passive ranges exceed active ones; via the NCT03737227 summary)."""

PEARCY_TIBREWAL1984_DEG = {
    "lateral_bending": {
        "L1_L2": 10.0,
        "L2_L3": 10.0,
        "L3_L4": 10.0,
        "L4_L5": 6.0,
        "L5_S1": 3.0,
    },
    "axial_rotation": {lv: 2.0 for lv in ("L1_L2", "L2_L3", "L3_L4", "L4_L5", "L5_S1")},
}
"""Pearcy & Tibrewal 1984, Spine 9:582 (abstract): active left-to-right range per
level, young men, biplanar radiography (informational, single source)."""

WATT2022 = "Watt, Callaway & Williams 2022, Med Biol Eng Comput 60:2133, Table 5"
IN_VIVO_NEUTRAL_STIFFNESS_NM_PER_DEG: Mapping[str, tuple[float, float, float]] = {
    "FE": (0.34, 0.00, 0.68),
    "LB": (0.32, 0.17, 0.47),
    "AR": (0.21, 0.10, 0.32),
}
"""In vivo passive lumbar stiffness in the first quartile of the range [N m/deg]:
weighted mean and 95 % CI pooled over 10 (FE), 4 (LB) and 5 (AR) studies (gating).
The measured angle is thorax to pelvis, so axial rotation includes thoracic twist."""

MCGILL1994_TANGENT_NM_PER_DEG: Mapping[str, tuple[tuple[float, float], ...]] = {
    "flexion": (
        (2, 0.29),
        (4, 0.36),
        (6, 0.45),
        (8, 0.56),
        (10, 0.69),
        (12, 0.86),
        (14, 1.08),
        (16, 1.34),
    ),
    "extension": (
        (2, 0.17),
        (4, 0.20),
        (6, 0.23),
        (8, 0.28),
        (10, 0.32),
        (12, 0.38),
        (14, 0.45),
        (16, 0.53),
        (18, 0.62),
        (20, 0.73),
        (22, 0.86),
    ),
    "lateral_bending": (
        (2, 0.32),
        (4, 0.40),
        (6, 0.49),
        (8, 0.61),
        (10, 0.75),
        (12, 0.93),
        (14, 1.14),
        (16, 1.41),
        (18, 1.75),
        (20, 2.16),
    ),
    "axial_rotation": (
        (2, 0.13),
        (4, 0.15),
        (6, 0.17),
        (8, 0.20),
        (10, 0.23),
        (12, 0.26),
        (14, 0.31),
        (16, 0.36),
        (18, 0.41),
        (20, 0.48),
        (22, 0.56),
        (24, 0.64),
    ),
}
"""McGill, Seguin & Bennett 1994, Spine 19:696 (37 young adults, frictionless jig,
via Watt 2022's extraction table): tangent stiffness [N m/deg] at an angle [deg]
(informational, single source)."""

SUPINE_MINUS_STANDING_LORDOSIS_DEG = (
    ("Lee et al. 2014, J Orthop Surg Res 9:11, 10 young adults, radiographs", -12.0),
    ("Lee et al. 2014, 10 older adults", -4.4),
    ("Chevillotte et al. 2018, Orthop Traumatol Surg Res 104:565, 15 adults", -4.6),
    ("multiposture MRI, J Clin Imaging Sci 2024 (PMC11021102), 7 volunteers", -3.3),
    ("RoFo 2017 (PMID 28002853), standing radiograph vs supine MRI, patients", 2.9),
)
"""Lumbar lordosis lying supine minus standing [deg] (negative: flatter, i.e.
flexion; informational: the measurements disagree in sign and size)."""

GUAN2007_4NM_DEG = {
    ("L5_S1", "flexion"): (7.37, 3.69),
    ("L5_S1", "extension"): (4.62, 2.56),
    ("L1_L2", "flexion"): (2.42, 0.90),
    ("L2_L3", "extension"): (1.58, 0.63),
    ("L3_L4", "lateral_bending"): (4.04, 1.11),
    ("L1_L2", "lateral_bending"): (2.50, 0.75),
}
"""Guan et al. 2007: level rotation [deg] at 4 N m, mean and SD (10 cadavers)."""

LUMBAR_LOAD = {
    "standing_n": (
        Reference(
            "Wilke, Neef, Caimi, Hoogland & Claes 1999, Spine 24:755",
            "1 man, 45 yr, 70 kg, L4-L5 pressure",
            0.5,
            None,
            "MPa",
            "gating",
            "about 590 N with F = 0.66 P A, A = 18 cm2 (inference)",
        ),
        Reference(
            "Sato, Kikuchi & Yonezawa 1999, Spine 24:2468",
            "8 healthy subjects, L4-L5",
            800.0,
            None,
            "N",
            "gating",
        ),
    ),
    "flexed_ratio": (
        Reference(
            "Wilke et al. 1999",
            "1 man, standing flexed / standing",
            2.2,
            None,
            "-",
            "gating",
            "1.1 / 0.5 MPa",
        ),
        Reference(
            "Rohlmann, Zander, Rao & Bergmann 2009 (VBR at L1)",
            "2 patients",
            2.0,
            None,
            "-",
            "gating",
            "upper-body flexion more than twice standing",
        ),
        Reference(
            "Nachemson 1981, Spine 6:93",
            "> 100 individuals, pressure",
            2.0,
            None,
            "-",
            "gating",
            "forward leaning more than doubles the load",
        ),
    ),
    "lift_flexed_ratio": (
        Reference(
            "Wilke et al. 1999",
            "1 man, 20 kg, round back / standing",
            4.6,
            None,
            "-",
            note="2.3 / 0.5 MPa",
        ),
    ),
    "lift_close_ratio": (
        Reference(
            "Wilke et al. 1999",
            "1 man, 20 kg close to the body / standing",
            2.2,
            None,
            "-",
            note="1.1 / 0.5 MPa",
        ),
    ),
}
"""L4-L5 load: standing and its ratios to standing."""

STANDING_LOAD_BAND_N = (445.0, 1000.0)
"""Standing L4-L5 compression band: Wilke's converted 594 N minus 25 % to
Sato's 800 N plus 25 %."""

FLEXED_RATIO_MIN = 2.0
"""Standing flexed over standing L4-L5 load, lower bound (Wilke, Rohlmann, Nachemson)."""

TRUNK_FRACTION = (
    Reference(
        "de Leva 1996, J Biomech 29:1223",
        "100 young men (Zatsiorsky)",
        0.4346,
        None,
        "-",
        "gating",
    ),
    Reference("Winter 2009", "Dempster's cadavers", 0.497, None, "-", "gating"),
    Reference(
        "Pearsall, Reid & Livingston 1996, Ann Biomed Eng 24:198",
        "4 men, CT",
        0.416,
        None,
        "-",
        "gating",
    ),
)
"""Trunk (C7 to hip joint centres, pelvis included) mass over body mass."""

HEAD_NECK_FRACTION = (
    Reference(
        "de Leva 1996", "100 young men (Zatsiorsky)", 0.0694, None, "-", "gating"
    ),
    Reference("Winter 2009", "Dempster's cadavers", 0.081, None, "-", "gating"),
)
"""Head and neck mass over body mass."""


def scaled(ref: Reference, person: tuple[float, float] | None) -> float:
    """*ref*'s mean scaled to :data:`REFERENCE_PERSON` by ``m h`` (unscaled without *person*)."""
    if person is None:
        return ref.mean
    return (
        ref.mean * (REFERENCE_PERSON[0] * REFERENCE_PERSON[1]) / (person[0] * person[1])
    )


def within(
    value: float,
    ref: Reference,
    scale: float = 1.0,
    *,
    k: float = 1.0,
    rel: float = 0.25,
) -> bool:
    """Whether *value* lies within ``k`` SDs of ``scale * mean``, or ``rel`` of it without an SD."""
    mean = ref.mean * scale
    tol = k * ref.sd * scale if ref.sd is not None else rel * mean
    return abs(value - mean) <= tol


# ----------------------------------------------------------------- probes


def muscle_force(
    model: mujoco.MjModel, qpos: np.ndarray, activation: float
) -> np.ndarray:
    """Isometric actuator force ``(nu,)`` [N, negative pulls] at *qpos* with every
    stateful actuator at *activation* (elastic muscles report 0)."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    stateful = model.actuator_actadr >= 0
    elastic = em.elastic_actuator_mask(model)
    for a in np.flatnonzero(stateful & ~elastic):
        data.act[model.actuator_actadr[a]] = activation
    mujoco.mj_forward(model, data)
    out = data.actuator_force.copy()
    out[elastic] = 0.0
    return out


def actuator_moment(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """Dense ``dL/dq`` ``(nu, nv)`` at *qpos*."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_fwdPosition(model, data)
    out = np.zeros((model.nu, model.nv))
    mujoco.mju_sparse2dense(
        out,
        data.actuator_moment,
        data.moment_rownnz,
        data.moment_rowadr,
        data.moment_colind,
    )
    return out


def muscle_groups(
    model: mujoco.MjModel, patterns: Mapping[str, str] = GROUP_PATTERNS
) -> dict[str, dict[str, float]]:
    """Summed peak isometric force [N], force-weighted optimal fibre length [m] and
    count of the actuators of each group present in *model*."""
    import re  # noqa: PLC0415

    elastic = em.elastic_actuator_mask(model)
    out = {}
    for group, pat in patterns.items():
        rx = re.compile(pat)
        ids = [a for a in range(model.nu) if rx.match(model.actuator(a).name)]
        if not ids:
            continue
        force, lopt = [], []
        for a in ids:
            if elastic[a]:
                p = em.ElasticMuscleParams.from_model(model, [a])
                force.append(float(p.f_max[0]))
                lopt.append(float(p.l_opt[0]))
            else:
                lo, hi = model.actuator_lengthrange[a]
                r0, r1 = model.actuator_gainprm[a, 0:2]
                force.append(fp.peak_isometric_force(model, a))
                lopt.append(float((hi - lo) / (r1 - r0)))
        f = np.asarray(force)
        out[group] = {
            "force_n": float(f.sum()),
            "fibre_m": float(np.dot(f, lopt) / f.sum()),
            "count": len(ids),
        }
    return out


def joint_moments(
    model: mujoco.MjModel, joint: str, qpos: np.ndarray | None = None
) -> dict[int, float]:
    """Maximal active moment [N m] of the muscles about *joint*'s dof, per direction.

    Each direction's agonists (muscles whose active moment points that way) are
    at activation 1; the moment is that minus the moment at activation 0. Only
    the muscles' moment about this one hinge counts (other joints held).

    Returns:
        ``{+1: moment along the joint axis, -1: moment against it}``.
    """
    q = model.qpos0.copy() if qpos is None else np.asarray(qpos, dtype=float)
    dof = int(model.jnt_dofadr[model.joint(joint).id])
    active = muscle_force(model, q, 1.0) - muscle_force(model, q, 0.0)
    tau = actuator_moment(model, q)[:, dof] * active
    return {+1: float(tau[tau > 0].sum()), -1: float(-tau[tau < 0].sum())}


def coupled_trunk_moments(
    model: mujoco.MjModel, actions: Sequence[str], angle_deg: float = 0.0
) -> dict[str, float]:
    """Maximal trunk moments [N m] as the strength calibration computes them.

    The active torque about the coupled lumbar coordinate
    (:func:`~myosuite.biomechanics.cmaes_calibration.torque_numpy`, every
    multiplier 1) divided by the pelvis-to-torso rotation per unit coordinate.
    *angle_deg* is the anatomical angle of the coordinate (+ flexion).
    """
    from myosuite.biomechanics import cmaes_calibration as cc  # noqa: PLC0415
    from myosuite.biomechanics import cmaes_calibration_refs as ccr  # noqa: PLC0415

    targets = [ccr.StrengthTarget(a, angle_deg, 1.0) for a in actions]
    protocol, ratios = ccr.normative_protocol(model, targets)
    geom = cc.probe_protocol(model, protocol)
    ones = np.ones(len(geom.muscles))
    tq = geom.directions * cc.torque_numpy(geom, ones, ones)
    return {a: float(t / r) for a, t, r in zip(actions, tq, ratios, strict=True)}


def moment_arms(
    model: mujoco.MjModel, joint: str, qpos: np.ndarray | None = None
) -> np.ndarray:
    """``r = -dL/dq`` ``(nu,)`` [m] about *joint*'s dof, every other joint fixed."""
    q = model.qpos0.copy() if qpos is None else np.asarray(qpos, dtype=float)
    dof = int(model.jnt_dofadr[model.joint(joint).id])
    return -actuator_moment(model, q)[:, dof]


def group_moment_arm(model: mujoco.MjModel, arms: np.ndarray, pattern: str) -> float:
    """Peak-force-weighted mean of *arms* over the actuators matching *pattern* [m]."""
    import re  # noqa: PLC0415

    rx = re.compile(pattern)
    ids = [a for a in range(model.nu) if rx.match(model.actuator(a).name)]
    f = np.array([fp.peak_isometric_force(model, a) for a in ids])
    return float(np.dot(f, arms[ids]) / f.sum())


def _coupled_qpos(
    model: mujoco.MjModel, couplings: JointCouplings, values: Mapping[str, float]
) -> np.ndarray:
    q = model.qpos0.copy()
    for name, v in values.items():
        q[model.jnt_qposadr[model.joint(name).id]] = v
    project_joint_couplings(couplings, q)
    return q


def kinematic_range(
    model: mujoco.MjModel,
    axis: str,
    direction: int,
    *,
    step_deg: float = 0.05,
    master: str | None = None,
    joints: Sequence[str] | None = None,
) -> dict[str, float]:
    """Total lumbar rotation [deg] when the master hinge is driven until a level's limit binds.

    Args:
        model: Model whose lumbar levels follow the L5-S1 hinge by couplings.
        axis: ``"FE"``, ``"LB"`` or ``"AR"``.
        direction: ``+1`` or ``-1`` along the master hinge.
        step_deg: Sweep step.
        master: Driving hinge (default: the lumbar master of *axis*).
        joints: Coupled level hinges summed into the total (default: the lumbar levels).

    Returns:
        ``total_deg`` (signed), ``master_deg`` and the binding joint's name.
    """
    couplings = JointCouplings.from_model(model)
    master = anatomy_spine.MASTER_JOINTS[axis] if master is None else master
    joints = anatomy_spine.level_joints(axis) if joints is None else tuple(joints)
    ids = [model.joint(j).id for j in joints]
    lo, hi = np.degrees(model.jnt_range[model.joint(master).id])
    last, binding = 0.0, ""
    for deg in np.arange(step_deg, 180.0, step_deg):
        v = direction * deg
        if not lo <= v <= hi:
            binding = master
            break
        q = _coupled_qpos(model, couplings, {master: np.radians(v)})
        bad = [
            model.joint(j).name
            for j in ids
            if model.jnt_limited[j]
            and not model.jnt_range[j, 0] - 1e-9
            <= q[model.jnt_qposadr[j]]
            <= model.jnt_range[j, 1] + 1e-9
        ]
        if bad:
            binding = bad[0]
            break
        last = v
    q = _coupled_qpos(model, couplings, {master: np.radians(last)})
    total = sum(q[model.jnt_qposadr[j]] for j in ids)
    return {
        "total_deg": float(np.degrees(total)),
        "master_deg": float(last),
        "binding": binding,
    }


def level_ranges(model: mujoco.MjModel, axis: str) -> dict[str, float]:
    """Range [deg] of every level about *axis* between the two coupled range ends
    of :func:`kinematic_range`."""
    couplings = JointCouplings.from_model(model)
    master = anatomy_spine.MASTER_JOINTS[axis]
    ends = []
    for direction in (1, -1):
        deg = kinematic_range(model, axis, direction)["master_deg"]
        q = _coupled_qpos(model, couplings, {master: np.radians(deg)})
        ends.append(q)
    return {
        lv: float(
            np.degrees(
                abs(
                    ends[0][model.jnt_qposadr[model.joint(j).id]]
                    - ends[1][model.jnt_qposadr[model.joint(j).id]]
                )
            )
        )
        for lv, j in zip(
            ("L1_L2", "L2_L3", "L3_L4", "L4_L5", "L5_S1"),
            anatomy_spine.level_joints(axis),
            strict=True,
        )
    }


def neutral_stiffness(model: mujoco.MjModel, axis: str, moment: float = 1.0) -> float:
    """Secant passive stiffness [N m/deg] about *axis* from the unloaded posture:
    ``2 moment`` over the thorax-to-pelvis rotation between ``-moment`` and
    ``+moment`` (:func:`pure_moment_rotation`: lumbar plus thoracic)."""
    lo = pure_moment_rotation(model, axis, -moment)["trunk"]
    hi = pure_moment_rotation(model, axis, moment)["trunk"]
    return 2.0 * moment / (hi - lo)


def trunk_spec(spec: mujoco.MjSpec, keep: Callable[[str], bool]) -> mujoco.MjSpec:
    """*spec* with the root pinned, every joint whose body fails *keep* welded (with
    its joint equalities and the fixed tendons on it, such as the knee and hip
    capsules), elastic actuators removed and keyframes dropped."""
    out = fp.pinned_root_spec(spec)
    frozen = {j.name for j in out.joints if not keep(j.parent.name)}
    for eq in list(out.equalities):
        if int(eq.type) == int(mujoco.mjtEq.mjEQ_JOINT) and (
            eq.name1 in frozen or eq.name2 in frozen
        ):
            out.delete(eq)
    for t in list(out.tendons):
        if any(
            int(w.type) == int(mujoco.mjtWrap.mjWRAP_JOINT) and w.target.name in frozen
            for w in t.path
        ):
            out.delete(t)
    for j in list(out.joints):
        if j.name in frozen:
            out.delete(j)
    model = out.copy().compile()
    elastic = {
        model.actuator(a).name for a in np.flatnonzero(em.elastic_actuator_mask(model))
    }
    for act in list(out.actuators):
        if act.name in elastic:
            out.delete(act)
    return out


def is_trunk_body(name: str) -> bool:
    """Bodies whose joints the trunk probes keep: lumbar and thoracic vertebrae,
    abdomen, thorax halves and the lumbar wrap body."""
    return name.startswith(("lumbar", "thoracic")) or name in (
        "Abdomen",
        "torso",
        "thorax_lower",
        "LB_wrap",
    )


def pure_moment_rotation(
    model: mujoco.MjModel,
    axis: str,
    moment: float,
    *,
    duration: float = 3.0,
    damping: float = 20.0,
) -> dict[str, float]:
    """Passive lumbar rotation under a pure moment on the torso, gravity off, muscles at rest.

    Contacts are off: in a :func:`trunk_spec` model the arms are welded to the
    torso at their rest pose, and in lateral bending and axial rotation the
    forearm meets the thigh, which then carries the moment.

    Args:
        model: A :func:`trunk_spec` model (copied, not edited).
        axis: ``"FE"``, ``"LB"`` or ``"AR"``.
        moment: Moment about the torso-frame axis of *axis* [N m] (+FE extension).
        duration: Simulated time [s].
        damping: Added damping of every dof [N m s/rad], to settle.

    Returns:
        Total lumbar rotation and every level's rotation about *axis* [deg], the
        total thoracic rotation (``thoracic``, 0 without a thoracic spine) and
        their sum (``trunk``), and the final speed ``max |qvel|`` [rad/s]. Muscle
        passive forces move the unloaded spine off ``qpos0``: compare against
        ``moment=0``.
    """
    from myosuite.core.fullbody_v2 import thoracic_spine  # noqa: PLC0415

    m = model.__copy__()
    m.opt.gravity[:] = 0.0
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    m.dof_damping[:] += damping
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    torso = m.body("torso").id
    axis_local = np.asarray(anatomy_spine.AXIS_VECTORS[axis], dtype=float)
    for _ in range(int(duration / m.opt.timestep)):
        d.xfrc_applied[torso, 3:] = d.xmat[torso].reshape(3, 3) @ axis_local * moment
        mujoco.mj_step(m, d)
    out = {
        lv: float(
            np.degrees(
                d.qpos[m.jnt_qposadr[m.joint(anatomy_spine.level_joint(lv, axis)).id]]
            )
        )
        for lv in ("L1_L2", "L2_L3", "L3_L4", "L4_L5", "L5_S1")
    }
    out["total"] = float(np.degrees(anatomy_spine.total_angle(m, d.qpos, axis)))
    out["thoracic"] = (
        float(np.degrees(thoracic_spine.total_angle(m, d.qpos, axis)))
        if thoracic_spine.has_thoracic_spine(m)
        else 0.0
    )
    out["trunk"] = out["total"] + out["thoracic"]
    out["speed"] = float(np.abs(d.qvel).max())
    return out


@dataclasses.dataclass(frozen=True)
class LoadCase:
    """A static posture for :func:`lumbar_load`.

    Attributes:
        name: Label.
        lumbar_flexion_deg: Total lumbar flexion on the model's rhythm [deg].
        pelvic_tilt_deg: Forward pelvic tilt [deg], emulated by tilting gravity.
        hand_load_kg: Mass held, split between the two hands.
        abdominal_floor: Minimum activation of the abdominal muscles.
        thoracic_flexion_deg: Total thoracic flexion on the model's rhythm [deg]
            (needs a thoracic spine).
    """

    name: str
    lumbar_flexion_deg: float = 0.0
    pelvic_tilt_deg: float = 0.0
    hand_load_kg: float = 0.0
    abdominal_floor: float = 0.0
    thoracic_flexion_deg: float = 0.0


ABDOMINAL = r"^(rect_abd|EO\d|IO\d)_[rl]$"
LONG_ERECTORS = r"^(IL_|LTp)"
"""Iliocostalis and longissimus fascicles."""


def hang_arms(
    spec: mujoco.MjSpec, thorax_deg: float, elbow_deg: float = 10.0
) -> mujoco.MjSpec:
    """A copy of *spec* whose arms hang down when the thorax leans forward by *thorax_deg*.

    :func:`trunk_spec` welds the arms at their body frames. This sets those frames
    to the pose with the shoulders flexed by *thorax_deg* against the thorax.

    Args:
        spec: Built full-body spec (not edited).
        thorax_deg: Forward inclination of the thorax [deg].
        elbow_deg: Elbow flexion [deg].
    """
    out = spec.copy()
    model = spec.copy().compile()
    data = mujoco.MjData(model)
    pose = {"elv_angle": 90.0, "shoulder_elv": thorax_deg, "elbow_flexion": elbow_deg}
    for side in ("r", "l"):
        for name, deg in pose.items():
            adr = model.jnt_qposadr[model.joint(f"{name}_{side}").id]
            data.qpos[adr] = np.radians(deg)
    project_joint_couplings(JointCouplings.from_model(model), data.qpos)
    mujoco.mj_kinematics(model, data)
    for b in range(1, model.nbody):
        p = model.body_parentid[b]
        pos = data.xmat[p].reshape(3, 3).T @ (data.xpos[b] - data.xpos[p])
        inverse, quat = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(inverse, data.xquat[p])
        mujoco.mju_mulQuat(quat, inverse, data.xquat[b])
        turned = abs(quat @ model.body_quat[b]) < 1.0 - 1e-9
        if turned or not np.allclose(pos, model.body_pos[b], atol=1e-7):
            body = out.body(model.body(b).name)
            body.pos, body.quat = pos, quat
    return out


def flexed_qpos(model: mujoco.MjModel, flexion_deg: float) -> np.ndarray:
    """``qpos0`` with total lumbar flexion *flexion_deg* [deg] on the model's rhythm.

    The levels take :func:`~myosuite.core.fullbody_v2.anatomy_spine.rhythm_pose`;
    where couplings drive them from the L5-S1 hinge, that hinge is scaled until
    the coupled total equals the request.
    """
    couplings = JointCouplings.from_model(model)
    target = -np.radians(flexion_deg)
    q = anatomy_spine.rhythm_qpos(model, "FE", target)
    project_joint_couplings(couplings, q)
    total = anatomy_spine.total_angle(model, q, "FE")
    if abs(target) > 0 and abs(total - target) > 1e-9:
        adr = model.jnt_qposadr[model.joint(anatomy_spine.MASTER_JOINTS["FE"]).id]
        q[adr] *= target / total
        project_joint_couplings(couplings, q)
    return q


def lumbar_load(
    model: mujoco.MjModel,
    case: LoadCase,
    *,
    reserve_fraction: float = 0.005,
    cut: str = "jrf_l4_l5",
) -> dict[str, float]:
    """L4-L5 joint contact force by static optimisation of a :func:`trunk_spec` model.

    The pelvis is fixed; gravity is rotated by the pelvic tilt about the pelvis's
    lateral axis; the hand load acts at the hand bodies' centres of mass. The
    solution's activations and reserves are applied and the cut's force sensor
    read after ``mj_forward``.

    Returns:
        ``compression_n`` (+y of the cut frame), ``shear_n`` (x), activation sum
        of squares, the largest activation and |reserve| [N m], ``max |qacc|``, and
        ``erector_activation``, the peak-force-weighted mean activation of the
        :data:`LONG_ERECTORS` crossing L2-L3.
    """
    import re  # noqa: PLC0415

    from myosuite.biomechanics.static_optimization import (  # noqa: PLC0415
        StaticOptimizationConfig,
        StaticOptimizer,
    )

    m = model.__copy__()
    g = 9.81
    tilt = np.radians(case.pelvic_tilt_deg)
    # A forward pelvic tilt (rotation -tilt about the pelvis's +z) is gravity
    # rotated by +tilt about that axis with the pelvis held.
    d0 = mujoco.MjData(m)
    mujoco.mj_forward(m, d0)
    rp = d0.xmat[m.body("pelvis").id].reshape(3, 3)
    c, s = np.cos(tilt), np.sin(tilt)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    m.opt.gravity[:] = rp @ rot @ rp.T @ np.array([0.0, 0.0, -g])
    rx = re.compile(ABDOMINAL)
    floor = np.array(
        [
            case.abdominal_floor if rx.match(m.actuator(a).name) else 0.0
            for a in range(m.nu)
        ]
    )
    q = flexed_qpos(m, case.lumbar_flexion_deg)
    if case.thoracic_flexion_deg:
        from myosuite.core.fullbody_v2 import thoracic_spine  # noqa: PLC0415

        thoracic = -np.radians(case.thoracic_flexion_deg)
        q = thoracic_spine.rhythm_qpos(m, "FE", thoracic, q)
        project_joint_couplings(JointCouplings.from_model(m), q)
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    segs = fp.body_segments(m)
    hands = [
        max((m.body(n).id for n in segs[side]), key=lambda b: m.body_mass[b])
        for side in ("hand_r", "hand_l")
    ]
    weight = np.array(m.opt.gravity) * case.hand_load_kg / len(hands)
    qfrc_ext = np.zeros(m.nv)
    for b in hands:
        d.xfrc_applied[b, :3] = weight
        mujoco.mj_applyFT(m, d, weight, np.zeros(3), d.xipos[b], b, qfrc_ext)
    xfrc = d.xfrc_applied.copy()
    so = StaticOptimizer(
        m, StaticOptimizationConfig(reserve_fraction=reserve_fraction, on_failure="nan")
    )
    res = so.solve(
        q, np.zeros(m.nv), np.zeros(m.nv), external_qfrc=qfrc_ext, min_activation=floor
    )
    d = mujoco.MjData(m)
    d.qpos[:] = q
    d.xfrc_applied[:] = xfrc
    d.qfrc_applied[:] = res.reserve
    for a in range(m.nu):
        if m.actuator_actadr[a] >= 0:
            d.act[m.actuator_actadr[a]] = res.activation[a]
        else:
            d.ctrl[a] = res.activation[a]
    mujoco.mj_forward(m, d)
    adr = m.sensor_adr[_force_sensor(m, cut)]
    force = d.sensordata[adr : adr + 3]
    arms = moment_arms(m, anatomy_spine.level_joint("L2_L3", "FE"), q)
    erectors = [
        a
        for a in range(m.nu)
        if abs(arms[a]) > 1e-3 and re.match(LONG_ERECTORS, m.actuator(a).name)
    ]
    peak = np.array([fp.peak_isometric_force(m, a) for a in erectors])
    return {
        "erector_activation": float(peak @ res.activation[erectors] / peak.sum()),
        "compression_n": float(force[1]),
        "shear_n": float(force[0]),
        "lateral_n": float(force[2]),
        "activation_ss": float(np.sum(res.activation**2)),
        "max_activation": float(np.max(res.activation)),
        "max_reserve_nm": float(np.max(np.abs(res.reserve))),
        "max_qacc": float(np.max(np.abs(d.qacc))),
        "status": str(res.status),
        "total_flexion_deg": float(-np.degrees(anatomy_spine.total_angle(m, q, "FE"))),
    }


def _force_sensor(model: mujoco.MjModel, cut: str) -> int:
    for i in range(model.nsensor):
        if model.sensor(i).name.startswith(cut) and (
            model.sensor_type[i] == mujoco.mjtSensor.mjSENS_FORCE
        ):
            return i
    raise KeyError(f"no force sensor for {cut!r}")


def segment_mass(model: mujoco.MjModel) -> dict[str, float]:
    """Trunk and head-neck mass fractions and the trunk centre of mass.

    Segments are those of :func:`~myosuite.biomechanics.fullbody_parity.body_segments`.
    The centre of mass is relative to the lumbar1 origin, in the pelvis frame [m].
    """
    segs = fp.body_segments(model)
    trunk, head_neck = segs["trunk"], segs.get("head_neck", ())
    total = float(model.body_mass.sum())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = [model.body(n).id for n in trunk]
    mass = model.body_mass[ids]
    com = (mass[:, None] * data.xipos[ids]).sum(0) / mass.sum()
    pelvis = data.xmat[model.body("pelvis").id].reshape(3, 3)
    rel = pelvis.T @ (com - data.xpos[model.body("lumbar1").id])
    return {
        "trunk_fraction": float(mass.sum() / total),
        "head_neck_fraction": float(
            sum(model.body_mass[model.body(n).id] for n in head_neck) / total
        ),
        "trunk_kg": float(mass.sum()),
        "body_kg": total,
        "trunk_com_anterior_of_l1_m": float(rel[0]),
        "trunk_com_superior_of_l1_m": float(rel[1]),
    }


NECK_DIRECTIONS = ("extension", "flexion", "lateral_bending", "axial_rotation")


CATENACCIO2017 = (
    "Catenaccio, Mu, Kaplan, Fleysher, Kim, Bachrach, Zughaft Sears, Jaspan, "
    "Caccese, Kim, Wagshul, Stewart, Lipton & Lipton 2017, PM&R, "
    "doi:10.1016/j.pmrj.2017.01.005, Table 2"
)
NECK_FORCE_N: Mapping[str, tuple[Reference, tuple[float, float]]] = {
    "extension": (
        Reference(
            CATENACCIO2017, "84 men, 18-35 y, peak of 3", 223.6, 69.2, "N", "gating"
        ),
        (78.6, 1.768),
    ),
    "flexion": (
        Reference(
            CATENACCIO2017, "84 men, 18-35 y, peak of 3", 147.3, 37.9, "N", "gating"
        ),
        (78.6, 1.768),
    ),
    "lateral_bending": (
        Reference(
            CATENACCIO2017,
            "84 men, 18-35 y, peak of 3, right lateral flexion",
            136.0,
            55.7,
            "N",
            "gating",
            "left 136.5 +/- 51.2",
        ),
        (78.6, 1.768),
    ),
}
"""Peak isometric neck force [N] on a fixed-frame dynamometer, seated, belts below
the axillae and at the waist, arms abducted 90 deg, head neutral; the pad on the
occipital protuberance (extension), above the eyebrows (flexion) or above the ear
(lateral flexion). Scaled to :data:`REFERENCE_PERSON` by body mass (a moment scaled by
``m h`` over a lever proportional to ``h``)."""

CATENACCIO_PADS_M: Mapping[str, tuple[float, float, float]] = {
    "extension": (-0.080, 0.045, 0.0),
    "flexion": (0.082, 0.075, 0.0),
    "lateral_bending": (-0.010, 0.075, 0.068),
}
"""Pad points in the skull frame (origin at C0-C1, x anterior, y up, z right) [m],
read off the skull mesh: the posterior midline at the level of the mandibular
condyles' top (external occipital protuberance), the anterior midline 2.5 cm above
the brow ridge's most anterior point (above the eyebrows), and the lateral surface
3 cm above the condyles (above the ear). Estimated landmarks: a 2 cm error in
height changes the force by about 10 %."""


def neck_strength(
    model: mujoco.MjModel,
    direction: str,
    *,
    gravity: bool = False,
    point: tuple[float, float, float] | None = None,
) -> dict[str, float | dict[str, float]]:
    """Maximal moment at C7-T1 the neck muscles hold against a head load of Vasavada 2001's form.

    The torso is fixed and the head carries the load the subjects pushed against:
    a horizontal force whose moment falls linearly from C7-T1 to the skull-C1 level
    with Vasavada's slope (:data:`NECK_LOAD_SLOPE`), so it acts at ``D / b`` above
    C7-T1 for a C7-T1 to C0-C1 height ``D``; axial rotation is a pure couple. A
    linear programme finds the largest load for which neck activations in
    ``[0, 1]`` balance it about every neck coordinate (the generalized forces
    projected on the coupling vectors, where the joint equalities do no work), at
    ``qpos0`` and zero velocity. Unlike :func:`joint_moments` about the C7-T1
    hinge alone, every level the load turns must be held.

    Args:
        model: Model with the muscled neck (``enable_neck``).
        direction: One of :data:`NECK_DIRECTIONS` (bending to the right).
        gravity: Include the head and neck weight.
        point: Load point in the skull frame [m] (e.g. :data:`CATENACCIO_PADS_M`)
            instead of Vasavada's height; the load stays horizontal.

    Returns:
        ``moment_nm`` at C7-T1, ``force_n`` (the couple for axial rotation),
        ``height_m`` of the load above C7-T1, the largest coordinate-torque
        ``residual_nm`` of the solution and the neck muscles' ``activation``.
    """
    from scipy.optimize import linprog  # noqa: PLC0415

    from myosuite.core.fullbody_v2 import anatomy_midfoot_neck as amn  # noqa: PLC0415
    from myosuite.core.fullbody_v2.data.neck_params import (  # noqa: PLC0415
        COORDINATES,
    )

    m = model.__copy__()
    if not gravity:
        m.opt.gravity[:] = 0.0
    q = m.qpos0.copy()
    mus = amn.neck_muscles(m)
    tension1 = -muscle_force(m, q, 1.0)[mus]
    tension0 = -muscle_force(m, q, 0.0)[mus]
    v = np.array([amn.neck_coupling_vector(m, c) for c in COORDINATES])
    arm = -(actuator_moment(m, q)[mus] @ v.T).T
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    frame = d.xmat[m.body("torso").id].reshape(3, 3)
    head = m.body("head").id

    def centre(joint: str) -> np.ndarray:
        j = m.joint(joint).id
        b = m.jnt_bodyid[j]
        return d.xpos[b] + d.xmat[b].reshape(3, 3) @ m.jnt_pos[j]

    c7 = centre("C7_T1_FE")
    if direction == "axial_rotation":
        height = 0.0
        rot = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, np.zeros((3, m.nv)), rot, head)
        load = v @ (rot.T @ -frame[:, 1])
    else:
        if point is None:
            height = (
                float((centre("C0_C1_FE") - c7) @ frame[:, 1])
                / NECK_LOAD_SLOPE[direction]
            )
            at = c7 + height * frame[:, 1]
        else:
            at = d.xpos[head] + d.xmat[head].reshape(3, 3) @ np.asarray(point)
            height = float((at - c7) @ frame[:, 1])
        push = {"extension": -frame[:, 0], "flexion": frame[:, 0]}.get(
            direction, frame[:, 2]
        )
        jac = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jac, None, at, head)
        load = v @ (jac.T @ -push)
    a_eq = np.hstack([arm * (tension1 - tension0)[None, :], load[:, None]])
    b_eq = v @ d.qfrc_bias - arm @ tension0 - v @ d.qfrc_passive
    cost = np.zeros(len(mus) + 1)
    cost[-1] = -1.0
    lp = linprog(
        cost,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=[(0.0, 1.0)] * len(mus) + [(0.0, None)],
        method="highs",
    )
    if lp.status != 0:
        raise RuntimeError(f"neck_strength {direction}: {lp.message}")
    force = float(lp.x[-1])
    return {
        "moment_nm": force * height if height else force,
        "force_n": force,
        "height_m": height,
        "residual_nm": float(np.abs(a_eq @ lp.x - b_eq).max()),
        "activation": dict(zip((m.actuator(a).name for a in mus), lp.x[:-1])),
    }


def present(model: mujoco.MjModel, names: Iterable[str]) -> list[str]:
    """The *names* that are actuators of *model*."""
    have = {model.actuator(a).name for a in range(model.nu)}
    return [n for n in names if n in have]
