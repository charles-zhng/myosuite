# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Holding the trunk bent forward: human measurements, limits and the measured posture.

Every reference is a published summary value graded ``"gating"`` when at least two
independent measurements agree or one large-sample norm exists, otherwise
``"informational"``. *note* says how a value was accessed when not from the paper itself.

* :data:`PRESSURE_RATIO`: lumbar disc *pressure* bent forward over standing, hands
  empty. Pressure is not force. A pure flexion moment on cadaver L3-L5 segments, which
  joint springs balance without compression, raises the pressure by 0.007-0.04 MPa per
  N m (Rohlmann 2001, Schmoelz 2006, Wilke 1996 and Heuer 2007, tabulated in Wilke et
  al. 2020, Front Bioeng Biotechnol 8:614, Table 2). With about 5 N m at L4-L5 and 0.5 MPa
  standing, a pressure ratio of 2 at 40 deg corresponds to about 1.8 (1.6-1.9) in net
  joint force. This estimate is a note, not a limit.
* :data:`ERECTOR_SHARE`: surface EMG of the erector spinae in percent of a maximal
  voluntary contraction, read as a share of maximal force and compared with
  ``erector_activation`` of :func:`~myosuite.biomechanics.trunk_neck_refs.lumbar_load`.
* :data:`SILENCE_LUMBAR`: lumbar flexion at which the erector spinae fall silent.
* :data:`FULL_FLEXION`: how full flexion divides between pelvis, lumbar and thoracic
  spine; :func:`measured_split` interpolates it.
"""

from __future__ import annotations

from collections.abc import Mapping

import mujoco

from myosuite.biomechanics.trunk_neck_refs import (
    FLEXED_RATIO_MIN,
    LoadCase,
    Reference,
    hang_arms,
    is_trunk_body,
    lumbar_load,
    trunk_spec,
)

_VIA_REVIEW = "via Roman-Liu et al. 2023, PeerJ 11:e16176, Table 2"
_VIA_HAYATI = "read off Hayati et al. 2026, Sci Rep, doi:10.1038/s41598-026-58215-5"

NACHEMSON1966 = "Nachemson 1966"
NACHEMSON1970 = "Nachemson & Elfstrom 1970"
NACHEMSON1981 = "Nachemson 1981, Spine 6:93"
ANDERSSON1977 = (
    "Andersson, Ortengren & Nachemson 1977, Clin Orthop, "
    "doi:10.1097/00003086-197711000-00018"
)
WILKE1999 = "Wilke, Neef, Caimi, Hoogland & Claes 1999, Spine 24:755"
TAKAHASHI2006 = "Takahashi, Kikuchi, Sato & Sato 2006, Spine 31:18"
SATO1999 = "Sato, Kikuchi & Yonezawa 1999, Spine 24:2468"

PRESSURE_RATIO: Mapping[float, tuple[Reference, ...]] = {
    10.0: (
        Reference(WILKE1999, "1 man, 70 kg, L4-L5", 1.2, None, "-", note=_VIA_REVIEW),
        Reference(TAKAHASHI2006, "3 young men", 2.0, None, "-", note=_VIA_HAYATI),
    ),
    20.0: (
        Reference(WILKE1999, "1 man, 70 kg, L4-L5", 1.6, None, "-", note=_VIA_REVIEW),
        Reference(TAKAHASHI2006, "3 young men", 3.0, None, "-", note=_VIA_HAYATI),
        Reference(NACHEMSON1966, "6 adults", 1.5, 0.02, "-", note=_VIA_REVIEW),
        Reference(NACHEMSON1981, "1 adult, 70 kg", 1.2, None, "-", note=_VIA_REVIEW),
    ),
    30.0: (
        Reference(NACHEMSON1970, "6 adults", 2.09, 0.08, "-", "gating", _VIA_REVIEW),
        Reference(ANDERSSON1977, "4 adults", 1.60, 0.50, "-", "gating", _VIA_REVIEW),
        Reference(
            WILKE1999, "1 man, 70 kg, L4-L5", 1.9, None, "-", "gating", _VIA_REVIEW
        ),
        Reference(TAKAHASHI2006, "3 young men", 3.6, None, "-", "gating", _VIA_HAYATI),
    ),
    40.0: (
        Reference(
            NACHEMSON1981, "1 adult, 70 kg", 2.0, None, "-", "gating", _VIA_REVIEW
        ),
        Reference(
            WILKE1999,
            "1 man, 70 kg, L4-L5, 36 deg",
            2.16,
            None,
            "-",
            "gating",
            _VIA_REVIEW,
        ),
        Reference(
            SATO1999,
            "8 healthy adults and 28 patients, L4-L5, standing flexion, angle not read",
            2.67,
            0.73,
            "-",
            "gating",
            _VIA_REVIEW,
        ),
    ),
}
"""Trunk inclination [deg] -> disc pressure over the standing value, held, hands empty."""

PRESSURE_RATIO_LIMITS: Mapping[float, tuple[float, float]] = {
    30.0: (1.6, 3.6),
    40.0: (FLEXED_RATIO_MIN, float("inf")),
}
"""Gating limits at 30 deg (range of the four studies) and 36-40 deg of inclination."""

CHEN2024 = "Chen & Liao 2024, Bioengineering 11:736, Fig. 4"
CHEN2020 = "Chen, Hu, Chuan, Wang & Chen 2020, Appl Sci 10:5967, Table 5"
_CHEN2024_SAMPLE = (
    "32 men, 21.6 yr, 67.5 kg, lumbar erector spinae, held, hips above the ankles, "
    "arms crossed on the chest, angle of the shoulder-hip line"
)

ERECTOR_SHARE: Mapping[str, tuple[Reference, ...]] = {
    "standing": (
        Reference(
            "Hayati et al. 2026, Sci Rep, doi:10.1038/s41598-026-58215-5, Fig. 5",
            "20 adults without back pain, longissimus, standing upright",
            4.0,
            2.0,
            "%",
            "gating",
            "read off the plot",
        ),
        Reference(
            CHEN2024, _CHEN2024_SAMPLE, 4.1, None, "%", "gating", "read off the plot"
        ),
    ),
    "40 deg": (
        Reference(
            "Baer et al. 2024, Hum Factors, doi:10.1177/00187208211073192, Table 3",
            "36 men, 25.9 yr, 73.5 kg, erector spinae at L1, T10 inclined 39.4 +/- 3.7 "
            "deg for 90 s, sorting screws",
            12.74,
            5.2,
            "%",
            "gating",
            "median; SD from the interquartile range 7.02",
        ),
        Reference(
            "Bosch et al. 2016, Appl Ergon, doi:10.1016/j.apergo.2015.12.003",
            "18 adults, low back, forward-bent assembly work",
            9.7,
            None,
            "%",
            "gating",
            "derived from Baer 2024's quotation (36 % is 3.5 % of maximum)",
        ),
        Reference(
            CHEN2024,
            _CHEN2024_SAMPLE,
            10.1,
            None,
            "%",
            "gating",
            "interpolated between 30 and 45 deg",
        ),
    ),
}
"""Lumbar erector spinae activity, share of a maximal voluntary contraction [%]."""

ERECTOR_SHARE_LIMITS: Mapping[str, tuple[float, float]] = {
    "standing": (0.0, 0.08),
    "40 deg": (0.023, 0.231),
    "full flexion": (0.0, 0.05),
}
"""Gating limits as fractions: Hayati's mean + 2 SD; Baer's median +/- 2 SD; and in
full flexion silence, with a chosen threshold of 5 %."""

CHEN2024_LUMBAR_PCT: Mapping[float, float] = {
    0.0: 4.1,
    15.0: 6.8,
    30.0: 9.2,
    45.0: 10.6,
    60.0: 7.2,
    75.0: 6.4,
    90.0: 4.9,
}
"""Chen & Liao 2024, mean of the two flexibility groups with hips above the ankles, read
off Fig. 4 (informational: one laboratory; residual SD 3.0 points)."""

CHEN2020_THORACIC_PCT: Mapping[float, tuple[float, float]] = {
    0.0: (5.1, 1.5),
    15.0: (6.0, 2.3),
    30.0: (7.6, 3.6),
    45.0: (8.3, 3.1),
    60.0: (9.7, 3.6),
    75.0: (8.4, 3.3),
    90.0: (6.5, 2.9),
}
"""Thoracic erector spinae, mean and SD, 40 healthy men (:data:`CHEN2020`; informational:
the same laboratory as Chen & Liao 2024, electrode level not stated)."""

SILENCE_LUMBAR: tuple[Reference, ...] = (
    Reference(
        "Kippers & Parker 1984, Spine 9:740",
        "40 adults, trunk flexion from standing",
        48.0,
        6.0,
        "deg",
        "gating",
        "abstract; 89 % of the largest vertebral flexion",
    ),
    Reference(
        "Zhang et al. 2024, Front Bioeng Biotechnol, doi:10.3389/fbioe.2024.1388229",
        "40 adults without back pain, full flexion from standing",
        51.0,
        16.0,
        "deg",
        "gating",
    ),
)
"""Lumbar flexion at the onset of myoelectric silence."""

SILENCE_LUMBAR_LIMITS_DEG = (36.0, 60.0)
"""Gating limits of the onset: Kippers & Parker's mean +/- 2 SD."""

HAJIBOZORGI2016 = "Hajibozorgi & Arjmand 2016, J Biomech 49:913 (abstract)"
_FULL_SAMPLE = "40 adults, standing, full forward flexion, skin inertial sensors"
FULL_FLEXION: Mapping[str, Reference] = {
    part: Reference(HAJIBOZORGI2016, _FULL_SAMPLE, mean, sd, "deg", "gating")
    for part, mean, sd in (
        ("t1", 118.4, 13.9),
        ("lumbar", 50.2, 7.0),
        ("thoracic", 20.5, 6.5),
        ("pelvis", 47.8, 6.9),
    )
}
"""T1 inclination in full flexion and its parts. Tafazzol et al. 2014 (Clin Biomech,
doi:10.1016/j.clinbiomech.2013.10.021, 8 men) agree: thorax 121, lumbar 60, pelvis 53 deg."""

LUMBAR_SHARE_UPRIGHT = 0.60
"""Lumbar share of the first degrees of bending (:data:`HAJIBOZORGI2016`: from about 60 to
42 %, with a nearly constant thoracic share)."""


def measured_split(t1_deg: float) -> tuple[float, float, float]:
    """``(lumbar, thoracic, pelvis)`` flexion [deg] at a T1 inclination of *t1_deg*.

    The lumbar share falls linearly from :data:`LUMBAR_SHARE_UPRIGHT` to its value in full
    flexion, the thoracic share is constant, and the pelvis takes the rest.
    """
    full = FULL_FLEXION["t1"].mean
    end = FULL_FLEXION["lumbar"].mean / full
    share = LUMBAR_SHARE_UPRIGHT + (end - LUMBAR_SHARE_UPRIGHT) * t1_deg / full
    lumbar = share * t1_deg
    thoracic = FULL_FLEXION["thoracic"].mean / full * t1_deg
    return lumbar, thoracic, t1_deg - lumbar - thoracic


def held_bend(spec: mujoco.MjSpec, t1_deg: float) -> dict[str, float]:
    """Least-effort L4-L5 load and erector activation holding T1 inclined by *t1_deg*.

    The spine and pelvis take :func:`measured_split`'s posture and the arms hang down.

    Args:
        spec: Built full-body spec with a thoracic spine and joint-load sensors
            (``enable_jrf_sensors``); not edited.
        t1_deg: Forward inclination of T1 [deg]; 0 is standing.

    Returns:
        What :func:`~myosuite.biomechanics.trunk_neck_refs.lumbar_load` returns.
    """
    lumbar, thoracic, pelvis = measured_split(t1_deg)
    model = trunk_spec(hang_arms(spec, t1_deg), is_trunk_body).compile()
    case = LoadCase(f"T1 {t1_deg:g} deg", lumbar, pelvis, thoracic_flexion_deg=thoracic)
    return lumbar_load(model, case)
