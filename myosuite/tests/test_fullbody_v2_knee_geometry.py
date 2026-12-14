"""Gastrocnemius knee moment arms of the v2 bodies against measured moment arms.

Sources (knee flexion moment arm, mm):

* Chen & Franklin 2025 (Ann Biomed Eng 53:1757; data doi:10.6084/m9.figshare.26018563, CC BY 4.0),
  the compilation's medial and lateral gastrocnemius curves: Buford et al. 1997 (IEEE Trans Rehabil
  Eng 5:367; tendon excursion, 15 cadaver knees), Spoor & van Leeuwen 1992 (tendon excursion and
  centre of rotation, cadavers) and Wretenberg et al. 1996 (MRI, young men and women). Three
  independent studies cover 10-60 deg, so the per-angle range of their curves gates.
* At full extension only Wretenberg covers 0 deg; there the bound is the range Cleather, Southgate &
  Bull 2015 (J Theor Biol 365:217, Table 2) tabulate for Buford, Visser et al. 1990 and Wretenberg,
  12-42 mm (as in ``test_fullbody_v2_calf_anatomy.py``).

Achilles moment arm bounds are those of ``test_fullbody_v2_calf_anatomy.py`` (Holzer et al. 2020's
fits of four studies).
"""

from __future__ import annotations

import dataclasses
from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

KNEE = "Knee extension(-)/flexion(+)"
ANKLE = "Ankle plantar(-)/dorsi(+)flexion"
HEADS = {"gasmed": "Gastrocnemius medialis", "gaslat": "Gastrocnemius lateralis"}
BODIES = ("elastic", "calf_elastic_toe")
FIX = False
"""Whether the bodies under test have ``fix_gastrocnemius_condyles``."""

GASTROC_KNEE_ARM_AT_EXTENSION_MM = (12.0, 42.0)
"""Smallest and largest gastrocnemius knee flexion moment arm of Buford, Visser and Wretenberg [mm]."""
GATED_KNEE_DEG = np.arange(10.0, 61.0, 10.0)
"""Knee angles covered by all three studies' curves [deg]."""
ACHILLES_ARM_MM = {-20.0: (35.9, 56.4), 0.0: (35.3, 52.6), 10.0: (34.8, 49.2)}
"""Ankle angle [deg, dorsiflexion +] -> smallest and largest Achilles moment arm of the sources [mm]."""


def _config(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant,
    )

    if body == "elastic":
        cfg = FullbodyV2SpecConfig(enable_elastic_muscles=True)
    else:
        cfg = dataclasses.replace(
            strength_variant("ref_male_calf_elastic"),
            fix_toe_range=True,
            fix_windlass_pulley=True,
        )
    return dataclasses.replace(cfg, fix_gastrocnemius_condyles=True) if FIX else cfg


@cache
def _probe(body: str):  # noqa: ANN202
    from myosuite.biomechanics import moment_arm_refs as mar  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    return mar.MomentArmProbe(em.compile_spec(build_fullbody_v2_spec(_config(body))))


@cache
def _measured(head: str) -> dict[str, np.ndarray]:
    """Per study, the measured curve(s) of *head* interpolated on :data:`GATED_KNEE_DEG`."""
    from myosuite.biomechanics import moment_arm_refs as mar  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import (  # noqa: PLC0415
        biomech_refs_root,
    )

    out: dict[str, list[np.ndarray]] = {}
    for c in mar.load_measured_curves(biomech_refs_root() / mar.CHEN2025_CSV):
        if c.muscle != HEADS[head] or c.primary_dof != KNEE or c.swept != "primary":
            continue
        x, idx = np.unique(c.primary_deg, return_index=True)
        y = np.where(
            (GATED_KNEE_DEG >= x[0]) & (GATED_KNEE_DEG <= x[-1]),
            np.interp(GATED_KNEE_DEG, x, c.value_mm[idx]),
            np.nan,
        )
        out.setdefault(c.reference, []).append(y)
    return {k: np.vstack(v) for k, v in out.items()}


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("head", sorted(HEADS))
def test_gastrocnemius_knee_arm_at_extension_within_published_range(
    body: str, head: str
) -> None:
    r = float(_probe(body).moment_arms((head,), KNEE, np.array([0.0]))[0, 0])
    lo, hi = GASTROC_KNEE_ARM_AT_EXTENSION_MM
    assert lo <= r <= hi, (body, head, round(r, 1))


@pytest.mark.biomech_refs("moment_arms/chen2025/chen2025_moment_arms_long.csv")
@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("head", sorted(HEADS))
def test_gastrocnemius_knee_arm_within_the_measured_studies(
    body: str, head: str
) -> None:
    """At 10-60 deg the arm lies within the range of Buford, Spoor & van Leeuwen and Wretenberg."""
    studies = _measured(head)
    assert len(studies) >= 3
    vals = np.vstack(list(studies.values()))
    lo, hi = np.nanmin(vals, axis=0), np.nanmax(vals, axis=0)
    r = _probe(body).moment_arms((head,), KNEE, GATED_KNEE_DEG)[:, 0]
    out = (r < lo) | (r > hi)
    assert not out.any(), {
        float(a): (round(float(m), 1), round(float(a_lo), 1), round(float(a_hi), 1))
        for a, m, a_lo, a_hi in zip(GATED_KNEE_DEG[out], r[out], lo[out], hi[out])
    }


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("head", sorted(HEADS))
@pytest.mark.parametrize("ankle_deg", sorted(ACHILLES_ARM_MM))
def test_gastrocnemius_ankle_arm_within_measured_achilles_arm(
    body: str, head: str, ankle_deg: float
) -> None:
    r = -float(_probe(body).moment_arms((head,), ANKLE, np.array([ankle_deg]))[0, 0])
    lo, hi = ACHILLES_ARM_MM[ankle_deg]
    assert lo <= r <= hi, (body, head, ankle_deg, round(r, 1))
