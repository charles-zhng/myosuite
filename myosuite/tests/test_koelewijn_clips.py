# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Clips fitted to the Koelewijn et al. 2019 level walking trials, against van der Zee's checks.

The clips are fitted by ``scripts/mimic/retarget_koelewijn_markers.py`` on each
subject's scaled ``myofullbody_v2`` body. The limits are those of
``test_vdz_floor.py`` and ``test_vdz_clip_kinetics.py``:

* over 20-80 % of each plate stance the median lowest foot point lies within the
  contact's soft-start depth of the belt; over 20-80 % of each swing the part of the
  foot the foot markers place lies above it and the toes, lifted onto it by the fit
  where they would reach below it, not below it;
  stance MTP dorsiflexion stays within the walking population's mean + 2 SD;
* over 15-25 % of the cycle the implied fore-aft force lies within the subject's
  per-stride plate range;
* over 35-50 % the knee and ankle moments lie within the range of the subject means
  of the walking populations (1.3 m/s: Scherpereel 2023 at 1.2 m/s and van der Zee
  2022 at 1.25 m/s; 0.8 m/s: van der Zee's trial nearest 0.8 m/s);
* 95 % of the single-support centre of pressure lies inside the foot;
* the clip moves at the nominal speed within 3 %, its stance feet sliding no more than
  the foot markers (heel, fifth metatarsal, lateral malleolus) do;
* marker residuals stay under 20 mm RMS and 40 mm at the 99th percentile.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.tier2

ROOT = Path(__file__).resolve().parents[2]
DATA = ("gait/koelewijn2019/raw", "gait/koelewijn2019/archives")
POPULATIONS = (
    "gait/scherpereel2023",
    "gait/vanderzee2022/five_strides",
    "gait/vanderzee2022/data",
)
CLIPS = ((7, 1), (7, 2), (12, 1), (12, 2))
SIDES = ("r", "l")
WINDOW = (35.0, 50.0)
SPEED_TOL = 0.03
MARKER_RMS_MM = 20.0
MARKER_P99_MM = 40.0
COP_INSIDE = 0.95
TOE_DORSIFLEXION_MAX_DEG = 40.2 + 2 * 5.5


def _module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@functools.cache
def _workflow() -> ModuleType:
    return _module(
        "retarget_koelewijn_markers",
        ROOT / "scripts" / "mimic" / "retarget_koelewijn_markers.py",
    )


@functools.cache
def _cache() -> Path:
    env = os.environ.get("MYOSUITE_KOELEWIJN_CLIP_CACHE")
    return Path(env) if env else Path(tempfile.mkdtemp(prefix="koelewijn_clips_"))


@functools.cache
def _fit(subject: int, trial: int) -> Any:
    return _workflow().fit_details(subject, trial, _cache())


@functools.cache
def _report(subject: int, trial: int) -> dict[str, Any]:
    return _workflow().trial_report(_fit(subject, trial), subject, trial)


@functools.cache
def _populations(speed: float) -> dict[str, tuple[float, float]]:
    """Coordinate -> (lowest, highest) subject mean over the window."""
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    sjk = _module("score_joint_kinetics", ROOT / "scripts" / "score_joint_kinetics.py")
    refs = sjk.load_references(biomech_refs_root(), 1.25 if speed > 1.0 else speed, [])
    if speed < 1.0:
        refs = {
            k: r
            for k, r in refs.items()
            if k.startswith("vanderzee") and abs(r["kc"].speed_m_s[0] - speed) < 0.3
        }
    out = {}
    for coord in ("knee_angle", "ankle_angle"):
        means = np.concatenate(
            [
                cc.window_mean(sjk.reference_curves(r, "moment", coord), *WINDOW)
                for r in refs.values()
            ]
        )
        out[coord] = (float(means.min()), float(means.max()))
    return out


def _cases(xfail: dict[tuple[int, ...], str], sides: bool = False) -> list[Any]:
    keys = [(s, t, d) for s, t in CLIPS for d in SIDES] if sides else list(CLIPS)
    return [
        pytest.param(*k, marks=pytest.mark.xfail(strict=True, reason=xfail[k]))
        if k in xfail
        else k
        for k in keys
    ]


FLOOR_XFAIL: dict[tuple[int, ...], str] = {
    k: f"DEFECT: mid-swing lowest point of the marker-placed foot {ml:.1f} (L) and {mr:.1f} (R) mm, "
    f"reference > 0 mm, and of the whole foot {wl:.1f} and {wr:.1f} mm, reference >= 0 mm (the plate "
    f"carries no load in swing); stance MTP dorsiflexion peaks at {tl:.1f} and {tr:.1f} deg, reference "
    "<= 51.2 deg (40.2 + 2 x 5.5, Williams et al. 2023), with the end of the range at 72 deg. The "
    "default before 2026-12-22, without the midfoot joint, reached -7.7 mm, -10.4 mm and 58.9 deg "
    "over the four clips"
    for k, (ml, mr, wl, wr, tl, tr) in {
        (7, 1): (0.0, 3.6, -4.9, -1.4, 72.0, 55.6),
        (7, 2): (-5.4, -0.5, -10.0, -5.2, 72.0, 55.6),
        (12, 1): (-8.0, -8.0, -11.9, -13.1, 72.0, 72.0),
        (12, 2): (-6.8, -12.7, -10.6, -18.2, 72.0, 69.6),
    }.items()
}


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(("subject", "trial"), _cases(FLOOR_XFAIL))
def test_koelewijn_feet_on_the_belt(subject: int, trial: int) -> None:
    from myosuite.core.fullbody_v2 import contacts  # noqa: PLC0415

    fl = _report(subject, trial)["floor"]
    print(subject, trial, fl)
    for v in fl["midstance_median_mm"]:
        assert abs(v) <= 1e3 * float(contacts.CONTACT_SOLIMP[2])
    for v in fl["midswing_marker_foot_min_mm"]:
        assert v > 0.0
    for v in fl["midswing_min_mm"]:
        assert v >= 0.0
    for v in fl["stance_mtp_peak_deg"]:
        assert v <= TOE_DORSIFLEXION_MAX_DEG


BRAKING_XFAIL: dict[tuple[int, ...], str] = {
    (7, 1, "r"): (
        "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.123 BW, outside the subject's per-stride plate range [-0.102, -0.092] BW"
    ),
    (7, 1, "l"): (
        "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.112 BW, outside the subject's per-stride plate range [-0.090, -0.062] BW"
    ),
    (7, 2, "r"): (
        "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.074 BW, outside the subject's per-stride plate range [-0.070, -0.057] BW"
    ),
    (7, 2, "l"): (
        "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.081 BW, outside the subject's per-stride plate range [-0.066, -0.054] BW"
    ),
    (12, 1, "r"): (
        "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.093 BW, outside the subject's per-stride plate range [-0.083, -0.054] BW"
    ),
    (12, 1, "l"): (
        "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.120 BW, outside the subject's per-stride plate range [-0.097, -0.047] BW"
    ),
    (12, 2, "r"): (
        "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.067 BW, outside the subject's per-stride plate range [-0.058, -0.025] BW"
    ),
    (12, 2, "l"): (
        "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.067 BW, outside the subject's per-stride plate range [-0.044, -0.032] BW"
    ),
}


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    ("subject", "trial", "side"), _cases(BRAKING_XFAIL, sides=True)
)
def test_koelewijn_early_single_support_braking_matches_plates(
    subject: int, trial: int, side: str
) -> None:
    rep = _report(subject, trial)
    belts = np.asarray(rep[f"belt_{side}"]["ffwd_bw_15_25"])
    got = rep[f"clip_{side}"]["ffwd_bw_15_25"]
    print(subject, trial, side, got, belts.min(), belts.mean(), belts.max())
    assert belts.min() <= got <= belts.max()


MOMENT_XFAIL: dict[tuple[int, ...], str] = {
    (7, 2, "r"): (
        "DEFECT: clip 35-50 % moments knee 0.541, ankle -1.339 N m/kg, outside the 0.9 m/s van der Zee range knee [-0.002, 0.241], ankle [-1.330, -1.098] N m/kg"
    ),
    (7, 2, "l"): (
        "DEFECT: clip 35-50 % moments knee 0.718, ankle -1.506 N m/kg, outside the 0.9 m/s van der Zee range knee [-0.002, 0.241], ankle [-1.330, -1.098] N m/kg"
    ),
    (12, 2, "r"): (
        "DEFECT: clip 35-50 % moments knee 0.307, ankle -1.574 N m/kg, outside the 0.9 m/s van der Zee range knee [-0.002, 0.241], ankle [-1.330, -1.098] N m/kg"
    ),
    (12, 2, "l"): (
        "DEFECT: clip 35-50 % moments ankle -1.380 (knee 0.104 inside) N m/kg, outside the 0.9 m/s van der Zee range knee [-0.002, 0.241], ankle [-1.330, -1.098] N m/kg"
    ),
}


@pytest.mark.biomech_refs(*DATA, *POPULATIONS)
@pytest.mark.parametrize(("subject", "trial", "side"), _cases(MOMENT_XFAIL, sides=True))
def test_koelewijn_late_stance_moments_within_population_range(
    subject: int, trial: int, side: str
) -> None:
    rep = _report(subject, trial)
    pop = _populations(rep["speed_nominal_mps"])
    got = rep[f"clip_{side}"]
    print(
        subject,
        trial,
        side,
        {k: got[f"{k}_nm_kg_35_50"] for k in ("knee", "ankle")},
        pop,
    )
    for key, coord in (("knee", "knee_angle"), ("ankle", "ankle_angle")):
        lo, hi = pop[coord]
        assert lo <= got[f"{key}_nm_kg_35_50"] <= hi, coord


COP_XFAIL: dict[tuple[int, ...], str] = {
    (7, 1, "r"): (
        "DEFECT: 94.6 % of single-support frames have the implied centre of pressure inside the foot, reference >= 95 %"
    ),
}


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(("subject", "trial", "side"), _cases(COP_XFAIL, sides=True))
def test_koelewijn_clip_centre_of_pressure_inside_the_foot(
    subject: int, trial: int, side: str
) -> None:
    got = _report(subject, trial)[f"clip_{side}"]
    print(subject, trial, side, got["cop_in_foot_frac"])
    assert got["cop_in_foot_frac"] >= COP_INSIDE


SPEED_XFAIL: dict[tuple[int, ...], str] = {
    (7, 1): (
        "DEFECT: clip speed 3.5 % below nominal (limit 3 %); stance slip median 0.078 vs 0.063 m/s and forward mean -0.055 vs -0.041 m/s of the marker-carried points"
    ),
    (7, 2): (
        "DEFECT: stance slip median 0.045 vs 0.029 m/s and forward mean -0.030 vs -0.022 m/s of the marker-carried points (passed without the midfoot joint)"
    ),
    (12, 1): (
        "DEFECT: clip speed 3.4 % below nominal (limit 3 %); stance slip median 0.095 vs 0.079 m/s and forward mean -0.068 vs -0.037 m/s of the marker-carried points"
    ),
    (12, 2): (
        "DEFECT: clip speed 3.4 % below nominal (limit 3 %); stance slip median 0.052 vs 0.040 m/s and forward mean -0.048 vs -0.023 m/s of the marker-carried points"
    ),
}


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(("subject", "trial"), _cases(SPEED_XFAIL))
def test_koelewijn_clip_walks_at_the_belt_speed_on_still_feet(
    subject: int, trial: int
) -> None:
    rep = _report(subject, trial)
    print(
        subject,
        trial,
        rep["clip_speed_mps"],
        rep["speed_nominal_mps"],
        rep["contact"],
        rep["marker_slip"],
    )
    assert abs(rep["clip_speed_mps"] / rep["speed_nominal_mps"] - 1.0) < SPEED_TOL
    for key, v in rep["marker_slip"].items():
        assert abs(rep["contact"][key]) <= abs(v), key


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(("subject", "trial"), CLIPS)
def test_koelewijn_marker_residuals_bounded(subject: int, trial: int) -> None:
    err = _report(subject, trial)["marker_error"]
    print(subject, trial, err["rms_mm"], err["p99_mm"], err["max_mm"])
    assert err["rms_mm"] < MARKER_RMS_MM
    assert err["p99_mm"] < MARKER_P99_MM
