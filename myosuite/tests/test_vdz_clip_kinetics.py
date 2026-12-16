# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Implied stance kinetics of clips fitted to van der Zee et al. 2022 markers, against the belts.

The clips are fitted (``scripts/mimic/retarget_vdz_markers.py``) to the 1.25 m/s
preferred-walking trial (T21) of two subjects with upper-body markers (p4 and p7: their
thigh and shank clusters and acromion span keep the standing trial's distances within
5 mm in T21, so the standing calibration holds), on each
subject's scaled default ``myofullbody_v2`` body, the trunk and arms fitted to
their markers. Played as kinematics, a clip implies one ground wrench per frame; in
single support it acts on the stance foot (:mod:`myosuite.biomechanics.clip_consistency`).
For each subject and leg:

* over 15-25 % of the gait cycle the implied fore-aft force must lie within the range
  of that subject's own per-stride belt force over the clip's strides;
* over 35-50 % the mean knee and ankle moments must lie within the range of the
  subject means of the walking populations the joint-kinetics scorer uses
  (Scherpereel et al. 2023 at 1.2 m/s, van der Zee et al. 2022 at 1.25 m/s);
* in single support the implied centre of pressure must stay between the rear and
  front edges of the stance foot's contact geoms (95 % of frames);
* the clip must move at the nominal belt speed within 3 % with the stance feet still (the
  limits of ``test_retarget_opensim_ik.py``);
* the marker residuals must stay within 20 mm RMS and 40 mm at the 99th percentile
  (OpenSim's IK guideline: RMS under 2 cm, maximum 2-4 cm).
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
SUBJECTS = (4, 7)
TRIAL = 21
SIDES = ("r", "l")
DATA = (
    "gait/vanderzee2022/data",
    "gait/vanderzee2022/archives/Level_3_-_MATLAB_files.zip",
    "gait/vanderzee2022/trial_look_up.xlsx",
)
POPULATIONS = ("gait/scherpereel2023", "gait/vanderzee2022/five_strides")
WINDOW = (35.0, 50.0)
SPEED_TOL = 0.03
MARKER_RMS_MM = 20.0
MARKER_P99_MM = 40.0
COP_INSIDE = 0.95


def _module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _workflow() -> ModuleType:
    return _module(
        "retarget_vdz_markers", ROOT / "scripts" / "mimic" / "retarget_vdz_markers.py"
    )


@functools.cache
def _cache() -> Path:
    env = os.environ.get("MYOSUITE_VDZ_CLIP_CACHE")
    return Path(env) if env else Path(tempfile.mkdtemp(prefix="vdz_clips_"))


@functools.cache
def _fit(subject: int) -> tuple[Any, np.ndarray, dict[str, Any], np.ndarray]:
    """The fitted clip: model, positions, metadata and ``(T, 2)`` belt stance."""
    return _workflow().fit_trial(subject, TRIAL, _cache())


@functools.cache
def _clip(subject: int, side: str) -> dict[str, Any]:
    m, q, meta, stance = _fit(subject)
    return _workflow().clip_kinetics(m, q, meta, stance, side)


@functools.cache
def _belts(subject: int, side: str) -> dict[str, Any]:
    return _workflow().belt_kinetics(subject, TRIAL, _fit(subject)[2], side)


@functools.lru_cache(maxsize=1)
def _populations() -> dict[str, tuple[float, float]]:
    """Coordinate -> (lowest, highest) subject mean over the window, across the populations."""
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    sjk = _module("score_joint_kinetics", ROOT / "scripts" / "score_joint_kinetics.py")
    refs = sjk.load_references(biomech_refs_root(), 1.25, [])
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


BRAKING_XFAIL = {
    (4, "l"): (
        "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.1106 BW, outside "
        "the subject's per-stride belt range [-0.1067, -0.0938] BW"
    ),
    (7, "r"): (
        "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.1113 BW, outside "
        "the subject's per-stride belt range [-0.1056, -0.1003] BW"
    ),
}


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    ("subject", "side"),
    [
        pytest.param(
            s, d, marks=pytest.mark.xfail(strict=True, reason=BRAKING_XFAIL[s, d])
        )
        if (s, d) in BRAKING_XFAIL
        else (s, d)
        for s in SUBJECTS
        for d in SIDES
    ],
)
def test_vdz_early_single_support_braking_matches_belts(
    subject: int, side: str
) -> None:
    belts = _belts(subject, side)["ffwd_bw_15_25"]
    got = _clip(subject, side)["ffwd_bw_15_25"]
    print(subject, side, got, belts.min(), belts.mean(), belts.max())
    assert belts.min() <= got <= belts.max()


@pytest.mark.biomech_refs(*DATA, *POPULATIONS)
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("subject", SUBJECTS)
def test_vdz_late_stance_moments_within_population_range(
    subject: int, side: str
) -> None:
    pop = _populations()
    got = _clip(subject, side)
    print(subject, side, {k: got[f"{k}_nm_kg_35_50"] for k in ("knee", "ankle")}, pop)
    for key, coord in (("knee", "knee_angle"), ("ankle", "ankle_angle")):
        lo, hi = pop[coord]
        assert lo <= got[f"{key}_nm_kg_35_50"] <= hi, coord


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("subject", SUBJECTS)
def test_vdz_clip_centre_of_pressure_inside_the_foot(subject: int, side: str) -> None:
    got = _clip(subject, side)
    print(
        subject,
        side,
        got["cop_in_foot_frac"],
        got["cop_behind_heel_m"],
        got["cop_past_toe_m"],
    )
    assert got["cop_in_foot_frac"] >= COP_INSIDE


SLIP_XFAIL = {
    4: "DEFECT: stance-foot slip median 0.043 m/s (bound 0.03), midstance 0.038 m/s "
    "(bound 0.02); the CAL/5TH markers themselves move 0.031-0.040 m/s in midstance",
    7: "DEFECT: stance-foot slip median 0.037 m/s (bound 0.03), midstance 0.025 m/s "
    "(bound 0.02), forward mean +0.029 m/s (bound 0.02); the CAL/5TH markers "
    "themselves move 0.024-0.028 m/s in midstance",
}


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    "subject",
    [
        pytest.param(s, marks=pytest.mark.xfail(strict=True, reason=SLIP_XFAIL[s]))
        if s in SLIP_XFAIL
        else s
        for s in SUBJECTS
    ],
)
def test_vdz_clip_walks_at_the_belt_speed_on_still_feet(subject: int) -> None:
    _, _, meta, _ = _fit(subject)
    r = meta["residuals"]
    belt = meta["belt_speed_nominal_mps"]
    print(
        subject,
        r["root_speed_mps_fitted"],
        belt,
        {k: v for k, v in r.items() if "slip" in k},
    )
    assert abs(r["root_speed_mps_fitted"] / belt - 1.0) < SPEED_TOL
    assert r["stance_slip_mps_median"] < 0.03
    assert r["midstance_slip_mps_median"] < 0.02
    assert abs(r["stance_slip_fwd_mps_mean"]) < 0.02


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize("subject", SUBJECTS)
def test_vdz_marker_residuals_bounded(subject: int) -> None:
    err = _fit(subject)[2]["residuals"]["marker_error"]
    print(subject, err["rms_mm"], err["p99_mm"], err["max_mm"])
    assert err["rms_mm"] < MARKER_RMS_MM
    assert err["p99_mm"] < MARKER_P99_MM
