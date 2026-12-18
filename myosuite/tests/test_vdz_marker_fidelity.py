# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Clips fitted to van der Zee et al. 2022 markers follow the markers (no force data used).

The 1.25 m/s preferred-walking trial (T21) of every subject the consistency check
passes with upper-body markers (p3, p4, p7, p8) is fitted
(``scripts/mimic/retarget_vdz_markers.py``) and compared with what the markers alone
say. The markers are fitted on the subject's scaled body; these checks judge that fit
(``TrialFit.source`` of the clip put on the default body):

* hip centres: the fitted femur origins against the functional hip centres
  (SCoRE, Ehrig et al. 2006, from the thigh clusters' motion about the pelvis over the
  subject's preferred-walking trials), carried by the pelvis markers, within
  :data:`HJC_TOL_MM` RMS over the clip and in the standing calibration. Functional
  centres from gait-only motion are repeatable to about 1 cm (Ehrig et al. 2006;
  Camomilla et al. 2006, J Biomech 39:1096);
* fore-aft accelerations over 15-25 % of each leg's cycle: the fitted pelvis origin and
  whole-body centre of mass against the same points posed segment by segment from the
  markers with the model's masses, within :data:`ACCEL_TOL_G` (a tenth of the about
  0.1 g of early-stance braking);
* arm markers: static calibration error under :data:`ARM_STATIC_MM` (the leg landmark
  markers' level, 7-45 mm on these subjects), walking RMS under
  :data:`ARM_RMS_MM` (OpenSim's IK guideline), and arm swing (wrist fore-aft range
  about the ASIS midpoint) within :data:`SWING_TOL` of the markers' with the peak
  within :data:`SWING_PHASE_PCT` % of the cycle.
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

import pytest

pytestmark = pytest.mark.tier2

ROOT = Path(__file__).resolve().parents[2]
SUBJECTS = (3, 4, 7, 8)
TRIAL = 21
DATA = (
    "gait/vanderzee2022/data",
    "gait/vanderzee2022/archives/Level_3_-_MATLAB_files.zip",
    "gait/vanderzee2022/trial_look_up.xlsx",
)
HJC_TOL_MM = 10.0
ACCEL_TOL_G = 0.01
ARM_STATIC_MM = 40.0
ARM_RMS_MM = 20.0
SWING_TOL = 0.2
SWING_PHASE_PCT = 5


def _workflow() -> ModuleType:
    path = ROOT / "scripts" / "mimic" / "retarget_vdz_markers.py"
    spec = importlib.util.spec_from_file_location("retarget_vdz_markers", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@functools.cache
def _wf() -> ModuleType:
    return _workflow()


@functools.cache
def _cache() -> Path:
    env = os.environ.get("MYOSUITE_VDZ_CLIP_CACHE")
    return Path(env) if env else Path(tempfile.mkdtemp(prefix="vdz_clips_"))


@functools.cache
def _fit(subject: int) -> Any:
    return _wf().fit_details(subject, TRIAL, _cache())


@functools.cache
def _fidelity(subject: int) -> dict[str, Any]:
    return _wf().marker_fidelity(_fit(subject))


def test_workflow_fits_the_default_body() -> None:
    """The clips are fitted on the default ``myofullbody_v2`` body, the one training uses."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        resolve_model,
    )

    assert resolve_model(V2_MODEL, _wf().base_config()) == resolve_model(V2_MODEL)


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize("subject", SUBJECTS)
def test_fitted_hip_centres_match_the_functional_ones(subject: int) -> None:
    fid = _fidelity(subject)
    pel = _fit(subject).meta["residuals"]["pelvis"]
    print(
        subject,
        fid["hip_centre_rms_mm"],
        {k: v for k, v in pel.items() if "hjc" in k or "tilt" in k},
    )
    for s in "LR":
        assert pel[f"hjc_error_mm_{s}"] < HJC_TOL_MM
        assert fid["hip_centre_rms_mm"][s] < HJC_TOL_MM


_COM_XFAIL = {
    (3, "right"): 0.013,
    (3, "left"): 0.018,
    (8, "right"): 0.010,
    (8, "left"): 0.012,
}


def _com_case(subject: int, leg: str) -> Any:
    miss = _COM_XFAIL.get((subject, leg))
    if miss is None:
        return pytest.param(subject, leg)
    return pytest.param(
        subject,
        leg,
        marks=pytest.mark.xfail(
            strict=True,
            reason=f"whole-body COM fit minus markers {miss:+.3f} g against "
            f"{ACCEL_TOL_G} g; the excess is in the thigh and shank shares "
            "(thigh and shank cluster skin motion)",
        ),
    )


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    ("subject", "leg"),
    [_com_case(s, leg) for s in SUBJECTS for leg in ("right", "left")],
)
def test_fitted_pelvis_and_com_accelerations_follow_the_markers(
    subject: int, leg: str
) -> None:
    acc = _fidelity(subject)[f"accel_15_25_{leg}"]
    print(subject, leg, acc)
    for key in ("pelvis", "com"):
        assert abs(acc[key]["fit_g"] - acc[key]["markers_g"]) < ACCEL_TOL_G, key


@pytest.mark.xfail(
    strict=True,
    reason="static arm marker errors 112, 86, 107 and 136 mm (p3, p4, p7, p8) against "
    f"{ARM_STATIC_MM:.0f} mm: directions match (acromion landmarks 2-8 mm, elbow "
    "5-17 mm) but the model's hip-to-acromion length is 1.09-1.19 times the "
    "markers', so the trunk and arms need measured lengths in the subject scaling",
)
@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize("subject", SUBJECTS)
def test_arm_marker_residuals_bounded(subject: int) -> None:
    res = _fit(subject).meta["residuals"]
    static = {
        k: v for k, v in res["static_error_mm"].items() if k[1:] in ("AC", "EP", "WR")
    }
    walk = {
        k: v
        for k, v in res["marker_error"]["per_marker_rms_mm"].items()
        if k[1:] in ("AC", "EP", "WR")
    }
    print(subject, static, walk)
    assert max(static.values()) < ARM_STATIC_MM
    assert max(walk.values()) < ARM_RMS_MM


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize("subject", SUBJECTS)
def test_arm_swing_follows_the_markers(subject: int) -> None:
    swing = _fidelity(subject)["arm_swing"]
    print(subject, swing)
    for n in ("LWR", "RWR"):
        r = swing[n]
        assert abs(r["fit_ptp_m"] / r["markers_ptp_m"] - 1.0) < SWING_TOL, n
        assert abs(r["phase_lag_pct"]) <= SWING_PHASE_PCT, n
