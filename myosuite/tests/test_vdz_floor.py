# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Feet of the van der Zee et al. 2022 marker fits stand on the belt and clear it in swing.

Height is that of each foot's lowest contact-geom point
(:func:`~myosuite.core.trajectory_contacts.foot_contacts`); stance and swing come from
the belts' vertical force (``scripts/mimic/retarget_vdz_markers.py``).

* Synthetic: a body standing flat on a floor raised by a shoe sole, its foot markers
  lifted on the shoe, is calibrated flat on that floor (ankles at the true angle, the
  lowest contact point at the shoe top), not tipped onto the lab floor.
* Real (T21 of p3, p4, p7, p8): over 20-80 % of each belt stance the median height
  lies within the contact's soft-start depth (``CONTACT_SOLIMP`` width, 5 mm) of the
  belt, and over 20-80 % of each swing, while the belt carries no load, the part of
  the foot the foot markers place (the calcaneus body, which carries the metatarsals)
  lies above it and no point of the toes below it. The toes carry no marker: where
  at zero MTP they would reach below the belt, the fit dorsiflexes them until their
  lowest point is exactly on it (``trajectory_contacts.rest_toes``), so the whole foot's lowest
  point is 0 by construction there and does not measure clearance; in belt stance the toe (MTP) joint dorsiflexes no more
  than the barefoot walking population's mean + 2 SD for the first MTP at about
  this speed (40.2 +- 5.5 deg, n = 26, 1.3 m/s, Williams, Arch & Bruening 2023,
  J Foot Ankle Res 16:44, Table 1; 42 deg, n = 33, Nawoczenski et al. 1999).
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

import mujoco
import numpy as np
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
SHOE_M = 0.025
SHOE_MARKER_LIFT_M = {"CAL": 0.035, "5TH": 0.015}
FLAT_TOL_DEG = 1.0
SOLE_TOL_M = 0.002
TOE_DORSIFLEXION_MAX_DEG = 40.2 + 2 * 5.5


def _soft_start_m() -> float:
    from myosuite.core.fullbody_v2 import contacts  # noqa: PLC0415

    return float(contacts.CONTACT_SOLIMP[2])


@functools.cache
def _wf() -> ModuleType:
    path = ROOT / "scripts" / "mimic" / "retarget_vdz_markers.py"
    spec = importlib.util.spec_from_file_location("retarget_vdz_markers", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@functools.cache
def _cache() -> Path:
    env = os.environ.get("MYOSUITE_VDZ_CLIP_CACHE")
    return Path(env) if env else Path(tempfile.mkdtemp(prefix="vdz_clips_"))


@functools.cache
def _fit(subject: int) -> Any:
    return _wf().fit_details(subject, TRIAL, _cache())


@functools.cache
def _heights(subject: int) -> tuple[np.ndarray, np.ndarray]:
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    f = _fit(subject)
    return tc.foot_contacts(f.model, f.qpos)[0], f.stance


MARKER_FOOT = (("calcn_l",), ("calcn_r",))
"""The bodies of each foot the foot markers place (the toes are set by the fit)."""


def _phase_part(mask: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Frames *lo*-*hi* (fractions) of each complete run of *mask* ``(T, 2)``."""
    out = np.zeros_like(mask)
    for s in range(mask.shape[1]):
        v = np.r_[False, mask[:, s], False].astype(int)
        for a, b in zip(
            np.flatnonzero(np.diff(v) == 1),
            np.flatnonzero(np.diff(v) == -1),
            strict=True,
        ):
            if a > 0 and b < len(mask):
                out[a + int(lo * (b - a)) : a + int(hi * (b - a)), s] = True
    return out


def _synthetic_standing() -> tuple[
    mujoco.MjModel, dict[str, np.ndarray], dict[str, Any]
]:
    """The default body at ``qpos0`` with its soles at :data:`SHOE_M`, and its markers."""
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        compiled_body,
        resolve_model,
    )
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    wf = _wf()
    m = compiled_body(resolve_model("myofullbody_v2", wf.base_config()))
    q = m.qpos0.copy()
    r = tc.root_qpos_address(m)
    q[r + 2] += SHOE_M - tc.foot_contacts(m, q[None])[0].min()
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    labels = tuple(
        f"{s}{n}"
        for s in "LR"
        for n in ("GTR", "LEP", "MEP", "LML", "MML", "CAL", "5TH", "AC", "EP", "WR")
    ) + ("LASI", "RASI", "SACR")
    bodies = vdz.marker_bodies(labels)
    off = vdz.anatomical_offsets(m, labels)
    static = {}
    for n in labels:
        b = m.body(bodies[n]).id
        static[n] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ off[n]
        static[n][2] += SHOE_MARKER_LIFT_M.get(n[1:], 0.0)
    pb = m.body("pelvis").id
    for n in ("LASI", "RASI"):
        static[n] = (
            static[n]
            + (wf.ASIS_TISSUE_M + wf.MARKER_RADIUS_M) * d.xmat[pb].reshape(3, 3)[:, 0]
        )
    hjc = {f"HJC_{s}": d.xpos[m.body(f"femur_{s.lower()}").id].copy() for s in "LR"}
    return m, static, hjc


def test_standing_calibration_puts_flat_feet_on_a_raised_floor() -> None:
    """Shod standing: the calibration keeps the feet flat on the shoe, toes out of the floor."""
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    m, static, hjc = _synthetic_standing()
    cal = _wf().calibrate(m, static, hjc)
    ankle = {
        s: float(np.degrees(cal.qpos[m.jnt_qposadr[m.joint(f"ankle_angle_{s}").id]]))
        for s in "lr"
    }
    low = tc.foot_contacts(m, cal.qpos[None])[0][0]
    print(ankle, low)
    for s in "lr":
        assert abs(ankle[s]) < FLAT_TOL_DEG, s
    assert np.all(np.abs(low - SHOE_M) < SOLE_TOL_M)


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize("subject", SUBJECTS)
def test_vdz_stance_feet_stand_on_the_belt(subject: int) -> None:
    h, stance = _heights(subject)
    mid = _phase_part(stance, 0.2, 0.8)
    med = [float(np.median(h[mid[:, s], s])) for s in range(2)]
    print(subject, "midstance median lowest point mm (L, R)", [1e3 * v for v in med])
    for v in med:
        assert abs(v) <= _soft_start_m()


SWING_XFAIL = {
    4: "DEFECT: mid-swing lowest point of the marker-placed foot -0.50 mm (L), "
    "reference > 0 mm (the belt carries no load in swing); the toes cannot lift it",
}


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    "subject",
    [
        pytest.param(s, marks=pytest.mark.xfail(strict=True, reason=SWING_XFAIL[s]))
        if s in SWING_XFAIL
        else s
        for s in SUBJECTS
    ],
)
def test_vdz_swing_feet_clear_the_belt(subject: int) -> None:
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    f = _fit(subject)
    h, stance = _heights(subject)
    foot = tc.foot_contacts(f.model, f.qpos, MARKER_FOOT)[0]
    swing = _phase_part(~stance, 0.2, 0.8)
    low = [float(foot[swing[:, s], s].min()) for s in range(2)]
    toes = [float(h[swing[:, s], s].min()) for s in range(2)]
    print(subject, "mid-swing lowest point mm (L, R): marker-placed foot",
          [1e3 * v for v in low], "whole foot", [1e3 * v for v in toes])  # fmt: skip
    for v in low:
        assert v > 0.0
    for v in toes:
        assert v >= 0.0


TOE_XFAIL = {
    4: "DEFECT: stance MTP dorsiflexion peaks at 52.9 deg (R; mean of stance peaks 49.7 deg), "
    "reference <= 51.2 deg (40.2 + 2 x 5.5, Williams et al. 2023); the toes rest on the belt "
    "from the marker-fitted calcaneus pitch",
}


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    "subject",
    [
        pytest.param(s, marks=pytest.mark.xfail(strict=True, reason=TOE_XFAIL[s]))
        if s in TOE_XFAIL
        else s
        for s in SUBJECTS
    ],
)
def test_vdz_stance_toes_within_walking_dorsiflexion(subject: int) -> None:
    f = _fit(subject)
    peak = []
    for s, side in enumerate("lr"):
        adr = f.model.jnt_qposadr[f.model.joint(f"mtp_angle_{side}").id]
        peak.append(float(np.degrees(-f.qpos[f.stance[:, s], adr]).max()))
    print(subject, "stance peak MTP dorsiflexion deg (L, R)", peak)
    for v in peak:
        assert v <= TOE_DORSIFLEXION_MAX_DEG
