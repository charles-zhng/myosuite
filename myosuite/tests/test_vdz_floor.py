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
* Subject body (the clips trained on, ``fit_details(subject_scaled=True)``):
  - each foot marker's lowest height over 20-80 % of swing above its own median
    height over 20-40 % of the preceding stance (foot flat) matches the same quantity
    of its model point within :data:`STRIDE_SD_M`. Neither the shoe nor the belt
    height enters it.
  - while the foot is flat and loaded (10-40 % of stance) its lowest point lies
    within the soft-start depth of the belt.
  - minimum toe clearance, floor-free: the toe tip's lowest height over 30-75 % of
    swing less its own median height while the foot is flat and loaded (10-40 % of
    the preceding stance), mean over strides, is at least :data:`MTC_MIN_M`.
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
STRIDE_SD_M = 0.004
"""Stride-to-stride SD of minimum toe clearance, about 4 mm (Winter 1992, Phys Ther
72:45, 11 subjects x 10 trials, abstract read; 3.7 mm in 15 shod young adults at
preferred treadmill speed, 1.06 m/s, Santhiranayagam et al. 2015, J NeuroEng Rehabil
12:58)."""
MTC_MIN_M = 0.0129 - 2 * STRIDE_SD_M
"""Lower bound of minimum toe clearance: 12.9 mm (Winter 1992) less two stride SDs;
the barefoot treadmill mean of 121 adults is 15.0 +- 4.0 mm (Killeen et al. 2017,
Sci Rep 7:1922, marker over the second metatarsal head)."""
FLAT_STANCE = (0.2, 0.4)
LOADED_STANCE = (0.1, 0.4)
MID_SWING = (0.2, 0.8)
MTC_SWING = (0.3, 0.75)
SWING_MARKERS = ("CAL", "5TH")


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


def _marker_foot(m: mujoco.MjModel) -> tuple[tuple[str, ...], ...]:
    """The bodies of each foot the foot markers place (the toes are set by the fit)."""
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    return tuple(side[:-1] for side in tc.foot_bodies(m))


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
    bodies = vdz.marker_bodies(labels, m)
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
    s: f"DEFECT: mid-swing lowest point of the {foot} at the belt (0 mm to rounding, L), "
    "reference > 0 mm (the belt carries no load in swing); the root refit's floor bound "
    "holds the swing foot on the belt, with the swing toes on the measured hallux "
    "curve (test_vdz_minimum_toe_clearance)"
    for s, foot in (
        (3, "whole foot"),
        (4, "marker-placed foot"),
        (7, "whole foot"),
        (8, "marker-placed foot"),
    )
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
    foot = tc.foot_contacts(f.model, f.qpos, _marker_foot(f.model))[0]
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
    s: f"DEFECT: stance MTP dorsiflexion peaks at {new} deg (L, R), reference <= 51.2 deg; "
    f"{old} deg without the midfoot joint (the default before 2026-12-22)"
    for s, new, old in (
        (3, "67.6, 56.9", "48.7, 44.2"),
        (4, "45.5, 52.2", "31.2, 37.9"),
        (7, "60.0, 59.3", "48.6, 45.3"),
    )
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


@functools.cache
def _subject_fit(subject: int) -> Any:
    return _wf().fit_details(subject, TRIAL, _cache(), subject_scaled=True)


def _strides(stance: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(stance frames, following swing frames)`` of each complete stride of one foot."""
    v = np.r_[False, stance, False].astype(int)
    up, down = np.flatnonzero(np.diff(v) == 1), np.flatnonzero(np.diff(v) == -1)
    runs = [(a, b) for a, b in zip(up, down, strict=True) if a > 0 and b < len(stance)]
    swing = {b: a2 for (_, b), (a2, _) in zip(runs[:-1], runs[1:], strict=True)}
    return [(np.arange(a, b), np.arange(b, swing[b])) for a, b in runs if b in swing]


def _window(frames: np.ndarray, lo: float, hi: float) -> np.ndarray:
    n = len(frames)
    return frames[int(lo * n) : int(hi * n)]


def _marker_heights(f: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    """``(measured, model point)`` height of marker *name* over the clip [m]."""
    lm = next(lm for lm in f.calibration.lmap.landmarks if lm.source == name)
    b = f.model.body(lm.body).id
    d = mujoco.MjData(f.model)
    model = np.empty(len(f.qpos))
    for t, q in enumerate(f.qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(f.model, d)
        model[t] = (d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(lm.pos))[2]
    return f.markers[name][:, 2], model


def _swing_rise(z: np.ndarray, stance: np.ndarray) -> np.ndarray:
    """Per stride: lowest height over :data:`MID_SWING` less the median over :data:`FLAT_STANCE` [m]."""
    return np.array(
        [z[_window(sw, *MID_SWING)].min() - np.median(z[_window(st, *FLAT_STANCE)])
         for st, sw in _strides(stance)]
    )  # fmt: skip


SWING_RISE_XFAIL = {
    3: "L 4.3/1.4, R 3.3/-0.5",
    4: "L 5.8/2.2, R 2.7/-2.6",
    7: "L 2.9/-2.2, R 9.0/0.3",
}
LOADED_XFAIL = {
    3: "L -4.7, R -7.2",
    4: "L -10.1, R -10.3",
    7: "L -8.6, R -6.1",
    8: "L -5.0, R -7.2",
}


def _toe_tip(m: mujoco.MjModel, side: str) -> tuple[int, np.ndarray]:
    """``(toes body, body-frame point)``: the lowest point under the distal end of the toes' foremost collision geom at ``qpos0``."""
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    b = m.body(f"toes_{side}").id
    best = None
    for g in np.flatnonzero(
        (m.geom_bodyid == b)
        & (m.geom_contype.astype(bool) | m.geom_conaffinity.astype(bool))
    ):
        rot = d.geom_xmat[g].reshape(3, 3)
        for end in (-1.0, 1.0):
            p = d.geom_xpos[g] + rot @ np.array([0.0, 0.0, end * m.geom_size[g][1]])
            low = d.geom_xpos[g] + rot @ tc.lowest_point(m, d, g)
            p = np.array([p[0], p[1], low[2]])
            if best is None or p[0] > best[0]:
                best = p
    return b, d.xmat[b].reshape(3, 3).T @ (best - d.xpos[b])


def _toe_tip_heights(f: Any) -> np.ndarray:
    """``(T, 2)`` world height of each foot's toe tip (:func:`_toe_tip`) [m]."""
    tips = [_toe_tip(f.model, side) for side in "lr"]
    d = mujoco.MjData(f.model)
    out = np.empty((len(f.qpos), 2))
    for t, q in enumerate(f.qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(f.model, d)
        for s, (b, off) in enumerate(tips):
            out[t, s] = (d.xpos[b] + d.xmat[b].reshape(3, 3) @ off)[2]
    return out


MTC_XFAIL = {
    3: "L -13.1, R 1.7",
    4: "L 0.6, R 7.0",
    7: "L -3.3, R -9.3",
    8: "L 3.4, R 3.6",
}
"""Without the midfoot joint (the default before 2026-12-22) p7 (L 5.2, R 6.9 mm) and p8
(L 17.5, R 13.4 mm) passed."""


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    "subject",
    [
        pytest.param(
            s,
            marks=pytest.mark.xfail(
                strict=True,
                reason="DEFECT: the fitted foot rises further above its flat-stance "
                "height in mid-swing than its markers, by "
                f"{SWING_RISE_XFAIL[s]} mm (CAL/5TH), reference |difference| <= 4 mm "
                "(stride SD of toe clearance); the fit lifts the swing foot, it does "
                "not lower it",
            ),
        )
        if s in SWING_RISE_XFAIL
        else s
        for s in SUBJECTS
    ],
)
def test_vdz_swing_foot_rises_as_its_markers(subject: int) -> None:
    """Subject body: model foot points rise in swing as their markers do (shoe and belt free)."""
    f = _subject_fit(subject)
    worst = 0.0
    for s, side in enumerate("LR"):
        for mk in SWING_MARKERS:
            meas, model = _marker_heights(f, f"{side}{mk}")
            diff = _swing_rise(model, f.stance[:, s]) - _swing_rise(
                meas, f.stance[:, s]
            )
            print(
                subject, side + mk, "rise model - markers mm", 1e3 * float(diff.mean())
            )
            worst = max(worst, abs(float(diff.mean())))
    assert worst <= STRIDE_SD_M


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    "subject",
    [
        pytest.param(
            s,
            marks=pytest.mark.xfail(
                strict=True,
                reason="DEFECT: loaded flat-foot lowest point (10-40 % of stance) "
                f"{LOADED_XFAIL[s]} mm, reference within the 5 mm soft-start depth; the "
                "push-off forefoot sits 2-15 mm above the belt, so one belt height "
                "cannot hold the rigid marker-placed foot through stance",
            ),
        )
        for s in SUBJECTS
    ],
)
def test_vdz_loaded_flat_foot_on_the_belt(subject: int) -> None:
    """Subject body: while the foot is flat and loaded its lowest point is on the belt."""
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    f = _subject_fit(subject)
    h = tc.foot_contacts(f.model, f.qpos)[0]
    med = [
        float(np.median(np.concatenate(
            [h[_window(st, *LOADED_STANCE), s] for st, _ in _strides(f.stance[:, s])])))
        for s in range(2)
    ]  # fmt: skip
    print(
        subject,
        "loaded flat-foot median lowest point mm (L, R)",
        [1e3 * v for v in med],
    )
    for v in med:
        assert abs(v) <= _soft_start_m()


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(
    "subject",
    [
        pytest.param(
            s,
            marks=pytest.mark.xfail(
                strict=True,
                reason=f"DEFECT: minimum toe-tip clearance {MTC_XFAIL[s]} mm above "
                "its loaded flat-foot height, reference >= 4.9 mm (12.9 mm, Winter "
                "1992; 15.0 +- 4.0 mm, Killeen 2017): with the swing toes on the "
                "measured hallux curve (Lee 2017) the toe tip still passes this close "
                "to its loaded flat-stance height",
            )
            if s in MTC_XFAIL
            else (),
        )
        for s in SUBJECTS
    ],
)
def test_vdz_minimum_toe_clearance(subject: int) -> None:
    """Subject body: toe-tip clearance in swing, above its own loaded flat-foot height, reaches the measured minimum."""
    f = _subject_fit(subject)
    h = _toe_tip_heights(f)
    mtc = [
        float(np.mean([h[_window(sw, *MTC_SWING), s].min()
                       - np.median(h[_window(st, *LOADED_STANCE), s])
                       for st, sw in _strides(f.stance[:, s])]))
        for s in range(2)
    ]  # fmt: skip
    print(subject, "minimum toe-tip clearance above loaded flat stance mm (L, R)",
          [1e3 * v for v in mtc])  # fmt: skip
    for v in mtc:
        assert v >= MTC_MIN_M
