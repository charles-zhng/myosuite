# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Implied stance kinetics of clips fitted to van der Zee et al. 2022 markers, against the belts.

The clips are fitted (``scripts/mimic/retarget_vdz_markers.py``) to the 1.25 m/s
preferred-walking trial (T21) of two subjects with upper-body markers (p4 and p7: their
thigh and shank clusters and acromion span keep the standing trial's distances within
5 mm in T21, so the standing calibration holds) on each
subject's scaled body, the trunk and arms fitted to their markers, and put on the
default ``myofullbody_v2`` body (joint angles kept, root refitted to the stance feet;
``on_default_body``). Played as kinematics, a clip implies one ground wrench per frame; in
single support it acts on the stance foot (:mod:`myosuite.biomechanics.clip_consistency`).
For each subject and leg:

* over 15-25 % of the gait cycle the implied fore-aft force must lie within the range
  of that subject's own per-stride belt force over the clip's strides;
* over 35-50 % the mean knee and ankle moments must lie within the range of the
  subject means of the walking populations the joint-kinetics scorer uses
  (Scherpereel et al. 2023 at 1.2 m/s, van der Zee et al. 2022 at 1.25 m/s);
* in single support the implied centre of pressure must stay between the rear and
  front edges of the stance foot's contact geoms (95 % of frames);
* the clip must move at the nominal belt speed within 3 % (the limit of
  ``test_retarget_opensim_ik.py``), its stance feet sliding no more than the foot
  markers do: each slip statistic of the clip's lowest foot point
  (:func:`~myosuite.core.trajectory_contacts.contact_kinematics`: stance and
  midstance median speed, mean forward speed) must not exceed the same statistic of
  the same material points of the subject-body fit on the same frames carried
  rigidly by the foot markers alone (CAL, 5TH and the malleoli midpoint,
  :func:`~myosuite.biomechanics.marker_ik.cluster_poses`). The markers are what the
  clip is fitted to, so their own motion on the belt (skin motion, the cluster's
  rigid-body error, the belt speed) is the least slip the fit can be asked for;
* the ankle moment is compared with Visual3D's about the malleoli markers' midpoint
  along the lab's lateral axis, Visual3D's centre and component; along the hinge axis
  about the hinge, that moment of the foot is the clip's ankle torque less armature;
* the marker residuals must stay within 20 mm RMS and 40 mm at the 99th percentile
  (OpenSim's IK guideline: RMS under 2 cm, maximum 2-4 cm);
* over 25-60 % of each belt stance, in single support, the implied centre of pressure
  ahead of the ankle and the implied ankle moment must match the belt's (ahead of the
  malleoli midpoint) and Visual3D's within two between-subject SDs of those measured
  values at 1.25 m/s (``plate_check_bounds`` of ``scripts/score_joint_kinetics.py``,
  as ``test_camargo_clip_plates.py``).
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
def _fit(subject: int) -> Any:
    """The fitted clip (``TrialFit``)."""
    return _workflow().fit_details(subject, TRIAL, _cache())


@functools.cache
def _clip(subject: int, side: str) -> dict[str, Any]:
    f = _fit(subject)
    return _workflow().clip_kinetics(f.model, f.qpos, f.meta, f.stance, side)


@functools.cache
def _belts(subject: int, side: str) -> dict[str, Any]:
    return _workflow().belt_kinetics(subject, TRIAL, _fit(subject).meta, side)


@functools.cache
def _marker_slip(subject: int) -> dict[str, float]:
    """Slip statistics of the clip's lowest foot points carried by the foot markers alone."""
    from myosuite.biomechanics import marker_ik as mik  # noqa: PLC0415
    from myosuite.core import trajectory_contacts as tc  # noqa: PLC0415

    f = _fit(subject).source or _fit(subject)
    m, q, stance = f.model, f.qpos, f.stance
    dt = 1.0 / float(f.meta["frequency"])
    coll = m.geom_contype.astype(bool) | m.geom_conaffinity.astype(bool)
    geoms = [
        [g for g in np.flatnonzero(coll) if m.body(int(m.geom_bodyid[g])).name in side]
        for side in tc.FOOT_BODIES
    ]
    d = mujoco.MjData(m)
    low = np.empty((len(q), 2, 3))
    for t, row in enumerate(q):
        d.qpos[:] = row
        mujoco.mj_kinematics(m, d)
        for s, side in enumerate(geoms):
            pts = [d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ tc.lowest_point(m, d, g)
                   for g in side]  # fmt: skip
            low[t, s] = pts[int(np.argmin([p[2] for p in pts]))]
    disp = np.empty((len(q) - 1, 2, 3))
    for s, S in enumerate("LR"):
        mk = f.markers
        cluster = np.stack(
            [mk[f"{S}CAL"], mk[f"{S}5TH"], 0.5 * (mk[f"{S}LML"] + mk[f"{S}MML"])], 1
        )
        rot, tr, _ = mik.cluster_poses(cluster[0], cluster)
        local = np.einsum("tji,tj->ti", rot[:-1], low[:-1, s] - tr[:-1])
        disp[:, s] = np.einsum("tij,tj->ti", rot[1:], local) + tr[1:] - low[:-1, s]
    vel = disp[..., :2] / dt
    slip = np.linalg.norm(vel, axis=-1)
    both = stance[:-1] & stance[1:]
    mid = tc.stance_part(stance, 0.2, 0.8)[:-1]
    return {
        "stance_slip_mps_median": float(np.median(slip[both])),
        "midstance_slip_mps_median": float(np.median(slip[both & mid])),
        "stance_slip_fwd_mps_mean": float(
            np.mean((vel @ tc.walk_direction(m, q))[both])
        ),
    }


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


TRANSFER = (
    "; the subject-body fit of the same trial gives {} and passes, so the default-body "
    "transfer (joint angles kept on a body of other segment lengths, root refitted to the "
    "stance feet) causes it"
)
BRAKING_XFAIL = {
    (7, "r"): (
        "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.1113 BW, outside "
        "the subject's per-stride belt range [-0.1056, -0.1003] BW"
    ),
    (
        4,
        "r",
    ): "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.130 BW, outside "
    "the subject's per-stride belt range [-0.122, -0.065] BW"
    + TRANSFER.format("-0.103 BW"),
    (
        4,
        "l",
    ): "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.146 BW, outside "
    "the subject's per-stride belt range [-0.107, -0.094] BW"
    + TRANSFER.format("-0.105 BW"),
    (
        7,
        "l",
    ): "DEFECT: clip fore-aft force over 15-25 % of the cycle -0.090 BW, outside "
    "the subject's per-stride belt range [-0.126, -0.100] BW"
    + TRANSFER.format("-0.120 BW"),
}
LATE_ANKLE = {(4, "r"): (-1.89, -1.56), (4, "l"): (-2.13, -1.54), (7, "r"): (-1.78, -1.49),
              (7, "l"): (-1.92, -1.63)}  # fmt: skip
LATE_XFAIL = {
    k: f"DEFECT: clip ankle moment over 35-50 % of the cycle {a:.2f} N m/kg, below the "
    "walking population's lowest subject mean -1.74 N m/kg"
    + TRANSFER.format(f"{b:.2f} N m/kg")
    for k, (a, b) in LATE_ANKLE.items()
}
COP_IN_FOOT = {(4, "r"): (0.898, 0.973), (4, "l"): (0.871, 0.968), (7, "r"): (0.863, 0.993),
               (7, "l"): (0.830, 0.989)}  # fmt: skip
COP_XFAIL = {
    k: f"DEFECT: implied centre of pressure inside the foot on {a:.3f} of single-support "
    "frames, below 0.95" + TRANSFER.format(f"{b:.3f}")
    for k, (a, b) in COP_IN_FOOT.items()
}
PLATE_XFAIL = {
    (
        4,
        "r",
    ): "DEFECT: mid-stance ankle moment 0.241 N m/kg below Visual3D's, bound 0.134 "
    + TRANSFER.format("-0.043 N m/kg"),
    (
        4,
        "l",
    ): "DEFECT: mid-stance centre of pressure 30.8 mm behind the plate's, bound 23.4 "
    "mm; the subject-body fit is 38.5 mm behind and fails too",
    (
        7,
        "l",
    ): "DEFECT: mid-stance centre of pressure 36.1 mm behind the plate's, bound 23.4 "
    "mm" + TRANSFER.format("2.4 mm behind"),
}


def _cases(xfail: dict[tuple[int, str], str]) -> list:
    return [
        pytest.param(s, d, marks=pytest.mark.xfail(strict=True, reason=xfail[s, d]))
        if (s, d) in xfail
        else (s, d)
        for s in SUBJECTS
        for d in SIDES
    ]


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize(("subject", "side"), _cases(BRAKING_XFAIL))
def test_vdz_early_single_support_braking_matches_belts(
    subject: int, side: str
) -> None:
    belts = _belts(subject, side)["ffwd_bw_15_25"]
    got = _clip(subject, side)["ffwd_bw_15_25"]
    print(subject, side, got, belts.min(), belts.mean(), belts.max())
    assert belts.min() <= got <= belts.max()


@pytest.mark.biomech_refs(*DATA, *POPULATIONS)
@pytest.mark.parametrize(("subject", "side"), _cases(LATE_XFAIL))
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
@pytest.mark.parametrize(("subject", "side"), _cases(COP_XFAIL))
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
    4: "DEFECT: stance-foot forward slip mean +0.0258 m/s, above the +0.0155 m/s of the "
    "same contact points carried by the foot markers alone (median 0.0453 vs 0.0463 and "
    "midstance 0.037 vs 0.042 m/s pass); before the toes rested on the belt the clip "
    "had median 0.0452 vs 0.0450 and forward +0.0235 vs +0.0203 m/s",
    7: "DEFECT: stance-foot slip median 0.0320 m/s and forward mean +0.0400 m/s, above "
    "the 0.0307 and +0.0219 m/s of the same contact points carried by the foot markers "
    "alone (midstance 0.023 vs 0.026 m/s passes); before the toes rested on the belt "
    "the clip had median 0.0375 vs 0.0299 and forward +0.034 vs +0.030 m/s",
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
    meta = _fit(subject).meta
    r = meta["residuals"]
    belt = meta["belt_speed_nominal_mps"]
    markers = _marker_slip(subject)
    print(
        subject,
        r["root_speed_mps_fitted"],
        belt,
        {k: (r[k], v) for k, v in markers.items()},
    )
    assert abs(r["root_speed_mps_fitted"] / belt - 1.0) < SPEED_TOL
    for key, v in markers.items():
        assert abs(r[key]) <= abs(v), key


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize("subject", SUBJECTS)
def test_vdz_marker_residuals_bounded(subject: int) -> None:
    err = _fit(subject).meta["residuals"]["marker_error"]
    print(subject, err["rms_mm"], err["p99_mm"], err["max_mm"])
    assert err["rms_mm"] < MARKER_RMS_MM
    assert err["p99_mm"] < MARKER_P99_MM


@pytest.mark.biomech_refs(*DATA)
@pytest.mark.parametrize("subject", SUBJECTS)
def test_vdz_ankle_moment_compared_about_the_malleoli(subject: int) -> None:
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.biomechanics import joint_kinetics as jk  # noqa: PLC0415
    from myosuite.physics.joint_coupling import JointCouplings  # noqa: PLC0415

    f = _fit(subject)
    m, q = f.model, f.qpos
    rep = _workflow().belt_inverse_dynamics(
        m, q, f.meta, subject, TRIAL, f.markers, f.source
    )
    for side in SIDES:
        ank = rep[side]["ank"]
        print(subject, side, {k: v for k, v in ank.items() if "35_50" in k})
        assert np.isfinite(ank["malleoli_moment_35_50"])
    dt = 1.0 / float(f.meta["frequency"])
    tau = jk.kinematic_inverse_dynamics(
        m, q, cc.finite_difference_velocity(m, q, dt), dt, {}
    )
    j = m.joint("ankle_angle_r").id
    d = mujoco.MjData(m)
    anchor, axis = np.empty((len(q), 3)), np.empty((len(q), 3))
    for t, row in enumerate(q):
        d.qpos[:] = row
        mujoco.mj_kinematics(m, d)
        anchor[t], axis[t] = d.xanchor[j], d.xaxis[j]
    foot = (jk.proximal_moment(m, q, dt, "talus_r", anchor, {}) * axis).sum(1)
    qacc = np.gradient(cc.finite_difference_velocity(m, q, dt), dt, axis=0)
    cpl = JointCouplings.from_model(m)
    want = cc.coordinate_moment(m, cpl, q, tau - m.dof_armature * qacc, "ankle_angle_r")
    inner = slice(2, -2)
    err = np.sqrt(np.mean((foot[inner] - want[inner]) ** 2))
    assert err < 0.05 * np.sqrt(np.mean(want[inner] ** 2))


@functools.lru_cache(maxsize=1)
def _bounds() -> dict[str, float]:
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    sjk = _module("score_joint_kinetics", ROOT / "scripts" / "score_joint_kinetics.py")
    return sjk.plate_check_bounds(biomech_refs_root())


@pytest.mark.biomech_refs(*DATA, "gait/vanderzee2022/trial_look_up.xlsx")
@pytest.mark.parametrize(("subject", "side"), _cases(PLATE_XFAIL))
def test_vdz_clip_midstance_matches_its_plates(subject: int, side: str) -> None:
    got = _workflow().plate_check(_fit(subject), subject, TRIAL, side)
    b = _bounds()
    print(subject, side, {k: v for k, v in got.items() if k != "curves"}, b)
    assert got["n_stances"] >= 5
    assert abs(got["cop_offset_m"]) <= b["cop_m"], "centre of pressure"
    assert abs(got["ankle_offset_nm_kg"]) <= b["ankle_nm_kg"], "ankle"
