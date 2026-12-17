# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Medial-arch and first-MTP bone kinematics of Welte et al. 2023 (CC0).

Welte, Holowka, Kelly, Arndt & Rainbow 2023, *Front Bioeng Biotechnol* 11:1155439;
data doi 10.5061/dryad.866t1g1vt (``arch_recoil_data.mat``), not distributed with
MyoSuite: it lives under ``$MYOSUITE_BIOMECH_REFS/foot/welte2023/archives``.

Seven adults (subject codes ``PRFC002`` ... ``PRFC016``; 4 F) walk (1.6 m/s, 125 Hz)
and run (3.0 m/s, 250 Hz) once each, in minimal shoes. Biplanar videoradiography
tracks the tibia, talus, calcaneus, navicular, medial cuneiform, first metatarsal and
first proximal phalanx (:data:`BONES`) from maximum arch flattening to maximum MTP
dorsiflexion only (about 63-79 % to 87-91 % of walking stance); other frames are NaN.

- ``Tx[bone]``: 4x4 maps from CT space to x-ray space per frame, translation in mm.
  In x-ray space y points forward and z up (the tibia's lean the authors report is
  its angle from z to within 1-4 deg).
- Bone meshes (CT space, mm) and each bone's ``T_inertial`` frame.
- ``angles``: authors' joint angles [deg], distal relative to proximal, the first
  rotation of an ``xzy`` sequence of the two inertial frames, dorsiflexion positive,
  e.g. ``DP_calmet`` (first metatarsal on calcaneus, the arch angle; absolute, not
  zeroed: the unloaded value is the subject's ``arch_unloaded``) and ``DP_mt1ph1``
  (first MTP). ``DP_talnav``, ``DP_navcmm`` and ``DP_cmmmt1`` start at 0 at the first
  tracked frame.
- ``stance_pct``: per-frame percent of stance; key frames are 0-based indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

BONES = ("tib", "tal", "cal", "nav", "cmm", "mt1", "ph1")
"""Tracked bones: tibia, talus, calcaneus, navicular, medial cuneiform, first
metatarsal, first proximal phalanx."""

ANGLES = ("DP_calmet", "DP_tibtal", "DP_mt1ph1", "DP_cmmmt1", "DP_navcmm", "DP_talnav")
"""Sagittal joint angles of the deposit [deg]."""

DATA_FILE = Path("foot") / "welte2023" / "archives" / "arch_recoil_data.mat"
"""The deposit, relative to the reference-data root."""


@dataclass(frozen=True)
class Bone:
    """One subject's bone from CT.

    Attributes:
        points: Mesh vertices ``(n, 3)`` in CT space [mm].
        inertial: ``T_inertial`` 4x4 frame in CT space (translation in mm).
    """

    points: np.ndarray
    inertial: np.ndarray


@dataclass(frozen=True)
class Subject:
    """Anonymised subject record.

    Attributes:
        code: Subject code (``PRFC0xx``).
        mass: [kg].
        height: [m].
        arch_unloaded: Unloaded ``DP_calmet`` [deg].
        bones: :data:`BONES` -> :class:`Bone`.
    """

    code: str
    mass: float
    height: float
    arch_unloaded: float
    bones: dict[str, Bone]


@dataclass(frozen=True)
class Trial:
    """One stance.

    Attributes:
        subject: Subject code.
        condition: ``"walk"`` or ``"run"``.
        stance_pct: Percent of stance per frame ``(T,)``.
        tracked: Indices of the frames with bone transforms.
        transforms: :data:`BONES` -> ``(T, 4, 4)`` CT-to-x-ray maps [mm] (NaN off
            *tracked*).
        angles: :data:`ANGLES` -> ``(T,)`` [deg].
        key_frames: ``max_archFlat``, ``max_mtpDP``, ``match_tib``,
            ``anteriorGRFPropulsion`` as 0-based frame indices.
    """

    subject: str
    condition: str
    stance_pct: np.ndarray
    tracked: np.ndarray
    transforms: dict[str, np.ndarray]
    angles: dict[str, np.ndarray]
    key_frames: dict[str, int]


def dataset_root(refs: Path) -> Path:
    """The Welte folder under the reference-data root *refs*."""
    return Path(refs) / "foot" / "welte2023"


@cache
def load(path: Path) -> tuple[tuple[Trial, ...], dict[str, Subject]]:
    """Read ``arch_recoil_data.mat``.

    Args:
        path: The ``.mat`` file.

    Returns:
        The trials and the subjects by code.
    """
    from scipy.io import loadmat  # noqa: PLC0415

    m = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    subjects = {}
    for s in np.atleast_1d(m["subjStruct"]):
        bones = {
            b: Bone(
                np.asarray(getattr(s.bones, b).pts, float),
                np.asarray(getattr(s.bones, b).T_inertial, float),
            )
            for b in BONES
        }
        subjects[str(s.subject)] = Subject(
            str(s.subject),
            float(s.weight),
            float(s.height),
            float(s.archUnloaded),
            bones,
        )
    trials = []
    for d in np.atleast_1d(m["dataStruct"]):
        tx = {b: np.moveaxis(np.asarray(getattr(d.Tx, b), float), 2, 0) for b in BONES}
        tracked = np.flatnonzero(~np.isnan(tx["cal"]).any(axis=(1, 2)))
        trials.append(
            Trial(
                subject=str(d.subject),
                condition=str(d.trial),
                stance_pct=np.asarray(d.stance_frames, float),
                tracked=tracked,
                transforms=tx,
                angles={a: np.asarray(getattr(d.angles, a), float) for a in ANGLES},
                key_frames={
                    k: int(getattr(d.keyFrames, k)) - 1 for k in d.keyFrames._fieldnames
                },
            )
        )
    return tuple(trials), subjects


def sagittal_angle(
    trial: Trial, subject: Subject, proximal: str, distal: str
) -> np.ndarray:
    """The deposit's angle convention recomputed from the transforms [deg] ``(T,)``.

    The first angle of an extrinsic ``xzy`` decomposition of the distal bone's
    inertial frame relative to the proximal one's (it reproduces ``DP_calmet`` and
    ``DP_mt1ph1``).
    """
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    out = np.full(len(trial.stance_pct), np.nan)
    rp, rd = (
        subject.bones[proximal].inertial[:3, :3],
        subject.bones[distal].inertial[:3, :3],
    )
    for i in trial.tracked:
        a = trial.transforms[proximal][i, :3, :3] @ rp
        b = trial.transforms[distal][i, :3, :3] @ rd
        out[i] = Rotation.from_matrix(a.T @ b).as_euler("xzy", degrees=True)[0]
    return out


def sphere_fit(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares sphere ``(centre, radius)`` through *points* ``(n, 3)``."""
    a = np.c_[2.0 * points, np.ones(len(points))]
    x = np.linalg.lstsq(a, (points**2).sum(axis=1), rcond=None)[0]
    return x[:3], float(np.sqrt(x[3] + x[:3] @ x[:3]))


def long_axis(points: np.ndarray) -> np.ndarray:
    """Unit principal (longest) axis of a point cloud."""
    return np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][0]


def metatarsal_head(
    subject: Subject, depth_fraction: float = 0.2
) -> tuple[np.ndarray, float]:
    """Sphere fitted to the distal *depth_fraction* of the first metatarsal [mm, CT].

    The distal end is the end of the long axis nearer the proximal phalanx.
    """
    p = subject.bones["mt1"].points
    u = long_axis(p)
    if (subject.bones["ph1"].points.mean(axis=0) - p.mean(axis=0)) @ u < 0:
        u = -u
    s = (p - p.mean(axis=0)) @ u
    return sphere_fit(p[s > s.max() - depth_fraction * np.ptp(s)])


def helical_axis(
    t1: np.ndarray, t2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Finite helical axis of the motion from pose *t1* to *t2* (4x4 maps).

    Returns:
        A point on the axis (nearest the origin), its unit direction and the
        rotation angle [deg].
    """
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    t = t2 @ np.linalg.inv(t1)
    r, d = t[:3, :3], t[:3, 3]
    rv = Rotation.from_matrix(r).as_rotvec()
    angle = float(np.linalg.norm(rv))
    n = rv / angle
    p = np.linalg.lstsq(np.eye(3) - r, d - (d @ n) * n, rcond=None)[0]
    return p - (p @ n) * n, n, float(np.degrees(angle))


def mtp_axis_offset(trial: Trial, subject: Subject) -> tuple[float, float]:
    """Distance [mm] of the first MTP's axis from the first metatarsal head's centre.

    The axis is the finite helical axis of the proximal phalanx relative to the
    first metatarsal between the first and last tracked frames.

    Returns:
        The distance and the rotation angle [deg].
    """

    def rel(i: int) -> np.ndarray:
        return np.linalg.inv(trial.transforms["mt1"][i]) @ trial.transforms["ph1"][i]

    p, n, angle = helical_axis(rel(trial.tracked[0]), rel(trial.tracked[-1]))
    centre, _ = metatarsal_head(subject)
    v = centre - p
    return float(np.linalg.norm(v - (v @ n) * n)), angle
