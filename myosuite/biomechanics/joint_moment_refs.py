# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured lower-limb joint moments: isometric, isokinetic and passive.

Readers of the staged reference data (``$MYOSUITE_BIOMECH_REFS``) that return
:class:`MomentPoint` records in ``myofullbody_v2`` joint coordinates:

* :func:`chen2025_points`: the Chen & Franklin (2025) compilation of 962
  datasets (``joint_strength/chen2025_moments``).
* :func:`hussain2016_points`: Hussain & Frey-Law (2016) ankle plantar- and
  dorsiflexion peak torque by angle and velocity.
* :func:`silder2007_points`: Silder et al. (2007) passive moment-angle curves as
  digitised by Uhlrich et al. (2022).
* :func:`anderson2007_points`: the Anderson et al. (2007) young-male surfaces
  (Eq. 9) at a grid of angles and velocities.

**Conventions.** Angles are the model's: hip flexion, hip adduction, hip
internal rotation, knee flexion, ankle dorsiflexion and subtalar inversion
positive. Velocities are positive concentric and negative eccentric. Torques are
signed along the model coordinate, as reported; active efforts are compared by
magnitude. In the Chen compilation positive velocities are concentric: of 663
pairs of a study measured at ``+v`` and ``-v``, 642 have the larger moment at
``-v`` (eccentric), although the file's header labels the sign the other way.

**Normalisation.** :meth:`MomentPoint.scaled` multiplies a torque by
``(m h)_person / (m h)_group``: muscle cross-section scales with ``m / h`` and
moment arms with ``h`` (the rule of the existing strength calibration).
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from myosuite.biomechanics import cmaes_calibration_refs as refs
from myosuite.core.fullbody_v2.reference_data import biomech_refs_path

CHEN_CSV = Path("joint_strength/chen2025_moments/chen2025_joint_moments_long.csv")
"""Chen & Franklin (2025) moment datasets (long form), under the reference-data root."""
HUSSAIN_CSV = Path("joint_strength/hussain2016/hussain2016_ankle_peak_torque_long.csv")
"""Hussain & Frey-Law (2016) Tables S1 and S2 (long form)."""
SILDER_CSV = Path("passive/silder2007_digitized_passive_moments_uhlrich2022.csv")
"""Silder et al. (2007) passive curves digitised by Uhlrich et al. (2022)."""

JOINTS = {
    "hip_flexion": "hip_flexion",
    "hip_adduction": "hip_adduction",
    "hip_rotation": "hip_rotation",
    "knee_angle": "knee_angle",
    "ankle_angle": "ankle_angle",
    "subtalar_angle": "subtalar_angle",
}
"""Model joint stems of the lower limb (right side gets ``_r``)."""

_DOF = (
    ("ankle plantar", "ankle_angle"),
    ("ankle dorsi", "ankle_angle"),
    ("ankle eversion", "subtalar_angle"),
    ("ankle inversion", "subtalar_angle"),
    ("hip abduction", "hip_adduction"),
    ("hip adduction", "hip_adduction"),
    ("hip external", "hip_rotation"),
    ("hip internal", "hip_rotation"),
    ("hip extension", "hip_flexion"),
    ("hip flexion", "hip_flexion"),
    ("knee extension", "knee_angle"),
    ("knee flexion", "knee_angle"),
)

DEFAULT_POSTURE: dict[str, dict[str, float]] = {
    "hip_flexion": {"knee_angle": 0.0},
    "hip_adduction": {"hip_flexion": 0.0, "knee_angle": 0.0},
    "hip_rotation": {"hip_flexion": 0.0, "knee_angle": 0.0},
    "knee_angle": {"hip_flexion": 90.0},
    "ankle_angle": {"knee_angle": 0.0},
    "subtalar_angle": {"knee_angle": 0.0, "ankle_angle": 0.0},
}
"""Postures [deg] assumed when a dataset does not state them (flagged ``posture``)."""

REFERENCE_MASS = 84.3
"""Reference person's body mass [kg] (the built model's mass)."""
REFERENCE_HEIGHT = 1.70
"""Reference person's stature [m] (Rajagopal 2016's generic model)."""


def dof_joint(text: str) -> str | None:
    """Model joint stem of a Chen DoF label (``"Knee extension(-)/flexion(+)"``)."""
    t = text.strip().lower()
    for prefix, stem in _DOF:
        if t.startswith(prefix):
            return stem
    return None


def action_of(measure_object: str) -> str | None:
    """``NORMATIVE_ACTIONS`` key of a Chen measure object (``"Knee extension"``)."""
    key = measure_object.strip().lower().replace(" ", "_")
    return key if key in refs.NORMATIVE_ACTIONS else None


@dataclass(frozen=True)
class Group:
    """A measured subject group.

    Attributes:
        n: Group size (0 if unknown).
        sex: ``"M"``, ``"F"`` or ``"B"`` (both).
        age: ``"Y"`` young, ``"M"`` middle, ``"O"`` old, ``"U"`` unknown.
        trained: Athletes or trained subjects (Chen's ``P`` suffix).
        mass: Mean body mass [kg].
        height: Mean stature [m].
        anthropometry_assumed: Mass or height filled in from other groups.
    """

    n: int
    sex: str
    age: str
    trained: bool
    mass: float
    height: float
    anthropometry_assumed: bool = False


@dataclass(frozen=True)
class MomentPoint:
    """One measured joint moment.

    Attributes:
        source: ``"chen2025"``, ``"hussain2016"``, ``"silder2007"`` or ``"anderson2007"``.
        study: Original study (the unit of hold-out splits).
        dataset: Dataset id, unique over sources.
        curve: Curve id, unique over sources (one posture/velocity sweep).
        kind: ``"isometric"``, ``"isokinetic"`` or ``"passive"``.
        measure: ``"total"`` (active + passive), ``"active"`` (passive subtracted),
            ``"passive"``, ``"peak"`` (peak over the movement, no angle) or
            ``"peak_angle"`` (peak moment and the angle where it occurred).
        action: ``NORMATIVE_ACTIONS`` key; for passive points ``"passive"``.
        joint: Tested model joint stem.
        angle_deg: Tested joint angle [deg], model convention; ``None`` for ``peak``.
        velocity_deg_s: Concentric (> 0) or eccentric (< 0) joint speed [deg/s].
        posture_deg: Other model joints [deg] (stems).
        torque_nm: Measured moment along the model coordinate [N m], signed.
        group: The subjects.
        assumed: What was assumed (``posture``, ``anthropometry``, ``angle``).
    """

    source: str
    study: str
    dataset: str
    curve: str
    kind: str
    measure: str
    action: str
    joint: str
    angle_deg: float | None
    velocity_deg_s: float
    posture_deg: dict[str, float]
    torque_nm: float
    group: Group
    assumed: tuple[str, ...] = field(default_factory=tuple)

    def scale(
        self, mass: float = REFERENCE_MASS, height: float = REFERENCE_HEIGHT
    ) -> float:
        """Factor ``(m h) / (m h)_group`` that carries a torque to the person."""
        return mass * height / (self.group.mass * self.group.height)

    def scaled(
        self, mass: float = REFERENCE_MASS, height: float = REFERENCE_HEIGHT
    ) -> float:
        """The torque scaled to the person [N m], signed."""
        return self.torque_nm * self.scale(mass, height)

    @property
    def effort_sign(self) -> int:
        """Sign of an effort's torque along the model coordinate (1 for passive)."""
        if self.action == "passive":
            return 1
        return refs.NORMATIVE_ACTIONS[self.action][2]


_SUBJECT_TYPE = re.compile(r"^([YMOU])([MFB])(P?)$")


def _group_fields(subject_type: str) -> tuple[str, str, bool]:
    m = _SUBJECT_TYPE.match(subject_type.strip())
    if m is None:
        return "U", "B", False
    return m.group(1), m.group(2), bool(m.group(3))


def _count(subject: str) -> int:
    return sum(int(x) for x in re.findall(r"(\d+)\s*[MFB]P?", subject.split("(")[0]))


def _float(x: str) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


_TERTIARY = re.compile(
    r"(hip flexion|knee flexion|ankle dorsiflexion)\s*(-?\d+(?:\.\d+)?)", re.I
)


def _tertiary(text: str) -> dict[str, float]:
    out = {}
    hits = _TERTIARY.findall(text or "")
    if len(hits) == 1:
        name, value = hits[0]
        out[dof_joint(name) or ""] = float(value)
    out.pop("", None)
    return out


def chen2025_points(path: str | Path | None = None) -> list[MomentPoint]:
    """Every lower-limb moment of the Chen & Franklin (2025) compilation.

    Isometric and passive rows: the primary DoF is the tested joint at
    ``primary_value``, the secondary DoF another joint at ``secondary_value``.
    Isokinetic rows: ``primary_value`` is the speed (positive concentric, see the
    module docstring), the secondary DoF the tested joint at ``secondary_value``
    (``nan`` for peak moments). The tertiary DoF names a fixed posture. Postures
    a dataset does not state take :data:`DEFAULT_POSTURE`; mass and height a
    group does not state take the mean of the groups of the same sex and age
    class that do. ``measureType`` maps to :attr:`MomentPoint.measure`: ``Total``,
    ``Active``, ``Passive``; isokinetic ``Peak``/``Peak+``/``Mean`` to ``peak``,
    ``Angle``/``Angle+`` to ``total`` and ``Angle (peak)`` to ``peak_angle``.
    ``Mean`` isokinetic moments (averages over the range) are dropped.

    Args:
        path: The long CSV; default :data:`CHEN_CSV` under the reference-data root.
    """
    path = biomech_refs_path(CHEN_CSV) if path is None else Path(path)
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.DictReader(fh))
    known: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        m, h = _float(r["subjectWeight_kg"]), _float(r["subjectHeight_cm"])
        age, sex, _ = _group_fields(r["subjectType"])
        if m and h:
            known[(age, sex)].append((m, h / 100.0))
    fallback = {k: tuple(np.mean(v, axis=0)) for k, v in known.items()}
    every = [x for v in known.values() for x in v]
    overall = tuple(np.mean(every, axis=0))
    out = []
    for r in rows:
        mtype = r["measureType"].strip()
        iso = r["group"] == "isometric_passive"
        passive = r["measurement"].startswith("Passive")
        if passive:
            action = "passive"
            joint = dof_joint(r["primaryDoF"])
        else:
            action = action_of(r["measureObject"])
            joint = None if action is None else refs.NORMATIVE_ACTIONS[action][0]
        if action is None or joint not in JOINTS:
            continue
        if iso:
            measure = mtype.lower()
            kind = "passive" if passive else "isometric"
            velocity = 0.0
        else:
            low = mtype.lower()
            if low.startswith("mean"):
                continue
            measure = (
                "peak_angle"
                if "(peak)" in low
                else ("peak" if low.startswith("peak") else "total")
            )
            kind = "isokinetic"
            velocity = float(r["primary_value"])
        dofs: dict[str, float] = {}
        assumed: list[str] = []
        if iso:
            pj, sj = dof_joint(r["primaryDoF"]), dof_joint(r["secondaryDoF"])
            if pj is not None:
                dofs[pj] = float(r["primary_value"])
            sv = _float(r["secondary_value"])
            if sj is not None and sv is not None and sj != pj:
                dofs[sj] = sv
        else:
            sj = dof_joint(r["secondaryDoF"])
            sv = _float(r["secondary_value"])
            if sj == joint and sv is not None:
                dofs[joint] = sv
        for k, v in _tertiary(r["tertiaryDoF"]).items():
            dofs.setdefault(k, v)
        angle = dofs.pop(joint, None)
        if angle is None and measure != "peak":
            continue
        posture = dict(dofs)
        for k, v in DEFAULT_POSTURE[joint].items():
            if k not in posture:
                posture[k] = v
                assumed.append("posture")
        age, sex, trained = _group_fields(r["subjectType"])
        m, h = _float(r["subjectWeight_kg"]), _float(r["subjectHeight_cm"])
        h = None if h is None else h / 100.0
        anth = False
        if not (m and h):
            fm, fh = fallback.get((age, sex), overall)
            m, h, anth = (m or fm), (h or fh), True
            assumed.append("anthropometry")
        ds = f"chen2025:{r['group']}:{r['dataset_no']}"
        out.append(
            MomentPoint(
                source="chen2025",
                study=r["reference"].strip(),
                dataset=ds,
                curve=f"{ds}:{r['curve']}:{velocity:g}"
                if kind != "isokinetic"
                else f"{ds}:{velocity:g}",
                kind=kind,
                measure=measure,
                action=action,
                joint=joint,
                angle_deg=angle,
                velocity_deg_s=velocity,
                posture_deg=posture,
                torque_nm=float(r["value"]),
                group=Group(_count(r["subject"]), sex, age, trained, m, h, anth),
                assumed=tuple(sorted(set(assumed))),
            )
        )
    return out


_HUSSAIN_GROUPS = {
    "male": Group(26, "M", "Y", False, 83.4, 1.798),
    "female": Group(27, "F", "Y", False, 62.9, 1.661),
}
"""Table 1 of Hussain & Frey-Law (2016): mean height, weight (age 27-30 yr)."""


def hussain2016_points(
    path: str | Path | None = None, *, include_flagged: bool = False
) -> list[MomentPoint]:
    """Hussain & Frey-Law (2016) ankle torque by angle and velocity (both sexes).

    The table's angles are positive in plantarflexion; they are negated to the
    model's convention. The protocol (Biodex, hip about 80 deg and knee about
    60 deg flexed) is the posture. Points flagged ``possible_hip_knee_contribution``
    (isometric plantarflexion at -10 and 0 deg) are dropped unless
    *include_flagged*, as the authors did for their adjusted surfaces; cells
    missing in more than half the subjects are blank and dropped.
    """
    path = biomech_refs_path(HUSSAIN_CSV) if path is None else Path(path)
    out = []
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            t = _float(r["peak_torque_mean_Nm"])
            if t is None or (r["flag"] and not include_flagged):
                continue
            action = f"ankle_{r['direction']}"
            v = float(r["velocity_deg_s"])
            sign = refs.NORMATIVE_ACTIONS[action][2]
            ds = f"hussain2016:{r['sex']}:{r['direction']}"
            out.append(
                MomentPoint(
                    source="hussain2016",
                    study="Hussain & Frey-Law (2016)",
                    dataset=ds,
                    curve=f"{ds}:{v:g}",
                    kind="isometric" if v == 0 else "isokinetic",
                    measure="total",
                    action=action,
                    joint="ankle_angle",
                    angle_deg=-float(r["ankle_angle_deg"]),
                    velocity_deg_s=v,
                    posture_deg={"hip_flexion": 80.0, "knee_angle": 60.0},
                    torque_nm=sign * t,
                    group=_HUSSAIN_GROUPS[r["sex"]],
                )
            )
    return out


SILDER_GROUP = Group(20, "B", "Y", False, 68.25, 1.732, anthropometry_assumed=True)
"""Silder 2007 Table 1 pooled: 9 men (79.2 kg, 1.82 m) and 11 women (59.3 kg, 1.66 m);
the pooled means are computed here (``anthropometry_assumed``)."""


def silder2007_points(path: str | Path | None = None) -> list[MomentPoint]:
    """Silder et al. (2007) passive moments (Uhlrich's digitisation), one curve per
    fixed posture. Moments are positive in hip flexion, knee flexion and ankle
    dorsiflexion, the model's convention."""
    path = biomech_refs_path(SILDER_CSV) if path is None else Path(path)
    cols = {
        "hip_flexion": "angle_col1_hip_flexion_deg",
        "knee_angle": "angle_col3_knee_angle_deg",
        "ankle_angle": "angle_col4_ankle_angle_deg",
    }
    stems = {"hip": "hip_flexion", "knee": "knee_angle", "ankle": "ankle_angle"}
    out = []
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            joint = stems[r["moment_joint"]]
            posture = {k: float(r[c]) for k, c in cols.items() if k != joint}
            key = ",".join(f"{k}={v:g}" for k, v in sorted(posture.items()))
            out.append(
                MomentPoint(
                    source="silder2007",
                    study="Silder et al. (2007)",
                    dataset=f"silder2007:{joint}",
                    curve=f"silder2007:{joint}:{key}",
                    kind="passive",
                    measure="passive",
                    action="passive",
                    joint=joint,
                    angle_deg=float(r[cols[joint]]),
                    velocity_deg_s=0.0,
                    posture_deg=posture,
                    torque_nm=float(r["passive_moment_Nm"]),
                    group=SILDER_GROUP,
                )
            )
    return out


def anderson2007_points(
    *, n_angles: int = 9, age_group: str = "18-25", sex: str = "M"
) -> list[MomentPoint]:
    """Anderson et al. (2007) active torque (Eq. 9) at the tested speeds, as points
    of the group's own mass and height (the protocol of
    :func:`~myosuite.biomechanics.cmaes_calibration_refs.anderson2007_protocol`)."""
    proto = refs.anderson2007_protocol(age_group=age_group, sex=sex, n_angles=n_angles)
    rows = refs.anderson2007_rows(age_group=age_group, sex=sex)
    out = []
    for s in proto.samples:
        stem = s.joint.rsplit("_", 1)[0]
        joint_key = s.curve.split("_", 1)[0]
        exertion = s.curve.split("_", 1)[1].split("@")[0]
        row = rows[(joint_key, exertion)]
        action = f"{joint_key}_{exertion}"
        v = math.degrees(s.velocity) * s.direction
        ds = f"anderson2007:{action}"
        out.append(
            MomentPoint(
                source="anderson2007",
                study="Anderson et al. (2007)",
                dataset=ds,
                curve=f"{ds}:{v:g}",
                kind="isometric" if v == 0 else "isokinetic",
                measure="active",
                action=action,
                joint=stem,
                angle_deg=math.degrees(s.angle),
                velocity_deg_s=round(v, 6),
                posture_deg={
                    k.rsplit("_", 1)[0]: math.degrees(x) for k, x in s.posture.items()
                },
                torque_nm=float(s.torque),
                group=Group(
                    0,
                    sex,
                    "Y",
                    False,
                    row["group_mean_mass_kg"],
                    row["group_mean_height_m"],
                ),
            )
        )
    return out


def all_points(sources: Sequence[str] | None = None) -> list[MomentPoint]:
    """Points of every reader (or the named *sources*)."""
    readers = {
        "chen2025": chen2025_points,
        "hussain2016": hussain2016_points,
        "silder2007": silder2007_points,
        "anderson2007": anderson2007_points,
    }
    out: list[MomentPoint] = []
    for name in sources or readers:
        out.extend(readers[name]())
    return out


def is_reference_group(g: Group, *, passive: bool = False) -> bool:
    """Young, untrained men (the reference person's peers).

    Passive data are scarce, so for them young groups of either sex count.
    """
    if g.trained or g.age != "Y":
        return False
    return passive or g.sex == "M"


__all__ = [
    "CHEN_CSV",
    "DEFAULT_POSTURE",
    "Group",
    "HUSSAIN_CSV",
    "JOINTS",
    "MomentPoint",
    "REFERENCE_HEIGHT",
    "REFERENCE_MASS",
    "SILDER_CSV",
    "SILDER_GROUP",
    "action_of",
    "all_points",
    "anderson2007_points",
    "chen2025_points",
    "dof_joint",
    "hussain2016_points",
    "is_reference_group",
    "silder2007_points",
]
