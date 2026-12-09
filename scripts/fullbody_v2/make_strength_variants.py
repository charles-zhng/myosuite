#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Regenerate ``myosuite/core/fullbody_v2/data/strength_variants.json``.

Fits peak-force multipliers of ``myofullbody_v2`` to normative human isometric
strength for each reference person and tendon model, from the staged reference data
(``$MYOSUITE_BIOMECH_REFS/joint_strength``; every target cites its file, row and
manifest hash), and writes the loader's variants file plus a full report.

Design (see the variants file's ``design`` block):

* Targets: maximal isometric active torque of healthy young adults, per joint
  action at the source's posture, scaled to the person by body mass x height
  (``T ∝ m h``: PCSA ∝ muscle volume / fiber length ∝ m h / h, moment arm ∝ h).
  Concentric/eccentric data and sources not fitted are held out.
* Parameters: ``log k_F = R:<region> + F:<group>`` (strength groups of
  :func:`myosuite.core.fullbody_v2.strength_variants.strength_group`), group prior
  ``N(0, 0.5²)`` around its region, region prior ``N(0, 1)``; optimal fiber lengths
  stay at their OpenSim values.

Example::

    python scripts/fullbody_v2/make_strength_variants.py --device cuda \
        --out-dir $SCRATCH/myofullbody_v2/calibration/g6_variants
    # the unmodified body (all passes off), added to the existing file
    python scripts/fullbody_v2/make_strength_variants.py --base native \
        --persons ref_male --tendons rigid --merge --check --out-dir <reports>
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from myosuite.biomechanics import cmaes_calibration as cc
from myosuite.biomechanics import cmaes_calibration_refs as refs
from myosuite.biomechanics.cmaes import CMAESConfig
from myosuite.biomechanics.parity_contracts import jsonable
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import strength_variants as sv
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
from myosuite.physics import elastic_muscle as em

REFS = biomech_refs_root()
STRENGTH = REFS / "joint_strength"
RAJAGOPAL_SPECIFIC_TENSION = 60.0
"""N/cm², Rajagopal et al. 2016 Sec. II.B (read in PMC5507211)."""
SPECIFIC_TENSION_RANGE = (15.0, 100.0)
"""N/cm², the range of mammalian estimates Rajagopal et al. 2016 cite ("from 15 ...
to over 100")."""


@dataclass(frozen=True)
class Person:
    """A reference person.

    Attributes:
        sex: ``"M"`` or ``"F"``.
        mass: Body mass [kg].
        height: Stature [m].
        age: Age [yr].
        scaled: Scale the body isotropically to ``height / MODEL_STATURE``.
        note: Where the numbers come from.
    """

    sex: str
    mass: float
    height: float
    age: float
    scaled: bool = False
    note: str = ""

    @property
    def height_scale(self) -> float:
        """Isotropic body scale of the person (1 when not scaled)."""
        return self.height / MODEL_STATURE if self.scaled else 1.0


MODEL_STATURE = 1.70
"""Stature of the unscaled model [m] (Rajagopal et al. 2016's generic model)."""
_CAMARGO_NOTE = (
    "Camargo 2021 {} (SubjectInfo.csv mass and height). Body scaled isotropically "
    "to the subject's stature (height / 1.70 m), mass follows the volume (no "
    "total-mass field in FullbodyV2SpecConfig). The authors' scaled .osim is not "
    "used: its factors are relative to gait2392, not Rajagopal, and myo_sim's "
    "reader takes the FrameGeometry display scale (0.2) as the body scale (8.2 kg body)."
)

PERSONS = {
    "ref_male": Person(
        "M",
        84.3,
        1.70,
        25.0,
        note=(
            "Young adult male matched to the model: 84.3 kg is the built model's "
            "mass; 1.70 m is the stature of Rajagopal et al. 2016's generic model "
            "('bony geometry and dimensions reflect those of a 75 kg, 170 cm tall "
            "male', Sec. II.A, PMC5507211); the built v2 measures 1.69 m from toe "
            "to head mesh at qpos0."
        ),
    ),
    "AB06": Person(
        "M",
        74.84,
        1.80,
        20.0,
        scaled=True,
        note=_CAMARGO_NOTE.format("AB06"),
    ),
    "AB07": Person(
        "M",
        55.34,
        1.65,
        20.0,
        scaled=True,
        note=_CAMARGO_NOTE.format("AB07"),
    ),
}
"""Reference persons."""


@dataclass(frozen=True)
class Source:
    """How one staged table row set becomes targets.

    Attributes:
        folder: Folder under ``joint_strength``.
        actions: Joint actions to take.
        posture: Joint action -> other model joints [deg] (stems).
        sex: Rows of this sex.
        contraction: ``"isometric"``, ``"concentric"`` or ``"eccentric"``.
        role: ``"fit"`` or ``"heldout"``.
        weight: Sample weight in the fit.
        angle: Joint action -> tested angle [deg] where the table leaves it empty.
        anthropometry: ``(mass, height)`` of the sample where the table has none.
        statuses: Row statuses accepted.
        row_filter: Extra row predicate.
        note: Why/how this source is used.
    """

    folder: str
    actions: tuple[str, ...]
    posture: dict[str, dict[str, float]]
    sex: str = "M"
    contraction: str = "isometric"
    role: str = "fit"
    weight: float = 1.0
    angle: dict[str, float] = field(default_factory=dict)
    anthropometry: tuple[float, float] | None = None
    statuses: tuple[str, ...] = ("transcribed",)
    row_filter: Callable[[dict[str, str]], bool] | None = None
    note: str = ""


_HOLZ_SHOULDER = {"elbow_flexion": 0.0, "pro_sup": 0.0, "flexion": 0.0}
_HOLZ_ELBOW = {"shoulder_elv": 0.0, "pro_sup": -90.0, "flexion": 0.0}
_HOLZ_WRIST = {"shoulder_elv": 0.0, "elbow_flexion": 90.0, "pro_sup": 90.0}
_DELP = {"elv_angle": 0.0, "shoulder_elv": 90.0, "elbow_flexion": 90.0, "pro_sup": 0.0}
_HARBO_UPPER = {"shoulder_elv": 0.0, "elbow_flexion": 90.0, "pro_sup": 0.0}

TABLE_SOURCES: tuple[Source, ...] = (
    Source(
        "holzbaur2007_upper_limb",
        (
            "shoulder_abduction",
            "shoulder_adduction",
            "elbow_flexion",
            "elbow_extension",
            "wrist_flexion",
            "wrist_extension",
        ),
        {
            "shoulder_abduction": _HOLZ_SHOULDER,
            "shoulder_adduction": _HOLZ_SHOULDER,
            "elbow_flexion": _HOLZ_ELBOW,
            "elbow_extension": _HOLZ_ELBOW,
            "wrist_flexion": _HOLZ_WRIST,
            "wrist_extension": _HOLZ_WRIST,
        },
        note="Male means (Table 1); single posture per joint.",
    ),
    Source(
        "aronis2026_shoulder_flexion",
        ("shoulder_flexion",),
        {"shoulder_flexion": {"elbow_flexion": 0.0, "pro_sup": 0.0}},
        note="Standing, straight arm, 90-160 deg elevation; net torque (gravity added back).",
    ),
    Source(
        "delp1996_wrist",
        ("wrist_radial_deviation", "wrist_ulnar_deviation"),
        {
            "wrist_radial_deviation": _DELP,
            "wrist_ulnar_deviation": _DELP,
        },
        weight=0.5,
        anthropometry=(81.6, 1.778),
        note=(
            "Table 1 at full radial (+29), neutral and full ulnar (-35 deg). Height "
            "and mass not reported: taken as Holzbaur 2007's male means (same lab); "
            "half weight for that assumption."
        ),
    ),
    Source(
        "delp1996_wrist",
        ("wrist_flexion", "wrist_extension"),
        {
            "wrist_flexion": {**_DELP, "pro_sup": -90.0},
            "wrist_extension": {**_DELP, "pro_sup": -90.0},
        },
        role="heldout",
        anthropometry=(81.6, 1.778),
        statuses=("unverified",),
        note="Fig. 2 curves digitised by eye (unverified); held out.",
    ),
    Source(
        "chen2026_elbow_flexion",
        ("elbow_flexion",),
        {"elbow_flexion": {"shoulder_elv": 0.0, "pro_sup": -90.0}},
        role="heldout",
        row_filter=lambda r: "full supination" in r["posture"],
        note="Supinated rows; absolute values low (README), held out.",
    ),
    Source(
        "mcneill1980_trunk",
        ("trunk_flexion", "trunk_extension", "trunk_lateral_bending"),
        dict.fromkeys(
            ("trunk_flexion", "trunk_extension", "trunk_lateral_bending"), {}
        ),
        angle=dict.fromkeys(
            ("trunk_flexion", "trunk_extension", "trunk_lateral_bending"), 0.0
        ),
        anthropometry=(78.1, 1.77),
        row_filter=lambda r: r["age_group"] == "<=30",
        note=(
            "Men <=30 yr (Table 3), upright, pelvis fixed, moment about L5-S1; "
            "subgroup anthropometry not printed: all healthy men's means (78.1 kg, "
            "1.77 m). Left and right bending both used."
        ),
    ),
    Source(
        "perez2002_trunk",
        ("trunk_axial_rotation",),
        {"trunk_axial_rotation": {}},
        note="Men (Table 1), upright; the only trunk axial-rotation source (moment 'at L3-L4').",
    ),
    Source(
        "perez2002_trunk",
        ("trunk_flexion", "trunk_extension", "trunk_lateral_bending"),
        dict.fromkeys(
            ("trunk_flexion", "trunk_extension", "trunk_lateral_bending"), {}
        ),
        role="heldout",
        note="Men (Table 1), moments 'at L3-L4': held out against McNeill's L5-S1 fit.",
    ),
    Source(
        "welsh2020_hip_abduction",
        ("hip_abduction", "hip_adduction"),
        dict.fromkeys(
            ("hip_abduction", "hip_adduction"),
            {"hip_flexion": 0.0, "hip_rotation": 0.0, "knee_angle": 0.0},
        ),
        note="Young men, side-lying, straight leg, 0/10/20 deg abduction (set angles).",
    ),
    Source(
        "goncalves2021_hip",
        ("hip_internal_rotation", "hip_external_rotation"),
        dict.fromkeys(
            ("hip_internal_rotation", "hip_external_rotation"),
            {"hip_flexion": 90.0, "knee_angle": 90.0},
        ),
        sex="pooled",
        weight=0.5,
        angle={"hip_internal_rotation": 0.0, "hip_external_rotation": 0.0},
        row_filter=lambda r: r["posture"].startswith("sitting"),
        note=(
            "Biodex, seated hip/knee 90 deg; the only hip-rotation torque source with "
            "anthropometry; 50% women (pooled) and rotation angle not stated (0 "
            "assumed): half weight."
        ),
    ),
    Source(
        "goncalves2021_hip",
        ("hip_abduction", "hip_adduction"),
        dict.fromkeys(
            ("hip_abduction", "hip_adduction"),
            {"hip_flexion": 0.0, "hip_rotation": 0.0, "knee_angle": 0.0},
        ),
        sex="pooled",
        role="heldout",
        row_filter=lambda r: "Biodex" in r["posture"],
        note="Biodex side-lying at 15 deg abduction, pooled sexes: held out.",
    ),
    Source(
        "alfuth2016_ankle",
        ("ankle_inversion", "ankle_eversion"),
        dict.fromkeys(
            ("ankle_inversion", "ankle_eversion"),
            {"hip_flexion": 60.0, "knee_angle": 60.0, "ankle_angle": -10.0},
        ),
        sex="pooled",
        weight=0.5,
        row_filter=lambda r: "Cybex" in r["posture"],
        note=(
            "Cybex isometric, seated, ankle 10 deg plantarflexed, subtalar neutral "
            "(assumed); 40% women (pooled): half weight. Hip/knee 60 deg assumed."
        ),
    ),
    Source(
        "gonosova2018_ankle",
        ("ankle_inversion", "ankle_eversion"),
        dict.fromkeys(
            ("ankle_inversion", "ankle_eversion"),
            {"hip_flexion": 80.0, "knee_angle": 70.0, "ankle_angle": -10.0},
        ),
        sex="pooled",
        contraction="concentric",
        role="heldout",
        angle={"ankle_inversion": 0.0, "ankle_eversion": 0.0},
        note="Concentric 30 deg/s, peak angle not reported (0 assumed): held out.",
    ),
    Source(
        "meyer2013_hip",
        ("hip_abduction",),
        {"hip_abduction": {"hip_flexion": 0.0, "hip_rotation": 0.0, "knee_angle": 0.0}},
        sex="pooled",
        role="heldout",
        note="Isometric 10 deg abduction, mean age 44: held out.",
    ),
    Source(
        "harbo2012",
        (
            "shoulder_abduction",
            "elbow_flexion",
            "wrist_flexion",
            "hip_flexion",
            "knee_extension",
            "ankle_dorsiflexion",
        ),
        {
            "shoulder_abduction": _HARBO_UPPER,
            "elbow_flexion": _HARBO_UPPER,
            "wrist_flexion": _HARBO_UPPER,
            "hip_flexion": {"knee_angle": 90.0},
            "knee_extension": {"hip_flexion": 90.0},
            "ankle_dorsiflexion": {"hip_flexion": 90.0, "knee_angle": 30.0},
        },
        role="heldout",
        angle={
            "shoulder_abduction": 0.0,
            "elbow_flexion": 90.0,
            "wrist_flexion": 0.0,
            "hip_flexion": 90.0,
            "knee_extension": 90.0,
            "ankle_dorsiflexion": 0.0,
        },
        row_filter=lambda r: r["age_group"] == "<30",
        note=(
            "Youngest male age group (Table 5), 'neutral joint positions' not "
            "defined: angles and postures assumed (Biodex seated defaults); held out."
        ),
    ),
)
"""Staged tables and how they are used."""

ANDERSON = {
    "fit": "Anderson 2007 18-25 M, isometric (Eq. 9 at 0 rad/s), 9 angles per curve",
    "heldout": "Anderson 2007 18-25 M, concentric 60/120 (hip, ankle) or 75/150 (knee) deg/s and eccentric 60/75 deg/s",
}


_ANDERSON_ACTION = {
    ("hip_flexion", 1): "hip_flexion",
    ("hip_flexion", -1): "hip_extension",
    ("knee_angle", 1): "knee_flexion",
    ("knee_angle", -1): "knee_extension",
    ("ankle_angle", 1): "ankle_dorsiflexion",
    ("ankle_angle", -1): "ankle_plantarflexion",
}


@dataclass
class Item:
    """A target with its provenance."""

    target: refs.StrengthTarget
    role: str
    source: str
    row: int | None
    status: str
    note: str = ""


def _float(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def anderson_items(person: Person, *, n_angles: int = 9) -> list[Item]:
    """Anderson 2007 young-male surfaces for *person* (``C1 ∝ m g h``)."""
    out = []
    for role, vel in (("fit", (0,)), ("heldout", None)):
        velocities = (
            {"hip": vel, "knee": vel, "ankle": vel}
            if vel
            else {
                "hip": (60, 120, -60),
                "knee": (75, 150, -75),
                "ankle": (60, 120, -60),
            }
        )
        proto = refs.anderson2007_protocol(
            age_group="18-25",
            sex="M",
            n_angles=n_angles,
            velocities_deg_s=velocities,
            mass=person.mass,
            height=person.height,
        )
        for s in proto.samples:
            action = _ANDERSON_ACTION[(s.joint.rsplit("_", 1)[0], s.direction)]
            posture = {
                k.rsplit("_", 1)[0]: math.degrees(v) for k, v in s.posture.items()
            }
            out.append(
                Item(
                    refs.StrengthTarget(
                        action,
                        math.degrees(s.angle),
                        abs(float(s.torque)),
                        posture,
                        velocity_deg_s=math.degrees(s.velocity) * s.direction,
                        label=f"anderson2007:{s.curve}",
                    ),
                    role,
                    "anderson2007",
                    None,
                    "transcribed",
                )
            )
    return out


def table_items(
    person: Person, sources: Sequence[Source] = TABLE_SOURCES
) -> list[Item]:
    """Targets of the staged tables for *person* (scaled by ``m h``)."""
    out = []
    for src in sources:
        path = STRENGTH / src.folder / f"{src.folder}_strength.csv"
        with path.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        for i, r in enumerate(rows):
            if (
                r["joint_action"] not in src.actions
                or r["sex"] != src.sex
                or r["contraction"] != src.contraction
                or r["status"] not in src.statuses
                or r["statistic"] not in ("mean", "median")
                or (src.row_filter is not None and not src.row_filter(r))
            ):
                continue
            torque = _float(r["torque_nm"])
            angle = _float(r["tested_angle_deg"])
            angle = src.angle.get(r["joint_action"]) if angle is None else angle
            m, h = _float(r["mean_mass_kg"]), _float(r["mean_height_m"])
            if m is None or h is None:
                if src.anthropometry is None:
                    continue
                m, h = src.anthropometry
            if torque is None or angle is None:
                continue
            vel = _float(r["velocity_deg_s"]) or 0.0
            if src.contraction == "eccentric":
                vel = -vel
            out.append(
                Item(
                    refs.StrengthTarget(
                        r["joint_action"],
                        angle,
                        torque * person.mass * person.height / (m * h),
                        src.posture[r["joint_action"]],
                        velocity_deg_s=vel,
                        label=f"{src.folder}:{r['joint_action']}@{vel:g}deg/s",
                        weight=src.weight,
                    ),
                    src.role,
                    src.folder,
                    i + 2,
                    r["status"],
                    src.note,
                )
            )
    return out


def items_for(person: Person) -> list[Item]:
    """Every fit and held-out target of *person*."""
    return anderson_items(person) + table_items(person)


def variant_name(person: str, tendon: str, passes: str) -> str:
    """``<person>_<tendon>`` on the v2 muscles, ``<person>_native_<tendon>`` on the native ones."""
    return f"{person}_{tendon}" if passes == "v2" else f"{person}_{passes}_{tendon}"


def person_key(name: str) -> str:
    """The :data:`PERSONS` key of variant *name* (inverse of :func:`variant_name`)."""
    return name.rsplit("_", 1)[0].removesuffix("_native")


def base_config(
    person: Person, elastic: bool, passes: str = "v2"
) -> FullbodyV2SpecConfig:
    """The body a variant is fitted on."""
    cfg = sv.base_body(passes, elastic)
    return dataclasses.replace(cfg, scales=sv.stature_scales(cfg, person.height_scale))


def compile_cfg(cfg: FullbodyV2SpecConfig) -> mujoco.MjModel:
    """Compile *cfg* (callbacks suspended)."""
    return em.compile_spec(build_fullbody_v2_spec(cfg))


def manifest_entries(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Manifest id, path and sha256 of each staged file used."""
    man = json.loads((REFS / "manifest.json").read_text())
    by_path = {e["path"]: e for e in man["entries"]}
    out = []
    for p in sorted(set(paths)):
        rel = str(p.relative_to(REFS))
        e = by_path.get(rel, {})
        out.append(
            {
                "path": rel,
                "manifest_id": e.get("id"),
                "manifest_sha256": e.get("sha256"),
                "sha256": _sha(p),
                "citation": e.get("citation"),
                "status": e.get("status"),
            }
        )
    return out


def _group_of(name: str) -> tuple[str, str]:
    return sv.strength_group(name)


def specific_tension(
    groups: dict[str, list[str]], k: dict[str, float]
) -> dict[str, Any]:
    """Implied specific tension of the Rajagopal leg muscles [N/cm²]."""
    leg = {
        g: RAJAGOPAL_SPECIFIC_TENSION * v
        for g, v in k.items()
        if sv.strength_group(groups[g][0])[0] == "leg"
    }
    lo, hi = SPECIFIC_TENSION_RANGE
    return {
        "reference_n_per_cm2": RAJAGOPAL_SPECIFIC_TENSION,
        "reference": "Rajagopal et al. 2016 Sec. II.B: F0 = 60 N/cm^2 x PCSA (leg muscles only)",
        "reported_range_n_per_cm2": [lo, hi],
        "leg_groups_n_per_cm2": leg,
        "leg_groups_outside_range": sorted(
            g for g, s in leg.items() if not lo <= s <= hi
        ),
        "note": (
            "Arm (MoBL-ARMS) and lumbar (Christophy 2012) peak forces come from "
            "other sources whose specific tension was not verified here; their "
            "multipliers are relative to those sources' F0."
        ),
    }


def _summ(per_key: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """Median, worst and median signed error, relative to each curve's peak target."""
    return {
        k: {
            "n": len(v),
            "median_rel_err": float(np.median(np.abs(v))),
            "worst_rel_err": float(np.max(np.abs(v))),
            "median_signed_rel_err": float(np.median(v)),
        }
        for k, v in sorted(per_key.items())
    }


def evaluate_items(
    model: mujoco.MjModel,
    items: Sequence[Item],
    param: cc.Parameterisation,
    theta: np.ndarray,
    *,
    device: str,
) -> dict[str, Any]:
    """Model vs target per sample and per joint action, at θ = 0 and at *theta*."""
    protocol, ratios = refs.normative_protocol(
        model, [i.target for i in items], name="eval"
    )
    geom = cc.probe_protocol(model, protocol)
    p = _restrict(param, list(geom.names))
    ev = cc.TorqueEvaluator(geom, p, device=device)
    th = np.asarray(theta)[None]
    with torch.no_grad():
        before = ev.torque(torch.zeros(1, p.size)).cpu().numpy()[0]
        after = ev.torque(torch.as_tensor(th)).cpu().numpy()[0]
    peak: dict[str, float] = defaultdict(float)
    for it in items:
        peak[it.target.label] = max(peak[it.target.label], it.target.torque_nm)
    rows, rel0, rel1 = [], defaultdict(list), defaultdict(list)
    for it, s, ratio, t0, t1 in zip(
        items, protocol.samples, ratios, before, after, strict=True
    ):
        tgt = abs(float(s.torque)) / ratio
        m0, m1 = s.direction * t0 / ratio, s.direction * t1 / ratio
        key = f"{it.target.action}@{it.target.velocity_deg_s:g}deg/s"
        rel0[key].append((m0 - tgt) / peak[it.target.label])
        rel1[key].append((m1 - tgt) / peak[it.target.label])
        rows.append(
            {
                "action": it.target.action,
                "angle_deg": it.target.angle_deg,
                "velocity_deg_s": it.target.velocity_deg_s,
                "posture_deg": dict(it.target.posture_deg),
                "source": it.source,
                "row": it.row,
                "status": it.status,
                "label": it.target.label,
                "target_nm": tgt,
                "transmission": ratio,
                "before_nm": m0,
                "after_nm": m1,
            }
        )
    return {"samples": rows, "before": _summ(rel0), "after": _summ(rel1)}


def _restrict(param: cc.Parameterisation, names: list[str]) -> cc.Parameterisation:
    """*param* over another muscle list (rows by name; unlisted muscles get zeros)."""
    idx = {n: i for i, n in enumerate(param.muscles)}
    fmap = np.zeros((len(names), param.size))
    for r, n in enumerate(names):
        if n in idx:
            fmap[r] = param.force_map[idx[n]]
        else:
            region, group = sv.strength_group(n)
            for c, pn in enumerate(param.names):
                if pn in (f"R:{region}", f"F:{group}"):
                    fmap[r, c] = 1.0
    return dataclasses.replace(
        param, muscles=tuple(names), force_map=fmap, length_map=np.zeros_like(fmap)
    )


def opensim_parity(
    model: mujoco.MjModel, param: cc.Parameterisation, theta: np.ndarray, *, device: str
) -> dict[str, Any]:
    """Rajagopal leg isometric parity before/after: uniform scale vs shape error.

    Per curve, ``log(model/OpenSim)`` splits into its median (uniform-scale
    component) and the residual (shape error).
    """
    protocol = refs.opensim_isometric_protocol(
        stride=2, coordinates=[c for c in refs.LEG_COORDINATES if c.endswith("_r")]
    )
    geom = cc.probe_protocol(model, protocol)
    p = _restrict(param, list(geom.names))
    ev = cc.TorqueEvaluator(geom, p, device=device)
    with torch.no_grad():
        t0 = ev.torque(torch.zeros(1, p.size)).cpu().numpy()[0]
        t1 = ev.torque(torch.as_tensor(np.asarray(theta)[None])).cpu().numpy()[0]
    out: dict[str, Any] = {}
    for tag, t in (("before", t0), ("after", t1)):
        per: dict[str, list[float]] = defaultdict(list)
        for s, x, y in zip(protocol.samples, t, geom.target, strict=True):
            if abs(y) > 1.0 and x * y > 0:
                per[f"{s.joint}{'+' if s.direction > 0 else '-'}"].append(
                    math.log(x / y)
                )
        out[tag] = {
            k: {
                "uniform_scale": float(math.exp(np.median(v))),
                "shape_rms_log": float(
                    np.sqrt(np.mean((np.array(v) - np.median(v)) ** 2))
                ),
                "n": len(v),
            }
            for k, v in sorted(per.items())
        }
    return out


def floor_leg_groups(
    param: cc.Parameterisation, theta: np.ndarray
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Raise leg groups whose fitted specific tension is below the reported floor.

    Leg peak forces are Rajagopal's 60 N/cm² x PCSA, so a leg group's total
    multiplier ``k`` means ``60 k`` N/cm²; groups below ``SPECIFIC_TENSION_RANGE[0]``
    are set to it (their deviation raised, the region scale kept).
    """
    out = np.array(theta, dtype=float)
    floor = SPECIFIC_TENSION_RANGE[0] / RAJAGOPAL_SPECIFIC_TENSION
    floored = {}
    names = list(param.names)
    for i, n in enumerate(names):
        if not n.startswith("F:"):
            continue
        region = sv.strength_group(param.groups[n][0])[0]
        if region != "leg":
            continue
        r = out[names.index(f"R:{region}")]
        if math.exp(r + out[i]) < floor:
            floored[n[2:]] = {"fitted": math.exp(r + out[i]), "shipped": floor}
            out[i] = math.log(floor) - r
    return out, floored


def fit_variant(
    name: str,
    person: Person,
    elastic: bool,
    *,
    device: str,
    max_evals: int,
    popsize: int,
    seed: int,
    evaluator: str = "tensor",
    passes: str = "v2",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit one variant; returns ``(record for the variants file, full report)``."""
    t0 = time.perf_counter()
    cfg = base_config(person, elastic, passes)
    model = compile_cfg(cfg)
    items = items_for(person)
    fit = [i for i in items if i.role == "fit"]
    held = [i for i in items if i.role == "heldout"]
    if elastic:
        held = [i for i in held if i.target.velocity_deg_s == 0]
    protocol, ratios = refs.normative_protocol(
        model, [i.target for i in fit], name=f"{name}:fit"
    )
    geom = cc.probe_protocol(model, protocol)
    param = cc.regional_parameterisation(list(geom.names), _group_of)
    config = cc.CalibrationConfig(
        cmaes=CMAESConfig(
            popsize=popsize, sigma0=0.2, max_evals=max_evals, seed=seed, tol_fun=1e-10
        ),
        torque_noise=0.05,
        device=device,
        dtype=torch.float64,
        evaluator=evaluator,
    )
    res = cc.calibrate(model, protocol, param, config, geometry=geom)
    theta, floored = floor_leg_groups(param, res.theta)
    k = dict(zip(param.names, np.exp(theta).tolist(), strict=True))
    region = {n[2:]: v for n, v in k.items() if n.startswith("R:")}
    group_k = {
        n[2:]: region[sv.strength_group(param.groups[n][0])[0]] * v
        for n, v in k.items()
        if n.startswith("F:")
    }
    bounds = {
        n: {
            "at_lower": bool(res.theta[i] <= param.lower[i] + 1e-3),
            "at_upper": bool(res.theta[i] >= param.upper[i] - 1e-3),
        }
        for i, n in enumerate(param.names)
    }
    pinned = [n for n, b in bounds.items() if b["at_lower"] or b["at_upper"]]
    ident = res.identifiability.get("parameters", {})
    groups = {n[2:]: list(v) for n, v in param.groups.items() if n.startswith("F:")}
    fit_eval = evaluate_items(model, fit, param, theta, device=device)
    raw_eval = (
        evaluate_items(model, fit, param, res.theta, device=device)
        if floored
        else fit_eval
    )
    held_eval = evaluate_items(model, held, param, theta, device=device) if held else {}
    parity = opensim_parity(model, param, theta, device=device)
    used = [STRENGTH / "anderson2007" / "anderson2007_coefficients.csv"] + [
        STRENGTH / s.folder / f"{s.folder}_strength.csv" for s in TABLE_SOURCES
    ]
    covered = sorted({i.target.action for i in fit})
    record = {
        "person": {**dataclasses.asdict(person), "name": person_key(name)},
        "model_mass_kg": float(model.body_subtreemass[0]),
        "base_config": {
            "enable_elastic_muscles": elastic,
            "height_scale": person.height_scale,
            "passes": passes,
        },
        "region_scales": region,
        "group_multipliers": group_k,
        "group_muscles": groups,
        "floored_groups": floored,
        "fit": {
            "per_action_before": fit_eval["before"],
            "per_action_after": fit_eval["after"],
            "per_action_after_unfloored": raw_eval["after"],
            "worse_after": sorted(
                a
                for a, v in fit_eval["after"].items()
                if v["median_rel_err"] > fit_eval["before"][a]["median_rel_err"]
            ),
            "objective_initial": res.objective_initial,
            "objective": res.objective,
            "evals": res.evals,
            "stop": res.config["stop"],
        },
        "heldout": {
            "per_action_before": held_eval.get("before", {}),
            "per_action_after": held_eval.get("after", {}),
        },
        "identifiability": {
            n: {
                "multiplier": float(math.exp(res.theta[i])),
                "posterior_sd_log": ident.get(n, {}).get("posterior_sd_log"),
                "shrinkage": ident.get(n, {}).get("shrinkage"),
                "at_bound": n in pinned,
            }
            for i, n in enumerate(param.names)
        },
        "unconstrained_groups": sorted(
            n[2:]
            for n in param.names
            if n.startswith("F:") and (ident.get(n, {}).get("shrinkage") or 0.0) < 0.5
        ),
        "pinned_parameters": pinned,
        "actions_fitted": covered,
        "specific_tension": specific_tension(groups, group_k),
        "opensim_leg_parity": parity,
        "references": manifest_entries(used),
    }
    report = {
        "record": record,
        "calibration": res.to_dict(),
        "fit_samples": fit_eval["samples"],
        "heldout_samples": held_eval.get("samples", []),
        "fit_transmission": ratios,
        "parameterisation": {
            "names": param.names,
            "lower": np.exp(param.lower).tolist(),
            "upper": np.exp(param.upper).tolist(),
            "prior_sigma": param.prior_sigma.tolist(),
        },
        "wall_s": time.perf_counter() - t0,
    }
    return record, report


def check_variant(name: str, record: dict[str, Any], path: Path) -> dict[str, Any]:
    """The loader's config reproduces the fit: torque of its build vs the fit's."""
    variants = {"variants": {name: record}}
    tmp = path.with_suffix(f".{name}.check.json")
    tmp.write_text(json.dumps(variants))
    cfg = sv.strength_variant(name, path=tmp)
    tmp.unlink()
    person = PERSONS[person_key(name)]
    model = compile_cfg(cfg)
    fit = [i for i in items_for(person) if i.role == "fit"]
    protocol, ratios = refs.normative_protocol(model, [i.target for i in fit])
    geom = cc.probe_protocol(model, protocol)
    ones = np.ones(geom.n_muscles)
    torque = cc.torque_numpy(geom, ones, ones)
    mjf = cc.torque_mj_forward(model, geom)
    peak: dict[str, float] = defaultdict(float)
    for it in fit:
        peak[it.target.label] = max(peak[it.target.label], it.target.torque_nm)
    after: dict[str, list[float]] = defaultdict(list)
    for it, s, r, t in zip(fit, protocol.samples, ratios, torque, strict=True):
        after[it.target.action].append(
            (s.direction * t / r - abs(s.torque) / r) / peak[it.target.label]
        )
    return {
        "nu": int(model.nu),
        "oracle_vs_mj_forward_max_abs_nm": float(np.max(np.abs(torque - mjf))),
        "per_action_after_from_loader": _summ(after),
    }


def passive_change(name: str, path: Path = sv.VARIANTS_JSON) -> dict[str, Any]:
    """Zero-activation muscle torque, base vs variant [N m], at the fit postures and
    at both range-of-motion limits of every fitted coordinate.

    Strength factors also multiply passive force, so this is where they change the
    passive body.
    """
    person = PERSONS[person_key(name)]
    cfg = sv.strength_variant(name, path=path)
    base = compile_cfg(dataclasses.replace(cfg, strength_factors=None))
    var = compile_cfg(cfg)
    items = [i for i in items_for(person) if i.role == "fit"]
    out: dict[str, Any] = {}
    for tag, model in (("base", base), ("variant", var)):
        protocol, _ = refs.normative_protocol(model, [i.target for i in items])
        samples, labels = [], []
        for it, s in zip(items, protocol.samples, strict=True):
            lo, hi = model.jnt_range[model.joint(s.joint).id]
            for where, a in (
                ("fit_posture", s.angle),
                ("range_min", lo),
                ("range_max", hi),
            ):
                samples.append(dataclasses.replace(s, angle=float(a), torque=None))
                labels.append(f"{it.target.action}:{where}")
        g = cc.probe_protocol(model, cc.Protocol(tuple(samples)))
        g = dataclasses.replace(g, activation=np.zeros_like(g.activation))
        ones = np.ones(g.n_muscles)
        t = cc.torque_numpy(g, ones, ones)
        per: dict[str, float] = {}
        for k, x in zip(labels, t, strict=True):
            per[k] = max(per.get(k, 0.0), abs(float(x)))
        out[tag] = per
    out["max_abs_change_nm"] = {
        k: abs(out["variant"][k] - out["base"][k]) for k in out["base"]
    }
    return out


def cpu_stability(
    name: str, seconds: float = 5.0, path: Path = sv.VARIANTS_JSON
) -> dict[str, Any]:
    """5 s CPU rollouts of the variant and its base: dropped 5 cm, passive and random
    excitation (resampled every 50 ms); peak hip/knee/ankle joint-load sensor force."""
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    cfg = dataclasses.replace(
        sv.strength_variant(name, path=path), enable_jrf_sensors=True
    )
    out: dict[str, Any] = {}
    for tag, c in (
        ("base", dataclasses.replace(cfg, strength_factors=None)),
        ("variant", cfg),
    ):
        m = compile_cfg(c)
        probe = fp.KinematicProbe(m)
        q0 = probe.default_qpos()
        q0[2] += 0.05
        sensors = [
            i
            for i in range(m.nsensor)
            if m.sensor_type[i] == int(mujoco.mjtSensor.mjSENS_FORCE)
            and any(j in m.sensor(i).name for j in ("hip", "knee", "ankle"))
        ]
        res = {}
        with em.install_cpu_callbacks():
            for mode in ("passive", "random"):
                d = mujoco.MjData(m)
                d.qpos[:] = q0
                mujoco.mj_forward(m, d)
                if em.has_elastic_muscles(m):
                    em.initialize_fiber_lengths(m, d)
                    mujoco.mj_forward(m, d)
                rng = np.random.default_rng(0)
                hold = int(round(0.05 / m.opt.timestep))
                qvel_max, jrf = 0.0, 0.0
                for k in range(int(round(seconds / m.opt.timestep))):
                    if mode == "random" and k % hold == 0:
                        d.ctrl[:] = rng.uniform(0.0, 1.0, m.nu)
                    mujoco.mj_step(m, d)
                    qvel_max = max(qvel_max, float(np.abs(d.qvel).max()))
                    if mode == "passive" and k * m.opt.timestep < 0.5:
                        for i in sensors:
                            a = m.sensor_adr[i]
                            jrf = max(
                                jrf, float(np.linalg.norm(d.sensordata[a : a + 3]))
                            )
                res[mode] = {
                    "finite": bool(np.isfinite(d.qpos).all()),
                    "max_abs_qvel": qvel_max,
                }
                if mode == "passive":
                    res[mode]["peak_leg_joint_force_first_0.5s_n"] = jrf
        out[tag] = res
    return out


def mjlab_stability(
    name: str, nworld: int, seconds: float, device: str, path: Path = sv.VARIANTS_JSON
) -> dict[str, Any]:
    """The registered task's mjlab twin with *nworld* envs for *seconds*: half zero
    excitation, half random (resampled every 50 ms); no termination or reset."""
    from myosuite import make_env  # noqa: PLC0415
    from myosuite.core.config import EnvConfig  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_V2_ENV_ID  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        compiled_body,
        resolve_model,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.motion import (  # noqa: PLC0415
        write_synthetic_clip,
    )

    body = sv.strength_variant(name, path=path)
    model = resolve_model(V2_MODEL, body)
    with _scratch() as tmp:
        clip = Path(tmp) / f"{name}.npz"
        write_synthetic_clip(
            clip, compiled_body(model), seconds + 1.0, 1.0, 0.3, 0, model_name=model
        )
        overrides = {
            "motion.clips": str(clip),
            "reset.mode": "start",
            "reset.auto_reset": False,
            "episode_length_s": None,
            "failure.rel_site": 1e9,
            "failure.root_pos": 1e9,
            "failure.root_ori": 1e9,
        }
        env = make_env(
            EnvConfig(
                MIMIC_V2_ENV_ID,
                backend="mjlab",
                num_envs=nworld,
                task_kwargs={"overrides": overrides, "body": body},
            ),
            device=device,
        )
        u = env.unwrapped
        u.sim.wp_model.opt.warn_overflow = 0
        env.reset()
        nu = u.action_manager.total_action_dim
        steps = int(round(seconds / u.step_dt))
        hold = max(1, int(round(0.05 / u.step_dt)))
        excite = (torch.arange(nworld, device=device) >= nworld // 2)[:, None]
        g = torch.Generator(device=device).manual_seed(0)
        qvel_max, finite = 0.0, True
        a = torch.zeros(nworld, nu, device=device)
        for k in range(steps):
            if k % hold == 0:
                a = torch.rand(nworld, nu, device=device, generator=g) * excite
            env.step(a)
            qv = u.sim.data.qvel
            finite &= bool(torch.isfinite(u.sim.data.qpos).all())
            qvel_max = max(qvel_max, float(torch.nan_to_num(qv, nan=1e9).abs().max()))
        env.close()
    return {
        "nworld": nworld,
        "seconds": seconds,
        "integrator": int(u.sim.mj_model.opt.integrator),
        "finite": finite,
        "max_abs_qvel": qvel_max,
    }


def _scratch(root: Path | None = None) -> Any:
    import tempfile  # noqa: PLC0415

    root = root or Path(os.environ.get("MYOSUITE_SCRATCH", Path.cwd()))
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


def validate(
    names: Sequence[str], *, device: str, nworld: int, out_dir: Path, path: Path
) -> None:
    """Passive change, CPU stability and (on CUDA) mjlab stability of each variant of
    the variants file *path*."""
    for name in names:
        t0 = time.perf_counter()
        rep: dict[str, Any] = {
            "passive": passive_change(name, path),
            "cpu_stability": cpu_stability(name, path=path),
        }
        if device.startswith("cuda"):
            rep["mjlab_stability"] = mjlab_stability(name, nworld, 5.0, device, path)
        rep["wall_s"] = time.perf_counter() - t0
        (out_dir / f"{name}_validation.json").write_text(
            json.dumps(jsonable(rep), indent=1)
        )
        print(
            name,
            json.dumps(jsonable({k: v for k, v in rep.items() if k != "passive"}))[
                :1500
            ],
            flush=True,
        )
        print(
            "  passive max change",
            sorted(
                (
                    (round(v, 1), k)
                    for k, v in rep["passive"]["max_abs_change_nm"].items()
                ),
                reverse=True,
            )[:8],
            flush=True,
        )


def git_head() -> str | None:
    """Commit of the calibration tool."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


DESIGN = {
    "targets": (
        "Maximal isometric active torque of healthy young adults per joint action, "
        "at each source's posture, scaled to the person by body mass x height "
        "(T ∝ m h: PCSA ∝ volume/fiber length ∝ m h / h, moment arm ∝ h; "
        "Anderson 2007 normalise C1 the same way). Model torque: agonists (positive "
        "moment arm in the effort direction) at activation 1, minus the zero-"
        "activation torque; trunk and shoulder targets converted to the coordinate's "
        "generalised force with the coupled segment rotation per coordinate."
    ),
    "parameters": (
        "Peak-force multipliers only (optimal fiber lengths at their OpenSim values: "
        "operating ranges were matched to OpenSim by the muscle_params pass, and the "
        "earlier identifiability analysis found lengths and per-muscle splits mostly "
        "undetermined). log k = R:<region> + F:<group>, region prior N(0,1) bounds "
        "[0.1, 4]; group deviation prior N(0,0.5^2) bounds [0.25, 4] x region. "
        "Biarticular muscles belong to one group (myo_sim FMG) and are fitted by every "
        "joint they cross; groups without data stay at their regional scale."
    ),
    "floor": (
        "Leg groups (Rajagopal F0 = 60 N/cm^2 x PCSA) whose fitted multiplier implies "
        "less than 15 N/cm^2 (the low end Rajagopal 2016 cite) ship at that floor "
        "(floored_groups; fit residuals are reported for the shipped multipliers, "
        "per_action_after_unfloored for the raw fit). The hip extensors reach it "
        "because Anderson 2007's hip-extension MVC is 0.30-0.45 x the Rajagopal "
        "source's own maximum and the adductor magnus (Hip-Adductor, held by the "
        "adduction data) and the hamstrings (held by knee flexion) already supply "
        "most of it, leaving gluteus maximus the remainder."
    ),
    "objective": "0.5 Σ w ((τ-τ*)/(0.05 peak))² + prior; CMA-ES, float64.",
    "heldout": (
        "Concentric/eccentric Anderson surfaces and Gonosova 2018 concentric ankle "
        "(rigid variants only: elastic muscles are evaluated isometrically); Harbo "
        "2012 youngest male group (postures assumed); Delp 1996 digitised wrist "
        "curves; Chen 2026 elbow; Perez 2002 trunk flexion/extension/bending; "
        "Goncalves 2021 Biodex hip abduction/adduction; Meyer 2013 hip abduction."
    ),
    "not_used": (
        "Sheikhzadeh 2008 and Gallagher 1997 trunk (no anthropometry; Gallagher "
        "digitised), Uritani 2012 hip rotation (mostly women, hip angle not "
        "measured), Vasavada 2001 neck (the calibration body has no neck), Peleg "
        "2025 wrist isokinetic, Alfuth 2016 hand-held rows, Harbo 2012 regressions "
        "(cross-check only)."
    ),
    "fallbacks": (
        "Groups absent from the calibration body take their region's scale: with "
        "enable_fingers the hand intrinsics and the finger extensors (FMG "
        "Wrist-Extensor) take the arm scale and the extrinsic finger flexors share "
        "palmaris longus' Wrist-Flexor group; neck "
        "muscles (enable_neck) the trunk scale; anything else the geometric mean "
        "of the region scales."
    ),
    "bases": (
        "base_config.passes: 'v2' fits FullbodyV2SpecConfig() (variants "
        "<person>_<tendon>); 'native' fits FullbodyV2SpecConfig.all_passes_off() "
        "(<person>_native_<tendon>), the unmodified body with myo_sim's muscle "
        "parameters. The native leg muscles have the same peak forces (Rajagopal "
        "60 N/cm^2 x PCSA), so the floor holds; their arm and lumbar muscles keep "
        "myo_sim's per-muscle fits, whose optimal lengths the muscle_params pass "
        "found far from the OpenSim sources, so on that base the fixed-length "
        "premise of 'parameters' holds for the legs only."
    ),
}


def main(argv: list[str] | None = None) -> int:
    """Fit every variant and write the variants file and the reports."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--persons", nargs="+", default=list(PERSONS))
    ap.add_argument("--tendons", nargs="+", default=["rigid", "elastic"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-evals", type=int, default=60_000)
    ap.add_argument("--popsize", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--evaluator",
        default="tensor",
        choices=("tensor", "warp"),
        help="torques inside the CMA-ES loop (warp: MuJoCo Warp, needs CUDA)",
    )
    ap.add_argument("--out", type=Path, default=sv.VARIANTS_JSON)
    ap.add_argument("--out-dir", type=Path, required=True, help="full reports")
    ap.add_argument("--check", action="store_true", help="rebuild through the loader")
    ap.add_argument(
        "--validate", action="store_true", help="validate the variants of --out instead"
    )
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument(
        "--base",
        default="v2",
        choices=("v2", "native"),
        help="muscle parameters fitted (DESIGN['bases'])",
    )
    ap.add_argument(
        "--merge",
        action="store_true",
        help="add the fitted variants to --out (keeping its others) instead of replacing it",
    )
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.validate:
        names = [
            variant_name(p, t, args.base) for p in args.persons for t in args.tendons
        ]
        validate(
            names,
            device=args.device,
            nworld=args.nworld,
            out_dir=args.out_dir,
            path=args.out,
        )
        return 0
    variants: dict[str, Any] = {}
    for p in args.persons:
        for tendon in args.tendons:
            name = variant_name(p, tendon, args.base)
            print(f"=== {name}", flush=True)
            record, report = fit_variant(
                name,
                PERSONS[p],
                tendon == "elastic",
                device=args.device,
                max_evals=args.max_evals,
                popsize=args.popsize,
                seed=args.seed,
                evaluator=args.evaluator,
                passes=args.base,
            )
            if args.check:
                report["loader_check"] = check_variant(name, record, args.out)
            variants[name] = record
            (args.out_dir / f"{name}.json").write_text(
                json.dumps(jsonable(report), indent=1)
            )
            for k, v in record["fit"]["per_action_after"].items():
                b = record["fit"]["per_action_before"][k]
                print(
                    f"  {k:34s} median {b['median_rel_err']:.3f} -> {v['median_rel_err']:.3f}"
                    f"  worst {b['worst_rel_err']:.3f} -> {v['worst_rel_err']:.3f}"
                )
            print(
                "  groups",
                {g: round(x, 3) for g, x in record["group_multipliers"].items()},
            )
            print(
                "  pinned",
                record["pinned_parameters"],
                f"{report['wall_s']:.0f} s",
                flush=True,
            )
    run = {
        "tool_commit": git_head(),
        # absolute paths are site-specific: keep their file names only
        "argv": [
            f"<path>/{Path(a).name}" if Path(a).is_absolute() else a for a in sys.argv
        ],
        "versions": {"mujoco": mujoco.__version__, "torch": torch.__version__},
    }
    if args.merge:
        # the file's own provenance stays; each merged fit records its own
        out = json.loads(args.out.read_text())
        out["design"] = DESIGN
        out["variants"].update(variants)
        out.setdefault("merged_fits", []).append({"variants": list(variants), **run})
    else:
        out = {
            "description": (
                "Strength-calibrated myofullbody_v2 variants (opt-in). Load with "
                "myosuite.core.fullbody_v2.strength_variants.strength_variant(name, cfg). "
                "Regenerate with scripts/fullbody_v2/make_strength_variants.py."
            ),
            "design": DESIGN,
            **run,
            "variants": variants,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(jsonable(out), indent=1) + "\n")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
