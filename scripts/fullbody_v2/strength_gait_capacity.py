#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint strength capacity of ``myofullbody_v2`` bodies against gait joint moments.

For each frame of high joint moment in Scherpereel et al. 2023 (OpenSim inverse
dynamics, N m/kg; ``gait/scherpereel2023``) the body's maximal moment in the
same direction is computed at that frame's hip, knee and ankle angles (agonists
at activation 1 with every passive force, as
:mod:`myosuite.biomechanics.joint_moment_curves`). Isometric capacity is the
upper bound; for rigid-tendon bodies the capacity at the frame's joint speed is
reported too. Demands are carried to the reference person as
``N m/kg x 84.3 kg`` (subject statures are not in the files, so 1.70 m is
assumed). A demand/capacity ratio above 1 means the body cannot produce the
measured moment even with every agonist fully on.

Run with ``python -I``::

    python -I scripts/fullbody_v2/strength_gait_capacity.py --body v2 --out $OUT
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from myosuite.biomechanics import cmaes_calibration as cc  # noqa: E402
from myosuite.biomechanics import joint_moment_refs as jr  # noqa: E402
from myosuite.biomechanics.cmaes_calibration_refs import NORMATIVE_ACTIONS  # noqa: E402

DATA = Path("gait/scherpereel2023")
"""Dataset folder under the reference-data root."""

TASKS = {
    "walk_1.2": re.compile(r"^normal_walk_\d+_1-2$"),
    "walk_1.8": re.compile(r"^normal_walk_\d+_1-8$"),
    "walk_2.5": re.compile(r"^normal_walk_\d+_2-5$"),
    "stairs_up": re.compile(r"^stairs_\d+_\d+_up$"),
    "tire_run": re.compile(r"^tire_run_\d+$"),
    "cutting_fast": re.compile(r"^cutting_\d+_(left|right)-fast$"),
    "jump_vertical": re.compile(r"^jump_\d+_vertical$"),
    "sit_to_stand": re.compile(r"^sit_to_stand_\d+_.*$"),
}
"""Task folders used (regex on the folder name)."""

DOFS = (
    "hip_flexion",
    "hip_adduction",
    "hip_rotation",
    "knee_angle",
    "ankle_angle",
    "subtalar_angle",
)
TESTED = {
    "hip_flexion": ("hip_flexion", "hip_extension"),
    "hip_adduction": ("hip_adduction", "hip_abduction"),
    "knee_angle": ("knee_flexion", "knee_extension"),
    "ankle_angle": ("ankle_dorsiflexion", "ankle_plantarflexion"),
}
"""Joint -> (action of a positive model moment, action of a negative one)."""

FLIP = {"knee_angle"}
"""gait2392 knee flexion is negative; the model's is positive."""

TOP_FRACTION = 0.8
"""Frames whose moment is at least this fraction of the trial's peak in that direction."""
RATE_HZ = 200.0
"""Sample rate of the processed CSVs; joint speed is the angle's central difference."""
MAX_FRAMES = 12
"""Frames kept per trial, side and direction (evenly over the qualifying ones)."""


def _read(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.reader(f))
    head = rows[0]
    data = np.array(
        [
            [float(x) if x not in ("", "NaN", "nan") else np.nan for x in r]
            for r in rows[1:]
        ]
    )
    return {h: data[:, k] for k, h in enumerate(head)}


def subject_masses(root: Path) -> dict[str, float]:
    """Mass [kg] per subject from ``Subject_masses.csv``."""
    out = {}
    text = (root / DATA / "RawData_subset" / "Subject_masses.csv").read_text()
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        subj = next((c for c in cells if re.fullmatch(r"AB\d\d", c)), None)
        nums = [c for c in cells if re.fullmatch(r"\d+(\.\d+)?", c)]
        if subj and nums:
            out[subj] = float(nums[-1])
    return out


def frames(root: Path) -> list[dict[str, Any]]:
    """High-moment frames: task, subject, side, joint, action, angles, speed, demand."""
    base = root / DATA / "data"
    out = []
    for subj_dir in sorted(base.iterdir()):
        subj = subj_dir.name
        for trial in sorted(subj_dir.iterdir()):
            task = next((t for t, rx in TASKS.items() if rx.match(trial.name)), None)
            if task is None:
                continue
            stem = f"{subj}_{trial.name}"
            try:
                ang = _read(trial / f"{stem}_angle.csv")
                mom = _read(trial / f"{stem}_moment_filt.csv")
            except FileNotFoundError:
                continue
            for side in ("r", "l"):
                omega_of = {
                    j: (-1.0 if j in FLIP else 1.0)
                    * np.gradient(
                        ang.get(f"{j}_{side}", np.full(len(ang["time"]), np.nan))
                    )
                    * RATE_HZ
                    for j in TESTED
                }
                for joint, (pos_action, neg_action) in TESTED.items():
                    m = mom.get(f"{joint}_{side}_moment")
                    if m is None or not np.isfinite(m).any():
                        continue
                    sgn = -1.0 if joint in FLIP else 1.0
                    m = sgn * m
                    for action in (pos_action, neg_action):
                        d = NORMATIVE_ACTIONS[action][2]
                        e = d * m
                        e = np.where(np.isfinite(e), e, -np.inf)
                        peak = float(e.max())
                        if peak <= 0.05:
                            continue
                        sel = np.flatnonzero(e >= TOP_FRACTION * peak)
                        if sel.size > MAX_FRAMES:
                            sel = sel[
                                np.linspace(0, sel.size - 1, MAX_FRAMES).astype(int)
                            ]
                        for k in sel:
                            pose = {}
                            for q in DOFS:
                                a = ang.get(f"{q}_{side}")
                                v = (
                                    0.0
                                    if a is None or not np.isfinite(a[k])
                                    else float(a[k])
                                )
                                pose[q] = -v if q in FLIP else v
                            w = omega_of[joint][k]
                            omega = float(w) if np.isfinite(w) else 0.0
                            out.append(
                                {
                                    "task": task,
                                    "subject": subj,
                                    "trial": trial.name,
                                    "side": side,
                                    "joint": joint,
                                    "action": action,
                                    "angle_deg": pose[joint],
                                    "posture_deg": {
                                        q: v for q, v in pose.items() if q != joint
                                    },
                                    "omega_deg_s": omega,
                                    "demand_nm_kg": float(e[k]),
                                    "peak_nm_kg": peak,
                                }
                            )
    return out


def capacity(model: Any, rows: list[dict[str, Any]], *, speed: bool) -> np.ndarray:
    """Maximal moment [N m] along each row's action at its posture (and speed)."""
    out = np.full(len(rows), np.nan)
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["joint"], r["action"])].append(i)
    for (joint, action), idx in groups.items():
        d = NORMATIVE_ACTIONS[action][2]
        samples = tuple(
            cc.TorqueSample(
                joint=f"{joint}_r",
                angle=math.radians(rows[i]["angle_deg"]),
                direction=d,
                velocity=math.radians(rows[i]["omega_deg_s"]) if speed else 0.0,
                posture={
                    f"{q}_r": math.radians(v) for q, v in rows[i]["posture_deg"].items()
                },
            )
            for i in idx
        )
        g = cc.probe_protocol(
            model, cc.Protocol(samples=samples, include_joint_passive=True)
        )
        ones = np.ones(g.n_muscles)
        out[idx] = g.directions * cc.torque_numpy(g, ones, ones)
    return out


def summarise(
    rows: list[dict[str, Any]], cap: np.ndarray, cap_v: np.ndarray | None
) -> dict[str, Any]:
    """Per task and action: peak demand and the worst demand/capacity per trial-side."""
    per: dict[tuple[str, str], dict[tuple[str, str, str], list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for i, r in enumerate(rows):
        per[(r["task"], r["action"])][(r["subject"], r["trial"], r["side"])].append(i)
    out: dict[str, Any] = {}
    for (task, action), trials in sorted(per.items()):
        worst, worst_v, peaks, cap_at_peak = [], [], [], []
        for idx in trials.values():
            dem = np.array([rows[i]["demand_nm_kg"] for i in idx]) * jr.REFERENCE_MASS
            worst.append(float(np.max(dem / np.maximum(cap[idx], 1e-6))))
            if cap_v is not None:
                worst_v.append(float(np.max(dem / np.maximum(cap_v[idx], 1e-6))))
            k = int(np.argmax(dem))
            peaks.append(rows[idx[k]]["demand_nm_kg"])
            cap_at_peak.append(float(cap[idx[k]]))
        rec = {
            "trials": len(trials),
            "peak_demand_nm_kg_median": float(np.median(peaks)),
            "peak_demand_nm_kg_max": float(np.max(peaks)),
            "peak_demand_nm_ref_median": float(np.median(peaks) * jr.REFERENCE_MASS),
            "capacity_at_peak_nm_median": float(np.median(cap_at_peak)),
            "worst_ratio_median": float(np.median(worst)),
            "worst_ratio_max": float(np.max(worst)),
            "trials_over_capacity": int(np.sum(np.array(worst) > 1.0)),
        }
        if worst_v:
            rec["worst_ratio_at_speed_median"] = float(np.median(worst_v))
            rec["trials_over_capacity_at_speed"] = int(np.sum(np.array(worst_v) > 1.0))
        out[f"{task}|{action}"] = rec
    return out


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    from strength_wide import compile_body  # noqa: PLC0415

    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--body", nargs="+", required=True)
    ap.add_argument("--variants-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    root = biomech_refs_root()
    ffile = args.out / "gait_frames.json"
    if ffile.exists():
        rows = json.loads(ffile.read_text())
    else:
        rows = frames(root)
        ffile.write_text(json.dumps({"masses": subject_masses(root), "rows": rows}))
        rows = {"rows": rows}
    rows = rows["rows"]
    for name in args.body:
        t0 = time.perf_counter()
        model = compile_body(name, args.variants_json)
        cap = capacity(model, rows, speed=False)
        cap_v = (
            None if em.has_elastic_muscles(model) else capacity(model, rows, speed=True)
        )
        res = {
            "body": name,
            "summary": summarise(rows, cap, cap_v),
            "wall_s": time.perf_counter() - t0,
        }
        (args.out / f"gait_{name.replace(':', '_')}.json").write_text(
            json.dumps(res, indent=1)
        )
        print(f"{name}: {len(rows)} frames in {res['wall_s']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
