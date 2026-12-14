#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Check ``myofullbody_v2`` bodies against measured lower-limb joint moments.

Subcommands:

* ``evaluate``: the model moment of one body at every measured point of
  :mod:`myosuite.biomechanics.joint_moment_refs` (isometric across angle,
  isokinetic across speed, passive), plus each test condition's full curve.
* ``analyze``: compares the evaluated bodies with the measured spread after
  normalising to the reference person (``T x (m h)_ref / (m h)_group``; young
  untrained men for efforts, young adults of either sex for passive moments) and
  writes metrics, tables and figures.

Run with ``python -I`` from outside the reference-data folder: the script puts
its own checkout first on ``sys.path``.

Example::

    python -I scripts/fullbody_v2/strength_wide.py evaluate --body v2 --out $OUT
    python -I scripts/fullbody_v2/strength_wide.py analyze --dir $OUT
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from myosuite.biomechanics import joint_moment_curves as jc  # noqa: E402
from myosuite.biomechanics import joint_moment_refs as jr  # noqa: E402

BODIES = (
    "original",
    "v2",
    "v2_ref_male_rigid",
    "v2_elastic",
    "v2_elastic_ref_male_elastic",
)
"""Bodies: myo_sim's model with every pass off, the default v2, v2 with the
``ref_male_rigid`` variant, v2 with elastic leg muscles, and that body with the
``ref_male_elastic`` variant."""


def body_config(name: str, variants_json: Path | None = None) -> Any:
    """Builder config of a body name (``variant:<name>`` for any strength variant)."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415

    path = variants_json or sv.VARIANTS_JSON
    if name == "original":
        return FullbodyV2SpecConfig.all_passes_off()
    if name == "v2":
        return FullbodyV2SpecConfig.rigid()
    if name == "v2_elastic":
        return FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)
    if name == "v2_ref_male_rigid":
        return sv.strength_variant("ref_male_rigid", path=path)
    if name == "v2_elastic_ref_male_elastic":
        return sv.strength_variant("ref_male_elastic", path=path)
    if name.startswith("variant:"):
        return sv.strength_variant(name.split(":", 1)[1], path=path)
    raise ValueError(f"unknown body {name!r}")


def compile_body(name: str, variants_json: Path | None = None) -> Any:
    """Compiled model of a body (callbacks suspended)."""
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    return em.compile_spec(build_fullbody_v2_spec(body_config(name, variants_json)))


def point_condition(p: jr.MomentPoint) -> jc.Condition:
    """Test condition of a measured point."""
    measure = (
        "passive"
        if p.kind == "passive"
        else ("active" if p.measure == "active" else "total")
    )
    return jc.Condition.make(
        p.action, p.joint, p.posture_deg, p.velocity_deg_s, measure
    )


def point_record(i: int, p: jr.MomentPoint) -> dict[str, Any]:
    """JSON form of a point with its normalised torque."""
    d = dataclasses.asdict(p)
    d["index"] = i
    d["scaled_nm"] = p.scaled()
    d["reference_group"] = jr.is_reference_group(p.group, passive=p.kind == "passive")
    return d


def evaluate(
    name: str, points: list[jr.MomentPoint], variants_json: Path | None = None
) -> dict[str, Any]:
    """Model moments of body *name* at every point and each condition's curve."""
    t0 = time.perf_counter()
    out = evaluate_model(compile_body(name, variants_json), points, label=name)
    return {"body": name, **out, "wall_s": time.perf_counter() - t0}


def evaluate_model(
    model: Any,
    points: list[jr.MomentPoint],
    indices: list[int] | None = None,
    *,
    label: str = "",
) -> dict[str, Any]:
    """Model moments of a compiled model at the points (*indices*: a subset, NaN elsewhere)."""
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    t0 = time.perf_counter()
    elastic = em.has_elastic_muscles(model)
    by_cond: dict[jc.Condition, list[int]] = defaultdict(list)
    for i in range(len(points)) if indices is None else indices:
        by_cond[point_condition(points[i])].append(i)
    values = np.full(len(points), np.nan)
    peak_angle = np.full(len(points), np.nan)
    curves = []
    for n, (cond, idx) in enumerate(sorted(by_cond.items(), key=lambda kv: str(kv[0]))):
        dynamic = elastic and cond.velocity_deg_s != 0.0
        a, t = jc.isokinetic_sweep(model, cond, step_deg=0.5 if dynamic else 1.0)
        pk, pa = jc.sweep_peak(a, t) if cond.action != "passive" else (np.nan, np.nan)
        with_angle = [i for i in idx if points[i].angle_deg is not None]
        if with_angle:
            ang = [points[i].angle_deg for i in with_angle]
            if dynamic:
                order = np.argsort(a)
                vals = np.interp(ang, a[order], t[order])
            else:
                vals = jc.static_torque(jc.geometry(model, cond, ang))
            values[with_angle] = vals
        for i in idx:
            if points[i].measure in ("peak", "peak_angle"):
                values[i] = pk
                peak_angle[i] = pa
        curves.append(
            {
                "condition": dataclasses.asdict(cond),
                "angles_deg": a[:: 2 if dynamic else 1].tolist(),
                "torque_nm": t[:: 2 if dynamic else 1].tolist(),
                "peak_nm": pk,
                "peak_angle_deg": pa,
                "points": idx,
            }
        )
        if label and n % 50 == 0:
            print(
                f"  {label}: {n}/{len(by_cond)} conditions {time.perf_counter() - t0:.0f} s",
                flush=True,
            )
    return {
        "elastic": bool(elastic),
        "model_mass_kg": float(model.body_subtreemass[0]),
        "model_value_nm": values.tolist(),
        "model_peak_angle_deg": peak_angle.tolist(),
        "curves": curves,
    }


def cmd_evaluate(args: argparse.Namespace) -> int:
    """``evaluate`` subcommand."""
    args.out.mkdir(parents=True, exist_ok=True)
    points = jr.all_points()
    pfile = args.out / "points.json"
    if not pfile.exists():
        pfile.write_text(json.dumps([point_record(i, p) for i, p in enumerate(points)]))
    for name in args.body:
        res = evaluate(name, points, args.variants_json)
        tag = name.replace(":", "_")
        (args.out / f"eval_{tag}.json").write_text(json.dumps(res))
        print(f"wrote eval_{tag}.json in {res['wall_s']:.0f} s", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--body", nargs="+", required=True)
    e.add_argument("--variants-json", type=Path, default=None)
    e.add_argument("--out", type=Path, required=True)
    e.set_defaults(fn=cmd_evaluate)
    a = sub.add_parser("analyze")
    a.add_argument("--dir", type=Path, required=True)
    a.add_argument("--bodies", nargs="+", default=list(BODIES))
    a.set_defaults(fn=cmd_analyze)
    args = ap.parse_args(argv)
    return args.fn(args)


def cmd_analyze(args: argparse.Namespace) -> int:
    """``analyze`` subcommand (see :mod:`strength_wide_analysis`)."""
    from strength_wide_analysis import analyze  # noqa: PLC0415

    analyze(args.dir, args.bodies)
    return 0


if __name__ == "__main__":
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
