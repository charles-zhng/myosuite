#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Fit the calf of a strength variant to plantarflexion strength across ankle and knee angle.

The gastrocnemii cross the knee and the soleus does not, so isometric plantarflexion
curves measured with the knee extended and with it flexed separate the two. Starting
from a variant (``ref_male_wide_rigid`` / ``ref_male_wide_elastic``), the soleus and
the medial and lateral gastrocnemius get their own peak-force multipliers and tendon
slack shifts; every other muscle keeps the variant's values.

Data: every isometric plantarflexion curve of young untrained men with three or more
angles in :mod:`myosuite.biomechanics.joint_moment_refs`, normalised to the reference
person and evaluated at its own angles and posture (the strength scorer's evaluator,
:mod:`myosuite.biomechanics.joint_moment_curves`).

* Level: for given slack shifts, ``(k_sol, k_gas)`` make the median over curves of
  model peak / measured peak (peak over the measured angles) 1 for the knee-extended
  curves (knee <= 15 deg) and for the knee-flexed ones (knee >= 60 deg). Curves at
  31-50 deg are a check.
* Floor: only slack shifts that keep every soleus and gastrocnemius fibre at or above
  :data:`FIBRE_FLOOR` over the ankle, knee and subtalar range qualify (the rigid
  variant). The elastic variant is fitted without it (``--no-fibre-floor``): it only
  goes below the floor where the tendon is slack and the fibre sits at the model's
  clamp, and moving its tendons far enough contradicts walking ultrasound.
* Shape: the slack shifts minimise the mean squared difference of model and measured
  curves, each divided by its own peak, over all curves (a grid; the level is re-solved
  at every grid point).

Isometric moments are linear in the peak-force multipliers at fixed geometry (rigid:
gain and bias scale with F_max; elastic: the tendon strain at F_max is fixed, so the
normalised equilibrium does not depend on F_max), so each grid point needs one
evaluation per muscle set.

Subcommands: ``fit`` (writes ``fit_<name>.json``), ``write`` (adds the fitted
variants to a variants file and checks the built body against the fit). Run with
``python -I`` from outside the reference-data folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse  # noqa: E402
import copy  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
from collections import defaultdict  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from myosuite.biomechanics import cmaes_calibration as cc  # noqa: E402
from myosuite.biomechanics import joint_moment_curves as jc  # noqa: E402
from myosuite.biomechanics import joint_moment_refs as jr  # noqa: E402
from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: E402
from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: E402
from myosuite.physics import elastic_muscle as em  # noqa: E402

ACTION = "ankle_plantarflexion"
SOLEUS = ("soleus",)
GASTROCNEMIUS = ("gasmed", "gaslat")
KNEE_EXTENDED, KNEE_FLEXED = 15.0, 60.0
"""Knee angle [deg] at or below which a curve counts as knee-extended, at or above as flexed."""
K_BOUNDS = (0.25, 4.0)
"""Bounds of the multipliers relative to the starting variant."""
SLACK_GRID = (-1.6, 0.6, 0.05)
"""Slack-shift grid [optimal fibre lengths]: start, stop, step."""
FREE_SLACK_MIN = -0.3
"""Below this shift only points meeting :data:`FIBRE_FLOOR` are evaluated."""
FIBRE_FLOOR = 0.5
"""Shortest allowed fibre length [optimal fibre lengths] of the soleus and gastrocnemii.

Kawakami, Ichinose & Fukunaga 1998 (J Appl Physiol 85:398) measured relaxed fascicles
of 32 / 41 / 30 mm (medial gastrocnemius / lateral / soleus) at knee 90 deg and ankle
30 deg plantarflexion, 0.54 / 0.63 / 0.70 of their lengths at knee 0 deg and ankle
15 deg dorsiflexion (59 / 65 / 43 mm). Arampatzis et al. 2006 (J Biomech 39:1891)
measured 29-31 mm for the medial gastrocnemius in maximal contractions with the knee
flexed. No triceps fascicle is reported shorter than about half its length at the
long end of the range, where it is at or beyond its optimum, and active force
vanishes near 0.44 optimal lengths (the active force-length curve)."""
CLASSES = ("extended", "flexed")
"""Knee classes whose median model / measured peak the level solve sets to 1."""
FLOOR_JOINTS = ("ankle_angle_r", "knee_angle_r", "subtalar_angle_r")
FLOOR_GRID = (29, 29, 5)
SOURCES = (
    "Chen & Franklin 2025 compilation",
    "Hussain & Frey-Law 2016",
    "Anderson et al. 2007",
)
PARENTS = {
    "ref_male_calf_rigid": "ref_male_wide_rigid",
    "ref_male_calf_elastic": "ref_male_wide_elastic",
}
"""Calf variant -> the variant it starts from."""


@dataclasses.dataclass
class Curve:
    """One measured curve and its model geometry."""

    study: str
    knee: float
    angles: np.ndarray
    torque: np.ndarray
    geom: Any
    names: list[str]

    @property
    def knee_class(self) -> str:
        if self.knee <= KNEE_EXTENDED:
            return "extended"
        return "flexed" if self.knee >= KNEE_FLEXED else "intermediate"


def measured_curves() -> list[
    tuple[str, float, np.ndarray, np.ndarray, jr.MomentPoint]
]:
    """``(study, knee [deg], angles [deg], torque [N m], first point)`` of each usable curve."""
    points = jr.all_points()
    by: dict[str, list[jr.MomentPoint]] = defaultdict(list)
    for p in points:
        if (
            p.action == ACTION
            and p.kind == "isometric"
            and p.angle_deg is not None
            and jr.is_reference_group(p.group)
        ):
            by[p.curve].append(p)
    out = []
    for _, ps in sorted(by.items()):
        ps = sorted(ps, key=lambda p: p.angle_deg)
        angles = np.array([p.angle_deg for p in ps])
        if len(set(np.round(angles, 3))) < 3:
            continue
        torque = np.array([abs(p.scaled()) for p in ps])
        out.append(
            (
                ps[0].study,
                ps[0].posture_deg.get("knee_angle", 0.0),
                angles,
                torque,
                ps[0],
            )
        )
    return out


def prepare(model: Any, curves: list) -> list[Curve]:
    """Model geometry of every curve's test condition."""
    from strength_wide import point_condition  # noqa: PLC0415

    out = []
    for study, knee, angles, torque, p in curves:
        g = jc.geometry(model, point_condition(p), angles)
        names = [n.rsplit("_", 1)[0] for n in g.names]
        out.append(Curve(study, float(knee), angles, torque, g, names))
    return out


def shifted(geom: Any, names: list[str], slack: dict[str, float]) -> Any:
    """*geom* with the soleus / gastrocnemius tendon slack lengths moved by ``s L0``."""
    s = np.array([slack.get(n, 0.0) for n in names])
    lr, gp = geom.lengthrange.copy(), geom.gainprm.copy()
    nat = ~geom.elastic
    l0 = (lr[:, 1] - lr[:, 0]) / np.maximum(gp[:, 1] - gp[:, 0], 1e-12)
    lr[nat] += (s[nat] * l0[nat])[:, None]
    gp[geom.elastic, 2] += s[geom.elastic] * gp[geom.elastic, 1]
    return dataclasses.replace(geom, lengthrange=lr, gainprm=gp)


def shortest_mtu(model: Any) -> dict[str, tuple[int, float]]:
    """``{muscle: (actuator id, shortest MTU length [m])}`` of the right soleus and gastrocnemii.

    Over a grid of the ankle, knee and subtalar ranges (other joints at ``qpos0``,
    couplings projected).
    """
    import mujoco  # noqa: PLC0415

    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    data = mujoco.MjData(model)
    couplings = JointCouplings.from_model(model)
    names = (*SOLEUS, *GASTROCNEMIUS)
    ids = [model.actuator(f"{n}_r").id for n in names]
    adr = [model.jnt_qposadr[model.joint(j).id] for j in FLOOR_JOINTS]
    axes = [
        np.linspace(*model.jnt_range[model.joint(j).id], n)
        for j, n in zip(FLOOR_JOINTS, FLOOR_GRID)
    ]
    shortest = np.full(len(ids), np.inf)
    for pose in np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3):
        q = model.qpos0.copy()
        q[adr] = pose
        project_joint_couplings(couplings, q)
        data.qpos[:] = q
        mujoco.mj_fwdPosition(model, data)
        shortest = np.minimum(shortest, data.actuator_length[ids])
    return {n: (i, float(s)) for n, i, s in zip(names, ids, shortest)}


def shortest_fibres(
    model: Any,
    slack: dict[str, float] | None = None,
    mtu: dict[str, tuple[int, float]] | None = None,
) -> dict[str, float]:
    """Shortest normalised fibre length of each muscle over the ankle and knee range.

    Rigid muscles take the geometric fibre length; elastic ones the static
    equilibrium (clamped at the model's minimum fibre length when the tendon goes
    slack), the shorter of relaxed and fully active. *slack* moves the tendon
    slack lengths as in :func:`shifted`; *mtu* is :func:`shortest_mtu` of *model*.
    """
    slack = slack or {}
    elastic = em.elastic_actuator_mask(model)
    out = {}
    for name, (i, lmt) in (mtu or shortest_mtu(model)).items():
        s = slack.get(name, 0.0)
        if elastic[i]:
            p = em.ElasticMuscleParams.from_model(model, [i])
            p = dataclasses.replace(p, l_ts=p.l_ts + s * p.l_opt)
            out[name] = min(
                float(em.isometric_state(p, np.array([lmt]), a).fiber_length[0])
                for a in (0.0, 1.0)
            )
        else:
            lr, gp = model.actuator_lengthrange[i], model.actuator_gainprm[i]
            l0 = (lr[1] - lr[0]) / (gp[1] - gp[0])
            out[name] = float(gp[0] + (lmt - lr[0]) / l0 - s)
    return out


def contributions(c: Curve, slack: dict[str, float]) -> np.ndarray:
    """``(3, S)`` moments [N m] of the rest, the soleus and the gastrocnemii at multipliers 1."""
    g = shifted(c.geom, c.names, slack)
    sol = np.isin(c.names, SOLEUS)
    gas = np.isin(c.names, GASTROCNEMIUS)
    ones = np.ones(len(c.names))

    def torque(kf: np.ndarray) -> np.ndarray:
        return g.directions * cc.torque_numpy(g, kf, ones)

    t1 = torque(ones)
    ts = torque(np.where(sol, 2.0, 1.0)) - t1
    tg = torque(np.where(gas, 2.0, 1.0)) - t1
    return np.stack([t1 - ts - tg, ts, tg])


def model_curve(parts: np.ndarray, k: tuple[float, float]) -> np.ndarray:
    """Moment along a curve for multipliers ``(k_sol, k_gas)``."""
    return parts[0] + k[0] * parts[1] + k[1] * parts[2]


def _median_ratio(
    curves: list[Curve], parts: list[np.ndarray], k: tuple[float, float], cls: str
) -> float:
    r = [
        model_curve(p, k).max() / c.torque.max()
        for c, p in zip(curves, parts)
        if c.knee_class == cls
    ]
    return float(np.median(r))


def solve_level(curves: list[Curve], parts: list[np.ndarray]) -> tuple[float, float]:
    """``(k_sol, k_gas)`` with both knee-class median ratios 1 (nested bisection in log k)."""
    lo0, hi0 = np.log(K_BOUNDS[0]), np.log(K_BOUNDS[1])

    def k_sol(kg: float) -> float:
        lo, hi = lo0, hi0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            above = _median_ratio(curves, parts, (np.exp(mid), kg), "flexed") > 1
            lo, hi = (lo, mid) if above else (mid, hi)
        return float(np.exp(0.5 * (lo + hi)))

    lo, hi = lo0, hi0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        above = (
            _median_ratio(curves, parts, (k_sol(np.exp(mid)), np.exp(mid)), "extended")
            > 1
        )
        lo, hi = (lo, mid) if above else (mid, hi)
    kg = float(np.exp(0.5 * (lo + hi)))
    k = (k_sol(kg), kg)
    if max(abs(np.log(_median_ratio(curves, parts, k, c))) for c in CLASSES) < 1e-3:
        return k
    return _closest_level(curves, parts)


def _closest_level(curves: list[Curve], parts: list[np.ndarray]) -> tuple[float, float]:
    """``(k_sol, k_gas)`` within :data:`K_BOUNDS` minimising the summed squared log median ratios.

    Used when no multipliers within the bounds give both medians 1 (log grid, then a
    finer grid around the best point).
    """

    def cost(k: tuple[float, float]) -> float:
        return sum(np.log(_median_ratio(curves, parts, k, c)) ** 2 for c in CLASSES)

    lo, hi = np.log(K_BOUNDS[0]), np.log(K_BOUNDS[1])
    best = (0.0, 0.0)
    step = (hi - lo) / 40
    for _ in range(3):
        ls = np.clip(
            np.arange(best[0] - 20 * step, best[0] + 20.5 * step, step), lo, hi
        )
        lg = np.clip(
            np.arange(best[1] - 20 * step, best[1] + 20.5 * step, step), lo, hi
        )
        best = min(
            ((a, b) for a in ls for b in lg),
            key=lambda x: cost((np.exp(x[0]), np.exp(x[1]))),
        )
        step /= 10
    return float(np.exp(best[0])), float(np.exp(best[1]))


def objective(curves: list[Curve], slack: dict[str, float]) -> dict[str, Any]:
    """Level solution and shape error for slack shifts *slack*."""
    parts = [contributions(c, slack) for c in curves]
    k = solve_level(curves, parts)
    shape = [
        float(np.mean((m / m.max() - c.torque / c.torque.max()) ** 2))
        for c, m in ((c, model_curve(p, k)) for c, p in zip(curves, parts))
    ]
    med = {cls: _median_ratio(curves, parts, k, cls) for cls in CLASSES}
    return {
        "k": k,
        "median_ratio": med,
        "shape_ms": float(np.mean(shape)),
        "J": float(np.mean(shape) + sum(np.log(v) ** 2 for v in med.values())),
        "parts": parts,
    }


def summary(
    curves: list[Curve], parts: list[np.ndarray], k: tuple[float, float]
) -> dict[str, Any]:
    """Model / measured peak ratio and shape error by knee class (median [IQR])."""
    out: dict[str, Any] = {}
    for cls in ("extended", "intermediate", "flexed", "all"):
        sel = [(c, p) for c, p in zip(curves, parts) if cls in ("all", c.knee_class)]
        r = np.array([model_curve(p, k).max() / c.torque.max() for c, p in sel])
        sh = [
            float(np.sqrt(np.mean((m / m.max() - c.torque / c.torque.max()) ** 2)))
            for c, m in ((c, model_curve(p, k)) for c, p in sel)
        ]
        out[cls] = {
            "curves": len(sel),
            "ratio_median": float(np.median(r)),
            "ratio_iqr": [float(np.percentile(r, 25)), float(np.percentile(r, 75))],
            "log_rms": float(np.sqrt(np.mean(np.log(r) ** 2))),
            "shape_rms_median": float(np.median(sh)),
        }
    return out


def fit(
    variant: str, variants_json: Path | None = None, floor: bool = True
) -> dict[str, Any]:
    """Grid fit of the soleus / gastrocnemius slack shifts with the level solved at each point.

    With *floor*, only shifts keeping every fibre at or above :data:`FIBRE_FLOOR` over
    the ankle and knee range qualify; the best unconstrained point is reported beside it.
    """
    path = variants_json or sv.VARIANTS_JSON
    model = em.compile_spec(
        build_fullbody_v2_spec(sv.strength_variant(variant, path=path))
    )
    curves = prepare(model, measured_curves())
    mtu = shortest_mtu(model)
    start = objective(curves, {})
    grid = np.arange(SLACK_GRID[0], SLACK_GRID[1] + 1e-9, SLACK_GRID[2])
    best: dict[str, Any] | None = None
    free: dict[str, Any] | None = None
    table = []
    for s_sol in grid:
        for s_gas in grid:
            slack = {
                "soleus": float(s_sol),
                **dict.fromkeys(GASTROCNEMIUS, float(s_gas)),
            }
            lengths = shortest_fibres(model, slack, mtu)
            ok = min(lengths.values()) >= FIBRE_FLOOR
            if min(s_sol, s_gas) < FREE_SLACK_MIN and not (floor and ok):
                continue
            o = objective(curves, slack)
            table.append(
                [float(s_sol), float(s_gas), *o["k"], o["shape_ms"], o["J"], ok]
            )
            if free is None or o["J"] < free["J"]:
                free = {**o, "slack": slack, "floor": lengths}
            if ok and (best is None or o["J"] < best["J"]):
                best = {**o, "slack": slack, "floor": lengths}
    if free is None or (floor and best is None):
        raise RuntimeError(
            f"{variant}: no slack shift on the grid keeps the fibres long enough"
        )
    if not floor:
        best = free
    no_slack = objective(curves, {})
    from strength_wide_fit import held_out  # noqa: PLC0415

    fit_set = [i for i, c in enumerate(curves) if not held_out(c.study)]
    k_fit = solve_level(
        [curves[i] for i in fit_set], [best["parts"][i] for i in fit_set]
    )
    test = [i for i in range(len(curves)) if i not in fit_set]
    return {
        "variant": variant,
        "curves": len(curves),
        "studies": sorted({c.study for c in curves}),
        "knee_classes_deg": {
            "extended": f"<= {KNEE_EXTENDED:g}",
            "flexed": f">= {KNEE_FLEXED:g}",
        },
        "start": summary(curves, start["parts"], (1.0, 1.0)),
        "level_only": {
            "k": list(no_slack["k"]),
            "summary": summary(curves, no_slack["parts"], no_slack["k"]),
        },
        "k": list(best["k"]),
        "slack": {
            "soleus": best["slack"]["soleus"],
            "gastrocnemius": best["slack"]["gasmed"],
        },
        "J": best["J"],
        "median_ratio": best["median_ratio"],
        "shape_ms": best["shape_ms"],
        "summary": summary(curves, best["parts"], best["k"]),
        "fibre_floor": {
            "applied": floor,
            "bound": FIBRE_FLOOR,
            "shortest_start": shortest_fibres(model, {}, mtu),
            "shortest": best["floor"],
        },
        "unconstrained": {
            "k": list(free["k"]),
            "slack": {
                "soleus": free["slack"]["soleus"],
                "gastrocnemius": free["slack"]["gasmed"],
            },
            "J": free["J"],
            "median_ratio": free["median_ratio"],
            "shape_ms": free["shape_ms"],
            "shortest": free["floor"],
        },
        "held_out": {
            "rule": "strength_wide_fit.held_out (study hash)",
            "k_fit_set_only": list(k_fit),
            "held_out_curves": len(test),
            "summary": summary(
                [curves[i] for i in test], [best["parts"][i] for i in test], k_fit
            ),
        },
        "grid": table,
    }


def record(fitted: dict[str, Any], parent: dict[str, Any]) -> dict[str, Any]:
    """The calf variant record: *parent* with the soleus / gastrocnemius values set."""
    from make_strength_variants import manifest_entries  # noqa: PLC0415

    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path  # noqa: PLC0415

    rec = copy.deepcopy(parent)
    rec.pop("wide_fit", None)
    pf = "Ankle-Plantarflexor"
    k_sol, k_gas = fitted["k"]
    s0 = (parent.get("slack_shifts") or {}).get(pf, 0.0)
    k0 = parent["group_multipliers"][pf]
    rec["muscle_multipliers"] = {
        "soleus": k0 * k_sol,
        **dict.fromkeys(GASTROCNEMIUS, k0 * k_gas),
    }
    rec["muscle_slack_shifts"] = {
        "soleus": s0 + fitted["slack"]["soleus"],
        **dict.fromkeys(GASTROCNEMIUS, s0 + fitted["slack"]["gastrocnemius"]),
    }
    rec["calf_fit"] = {
        "parent": fitted["variant"],
        "method": __doc__.split("\n\n")[1].replace("\n", " "),
        "sources": list(SOURCES),
        "curves": fitted["curves"],
        "studies": fitted["studies"],
        "knee_classes_deg": fitted["knee_classes_deg"],
        "k_relative_to_parent": {"soleus": k_sol, "gastrocnemius": k_gas},
        "slack_shift_relative_to_parent": fitted["slack"],
        "model_over_measured": fitted["summary"],
        "held_out": fitted["held_out"],
    }
    if "fibre_floor" in fitted:
        rec["calf_fit"]["fibre_floor"] = fitted["fibre_floor"]
        rec["calf_fit"]["unconstrained"] = {
            k: fitted["unconstrained"][k]
            for k in ("k", "slack", "median_ratio", "shape_ms", "shortest")
        }
    rec["references"] = manifest_entries(
        [biomech_refs_path(p) for p in (jr.CHEN_CSV, jr.HUSSAIN_CSV)]
        + [
            biomech_refs_path(
                Path("joint_strength/anderson2007/anderson2007_coefficients.csv")
            )
        ]
    )
    return rec


def check(name: str, path: Path, fitted: dict[str, Any]) -> float:
    """Largest |built - fitted| model/measured peak ratio over the curves (built body, multipliers 1)."""
    model = em.compile_spec(
        build_fullbody_v2_spec(sv.strength_variant(name, path=path))
    )
    curves = prepare(model, measured_curves())
    got = summary(curves, [contributions(c, {}) for c in curves], (1.0, 1.0))
    return max(
        abs(got[cls]["ratio_median"] - fitted["summary"][cls]["ratio_median"])
        for cls in got
    )


def cmd_fit(args: argparse.Namespace) -> int:
    """``fit`` subcommand."""
    out = fit(args.variant, args.variants_json, floor=not args.no_fibre_floor)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"fit_{args.name}.json").write_text(json.dumps(out, indent=1))
    print(
        json.dumps(
            {k: out[k] for k in ("k", "slack", "J", "summary", "held_out")}, indent=1
        )
    )
    return 0


def write_variants(records: dict[str, dict[str, Any]], path: Path) -> Path:
    """The shipped variants file plus (or with replaced) calf *records*, written to *path*.

    Raises:
        AssertionError: If any other variant would change.
    """
    text = sv.VARIANTS_JSON.read_text()
    data = json.loads(text)
    data["variants"].update(records)
    out = json.dumps(data, indent=1) + "\n"
    old, new = json.loads(text)["variants"], json.loads(out)["variants"]
    for name, rec in old.items():
        if name not in records and json.dumps(new[name]) != json.dumps(rec):
            raise AssertionError(f"variant {name!r} would change")
    path.write_text(out)
    return path


def cmd_write(args: argparse.Namespace) -> int:
    """``write`` subcommand: add the fitted calf variants to a variants file."""
    parents = json.loads(sv.VARIANTS_JSON.read_text())["variants"]
    fits = {}
    records = {}
    for f in args.fit_json:
        name = f.stem.removeprefix("fit_")
        fitted = json.loads(f.read_text())
        if PARENTS.get(name) != fitted["variant"]:
            raise ValueError(
                f"{name}: fitted on {fitted['variant']}, expected {PARENTS.get(name)}"
            )
        fits[name] = fitted
        records[name] = record(fitted, parents[fitted["variant"]])
    path = write_variants(records, args.variants_json)
    for name, fitted in fits.items():
        err = check(name, path, fitted)
        print(f"{name}: built body reproduces the fit within {err:.2e} (median ratio)")
        if err > 1e-3:
            raise AssertionError(f"{name}: built body differs from the fit by {err}")
    print(f"wrote {path} with {sorted(records)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--variant", required=True, help="starting variant")
    f.add_argument("--name", required=True, choices=sorted(PARENTS))
    f.add_argument("--variants-json", type=Path, default=None)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument(
        "--no-fibre-floor",
        action="store_true",
        help="fit without the fibre-length floor (the shipped elastic variant)",
    )
    f.set_defaults(fn=cmd_fit)
    w = sub.add_parser("write")
    w.add_argument("--fit-json", type=Path, nargs="+", required=True)
    w.add_argument("--variants-json", type=Path, required=True)
    w.set_defaults(fn=cmd_write)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
