# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Metrics, tables and figures of ``strength_wide.py evaluate`` outputs.

Reads ``points.json`` and ``eval_<body>.json`` of a folder and writes
``analysis.json``, ``tables.md`` and ``fig_*.png`` there. Every metric uses the
reference groups only (:func:`myosuite.biomechanics.joint_moment_refs.is_reference_group`)
and torques normalised to the reference person.

* Isometric, per measured curve with three or more angles: the model's peak over
  the measured angles over the measured peak (``peak_ratio``), the angle of the
  model's peak minus that of the measured peak (``peak_shift_deg``; measured
  peak strictly inside the tested range), and the RMS difference of the two
  curves after dividing each by its own peak (``shape_rms``).
* Isokinetic, per dataset: moment at each speed over that at the dataset's
  reference speed (isometric if tested, else its slowest concentric speed), each
  the peak over the measured angles; ``velocity_log_err`` is
  ``log(model ratio / measured ratio)``. Absolute errors per speed band too.
* Passive, per curve: mean signed and RMS error [N m].
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

SPEED_BANDS = (
    ("ecc>=120", -1e9, -119.0),
    ("ecc30-90", -119.0, -1.0),
    ("iso", -1.0, 1.0),
    ("con<=45", 1.0, 46.0),
    ("con60-90", 46.0, 100.0),
    ("con120-150", 100.0, 160.0),
    ("con180-210", 160.0, 220.0),
    ("con240+", 220.0, 1e9),
)
"""Speed bands [deg/s] (concentric positive)."""


def band(v: float) -> str:
    """Speed band of a speed."""
    for name, lo, hi in SPEED_BANDS:
        if lo < v <= hi:
            return name
    return "other"


def _q(x: Sequence[float]) -> dict[str, float]:
    a = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "median": float(np.median(a)),
        "q25": float(np.percentile(a, 25)),
        "q75": float(np.percentile(a, 75)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def load(folder: Path, bodies: Sequence[str]) -> tuple[list[dict], dict[str, dict]]:
    """Points and per-body evaluations of *folder*."""
    points = json.loads((folder / "points.json").read_text())
    evals = {}
    for b in bodies:
        f = folder / f"eval_{b.replace(':', '_')}.json"
        if f.exists():
            evals[b] = json.loads(f.read_text())
    return points, evals


def effort(p: dict) -> float:
    """Normalised measured torque along the effort (signed for passive)."""
    if p["action"] == "passive":
        return p["scaled_nm"]
    from myosuite.biomechanics.cmaes_calibration_refs import (  # noqa: PLC0415
        NORMATIVE_ACTIONS,
    )

    return p["scaled_nm"] * NORMATIVE_ACTIONS[p["action"]][2]


def isometric_metrics(
    points: list[dict], ev: dict, use: set[int]
) -> dict[str, list[dict[str, Any]]]:
    """Per-curve isometric metrics, by action."""
    model = np.asarray(ev["model_value_nm"])
    curve_of: dict[int, dict] = {}
    for c in ev["curves"]:
        for i in c["points"]:
            curve_of[i] = c
    by: dict[str, list[int]] = defaultdict(list)
    for i in use:
        p = points[i]
        if p["kind"] == "isometric" and p["angle_deg"] is not None:
            by[p["curve"]].append(i)
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for curve, idx in by.items():
        idx = sorted(idx, key=lambda i: points[i]["angle_deg"])
        ang = np.array([points[i]["angle_deg"] for i in idx])
        if len(set(np.round(ang, 3))) < 3:
            continue
        d = np.array([effort(points[i]) for i in idx])
        m = model[idx]
        if d.max() <= 0 or not np.all(np.isfinite(m)):
            continue
        k = int(np.argmax(d))
        rec: dict[str, Any] = {
            "curve": curve,
            "study": points[idx[0]]["study"],
            "action": points[idx[0]]["action"],
            "posture": points[idx[0]]["posture_deg"],
            "data_peak_nm": float(d.max()),
            "data_peak_angle": float(ang[k]),
            "model_peak_nm": float(m.max()),
            "peak_ratio": float(m.max() / d.max()),
            "shape_rms": float(
                np.sqrt(np.mean((m / max(m.max(), 1e-9) - d / d.max()) ** 2))
            ),
            "log_err": np.log(np.maximum(m, 1e-3) / np.maximum(d, 1e-3)).tolist(),
            "angles": ang.tolist(),
        }
        c = curve_of[idx[0]]
        same = all(curve_of[i] is c for i in idx)
        if 0 < k < len(idx) - 1 and same:
            a = np.asarray(c["angles_deg"])
            t = np.asarray(c["torque_nm"])
            inside = (a >= ang.min()) & (a <= ang.max())
            if inside.any():
                rec["model_peak_angle"] = float(a[inside][np.argmax(t[inside])])
                rec["peak_shift_deg"] = rec["model_peak_angle"] - rec["data_peak_angle"]
        out[rec["action"]].append(rec)
    return out


def velocity_metrics(
    points: list[dict], ev: dict, use: set[int]
) -> dict[str, list[dict[str, Any]]]:
    """Per-dataset velocity dependence, by action."""
    model = np.asarray(ev["model_value_nm"])
    by: dict[str, dict[float, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i in use:
        p = points[i]
        if p["kind"] in ("isometric", "isokinetic") and p["action"] != "passive":
            key = (
                p["dataset"]
                if p["source"] != "hussain2016" and p["source"] != "anderson2007"
                else p["dataset"]
            )
            by[key][p["velocity_deg_s"]].append(i)
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ds, per_v in by.items():
        if len(per_v) < 2:
            continue
        peaks = {}
        for v, idx in per_v.items():
            d = np.array([effort(points[i]) for i in idx])
            m = model[idx]
            if not np.all(np.isfinite(m)) or d.max() <= 0:
                continue
            peaks[v] = (float(d.max()), float(m.max()), idx)
        if len(peaks) < 2:
            continue
        pos = sorted(v for v in peaks if v > 0)
        ref = 0.0 if 0.0 in peaks else (pos[0] if pos else None)
        if ref is None:
            continue
        d0, m0, _ = peaks[ref]
        action = points[next(iter(per_v.values()))[0]]["action"]
        for v, (d, m, idx) in peaks.items():
            if v == ref:
                continue
            out[action].append(
                {
                    "dataset": ds,
                    "study": points[idx[0]]["study"],
                    "velocity": v,
                    "ref_velocity": ref,
                    "band": band(v),
                    "data_ratio": d / d0,
                    "model_ratio": m / max(m0, 1e-9),
                    "velocity_log_err": math.log(
                        max(m / max(m0, 1e-9), 1e-3) / (d / d0)
                    ),
                    "abs_ratio": m / d,
                }
            )
    return out


def absolute_by_band(
    points: list[dict], ev: dict, use: set[int]
) -> dict[str, dict[str, dict[str, float]]]:
    """Model / measured moment per action and speed band (points with a value)."""
    model = np.asarray(ev["model_value_nm"])
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    data: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for i in use:
        p = points[i]
        if p["action"] == "passive" or not np.isfinite(model[i]):
            continue
        d = effort(p)
        if d <= 0:
            continue
        acc[p["action"]][band(p["velocity_deg_s"])].append(
            math.log(max(model[i], 1e-3) / d)
        )
        data[p["action"]][band(p["velocity_deg_s"])].append(d)
    return {
        a: {
            b: {
                "median_model_over_data": float(math.exp(np.median(v))),
                "q25": float(math.exp(np.percentile(v, 25))),
                "q75": float(math.exp(np.percentile(v, 75))),
                "n": len(v),
                "data_median_nm": float(np.median(data[a][b])),
            }
            for b, v in per.items()
        }
        for a, per in acc.items()
    }


def passive_metrics(
    points: list[dict], ev: dict, use: set[int]
) -> dict[str, list[dict[str, Any]]]:
    """Per-curve passive errors, by joint."""
    model = np.asarray(ev["model_value_nm"])
    by: dict[str, list[int]] = defaultdict(list)
    for i in use:
        if points[i]["kind"] == "passive":
            by[points[i]["curve"]].append(i)
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for curve, idx in by.items():
        idx = sorted(idx, key=lambda i: points[i]["angle_deg"])
        d = np.array([points[i]["scaled_nm"] for i in idx])
        m = model[idx]
        if not np.all(np.isfinite(m)):
            continue
        ang = np.array([points[i]["angle_deg"] for i in idx])
        e = m - d
        out[points[idx[0]]["joint"]].append(
            {
                "curve": curve,
                "study": points[idx[0]]["study"],
                "posture": points[idx[0]]["posture_deg"],
                "mean_err_nm": float(e.mean()),
                "rms_err_nm": float(np.sqrt(np.mean(e**2))),
                "offset_free_rms_nm": float(np.sqrt(np.mean((e - e.mean()) ** 2))),
                "err_low_end_nm": float(e[0]),
                "err_high_end_nm": float(e[-1]),
                "angle_low": float(ang[0]),
                "angle_high": float(ang[-1]),
                "data_low": float(d[0]),
                "data_high": float(d[-1]),
                "model_low": float(m[0]),
                "model_high": float(m[-1]),
            }
        )
    return out


def summarise(points: list[dict], ev: dict) -> dict[str, Any]:
    """Every metric of one body."""
    use = {p["index"] for p in points if p["reference_group"]}
    iso = isometric_metrics(points, ev, use)
    vel = velocity_metrics(points, ev, use)
    pas = passive_metrics(points, ev, use)
    out: dict[str, Any] = {"isometric": {}, "velocity": {}, "passive": {}}
    for a, recs in sorted(iso.items()):
        logs = [x for r in recs for x in r["log_err"]]
        per_curve_scale = [float(np.median(r["log_err"])) for r in recs]
        resid = [x - s for r, s in zip(recs, per_curve_scale) for x in r["log_err"]]
        out["isometric"][a] = {
            "curves": len(recs),
            "peak_ratio": _q([r["peak_ratio"] for r in recs]),
            "data_peak_nm": _q([r["data_peak_nm"] for r in recs]),
            "model_peak_nm": _q([r["model_peak_nm"] for r in recs]),
            "peak_shift_deg": _q([r.get("peak_shift_deg", np.nan) for r in recs]),
            "data_peak_angle": _q(
                [r["data_peak_angle"] for r in recs if "peak_shift_deg" in r]
            ),
            "model_peak_angle": _q(
                [r["model_peak_angle"] for r in recs if "peak_shift_deg" in r]
            ),
            "shape_rms": _q([r["shape_rms"] for r in recs]),
            "rms_log_err": float(np.sqrt(np.mean(np.square(logs)))) if logs else None,
            "rms_log_err_after_global_scale": float(
                np.sqrt(np.mean(np.square(np.asarray(logs) - np.median(logs))))
            )
            if logs
            else None,
            "rms_log_err_after_per_curve_scale": float(
                np.sqrt(np.mean(np.square(resid)))
            )
            if resid
            else None,
            "per_curve": recs,
        }
    for a, recs in sorted(vel.items()):
        per_band: dict[str, list[dict]] = defaultdict(list)
        for r in recs:
            per_band[r["band"]].append(r)
        out["velocity"][a] = {
            b: {
                "n": len(v),
                "data_ratio": _q([r["data_ratio"] for r in v]),
                "model_ratio": _q([r["model_ratio"] for r in v]),
                "velocity_log_err": _q([r["velocity_log_err"] for r in v]),
            }
            for b, v in sorted(per_band.items())
        }
        out["velocity"][a]["per_dataset"] = recs
    for j, recs in sorted(pas.items()):
        out["passive"][j] = {
            "curves": len(recs),
            "mean_err_nm": _q([r["mean_err_nm"] for r in recs]),
            "rms_err_nm": _q([r["rms_err_nm"] for r in recs]),
            "offset_free_rms_nm": _q([r["offset_free_rms_nm"] for r in recs]),
            "per_curve": recs,
        }
    out["absolute_by_band"] = absolute_by_band(points, ev, use)
    return out


def _fmt(q: dict[str, float], f: str = "{:.2f}") -> str:
    if not q or q.get("n", 0) == 0:
        return "-"
    return f"{f.format(q['median'])} [{f.format(q['q25'])}, {f.format(q['q75'])}]"


def tables(summary: dict[str, dict[str, Any]]) -> str:
    """Markdown tables of the per-body summaries."""
    bodies = list(summary)
    lines = ["## Isometric: model peak / measured peak, median [IQR] over curves", ""]
    actions = sorted({a for s in summary.values() for a in s["isometric"]})
    lines.append("| action | curves | measured peak N m | " + " | ".join(bodies) + " |")
    lines.append("|---" * (3 + len(bodies)) + "|")
    for a in actions:
        first = next(s["isometric"][a] for s in summary.values() if a in s["isometric"])
        row = [a, str(first["curves"]), _fmt(first["data_peak_nm"], "{:.0f}")]
        row += [
            _fmt(s["isometric"].get(a, {}).get("peak_ratio", {}))
            for s in summary.values()
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## Isometric: peak angle shift model - measured [deg], median [IQR]",
        "",
    ]
    lines.append("| action | measured peak angle | " + " | ".join(bodies) + " |")
    lines.append("|---" * (2 + len(bodies)) + "|")
    for a in actions:
        first = next(s["isometric"][a] for s in summary.values() if a in s["isometric"])
        row = [a, _fmt(first["data_peak_angle"], "{:.0f}")]
        row += [
            _fmt(s["isometric"].get(a, {}).get("peak_shift_deg", {}), "{:+.0f}")
            for s in summary.values()
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## Isometric: RMS log error (all points / after one scale per action / after one scale per curve)",
        "",
    ]
    lines.append("| action | " + " | ".join(bodies) + " |")
    lines.append("|---" * (1 + len(bodies)) + "|")
    for a in actions:
        row = [a]
        for s in summary.values():
            r = s["isometric"].get(a)
            row.append(
                "-"
                if r is None
                else f"{r['rms_log_err']:.2f} / {r['rms_log_err_after_global_scale']:.2f} / {r['rms_log_err_after_per_curve_scale']:.2f}"
            )
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## Velocity: moment / reference-speed moment, measured vs model (median)",
        "",
    ]
    vactions = sorted({a for s in summary.values() for a in s["velocity"]})
    lines.append("| action | band | n | measured | " + " | ".join(bodies) + " |")
    lines.append("|---" * (4 + len(bodies)) + "|")
    for a in vactions:
        bands = sorted(
            {
                b
                for s in summary.values()
                for b in s["velocity"].get(a, {})
                if b != "per_dataset"
            },
            key=lambda b: (
                [n for n, _, _ in SPEED_BANDS].index(b)
                if b in [n for n, _, _ in SPEED_BANDS]
                else 99
            ),
        )
        for b in bands:
            first = next(
                s["velocity"][a][b]
                for s in summary.values()
                if b in s["velocity"].get(a, {})
            )
            row = [a, b, str(first["n"]), _fmt(first["data_ratio"])]
            row += [
                _fmt(s["velocity"].get(a, {}).get(b, {}).get("model_ratio", {}))
                for s in summary.values()
            ]
            lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## Absolute: model / measured moment by speed band, median [IQR] over points",
        "",
    ]
    lines.append(
        "| action | band | n | measured median N m | " + " | ".join(bodies) + " |"
    )
    lines.append("|---" * (4 + len(bodies)) + "|")
    aactions = sorted({a for s in summary.values() for a in s["absolute_by_band"]})
    for a in aactions:
        first_body = next(s for s in summary.values() if a in s["absolute_by_band"])
        for b in [n for n, _, _ in SPEED_BANDS]:
            f = first_body["absolute_by_band"][a].get(b)
            if f is None:
                continue
            row = [a, b, str(f["n"]), f"{f['data_median_nm']:.0f}"]
            for s in summary.values():
                x = s["absolute_by_band"].get(a, {}).get(b)
                row.append(
                    "-"
                    if x is None
                    else f"{x['median_model_over_data']:.2f} [{x['q25']:.2f}, {x['q75']:.2f}]"
                )
            lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## Passive: model - measured [N m], median over curves of the per-curve mean (RMS)",
        "",
    ]
    lines.append("| joint | curves | " + " | ".join(bodies) + " |")
    lines.append("|---" * (2 + len(bodies)) + "|")
    for j in sorted({j for s in summary.values() for j in s["passive"]}):
        first = next(s["passive"][j] for s in summary.values() if j in s["passive"])
        row = [j, str(first["curves"])]
        for s in summary.values():
            r = s["passive"].get(j)
            row.append(
                "-"
                if r is None
                else f"{r['mean_err_nm']['median']:+.1f} ({r['rms_err_nm']['median']:.1f})"
            )
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def figures(folder: Path, points: list[dict], evals: dict[str, dict]) -> list[str]:
    """Torque-angle, torque-velocity and passive figures; returns their paths."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    colors = dict(
        zip(
            evals,
            (
                "#4C72B0",
                "#DD8452",
                "#55A868",
                "#C44E52",
                "#8172B3",
                "#937860",
                "#DA8BC3",
            ),
        )
    )
    written = []
    ref = [p for p in points if p["reference_group"]]
    actions = sorted({p["action"] for p in ref if p["kind"] == "isometric"})
    n = len(actions)
    fig, axes = plt.subplots(
        math.ceil(n / 4), 4, figsize=(16, 3.6 * math.ceil(n / 4)), squeeze=False
    )
    for ax, a in zip(axes.flat, actions):
        pts = [p for p in ref if p["kind"] == "isometric" and p["action"] == a]
        by: dict[str, list[dict]] = defaultdict(list)
        for p in pts:
            by[p["curve"]].append(p)
        for c, ps in by.items():
            ps.sort(key=lambda p: p["angle_deg"])
            ax.plot(
                [p["angle_deg"] for p in ps],
                [effort(p) for p in ps],
                color="0.6",
                lw=0.8,
                marker=".",
                ms=3,
            )
        postures: dict[str, int] = defaultdict(int)
        for p in pts:
            postures[json.dumps(p["posture_deg"], sort_keys=True)] += 1
        modal = max(postures, key=postures.get)
        for b, ev in evals.items():
            for c in ev["curves"]:
                cond = c["condition"]
                pose = json.dumps(dict(cond["posture_deg"]), sort_keys=True)
                if (
                    cond["action"] == a
                    and cond["velocity_deg_s"] == 0
                    and cond["measure"] == "total"
                    and pose
                    == json.dumps(
                        {k: round(v, 2) for k, v in json.loads(modal).items()},
                        sort_keys=True,
                    )
                ):
                    ax.plot(
                        c["angles_deg"],
                        c["torque_nm"],
                        color=colors[b],
                        lw=1.6,
                        label=b,
                    )
                    break
        ax.set_title(f"{a} (model at {modal})", fontsize=8)
        ax.set_xlabel("angle [deg, model]")
        ax.set_ylabel("torque [N m], ref person")
    axes.flat[0].legend(fontsize=6)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    f = folder / "fig_isometric_angle.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    written.append(str(f))

    summ = {b: summarise(points, ev) for b, ev in evals.items()}
    vactions = sorted({a for s in summ.values() for a in s["velocity"]})
    n = len(vactions)
    fig, axes = plt.subplots(
        math.ceil(n / 4), 4, figsize=(16, 3.6 * math.ceil(n / 4)), squeeze=False
    )
    for ax, a in zip(axes.flat, vactions):
        first = next(s for s in summ.values() if a in s["velocity"])
        recs = first["velocity"][a]["per_dataset"]
        ax.scatter(
            [r["velocity"] for r in recs],
            [r["data_ratio"] for r in recs],
            s=8,
            color="0.5",
            label="measured",
        )
        for b, s in summ.items():
            rs = s["velocity"].get(a, {}).get("per_dataset", [])
            ax.scatter(
                [r["velocity"] for r in rs],
                [r["model_ratio"] for r in rs],
                s=6,
                color=colors[b],
                label=b,
                alpha=0.7,
            )
        ax.axhline(1.0, color="k", lw=0.5)
        ax.set_title(a, fontsize=8)
        ax.set_xlabel("speed [deg/s], concentric +")
        ax.set_ylabel("moment / reference-speed moment")
    axes.flat[0].legend(fontsize=6)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    f = folder / "fig_velocity_ratio.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    written.append(str(f))

    joints = sorted({p["joint"] for p in ref if p["kind"] == "passive"})
    fig, axes = plt.subplots(
        1, len(joints), figsize=(5 * len(joints), 4), squeeze=False
    )
    for ax, j in zip(axes.flat, joints):
        pts = [p for p in ref if p["kind"] == "passive" and p["joint"] == j]
        ax.scatter(
            [p["angle_deg"] for p in pts],
            [p["scaled_nm"] for p in pts],
            s=3,
            color="0.6",
            label="measured",
        )
        for b, ev in evals.items():
            m = np.asarray(ev["model_value_nm"])
            ax.scatter(
                [p["angle_deg"] for p in pts],
                [m[p["index"]] for p in pts],
                s=2,
                color=colors[b],
                label=b,
                alpha=0.5,
            )
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"passive {j}")
        ax.set_xlabel("angle [deg, model]")
        ax.set_ylabel("moment [N m], + along coordinate")
    axes.flat[0].legend(fontsize=6, markerscale=3)
    fig.tight_layout()
    f = folder / "fig_passive.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    written.append(str(f))
    return written


def split_errors(
    points: list[dict], ev: dict
) -> dict[str, dict[str, dict[str, float]]]:
    """RMS error per action on fitted and held-out studies (:func:`strength_wide_fit.held_out`).

    Efforts: RMS of ``log(model / measured)`` over every point (all speeds; model
    floored at 5 % of the measurement) and the count of non-positive model values.
    Passive: RMS of ``model - measured`` [N m] per joint.
    """
    from strength_wide_fit import held_out  # noqa: PLC0415

    model = np.asarray(ev["model_value_nm"])
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    nonpos: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for p in points:
        i = p["index"]
        if not p["reference_group"] or not np.isfinite(model[i]):
            continue
        split = "heldout" if held_out(p["study"]) else "fit"
        if p["action"] == "passive":
            acc[f"passive:{p['joint']}"][split].append(model[i] - p["scaled_nm"])
            continue
        d = effort(p)
        if d <= 0:
            continue
        nonpos[p["action"]][split] += int(model[i] <= 0)
        acc[p["action"]][split].append(math.log(max(model[i], 0.05 * d) / d))
    return {
        a: {
            s: {
                "n": len(v),
                "rms": float(np.sqrt(np.mean(np.square(v)))),
                "nonpositive": nonpos[a][s],
            }
            for s, v in per.items()
        }
        for a, per in acc.items()
    }


def split_table(errors: dict[str, dict[str, Any]]) -> str:
    """Markdown: fit / held-out RMS per action and body."""
    bodies = list(errors)
    keys = sorted({a for e in errors.values() for a in e})
    lines = [
        "## Fit vs held-out studies: RMS log(model/measured) for efforts (all speeds), RMS N m for passive; fit / held-out (n)",
        "",
        "| action | " + " | ".join(bodies) + " |",
        "|---" * (1 + len(bodies)) + "|",
    ]
    for a in keys:
        row = [a]
        for b in bodies:
            e = errors[b].get(a, {})
            f, h = e.get("fit"), e.get("heldout")
            cell = (
                (f"{f['rms']:.2f}" if f else "-")
                + " / "
                + (f"{h['rms']:.2f}" if h else "-")
            )
            n = f"({f['n'] if f else 0}/{h['n'] if h else 0})"
            bad = sum(x.get("nonpositive", 0) for x in (f or {}, h or {}))
            row.append(cell + " " + n + (f" [{bad} <= 0]" if bad else ""))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def analyze(folder: Path, bodies: Sequence[str]) -> dict[str, Any]:
    """Write ``analysis.json``, ``tables.md`` and figures for the evaluated bodies."""
    points, evals = load(folder, bodies)
    summary = {b: summarise(points, ev) for b, ev in evals.items()}
    errors = {b: split_errors(points, ev) for b, ev in evals.items()}
    for b in summary:
        summary[b]["split_errors"] = errors[b]
    (folder / "analysis.json").write_text(json.dumps(summary, default=float))
    (folder / "tables.md").write_text(tables(summary) + "\n" + split_table(errors))
    figs = figures(folder, points, evals)
    print("wrote", folder / "analysis.json", folder / "tables.md", *figs, sep="\n  ")
    return summary
