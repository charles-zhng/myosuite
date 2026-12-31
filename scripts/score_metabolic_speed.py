# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Score the metabolic cost of saved walking rollouts against speed, with Baček 2024 people.

Reads rollouts written by ``scripts/eval_fullbody_v2_biomech.py --save-rollout`` (files or
folders of ``*_cpu.npz``) and the free-walking tests of Baček et al. 2024
(:mod:`myosuite.integrations.bacek2024`), and writes a JSON report, a Markdown table and
optionally a figure::

    python -I scripts/score_metabolic_speed.py --rollout rollouts/ \
        --out metabolic_speed.json --figure metabolic_speed.png

Run it with ``python -I`` from a directory outside the reference data (the script puts
its own repository on ``sys.path``).

Method (:mod:`myosuite.biomechanics.metabolic_speed`):

* Model: per rollout, over whole right gait cycles starting after ``--skip-s``, the
  realised speed (root displacement along the forward axis over time), stride frequency,
  and gross/net metabolic power and cost of transport with the Umberger 2010 and
  Bhargava 2004 models with measured muscle masses (gross = muscles + ``--basal``, net =
  gross - ``--standing``).
* People: per subject and free-walking test, the steady-state net power (last 20 % of
  breaths) and the median stride time; gross = net + the subject's resting rate.
* Comparison under dynamic similarity, with each walker's own leg length: speed
  ``v / sqrt(g L)``, stride frequency ``f sqrt(L / g)``, power ``P / (g sqrt(g L))``. A
  quadratic surface of dimensionless net power in dimensionless speed and stride
  frequency is fitted to every subject and test; a model point is scored against the
  surface at its own speed and stride frequency (converted back with the model's leg
  length). Points outside the convex hull of the people's speeds and frequencies are
  flagged as extrapolated.
* Ceiling: every subject is held out in turn and their tests scored against the surface
  fitted to the others; the model's relative error is placed among those errors.
* Speed trend: per group of rollouts (``--group-pattern``), the slope of the model's
  dimensionless net power and cost of transport over dimensionless speed, against the
  surface's slope at the group's mean point and every subject's slope between the two
  fastest belt speeds at preferred cadence.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myosuite.biomechanics import metabolic_speed as ms  # noqa: E402
from myosuite.biomechanics.metabolics import SCORING_ENERGY  # noqa: E402
from myosuite.biomechanics.emg_cohort import summarize  # noqa: E402
from myosuite.biomechanics.rollout_record import load_rollout  # noqa: E402
from myosuite.integrations import bacek2024  # noqa: E402

PRIMARY = "umberger2010"


# --------------------------------------------------------------------------- people


def population(table: bacek2024.FreeWalking) -> dict[str, Any]:
    """Dimensionless quantities, surface fit, held-out ceiling and summaries of the people."""
    L = table.leg_length_m.astype(float)
    v = ms.dimensionless_speed(table.speed_m_s, L)
    f = ms.dimensionless_frequency(table.stride_frequency_hz, L)
    p = ms.dimensionless_power(table.net_power_w_per_kg, L)
    ok = np.isfinite(v) & np.isfinite(f) & np.isfinite(p)
    surf = ms.fit_surface(v[ok], f[ok], p[ok])
    loo = ms.leave_one_subject_out(table.subject[ok], v[ok], f[ok], p[ok])
    speeds = sorted({float(s) for s in table.speed_m_s})
    seg = {
        f"{a:g}-{b:g}": ms.segment_slopes(table.subject, table.speed_m_s,
                                          table.cadence_offset_pct, v, p, (a, b))
        for a, b in zip(speeds[:-1], speeds[1:])
    }  # fmt: skip
    pref = ok & (table.cadence_offset_pct == 0)
    f_pref = np.polyfit(v[pref], f[pref], 1)
    return {"v_hat": v, "f_hat": f, "p_hat": p, "ok": ok, "surface": surf, "loo": loo,
            "segments": seg, "upper_segment": f"{speeds[-2]:g}-{speeds[-1]:g}",
            "f_pref_line": f_pref, "hull": np.stack([v[ok], f[ok]], 1)}  # fmt: skip


def condition_table(table: bacek2024.FreeWalking, pop: dict[str, Any]) -> list[dict]:
    """Mean, between-subject SD and count of every free-walking test."""
    rows = []
    for t, (speed, off) in bacek2024.FREE_TESTS.items():
        k = table.test == t
        row = {"test": t, "speed_m_s": speed, "cadence_offset_pct": off}
        for name, x in (
            ("net_power_w_per_kg", table.net_power_w_per_kg),
            ("gross_power_w_per_kg", table.gross_power_w_per_kg),
            ("net_cot_j_per_kg_m", table.net_cot_j_per_kg_m),
            ("stride_frequency_hz", table.stride_frequency_hz),
            ("v_hat", pop["v_hat"]), ("f_hat", pop["f_hat"]), ("p_hat", pop["p_hat"]),
        ):  # fmt: skip
            y = np.asarray(x, float)[k]
            y = y[np.isfinite(y)]
            row[name] = {"mean": float(y.mean()) if len(y) else float("nan"),
                         "sd": float(y.std(ddof=1)) if len(y) > 1 else float("nan"),
                         "n": int(len(y))}  # fmt: skip
        rows.append(row)
    return rows


def dataset_checks(table: bacek2024.FreeWalking, pop: dict[str, Any]) -> dict[str, Any]:
    """Consistency checks on the data and the fit."""
    sp = table.speed_m_s
    ratio = table.net_cot_j_per_kg_m * sp / table.net_power_w_per_kg
    surf = pop["surface"]
    pref_means = {
        f"{s:g}": float(np.nanmean(table.net_power_w_per_kg[(sp == s)
                                   & (table.cadence_offset_pct == 0)]))
        for s in sorted(set(sp.tolist()))
    }  # fmt: skip
    return {
        "n_subjects": len(set(table.subject.tolist())),
        "n_tests_with_energetics": int(np.isfinite(table.net_power_w_per_kg).sum()),
        "n_tests_with_strides": int(np.isfinite(table.stride_time_s).sum()),
        "n_tests_used": int(pop["ok"].sum()),
        "subjects_without_leg_length": sorted(
            set(table.subject[~np.isfinite(table.leg_length_m)].tolist())),
        "cot_times_speed_over_power": summarize(ratio.tolist()),
        "resting_w_per_kg": summarize(np.unique(table.resting_w_per_kg).tolist()),
        "net_power_pref_cadence_by_speed": pref_means,
        "measured_over_target_cadence": summarize(
            (120.0 / table.stride_time_s / table.cadence_target_steps_min).tolist()),
        "surface_coef": dict(zip(ms.FEATURES, surf.coef.tolist())),
        "surface_residual_sd_p_hat": surf.residual_sd, "surface_n": surf.n,
        "surface_r2": float(1 - surf.residual_sd**2 * (surf.n - 6) / (surf.n - 1)
                            / np.var(pop["p_hat"][pop["ok"]], ddof=1)),
        "preferred_f_hat_line": {"intercept": float(pop["f_pref_line"][1]),
                                 "slope": float(pop["f_pref_line"][0])},
        "v_hat_range": [float(np.nanmin(pop["v_hat"])), float(np.nanmax(pop["v_hat"]))],
    }  # fmt: skip


def ceiling(pop: dict[str, Any]) -> dict[str, Any]:
    """Held-out-subject agreement with the population (levels and speed slopes)."""
    loo = pop["loo"]
    seg = pop["segments"][pop["upper_segment"]]
    out: dict[str, Any] = {
        "abs_relative_error": summarize(np.abs(loo["relative_error"]).tolist()),
        "relative_error": summarize(loo["relative_error"].tolist()),
        "abs_z": summarize(np.abs(loo["z"]).tolist()),
        "subject_offset": summarize(loo["subject_mean_relative_error"].tolist()),
        "upper_segment": pop["upper_segment"],
    }
    for key in ("p_slope", "c_slope"):
        x = seg[key]
        dev = [x[i] - np.delete(x, i).mean() for i in range(len(x))]
        out[key] = {"subjects": summarize(x.tolist()), "mean": float(x.mean()),
                    "sd": float(x.std(ddof=1)),
                    "abs_deviation_from_others": summarize(np.abs(dev).tolist())}  # fmt: skip
    return out


# --------------------------------------------------------------------------- model


def collect(paths: list[Path]) -> list[Path]:
    """Rollout files from files and folders (``*_cpu.npz`` in a folder)."""
    out = []
    for p in paths:
        out += sorted(p.glob("*_cpu.npz")) if p.is_dir() else [p]
    return out


def group_of(label: str, pattern: str) -> str:
    """First capture group of *pattern* in *label*, else the label."""
    m = re.search(pattern, label)
    return m.group(1) if m else label


def score_rollout(
    r: dict[str, Any], pop: dict[str, Any], args: argparse.Namespace
) -> dict:
    """Energetics of one rollout and its place among the people."""
    e = ms.rollout_energetics(r, args.skip_s, args.basal, args.standing)
    e["clip"] = str(r["clip"])
    e["policy"] = str(r["policy"])
    v, f = e["v_hat"], e["f_hat"]
    a, b = pop["f_pref_line"][1], pop["f_pref_line"][0]
    e["human_preferred_f_hat"] = float(a + b * v)
    e["cadence_offset_from_human_pct"] = float((f / (a + b * v) - 1) * 100)
    e["inside_human_range"] = bool(
        np.isfinite(f) and ms.in_hull([v, f], pop["hull"])[0]
    )
    e["usable"] = bool(e["n_cycles"] >= args.min_cycles and not e["terminated"]
                       and e["distance_m"] > 0)  # fmt: skip
    for name in ms.MODELS:
        m = e[name]
        m["vs_human"] = ms.compare_point(v, f, m["net_p_hat"], e["leg_length_m"],
                                         e["speed_m_s"], pop["surface"], pop["loo"])  # fmt: skip
    return e


def score_group(runs: list[dict], pop: dict[str, Any], ceil: dict[str, Any]) -> dict:
    """Aggregate of a group's usable rollouts and its speed trend against the people."""
    u = [r for r in runs if r["usable"]]
    out: dict[str, Any] = {"n_rollouts": len(runs), "n_usable": len(u)}
    if not u:
        return out
    v = np.array([r["v_hat"] for r in u])
    f = np.array([r["f_hat"] for r in u])
    for key in ("speed_m_s", "stride_frequency_hz", "v_hat", "f_hat", "leg_length_m",
                "cadence_offset_from_human_pct", "reference_speed_m_s"):  # fmt: skip
        out[key] = summarize([r[key] for r in u])
    out["fraction_inside_human_range"] = float(
        np.mean([r["inside_human_range"] for r in u])
    )
    seg = pop["segments"][pop["upper_segment"]]
    surf = pop["surface"]
    vm, fm = float(np.nanmean(v)), float(np.nanmean(f))
    for name in ms.MODELS:
        m = [r[name] for r in u]
        g: dict[str, Any] = {}
        for key in ("net_power_w_per_kg", "gross_power_w_per_kg", "muscle_power_w_per_kg",
                    "net_cot_j_per_kg_m", "gross_cot_j_per_kg_m"):  # fmt: skip
            g[key] = summarize([x[key] for x in m])
        for key in ("human_net_power_w_per_kg", "human_net_cot_j_per_kg_m",
                    "human_sd_w_per_kg", "relative_error", "z", "abs_error_percentile"):  # fmt: skip
            g[key] = summarize([x["vs_human"][key] for x in m])
        p = np.array([x["net_p_hat"] for x in m])
        ps = ms.linear_slope(v, p)
        cs = ms.linear_slope(v, p / v)
        hs = float(surf.slope_v(vm, fm))
        g["trend"] = {
            "model_p_slope": ps, "model_c_slope": cs,
            "surface_p_slope_at_mean": hs,
            "surface_c_slope_at_mean": float((hs * vm - surf.predict(vm, fm)[0]) / vm**2),
            "human_p_slope_upper_segment": ceil["p_slope"]["subjects"],
            "human_c_slope_upper_segment": ceil["c_slope"]["subjects"],
            "model_p_slope_percentile_among_subjects": ms.percentile_of(ps["slope"], seg["p_slope"]),
            "model_c_slope_percentile_among_subjects": ms.percentile_of(cs["slope"], seg["c_slope"]),
            "model_p_slope_abs_deviation_percentile": ms.percentile_of(
                abs(ps["slope"] - ceil["p_slope"]["mean"]),
                [abs(x - ceil["p_slope"]["mean"]) for x in seg["p_slope"]]),
        }  # fmt: skip
        out[name] = g
    return out


# --------------------------------------------------------------------------- output


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), 5)
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def _f(x: Any, s: str = ".2f") -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return format(x, s)


def markdown(rep: dict[str, Any]) -> str:
    """Per-group tables, the speed trend, the ceiling and the human conditions."""
    lines = ["# Metabolic cost against walking speed: model and Baček 2024", "",
             "Human values are the population surface at the model's own dimensionless "
             "speed and stride frequency, converted with the model's leg length. "
             "Median over usable rollouts (min-max in brackets for speed).", ""]  # fmt: skip
    hdr = (
        "| group | metabolic model | n | speed m/s (min-max) | stride Hz | v_hat | "
        "inside human range | net W/kg model | net W/kg human (SD) | net CoT model "
        "J/(kg m) | net CoT human | rel. error | percentile vs held-out people |"
    )
    lines += [hdr, "|" + "---|" * 13]
    for gname, g in rep["groups"].items():
        if not g.get("n_usable"):
            lines.append(f"| {gname} | | 0/{g['n_rollouts']} |" + " |" * 10)
            continue
        for name in rep["metabolic_models"]:
            m = g[name]
            lines.append(
                f"| {gname} | {name} | {g['n_usable']}/{g['n_rollouts']} | "
                f"{_f(g['speed_m_s']['median'])} ({_f(g['speed_m_s']['p05'])}-"
                f"{_f(g['speed_m_s']['p95'])}) | {_f(g['stride_frequency_hz']['median'])} | "
                f"{_f(g['v_hat']['median'], '.3f')} | {_f(g['fraction_inside_human_range'], '.0%')} | "
                f"{_f(m['net_power_w_per_kg']['median'])} | "
                f"{_f(m['human_net_power_w_per_kg']['median'])} "
                f"({_f(m['human_sd_w_per_kg']['median'])}) | "
                f"{_f(m['net_cot_j_per_kg_m']['median'])} | "
                f"{_f(m['human_net_cot_j_per_kg_m']['median'])} | "
                f"{_f(m['relative_error']['median'], '+.0%')} | "
                f"{_f(m['abs_error_percentile']['median'], '.0f')} |"
            )
    c = rep["ceiling"]
    lines += ["", f"Ceiling: a held-out person differs from the surface of the others by a "
              f"median {_f(c['abs_relative_error']['median'], '.0%')} "
              f"(95th percentile {_f(c['abs_relative_error']['p95'], '.0%')}).", "",
              "## Speed trend (dimensionless net power and CoT per unit dimensionless speed)",
              "",
              "| group | metabolic model | model dp/dv (SE, n) | surface dp/dv at group mean | "
              f"people dp/dv {c['upper_segment']} m/s median (p05-p95) | model dc/dv (SE) | "
              "surface dc/dv | people dc/dv median (p05-p95) |",
              "|" + "---|" * 8]  # fmt: skip
    for gname, g in rep["groups"].items():
        for name in rep["metabolic_models"]:
            if name not in g:
                continue
            t = g[name]["trend"]
            hp, hc = t["human_p_slope_upper_segment"], t["human_c_slope_upper_segment"]
            lines.append(
                f"| {gname} | {name} | {_f(t['model_p_slope']['slope'], '.3f')} "
                f"({_f(t['model_p_slope']['se'], '.3f')}, {t['model_p_slope']['n']}) | "
                f"{_f(t['surface_p_slope_at_mean'], '.3f')} | {_f(hp['median'], '.3f')} "
                f"({_f(hp['p05'], '.3f')}-{_f(hp['p95'], '.3f')}) | "
                f"{_f(t['model_c_slope']['slope'], '.3f')} ({_f(t['model_c_slope']['se'], '.3f')}) | "
                f"{_f(t['surface_c_slope_at_mean'], '.3f')} | {_f(hc['median'], '.3f')} "
                f"({_f(hc['p05'], '.3f')}-{_f(hc['p95'], '.3f')}) |"
            )
    lines += ["", "## People: free-walking tests (mean ± between-subject SD, n)", "",
              "| test | belt m/s | cadence offset % | net W/kg | gross W/kg | net CoT J/(kg m) | "
              "stride Hz | v_hat | f_hat |", "|" + "---|" * 9]  # fmt: skip
    for row in rep["human_conditions"]:

        def cell(k, s=".2f"):
            return f"{_f(row[k]['mean'], s)} ± {_f(row[k]['sd'], s)} ({row[k]['n']})"  # noqa: E731

        lines.append(
            f"| {row['test']} | {row['speed_m_s']:g} | {row['cadence_offset_pct']:+d} | "
            f"{cell('net_power_w_per_kg')} | {cell('gross_power_w_per_kg')} | "
            f"{cell('net_cot_j_per_kg_m')} | {cell('stride_frequency_hz')} | "
            f"{cell('v_hat', '.3f')} | {cell('f_hat', '.3f')} |"
        )
    lines += ["", "## Rollouts", "",
              "| rollout | usable | cycles | speed m/s (clip) | stride Hz | cadence vs human pref. | "
              "inside range | net W/kg U / B | human W/kg | net CoT U / B | human CoT |",
              "|" + "---|" * 11]  # fmt: skip
    for name, r in rep["runs"].items():
        u, b = r["umberger2010"], r["bhargava2004"]
        lines.append(
            f"| {name} | {r['usable']} | {r['n_cycles']} | {_f(r['speed_m_s'])} "
            f"({_f(r['reference_speed_m_s'])}) | {_f(r['stride_frequency_hz'])} | "
            f"{_f(r['cadence_offset_from_human_pct'], '+.0f')} % | {r['inside_human_range']} | "
            f"{_f(u['net_power_w_per_kg'])} / {_f(b['net_power_w_per_kg'])} | "
            f"{_f(u['vs_human']['human_net_power_w_per_kg'])} | "
            f"{_f(u['net_cot_j_per_kg_m'])} / {_f(b['net_cot_j_per_kg_m'])} | "
            f"{_f(u['vs_human']['human_net_cot_j_per_kg_m'])} |"
        )
    return "\n".join(lines) + "\n"


COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")


def figure(rep: dict[str, Any], human: dict[str, Any], path: Path) -> None:
    """Dimensionless net power, CoT and stride frequency against dimensionless speed."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    v, f, p, ok = human["v_hat"], human["f_hat"], human["p_hat"], human["ok"]
    surf = human["surface"]
    a, b = human["f_pref_line"][1], human["f_pref_line"][0]
    runs = [r for r in rep["runs"].values() if r["usable"]]
    vmax = max([float(np.nanmax(v[ok]))] + [r["v_hat"] for r in runs])
    grid = np.linspace(float(np.nanmin(v[ok])), vmax * 1.03, 100)
    fp = a + b * grid
    pg = surf.predict(grid, fp)
    sd = surf.residual_sd
    inside = grid <= float(np.nanmax(v[ok]))
    for ax, y, yg, ysd, ylabel in (
        (axes[0], p, pg, sd, "net power / (g sqrt(gL))"),
        (axes[1], p / v, pg / grid, sd / grid, "net CoT / g"),
    ):  # fmt: skip
        ax.scatter(
            v[ok], y[ok], s=9, color="0.75", label="people (subject x test)", zorder=1
        )
        for sel, ls in ((inside, "-"), (~inside, "--")):
            ax.plot(grid[sel], yg[sel], color="0.25", lw=2, ls=ls, zorder=2)
            ax.fill_between(grid[sel], (yg - ysd)[sel], (yg + ysd)[sel], color="0.85",
                            zorder=0, lw=0)  # fmt: skip
        ax.plot(
            [],
            [],
            color="0.25",
            lw=2,
            label="people surface at preferred cadence ± 1 SD (dashed: extrapolated)",
        )
        ax.set_ylabel(ylabel)
    axes[2].scatter(v[ok], f[ok], s=9, color="0.75", label="people")
    axes[2].plot(grid, fp, color="0.25", lw=2, label="people, preferred cadence")
    axes[2].set_ylabel("stride frequency x sqrt(L/g)")
    groups = list(rep["groups"])
    for k, gname in enumerate(groups):
        col = COLORS[k % len(COLORS)]
        rs = [r for r in runs if r["group"] == gname]
        if not rs:
            continue
        rv = np.array([r["v_hat"] for r in rs])
        for name, face in ((PRIMARY, col), ("bhargava2004", "none")):
            pp = np.array([r[name]["net_p_hat"] for r in rs])
            lab = f"{gname} ({'Umberger' if name == PRIMARY else 'Bhargava'})"
            axes[0].scatter(rv, pp, s=40, marker="o", facecolors=face, edgecolors=col,
                            linewidths=1.5, label=lab, zorder=3)  # fmt: skip
            axes[1].scatter(rv, pp / rv, s=40, marker="o", facecolors=face, edgecolors=col,
                            linewidths=1.5, zorder=3)  # fmt: skip
        axes[2].scatter(
            rv, [r["f_hat"] for r in rs], s=40, color=col, label=gname, zorder=3
        )
    for ax in axes:
        ax.set_xlabel("speed / sqrt(gL)")
        ax.grid(color="0.92", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=6.5, loc="upper left", frameon=False)
    axes[2].legend(fontsize=6.5, loc="upper left", frameon=False)
    axes[0].set_title("Net metabolic power", fontsize=10)
    axes[1].set_title("Net cost of transport", fontsize=10)
    axes[2].set_title("Stride frequency", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rollout", nargs="+", required=True, type=Path,
                   help="--save-rollout files or folders of *_cpu.npz")  # fmt: skip
    p.add_argument("--label", nargs="+", default=None, help="one name per rollout file")
    p.add_argument("--group-pattern", default=r"^(.+?)_s\d+",
                   help="regex; its first group of a label names the label's group")  # fmt: skip
    p.add_argument("--refs", type=Path, default=None,
                   help="reference-data root (default $MYOSUITE_BIOMECH_REFS)")  # fmt: skip
    p.add_argument("--skip-s", type=float, default=1.0,
                   help="drop model gait cycles starting earlier [s]")  # fmt: skip
    p.add_argument(
        "--min-cycles", type=int, default=2, help="gait cycles for a usable rollout"
    )
    p.add_argument(
        "--basal", type=float, default=1.2, help="basal rate for gross [W/kg]"
    )
    p.add_argument("--standing", type=float, default=1.4,
                   help="standing rate subtracted for net [W/kg]")  # fmt: skip
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--figure", type=Path, default=None)
    a = p.parse_args(argv)
    a.refs = a.refs or biomech_refs_root()
    a.files = collect(a.rollout)
    if a.label and len(a.label) != len(a.files):
        p.error("--label needs one name per rollout file")
    return a


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    table = bacek2024.read_free_walking(bacek2024.dataset_root(args.refs))
    pop = population(table)
    ceil = ceiling(pop)
    labels = args.label or [p.name.removesuffix("_cpu.npz").removesuffix(".npz")
                            for p in args.files]  # fmt: skip
    runs = {}
    for name, path in zip(labels, args.files):
        r = score_rollout(load_rollout(path), pop, args)
        r["group"] = group_of(name, args.group_pattern)
        r["file"] = str(path)
        runs[name] = r
    groups = {g: score_group([r for r in runs.values() if r["group"] == g], pop, ceil)
              for g in dict.fromkeys(r["group"] for r in runs.values())}  # fmt: skip
    rep = {
        "dataset": "Baček et al. 2024, free walking T1-T15 (bacek2024 reader)",
        "scaling": "dynamic similarity with each walker's leg length: v/sqrt(gL), "
                   "f sqrt(L/g), P/(g sqrt(gL)); CoT/g",
        "metabolic_models": list(ms.MODELS),
        "muscle_mass": SCORING_ENERGY.muscle_mass,
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                     if k not in ("rollout", "refs", "files", "label")},
        "checks": dataset_checks(table, pop), "ceiling": ceil,
        "human_conditions": condition_table(table, pop),
        "groups": groups, "runs": runs,
    }  # fmt: skip
    rep = _jsonable(rep)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1))
    args.out.with_suffix(".md").write_text(markdown(rep))
    if args.figure:
        figure(rep, pop, args.figure)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
