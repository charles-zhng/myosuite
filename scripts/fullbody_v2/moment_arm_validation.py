#!/usr/bin/env python
"""Leg-muscle moment arms of ``myofullbody_v2`` bodies against measured curves.

Compares every mappable dataset of the Chen and Franklin (2025) compilation
(:mod:`myosuite.biomechanics.moment_arm_refs`) with the original body
(``all_passes_off``), the default v2 body, any extra configs given with
``--extra name=field:value,...`` and Rajagopal 2016 (OpenSim tables). Writes
``moment_arms.json`` (per pair and per dataset), ``summary.md`` and, with
``--figures``, one PNG per muscle-DoF pair, to ``--out``. Reads the data under
``$MYOSUITE_BIOMECH_REFS``; run it with ``python -I`` from outside that folder::

    python -I scripts/fullbody_v2/moment_arm_validation.py --out <dir> --figures \
        --extra fix=fix_leg_moment_arms:1
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from myosuite.biomechanics import moment_arm_refs as mar
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root

COLORS = {"native": "#f47230", "v2": "#257de0", "opensim": "#00b894"}
EXTRA_COLORS = ("#008a17", "#f2a600", "#ee7fac")
OUTSIDE_MM = 3.0
"""A model curve is called outside the measured spread when it leaves it by more than this."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--refs", type=Path, default=None, help="default: $MYOSUITE_BIOMECH_REFS"
    )
    p.add_argument("--figures", action="store_true")
    p.add_argument(
        "--extra",
        action="append",
        default=[],
        help="name=field:value[,field:value] config on top of the v2 defaults",
    )
    return p.parse_args(argv)


def _value(text: str) -> Any:
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def bodies(extra: list[str]) -> dict[str, FullbodyV2SpecConfig]:
    """The configs compared: ``native``, ``v2`` and each ``--extra``."""
    out = {
        "native": FullbodyV2SpecConfig.all_passes_off(),
        "v2": FullbodyV2SpecConfig(),
    }
    for spec in extra:
        name, fields = spec.split("=", 1)
        kw = {}
        for item in fields.split(","):
            k, v = item.split(":", 1)
            kw[k] = _value(v)
            if isinstance(kw[k], int) and isinstance(
                getattr(FullbodyV2SpecConfig(), k), bool
            ):
                kw[k] = bool(kw[k])
        out[name] = dataclasses.replace(FullbodyV2SpecConfig(), **kw)
    return out


def classify(
    model: dict[str, Any], osim: dict[str, Any] | None, grid: list[float]
) -> str:
    """``inside``, ``inherited`` (OpenSim leaves the spread the same way), ``model-specific``
    or ``no OpenSim value`` (the OpenSim table does not reach the angle where the model is out)."""
    m = model["max_outside_mm"]
    if abs(m) <= OUTSIDE_MM:
        return "inside"
    if osim is not None:
        k = grid.index(model["max_outside_at_deg"])
        if osim["curve_mm"][k] is None:
            return "no OpenSim value"
    if (
        osim is not None
        and abs(osim["max_outside_mm"]) > OUTSIDE_MM
        and np.sign(osim["max_outside_mm"]) == np.sign(m)
    ):
        return "inherited"
    return "model-specific"


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Compare every mappable pair; return the results."""
    refs = args.refs or biomech_refs_root()
    curves = mar.load_measured_curves(refs / mar.CHEN2025_CSV)
    osim = mar.OpenSimMomentArms(refs / "opensim_models" / "derived" / "rajagopal2016")
    cfgs = bodies(args.extra)
    probes = {
        n: mar.MomentArmProbe(build_fullbody_v2_spec(c).compile())
        for n, c in cfgs.items()
    }
    ref_probe = probes["v2"]

    unmapped = []
    groups: dict[tuple[str, str, str], list[mar.MeasuredCurve]] = defaultdict(list)
    for c in curves:
        why = mar.mapping_status(c)
        if why is None:
            groups[mar.pair_key(c)].append(c)
        else:
            unmapped.append(
                {
                    "dataset": c.dataset,
                    "curve": c.curve,
                    "muscle": c.muscle,
                    "dof": c.primary_dof,
                    "reference": c.reference,
                    "reason": why,
                }
            )

    pairs = []
    for key, cs in sorted(groups.items()):
        muscle, dof, swept = key
        match = mar.MUSCLE_MAP[muscle]
        sweep_dof = dof if swept == "primary" else cs[0].secondary_dof
        kept, dropped = [], 0
        for c in cs:
            trimmed, n = mar.trim_to_range(ref_probe, c)
            dropped += n
            if trimmed is not None:
                kept.append(trimmed)
        if not kept:
            unmapped.append(
                {
                    "pair": list(key),
                    "reason": "every point outside the model joint range",
                }
            )
            continue
        env = mar.envelope(kept)
        held_dof, held = mar.held_angle(kept)
        entry: dict[str, Any] = {
            "muscle": muscle,
            "dof": dof,
            "dof_label": mar.DOF_MAP[dof].label,
            "swept_dof": sweep_dof,
            "held_dof": held_dof,
            "held_deg": None if not np.isfinite(held) else held,
            "kind": match.kind,
            "model_muscles": list(match.muscles),
            "note": match.note,
            "n_datasets": len({c.dataset for c in kept}),
            "n_curves": len(kept),
            "points_outside_joint_range": dropped,
            "datasets": [c.label for c in kept],
            "cadaver_fraction": float(np.mean([c.cadaver for c in kept])),
            "grid_deg": env.grid_deg.tolist(),
            "env_lo": env.lo.tolist(),
            "env_hi": env.hi.tolist(),
            "env_median": env.median.tolist(),
            "env_count": env.count.tolist(),
            "bodies": {},
        }
        for name, probe in probes.items():
            mean, per = mar.model_on_grid(probe, match, kept, env.grid_deg)
            res = mar.compare(env, mean)
            res["curve_mm"] = mean.tolist()
            res["per_muscle_mm"] = {
                m: per[:, i].tolist() for i, m in enumerate(match.muscles)
            }
            res["per_dataset"] = []
            for c in kept:
                val, _ = probe.matched(match, c.primary_dof, c)
                d = val - c.value_mm
                res["per_dataset"].append(
                    {
                        "label": c.label,
                        "rms_mm": float(np.sqrt(np.mean(d**2))),
                        "mean_mm": float(np.mean(d)),
                        "cadaver": c.cadaver,
                    }
                )
            entry["bodies"][name] = res
        if swept == "primary":
            o = osim.moment_arms(
                match.muscles,
                dof,
                env.grid_deg,
                held_dof,
                np.full(env.grid_deg.shape, held),
            )
        else:
            o = osim.moment_arms(
                match.muscles,
                dof,
                np.full(env.grid_deg.shape, held),
                sweep_dof,
                env.grid_deg,
            )
        fin = np.isfinite(o)
        if fin.sum() >= 2:
            ores = mar.compare(mar.subset(env, fin), o[fin])
            ores["curve_mm"] = [float(x) if np.isfinite(x) else None for x in o]
            ores["grid_fraction"] = float(fin.mean())
            entry["opensim"] = ores
        else:
            entry["opensim"] = None
        for name in probes:
            entry["bodies"][name]["class"] = classify(
                entry["bodies"][name], entry["opensim"], entry["grid_deg"]
            )
        pairs.append(entry)
    return {
        "pairs": pairs,
        "unmapped": unmapped,
        "bodies": {n: dataclasses.asdict(c) for n, c in cfgs.items()},
        "outside_threshold_mm": OUTSIDE_MM,
    }


def _fmt(x: Any, nd: int = 1) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def summary(res: dict[str, Any]) -> str:
    """Markdown tables of the comparison."""
    names = list(res["bodies"])
    lines = ["# Moment arms vs Chen & Franklin 2025", ""]
    head = (
        "| muscle | DoF | swept | held | kind | n | measured range mm | "
        + " | ".join(f"{n} max out mm (at deg) / rms / sign / class" for n in names)
        + " | OpenSim max out / rms |"
    )
    lines += [head, "|" + "---|" * (8 + len(names))]
    order = sorted(
        res["pairs"], key=lambda p: -abs(p["bodies"]["v2"]["max_outside_mm"])
    )
    for p in order:
        cells = [
            p["muscle"],
            p["dof_label"],
            p["swept_dof"].split("(")[0].strip(),
            f"{p['held_dof'].split('(')[0].strip()} {_fmt(p['held_deg'], 0)}"
            if p["held_dof"]
            else "-",
            p["kind"],
            f"{p['n_datasets']}/{p['n_curves']}",
            f"{min(p['env_lo']):.0f}..{max(p['env_hi']):.0f}",
        ]
        for n in names:
            b = p["bodies"][n]
            cells.append(
                f"{b['max_outside_mm']:+.1f} ({b['max_outside_at_deg']:.0f}) / "
                f"{b['rms_vs_median_mm']:.1f} / {_fmt(b['sign_agreement'], 2)} / {b['class']}"
            )
        o = p["opensim"]
        cells.append(
            "-"
            if o is None
            else f"{o['max_outside_mm']:+.1f} / {o['rms_vs_median_mm']:.1f}"
        )
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Not compared", "", "| item | reason |", "|---|---|"]
    seen = set()
    for u in res["unmapped"]:
        item = (
            f"{u.get('muscle', '')} / {u.get('dof', '')}"
            if "muscle" in u
            else str(u["pair"])
        )
        k = (item, u["reason"])
        if k in seen:
            continue
        seen.add(k)
        n = sum(
            1
            for v in res["unmapped"]
            if v.get("muscle") == u.get("muscle") and v.get("dof") == u.get("dof")
        )
        lines.append(f"| {item} ({n} curves) | {u['reason']} |")
    return "\n".join(lines) + "\n"


def figures(res: dict[str, Any], out: Path) -> None:
    """One PNG per pair: measured envelope and median, the bodies and OpenSim."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out.mkdir(parents=True, exist_ok=True)
    extra = [n for n in res["bodies"] if n not in COLORS]
    colors = {**COLORS, **dict(zip(extra, EXTRA_COLORS, strict=False))}
    for p in res["pairs"]:
        g = np.array(p["grid_deg"])
        fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=130)
        ax.fill_between(
            g, p["env_lo"], p["env_hi"], color="#d9d9d9", lw=0, label="measured spread"
        )
        ax.plot(g, p["env_median"], color="#6b6b6b", lw=1.5, label="measured median")
        for n, b in p["bodies"].items():
            ax.plot(
                g,
                b["curve_mm"],
                color=colors[n],
                lw=2,
                ls="--" if n == "native" else "-",
                label=n,
            )
        if p["opensim"] is not None:
            ax.plot(
                g,
                np.array(p["opensim"]["curve_mm"], dtype=float),
                color=colors["opensim"],
                lw=2,
                ls=":",
                label="Rajagopal 2016",
            )
        ax.axhline(0, color="#9c9c9c", lw=0.6)
        held = (
            f", {p['held_dof'].split('(')[0].strip()} {p['held_deg']:.0f} deg"
            if p["held_dof"] and p["held_deg"] is not None
            else ""
        )
        ax.set_title(
            f"{p['muscle']}: {p['dof_label']} moment arm{held}\n"
            f"{p['n_datasets']} datasets, {p['n_curves']} curves ({p['kind']})",
            fontsize=8.5,
        )
        ax.set_xlabel(f"{p['swept_dof']} [deg]", fontsize=8)
        ax.set_ylabel("moment arm [mm]", fontsize=8)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=6.5, frameon=False, loc="best")
        fig.tight_layout()
        stem = f"{p['muscle']}_{p['dof_label']}_{p['swept_dof'].split('(')[0]}".replace(
            " ", "_"
        ).replace("/", "")
        fig.savefig(out / f"{stem}.png")
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Run the comparison and write the outputs."""
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    res = run(args)
    (args.out / "moment_arms.json").write_text(json.dumps(res, indent=1, default=float))
    (args.out / "summary.md").write_text(summary(res))
    if args.figures:
        figures(res, args.out / "figures")
    print(summary(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
