# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Score the muscle activity of saved rollouts against the Gait120 population EMG.

Reads rollouts written by ``scripts/eval_fullbody_v2_biomech.py --save-rollout`` and the
Gait120 right-leg EMG (Boo et al. 2025; :mod:`myosuite.integrations.gait120`) and writes a
JSON report, a Markdown table and optionally a figure::

    python -I scripts/score_emg_gait120.py --rollout run_a_cpu.npz run_b_cpu.npz \
        --label a b --out emg_gait120.json --figure emg_gait120.png

Run it with ``python -I`` from a directory outside the reference data (the script puts
its own repository on ``sys.path``).

Method:

* Model side: per EMG channel, the activation (or ``--signal excitation``) of the mapped
  model muscles (:data:`CHANNEL_MAP`, averaged weighted by maximum isometric force),
  phase-normalised per right gait cycle of the rollout (cycles starting before
  ``--skip-s`` dropped) and averaged.
* Subjects: level-walking steps whose speed and stride time are within ``--speed-tol``
  and ``--stride-tol`` of the rollout's (widened by 50 % steps until ``--min-subjects``
  subjects have ``--min-steps`` steps); each subject's matched steps are averaged.
* Amplitude normalisation, the same for model and subjects: (1) ``peak``, every curve
  over its own cycle maximum (shape only; EMG amplitude depends on electrodes and MVC
  quality and is not activation); (2) ``mvc``, the EMG as the dataset's fraction of the
  per-subject normalisation value against the raw activation (assumes activation equals
  EMG over its maximal-contraction value).
* Measures per channel (:func:`myosuite.biomechanics.emg_cohort.score_curve`): Pearson r
  and the best circular cross-correlation lag (amplitude-free), burst onsets/offsets
  against the population mean (threshold ``--threshold`` of each curve's range), the
  Hicks et al. 2015 100 ms timing criterion, RMSE and the fraction of the cycle inside
  the population mean +/- 2 SD band. The between-subject ceiling scores every matched
  subject against the mean and band of the others with the same measures.

With ``--cohorts`` the same rollouts are also scored against the walking cohorts of
:mod:`myosuite.biomechanics.gait_cohort` (Van Criekinge 2023: seven muscles on both legs
including erector spinae; Schreiber 2019: eight right-leg muscles including gluteus
maximus and medius; pelvis and thorax ranges of motion and arm swing), from the derived
``gait/<cohort>/derived/subject_means.npz`` under the reference data (or
``--cohort-dir``). This rebuilds each rollout's body for the segment kinematics. These are
cohort references (speed band 1.15-1.35 m/s, ages 20-45), not the tracked person's data.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from myosuite.biomechanics import emg_cohort as ec  # noqa: E402
from myosuite.biomechanics import gait_cohort as gc  # noqa: E402
from myosuite.biomechanics.rollout_record import load_rollout  # noqa: E402
from myosuite.integrations import gait120  # noqa: E402

CHANNEL_MAP: dict[str, tuple[str, ...]] = {
    "VL": ("vaslat_r",),
    "RF": ("recfem_r", "rectfem_r"),
    "VM": ("vasmed_r",),
    "TA": ("tibant_r",),
    "BF": ("bflh_r",),
    "ST": ("semiten_r",),
    "GM": ("gasmed_r",),
    "GL": ("gaslat_r",),
    "SM": ("soleus_r",),
    "SL": ("soleus_r",),
    "PL": ("perlong_r",),
    "PB": ("perbrev_r",),
}
"""Gait120 channel -> model muscles (lines of action) averaged for it; absent names are
skipped. Surface BF electrodes record the long head; the model has one soleus, so both
soleus channels map to it."""

GROUP_MAP: dict[str, tuple[str, tuple[str, ...]]] = {
    "ST+SM": ("ST", ("semiten_r", "semimem_r")),
}
"""Extra muscle groups scored against a Gait120 channel, reported next to the channels and
left out of the overall means. A surface electrode at the SENIAM semitendinosus site lies
over both medial hamstrings, so ST+SM (weighted by maximum isometric force) is scored
against the ST channel as well as semitendinosus alone."""

RIGHT_LEG_DOFS = ("hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r",
                  "ankle_angle_r", "subtalar_angle_r", "mtp_angle_r")  # fmt: skip
"""DoFs whose crossing muscles count as right-leg muscles for the unmapped list."""

CHECK_ANGLES = ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")

PHASE_WINDOWS = {"early_stance": (0, 12), "terminal_swing": (87, 100)}
"""Gait-phase windows [% cycle, inclusive] whose mean activation and EMG are reported."""


# --------------------------------------------------------------------------- data


def load_population(root: Path, task: str) -> dict[str, Any]:
    """Gait120 steps of *task* with speed, stride time and three right-leg angles."""
    st = gait120.read_emg_steps(root, task)
    speed, ang = [], []
    for s, tr, sp in zip(st.subject, st.trial, st.step):
        v, _, a = gait120.step_kinematics(root, s, tr, sp, CHECK_ANGLES, task)
        speed.append(v)
        ang.append(a)
    try:
        demo = gait120.read_demographics(root)
    except (OSError, KeyError, ValueError) as err:
        demo = {"error": str(err)}
    return {
        "steps": st,
        "speed": np.array(speed),
        "angles": np.array(ang),
        "demo": demo,
    }


def dataset_checks(pop: dict[str, Any]) -> dict[str, Any]:
    """Convention checks on the data (cycle start, knee sign, EMG normalisation)."""
    st, ang = pop["steps"], np.nanmean(pop["angles"], 0)
    hip, knee, ankle = ang[:, 0], ang[:, 1], ang[:, 2]
    per_subj = {}
    for s in np.unique(st.subject):
        per_subj[s] = st.emg[st.subject == s].max(axis=(0, 1))
    mx = np.array(list(per_subj.values()))
    return {
        "n_steps": len(st.subject), "n_subjects": len(per_subj),
        "hip_flexion_deg_at_0pct": float(hip[0]), "hip_flexion_max_pct": int(np.argmax(hip)),
        "hip_flexion_min_pct": int(np.argmin(hip)),
        "knee_angle_deg_at_0pct": float(knee[0]),
        "knee_angle_extreme_deg": float(knee[np.argmax(np.abs(knee))]),
        "knee_angle_extreme_pct": int(np.argmax(np.abs(knee))),
        "ankle_angle_deg_at_0pct": float(ankle[0]),
        "emg_max_over_task_per_subject_channel": ec.summarize(mx.ravel().tolist()),
        "fraction_subject_channels_reaching_1": float((mx > 0.999).mean()),
        "channel_peak_pct_of_population_mean": {
            m: int(np.argmax(st.emg[:, :, i].mean(0))) for i, m in enumerate(st.muscles)
        },
        "speed_m_s": ec.summarize(pop["speed"].tolist()),
        "stride_s": ec.summarize(st.duration_s.tolist()),
    }  # fmt: skip


class NoCycleError(ValueError):
    """A rollout without a right gait cycle to score."""


def model_gait(
    r: dict[str, Any], skip_s: float, speed_hint: float | None
) -> dict[str, Any]:
    """Cycles, stride time and walking speed of a rollout."""
    cyc = np.asarray(r["gait_cycles_r"], dtype=float).reshape(-1, 2)
    cyc = cyc[cyc[:, 0] >= skip_s]
    if not len(cyc):
        raise NoCycleError(f"{r['clip']}: no right gait cycle after {skip_s} s")
    t, q = r["time"], r["qpos"]
    fwd = np.asarray(r["forward_axis"])[:2]
    speed = float((q[-1, :2] - q[0, :2]) @ fwd / (t[-1] - t[0]))
    source = "root displacement along the clip's forward axis"
    if speed < 0.3:
        m = re.search(r"speed(\d+)", str(r["clip"]))
        speed = speed_hint or (int(m.group(1)) / 100 if m else float("nan"))
        source = "treadmill clip: belt speed from --model-speed or the clip name"
    return {"cycles": cyc, "stride_s": float(np.diff(cyc, axis=1).mean()),
            "n_cycles": len(cyc), "speed_m_s": speed, "speed_source": source}  # fmt: skip


def model_curves(
    r: dict[str, Any],
    cycles: np.ndarray,
    signal: str,
    mapping: dict[str, tuple[str, ...]] | None = None,
) -> tuple[dict, dict, list]:
    """Per-channel cycle-mean model curve, the muscles used, and the unmapped leg muscles.

    Args:
        r: Rollout.
        cycles: ``(K, 2)`` right gait cycles [s].
        signal: ``activation`` or ``excitation``.
        mapping: Name -> model muscles (default :data:`CHANNEL_MAP`).

    Returns:
        Curves, muscles used per name and right-leg muscles absent from *mapping*.
    """
    names = [str(n) for n in r["muscle_names"]]
    x = r[signal]
    fmax = r["max_isometric_force"]
    curves, used = {}, {}
    for ch, muscles in (CHANNEL_MAP if mapping is None else mapping).items():
        idx = [names.index(m) for m in muscles if m in names]
        if not idx:
            continue
        w = fmax[idx] / fmax[idx].sum()
        curves[ch] = ec.cycle_curves(x[:, idx] @ w, r["time"], cycles)[:, :, 0].mean(0)
        used[ch] = [names[i] for i in idx]
    dofs = [str(n) for n in r["dof_names"]]
    leg = {dofs.index(d) for d in RIGHT_LEG_DOFS if d in dofs}
    mapped = {m for v in used.values() for m in v}
    crossing = sorted({names[i] for i, j in r["moment_arm_index"] if j in leg})
    return curves, used, [m for m in crossing if m not in mapped]


def match_steps(
    pop: dict[str, Any], speed: float, stride: float, args: argparse.Namespace
):
    """Indices of matched steps, the subjects kept and the tolerances used."""
    st = pop["steps"]
    vt, tt = args.speed_tol, args.stride_tol
    for _ in range(8):
        ok = (np.abs(pop["speed"] - speed) <= vt) & (
            np.abs(st.duration_s - stride) <= tt
        )
        subj, counts = np.unique(st.subject[ok], return_counts=True)
        keep = subj[counts >= args.min_steps]
        if len(keep) >= args.min_subjects:
            break
        vt, tt = vt * 1.5, tt * 1.5
    sel = ok & np.isin(st.subject, keep)
    return sel, keep, {"speed_tol_m_s": vt, "stride_tol_s": tt}


def subject_curves(
    pop: dict[str, Any], sel: np.ndarray, keep: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(S, 101, 12)`` subject-mean EMG over the selected steps and ``(S,)`` stride times."""
    st = pop["steps"]
    cur = np.stack([st.emg[sel & (st.subject == s)].mean(0) for s in keep])
    dur = np.array([st.duration_s[sel & (st.subject == s)].mean() for s in keep])
    return cur, dur


# --------------------------------------------------------------------------- scoring


def _strip(d: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v for k, v in d.items() if k not in ("bursts", "ref_bursts", "burst_timing")
    }


def score_channel(
    curve: np.ndarray, raw: np.ndarray, cycle_s: float, args: argparse.Namespace
) -> dict[str, Any]:
    """Measures of one ``(101,)`` model curve against ``(S, 101)`` subject curves.

    Args:
        curve: Model activation over the cycle.
        raw: Matched subjects' EMG of one channel (dataset normalisation).
        cycle_s: Mean subject stride time [s].
        args: Scoring options (``threshold``).

    Returns:
        Shape and MVC-scale scores, between-subject ceiling, window means and curves.
    """
    peak = ec.peak_normalize(raw)
    bp, bm = ec.band(peak), ec.band(raw)
    sp = ec.score_curve(ec.peak_normalize(curve), bp, cycle_s, args.threshold)
    sm = ec.score_curve(curve, bm, cycle_s, args.threshold)
    loo = ec.leave_one_out(peak, cycle_s, threshold=args.threshold)
    loo_m = ec.leave_one_out(raw, cycle_s, threshold=args.threshold)
    ceil = {k: ec.summarize([s[k] for s in loo])
            for k in ("r", "r_at_lag", "rmse", "in_band", "max_onset_offset_ms")}  # fmt: skip
    ceil["abs_lag_ms"] = ec.summarize([abs(s["lag_ms"]) for s in loo])
    ceil["frac_lag_within_tol"] = float(np.mean([s["lag_within_tol"] for s in loo]))
    ceil["frac_timing_within_tol"] = float(
        np.mean([s["timing_within_tol"] for s in loo])
    )
    ceil["in_band_mvc"] = ec.summarize([s["in_band"] for s in loo_m])
    windows = {
        w: {"model": float(curve[lo : hi + 1].mean()),
            "population": ec.summarize(raw[:, lo : hi + 1].mean(1).tolist())}
        for w, (lo, hi) in PHASE_WINDOWS.items()
    }  # fmt: skip
    return {
        "peak": sp, "mvc": _strip(sm),
        "model_mean_activation": float(curve[:-1].mean()),
        "model_peak_activation": float(curve.max()),
        "population_mean_emg": ec.summarize(raw[:, :-1].mean(1).tolist()),
        "population_peak_emg": ec.summarize(raw.max(1).tolist()),
        "windows": windows,
        "ceiling": ceil,
        "model_r_percentile": float(np.mean([s["r"] < sp["r"] for s in loo]) * 100),
        "model_in_band_percentile": float(
            np.mean([s["in_band"] < sp["in_band"] for s in loo]) * 100),
        "curves": {"model_peak": ec.peak_normalize(curve).tolist(),
                   "model": curve.tolist(), "pop_mean_peak": bp.mean.tolist(),
                   "pop_lo_peak": bp.lo.tolist(), "pop_hi_peak": bp.hi.tolist()},
    }  # fmt: skip


def score_rollout(
    r: dict[str, Any], pop: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    """Every measure of one rollout and its matched-population ceiling."""
    gait = model_gait(r, args.skip_s, args.model_speed)
    curves, used, unmapped = model_curves(r, gait["cycles"], args.signal)
    sel, keep, tol = match_steps(pop, gait["speed_m_s"], gait["stride_s"], args)
    subj, dur = subject_curves(pop, sel, keep)
    st = pop["steps"]
    cycle_s = float(dur.mean())
    out: dict[str, Any] = {
        "clip": str(r["clip"]), "env_model": str(r["env_model"]), "backend": str(r["backend"]),
        "policy": str(r["policy"]), "signal": args.signal,
        "model": {k: v for k, v in gait.items() if k != "cycles"},
        "leg_length_m": float(r["leg_length_m"]), "body_mass_kg": float(r["body_mass_kg"]),
        "matched": {"n_subjects": len(keep), "n_steps": int(sel.sum()), **tol,
                    "speed_m_s": float(pop["speed"][sel].mean()),
                    "stride_s": float(st.duration_s[sel].mean()),
                    "cadence_steps_min": float(120.0 / st.duration_s[sel].mean())},
        "model_cadence_steps_min": 120.0 / gait["stride_s"],
        "mapping": used, "unmapped_right_leg_muscles": unmapped, "channels": {},
    }  # fmt: skip
    for ch, curve in curves.items():
        out["channels"][ch] = score_channel(
            curve, subj[:, :, st.muscles.index(ch)], cycle_s, args
        )
        out["channels"][ch]["muscle"] = gait120.MUSCLES[ch]
    groups, gused, _ = model_curves(
        r, gait["cycles"], args.signal, {g: m for g, (_, m) in GROUP_MAP.items()}
    )
    out["groups"] = {}
    for g, curve in groups.items():
        ch = GROUP_MAP[g][0]
        out["groups"][g] = score_channel(
            curve, subj[:, :, st.muscles.index(ch)], cycle_s, args
        )
        out["groups"][g].update(channel=ch, muscles=gused[g])
    chans = [c for c in out["channels"] if c != "SL"]
    ov = {}
    for key in ("r", "r_at_lag", "in_band"):
        ov[key] = float(np.nanmean([out["channels"][c]["peak"][key] for c in chans]))
        ov[f"ceiling_{key}"] = float(
            np.nanmean([out["channels"][c]["ceiling"][key]["median"] for c in chans])
        )
    ov["abs_lag_ms"] = float(
        np.nanmean([abs(out["channels"][c]["peak"]["lag_ms"]) for c in chans])
    )
    ov["ceiling_abs_lag_ms"] = float(
        np.nanmean(
            [out["channels"][c]["ceiling"]["abs_lag_ms"]["median"] for c in chans]
        )
    )
    ov["n_lag_within_tol"] = int(
        sum(out["channels"][c]["peak"]["lag_within_tol"] for c in chans)
    )
    ov["n_timing_within_tol"] = int(
        sum(out["channels"][c]["peak"]["timing_within_tol"] for c in chans)
    )
    ov["in_band_mvc"] = float(
        np.nanmean([out["channels"][c]["mvc"]["in_band"] for c in chans])
    )
    ov["ceiling_in_band_mvc"] = float(
        np.nanmean(
            [out["channels"][c]["ceiling"]["in_band_mvc"]["median"] for c in chans]
        )
    )
    ov["channels"] = chans
    ov["note"] = "means over channels; SL omitted (same model muscle as SM)"
    out["overall"] = ov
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


def markdown(rep: dict[str, Any]) -> str:
    """Overall and per-channel tables."""

    def f(x, s=".2f"):
        return (
            "n/a"
            if x is None or (isinstance(x, float) and not math.isfinite(x))
            else format(x, s)
        )  # noqa: E731

    lines = ["# EMG against Gait120 level walking", "",
             "| run | matched subj. | speed model/subj. (m/s) | stride model/subj. (s) | mean r | ceiling r | "
             "mean in-band | ceiling in-band | mean abs lag (ms) | ceiling abs lag (ms) | "
             "lag <= 100 ms | on/offset <= 100 ms |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, r in rep["runs"].items():
        o, m = r["overall"], r["matched"]
        lines.append(
            f"| {name} | {m['n_subjects']} | {f(r['model']['speed_m_s'])}/{f(m['speed_m_s'])} | "
            f"{f(r['model']['stride_s'])}/{f(m['stride_s'])} | {f(o['r'])} | {f(o['ceiling_r'])} | "
            f"{f(o['in_band'])} | {f(o['ceiling_in_band'])} | {f(o['abs_lag_ms'], '.0f')} | "
            f"{f(o['ceiling_abs_lag_ms'], '.0f')} | {o['n_lag_within_tol']}/{len(o['channels'])} | "
            f"{o['n_timing_within_tol']}/{len(o['channels'])} |"
        )
    for name, r in rep["runs"].items():
        lines += ["", f"## {name}", "",
                  "| channel | r | ceiling r (p05-p95) | lag ms | ceiling abs lag ms | in-band | "
                  "ceiling in-band | max on/off diff ms | in-band (MVC scale) | model mean act. | "
                  "pop. mean EMG |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for ch, c in r["channels"].items():
            p, ce = c["peak"], c["ceiling"]
            lines.append(
                f"| {ch} | {f(p['r'])} | {f(ce['r']['median'])} ({f(ce['r']['p05'])}-{f(ce['r']['p95'])}) | "
                f"{f(p['lag_ms'], '.0f')} | {f(ce['abs_lag_ms']['median'], '.0f')} | {f(p['in_band'])} | "
                f"{f(ce['in_band']['median'])} | {f(p['max_onset_offset_ms'], '.0f')} | "
                f"{f(c['mvc']['in_band'])} | {f(c['model_mean_activation'], '.3f')} | "
                f"{f(c['population_mean_emg']['median'], '.3f')} |"
            )
        rows = [(ch, c) for ch, c in r["channels"].items() if ch in ("ST", "BF")]
        rows += [
            (f"{g} (vs {c['channel']})", c) for g, c in r.get("groups", {}).items()
        ]
        if rows:
            lines += ["", "| channel or group | model early stance | pop. early stance median (p05-p95) | "
                      "model terminal swing | pop. terminal swing median (p05-p95) | r |",
                      "|---|---|---|---|---|---|"]  # fmt: skip
            for name, c in rows:
                es, ts = c["windows"]["early_stance"], c["windows"]["terminal_swing"]
                lines.append(
                    f"| {name} | {f(es['model'], '.3f')} | {f(es['population']['median'], '.3f')} "
                    f"({f(es['population']['p05'], '.3f')}-{f(es['population']['p95'], '.3f')}) | "
                    f"{f(ts['model'], '.3f')} | {f(ts['population']['median'], '.3f')} "
                    f"({f(ts['population']['p05'], '.3f')}-{f(ts['population']['p95'], '.3f')}) | "
                    f"{f(c['peak']['r'])} |"
                )
        lines += [
            "",
            "Unmapped right-leg muscles: " + ", ".join(r["unmapped_right_leg_muscles"]),
        ]
    lines += cohort_markdown(rep.get("cohort_runs", {}))
    if rep.get("skipped"):
        lines += [
            "",
            "Not scored: " + "; ".join(f"{k} ({v})" for k, v in rep["skipped"].items()),
        ]
    return "\n".join(lines) + "\n"


def cohort_markdown(runs: dict[str, Any]) -> list[str]:
    """Per-run tables of the cohort scores (all subjects of the band, both sexes)."""

    def f(x: Any, s: str = ".2f") -> str:
        return "n/a" if x is None else format(x, s)

    lines: list[str] = []
    for name, r in runs.items():
        lines += ["", f"## {name}: walking cohorts (cohort references, not the tracked person)", "",
                  "| cohort | side | channel | subjects | r | ceiling r | lag ms | ceiling abs lag ms | "
                  "max on/off ms | ceiling max on/off ms |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for key, e in r["emg"].items():
            coh, side, ch, sex = key.split("/")
            if sex != "all":
                continue
            c = e["ceiling"]
            lines.append(
                f"| {coh} | {side} | {ch} | {e['n_subjects']} | {f(e['r'])} | {f(c['r']['median'])} | "
                f"{f(e['lag_ms'], '.0f')} | {f(c['abs_lag_ms']['median'], '.0f')} | "
                f"{f(e['max_onset_offset_ms'], '.0f')} | {f(c['max_onset_offset_ms']['median'], '.0f')} |"
            )
        lines += ["", "| cohort | side | range of motion [deg] | model | cohort mean +/- SD (n) | z |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        for key, v in r["rom"].items():
            coh, side, q, sex = key.split("/")
            if sex == "all":
                lines.append(f"| {coh} | {side} | {q} | {f(v['model'], '.1f')} | {f(v['mean'], '.1f')} +/- "
                             f"{f(v['sd'], '.1f')} ({v['n']}) | {f(v['z'], '.1f')} |")  # fmt: skip
    return lines


def figure(rep: dict[str, Any], path: Path) -> None:
    """Peak-normalised population band and model curves per channel."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    runs = rep["runs"]
    chans = list(next(iter(runs.values()))["channels"])
    fig, axes = plt.subplots(3, 4, figsize=(13, 8), sharex=True, sharey=True)
    x = np.arange(101)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, ch in zip(axes.ravel(), chans):
        c0 = next(iter(runs.values()))["channels"][ch]["curves"]
        ax.fill_between(
            x,
            c0["pop_lo_peak"],
            c0["pop_hi_peak"],
            color="0.85",
            label="Gait120 mean ± 2 SD",
        )
        ax.plot(x, c0["pop_mean_peak"], color="0.3", lw=1.5, label="Gait120 mean")
        for k, (name, r) in enumerate(runs.items()):
            ax.plot(
                x,
                r["channels"][ch]["curves"]["model_peak"],
                color=colors[k % len(colors)],
                lw=1.2,
                label=name,
            )
        ax.set_title(f"{ch} ({gait120.MUSCLES[ch]})", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("% gait cycle (0 = right heel strike)")
    for ax in axes[:, 0]:
        ax.set_ylabel("peak-normalised")
    axes.ravel()[0].legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--rollout", nargs="+", required=True, type=Path, help="--save-rollout files"
    )
    p.add_argument("--label", nargs="+", default=None, help="one name per rollout")
    p.add_argument(
        "--refs",
        type=Path,
        default=None,
        help="reference-data root (default $MYOSUITE_BIOMECH_REFS)",
    )
    p.add_argument("--task", default="LevelWalking")
    p.add_argument(
        "--signal", default="activation", choices=("activation", "excitation")
    )
    p.add_argument("--speed-tol", type=float, default=0.15, help="m/s")
    p.add_argument("--stride-tol", type=float, default=0.10, help="s")
    p.add_argument("--min-steps", type=int, default=2, help="matched steps per subject")
    p.add_argument("--min-subjects", type=int, default=20)
    p.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="burst threshold, fraction of range",
    )
    p.add_argument(
        "--skip-s",
        type=float,
        default=1.0,
        help="drop model cycles starting earlier [s]",
    )
    p.add_argument(
        "--model-speed", type=float, default=None, help="m/s, for treadmill clips"
    )
    p.add_argument(
        "--cohorts", nargs="*", default=[], choices=tuple(gc.EMG_MAP),
        help="also score against these walking cohorts (gait_cohort)",
    )  # fmt: skip
    p.add_argument(
        "--cohort-dir", type=Path, default=None,
        help="folder holding <cohort>/subject_means.npz (default <refs>/gait/<cohort>/derived)",
    )  # fmt: skip
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--figure", type=Path, default=None)
    a = p.parse_args(argv)
    a.refs = a.refs or biomech_refs_root()
    if a.label and len(a.label) != len(a.rollout):
        p.error("--label needs one name per --rollout")
    return a


def cohort_path(args: argparse.Namespace, cohort: str) -> Path:
    """``subject_means.npz`` of *cohort* (``--cohort-dir`` or the reference data)."""
    if args.cohort_dir is not None:
        return args.cohort_dir / cohort / "subject_means.npz"
    return args.refs / "gait" / cohort / "derived" / "subject_means.npz"


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    pop = load_population(gait120.dataset_root(args.refs), args.task)
    labels = args.label or [p.stem for p in args.rollout]
    rep = {"dataset": "Gait120 (Boo et al. 2025), " + args.task,
           "checks": dataset_checks(pop),
           "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                        if k not in ("rollout", "refs")},
           "channel_map": CHANNEL_MAP, "runs": {}, "skipped": {}}  # fmt: skip
    cohorts = {c: gc.load_cohort(c, cohort_path(args, c)) for c in args.cohorts}
    if cohorts:
        rep["cohort_runs"] = {}
    for name, path in zip(labels, args.rollout):
        r = load_rollout(path)
        try:
            rep["runs"][name] = score_rollout(r, pop, args)
        except NoCycleError as e:
            rep["skipped"][name] = str(e)
            print(f"skipped {name}: {e}", flush=True)
            continue
        if cohorts:
            import score_joint_kinetics as sjk  # noqa: PLC0415

            model, _ = sjk.model_for(r)
            rep["cohort_runs"][name] = gc.score_rollout(
                r, cohorts, model, skip_s=args.skip_s
            )
    rep = _jsonable(rep)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1))
    args.out.with_suffix(".md").write_text(markdown(rep))
    if args.figure and rep["runs"]:
        figure(rep, args.figure)
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
