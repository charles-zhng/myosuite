# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Render recorded tracking rollouts of one trial side by side, with its measured signals.

Each ``--panel LABEL RECORDING [CLIP]`` is a rollout saved by
``scripts/eval_fullbody_v2_biomech.py --save-rollout`` (its ``*_cpu.npz``); CLIP
overrides the clip path stored in the recording (clips that moved since). Example::

    MUJOCO_GL=egl python -I scripts/render_tracking_video.py --out ab07_120.mp4 \
        --panel "Original body" native_s1_cpu.npz old_clip.npz \
        --panel "New default body" default_s2_cpu.npz

With two panels the video has one half per body, each with its own ``--metrics``
plots (shared axis limits per metric, r / RMSE against the measured trial in the
titles); ``--layout overlay`` draws all panels' curves together under the bodies.

Run it with ``python -I`` from a directory outside the reference data. Every body is
rebuilt from the configuration stored in its recording
(``score_joint_kinetics.model_for``) and refused if its joints, mass or muscle constants
differ from the recorded ones. All panels must track the same trial (clip metadata:
dataset, subject, trial). Measured signals: Camargo 2021 trials (belt or walkway force
plates, IK angles, ID ankle power, EMG; :func:`myosuite.integrations.camargo2021.read_trial_series`).
Other sources are drawn without measured curves. Writes the video and a ``.json``
sidecar with the alignment check and the per-signal agreement numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parent),
]

from myosuite.biomechanics import joint_kinetics as jk  # noqa: E402
from myosuite.biomechanics import measured_signals as ms  # noqa: E402
from myosuite.biomechanics.retarget import read_refit_meta  # noqa: E402
from myosuite.biomechanics.rollout_record import load_rollout  # noqa: E402
from myosuite.viz import tracking_video as tv  # noqa: E402

EMG_CHANNELS = (
    ("soleus", "soleus"),
    ("gastrocmed", "medial gastrocnemius"),
    ("tibialisanterior", "tibialis anterior"),
    ("semitendinosus", "semitendinosus"),
    ("bicepsfemoris", "biceps femoris"),
    ("vastuslateralis", "vastus lateralis"),
    ("rectusfemoris", "rectus femoris"),
    ("gluteusmedius", "gluteus medius"),
)
"""EMG channels drawn (Camargo names), right leg."""

METRICS: dict[str, ms.SignalSpec] = {
    s.key: s
    for s in (
        ms.SignalSpec("grf_vertical_r", "Right foot vertical force", "body weights"),
        ms.SignalSpec("grf_vertical_l", "Left foot vertical force", "body weights"),
        ms.SignalSpec("grf_forward_r", "Right foot fore-aft force", "body weights"),
        ms.SignalSpec("grf_forward_l", "Left foot fore-aft force", "body weights"),
        ms.SignalSpec("hip_flexion_r", "Right hip flexion", "deg"),
        ms.SignalSpec("knee_angle_r", "Right knee flexion", "deg"),
        ms.SignalSpec("ankle_angle_r", "Right ankle dorsiflexion", "deg"),
        ms.SignalSpec("ankle_power_r", "Right ankle power", "W/kg"),
        *(ms.SignalSpec(f"emg_{ch}", f"Right {title} activity", "activation")
          for ch, title in EMG_CHANNELS),
    )
}  # fmt: skip
"""Selectable signals (``--metrics``) with their plot titles and units."""

SPLIT_METRICS = ("grf_vertical_r", "grf_forward_r", "knee_angle_r", "ankle_power_r")
"""Default signals of the two-half layout."""

PLOT_RATE_HZ = 200.0
"""Rate the measured curves are drawn at."""

UNLOADED_BW = 0.05
"""Peak plate force in the window below which a foot's plate counts as not stepped on [BW]
(level-ground clips fall between the walkway plates)."""

GRF_PLOT_LOWPASS_HZ = 15.0
"""Low-pass of the measured plate forces before drawing (the belts' swing-phase spikes)."""

CLIP_MATCH_RAD = 0.01
"""Largest joint difference between a clip, read at the recording's ``ref_time``, and the
recorded reference before the clip counts as not the one the rollout tracked [rad]."""


def check_clip(r: dict[str, Any], clip: Path) -> None:
    """Raise unless *clip* is the motion the rollout tracked (joints after the root)."""
    with np.load(clip, allow_pickle=False) as z:
        q, f = np.asarray(z["qpos"]), float(z["frequency"])
    rq = np.asarray(r["ref_qpos"])
    if q.shape[1] != rq.shape[1]:
        raise ValueError(
            f"{clip}: clip has {q.shape[1]} qpos, the recording {rq.shape[1]}"
        )
    tc = np.arange(len(q)) / f
    at = np.stack(
        [np.interp(r["ref_time"], tc, q[:, j]) for j in range(7, q.shape[1])], 1
    )
    err = float(np.max(np.abs(at - rq[:, 7:])))
    if err > CLIP_MATCH_RAD:
        raise ValueError(
            f"{clip}: differs from the recorded reference by {err:.3g} rad"
        )


def load_panel(
    label: str, path: str, clip: str | None
) -> tuple[tv.Panel, dict[str, Any]]:
    """Panel of one recording and its clip's refit metadata."""
    from eval_fullbody_v2_biomech import EMG_MAP  # noqa: PLC0415
    from score_joint_kinetics import model_for  # noqa: PLC0415

    r = load_rollout(path)
    clip_p = Path(clip or str(r["clip"]))
    check_clip(r, clip_p)
    meta = read_refit_meta(clip_p) or {}
    if "header_time_frame0_s" not in meta:
        raise ValueError(
            f"{clip_p}: no header_time_frame0_s, cannot place it on its trial"
        )
    model, _ = model_for(r)
    speed = jk.walking_speed(r)
    panel = tv.Panel(
        label=f"{label} | model {speed:.2f} m/s",
        model=model,
        recording=r,
        trial_time=ms.trial_clock(meta["header_time_frame0_s"], r["ref_time"]),
        simulated=ms.simulated_signals(r, EMG_MAP),
    )
    return panel, {**meta, "clip_path": str(clip_p), "recording": str(path),
                   "env_model": str(r["env_model"]), "policy": str(r["policy"]),
                   "model_speed_m_s": speed}  # fmt: skip


def measured_signals(
    meta: dict[str, Any], window: tuple[float, float]
) -> tuple[dict[str, ms.Trace], str]:
    """Measured traces of the panels' trial on the plotting grid, and a note on the source."""
    if meta.get("dataset") != "camargo2021":
        return {}, f"no measured signals read for dataset {meta.get('dataset')!r}"
    from score_joint_kinetics import camargo_trial  # noqa: PLC0415

    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import camargo2021  # noqa: PLC0415

    root = camargo2021.dataset_root(biomech_refs_root())
    subject, trial, _ = camargo_trial(meta["clip_path"])
    raw = camargo2021.read_trial_series(
        root / subject / trial, camargo2021.subject_mass(root, subject)
    )
    pad = (window[0] - 0.5, window[1] + 0.5)
    out = {}
    for k, tr in raw.items():
        span = (tr.time >= pad[0] - 1.0) & (tr.time <= pad[1] + 1.0)
        cut = ms.Trace(tr.time[span], tr.value[span], tr.unit)
        lp = GRF_PLOT_LOWPASS_HZ if k.startswith("grf_") else None
        out[k] = ms.on_grid(cut, PLOT_RATE_HZ, pad, lp)
    unloaded = [
        k
        for k in out
        if k.startswith("grf_") and np.nanmax(np.abs(out[k].value)) < UNLOADED_BW
    ]
    for k in unloaded:
        del out[k]
    note = (
        f"; no per-foot plate loaded in the window ({', '.join(unloaded)} left out)"
        if unloaded
        else ""
    )
    return out, (
        f"camargo2021 {subject}/{trial}: plates 1000 Hz ({GRF_PLOT_LOWPASS_HZ:g} Hz low-pass), "
        f"IK/ID 200 Hz, EMG 1000 Hz (6 Hz envelope){note}"
    )


def alignment_check(panel: tv.Panel, measured: dict[str, ms.Trace]) -> dict[str, float]:
    """Lag between the clip's right hip flexion (recorded reference) and the measured IK."""
    r = panel.recording
    qn = [str(n) for n in r["qpos_names"]]
    clip_hip = np.degrees(np.asarray(r["ref_qpos"])[:, qn.index("hip_flexion_r")])
    ik = ms.resample(
        measured["hip_flexion_r"].time,
        measured["hip_flexion_r"].value,
        panel.trial_time,
    )
    lag, rr = ms.best_lag(ik, clip_hip, float(r["ctrl_dt"]), 0.2)
    return {
        "lag_s": lag,
        "r_at_lag": rr,
        "rms_deg_at_0": float(np.sqrt(np.nanmean((clip_hip - ik) ** 2))),
    }


def build_parser() -> argparse.ArgumentParser:
    """Command line of the script."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--panel", nargs="+", action="append", required=True,
                    metavar=("LABEL", "RECORDING"), help="LABEL RECORDING [CLIP]; 2 to 4 panels")  # fmt: skip
    ap.add_argument("--out", type=Path, required=True, help="output .mp4")
    ap.add_argument("--fps", type=float, default=50.0)
    ap.add_argument(
        "--speed", type=float, default=1.0, help="trial seconds per video second"
    )
    ap.add_argument("--no-frontal", action="store_true", help="sagittal view only")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--layout", choices=("auto", "split", "overlay"), default="auto",
                    help="split: one half per body with its own plots (2 panels); overlay: "
                         "all panels' curves under the bodies; auto: split for 2 panels")  # fmt: skip
    ap.add_argument("--metrics", nargs="+", choices=list(METRICS), default=None,
                    help=f"plotted signals (default: split {' '.join(SPLIT_METRICS)}; overlay all)")  # fmt: skip
    return ap


def chosen_layout(args: argparse.Namespace) -> str:
    """``"split"`` or ``"overlay"``; ``auto`` is split for exactly 2 panels."""
    if args.layout != "auto":
        return args.layout
    return "split" if len(args.panel) == 2 else "overlay"


def chosen_metrics(args: argparse.Namespace) -> list[str]:
    """Signal keys to plot: ``--metrics``, else the layout's default."""
    if args.metrics:
        return list(args.metrics)
    return list(SPLIT_METRICS if chosen_layout(args) == "split" else METRICS)


def metric_rows(measured: dict[str, ms.Trace], keys: list[str]) -> list[tv.TraceRow]:
    """Plot rows of *keys*, measured where present; EMG rows compare shapes only."""
    return [tv.TraceRow(METRICS[k], measured.get(k), shape_only=k.startswith("emg_"))
            for k in keys]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    """Render the video; return 0."""
    ap = build_parser()
    args = ap.parse_args(argv)
    if any(len(p) not in (2, 3) for p in args.panel):
        ap.error("--panel takes LABEL RECORDING [CLIP]")
    layout = chosen_layout(args)
    if layout == "split" and len(args.panel) != 2:
        ap.error("--layout split takes exactly 2 panels")
    loaded = [load_panel(p[0], p[1], p[2] if len(p) == 3 else None) for p in args.panel]
    panels, metas = [p for p, _ in loaded], [m for _, m in loaded]
    trial = {(m.get("dataset"), m.get("subject"), m.get("trial")) for m in metas}
    if len(trial) != 1:
        raise ValueError(
            f"the panels track different trials: {sorted(map(str, trial))}"
        )
    times = tv.video_times([p.trial_time for p in panels], args.fps, args.speed)
    window = (float(times[0]), float(times[-1]))
    measured, note = measured_signals(metas[0], window)
    rows = metric_rows(measured, chosen_metrics(args))
    m0 = metas[0]
    title = (f"{m0.get('subject')} {m0.get('trial')} ({m0.get('dataset')}), belt "
             f"{float(m0.get('belt_speed_mps', float('nan'))):.2f} m/s")  # fmt: skip
    agree: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.measured is None:
            continue
        agree[row.spec.key] = {}
        for p in panels:
            win = (p.trial_time >= window[0]) & (p.trial_time <= window[1])
            y = p.simulated.get(row.spec.key)
            if y is not None:
                agree[row.spec.key][p.label] = ms.agreement(
                    p.trial_time[win], y[win], row.measured, row.shape_only
                )
    if layout == "split":
        per_panel = [
            {k: v[p.label] for k, v in agree.items() if p.label in v} for p in panels
        ]
        info = tv.render_split_video(args.out, panels, rows, title, per_panel, fps=args.fps,
                                     speed=args.speed, frontal=not args.no_frontal,
                                     max_frames=args.max_frames)  # fmt: skip
    else:
        info = tv.render_tracking_video(args.out, panels, rows, title, fps=args.fps, speed=args.speed,
                                        frontal=not args.no_frontal, max_frames=args.max_frames)  # fmt: skip
    side = {
        **info, "title": title, "measured": note, "layout": layout,
        "metrics": [r.spec.key for r in rows],
        "alignment_hip_flexion": {p.label: alignment_check(p, measured) for p in panels} if measured else {},
        "agreement": agree,
        "panels_meta": [{k: m.get(k) for k in ("recording", "clip_path", "env_model", "policy",
                         "model_fingerprint", "header_time_frame0_s", "model_speed_m_s")} for m in metas],
    }  # fmt: skip
    args.out.with_suffix(".json").write_text(json.dumps(side, indent=1, default=float))
    print(
        json.dumps(
            {k: side[k] for k in ("frames", "window_s", "panels", "measured")},
            default=float,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
