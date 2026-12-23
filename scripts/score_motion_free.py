# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Score walking rollouts without a reference clip against measured cohorts, pass or fail.

Reads rollouts in the layout of ``scripts/eval_fullbody_v2_biomech.py --save-rollout``
(``ref_*`` fields may be absent) and writes a JSON report and a Markdown table::

    python -I scripts/score_motion_free.py --rollout seed0_ep*.npz --out score.json

Run it with ``python -I`` from a directory outside the reference data. The rollouts of one
call are the episodes of one policy: a measure is taken per episode and averaged.

The measures and rules are fixed here and do not depend on the policy:

* Conditions: at least 90 % of the episodes last ``--episode-s`` and the mean speed lies in
  :data:`SPEED_RANGE`. Without them no realism verdict is given.
* Scalar rule: within the cohort mean +- 2 SD between subjects.
* Curve rule: Pearson r (zero lag) and RMSE against the cohort mean both no worse than the
  worst 5 % of the subjects, each scored against the mean of the others. EMG curves are
  divided by their own peak first (shape and timing only).
* A measure with several data sets passes if it passes against each of them. It is
  ``gating`` if it has at least two and their mean curves or bands agree (each data set's
  mean passes the rule of the other), else ``informational``.

Joint-limit torque, the share of time on each joint limit, spine flexion, swing-foot
contacts and left-right differences are reported only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import score_joint_kinetics as sjk  # noqa: E402

from myosuite.biomechanics import clip_consistency as cc  # noqa: E402
from myosuite.biomechanics import emg_cohort as ec  # noqa: E402
from myosuite.biomechanics import gait_cohort as gc  # noqa: E402
from myosuite.biomechanics import joint_kinetics as jk  # noqa: E402
from myosuite.biomechanics import metabolic_speed as ms  # noqa: E402
from myosuite.biomechanics.rollout_record import load_rollout  # noqa: E402

SPEED = 1.25
SPEED_RANGE = (1.10, 1.40)
"""Command +- the flat band of the task's velocity reward [m/s]."""
MIN_COMPLETE = 0.9
CYCLE_S = (0.3, 2.0)
"""Accepted gait-cycle durations [s]. The other scoring scripts start at 0.6 s, which
recorded walks satisfy; a policy without a reference clip may step faster."""
G = 9.81
LOADING_WINDOW = 0.15
"""Share of stance searched for the loading rate."""
FORCE_LOWPASS_HZ = 15.0
EMG = {
    "vastus lateralis": {"vancriekinge2023": "VL", "gait120": "VL"},
    "rectus femoris": {"vancriekinge2023": "RF", "schreiber2019": "RF", "gait120": "RF"},
    "tibialis anterior": {"vancriekinge2023": "TA", "schreiber2019": "TA", "gait120": "TA"},
    "biceps femoris": {"vancriekinge2023": "BF", "gait120": "BF"},
    "semitendinosus": {"vancriekinge2023": "ST", "schreiber2019": "ST", "gait120": "ST"},
    "medial gastrocnemius": {"schreiber2019": "GM", "gait120": "GM"},
    "soleus": {"schreiber2019": "SOL", "gait120": "SM"},
    "gluteus maximus": {"schreiber2019": "GMAX"},
    "gluteus medius": {"schreiber2019": "GMED"},
    "erector spinae": {"vancriekinge2023": "ERS"},
}  # fmt: skip
"""Muscle -> channel of each data set. Van Criekinge's calf channel names no head, so it
is not used."""
ROM = ("pelvis_tilt", "pelvis_obliquity", "pelvis_rotation", "thorax_tilt",
       "thorax_obliquity", "thorax_rotation", "arm_swing")  # fmt: skip


# --------------------------------------------------------------------------- rules


def curve_limits(subjects: np.ndarray) -> dict[str, float]:
    """Smallest r and largest RMSE of the best 95 % of subjects against the others' mean."""
    n = len(subjects)
    r, e = [], []
    for i in range(n):
        mean = np.delete(subjects, i, 0).mean(0)
        r.append(ec.pearson(subjects[i], mean))
        e.append(_rmse(subjects[i], mean))
    return {
        "r_min": float(np.percentile(r, 5)),
        "rmse_max": float(np.percentile(e, 95)),
    }


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def curve_rule(curve: np.ndarray, subjects: np.ndarray) -> dict[str, Any]:
    """The curve rule: ``(P,)`` model curve against ``(S, P)`` subject means."""
    mean, lim = subjects.mean(0), curve_limits(subjects)
    r, e = ec.pearson(curve, mean), _rmse(curve, mean)
    return {"rule": "curve", "r": r, "rmse": e, **lim, "n": len(subjects),
            "pass": bool(r >= lim["r_min"] and e <= lim["rmse_max"])}  # fmt: skip


def scalar_rule(value: float, mean: float, sd: float, n: int) -> dict[str, Any]:
    """The scalar rule: *value* within *mean* +- 2 *sd*."""
    return {"rule": "scalar", "value": float(value), "mean": float(mean),
            "sd": float(sd), "n": int(n), "lo": float(mean - 2 * sd), "hi": float(mean + 2 * sd),
            "pass": bool(abs(value - mean) <= 2 * sd)}  # fmt: skip


def measure(value: Any, refs: dict[str, np.ndarray]) -> dict[str, Any]:
    """One measure against every data set, with its verdict and grade.

    Args:
        value: Model curve ``(P,)`` or scalar.
        refs: Data set -> subject curves ``(S, P)`` or subject values ``(S,)``.

    Returns:
        ``vs`` per data set, ``pass`` (all of them) and ``grade``.
    """
    is_curve = np.ndim(value) == 1

    def rule(x: Any, subjects: np.ndarray) -> dict[str, Any]:
        if is_curve:
            return curve_rule(x, subjects)
        return scalar_rule(x, subjects.mean(), subjects.std(ddof=1), len(subjects))

    clean = {}
    for name, x in refs.items():
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x).all(1)] if is_curve else x[np.isfinite(x)]
        if len(x) >= gc.MIN_SUBJECTS:
            clean[name] = x
    vs = {k: rule(value, x) for k, x in clean.items()}
    agree = all(
        rule(a.mean(0), b)["pass"]
        for i, a in clean.items()
        for j, b in clean.items()
        if i != j
    )
    return {
        "vs": vs,
        "pass": bool(vs) and all(v["pass"] for v in vs.values()),
        "grade": "gating" if len(vs) >= 2 and agree else "informational",
        "sets_agree": agree if len(vs) >= 2 else None,
    }


# --------------------------------------------------------------------------- signals


def cycles_and_stance(
    hs: np.ndarray, to: np.ndarray, t0: float, t1: float
) -> tuple[np.ndarray, np.ndarray]:
    """Gait cycles ``(K, 2)`` inside ``[t0, t1]`` and the toe-off time inside each."""
    hs, to = np.asarray(hs, float), np.asarray(to, float)
    cyc = gc.side_cycles(hs, t0, *CYCLE_S)
    cyc = cyc[cyc[:, 1] <= t1]
    off = np.array([next((x for x in to if a < x < b), np.nan) for a, b in cyc])
    ok = np.isfinite(off)
    return cyc[ok], off[ok]


def gait_cycles(r: dict[str, Any], side: str, skip_s: float) -> np.ndarray:
    """Gait cycles ``(K, 2)`` of one foot of a rollout that start after *skip_s*, of any
    duration in :data:`CYCLE_S` (the file's own ``gait_cycles_r`` leaves out those
    shorter than 0.6 s)."""
    return gc.side_cycles(r[f"heel_strike_{side}"], skip_s, *CYCLE_S)


def force_measures(
    grf_bw: np.ndarray, t: np.ndarray, cyc: np.ndarray, off: np.ndarray
) -> dict[str, Any]:
    """Vertical and fore-aft force curves, stance fraction, stance peaks and loading rate.

    Args:
        grf_bw: ``(T, 2)`` vertical and forward force on one foot in body weights.
        t: ``(T,)`` times in s.
        cyc: ``(K, 2)`` cycles from heel strike to heel strike.
        off: ``(K,)`` toe-off in each.
    """
    dt = float(np.median(np.diff(t)))
    slope = np.gradient(grf_bw[:, 0], dt)
    p1, p2, rate = [], [], []
    for (a, _), b in zip(cyc, off):
        half = a + 0.5 * (b - a)
        early = (t >= a) & (t <= a + LOADING_WINDOW * (b - a) + dt)
        first, second = (t >= a) & (t < half), (t >= half) & (t <= b)
        p1.append(grf_bw[first, 0].max())
        p2.append(grf_bw[second, 0].max())
        rate.append(slope[early].max())
    return {
        "vertical ground force": cc.phase_curves(grf_bw[:, 0], t, cyc).mean(0),
        "fore-aft ground force": cc.phase_curves(grf_bw[:, 1], t, cyc).mean(0),
        "stance fraction": float(
            np.mean((off - cyc[:, 0]) / np.diff(cyc, axis=1)[:, 0])
        ),
        "first vertical force peak": float(np.mean(p1)),
        "second vertical force peak": float(np.mean(p2)),
        "loading rate": float(np.mean(rate)),
    }


def ankle_position(model: Any, qpos: np.ndarray, side: str) -> np.ndarray:
    """``(T, 3)`` ankle joint centre."""
    import mujoco  # noqa: PLC0415

    d, j = mujoco.MjData(model), model.joint(f"ankle_angle_{side}").id
    out = np.empty((len(qpos), 3))
    for k, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        out[k] = d.xanchor[j]
    return out


def episode(r: dict[str, Any], skip_s: float) -> dict[str, Any]:
    """Every measure of one episode, by name (curves ``(101,)`` and scalars).

    Raises:
        score_joint_kinetics.NoCycleError: Without a right gait cycle after *skip_s*.
    """
    r = dict(r)
    r.setdefault("ref_qpos", np.full_like(r["qpos"], np.nan))
    r.setdefault("ref_qvel", np.full_like(r["qvel"], np.nan))
    r.setdefault("clip", "")
    cycles_r = r["gait_cycles_r"] = gait_cycles(r, "r", skip_s)
    opts = argparse.Namespace(skip_s=skip_s, lowpass_hz=6.0)
    a = sjk.analyse_rollout(r, opts)
    model, _ = sjk.model_for(r)
    t, bw = np.asarray(r["time"], float), float(r["body_mass_kg"]) * G
    fwd = np.r_[np.asarray(r["forward_axis"], float)[:2], 0.0]
    out: dict[str, Any] = {}
    joints = {"hip_flexion": "hip flexion", "knee_angle": "knee flexion",
              "ankle_angle": "ankle flexion", "hip_adduction": "hip adduction"}  # fmt: skip
    for c, name in joints.items():
        cur = a["coords"][c]
        out[f"{name} angle"] = cur["angle"].mean(0)
        out[f"{name} moment"] = cur["moment"]["net"].mean(0)
        if c in jk.SAGITTAL:
            out[f"{name} power"] = cur["power"].mean(0)
    ank = a["coords"]["ankle_angle"]
    out["plantarflexor moment peak"] = -sjk.per_stride_feature(
        ank["moment"]["net"], sjk.PF
    )["mean"]
    out["ankle push-off power peak"] = sjk.per_stride_feature(ank["power"], sjk.A2)[
        "mean"
    ]
    work = {c: float(a["coords"][c]["work"]["positive"].mean()) for c in jk.SAGITTAL}
    for c, share in jk.work_distribution(work).items():
        out[f"{joints[c].split()[0]} share of positive work"] = share

    rate = 1.0 / float(r["ctrl_dt"])
    sides = {}
    for s in "rl":
        f = np.asarray(r[f"grf_{s}"], float) / bw
        f = np.stack([f[:, 2], f @ fwd], 1)
        f = jk.lowpass(f, rate, FORCE_LOWPASS_HZ)
        cyc, off = cycles_and_stance(
            r[f"heel_strike_{s}"], r[f"toe_off_{s}"], skip_s, t[-1]
        )
        sides[s] = force_measures(f, t, cyc, off) if len(cyc) else None
    if sides["r"] is None:
        raise sjk.NoCycleError("no right stance inside a gait cycle")
    out.update(sides["r"])
    hs = {s: np.asarray(r[f"heel_strike_{s}"], float) for s in "rl"}
    hs = {s: x[x >= skip_s] for s, x in hs.items()}
    into_left = _step_times(hs["r"], hs["l"])
    into_right = _step_times(hs["l"], hs["r"])
    v, leg = a["speed_m_s"], a["leg_length_m"]
    out["stride frequency"] = float(
        ms.dimensionless_frequency(1.0 / a["stride_s"], leg)
    )
    out["step length"] = v * a["stride_s"] / 2 / leg

    fz = {s: np.asarray(r[f"grf_{s}"], float)[:, 2] / bw for s in "rl"}
    single = (fz["r"] > sjk.CONTACT_BW) & (fz["l"] <= sjk.CONTACT_BW)
    ahead = (
        np.asarray(r["cop_r"], float) - ankle_position(model, r["qpos"], "r")
    ) @ fwd
    cyc, off = cycles_and_stance(r["heel_strike_r"], r["toe_off_r"], skip_s, t[-1])
    stance = np.stack([cyc[:, 0], off], 1)
    cop = cc.phase_curves(np.where(single, ahead, np.nan), t, stance)
    out["centre of pressure ahead of the ankle"] = float(
        np.nanmean(cc.window_mean(cop, *cc.MIDSTANCE))
    )

    seg = gc.anatomical_frames(model, np.asarray(r["qpos"]), gc.SEGMENT_BODIES)
    ranges = gc.curve_ranges(gc.model_motion(seg, t, cycles_r))
    for k in ROM:
        out[f"{k.replace('_', ' ')} range"] = ranges[
            "arm_swing_R" if k == "arm_swing" else k
        ]
    for muscle, channels in EMG.items():
        for source, ch in channels.items():
            names = _muscles(source, ch)
            curve, used = gc.model_emg_curve(r, cycles_r, names, "r")
            if used:
                out[f"EMG {muscle}"] = ec.peak_normalize(curve)
                break
    e = ms.rollout_energetics(r, skip_s)
    out["net metabolic power"] = _net_power(r, e, model)

    keep = t >= skip_s
    out["reported"] = {
        **limit_report(model, r["dof_names"], np.asarray(r["qfrc_limit"], float)[keep]),
        "spine flexion [deg]": spine_flexion(model, np.asarray(r["qpos"], float)[keep]),
        "swing contacts per swing": {
            s: x["contacts_per_swing"] for s, x in sjk.swing_contact_record(r, skip_s).items()
        },
        "step time, right to left minus left to right [s]": into_left - into_right,
        "stance fraction, right minus left": float("nan") if sides["l"] is None
        else sides["r"]["stance fraction"] - sides["l"]["stance fraction"],
        "speed [m/s]": v, "stride time [s]": a["stride_s"],
        "cadence [steps/min]": 120.0 / a["stride_s"], "cycles": len(a["cycles"]),
    }  # fmt: skip
    out["_v_hat"], out["_f_hat"] = e["v_hat"], e["f_hat"]
    return out


def limit_report(model: Any, dof_names: Any, qfrc: np.ndarray) -> dict[str, Any]:
    """Joint-limit torque and share of time on each limit.

    Args:
        model: The rollout's body.
        dof_names: ``(nv,)`` names of the dofs.
        qfrc: ``(T, nv)`` joint-limit forces (positive: pushing off the lower limit).

    Returns:
        The mean of the summed torque in N m and, per hinge that touches a limit, the mean
        and peak torque and the share of time on the lower and on the upper limit. The
        spine's torques are moments on the lumbar and thoracic total angles
        (:func:`~myosuite.terms.joint_limits.angle_shares`), as in the task's penalty.
    """
    from myosuite.terms.joint_limits import angle_shares  # noqa: PLC0415

    by_id, joints, total = angle_shares(model), {}, np.zeros(len(qfrc))
    shares = {model.joint(j).name: s for j, s in enumerate(by_id) if s}
    for i, name in enumerate(str(n) for n in dof_names):
        if name not in shares or not np.any(qfrc[:, i]):
            continue
        x = np.abs(qfrc[:, i]) * shares[name]
        total += x
        joints[name] = {
            "mean": float(x.mean()), "peak": float(x.max()),
            "time_on_lower": float(np.mean(qfrc[:, i] > 0)),
            "time_on_upper": float(np.mean(qfrc[:, i] < 0)),
        }  # fmt: skip
    order = sorted(joints, key=lambda n: -joints[n]["mean"])
    return {
        "joint-limit torque, mean of the sum [N m]": float(total.mean()),
        "joint limits": {n: joints[n] for n in order},
    }


def spine_flexion(model: Any, qpos: np.ndarray) -> dict[str, dict[str, float]]:
    """Mean, smallest and largest total flexion of the lumbar and thoracic spine in deg
    (0 in the default pose; the model's joints count flexion as negative)."""
    from myosuite.core.fullbody_v2 import anatomy_spine, thoracic_spine  # noqa: PLC0415

    out = {}
    regions = {"lumbar": anatomy_spine, "thoracic": thoracic_spine}
    if not thoracic_spine.has_thoracic_spine(model):
        regions.pop("thoracic")
    for name, region in regions.items():
        x = -np.degrees([region.total_angle(model, q, "FE") for q in qpos])
        out[name] = {
            "mean": float(x.mean()), "min": float(x.min()), "max": float(x.max()),
        }  # fmt: skip
    return out


def _step_times(first: np.ndarray, second: np.ndarray) -> float:
    d = [second[second > a][0] - a for a in first if (second > a).any()]
    return float(np.median(d)) if d else float("nan")


def _muscles(source: str, channel: str) -> tuple[str, ...]:
    if source == "gait120":
        import score_emg_gait120 as seg  # noqa: PLC0415

        return tuple(m.removesuffix("_r") for m in seg.CHANNEL_MAP[channel])
    return gc.EMG_MAP[source][channel]


def _net_power(r: dict[str, Any], e: dict[str, Any], model: Any) -> float:
    """Umberger 2010 muscle power above the same body's standing power, dimensionless."""
    from myosuite.biomechanics.metabolics import EnergyModelCfg  # noqa: PLC0415
    from myosuite.biomechanics.standing_energetics import (  # noqa: PLC0415
        standing_muscle_power,
    )

    standing = standing_muscle_power(model, EnergyModelCfg())["umberger2010"]
    net = e["umberger2010"]["muscle_power_w_per_kg"] - float(standing)
    return float(ms.dimensionless_power(net, float(r["leg_length_m"])))


# --------------------------------------------------------------------------- references


def cohort_references(
    refs: Path, v_hat: float, f_hat: float
) -> dict[str, dict[str, Any]]:
    """Measure -> data set -> subject curves or values, all at about 1.25 m/s.

    Stride frequency, step length and metabolic power are compared at the model's own
    dimensionless speed (*v_hat*, and *f_hat* for the power), as Baček's subjects walked at
    several speeds: each subject's value is the fitted trend plus their residual.
    """
    import score_emg_gait120 as emg  # noqa: PLC0415
    import score_metabolic_speed as smet  # noqa: PLC0415

    from myosuite.integrations import (  # noqa: PLC0415
        bacek2024,
        gait120,
        scherpereel2023,
        vanderzee2022,
    )

    out: dict[str, dict[str, Any]] = {}

    def put(name: str, source: str, x: Any) -> None:
        out.setdefault(name, {})[source] = np.asarray(x, dtype=float)

    vroot = vanderzee2022.dataset_root(refs)
    trials = vanderzee2022.preferred_trials(vroot, SPEED)
    sets = {
        "vanderzee2022": vanderzee2022.read_trials(vroot, trials),
        "scherpereel2023": scherpereel2023.read_task(
            scherpereel2023.dataset_root(refs), sjk.SCHERPEREEL_TASK
        ),
    }
    joints = {"hip_flexion": "hip flexion", "knee_angle": "knee flexion",
              "ankle_angle": "ankle flexion", "hip_adduction": "hip adduction"}  # fmt: skip
    for source, kc in sets.items():
        for c, name in joints.items():
            for kind in ("angle", "moment", "power"):
                if c not in kc.coordinates or (
                    kind == "power" and c not in jk.SAGITTAL
                ):
                    continue
                x = kc.subject_means(kind, c)[0]
                if len(x):
                    put(f"{name} {kind}", source, x)
        pf, a2, shares = [], [], []
        for s in dict.fromkeys(kc.subject.tolist()):
            sel = kc.subject == s
            pf.append(
                -sjk.per_stride_feature(
                    kc.channel("moment", "ankle_angle")[sel], sjk.PF
                )["mean"]
            )
            a2.append(
                sjk.per_stride_feature(kc.channel("power", "ankle_angle")[sel], sjk.A2)[
                    "mean"
                ]
            )
            work = {c: float(np.nanmean(jk.stride_work(kc.channel("power", c)[sel],
                                                       kc.stride_s[sel])[0]))
                    for c in jk.SAGITTAL}  # fmt: skip
            shares.append([jk.work_distribution(work)[c] for c in jk.SAGITTAL])
        put("plantarflexor moment peak", source, pf)
        put("ankle push-off power peak", source, a2)
        for i, c in enumerate(jk.SAGITTAL):
            put(
                f"{joints[c].split()[0]} share of positive work",
                source,
                np.array(shares)[:, i],
            )

    per: dict[str, list] = {}
    for p in range(1, 10):
        got = []
        for tr in trials:
            if not vanderzee2022.c3d_path(vroot, p, tr).is_file():
                continue
            sig = sjk.plate_signals(refs, (p, tr))
            for s in "rl":
                cyc, off = cycles_and_stance(sig[s]["heel_strike"], sig[s]["toe_off"],
                                             0.0, sig["t"][-1])  # fmt: skip
                if len(cyc):
                    got.append(
                        force_measures(sig[s]["grf_bw"][:, :2], sig["t"], cyc, off)
                    )
        for k in got[0] if got else ():
            per.setdefault(k, []).append(np.mean([g[k] for g in got], 0))
    for k, x in per.items():
        put(k, "vanderzee2022", x)
    spread = vanderzee2022.midstance_spread(vroot, SPEED)["cop_ahead_m"]["subjects"]
    put("centre of pressure ahead of the ankle", "vanderzee2022", list(spread.values()))

    cohorts = load_cohorts(refs)
    for source, c in cohorts.items():
        sel = gc.select(c)
        ranges = gc.motion_ranges(c, "band", "R")
        for k in ROM:
            key = k if k in ranges else "arm_swing_R"
            put(f"{k.replace('_', ' ')} range", source, ranges[key][sel])
        if source == "schreiber2019":
            put(
                "stance fraction",
                source,
                c.get("band", "R", "toe_off_pct")[sel] / 100.0,
            )
    pop = emg.load_population(gait120.dataset_root(refs), "LevelWalking")
    near = np.abs(pop["speed"] - SPEED) <= 0.10
    st = pop["steps"]
    for muscle, channels in EMG.items():
        for source, ch in channels.items():
            if source == "gait120":
                i = st.muscles.index(ch)
                x = [st.emg[near & (st.subject == s), :, i].mean(0)
                     for s in np.unique(st.subject[near])]  # fmt: skip
                x = np.array(x)
            else:
                c = cohorts[source]
                x = gc.emg_curves(c, "band", "R", ch)[gc.select(c)]
            x = x[np.isfinite(x).all(1)]
            x = x[x.max(1) > 0]
            put(f"EMG {muscle}", source, ec.peak_normalize(x))

    table = bacek2024.read_free_walking(bacek2024.dataset_root(refs))
    people = smet.population(table)
    pref = people["ok"] & (table.cadence_offset_pct == 0)
    slope, icpt = people["f_pref_line"]
    resid = people["f_hat"][pref] - (icpt + slope * people["v_hat"][pref])
    who = table.subject[pref]
    f = (
        icpt
        + slope * v_hat
        + np.array([resid[who == s].mean() for s in np.unique(who)])
    )
    put("stride frequency", "bacek2024", f)
    put("step length", "bacek2024", v_hat / f / 2)
    ok, surf = people["ok"], people["surface"]
    pr = people["p_hat"][ok] - surf.predict(people["v_hat"][ok], people["f_hat"][ok])
    who = table.subject[ok]
    at = float(surf.predict(v_hat, f_hat)[0])
    put("net metabolic power", "bacek2024",
        at + np.array([pr[who == s].mean() for s in np.unique(who)]))  # fmt: skip
    return out


def load_cohorts(refs: Path) -> dict[str, gc.Cohort]:
    """Van Criekinge 2023 and Schreiber 2019 per-subject means."""
    path = "gait/{}/derived/subject_means.npz"
    return {n: gc.load_cohort(n, refs / path.format(n)) for n in gc.CHANNELS}


# --------------------------------------------------------------------------- report


def summarise(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean of every measure over the episodes that have one (``reported`` is kept apart)."""
    names = [k for k in episodes[0] if k != "reported"]
    return {k: _mean([e[k] for e in episodes]) for k in names}


def _mean(x: list[Any]) -> Any:
    m = np.mean(np.array(x, dtype=float), 0)
    return m if np.ndim(m) else float(m)


def score(
    rollouts: list[dict[str, Any]],
    refs: Path,
    skip_s: float,
    episode_s: float,
    references: Callable[..., dict[str, dict[str, Any]]] = cohort_references,
) -> dict[str, Any]:
    """The report of one policy's episodes."""
    speeds = [jk.walking_speed(r) for r in rollouts]
    full = [
        bool(not r["terminated"] and np.asarray(r["time"])[-1] >= episode_s - 1e-6)
        for r in rollouts
    ]
    rep: dict[str, Any] = {
        "episodes": len(rollouts), "complete": int(sum(full)),
        "speed_m_s": float(np.mean(speeds)),
        "duration_s": [float(np.asarray(r["time"])[-1]) for r in rollouts],
        "conditions": {
            "falls": bool(np.mean(full) >= MIN_COMPLETE),
            "speed": bool(SPEED_RANGE[0] <= np.mean(speeds) <= SPEED_RANGE[1]),
        },
    }  # fmt: skip
    rep["walks"] = all(rep["conditions"].values())
    done, skipped = [], []
    for i, r in enumerate(rollouts):
        if not full[i]:
            continue
        try:
            done.append(episode(r, skip_s))
        except sjk.NoCycleError as e:
            skipped.append(f"episode {i}: {e}")
    rep["skipped"] = skipped
    if not done:
        rep["measures"], rep["verdict"] = {}, "no complete episode with a gait cycle"
        return rep
    value = summarise(done)
    ref = references(refs, value["_v_hat"], value["_f_hat"])
    rep["measures"] = {
        k: {**measure(value[k], ref[k]), "model": value[k]} for k in ref if k in value
    }
    rep["missing"] = sorted(set(ref) - set(value))
    rep["reported"] = [e["reported"] for e in done]
    gating = [m["pass"] for m in rep["measures"].values() if m["grade"] == "gating"]
    rep["gating_passed"], rep["gating_total"] = int(sum(gating)), len(gating)
    rep["verdict"] = (
        f"{sum(gating)} of {len(gating)} gating measures pass"
        if rep["walks"]
        else "does not walk at the commanded speed; measures shown without a verdict"
    )
    return rep


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6) if math.isfinite(x) else None
    return x.item() if isinstance(x, np.generic) else x


def markdown(rep: dict[str, Any]) -> str:
    """The report as a table."""
    lines = [
        "# Walking without motion data, against measured cohorts", "",
        f"{rep['verdict']}. {rep['complete']} of {rep['episodes']} episodes complete, "
        f"mean speed {rep['speed_m_s']:.2f} m/s.", "",
        "| measure | grade | pass | against each data set |", "|---|---|---|---|",
    ]  # fmt: skip
    for name, m in rep["measures"].items():
        parts = []
        for s, v in m["vs"].items():
            if v["rule"] == "curve":
                parts.append(f"{s}: r {v['r']:.2f} (>= {v['r_min']:.2f}), RMSE {v['rmse']:.3g} "
                             f"(<= {v['rmse_max']:.3g}), n {v['n']}")  # fmt: skip
            else:
                parts.append(
                    f"{s}: {v['value']:.3g} ({v['lo']:.3g} to {v['hi']:.3g}), n {v['n']}"
                )
        lines.append(
            f"| {name} | {m['grade']} | {'yes' if m['pass'] else 'no'} | {'; '.join(parts)} |"
        )
    seen = rep.get("reported", [])
    if not seen:
        return "\n".join(lines) + "\n"
    mean = lambda x: float(np.mean(x))  # noqa: E731
    lines += ["", "Reported without a pass rule (means over the episodes):", ""]
    for region in seen[0]["spine flexion [deg]"]:
        x = [e["spine flexion [deg]"][region] for e in seen]
        lines.append(
            f"- {region} flexion {mean([v['mean'] for v in x]):.1f} deg "
            f"({min(v['min'] for v in x):.1f} to {max(v['max'] for v in x):.1f})"
        )
    key = "joint-limit torque, mean of the sum [N m]"
    lines += [f"- {key}: {mean([e[key] for e in seen]):.3g}", "",
              "| joint limit | mean torque [N m] | time on lower | time on upper |",
              "|---|---|---|---|"]  # fmt: skip
    for n in dict.fromkeys(n for e in seen for n in e["joint limits"]):
        x = [e["joint limits"].get(n, {}) for e in seen]
        torque, lower, upper = (
            mean([v.get(k, 0.0) for v in x])
            for k in ("mean", "time_on_lower", "time_on_upper")
        )
        lines.append(f"| {n} | {torque:.3g} | {lower:.0%} | {upper:.0%} |")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rollout", nargs="+", required=True, type=Path)
    p.add_argument("--refs", type=Path, default=None,
                   help="reference-data root (default $MYOSUITE_BIOMECH_REFS)")  # fmt: skip
    p.add_argument("--skip-s", type=float, default=2.0,
                   help="drop gait cycles starting earlier [s]")  # fmt: skip
    p.add_argument("--episode-s", type=float, default=10.0,
                   help="duration of a complete episode [s]")  # fmt: skip
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.refs = a.refs or biomech_refs_root()
    return a


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    rollouts = [load_rollout(p) for p in args.rollout]
    rep = _jsonable(score(rollouts, args.refs, args.skip_s, args.episode_s))
    rep["rollouts"] = [str(p) for p in args.rollout]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1))
    args.out.with_suffix(".md").write_text(markdown(rep))
    print(markdown(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
