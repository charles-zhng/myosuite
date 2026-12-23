# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Score the joint moments, powers and work of saved rollouts against gait inverse dynamics.

Reads rollouts written by ``scripts/eval_fullbody_v2_biomech.py --save-rollout`` and
three reference datasets, and writes a JSON report, a Markdown summary and figures::

    python -I scripts/score_joint_kinetics.py --rollout a_cpu.npz b_cpu.npz \
        --label a b --group v2/tracking v2/effort --out joint_kinetics.json --figure-dir figs

Run it with ``python -I`` from a directory outside the reference data (the script puts
its own repository on ``sys.path``). The model of each rollout is rebuilt from its
``body_json`` for the joint couplings and the laboratory-style inverse dynamics.

Method (conventions in :mod:`myosuite.biomechanics.joint_kinetics`):

* Model: per coordinate the net moment (``joint_torque_net``, reduced over the knee
  couplings), its internal parts and the muscle agonist/antagonist sums, low-passed at
  ``--lowpass-hz`` (zero lag, like the 6 Hz of the datasets' inverse dynamics), divided
  by the model mass, cut into right gait cycles (cycles starting before ``--skip-s``
  dropped) and averaged. Power is moment times the low-passed coordinate velocity.
* Check of the net moment: inverse dynamics from differentiated rollout kinematics and the
  recorded ground wrenches (:func:`~myosuite.biomechanics.joint_kinetics.kinematic_inverse_dynamics`).
* References: Camargo 2021, the trial each rollout's clip was fitted to (its subject's
  own measurement, from the clip's refit metadata; AB06 treadmill 1.25 m/s for a clip
  without one; band and ceiling over its strides; key ``camargo_trial``), Scherpereel
  2023 treadmill 1.2 m/s (left leg, band and ceiling over subjects), van der Zee 2022
  preferred walking at the speed nearest the model's and at 1.25 m/s (right leg, over
  subjects). A rollout without a right gait cycle is listed under ``skipped``.
* Reference quality: for each Camargo trial, the fraction of loaded right-belt stance
  whose centre of pressure lies outside the subject's posed foot
  (:func:`~myosuite.integrations.camargo2021.cop_outside_foot`); its inverse dynamics
  inherit that CoP. Above :data:`COP_OUTSIDE_WARN` the trial is listed under
  ``warnings``; its scores are still reported but marked: ``valid_target`` false on the
  reference, ``camargo_trial_valid_target`` false and ``camargo_invalid_keys`` on each run,
  ``invalid_camargo_groups``, and a :data:`INVALID` suffix in the Markdown table.
* Reference clip against its plates: for a Camargo clip, the centre of pressure and
  ankle moment its motion implies on the rollout's body over mid single support
  against the trial's plate and inverse dynamics
  (:func:`~myosuite.biomechanics.clip_consistency.midstance_plate_check`, right leg).
  The clip is flagged when either differs by more than :data:`PLATE_CHECK_SDS`
  between-subject SDs of the van der Zee 2022 measurement (:func:`plate_check_bounds`):
  ``camargo_clip_consistent`` false and ``camargo_clip_check`` on each run,
  ``inconsistent_clip_groups``, and a :data:`CLIP_FLAG` suffix on the group in the
  Markdown table. A policy that tracks such a clip inherits its misplaced body.
* Population push-off targets (``population_pushoff``): per-stride plantarflexor peak and
  A2 of each population set, mean and range over subjects, beside the model's per-stride
  values.
* Swing-foot ground contacts of each foot (``swing_contacts``, :func:`swing_contact_record`):
  contacts per swing, their median peak (BW) and the share of swing time with any force,
  from the rollout's own events, in the headline (``swing_contacts_<side>:``) and a table.
* Measures per coordinate (:func:`~myosuite.biomechanics.joint_kinetics.score_kinetic_curve`):
  Pearson r and best circular lag, RMSE in N m/kg (W/kg) and as a fraction of the
  reference peak, fraction of the cycle inside the mean +/- 2 SD band, value and timing
  of named peaks; positive/negative work per stride and the hip/knee/ankle share of the
  positive work; muscle share of the net moment and co-contraction.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myosuite.biomechanics import emg_cohort as ec  # noqa: E402
from myosuite.biomechanics import joint_kinetics as jk  # noqa: E402
from myosuite.biomechanics.rollout_record import (  # noqa: E402
    check_body_fields,
    check_rebuilt_body,
    load_rollout,
    swing_contacts,
)

SIDE = "r"
CAMARGO_TRIAL = ("AB06", "treadmill/treadmill_08_01_speed125", 1.25)
"""Camargo trial ``(subject, path under the subject, belt speed)`` for clips naming none."""
SCHERPEREEL_TASK = "normal_walk_1_1-2"
HEADLINE = ("hip_flexion", "hip_adduction", "knee_angle", "ankle_angle")
"""Coordinates averaged into the headline measures (present in every dataset)."""
A2 = jk.POWER_FEATURES["ankle_angle"][0]
"""Ankle push-off power peak."""
PF = jk.MOMENT_FEATURES["ankle_angle"][0]
"""Ankle plantarflexor moment peak."""
INVALID = " †"
"""Suffix of own-trial Camargo values whose reference trial fails the CoP check."""
CLIP_FLAG = " ‡"
"""Suffix of groups whose reference clip fails the plate check."""
PLATE_CHECK_SDS = 2.0
"""Width of the plate check in between-subject SDs of the measured mid-stance values:
a clip off its own plate by more than this sits outside the range that holds about
95 % of healthy adults."""
COP_OUTSIDE_WARN = 0.10
"""Fraction of loaded stance with the reference CoP outside the foot above which the
Camargo trial's inverse dynamics are flagged. AB07: 0.02-0.08 (the CoP reaches the toes
only at the end of push-off); AB06: 0.58-0.64, on every installed speed and both belts."""
LATE_SWING = (87.0, 98.0)
"""Late swing, % of the gait cycle (ends before the next heel strike's contact sample)."""
LATE_SWING_MOMENTS = {
    "hip_extension": ("hip_flexion", -1.0),
    "knee_flexion": ("knee_angle", 1.0),
}
"""Late-swing braking moments: name -> (coordinate, sign turning the model convention into it)."""


def per_stride_feature(curves: np.ndarray, feature: jk.Feature) -> dict[str, float]:
    """Mean, SD and count over strides of each stride's own *feature* value.

    The value of the mean curve is lower when strides differ in timing, since
    their peaks fall at different phases; this one is not.

    Args:
        curves: ``(K, P)`` cycle curves; strides with NaN are left out.
        feature: Feature to read from each curve.

    Returns:
        ``{"mean", "sd", "n"}`` (SD with one degree of freedom; NaN below two strides).
    """
    c = np.asarray(curves, dtype=float)
    vals = np.array(
        [jk.feature_value(x, feature)[0] for x in c if np.isfinite(x).all()]
    )
    return {
        "mean": float(vals.mean()) if len(vals) else float("nan"),
        "sd": float(vals.std(ddof=1)) if len(vals) > 1 else float("nan"),
        "n": len(vals),
    }


# --------------------------------------------------------------------------- model


_MODELS: dict[tuple[str, str], Any] = {}


class NoCycleError(ValueError):
    """A rollout without a right gait cycle to score."""


def model_for(r: dict[str, Any]) -> tuple[Any, Any]:
    """Compiled body and joint couplings of a rollout (rebuilt from ``body_json``).

    Cached per ``(env_model, body_json)``: a default config's model name stays the
    same when the default body changes, so the name alone does not identify a body.
    Every rollout is checked against the body it gets (:func:`check_rebuilt_body`).
    """
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        compiled_body,
        resolve_model,
    )
    from myosuite.physics.joint_coupling import JointCouplings  # noqa: PLC0415

    label = str(r["env_model"])
    key = (label, str(r["body_json"]))
    if key not in _MODELS:
        fields = json.loads(key[1])
        if fields:
            check_body_fields(fields, label)
            fields = {
                k: tuple(v) if isinstance(v, list) else v for k, v in fields.items()
            }
            name = resolve_model(V2_MODEL, FullbodyV2SpecConfig(**fields))
        else:
            name = resolve_model(label)
        m = compiled_body(name)
        _MODELS[key] = (m, JointCouplings.from_model(m))
    check_rebuilt_body(_MODELS[key][0], r, label)
    return _MODELS[key]


def dof_name(coord: str) -> tuple[str, bool]:
    """Rollout dof of a coordinate and whether to reduce over its couplings."""
    if coord in jk.LUMBAR_COORDINATES:
        return jk.LUMBAR_COORDINATES[coord], False
    return f"{coord}_{SIDE}", True


def camargo_trial(clip: str) -> tuple[str, str, float]:
    """``(subject, trial path under the subject, belt speed [m/s])`` a clip was fitted to.

    Read from the clip's refit metadata (``subject``, ``source_file``,
    ``belt_speed_mps``); :data:`CAMARGO_TRIAL` for a clip that is not a Camargo refit.
    """
    from myosuite.biomechanics.retarget import read_refit_meta  # noqa: PLC0415

    meta = read_refit_meta(clip) or {}
    subject, src = meta.get("subject"), meta.get("source_file")
    if meta.get("dataset") != "camargo2021" or not subject or not src:
        return CAMARGO_TRIAL
    parts = Path(src).parts
    i = len(parts) - 1 - parts[::-1].index(subject)
    trial = "/".join(parts[i + 1 : -1])
    speed = meta.get("belt_speed_mps")
    if speed is None:
        m = re.search(r"speed(\d+)", trial)
        speed = int(m.group(1)) / 100 if m else float("nan")
    return str(subject), trial, float(speed)


def camargo_key(trial: tuple[str, str, float]) -> str:
    """Reference-set name of a Camargo trial (e.g. ``camargo_AB06_1.25``)."""
    return f"camargo_{trial[0]}_{trial[2]:g}"


def clip_cycles(r: dict[str, Any]) -> np.ndarray:
    """Right gait cycles of the reference clip, in rollout time.

    The clip's own right heel strikes (``refit_meta["gait_events_s"]``, clip time) are
    mapped through the reference time each rollout state was compared with
    (``ref_time``), so the cycles follow the tracked kinematics, not the model's contacts.
    """
    with np.load(str(r["clip"]), allow_pickle=False) as z:
        meta = json.loads(str(z["refit_meta"]))
    hs = np.asarray(meta["gait_events_s"]["right_heel_strike"], dtype=float)
    rt, t = np.asarray(r["ref_time"], dtype=float), np.asarray(r["time"], dtype=float)
    hs = hs[(hs >= rt[0]) & (hs <= rt[-1])]
    ht = np.interp(hs, rt, t)
    return np.stack([ht[:-1], ht[1:]], 1)


def analyse_rollout(
    r: dict[str, Any], args: argparse.Namespace, phase: str = "model"
) -> dict[str, Any]:
    """Cycle curves of every coordinate (N m/kg, W/kg, deg) and the consistency checks.

    *phase* ``"model"`` cuts cycles at the model's own right heel strikes (force
    threshold, as in a laboratory); ``"clip"`` at the reference clip's (:func:`clip_cycles`).
    """
    model, couplings = model_for(r)
    dt = float(r["ctrl_dt"])
    rate = 1.0 / dt
    mass = float(r["body_mass_kg"])
    t = np.asarray(r["time"])
    cyc = (
        np.asarray(r["gait_cycles_r"], dtype=float).reshape(-1, 2)
        if phase == "model"
        else clip_cycles(r)
    )
    cyc = cyc[cyc[:, 0] >= args.skip_s]
    if not len(cyc):
        raise NoCycleError(f"{r['policy']}: no right gait cycle after {args.skip_s} s")
    wrench = {
        f"calcn_{s}": np.concatenate([r[f"grf_{s}"], r[f"grf_moment_{s}"]], 1)
        for s in "rl"
    }
    kin = jk.kinematic_inverse_dynamics(model, r["qpos"], r["qvel"], dt, wrench)
    span = (t >= cyc[0, 0]) & (t <= cyc[-1, 1])
    lp = lambda x: jk.lowpass(x, rate, args.lowpass_hz)  # noqa: E731
    out: dict[str, Any] = {"coords": {}, "checks": {}, "cycles": cyc, "mass": mass}
    muscles = [str(n) for n in r["muscle_names"]]
    qn = [str(n) for n in r["qpos_names"]]
    for coord in (*jk.LEG_COORDINATES, *jk.LUMBAR_COORDINATES):
        dof, reduce = dof_name(coord)
        s = jk.coordinate_series(r, dof, couplings, kin, reduce)
        vel = lp(s.velocity)
        cur: dict[str, Any] = {"moment": {}, "work": {}}
        for src, x in s.moments.items():
            cur["moment"][src] = jk.cycle_average(lp(x) / mass, t, cyc)[0]
        cur["power"] = jk.cycle_average(lp(s.moments["net"]) / mass * vel, t, cyc)[0]
        cur["power_kinematic"] = jk.cycle_average(
            lp(s.moments["kinematic"]) / mass * vel, t, cyc
        )[0]
        cur["angle"] = jk.cycle_average(np.degrees(s.angle), t, cyc)[0]
        cur["ref_angle"] = jk.cycle_average(
            np.degrees(np.asarray(r["ref_qpos"])[:, qn.index(dof)]), t, cyc)[0]  # fmt: skip
        stride = np.diff(cyc, axis=1)[:, 0]
        pos, neg = jk.stride_work(cur["power"], stride)
        cur["work"] = {"positive": pos, "negative": neg}
        raw = {
            k: s.moments[k][span] / mass
            for k in ("net", "internal", "kinematic", "equality")
        }
        f = {k: lp(s.moments[k])[span] / mass for k in ("net", "internal", "kinematic")}
        rms = lambda x: float(np.sqrt(np.mean(np.square(x))))  # noqa: E731
        out["checks"][coord] = {
            "rms_net": rms(f["net"]),
            "rms_net_minus_kinematic_filtered": rms(f["net"] - f["kinematic"]),
            "rms_net_minus_kinematic_raw": rms(raw["net"] - raw["kinematic"]),
            "r_net_kinematic_filtered": float(np.corrcoef(f["net"], f["kinematic"])[0, 1]),
            "rms_net_minus_internal_raw": rms(raw["net"] - raw["internal"]),
            "rms_equality_after_reduction": rms(raw["equality"]),
        }  # fmt: skip
        tau = s.muscle_torque[span] / mass
        net_m = tau.sum(1, keepdims=True)
        opp = np.where(np.sign(tau) == -np.sign(net_m), np.abs(tau), 0.0).mean(0)
        agon = np.where(np.sign(tau) == np.sign(net_m), np.abs(tau), 0.0).mean(0)
        cur["antagonists"] = {
            muscles[i]: float(opp[i]) for i in np.argsort(-opp)[:4] if opp[i] > 0
        }
        cur["agonists"] = {
            muscles[i]: float(agon[i]) for i in np.argsort(-agon)[:4] if agon[i] > 0
        }
        out["coords"][coord] = cur
    res = kin[span, :6]
    bw = mass * 9.81
    out["checks"]["root_residual"] = {
        "force_rms_bw_raw": float(np.sqrt(np.mean(np.sum(res[:, :3] ** 2, 1)))) / bw,
        "force_rms_bw_filtered": float(np.sqrt(np.mean(np.sum(lp(kin[:, :3])[span] ** 2, 1)))) / bw,
        "moment_rms_nm_per_kg_filtered": float(np.sqrt(np.mean(np.sum(lp(kin[:, 3:6])[span] ** 2, 1)))) / mass,
        "mean_vertical_grf_bw": float(np.mean(r["grf_r"][span, 2] + r["grf_l"][span, 2])) / bw,
    }  # fmt: skip
    out["speed_m_s"] = jk.walking_speed(r)
    out["stride_s"] = float(np.diff(cyc, axis=1).mean())
    out["leg_length_m"] = float(r["leg_length_m"])
    out["froude_speed"] = out["speed_m_s"] / math.sqrt(9.81 * out["leg_length_m"])
    return out


# --------------------------------------------------------------------------- references


def load_references(
    refs: Path,
    model_speed: float,
    trials: list[tuple[str, str, float]],
    vdz_trials: list[tuple[int, int]] = (),
) -> dict[str, dict[str, Any]]:
    """Every reference set: cycles, whether bands are over strides or subjects, speed.

    One Camargo set per trial in *trials* (named by :func:`camargo_key`), one van der
    Zee set per trial in *vdz_trials* (:func:`vanderzee_key`; the whole trial's strides
    of the authors' Visual3D export), then the population sets.
    """
    from myosuite.integrations import camargo2021, scherpereel2023, vanderzee2022  # noqa: PLC0415

    croot = camargo2021.dataset_root(refs)
    out: dict[str, dict[str, Any]] = {}
    for subj, trial, speed in dict.fromkeys(trials):
        key = camargo_key((subj, trial, speed))
        if key in out:
            raise ValueError(f"two Camargo trials share the name {key}")
        cam = camargo2021.read_kinetic_cycles(
            croot / subj / trial, subj, camargo2021.subject_mass(croot, subj), speed)  # fmt: skip
        cop = camargo2021.cop_outside_foot(croot / subj / trial, croot, subj, SIDE)
        out[key] = {"kc": cam, "unit": "stride", "cop_check": cop}
    vroot = vanderzee2022.dataset_root(refs)
    for trial in dict.fromkeys(vdz_trials):
        kc = vanderzee2022.export_cycles(vroot, *trial)
        if kc is None:
            raise FileNotFoundError(f"no Visual3D export of {vanderzee_key(trial)}")
        out[vanderzee_key(trial)] = {"kc": kc, "unit": "stride"}
    sch = scherpereel2023.read_task(
        scherpereel2023.dataset_root(refs), SCHERPEREEL_TASK
    )
    near = vanderzee2022.preferred_trials(vroot, model_speed)
    belt = vanderzee2022.preferred_trials(vroot, 1.25)
    out["scherpereel_1.2"] = {"kc": sch, "unit": "subject"}
    vz = {tuple(near): vanderzee2022.read_trials(vroot, near)}
    if tuple(belt) not in vz:
        vz[tuple(belt)] = vanderzee2022.read_trials(vroot, belt)
    for trials, kc in vz.items():
        out[f"vanderzee_{kc.speed_m_s[0]:g}"] = {"kc": kc, "unit": "subject"}
    return out


def reference_curves(ref: dict[str, Any], kind: str, coord: str) -> np.ndarray:
    """``(N, P)`` curves the band is built from (strides or subject means)."""
    kc = ref["kc"]
    if coord not in kc.coordinates:
        return np.zeros((0, 101))
    if ref["unit"] == "stride":
        x = kc.channel(kind, coord)
        return x[np.isfinite(x).all(1)]
    return kc.subject_means(kind, coord)[0]


def reference_summary(name: str, ref: dict[str, Any]) -> dict[str, Any]:
    """Convention checks and the measured work distribution of one reference set."""
    kc = ref["kc"]
    out: dict[str, Any] = {"source": kc.source, "unit": ref["unit"], "notes": kc.notes,
                           "cop_check": ref.get("cop_check"),
                           "n_cycles": len(kc.subject),
                           "n_subjects": len(set(kc.subject.tolist())),
                           "speed_m_s": float(np.mean(kc.speed_m_s)),
                           "stride_s": float(np.mean(kc.stride_s)), "peaks": {}, "work": {}}  # fmt: skip
    for coord in kc.coordinates:
        for kind, feats in (
            ("moment", jk.MOMENT_FEATURES),
            ("power", jk.POWER_FEATURES),
        ):
            c = reference_curves(ref, kind, coord)
            if not len(c):
                continue
            for f in feats.get(coord, ()):
                vals = [jk.feature_value(x, f) for x in c]
                out["peaks"][f"{coord} {kind}: {f.name}"] = {
                    "value": ec.summarize([v[0] for v in vals]),
                    "pct": ec.summarize([v[1] for v in vals])}  # fmt: skip
        p = reference_curves(ref, "power", coord)
        if len(p):
            stride = float(np.mean(kc.stride_s))
            pos, neg = jk.stride_work(p, stride)
            out["work"][coord] = {"positive": ec.summarize(pos.tolist()),
                                  "negative": ec.summarize(neg.tolist()),
                                  "positive_per_curve": pos.tolist()}  # fmt: skip
    if "ankle_angle" in kc.coordinates:
        strides = kc.channel("power", "ankle_angle")
        strides = strides[np.isfinite(strides).all(1)]
        if len(strides):
            out["ankle_A2"] = {
                "mean_curve": jk.feature_value(strides.mean(0), A2)[0],
                "per_stride": per_stride_feature(strides, A2),
            }
    sag = [c for c in jk.SAGITTAL if c in out["work"]]
    if len(sag) == 3:
        per = np.array([out["work"][c]["positive_per_curve"] for c in sag]).T
        shares = per / per.sum(1, keepdims=True)
        out["work_share"] = {
            c: ec.summarize(shares[:, i].tolist()) for i, c in enumerate(sag)
        }
    return out


# --------------------------------------------------------------------------- scoring


def run_references(
    refs: dict[str, dict[str, Any]], key: str
) -> dict[str, dict[str, Any]]:
    """The sets one rollout is scored against: its own trial (``camargo_trial`` for a
    Camargo trial, ``vdz_trial`` for a van der Zee one), then the population sets."""
    own = "vdz_trial" if key.startswith("vdz_") else "camargo_trial"
    return {own: refs[key],
            **{k: v for k, v in refs.items() if not k.startswith(("camargo_", "vdz_"))}}  # fmt: skip


def reference_warnings(refs: dict[str, dict[str, Any]]) -> list[str]:
    """Warnings for reference sets whose CoP check exceeds :data:`COP_OUTSIDE_WARN`."""
    out = []
    for name, ref in refs.items():
        cop = ref.get("cop_check")
        if cop and cop["fraction_outside"] > COP_OUTSIDE_WARN:
            out.append(
                f"{name}: centre of pressure outside the foot in {cop['fraction_outside']:.0%} of "
                f"loaded stance (ahead {cop['fraction_ahead']:.0%}, behind {cop['fraction_behind']:.0%}; "
                f"95th percentile {100 * cop['ahead_p95_m']:.1f} cm past the toe-tip marker, "
                f"tolerance {100 * cop['tolerance_m']:.0f} cm); its joint moments and powers inherit it"
            )
    return out


def cop_check_failed(ref: dict[str, Any]) -> bool:
    """Whether a reference set's CoP check exceeds :data:`COP_OUTSIDE_WARN`."""
    cop = ref.get("cop_check")
    return bool(cop) and cop["fraction_outside"] > COP_OUTSIDE_WARN


_BOUNDS: dict[str, dict[str, float]] = {}


def plate_check_bounds(refs: Path) -> dict[str, float]:
    """Largest clip-minus-plate offsets of the plate check, from measured spread.

    :data:`PLATE_CHECK_SDS` times the between-subject SD of the van der Zee 2022
    mid-stance centre of pressure ahead of the ankle and ankle moment at 1.25 m/s
    (:func:`~myosuite.integrations.vanderzee2022.midstance_spread`; 9 subjects, the
    instrumented treadmill's belts and markers), computed from the data at run time.

    Returns:
        ``cop_m`` and ``ankle_nm_kg``.
    """
    from myosuite.integrations import vanderzee2022  # noqa: PLC0415

    key = str(refs)
    if key not in _BOUNDS:
        sp = vanderzee2022.midstance_spread(vanderzee2022.dataset_root(refs), 1.25)
        _BOUNDS[key] = {
            "cop_m": PLATE_CHECK_SDS * sp["cop_ahead_m"]["sd"],
            "ankle_nm_kg": PLATE_CHECK_SDS * sp["ankle_nm_kg"]["sd"],
        }
    return _BOUNDS[key]


def clip_plate_check(model: Any, clip: str, refs: Path) -> dict[str, Any] | None:
    """A Camargo clip's implied mid-stance centre of pressure and ankle moment against its plates.

    Args:
        model: Body the clip is played on.
        clip: Clip file (a Camargo refit; ``None`` is returned for any other).
        refs: Reference-data root.

    Returns:
        :func:`~myosuite.biomechanics.clip_consistency.midstance_plate_check` of the
        right leg, with ``bounds`` (:func:`plate_check_bounds`) and ``consistent``.
    """
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.biomechanics.retarget import read_refit_meta  # noqa: PLC0415
    from myosuite.integrations import camargo2021  # noqa: PLC0415

    meta = read_refit_meta(clip) or {}
    if meta.get("dataset") != "camargo2021":
        return None
    subject, trial, _ = camargo_trial(clip)
    root = camargo2021.dataset_root(refs)
    plate = camargo2021.plate_stance(root / subject / trial, root, subject, SIDE)
    with np.load(clip, allow_pickle=False) as z:
        q, rate = z["qpos"].astype(float), float(z["frequency"])
    cop, ankle = cc.implied_cop_from_ankle(model, q, 1.0 / rate, SIDE)
    t = float(meta["header_time_frame0_s"]) + np.arange(len(q)) / rate
    out = cc.midstance_plate_check(plate, t, cop, ankle)
    b = out["bounds"] = plate_check_bounds(refs)
    out["consistent"] = bool(
        abs(out["cop_offset_m"]) <= b["cop_m"]
        and abs(out["ankle_offset_nm_kg"]) <= b["ankle_nm_kg"]
    )
    return out


def vanderzee_trial(clip: str) -> tuple[int, int] | None:
    """``(subject, trial)`` numbers of a van der Zee 2022 clip (``None`` for any other clip)."""
    from myosuite.biomechanics.retarget import read_refit_meta  # noqa: PLC0415

    meta = read_refit_meta(clip) or {}
    if meta.get("dataset") != "vanderzee2022":
        return None
    return int(str(meta["subject"]).lstrip("p")), int(str(meta["trial"]).lstrip("T"))


def vanderzee_key(trial: tuple[int, int]) -> str:
    """Reference-set name of a van der Zee trial (e.g. ``vdz_p4_T21``)."""
    return f"vdz_p{trial[0]}_T{trial[1]}"


def own_key(run: dict[str, Any]) -> str:
    """Reference-set name of a scored run's own trial (Camargo or van der Zee)."""
    return run["camargo_trial"] if "camargo_trial" in run else run["vdz_trial"]


AXES = ("vertical", "fore_aft", "lateral")
"""Ground-force axes of the same-trial comparison (up, walking direction, left)."""
CONTACT_BW = 0.05
"""Vertical ground force above which a model foot is loaded [body weights] (the rollout's events)."""
STRIDE_S = (0.6, 2.0)
"""Accepted gait-cycle durations [s]."""


def _cycles_in(hs: np.ndarray, t0: float, t1: float) -> np.ndarray:
    hs = np.asarray(hs, dtype=float)
    c = np.stack([hs[:-1], hs[1:]], 1) if len(hs) > 1 else np.zeros((0, 2))
    d = np.diff(c, axis=1)[:, 0]
    return c[
        (c[:, 0] >= t0) & (c[:, 1] <= t1) & (d >= STRIDE_S[0]) & (d <= STRIDE_S[1])
    ]


def _fit(model: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """r, R² and RMSE of *model* against *ref* over their common finite samples."""
    ok = np.isfinite(model) & np.isfinite(ref)
    a, b = model[ok], ref[ok]
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return {
            "r": float("nan"),
            "r2": float("nan"),
            "rmse": float("nan"),
            "n": int(ok.sum()),
        }
    return {"r": float(np.corrcoef(a, b)[0, 1]), "r2": float(1.0 - np.sum((a - b) ** 2) / np.sum((b - b.mean()) ** 2)),
            "rmse": float(np.sqrt(np.mean((a - b) ** 2))), "n": int(ok.sum())}  # fmt: skip


def _stance_fraction(hs: np.ndarray, to: np.ndarray, cycles: np.ndarray) -> float:
    fr = []
    for a, b in cycles:
        off = to[(to > a) & (to < b)]
        if len(off):
            fr.append((off[0] - a) / (b - a))
    return float(np.mean(fr)) if fr else float("nan")


def foot_agreement(
    model: dict[str, Any], plate: dict[str, Any], window: tuple[float, float]
) -> dict[str, Any]:
    """Same-trial ground force, centre of pressure and stance of both feet, model against plates.

    Both inputs hold, on the trial's clock: ``t`` ``(T,)`` [s]; per side ``"r"``/``"l"``:
    ``grf_bw`` ``(T, 3)`` (:data:`AXES`, body weights), ``cop_ahead_m`` ``(T,)`` (centre of
    pressure minus the ankle centre along the walking direction, NaN unloaded),
    ``single`` ``(T,)`` single support, ``heel_strike`` and ``toe_off`` times.

    Args:
        model: The rollout's signals.
        plate: The trial's belts.
        window: Trial-clock span compared [s].

    Returns:
        Per side: ``grf_cycle`` (per axis r, R², RMSE [BW] of the cycle-mean curves, each
        cut at its own heel strikes), ``grf_trial_clock`` (the same per sample, the plate
        read at the model's times), ``cop_ahead_ankle`` (r and RMSE [m] of the mean
        single-support stance curves, their mean over
        :data:`~myosuite.biomechanics.clip_consistency.MIDSTANCE` and its offset), ``stance_fraction``
        (model, plate), the cycles used and the mean curves.
    """
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415

    t0, t1 = window
    out: dict[str, Any] = {"window_s": [t0, t1]}
    tm, tp = np.asarray(model["t"], float), np.asarray(plate["t"], float)
    sel = (tm >= t0) & (tm <= t1)
    for s in "rl":
        m, p = model[s], plate[s]
        cm, cp = (
            _cycles_in(m["heel_strike"], t0, t1),
            _cycles_in(p["heel_strike"], t0, t1),
        )
        rec: dict[str, Any] = {"n_cycles_model": len(cm), "n_cycles_plate": len(cp), "grf_cycle": {},
                               "grf_trial_clock": {}, "curves": {}}  # fmt: skip
        for i, ax in enumerate(AXES):
            mc = (
                cc.phase_curves(m["grf_bw"][:, i], tm, cm).mean(0)
                if len(cm)
                else np.full(101, np.nan)
            )
            pc = (
                cc.phase_curves(p["grf_bw"][:, i], tp, cp).mean(0)
                if len(cp)
                else np.full(101, np.nan)
            )
            rec["grf_cycle"][ax] = _fit(mc, pc)
            rec["curves"][f"grf_{ax}"] = {"model": mc, "plate": pc}
            at = np.interp(tm[sel], tp, p["grf_bw"][:, i])
            rec["grf_trial_clock"][ax] = _fit(m["grf_bw"][sel, i], at)
        sm, sp = _stances_in(m, t0, t1), _stances_in(p, t0, t1)
        curves = {}
        for name, src, st, tt in (("model", m, sm, tm), ("plate", p, sp, tp)):
            single = (
                cc.phase_curves(np.asarray(src["single"], float), tt, st) > 1 - 1e-9
            )
            c = np.where(single, cc.phase_curves(src["cop_ahead_m"], tt, st), np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                curves[name] = np.nanmean(c, 0) if len(st) else np.full(101, np.nan)
        mid = [
            float(cc.window_mean(curves[k][None], *cc.MIDSTANCE)[0])
            for k in ("model", "plate")
        ]
        rec["cop_ahead_ankle"] = {**_fit(curves["model"], curves["plate"]), "midstance_model_m": mid[0],
                                  "midstance_plate_m": mid[1], "midstance_offset_m": mid[0] - mid[1],
                                  "n_stances_model": len(sm), "n_stances_plate": len(sp)}  # fmt: skip
        rec["curves"]["cop_ahead_ankle"] = curves
        rec["stance_fraction"] = {
            "model": _stance_fraction(m["heel_strike"], np.asarray(m["toe_off"]), cm),
            "plate": _stance_fraction(p["heel_strike"], np.asarray(p["toe_off"]), cp),
        }
        out[s] = rec
    return out


def _stances_in(sig: dict[str, Any], t0: float, t1: float) -> np.ndarray:
    hs, to = np.asarray(sig["heel_strike"], float), np.asarray(sig["toe_off"], float)
    st = [(a, to[to > a][0]) for a in hs if (to > a).any()]
    st = np.array(st, float).reshape(-1, 2)
    return st[(st[:, 0] >= t0) & (st[:, 1] <= t1)]


def swing_contact_record(r: dict[str, Any], skip_s: float) -> dict[str, Any]:
    """Swing-foot ground contacts of each foot in swings from *skip_s* on.

    :func:`~myosuite.biomechanics.rollout_record.swing_contacts` of the rollout's own
    events and vertical ground force, contact threshold :data:`CONTACT_BW`.
    """
    bw = float(r["body_mass_kg"]) * 9.81
    t = np.asarray(r["time"], float)
    out = {}
    for s in "rl":
        to = np.asarray(r[f"toe_off_{s}"], float)
        out[s] = swing_contacts(np.asarray(r[f"grf_{s}"], float)[:, 2], t,
                                np.asarray(r[f"heel_strike_{s}"], float), to[to >= skip_s],
                                bw, CONTACT_BW)  # fmt: skip
    return out


SWING_KEYS = (
    ("contacts_per_swing", "contacts/swing"),
    ("peak_bw_median", "median peak BW"),
    ("force_fraction", "swing time with force"),
)
"""Headline measures of :func:`swing_contact_record` (``swing_contacts_<side>:<key>``)."""


def plate_signals(refs: Path, trial: tuple[int, int]) -> dict[str, Any]:
    """A van der Zee trial's belts in :func:`foot_agreement`'s layout (C3D clock, subject body weights)."""
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    root = vdz.dataset_root(refs)
    raw = vdz.raw_trial(root, *trial)
    bw = vdz.subject_mass_height(root, trial[0])[0] * 9.81
    ev = vdz.belt_events(raw)
    out: dict[str, Any] = {"t": np.arange(len(raw.force)) / raw.force_rate}
    for s in "rl":
        leg = "right" if s == "r" else "left"
        k = vdz.BELT_SIDES.index(leg)
        ps = vdz.plate_stance(root, *trial, s, raw)
        out[s] = {"grf_bw": raw.force[:, k, [2, 0, 1]] / bw, "cop_ahead_m": ps.cop_ahead_m,
                  "single": ps.single_support, "heel_strike": ev[f"{leg}_heel_strike"],
                  "toe_off": ev[f"{leg}_toe_off"]}  # fmt: skip
    return out


def rollout_signals(r: dict[str, Any], model: Any) -> dict[str, Any]:
    """A rollout's feet in :func:`foot_agreement`'s layout, on its clip's trial clock
    (``header_time_frame0_s`` plus the reference time of each state)."""
    import mujoco  # noqa: PLC0415

    from myosuite.biomechanics.retarget import read_refit_meta  # noqa: PLC0415

    meta = read_refit_meta(str(r["clip"])) or {}
    t = float(meta["header_time_frame0_s"]) + np.asarray(r["ref_time"], float)
    bw = float(r["body_mass_kg"]) * 9.81
    fwd = np.r_[np.asarray(r["forward_axis"], float)[:2], 0.0]
    fwd /= np.linalg.norm(fwd)
    left = np.cross([0.0, 0.0, 1.0], fwd)
    d = mujoco.MjData(model)
    ankle = {s: np.zeros(len(t)) for s in "rl"}
    joints = {s: model.joint(f"ankle_angle_{s}").id for s in "rl"}
    for k, q in enumerate(np.asarray(r["qpos"], float)):
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        for s in "rl":
            ankle[s][k] = d.xanchor[joints[s]] @ fwd
    fz = {s: np.asarray(r[f"grf_{s}"], float)[:, 2] / bw for s in "rl"}
    t_roll = np.asarray(r["time"], float)
    out: dict[str, Any] = {"t": t}
    for s, o in (("r", "l"), ("l", "r")):
        g = np.asarray(r[f"grf_{s}"], float) / bw
        loaded = fz[s] > CONTACT_BW
        cop = np.where(
            loaded, np.asarray(r[f"cop_{s}"], float) @ fwd - ankle[s], np.nan
        )
        out[s] = {"grf_bw": np.stack([g[:, 2], g @ fwd, g @ left], 1), "cop_ahead_m": cop,
                  "single": loaded & (fz[o] <= CONTACT_BW),
                  "heel_strike": np.interp(np.asarray(r[f"heel_strike_{s}"], float), t_roll, t),
                  "toe_off": np.interp(np.asarray(r[f"toe_off_{s}"], float), t_roll, t)}  # fmt: skip
    return out


def vdz_trial_signals(r: dict[str, Any], model: Any, trial: tuple[int, int], refs: Path,
                      skip_s: float) -> dict[str, Any]:  # fmt: skip
    """:func:`foot_agreement` of a rollout against its van der Zee trial's belts, from *skip_s* of the rollout."""
    m = rollout_signals(r, model)
    t_roll = np.asarray(r["time"], float)
    start = float(np.interp(skip_s, t_roll, m["t"]))
    return foot_agreement(m, plate_signals(refs, trial), (start, float(m["t"][-1])))


def vdz_headline(sig: dict[str, Any]) -> dict[str, float]:
    """Scalar same-trial measures of :func:`foot_agreement` for the group table (``vdz_trial:`` keys)."""
    h: dict[str, float] = {}
    for s in "rl":
        rec = sig[s]
        for ax in AXES:
            for m in ("r", "r2", "rmse"):
                h[f"vdz_trial:grf_{ax}_{s}:{m}"] = rec["grf_cycle"][ax][m]
                h[f"vdz_trial:grf_{ax}_{s}:trial_clock_{m}"] = rec["grf_trial_clock"][
                    ax
                ][m]
        cop = rec["cop_ahead_ankle"]
        for m in (
            "r",
            "rmse",
            "midstance_offset_m",
            "midstance_model_m",
            "midstance_plate_m",
        ):
            h[f"vdz_trial:cop_ahead_ankle_{s}:{m}"] = cop[m]
        for k in ("model", "plate"):
            h[f"vdz_trial:stance_fraction_{s}:{k}"] = rec["stance_fraction"][k]
    return h


def vdz_clip_plate_check(model: Any, clip: str, refs: Path) -> dict[str, Any] | None:
    """:func:`clip_plate_check` of a van der Zee clip against its own trial's belts (right leg)."""
    from myosuite.biomechanics import clip_consistency as cc  # noqa: PLC0415
    from myosuite.biomechanics.retarget import read_refit_meta  # noqa: PLC0415
    from myosuite.integrations import vanderzee2022 as vdz  # noqa: PLC0415

    trial = vanderzee_trial(clip)
    if trial is None:
        return None
    meta = read_refit_meta(clip)
    plate = vdz.plate_stance(vdz.dataset_root(refs), *trial, SIDE)
    with np.load(clip, allow_pickle=False) as z:
        q, rate = z["qpos"].astype(float), float(z["frequency"])
    cop, ankle = cc.implied_cop_from_ankle(model, q, 1.0 / rate, SIDE)
    t = float(meta["header_time_frame0_s"]) + np.arange(len(q)) / rate
    out = cc.midstance_plate_check(plate, t, cop, ankle)
    b = out["bounds"] = plate_check_bounds(refs)
    out["consistent"] = bool(
        abs(out["cop_offset_m"]) <= b["cop_m"]
        and abs(out["ankle_offset_nm_kg"]) <= b["ankle_nm_kg"]
    )
    return out


def window_mean(curve: np.ndarray, window: tuple[float, float] = LATE_SWING) -> float:
    """Mean of a cycle curve over the samples whose phase lies in *window* (% of the cycle).

    Args:
        curve: ``(P,)`` curve sampled evenly from 0 to 100 % of the cycle.
        window: Phase bounds, inclusive.
    """
    c = np.asarray(curve, dtype=float)
    pct = np.linspace(0.0, 100.0, len(c))
    return float(np.nanmean(c[(pct >= window[0]) & (pct <= window[1])]))


def population_late_swing(refs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Late-swing net hip-extension and knee-flexion moments of each population set.

    Each subject's value is :func:`window_mean` of its mean curve over strides; the set's
    value is the mean over subjects, with the subject range (N m/kg).
    """
    out = {}
    for name, ref in refs.items():
        kc = ref["kc"]
        coords = {c for c, _ in LATE_SWING_MOMENTS.values()}
        if ref["unit"] != "subject" or not coords <= set(kc.coordinates):
            continue
        subj = {}
        for s in dict.fromkeys(kc.subject.tolist()):
            sel = kc.subject == s
            subj[str(s)] = [
                sign * window_mean(np.nanmean(kc.channel("moment", c)[sel], 0))
                for c, sign in LATE_SWING_MOMENTS.values()
            ]
        v = np.array(list(subj.values()), dtype=float)
        out[name] = {"source": kc.source, "n_subjects": len(subj), "window_pct": list(LATE_SWING),
                     **{f"{k}_nm_kg": {"mean": float(np.nanmean(v[:, i])), "min": float(np.nanmin(v[:, i])),
                                       "max": float(np.nanmax(v[:, i]))}
                        for i, k in enumerate(LATE_SWING_MOMENTS)}}  # fmt: skip
    return out


def population_pushoff_targets(refs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Per-stride plantarflexor peak and A2 of each population set (``unit == "subject"``).

    Each subject's value is the mean over its strides of each stride's own peak; the set's
    value is the mean over subjects, with the subject range.
    """
    out = {}
    for name, ref in refs.items():
        kc = ref["kc"]
        if ref["unit"] != "subject" or "ankle_angle" not in kc.coordinates:
            continue
        subj = {}
        for s in dict.fromkeys(kc.subject.tolist()):
            sel = kc.subject == s
            pf = per_stride_feature(kc.channel("moment", "ankle_angle")[sel], PF)[
                "mean"
            ]
            a2 = per_stride_feature(kc.channel("power", "ankle_angle")[sel], A2)["mean"]
            subj[str(s)] = (pf, a2)
        v = np.array(list(subj.values()), dtype=float)
        out[name] = {"source": kc.source, "n_subjects": len(subj),
                     **{key: {"mean": float(np.nanmean(v[:, i])), "min": float(np.nanmin(v[:, i])),
                              "max": float(np.nanmax(v[:, i]))}
                        for i, key in enumerate(("pf_peak_per_stride_nm_kg", "a2_per_stride_w_kg"))},
                     "per_subject": {k: {"pf": a, "a2": b} for k, (a, b) in subj.items()}}  # fmt: skip
    return out


def score_run(a: dict[str, Any], refs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Every comparison of one analysed rollout (*refs* from :func:`run_references`)."""
    out: dict[str, Any] = {"vs": {}, "muscle": {}, "work": {}}
    cam = refs["camargo_trial"] if "camargo_trial" in refs else refs["vdz_trial"]
    near = next((n for n in refs if n.startswith("vanderzee_")), None)
    for name, ref in refs.items():
        res: dict[str, Any] = {}
        for coord, cur in a["coords"].items():
            for kind, feats, model_curve in (
                ("moment", jk.MOMENT_FEATURES, cur["moment"]["net"].mean(0)),
                ("power", jk.POWER_FEATURES, cur["power"].mean(0)),
            ):
                c = reference_curves(ref, kind, coord)
                if len(c) < 3:
                    continue
                b = ec.band(c)
                fs = feats.get(coord, ())
                sc = jk.score_kinetic_curve(model_curve, b, fs, a["stride_s"])
                sc["ceiling"] = jk.ceiling_summary(jk.leave_one_out_kinetics(c, fs))
                sc["n_ref"] = len(c)
                res[f"{coord}/{kind}"] = sc
        out["vs"][name] = res
    for coord, cur in a["coords"].items():
        m = cur["moment"]
        net = m["net"].mean(0)
        pos_m, neg_m = m["muscle_pos"].mean(0), m["muscle_neg"].mean(0)
        need = reference_curves(cam, "moment", coord)
        cc = jk.cocontraction_summary(pos_m, neg_m, need.mean(0) if len(need) else None)
        need_v = (
            reference_curves(refs[near], "moment", coord)
            if near
            else np.zeros((0, 101))
        )
        if len(need_v):
            cc[f"total_over_needed_{near}"] = jk.cocontraction_summary(
                pos_m, neg_m, need_v.mean(0))["total_over_needed"]  # fmt: skip
        out["muscle"][coord] = {
            "share_muscle": jk.share_explained(m["muscle"].mean(0), net),
            "share_passive": jk.share_explained(m["passive"].mean(0), net),
            "share_limit": jk.share_explained(m["limit"].mean(0), net),
            "share_friction": jk.share_explained(m["friction"].mean(0), net),
            "rms_net": float(np.sqrt(np.mean(net**2))),
            "rms_passive": float(np.sqrt(np.mean(m["passive"].mean(0) ** 2))),
            "rms_limit": float(np.sqrt(np.mean(m["limit"].mean(0) ** 2))),
            **cc, "antagonists": cur["antagonists"], "agonists": cur["agonists"],
        }  # fmt: skip
        out["work"][coord] = {k: float(v.mean()) for k, v in cur["work"].items()}
    pos = {c: out["work"][c]["positive"] for c in jk.SAGITTAL}
    out["work_share"] = jk.work_distribution(pos)
    out["work_total_positive_sagittal"] = float(sum(pos.values()))
    return out


def headline(run: dict[str, Any], a: dict[str, Any]) -> dict[str, float]:
    """Scalar measures for the cross-policy table (realism first)."""
    h: dict[str, float] = {}
    for ref, res in run["vs"].items():
        for kind in ("moment", "power"):
            ks = [f"{c}/{kind}" for c in HEADLINE if f"{c}/{kind}" in res]
            for m in ("r", "r_at_lag", "rmse", "rmse_frac_peak", "in_band"):
                h[f"{ref}:{kind}:{m}"] = float(np.nanmean([res[k][m] for k in ks]))
                h[f"{ref}:{kind}:ceiling_{m}"] = float(
                    np.nanmean([res[k]["ceiling"][m]["median"] for k in ks]))  # fmt: skip
    ank = a["coords"]["ankle_angle"]
    h["ankle_plantarflexor_peak_nm_kg"] = jk.feature_value(
        ank["moment"]["net"].mean(0), jk.MOMENT_FEATURES["ankle_angle"][0])[0]  # fmt: skip
    h["ankle_A2_peak_w_kg"] = jk.feature_value(
        ank["power"].mean(0), jk.POWER_FEATURES["ankle_angle"][0]
    )[0]
    each = per_stride_feature(ank["power"], A2)
    h["ankle_A2_per_stride_w_kg"] = each["mean"]
    h["ankle_A2_per_stride_sd_w_kg"] = each["sd"]
    pf = per_stride_feature(ank["moment"]["net"], PF)
    h["ankle_plantarflexor_per_stride_nm_kg"] = pf["mean"]
    h["ankle_plantarflexor_per_stride_sd_nm_kg"] = pf["sd"]
    for c in jk.SAGITTAL:
        h[f"work_share:{c}"] = run["work_share"][c]
        h[f"pos_work_j_kg:{c}"] = run["work"][c]["positive"]
        h[f"neg_work_j_kg:{c}"] = run["work"][c]["negative"]
    for c in ("hip_flexion", "knee_angle", "ankle_angle", "hip_adduction"):
        mu = run["muscle"][c]
        h[f"share_muscle:{c}"] = mu["share_muscle"]
        h[f"cci:{c}"] = mu["cci"]
        h[f"cancelled_nm_kg:{c}"] = mu["mean_cancelled"]
        h[f"total_over_needed:{c}"] = mu.get("total_over_needed", float("nan"))
        h[f"total_over_needed_pop:{c}"] = next(
            (v for k, v in mu.items() if k.startswith("total_over_needed_")), float("nan"))  # fmt: skip
    angles = run.get("angle_check_vs_camargo") or run["angle_check_vs_trial"]
    h["clip_phase_lag_pct"] = float(np.median(
        [angles[c]["clip_lag_pct"] for c in jk.SAGITTAL]))  # fmt: skip
    h["check:rms_net_minus_kinematic_sagittal"] = float(np.mean(
        [a["checks"][c]["rms_net_minus_kinematic_filtered"] for c in jk.SAGITTAL]))  # fmt: skip
    h["check:root_residual_force_bw"] = a["checks"]["root_residual"][
        "force_rms_bw_filtered"
    ]
    for k, (c, sign) in LATE_SWING_MOMENTS.items():
        for src in ("net", "muscle"):
            h[f"late_swing_{src}:{k}_nm_kg"] = sign * window_mean(
                a["coords"][c]["moment"][src].mean(0)
            )
    h["speed_m_s"] = a["speed_m_s"]
    h["stride_s"] = a["stride_s"]
    return h


def aggregate(
    heads: dict[str, dict[str, float]], groups: dict[str, str]
) -> dict[str, Any]:
    """Mean, SD and n over the runs of each group, per headline measure."""
    out: dict[str, Any] = {}
    for g in dict.fromkeys(groups.values()):
        runs = [heads[k] for k, v in groups.items() if v == g]
        out[g] = {m: {"mean": float(np.nanmean([r[m] for r in runs])),
                      "sd": float(np.nanstd([r[m] for r in runs], ddof=1)) if len(runs) > 1 else float("nan"),
                      "n": len(runs)} for m in runs[0]}  # fmt: skip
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
    return (
        "n/a"
        if x is None or (isinstance(x, float) and not math.isfinite(x))
        else format(x, s)
    )


def markdown(rep: dict[str, Any]) -> str:
    """Group table (mean +/- SD over seeds), reference checks and per-run details."""
    lines = ["# Joint kinetics against gait inverse dynamics", ""]
    if rep.get("warnings"):
        lines += (
            ["**Reference warnings:**", ""] + [f"- {w}" for w in rep["warnings"]] + [""]
        )
    agg = rep["groups"]
    vz = [k for k in rep["references"] if k.startswith("vanderzee_")]
    refs = ["camargo_trial", "scherpereel_1.2", *vz]
    if any("vdz_trial" in r for r in rep["runs"].values()):
        refs.insert(1, "vdz_trial")
    cols = [("camargo_trial:moment:r", "Camargo moment r"), ("camargo_trial:moment:rmse", "Camargo moment RMSE N m/kg"),
            ("camargo_trial:moment:in_band", "Camargo in-band"),
            ("scherpereel_1.2:moment:r", "Scherpereel r"), ("scherpereel_1.2:moment:in_band", "Scherp. in-band"),
            (f"{vz[0]}:moment:r", f"{vz[0]} r"), (f"{vz[0]}:moment:in_band", f"{vz[0]} in-band"),
            (f"{vz[-1]}:moment:r", f"{vz[-1]} r"),
            ("camargo_trial:power:r", "Camargo power r"),
            ("clip_phase:camargo:moment:r", "Camargo r (clip phase)"),
            ("clip_phase:camargo:moment:rmse", "Camargo RMSE (clip phase)"),
            ("ankle_plantarflexor_peak_nm_kg", "PF peak N m/kg"), ("ankle_A2_peak_w_kg", "A2 W/kg"),
            ("ankle_A2_per_stride_w_kg", "A2 per stride W/kg"),
            ("work_share:hip_flexion", "hip +W share"), ("work_share:knee_angle", "knee +W share"),
            ("work_share:ankle_angle", "ankle +W share"),
            ("share_muscle:ankle_angle", "ankle muscle share"), ("cci:knee_angle", "knee CCI"),
            ("cci:ankle_angle", "ankle CCI"), ("total_over_needed:knee_angle", "knee total/needed"),
            ("total_over_needed:ankle_angle", "ankle total/needed"),
            ("total_over_needed_pop:knee_angle", "knee total/needed (vdZ)"),
            ("total_over_needed_pop:ankle_angle", "ankle total/needed (vdZ)"),
            ("clip_phase_lag_pct", "clip lag %"),
            ("check:rms_net_minus_kinematic_sagittal", "net-ID RMS N m/kg"),
            ("speed_m_s", "speed m/s")]  # fmt: skip
    lines += ["| group | n | " + " | ".join(c[1] for c in cols) + " |",
              "|---|---|" + "---|" * len(cols)]  # fmt: skip
    bad = set(rep.get("invalid_camargo_groups", []))
    flagged = set(rep.get("inconsistent_clip_groups", []))
    own = lambda k: k.startswith(("camargo_trial:", "clip_phase:camargo"))  # noqa: E731
    for g, v in agg.items():
        n = next(iter(v.values()))["n"]
        cells = [
            (f"{_f(v[k]['mean'])} ± {_f(v[k]['sd'])}" + (INVALID if g in bad and own(k) else ""))
            if k in v else "n/a"
            for k, _ in cols
        ]  # fmt: skip
        lines.append(
            f"| {g}{CLIP_FLAG if g in flagged else ''} | {n} | "
            + " | ".join(cells)
            + " |"
        )
    if bad:
        lines += ["", f"{INVALID.strip()} Own-trial Camargo value against a reference trial that fails the "
                  "centre-of-pressure check (see warnings): not a valid target. Groups: "
                  + ", ".join(sorted(bad)) + "."]  # fmt: skip
    if flagged:
        lines += ["", f"{CLIP_FLAG.strip()} Reference clip inconsistent with its plates in mid single support "
                  "(implied centre of pressure or ankle moment off the trial's beyond the measured spread; "
                  "see camargo_clip_check or vdz_clip_check): every score of the group follows a "
                  "misplaced body. Groups: "
                  + ", ".join(sorted(flagged)) + "."]  # fmt: skip
    lines += vdz_markdown(rep)
    lines += ["", "## Swing-foot ground contacts (vertical GRF > 5 % BW between toe off and heel strike)", "",
              "| group | n | " + " | ".join(f"{lab} {s.upper()}" for s in "rl" for _, lab in SWING_KEYS) + " |",
              "|---|---|" + "---|" * (2 * len(SWING_KEYS))]  # fmt: skip
    for g, v in agg.items():
        keys = [f"swing_contacts_{s}:{k}" for s in "rl" for k, _ in SWING_KEYS]
        if all(k in v for k in keys):
            lines.append(f"| {g} | {v[keys[0]]['n']} | "
                         + " | ".join(f"{_f(v[k]['mean'])} ± {_f(v[k]['sd'])}" for k in keys) + " |")  # fmt: skip
    pop = rep.get("population_pushoff", {})
    lines += ["", "## Push-off per stride (each stride's own peak)", "",
              "| source | PF peak N m/kg | A2 W/kg | n |", "|---|---|---|---|"]  # fmt: skip
    for g, v in agg.items():
        m, a = (
            v.get("ankle_plantarflexor_per_stride_nm_kg"),
            v.get("ankle_A2_per_stride_w_kg"),
        )
        if m and a:
            lines.append(f"| model {g} | {_f(m['mean'])} ± {_f(m['sd'])} | {_f(a['mean'])} ± {_f(a['sd'])} "
                         f"| {m['n']} runs |")  # fmt: skip
    for name, t in pop.items():
        m, a = t["pf_peak_per_stride_nm_kg"], t["a2_per_stride_w_kg"]
        lines.append(f"| {name} ({t['source']}) | {_f(m['mean'])} ({_f(m['min'])} to {_f(m['max'])}) | "
                     f"{_f(a['mean'])} ({_f(a['min'])} to {_f(a['max'])}) | {t['n_subjects']} subjects |")  # fmt: skip
    if pop:
        lines.append("")
        lines.append(
            "Population values: mean over subjects of each subject's per-stride mean (range over subjects)."
        )
    lo, hi = LATE_SWING
    lines += ["", f"## Late swing ({lo:g}-{hi:g} % of the cycle), N m/kg", "",
              "| source | hip extension net | hip extension muscles | knee flexion net | knee flexion muscles | n |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for g, v in agg.items():
        cells = [
            v.get(f"late_swing_{s}:{k}_nm_kg")
            for k in LATE_SWING_MOMENTS
            for s in ("net", "muscle")
        ]
        if all(cells):
            n = cells[0]["n"]
            lines.append(f"| model {g} | " + " | ".join(f"{_f(c['mean'])} ± {_f(c['sd'])}" for c in cells)
                         + f" | {n} runs |")  # fmt: skip
    for name, t in rep.get("population_late_swing", {}).items():
        h, k = t["hip_extension_nm_kg"], t["knee_flexion_nm_kg"]
        lines.append(f"| {name} ({t['source']}) | {_f(h['mean'])} ({_f(h['min'])} to {_f(h['max'])}) | | "
                     f"{_f(k['mean'])} ({_f(k['min'])} to {_f(k['max'])}) | | {t['n_subjects']} subjects |")  # fmt: skip
    any_vdz = any("vdz_trial" in r for r in rep["runs"].values())
    lines += ["", ("Own trial" if any_vdz else "Camargo") + ": each run against the trial its clip was fitted to (its subject's own "
              "measurement): " + ", ".join(sorted({f"{r['group']}: {own_key(r)}"
                                                  for r in rep["runs"].values()})), ""]  # fmt: skip
    if rep.get("skipped"):
        lines += [
            "Not scored: " + "; ".join(f"{k} ({v})" for k, v in rep["skipped"].items()),
            "",
        ]
    lines += ["", "Ceilings (median leave-one-out, same measures; mean over hip flexion, hip "
              "adduction, knee, ankle; Camargo for the first run's trial):", ""]  # fmt: skip
    any_head = next(iter(rep["runs"].values()))["headline"]
    for ref in refs:
        lines.append(f"- {ref}: moment r {_f(any_head.get(f'{ref}:moment:ceiling_r'))}, "
                     f"RMSE {_f(any_head.get(f'{ref}:moment:ceiling_rmse'))} N m/kg, in-band "
                     f"{_f(any_head.get(f'{ref}:moment:ceiling_in_band'))}; power r "
                     f"{_f(any_head.get(f'{ref}:power:ceiling_r'))}")  # fmt: skip
    lines += ["", "## Reference sets", ""]
    for name, rs in rep["references"].items():
        lines.append(f"### {name}: {rs['source']} ({rs['n_subjects']} subj., {rs['n_cycles']} cycles, "
                     f"{_f(rs['speed_m_s'])} m/s, stride {_f(rs['stride_s'])} s)")  # fmt: skip
        if rs.get("cop_check"):
            c = rs["cop_check"]
            lines.append(f"- CoP outside the foot: {_f(c['fraction_outside'])} of loaded stance "
                         f"(ahead {_f(c['fraction_ahead'])}, behind {_f(c['fraction_behind'])})")  # fmt: skip
        for k, p in rs["peaks"].items():
            lines.append(f"- {k}: {_f(p['value']['median'])} ({_f(p['value']['p05'])} to "
                         f"{_f(p['value']['p95'])}) at {_f(p['pct']['median'], '.0f')} %")  # fmt: skip
        if "ankle_A2" in rs:
            a2, each = rs["ankle_A2"], rs["ankle_A2"]["per_stride"]
            lines.append(f"- ankle A2: mean curve {_f(a2['mean_curve'])} W/kg; per stride "
                         f"{_f(each['mean'])} ± {_f(each['sd'])} W/kg ({each['n']} strides)")  # fmt: skip
        for c, w in rs.get("work_share", {}).items():
            lines.append(
                f"- positive work share {c}: {_f(w['median'])} ({_f(w['p05'])} to {_f(w['p95'])})"
            )
        lines.append("")
    lines += ["## Runs", ""]
    for name, run in rep["runs"].items():
        lines += [
            f"### {name} ({run['group']}, "
            + ("van der Zee" if "vdz_trial" in run else "Camargo") + f" trial {own_key(run)}"
            + ("" if run.get("camargo_trial_valid_target", True)
               else f"; fails the CoP check, camargo_trial rows not a valid target{INVALID}")
            + ("" if False not in (run.get("camargo_clip_consistent"), run.get("vdz_clip_consistent"))
               else f"; reference clip inconsistent with its plates{CLIP_FLAG}")
            + ")",
            "",
        ]  # fmt: skip
        sc = run.get("swing_contacts")
        if sc:
            lines += ["Swing contacts: " + "; ".join(
                f"{s.upper()} {sc[s]['n_contacts']} in {sc[s]['n_swings']} swings, median peak "
                f"{_f(sc[s]['peak_bw_median'])} BW, at "
                + (", ".join(f"{c['swing_pct']:.0f}" for c in sc[s]["contacts"]) or "-") + " % of swing"
                for s in "rl"), ""]  # fmt: skip
        lines += ["| coordinate | ref | kind | r | lag % | RMSE | RMSE/peak | in-band | ceiling r | ceiling in-band |",
                  "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for ref, res in run["vs"].items():
            for key, sc in res.items():
                coord, kind = key.split("/")
                lines.append(f"| {coord} | {ref} | {kind} | {_f(sc['r'])} | {_f(sc['lag_pct'], '.0f')} | "
                             f"{_f(sc['rmse'])} | {_f(sc['rmse_frac_peak'])} | {_f(sc['in_band'])} | "
                             f"{_f(sc['ceiling']['r']['median'])} | {_f(sc['ceiling']['in_band']['median'])} |")  # fmt: skip
        lines += ["", "| coordinate | muscle share | passive share | limit share | CCI | cancelled N m/kg | "
                  "total/needed | top antagonists (N m/kg) |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for c, mu in run["muscle"].items():
            ant = ", ".join(f"{k} {v:.3f}" for k, v in mu["antagonists"].items())
            lines.append(f"| {c} | {_f(mu['share_muscle'])} | {_f(mu['share_passive'])} | "
                         f"{_f(mu['share_limit'])} | {_f(mu['cci'])} | {_f(mu['mean_cancelled'], '.3f')} | "
                         f"{_f(mu.get('total_over_needed'))} | {ant} |")  # fmt: skip
        lines.append("")
    return "\n".join(lines) + "\n"


def vdz_markdown(rep: dict[str, Any]) -> list[str]:
    """The same-trial table of the groups scored against van der Zee trials (empty without any)."""
    agg = rep["groups"]
    groups = [g for g, v in agg.items() if "vdz_trial:moment:r" in v]
    if not groups:
        return []
    cols = [("vdz_trial:moment:r", "moment r"), ("vdz_trial:moment:rmse", "moment RMSE N m/kg"),
            ("vdz_trial:moment:in_band", "in-band"), ("clip_phase:vdz:moment:r", "r (clip phase)"),
            *((f"vdz_trial:{c}:{m}", f"{c.split('_')[0]} {m}") for c in ("hip_flexion", "knee_angle", "ankle_angle")
              for m in ("r", "rmse")),
            *((f"vdz_trial:grf_{ax}_r:{m}", f"GRF {ax} R {m}") for ax in AXES for m in ("r", "r2")),
            *((f"vdz_trial:grf_{ax}_l:{m}", f"GRF {ax} L {m}") for ax in AXES for m in ("r", "r2")),
            ("vdz_trial:cop_ahead_ankle_r:rmse", "CoP-ankle R RMSE m"),
            ("vdz_trial:cop_ahead_ankle_r:midstance_offset_m", "mid-stance CoP offset R m"),
            ("vdz_trial:cop_ahead_ankle_l:midstance_offset_m", "mid-stance CoP offset L m"),
            ("vdz_trial:stance_fraction_r:model", "stance frac R"),
            ("vdz_trial:stance_fraction_r:plate", "stance frac R (plate)")]  # fmt: skip
    lines = ["", "## Same trial (van der Zee 2022): Visual3D inverse dynamics, belts, stance", "",
             "| group | n | " + " | ".join(c[1] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]  # fmt: skip
    for g in groups:
        v = agg[g]
        n = next(iter(v.values()))["n"]
        cells = [
            f"{_f(v[k]['mean'])} ± {_f(v[k]['sd'])}" if k in v else "n/a"
            for k, _ in cols
        ]
        lines.append(f"| {g} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "Moments: mean over hip flexion, hip adduction, knee and ankle (per-joint columns: "
              "sagittal, RMSE in N m/kg) against the trial's own strides "
              "(Visual3D export). GRF: cycle-mean curves of each foot, model and belt each cut at their "
              "own heel strikes, in body weights. CoP: single-support centre of pressure ahead of the "
              "ankle centre through stance; mid-stance = 25-60 % of stance."]  # fmt: skip
    return lines


def figures(rep: dict[str, Any], curves: dict[str, Any], out: Path) -> None:
    """Group-mean moment and power curves over the reference bands; muscle split."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out.mkdir(parents=True, exist_ok=True)
    x = np.linspace(0, 100, 101)
    groups = list(dict.fromkeys(r["group"] for r in rep["runs"].values()))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ref in curves["refs"]:
        shown = [g for g in groups if not ref.startswith(("camargo_", "vdz_")) or any(
            r["group"] == g and own_key(r) == ref for r in rep["runs"].values())]  # fmt: skip
        fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
        for col, coord in enumerate(HEADLINE):
            for row, kind in enumerate(("moment", "power")):
                ax = axes[row, col]
                band = curves["refs"][ref].get(f"{coord}/{kind}")
                if band is not None:
                    ax.fill_between(
                        x, band["lo"], band["hi"], color="0.85", label=f"{ref} ±2 SD"
                    )
                    ax.plot(x, band["mean"], color="0.3", lw=1.5, label=f"{ref} mean")
                for k, g in enumerate(groups):
                    if g not in shown:
                        continue
                    runs = [n for n, r in rep["runs"].items() if r["group"] == g]
                    cs = np.array([curves["runs"][n][coord][kind] for n in runs])
                    ax.plot(
                        x, cs.mean(0), color=colors[k % len(colors)], lw=1.2, label=g
                    )
                ax.axhline(0, color="0.6", lw=0.5)
                ax.set_title(f"{coord} {kind}", fontsize=9)
                ax.set_ylabel("N m/kg" if kind == "moment" else "W/kg")
        for ax in axes[-1]:
            ax.set_xlabel("% gait cycle (0 = right heel strike)")
        axes[0, 0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / f"kinetics_vs_{ref}.png", dpi=120)
        plt.close(fig)
    fig, axes = plt.subplots(
        len(groups), 4, figsize=(15, 2.6 * len(groups)), sharex=True, squeeze=False
    )
    for gi, g in enumerate(groups):
        runs = [n for n, r in rep["runs"].items() if r["group"] == g]
        cam = curves["refs"][own_key(rep["runs"][runs[0]])]
        for col, coord in enumerate(HEADLINE):
            ax = axes[gi, col]
            for key, color, lab in (("muscle_pos", "tab:red", "muscle +"), ("muscle_neg", "tab:blue", "muscle -"),
                                    ("muscle", "k", "muscle net"), ("passive", "tab:green", "passive"),
                                    ("limit", "tab:purple", "limit")):  # fmt: skip
                cs = np.array([curves["runs"][n][coord][key] for n in runs])
                ax.plot(x, cs.mean(0), color=color, lw=1.0, label=lab)
            m = cam.get(f"{coord}/moment")
            if m is not None:
                ax.plot(
                    x,
                    m["mean"],
                    color="0.5",
                    ls="--",
                    lw=1.2,
                    label="Camargo net"
                    if own_key(rep["runs"][runs[0]]).startswith("camargo_")
                    else "own trial net",
                )
            ax.axhline(0, color="0.6", lw=0.5)
            ax.set_title(f"{g}: {coord}", fontsize=8)
        axes[gi, 0].set_ylabel("N m/kg")
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "muscle_split.png", dpi=110)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--rollout", nargs="+", required=True, type=Path, help="--save-rollout files"
    )
    p.add_argument("--label", nargs="+", default=None, help="one name per rollout")
    p.add_argument(
        "--group", nargs="+", default=None, help="one group per rollout (table rows)"
    )
    p.add_argument(
        "--refs",
        type=Path,
        default=None,
        help="reference-data root (default $MYOSUITE_BIOMECH_REFS)",
    )
    p.add_argument(
        "--skip-s",
        type=float,
        default=1.0,
        help="drop model cycles starting earlier [s]",
    )
    p.add_argument(
        "--lowpass-hz",
        type=float,
        default=6.0,
        help="model moment/velocity low-pass (0: none)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--figure-dir", type=Path, default=None)
    a = p.parse_args(argv)
    a.refs = a.refs or biomech_refs_root()
    for opt in ("label", "group"):
        if getattr(a, opt) and len(getattr(a, opt)) != len(a.rollout):
            p.error(f"--{opt} needs one value per --rollout")
    return a


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    labels = args.label or [p.stem for p in args.rollout]
    groups = dict(zip(labels, args.group or labels))
    analysed, skipped = {}, {}
    for name, path in zip(labels, args.rollout):
        r = load_rollout(path)
        try:
            analysed[name] = (
                r,
                analyse_rollout(r, args),
                analyse_rollout(r, args, "clip"),
            )
        except NoCycleError as e:
            skipped[name] = str(e)
            print(f"skipped {name}: {e}", flush=True)
            continue
        print(f"analysed {name}", flush=True)
    if not analysed:
        raise SystemExit("no rollout has a right gait cycle to score")
    groups = {k: v for k, v in groups.items() if k in analysed}
    vdz = {
        name: vanderzee_trial(str(r["clip"])) for name, (r, _, _) in analysed.items()
    }
    trials = {
        name: camargo_trial(str(r["clip"]))
        for name, (r, _, _) in analysed.items()
        if vdz[name] is None
    }
    speed = float(np.median([a["speed_m_s"] for _, a, _ in analysed.values()]))
    refs = load_references(
        args.refs, speed, list(trials.values()), [v for v in vdz.values() if v]
    )
    rep: dict[str, Any] = {
        "settings": {"skip_s": args.skip_s, "lowpass_hz": args.lowpass_hz, "side": SIDE},
        "conventions": jk.__doc__, "references": {}, "runs": {}, "groups": {},
        "skipped": skipped, "warnings": reference_warnings(refs),
    }  # fmt: skip
    for w in rep["warnings"]:
        print(f"WARNING {w}", flush=True)
    curves: dict[str, Any] = {"refs": {}, "runs": {}}
    for name, ref in refs.items():
        rep["references"][name] = reference_summary(name, ref)
        if name.startswith("camargo_"):
            rep["references"][name]["valid_target"] = not cop_check_failed(ref)
        curves["refs"][name] = {}
        for coord in ref["kc"].coordinates:
            for kind in ("moment", "power"):
                c = reference_curves(ref, kind, coord)
                if len(c) >= 3:
                    b = ec.band(c)
                    curves["refs"][name][f"{coord}/{kind}"] = {
                        "mean": b.mean,
                        "lo": b.lo,
                        "hi": b.hi,
                    }
    heads = {}
    for name, (r, a, ac) in analysed.items():
        is_vdz = vdz[name] is not None
        key = vanderzee_key(vdz[name]) if is_vdz else camargo_key(trials[name])
        own = run_references(refs, key)
        own_name = "vdz_trial" if is_vdz else "camargo_trial"
        run = score_run(a, own)
        clip_run = score_run(ac, {own_name: own[own_name]})
        run["clip_phase"] = {"vs": clip_run["vs"], "work_share": clip_run["work_share"],
                             "n_cycles": len(ac["cycles"])}  # fmt: skip
        run["group"] = groups[name]
        run[own_name] = key
        run["vdz_source" if is_vdz else "camargo_source"] = own[own_name]["kc"].source
        run["policy"] = str(r["policy"])
        run["env_model"] = str(r["env_model"])
        run["checks"] = a["checks"]
        run["gait"] = {
            k: a[k] for k in ("speed_m_s", "stride_s", "leg_length_m", "froude_speed")
        }
        run["gait"]["n_cycles"] = len(a["cycles"])
        cam = own[own_name]["kc"]
        angles = run[
            "angle_check_vs_trial" if is_vdz else "angle_check_vs_camargo"
        ] = {}
        for c in jk.LEG_COORDINATES:
            if c not in cam.coordinates:
                continue
            meas = np.nanmean(cam.channel("angle", c), 0)
            ra, ma = (
                a["coords"][c]["ref_angle"].mean(0),
                a["coords"][c]["angle"].mean(0),
            )
            lag, r_lag = ec.xcorr_lag(ra, meas)
            angles[c] = {
                "clip_r": ec.pearson(ra, meas), "clip_r_at_lag": r_lag, "clip_lag_pct": lag,
                "model_r": ec.pearson(ma, meas),
                "model_rmse_deg": float(np.sqrt(np.mean((ma - meas) ** 2))),
                "clip_rmse_deg": float(np.sqrt(np.mean((ra - meas) ** 2)))}  # fmt: skip
        heads[name] = run["headline"] = headline(run, a)
        run["swing_contacts"] = swing_contact_record(r, args.skip_s)
        for side in "rl":
            for k, _ in SWING_KEYS:
                run["headline"][f"swing_contacts_{side}:{k}"] = run["swing_contacts"][
                    side
                ][k]
        cres = clip_run["vs"][own_name]
        tag = "vdz" if is_vdz else "camargo"
        for kind in ("moment", "power"):
            ks = [f"{c}/{kind}" for c in HEADLINE if f"{c}/{kind}" in cres]
            for m in ("r", "rmse", "in_band"):
                run["headline"][f"clip_phase:{tag}:{kind}:{m}"] = float(
                    np.nanmean([cres[k][m] for k in ks])
                )
        run["headline"]["clip_phase:ankle_A2_peak_w_kg"] = jk.feature_value(
            ac["coords"]["ankle_angle"]["power"].mean(0), jk.POWER_FEATURES["ankle_angle"][0])[0]  # fmt: skip
        each = per_stride_feature(ac["coords"]["ankle_angle"]["power"], A2)
        run["headline"]["clip_phase:ankle_A2_per_stride_w_kg"] = each["mean"]
        run["headline"]["clip_phase:ankle_A2_per_stride_sd_w_kg"] = each["sd"]
        if is_vdz:
            model = model_for(r)[0]
            sig = vdz_trial_signals(r, model, vdz[name], args.refs, args.skip_s)
            run["vdz_trial_signals"] = sig
            run["headline"].update(vdz_headline(sig))
            for c in ("hip_flexion", "knee_angle", "ankle_angle"):
                for m in ("r", "rmse"):
                    run["headline"][f"vdz_trial:{c}:{m}"] = run["vs"]["vdz_trial"][
                        f"{c}/moment"
                    ][m]
            check = vdz_clip_plate_check(model, str(r["clip"]), args.refs)
            run["vdz_clip_consistent"] = check["consistent"]
            run["vdz_clip_check"] = {k: v for k, v in check.items() if k != "curves"}
        else:
            run["camargo_trial_valid_target"] = not cop_check_failed(own[own_name])
            if not run["camargo_trial_valid_target"]:
                run["camargo_invalid_keys"] = sorted(
                    k
                    for k in run["headline"]
                    if k.startswith(("camargo_trial:", "clip_phase:camargo"))
                )
            check = clip_plate_check(model_for(r)[0], str(r["clip"]), args.refs)
            run["camargo_clip_consistent"] = (
                None if check is None else check["consistent"]
            )
            if check is not None:
                run["camargo_clip_check"] = {
                    k: v for k, v in check.items() if k != "curves"
                }
        rep["runs"][name] = run
        curves["runs"][name] = {
            c: {"moment": v["moment"]["net"].mean(0), "power": v["power"].mean(0),
                **{k: v["moment"][k].mean(0) for k in ("muscle", "muscle_pos", "muscle_neg", "passive", "limit")}}
            for c, v in a["coords"].items()}  # fmt: skip
        rep["runs"][name]["curves"] = curves["runs"][name]
    rep["groups"] = aggregate(heads, groups)
    rep["invalid_camargo_groups"] = sorted(
        {
            r["group"]
            for r in rep["runs"].values()
            if r.get("camargo_trial_valid_target") is False
        }
    )
    rep["inconsistent_clip_groups"] = sorted(
        {
            r["group"]
            for r in rep["runs"].values()
            if False in (r.get("camargo_clip_consistent"), r.get("vdz_clip_consistent"))
        }
    )
    rep["population_pushoff"] = population_pushoff_targets(refs)
    rep["population_late_swing"] = population_late_swing(refs)
    rep["reference_curves"] = curves["refs"]
    rep = _jsonable(rep)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1))
    args.out.with_suffix(".md").write_text(markdown(rep))
    if args.figure_dir:
        figures(rep, curves, args.figure_dir)
    print(markdown(rep)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
