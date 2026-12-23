# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Elastic muscle-tendon units of ``myofullbody_v2`` against ultrasound and tendon data.

Subcommands (each writes ``<out>.json`` and ``<out>.md``, and a figure with ``--figure``):

* ``muscle``: the policy-free muscle-level test. The model's joints follow a reference
  clip; its calf muscles get a measured excitation per gait phase (Hamard 2021 MG and
  LG EMG in fractions of MVC for the gastrocnemii, Gait120 soleus and tibialis
  anterior EMG), multiplied by ``--excitation-scale``, or none (``passive``); the elastic
  muscle model is integrated along the resulting musculotendon lengths
  (:func:`myosuite.biomechanics.fascicle_gait.simulate_mtu`) and the cycle-averaged
  fascicle length, velocity, pennation and tendon strain are compared with Hamard 2021.
* ``bohm``: the soleus driven by Bohm 2023's running MTU length and activation (stance
  of running at 3 m/s and faster), against its fascicle length and velocity.
* ``rollout``: the same measures from saved rollouts
  (``scripts/eval_fullbody_v2_biomech.py --save-rollout``), with checks of the recorded
  pennation, tendon force and fibre velocity against the muscle model.
* ``tendon``: tendon slack length, stiffness and strain at given forces of every
  elastic muscle, against Charles 2019 architecture and published tendon strains.
* ``ta``: tibialis anterior fascicle length and pennation against ankle angle
  (AnkleImage task 3) against the model's isometric equilibrium.

Run it with ``python -I`` from a directory outside the reference data::

    python -I scripts/score_fascicles.py muscle --config default='{"enable_elastic_muscles": true}' \
        --clip <clip.npz> --out muscle

``--config LABEL=JSON`` takes ``FullbodyV2SpecConfig`` fields; the extra key
``"strength_variant"`` builds that variant, and ``"param_overrides"``
(``{field: {muscle: value}}``) changes elastic-muscle parameters in the analysis only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myosuite.biomechanics import emg_cohort as ec  # noqa: E402
from myosuite.biomechanics import fascicle_gait as fg  # noqa: E402
from myosuite.integrations import fascicle_ultrasound as fu  # noqa: E402

CALF = ("gasmed_r", "gaslat_r", "soleus_r", "tibant_r")
HAMARD_MAP = {"MG": "gasmed_r", "LG": "gaslat_r"}
SIM_DT = 0.002
POINTS = 101


# --------------------------------------------------------------------------- model


def build_config(spec: str) -> tuple[str, Any, dict[str, dict[str, float]]]:
    """``LABEL=JSON`` to a label, a ``FullbodyV2SpecConfig`` and parameter overrides."""
    from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant,
    )

    label, _, text = spec.partition("=")
    fields = json.loads(text) if text else {}
    overrides = fields.pop("param_overrides", {})
    variant = fields.pop("strength_variant", None)
    for k, v in list(fields.items()):
        if isinstance(v, list):
            fields[k] = tuple(v)
    cfg = FullbodyV2SpecConfig(**fields)
    if variant:
        cfg = strength_variant(variant, cfg)
    return label, cfg, overrides


def compile_model(cfg: Any) -> Any:
    """Compiled model of *cfg*."""
    from myosuite.core.fullbody_v2.builder import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    return em.compile_spec(build_fullbody_v2_spec(cfg))


def muscle_params(
    model: Any, names: tuple[str, ...], overrides: dict[str, dict[str, float]]
) -> Any:
    """Elastic-muscle parameters of *names*, with *overrides* applied."""
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    ids = [model.actuator(n).id for n in names]
    if not em.elastic_actuator_mask(model)[ids].all():
        raise ValueError(f"not all of {names} are elastic muscles")
    p = em.ElasticMuscleParams.from_model(model, ids)
    for field, per in overrides.items():
        vals = getattr(p, field).copy()
        for m, v in per.items():
            if m in names:
                vals[names.index(m)] = v
        p = p.replace(**{field: vals})
    return p


def mtu_lengths(model: Any, qpos: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """``(T, n)`` actuator (musculotendon) lengths of *names* at each ``qpos`` row."""
    import mujoco  # noqa: PLC0415

    data = mujoco.MjData(model)
    ids = [model.actuator(n).id for n in names]
    out = np.empty((len(qpos), len(ids)))
    for k, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_tendon(model, data)
        mujoco.mj_transmission(model, data)
        out[k] = data.actuator_length[ids]
    return out


def clip_qpos(model: Any, clip: dict[str, Any]) -> np.ndarray:
    """Clip ``qpos`` in the model's coordinate order (joints matched by name)."""
    import mujoco  # noqa: PLC0415

    names = [str(n) for n in clip["joint_names"]]
    src_adr, adr = 0, {}
    for n, t in zip(names, clip["jnt_type"]):
        width = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}
        w = width.get(int(t), 1)
        adr[n] = (src_adr, w)
        src_adr += w
    q = np.tile(model.qpos0, (len(clip["qpos"]), 1))
    for j in range(model.njnt):
        n = model.joint(j).name
        if n in adr:
            a, w = adr[n]
            q[:, model.jnt_qposadr[j] : model.jnt_qposadr[j] + w] = clip["qpos"][
                :, a : a + w
            ]
    return q


# --------------------------------------------------------------------------- data


def refs_root(args: argparse.Namespace) -> Path:
    """Reference-data root."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    return Path(args.refs) if args.refs else biomech_refs_root()


def hamard(root: Path) -> dict[tuple[str, str], fu.HamardCurves]:
    """Hamard 2021 curves."""
    return fu.read_hamard2021(root / "ultrasound/hamard2021/data/JEB_2021/Data.mat")


def gait120_excitation(
    root: Path, stride_s: float, tol_s: float = 0.1
) -> dict[str, np.ndarray]:
    """Population-mean Gait120 soleus and TA envelopes (fraction of normalisation).

    Steps within *tol_s* of the stride time *stride_s*, averaged per subject, then over
    subjects. Returns ``{channel: (101,)}`` for ``SOL`` (mean of SM and SL), ``TA``,
    ``GM`` and ``GL``, plus ``n_subjects``.
    """
    from myosuite.integrations import gait120  # noqa: PLC0415

    st = gait120.read_emg_steps(gait120.dataset_root(root), "LevelWalking")
    ok = np.abs(st.duration_s - stride_s) <= tol_s
    subj = np.unique(st.subject[ok])
    per = np.stack([st.emg[ok & (st.subject == s)].mean(0) for s in subj])
    ch = {c: i for i, c in enumerate(st.muscles)}
    mean = per.mean(0)
    return {
        "SOL": 0.5 * (mean[:, ch["SM"]] + mean[:, ch["SL"]]),
        "TA": mean[:, ch["TA"]],
        "GM": mean[:, ch["GM"]],
        "GL": mean[:, ch["GL"]],
        "n_subjects": np.array(len(subj)),
    }


def clip_events(clip: dict[str, Any]) -> dict[str, Any]:
    """Right heel strikes and toe offs [s] and the clip's speeds from its metadata."""
    meta = json.loads(str(clip["refit_meta"]))
    ev = meta.get("gait_events_s", {})
    res = meta.get("residuals", {})
    return {
        "hs": np.asarray(ev.get("right_heel_strike", []), float),
        "to": np.asarray(ev.get("right_toe_off", []), float),
        "belt_speed_m_s": meta.get("belt_speed_mps"),
        "root_speed_m_s": res.get("root_speed_mps_fitted"),
    }


def phase_of(t: np.ndarray, hs: np.ndarray) -> np.ndarray:
    """Gait phase in ``[0, 1)`` at times *t* from heel strikes *hs* (extrapolated)."""
    stride = float(np.diff(hs).mean())
    knots = np.concatenate([[hs[0] - stride * k for k in range(20, 0, -1)], hs,
                            [hs[-1] + stride * k for k in range(1, 20)]])  # fmt: skip
    i = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, len(knots) - 2)
    return (t - knots[i]) / (knots[i + 1] - knots[i])


# --------------------------------------------------------------------------- measures


def loo_ceiling(curves: np.ndarray, k: float = 2.0) -> dict[str, Any]:
    """Each subject against the others' mean and band: Pearson r, RMSE, in-band."""
    r, rmse, inb = [], [], []
    for s in range(len(curves)):
        b = ec.band(np.delete(curves, s, 0), k)
        r.append(ec.pearson(curves[s], b.mean))
        rmse.append(float(np.sqrt(np.mean((curves[s][:-1] - b.mean[:-1]) ** 2))))
        inb.append(ec.fraction_in_band(curves[s], b))
    return {
        "r": ec.summarize(r),
        "rmse": ec.summarize(rmse),
        "in_band": ec.summarize(inb),
    }


def compare_curve(model: np.ndarray, subjects: np.ndarray) -> dict[str, Any]:
    """Model curve against subject curves (``(S, 101)``): shape, offset, band."""
    b = ec.band(subjects)
    return {
        "r": ec.pearson(model, b.mean),
        "rmse": float(np.sqrt(np.mean((model[:-1] - b.mean[:-1]) ** 2))),
        "mean_offset": float(np.mean(model[:-1] - b.mean[:-1])),
        "in_band": ec.fraction_in_band(model, b),
        "ceiling": loo_ceiling(subjects),
    }


def excursion_stats(model: np.ndarray, subjects: np.ndarray) -> dict[str, Any]:
    """Hamard excursions of the model curve and the subjects' distribution."""
    m = fg.excursion(model)
    subj = [fg.excursion(c) for c in subjects]
    out: dict[str, Any] = {"model": {k: m[k] for k in ("lengthening", "shortening")}}
    for k in ("lengthening", "shortening"):
        v = np.array([s[k] for s in subj])
        out[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                  "min": float(v.min()), "max": float(v.max())}  # fmt: skip
    out["model"]["i_min_pct"] = m["i_min"]
    out["subjects_i_min_pct"] = ec.summarize([s["i_min"] for s in subj])
    return out


def cycle_mean(x: np.ndarray, t: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    """``(101, n)`` cycle mean of a ``(T, n)`` signal."""
    return ec.cycle_curves(x, t, cycles, POINTS).mean(0)


def score_against_hamard(
    s: fg.MtuSeries, names: tuple[str, ...], t: np.ndarray, cycles: np.ndarray,
    ham: dict[tuple[str, str], fu.HamardCurves], stance_frac: float,
) -> dict[str, Any]:  # fmt: skip
    """Fascicle length, velocity and pennation of MG / LG against Hamard level walking."""
    out: dict[str, Any] = {}
    lf = cycle_mean(s.fiber_length * 1e3, t, cycles)
    vf = cycle_mean(s.fiber_velocity * 1e3, t, cycles)
    pen = cycle_mean(np.degrees(s.pennation), t, cycles)
    for key, muscle in HAMARD_MAP.items():
        if muscle not in names:
            continue
        i = names.index(muscle)
        h = ham[(key, "level")]
        rel_model = lf[:, i] / lf[0, i]
        pen_change = pen[:, i] - pen[0, i]
        out[key] = {
            "muscle": muscle,
            "length_mm_at_hs": {"model": float(lf[0, i]),
                                "subjects": ec.summarize(h.length_mm[:, 0])},
            "length_mm_range": {"model": [float(lf[:, i].min()), float(lf[:, i].max())]},
            "length_mm": compare_curve(lf[:, i], h.length_mm),
            "length_rel": compare_curve(rel_model, h.length_rel),
            "excursion_mm": excursion_stats(lf[:, i], h.length_mm),
            "velocity_mm_s": compare_curve(vf[:, i], h.velocity_mm_s),
            "peak_shortening_velocity_mm_s": {
                "model": float(-vf[:, i].min()),
                "subjects": ec.summarize(list(-h.velocity_mm_s.min(1)))},
            "pennation_deg": compare_curve(pen[:, i], h.pennation_deg),
            "pennation_change_deg": compare_curve(pen_change, h.pennation_deg
                                                  - h.pennation_deg[:, :1]),
            "pennation_deg_mean": {"model": float(pen[:-1, i].mean()),
                                   "subjects": ec.summarize(h.pennation_deg[:, :-1].mean(1))},
            "curves": {"model_length_mm": lf[:, i], "model_velocity_mm_s": vf[:, i],
                       "model_pennation_deg": pen[:, i],
                       "data_length_mm_mean": h.length_mm.mean(0),
                       "data_length_mm_sd": h.length_mm.std(0, ddof=1),
                       "data_velocity_mm_s_mean": h.velocity_mm_s.mean(0),
                       "data_pennation_deg_mean": h.pennation_deg.mean(0),
                       "data_pennation_deg_sd": h.pennation_deg.std(0, ddof=1)},
            "stance_fraction_model": stance_frac,
        }  # fmt: skip
    return out


def tendon_summary(
    s: fg.MtuSeries, p: Any, names: tuple[str, ...], t: np.ndarray,
    cycles: np.ndarray, stance: np.ndarray,
) -> dict[str, Any]:  # fmt: skip
    """Per muscle: tendon strain and stretch, tendon share and operating point in stance."""
    op = fg.operating_point(s, p, stance)
    strain = cycle_mean(s.tendon_strain, t, cycles)
    lt = cycle_mean(s.tendon_length * 1e3, t, cycles)
    force = cycle_mean(s.tendon_force, t, cycles)
    along = s.fiber_length * np.cos(s.pennation)
    out = {}
    for i, n in enumerate(names):
        out[n] = {
            "peak_tendon_strain_pct": float(100 * strain[:, i].max()),
            "min_tendon_strain_pct": float(100 * strain[:, i].min()),
            "tendon_stretch_mm": float(lt[:, i].max() - lt[:, i].min()),
            "peak_tendon_force_n": float(force[:, i].max()),
            "peak_force_over_fmax": float(force[:, i].max() / p.f_max[i]),
            "tendon_share_stance": fg.tendon_share(s.mtu_length[:, i], along[:, i], stance),
            "tendon_share_cycle": fg.tendon_share(s.mtu_length[:, i], along[:, i]),
            "mtu_excursion_mm": float(1e3 * np.ptp(cycle_mean(s.mtu_length, t, cycles)[:, i])),
            "fascicle_excursion_mm": float(1e3 * np.ptp(cycle_mean(s.fiber_length, t, cycles)[:, i])),
            **{f"stance_{k}": float(v[i]) for k, v in op.items()},
            "strain_curve_pct": 100 * strain[:, i],
            "activation_curve": cycle_mean(s.activation, t, cycles)[:, i],
            "lm_over_lopt_curve": cycle_mean(s.fiber_length / p.l_opt, t, cycles)[:, i],
        }  # fmt: skip
    return out


# --------------------------------------------------------------------------- muscle


def run_muscle(args: argparse.Namespace) -> dict[str, Any]:
    """The policy-free muscle-level test."""
    from scipy.interpolate import CubicSpline  # noqa: PLC0415

    root = refs_root(args)
    ham = hamard(root)
    with np.load(args.clip, allow_pickle=False) as z:
        clip = {k: z[k] for k in z.files}
    ev = clip_events(clip)
    hs, to = ev["hs"], ev["to"]
    stride = float(np.diff(hs).mean())
    stance_frac = float(
        np.mean([(to[to > h][0] - h) / stride for h in hs[:-1] if (to > h).any()])
    )
    g120 = gait120_excitation(root, stride)
    phase_pts = np.linspace(0.0, 1.0, POINTS)
    pattern = {
        "gasmed_r": ham[("MG", "level")].emg_mvc.mean(0),
        "gaslat_r": ham[("LG", "level")].emg_mvc.mean(0),
        "soleus_r": g120["SOL"],
        "tibant_r": g120["TA"],
    }
    freq = float(clip["frequency"])
    t_clip = np.arange(len(clip["qpos"])) / freq
    t = np.arange(0.0, t_clip[-1], SIM_DT)
    ph = phase_of(t, hs)
    cycles = np.stack([hs[1:-1], hs[2:]], 1)
    stance = np.zeros(len(t), bool)
    for h in hs:
        nxt = to[to > h]
        if len(nxt):
            stance |= (t >= h) & (t < nxt[0])
    rep: dict[str, Any] = {
        "clip": str(args.clip), "clip_speed": {k: ev[k] for k in ("belt_speed_m_s", "root_speed_m_s")},
        "stride_s": stride, "stance_fraction": stance_frac,
        "hamard_speed_m_s": fu.HAMARD_SPEED_M_S,
        "excitation_sources": {"gasmed_r": "Hamard 2021 MG level, mean of 15 (fraction MVC)",
                               "gaslat_r": "Hamard 2021 LG level, mean of 15 (fraction MVC)",
                               "soleus_r": f"Gait120 SM+SL, {int(g120['n_subjects'])} subjects, "
                                           f"stride within 0.1 s of {stride:.2f} s",
                               "tibant_r": "Gait120 TA, same subjects"},
        "excitation_peak": {m: float(v.max()) for m, v in pattern.items()},
        "configs": {},
    }  # fmt: skip
    for spec in args.config:
        label, cfg, overrides = build_config(spec)
        model = compile_model(cfg)
        p = muscle_params(model, CALF, overrides)
        lmt_clip = mtu_lengths(model, clip_qpos(model, clip), CALF)
        lmt = CubicSpline(t_clip, lmt_clip, axis=0)(t)
        rep["configs"][label] = {"params": param_table(p, CALF), "overrides": overrides,
                                 "cases": {}}  # fmt: skip
        for scale in args.excitation_scale:
            u = np.stack([np.interp(ph, phase_pts, pattern[m]) for m in CALF], 1)
            u = np.clip(scale * u, 0.0, 1.0)
            s = fg.simulate_mtu(p, lmt, u, SIM_DT)
            case = f"x{scale:g}" if scale > 0 else "passive"
            rep["configs"][label]["cases"][case] = {
                "hamard": score_against_hamard(s, CALF, t, cycles, ham, stance_frac),
                "muscles": tendon_summary(s, p, CALF, t, cycles, stance),
            }
    return rep


def param_table(p: Any, names: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """Main parameters per muscle (SI units, degrees for pennation)."""
    return {n: {"f_max_n": float(p.f_max[i]), "l_opt_mm": float(1e3 * p.l_opt[i]),
                "l_ts_mm": float(1e3 * p.l_ts[i]), "alpha0_deg": float(np.degrees(p.alpha_0[i])),
                "tendon_strain_at_fmax": float(p.tendon_strain[i]),
                "lts_over_lopt": float(p.l_ts[i] / p.l_opt[i]),
                "rigid": bool(p.rigid[i])}
            for i, n in enumerate(names)}  # fmt: skip


# --------------------------------------------------------------------------- bohm


def run_bohm(args: argparse.Namespace) -> dict[str, Any]:
    """Soleus driven by Bohm 2023's MTU length and activation in running."""
    import mujoco  # noqa: PLC0415

    root = refs_root(args)
    data = fu.read_bohm2023(
        root / "ultrasound/bohm2023_soleus_running/data_Soleusrunning.mat"
    )
    rep: dict[str, Any] = {"note": "MTU length change in units of the soleus optimal "
                           "fascicle length L0, applied to the model's l_opt from the "
                           "model's soleus MTU length at qpos0 (ankle 0) at touchdown; "
                           "Bohm's activation used as excitation", "configs": {}}  # fmt: skip
    names = ("soleus_r",)
    for spec in args.config:
        label, cfg, overrides = build_config(spec)
        model = compile_model(cfg)
        p = muscle_params(model, names, overrides)
        d = mujoco.MjData(model)
        mujoco.mj_forward(model, d)
        l0 = float(d.actuator_length[model.actuator("soleus_r").id])
        res = {}
        for speed in args.speeds:
            b = data[speed]
            mtu = b["mtuLengthNorm"].mean(0)
            act = b["activation"].mean(0)
            dur = args.contact_s.get(speed, 0.3)
            n = len(mtu)
            tt = np.linspace(0, dur, n)
            t = np.arange(0, dur, 0.0005)
            lmt = l0 + (np.interp(t, tt, mtu) - mtu[0]) * p.l_opt[0]
            u = np.clip(np.interp(t, tt, act), 0, 1)[:, None] * args.excitation_scale[0]
            out = {}
            for case, uu in (("active", u), ("passive", 0 * u)):
                s = fg.simulate_mtu(p, lmt[:, None], uu, 0.0005)
                lm = np.interp(tt, t, s.fiber_length[:, 0] / p.l_opt[0])
                v = np.interp(tt, t, s.fiber_velocity[:, 0] / (p.l_opt[0] * p.v_max[0]))
                fl = np.interp(tt, t, s.active_force_length[:, 0])
                fv = np.interp(tt, t, s.force_velocity[:, 0])
                along = s.fiber_length[:, 0] * np.cos(s.pennation[:, 0])
                out[case] = {
                    "lm_over_lopt": compare_curve(lm, b["fascicleLengthNorm"]),
                    "lm_mean": {"model": float(lm.mean()),
                                "subjects": ec.summarize(b["fascicleLengthNorm"].mean(1))},
                    "lm_range": {"model": float(np.ptp(lm)),
                                 "subjects": ec.summarize(np.ptp(b["fascicleLengthNorm"], 1))},
                    "v_over_vmax_mean": {"model": float(v.mean()),
                                         "subjects": ec.summarize(b["fascicleVelocityNorm"].mean(1))},
                    "fl_mean": {"model": float(fl.mean()),
                                "subjects": ec.summarize(b["FLpotential"].mean(1))},
                    "fv_mean": {"model": float(fv.mean()),
                                "subjects": ec.summarize(b["FVpotential"].mean(1))},
                    "tendon_share": fg.tendon_share(s.mtu_length[:, 0], along),
                    "peak_tendon_strain_pct": float(100 * s.tendon_strain.max()),
                    "peak_force_n": float(s.tendon_force.max()),
                    "curves": {"model_lm": lm, "data_lm_mean": b["fascicleLengthNorm"].mean(0),
                               "data_lm_sd": b["fascicleLengthNorm"].std(0, ddof=1)},
                }  # fmt: skip
            res[speed] = {"n_subjects": len(b["mtuLengthNorm"]), "contact_s": dur,
                          "data_mtu_change_l0": float(np.ptp(mtu)), **out}  # fmt: skip
        rep["configs"][label] = {
            "l0_mtu_m": l0,
            "params": param_table(p, names),
            "speeds": res,
        }
    return rep


# --------------------------------------------------------------------------- rollout


def rollout_series(
    r: dict[str, Any], model: Any, names: tuple[str, ...]
) -> tuple[Any, Any, dict]:
    """Series of *names* from a rollout, and the identity checks of its fields."""
    rn = [str(n) for n in r["muscle_names"]]
    idx = [rn.index(n) for n in names]
    p = muscle_params(model, names, {})
    s = fg.series_from_state(p, r["fiber_length"][:, idx], r["mtu_length"][:, idx],
                             r["activation"][:, idx], r["fiber_velocity"][:, idx])  # fmt: skip
    dt = float(r["ctrl_dt"])
    lm = r["fiber_length"][:, idx] / p.l_opt
    fd = np.gradient(r["fiber_length"][:, idx], dt, axis=0)
    checks = {
        "params_match_file": bool(np.allclose(p.l_ts, r["tendon_slack_length"][idx])
                                  and np.allclose(p.l_opt, r["optimal_fiber_length"][idx])),
        "pennation_max_abs_err_deg": float(np.degrees(np.abs(
            r["pennation_angle"][:, idx] - s.pennation).max())),
        "tendon_force_max_abs_err_over_fmax": float((np.abs(
            r["tendon_force"][:, idx] - s.tendon_force) / p.f_max).max()),
        "fiber_velocity_vs_finite_diff_r": [float(np.corrcoef(fd[:, i], s.fiber_velocity[:, i])[0, 1])
                                            for i in range(len(names))],
        "fiber_velocity_vs_finite_diff_rmse_mm_s": [float(1e3 * np.sqrt(np.mean(
            (fd[:, i] - s.fiber_velocity[:, i]) ** 2))) for i in range(len(names))],
        "min_lm_over_lopt": [float(v) for v in lm.min(0)],
        "at_min_fiber_length_fraction": [float(v) for v in (lm <= p.min_fiber_length + 1e-9).mean(0)],
        "tendon_strain_negative_fraction": [float(v) for v in (s.tendon_strain < 0).mean(0)],
    }  # fmt: skip
    return s, p, checks


def run_rollout(args: argparse.Namespace) -> dict[str, Any]:
    """Rollouts against Hamard 2021 and the tendon measures."""
    from myosuite.biomechanics.rollout_record import (  # noqa: PLC0415
        check_body_fields,
        load_rollout,
    )

    ham = hamard(refs_root(args))
    labels = args.label or [Path(f).stem for f in args.rollout]
    rep: dict[str, Any] = {"runs": {}}
    models: dict[str, Any] = {}
    for label, path in zip(labels, args.rollout):
        r = load_rollout(path)
        key = str(r["body_json"])
        if key not in models:
            check_body_fields(json.loads(key), str(path))
            spec = "x=" + key
            models[key] = compile_model(build_config(spec)[1])
        s, p, checks = rollout_series(r, models[key], CALF)
        cyc = np.asarray(r["gait_cycles_r"], float).reshape(-1, 2)
        cyc = cyc[cyc[:, 0] >= args.skip_s]
        t = np.asarray(r["time"], float)
        to = np.asarray(r["toe_off_r"], float)
        stance = np.zeros(len(t), bool)
        fr = []
        for h0, h1 in cyc:
            nxt = to[(to > h0) & (to < h1)]
            if len(nxt):
                stance |= (t >= h0) & (t < nxt[0])
                fr.append((nxt[0] - h0) / (h1 - h0))
        q = r["qpos"]
        fwd = np.asarray(r["forward_axis"])[:2]
        speed = float((q[-1, :2] - q[0, :2]) @ fwd / (t[-1] - t[0]))
        rep["runs"][label] = {
            "path": str(path), "clip": str(r["clip"]), "terminated": bool(r["terminated"]),
            "n_cycles": len(cyc), "stride_s": float(np.diff(cyc, axis=1).mean()) if len(cyc) else None,
            "stance_fraction": float(np.mean(fr)) if fr else None, "root_speed_m_s": speed,
            "checks": checks,
            "hamard": score_against_hamard(s, CALF, t, cyc, ham, float(np.mean(fr)) if fr else float("nan"))
            if len(cyc) else {},
            "muscles": tendon_summary(s, p, CALF, t, cyc, stance) if len(cyc) else {},
        }  # fmt: skip
    return rep


# --------------------------------------------------------------------------- tendon


TENDON_LITERATURE = {
    "achilles_free_tendon_peak_strain_walking_pct": (
        4.6,
        "Lichtwark & Wilson 2006, 5 km/h, free AT, zero = toe-off length",
    ),
    "achilles_free_tendon_peak_strain_running_pct": (
        5.8,
        "Lichtwark & Wilson 2006, 10 km/h",
    ),
    "mg_see_stretch_walking_mm": (
        23.4,
        "Lichtwark & Wilson 2006, 5 km/h, SEE (AT + aponeurosis)",
    ),
    "achilles_stiffness_n_per_mm": (188.0, "Lichtwark & Wilson 2005, hopping, sd 43"),
    "achilles_peak_strain_hopping_pct": (8.3, "Lichtwark & Wilson 2005, sd 2.1"),
    "gm_tendon_aponeurosis_strain_mvc_pct": (
        (5.4, 6.4),
        "Arampatzis et al. 2006, MVC, 3 groups",
    ),
    "ta_tendon_strain_max_stimulation_pct": (2.5, "Maganaris & Paul 1999, sem 0.4"),
}
CHARLES_NAMES = {
    "gasmed_r": "Medial gastrocnemius", "gaslat_r": "Lateral gastrocnemius",
    "soleus_r": "Soleus", "tibant_r": "Tibialis anterior", "edl_r": "Extensor digitorum longus",
    "ehl_r": "Extensor hallucis longus", "recfem_r": "Rectus femoris",
    "vaslat_r": "Vastus lateralis", "vasmed_r": "Vastus medialis",
    "vasint_r": "Vastus intermedius", "bflh_r": "Biceps femoris- long head",
    "semiten_r": "Semitendinosus", "semimem_r": "Semimembranosus",
    "addlong_r": "Adductor longus", "addmagIsch_r": "Adductor magnus",
}  # fmt: skip


def charles2019(root: Path) -> dict[str, dict[str, float]]:
    """Charles 2019 means per muscle (optimal fibre length, belly length, pennation)."""
    import csv  # noqa: PLC0415

    path = root / "muscle_architecture/charles2019/charles2019_architecture_long.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    out: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        d = out.setdefault(r["muscle"], {"lopt": [], "belly": [], "penn": []})
        for k, col in (("lopt", "optimal_fiber_length_mm"), ("belly", "belly_length_mm"),
                       ("penn", "pennation_deg")):  # fmt: skip
            if r[col] not in ("", None):
                d[k].append(float(r[col]))
    return {m: {k: float(np.mean(v)) if v else float("nan") for k, v in d.items()}
            for m, d in out.items()}  # fmt: skip


def run_tendon(args: argparse.Namespace) -> dict[str, Any]:
    """Tendon properties of every elastic muscle."""
    import mujoco  # noqa: PLC0415

    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    root = refs_root(args)
    ch = charles2019(root)
    rep: dict[str, Any] = {"literature": TENDON_LITERATURE, "configs": {}}
    for spec in args.config:
        label, cfg, overrides = build_config(spec)
        model = compile_model(cfg)
        ids = em.elastic_actuator_ids(model)
        names = tuple(model.actuator(i).name for i in ids)
        p = muscle_params(model, names, overrides)
        d = mujoco.MjData(model)
        mujoco.mj_forward(model, d)
        lmt0 = d.actuator_length[ids]
        iso = em.isometric_state(p, lmt0, 0.0)
        rows = {}
        for i, n in enumerate(names):
            k_lin = (
                em.TFL_STIFFNESS_NUMERATOR
                * p.f_max[i]
                / (p.tendon_strain[i] * p.l_ts[i])
            )
            sub = p.select([i])
            row = {
                **param_table(sub, (n,))[n],
                "stiffness_linear_n_per_mm": float(k_lin / 1e3),
                "strain_at_1kn_pct": float(100 * fg.strain_at_force(sub, 1000.0)[0]),
                "strain_at_half_fmax_pct": float(100 * fg.strain_at_force(sub, 0.5 * p.f_max[i])[0]),
                "mtu_length_qpos0_mm": float(1e3 * lmt0[i]),
                "passive_lm_over_lopt_qpos0": float(iso.fiber_length[i]),
            }  # fmt: skip
            c = ch.get(CHARLES_NAMES.get(n, ""), None)
            if c:
                row["charles2019"] = {
                    "lopt_mm": c["lopt"], "belly_mm": c["belly"], "penn_deg": c["penn"],
                    "tendon_estimate_mm": float(1e3 * lmt0[i] - c["belly"]),
                    "tendon_estimate_over_lopt": float((1e3 * lmt0[i] - c["belly"]) / c["lopt"]),
                }  # fmt: skip
            rows[n] = row
        tri = [
            names.index(m) for m in ("gasmed_r", "gaslat_r", "soleus_r") if m in names
        ]
        rep["configs"][label] = {
            "muscles": rows,
            "triceps_surae_linear_stiffness_n_per_mm": float(sum(
                rows[names[i]]["stiffness_linear_n_per_mm"] for i in tri)),
            "triceps_surae_f_max_n": float(p.f_max[tri].sum()),
        }  # fmt: skip
    return rep


# --------------------------------------------------------------------------- ta


def run_ta(args: argparse.Namespace) -> dict[str, Any]:
    """Tibialis anterior length and pennation per degree of dorsiflexion."""
    import mujoco  # noqa: PLC0415

    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    trials = fu.read_ankleimage_ta(refs_root(args) / "ultrasound/ankleimage_sbiad1482")
    fits = []
    for tr in trials:
        ok = np.isfinite(tr.angle_deg) & np.isfinite(tr.pa_deg)
        if ok.sum() < 100 or np.ptp(tr.angle_deg[ok]) < 10:
            continue
        row = {"subject": tr.subject, "trial": tr.trial,
               "angle_range_deg": float(np.ptp(tr.angle_deg[ok])),
               "pa_slope_deg_per_deg": float(np.polyfit(tr.angle_deg[ok], tr.pa_deg[ok], 1)[0]),
               "pa_mean_deg": float(tr.pa_deg[ok].mean())}  # fmt: skip
        fl = tr.fl_mm
        okf = ok & np.isfinite(fl)
        if okf.sum() > 100:
            top = np.isclose(fl, np.nanmax(fl))
            okf &= ~top if top.sum() > 20 else okf
            sl = np.polyfit(tr.angle_deg[okf], fl[okf], 1)
            row["fl_slope_pct_per_deg"] = float(
                100 * sl[0] / np.polyval(sl, tr.angle_deg[okf].min())
            )
            row["fl_plateau_fraction"] = float(top.mean())
        fits.append(row)
    subj = sorted({f["subject"] for f in fits})

    def per_subject(key: str) -> list[float]:
        return [float(np.median([f[key] for f in fits if f["subject"] == s and key in f]))
                for s in subj if any(key in f for f in fits if f["subject"] == s)]  # fmt: skip

    rep: dict[str, Any] = {
        "n_trials": len(fits), "subjects": len(subj),
        "data": {k: {"per_subject": per_subject(k), **ec.summarize(per_subject(k))}
                 for k in ("pa_slope_deg_per_deg", "fl_slope_pct_per_deg", "pa_mean_deg")},
        "configs": {},
    }  # fmt: skip
    angles = np.radians(np.arange(-20.0, 21.0, 2.0))
    for spec in args.config:
        label, cfg, overrides = build_config(spec)
        model = compile_model(cfg)
        p = muscle_params(model, ("tibant_r",), overrides)
        d = mujoco.MjData(model)
        jid = model.jnt_qposadr[model.joint("ankle_angle_r").id]
        aid = model.actuator("tibant_r").id
        lmt = []
        for a in angles:
            d.qpos[:] = model.qpos0
            d.qpos[jid] = a
            mujoco.mj_forward(model, d)
            lmt.append(d.actuator_length[aid])
        lmt = np.array(lmt)
        res = {"mtu_mm_per_deg": float(1e3 * np.polyfit(np.degrees(angles), lmt, 1)[0])}
        for act in args.activations:
            st = [em.isometric_state(p, np.array([x]), act) for x in lmt]
            lf = np.array([s.fiber_length[0] for s in st]) * p.l_opt[0]
            pa = np.degrees([s.pennation[0] for s in st])
            sl = np.polyfit(np.degrees(angles), lf, 1)
            res[f"a{act:g}"] = {
                "fl_slope_pct_per_deg": float(100 * sl[0] / np.polyval(sl, 0.0)),
                "pa_slope_deg_per_deg": float(np.polyfit(np.degrees(angles), pa, 1)[0]),
                "pa_at_0_deg": float(pa[len(pa) // 2]),
                "lm_over_lopt_range": [float(lf.min() / p.l_opt[0]), float(lf.max() / p.l_opt[0])],
            }  # fmt: skip
        rep["configs"][label] = res
    return rep


# --------------------------------------------------------------------------- output


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _strip_curves(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _strip_curves(v) for k, v in x.items()
                if k != "curves" and not k.endswith("_curve")}  # fmt: skip
    return x


def markdown(rep: dict[str, Any], command: str) -> str:
    """A compact Markdown dump (curves dropped)."""
    body = json.dumps(_strip_curves(rep), indent=1)
    return f"# score_fascicles {command}\n\n```json\n{body}\n```\n"


def figure(rep: dict[str, Any], path: Path, command: str) -> None:
    """Model and data curves of the ``muscle`` / ``rollout`` / ``bohm`` reports."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    x = np.arange(POINTS)
    if command == "bohm":
        cfgs = rep["configs"]
        fig, axes = plt.subplots(1, len(next(iter(cfgs.values()))["speeds"]), figsize=(12, 3.5),
                                 squeeze=False)  # fmt: skip
        for j, sp in enumerate(next(iter(cfgs.values()))["speeds"]):
            ax = axes[0, j]
            first = next(iter(cfgs.values()))["speeds"][sp]["active"]["curves"]
            m, sd = np.array(first["data_lm_mean"]), np.array(first["data_lm_sd"])
            ax.fill_between(
                x, m - 2 * sd, m + 2 * sd, color="0.85", label="Bohm 2023 ±2 SD"
            )
            ax.plot(x, m, "k", lw=2)
            for label, c in cfgs.items():
                ax.plot(x, c["speeds"][sp]["active"]["curves"]["model_lm"], label=label)
            ax.set_title(sp)
            ax.set_xlabel("% stance")
        axes[0, 0].set_ylabel("soleus fascicle / optimal length")
        axes[0, 0].legend(fontsize=7)
    else:
        entries = []
        if command == "muscle":
            for label, c in rep["configs"].items():
                for case, v in c["cases"].items():
                    entries.append((f"{label} {case}", v))
        else:
            entries = [(k, v) for k, v in rep["runs"].items() if v.get("hamard")]
        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        for r, key in enumerate(("MG", "LG")):
            if not entries or key not in entries[0][1]["hamard"]:
                continue
            c0 = entries[0][1]["hamard"][key]["curves"]
            for col, (mk, dk, sdk, unit) in enumerate((
                ("model_length_mm", "data_length_mm_mean", "data_length_mm_sd", "length mm"),
                ("model_velocity_mm_s", "data_velocity_mm_s_mean", None, "velocity mm/s"),
                ("model_pennation_deg", "data_pennation_deg_mean", "data_pennation_deg_sd", "pennation deg"),
            )):  # fmt: skip
                ax = axes[r, col]
                m = np.array(c0[dk])
                if sdk:
                    sd = np.array(c0[sdk])
                    ax.fill_between(x, m - 2 * sd, m + 2 * sd, color="0.85")
                ax.plot(x, m, "k", lw=2, label="Hamard 2021")
                for name, v in entries:
                    ax.plot(x, v["hamard"][key]["curves"][mk], lw=1, label=name)
                ax.set_title(f"{key} {unit}")
                ax.set_xlabel("% gait cycle")
        axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("muscle", "bohm", "rollout", "tendon", "ta"))
    ap.add_argument("--config", nargs="+", default=['default={"enable_elastic_muscles": true}'],
                    help="LABEL=JSON body configs")  # fmt: skip
    ap.add_argument("--clip", type=Path, help="reference clip (muscle)")
    ap.add_argument("--excitation-scale", type=float, nargs="+", default=[1.0, 0.0])
    ap.add_argument("--speeds", nargs="+", default=["run3", "run4", "run5"])
    ap.add_argument(
        "--contact-s",
        type=json.loads,
        default={},
        help='JSON {"run3": 0.3}; default from the xlsx is not read: 0.3 s',
    )
    ap.add_argument("--activations", type=float, nargs="+", default=[0.0, 0.3])
    ap.add_argument("--rollout", nargs="+", type=Path, default=[])
    ap.add_argument("--label", nargs="+", default=None)
    ap.add_argument("--skip-s", type=float, default=1.0)
    ap.add_argument("--refs", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True, help="output stem")
    ap.add_argument("--figure", action="store_true")
    a = ap.parse_args(argv)
    if a.command == "muscle" and a.clip is None:
        ap.error("muscle needs --clip")
    return a


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    run = {"muscle": run_muscle, "bohm": run_bohm, "rollout": run_rollout,
           "tendon": run_tendon, "ta": run_ta}[args.command]  # fmt: skip
    rep = _jsonable(run(args))
    rep["command"] = " ".join(re.sub(r"\s+", " ", a) for a in sys.argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    md = markdown(rep, args.command)
    args.out.with_suffix(".md").write_text(md)
    if args.figure and args.command in ("muscle", "rollout", "bohm"):
        figure(rep, args.out.with_suffix(".png"), args.command)
    print(md[:20000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
