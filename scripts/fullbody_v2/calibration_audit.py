#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Audit of the strength calibration: muscle level, joint level and a constrained dry run.

Subcommands (CPU only; outputs JSON to ``--out``):

* ``muscles --body NAME``: what the calibration did to every muscle of one body
  (:func:`myosuite.biomechanics.calibration_audit.audited_bodies`) and the muscle
  quantities against measurements.
* ``joints``: per variant and joint action, the fit before and after calibration
  against its targets and the held-out data (from the variants file), plus the
  moment-arm and operating-length probes behind the large multipliers.
* ``dryrun --tendon rigid|elastic``: joint strength of the uncalibrated v2 body when
  every peak force is measured PCSA x one specific tension per region (fitted, within
  a band), slack shifts zero; per action, model over measured.

Example::

    python scripts/fullbody_v2/calibration_audit.py muscles --body v2_elastic --out OUT
    python scripts/fullbody_v2/calibration_audit.py joints --out OUT
    python scripts/fullbody_v2/calibration_audit.py dryrun --tendon elastic --out OUT
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from myosuite.biomechanics import calibration_audit as ca
from myosuite.biomechanics import cmaes_calibration as cc
from myosuite.biomechanics import cmaes_calibration_refs as refs
from myosuite.biomechanics import trunk_neck_refs as tn
from myosuite.biomechanics import upper_limb_refs as ul
from myosuite.biomechanics.parity_contracts import jsonable
from myosuite.core.fullbody_v2 import strength_variants as sv
from myosuite.core.fullbody_v2.reference_data import biomech_refs_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_strength_variants as msv  # noqa: E402

ACHILLES = ("soleus_r", "gasmed_r", "gaslat_r")
PATELLAR = ("vaslat_r", "vasmed_r", "vasint_r", "recfem_r")
PF_MVC_POSTURE = {"hip_flexion": 0.0, "knee_angle": 0.0, "ankle_angle": 0.0}
KE_MVC_POSTURE = {"hip_flexion": 90.0, "knee_angle": 60.0, "ankle_angle": 0.0}

ARM_PCSA_KEYS = {
    "INFRA+TMIN": ("INFRA", "TMIN"),
    "ECR": ("ECRB", "ECRL"),
    "FCR+PL": ("FCR", "PL"),
}


def _person(body: ca.Body) -> tuple[float, float]:
    if body.variant is None:
        return ul.REF_MASS, ul.REF_HEIGHT
    p = sv.load_strength_variants()["variants"][body.variant]["person"]
    return float(p["mass"]), float(p["height"])


def arm_specific_tension(
    params: dict[str, dict[str, Any]], mass_kg: float
) -> dict[str, dict[str, float]]:
    """Group F0 over Holzbaur 2007b PCSA scaled by body mass (``x m / 69.2 kg``)."""
    out = {}
    s = mass_kg / ul.HOLZBAUR2007B_MASS_KG
    for g, ms in ul.VOLUME_GROUPS.items():
        keys = ARM_PCSA_KEYS.get(g, (g,))
        pcsa = sum(ul.HOLZBAUR2007B_PCSA_CM2[k][0] for k in keys) * s
        f0 = sum(params[m]["f0_n"] for m in ms if m in params)
        out[g] = {"f0_n": f0, "pcsa_cm2": pcsa, "sigma": f0 / pcsa}
    return out


def trunk_specific_tension(model: Any) -> dict[str, dict[str, Any]]:
    """Group F0 over each published PCSA (unscaled, as the trunk checks)."""
    groups = tn.muscle_groups(model)
    out = {}
    for g, rs in tn.PCSA_CM2.items():
        if g not in groups:
            continue
        f0 = groups[g]["force_n"]
        out[g] = {
            "f0_n": f0,
            "fibre_m": groups[g]["fibre_m"],
            "sigma": [f0 / r.mean for r in rs],
            "refs": [(r.source, r.mean, r.sd, r.grade) for r in rs],
        }
    return out


def tendon_summary(model: Any) -> dict[str, Any]:
    """Tendon strain at F0, at MVC and stiffness at F0 of the Achilles and patellar groups."""
    out = {}
    for label, names, posture in (
        ("achilles", ACHILLES, PF_MVC_POSTURE),
        ("patellar", PATELLAR, KE_MVC_POSTURE),
    ):
        st = ca.fibre_state(model, ca.posture_qpos(model, posture), activation=1.0)
        par = ca.muscle_parameters(model)
        out[label] = {
            n: {
                "strain_at_f0": par[n].get("tendon_strain_at_f0"),
                "strain_at_mvc": st[n]["tendon_strain"],
                "mvc_force_n": st[n]["tension_n"],
                "lm_norm_mvc": st[n]["lm_norm"],
                "stiffness_n_per_mm": ca.tendon_stiffness_at_f0(model, n),
            }
            for n in names
        }
    return out


def cmd_muscles(args: argparse.Namespace) -> dict[str, Any]:
    bodies = {b.name: b for b in ca.audited_bodies(sv.strength_variant_names())}
    body = bodies[args.body]
    cfg = ca.body_config(body)
    model = ca.compile_body(body)
    params = ca.muscle_parameters(model)
    mass, height = _person(body)
    try:
        regs = ca.handsfield_regressions(biomech_refs_path(ca.HANDSFIELD_DOCX))
    except FileNotFoundError:
        regs = None
    leg_frac = ca.leg_volume_fractions(params)
    arm_frac = ul.model_volume_fractions(
        ul.muscle_architecture(model, ul.VOLUME_GROUPS_FLAT)
    )
    arm_refs = ul.volume_fraction_refs()
    return {
        "body": body.name,
        "variant": body.variant,
        "control": body.control,
        "person": {"mass": mass, "height": height},
        "model_mass_kg": float(model.body_subtreemass[0]),
        "params": params,
        "knobs": ca.calibration_knobs(cfg, model),
        "groups": {n: list(sv.strength_group(n)) for n in params},
        "leg_volume": ca.leg_volume_check(leg_frac),
        "arm_volume": {
            g: {
                "model_pct": v,
                "refs": [(r.mean, r.sd) for r in arm_refs[g]],
                "pass": ul.within_any(v, arm_refs[g]),
            }
            for g, v in arm_frac.items()
        },
        "leg_sigma": ca.leg_specific_tension(params, mass, height, regs),
        "arm_sigma": arm_specific_tension(params, mass),
        "trunk_sigma": trunk_specific_tension(model),
        "ward_lengths": ca.ward_operating_lengths(model),
        "tendon": tendon_summary(model),
    }


# ------------------------------------------------------------------ joints


def _action_table(per_before: dict, per_after: dict) -> dict[str, dict[str, float]]:
    out = {}
    for k in sorted(set(per_before) | set(per_after)):
        b, a = per_before.get(k, {}), per_after.get(k, {})
        out[k] = {
            "n": b.get("n", a.get("n")),
            "before_signed": b.get("median_signed_rel_err"),
            "after_signed": a.get("median_signed_rel_err"),
            "before_abs": b.get("median_rel_err"),
            "after_abs": a.get("median_rel_err"),
        }
    return out


def joint_fit_tables() -> dict[str, Any]:
    """Per variant: stage-1 fit and held-out tables, wide and calf fits where present."""
    out: dict[str, Any] = {}
    for name, r in sv.load_strength_variants()["variants"].items():
        if sv.is_pcsa_record(r):
            continue
        row: dict[str, Any] = {
            "region_scales": r["region_scales"],
            "group_multipliers": r["group_multipliers"],
            "muscle_multipliers": r.get("muscle_multipliers"),
            "slack_shifts": r.get("slack_shifts"),
            "velocity_factors": r.get("velocity_factors"),
            "passive_strain_shifts": r.get("passive_strain_shifts"),
            "floored_groups": r.get("floored_groups"),
            "unconstrained_groups": r.get("unconstrained_groups"),
            "pinned_parameters": r.get("pinned_parameters"),
        }
        if "fit" in r:
            row["stage1_fit"] = _action_table(
                r["fit"]["per_action_before"], r["fit"]["per_action_after"]
            )
            row["stage1_heldout"] = _action_table(
                r["heldout"]["per_action_before"], r["heldout"]["per_action_after"]
            )
        if "wide_fit" in r:
            w = r["wide_fit"]
            row["wide"] = {
                split: {
                    a: {
                        "before_rms": w["before"][split].get(a, {}).get("rms"),
                        "before_mean": w["before"][split].get(a, {}).get("mean"),
                        "after_rms": w["after"][split].get(a, {}).get("rms"),
                        "after_mean": w["after"][split].get(a, {}).get("mean"),
                        "unit": w["after"][split].get(a, {}).get("unit"),
                        "n": w["after"][split].get(a, {}).get("n"),
                    }
                    for a in sorted(set(w["before"][split]) | set(w["after"][split]))
                }
                for split in ("fit", "heldout")
            }
            row["wide_derived_from"] = w.get("derived_from")
        if "calf_fit" in r:
            row["calf_fit"] = {
                "k_relative_to_parent": r["calf_fit"]["k_relative_to_parent"],
                "model_over_measured": r["calf_fit"]["model_over_measured"],
                "held_out": r["calf_fit"]["held_out"]["summary"],
            }
        out[name] = row
    return out


def target_rows(
    items: list[Any], protocol: Any, ratios: list[float], torque: np.ndarray
) -> list[dict[str, Any]]:
    """Model torque over target at each target (segment torques, transmission removed)."""
    rows = []
    for it, s, r, t in zip(items, protocol.samples, ratios, torque, strict=True):
        target = abs(float(s.torque)) / r
        model_nm = float(s.direction * t / r)
        rows.append(
            {
                "action": it.target.action,
                "angle_deg": it.target.angle_deg,
                "velocity_deg_s": it.target.velocity_deg_s,
                "source": it.source,
                "role": it.role,
                "target_nm": target,
                "model_nm": model_nm,
                "ratio": model_nm / target if target > 0 else float("nan"),
            }
        )
    return rows


def per_target_ratios(
    model: Any, items: list[Any]
) -> tuple[list[dict[str, Any]], Any, np.ndarray, Any, list[float]]:
    """Rows at unit multipliers, the geometry, per-muscle contributions, protocol, ratios."""
    protocol, ratios = refs.normative_protocol(model, [i.target for i in items])
    geom = cc.probe_protocol(model, protocol)
    contrib = ca.torque_contributions(geom)
    rows = target_rows(items, protocol, ratios, contrib.sum(1))
    return rows, geom, contrib, protocol, ratios


def action_ratio_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per action and role: median model/target and its range."""
    per: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        if r["velocity_deg_s"] == 0 and np.isfinite(r["ratio"]) and r["ratio"] > 0:
            per[(r["role"], r["action"])].append(r["ratio"])
    return {
        f"{role}:{a}": {**ca.summarise(v), "n": len(v)}
        for (role, a), v in sorted(per.items())
    }


def group_breakdown(
    geom: Any, contrib: np.ndarray, rows: list[dict[str, Any]], model: Any
) -> dict[str, Any]:
    """For each isometric fit action: per strength group, share of the model torque,
    F0-weighted moment arm [mm] and active force-length factor at the target postures."""
    out: dict[str, Any] = {}
    params = ca.muscle_parameters(model)
    groups = [sv.strength_group(n)[1] for n in geom.names]
    f0 = np.array([params.get(n, {"f0_n": np.nan})["f0_n"] for n in geom.names])
    by_action: dict[str, list[int]] = defaultdict(list)
    for s, r in enumerate(rows):
        if r["role"] == "fit" and r["velocity_deg_s"] == 0:
            by_action[r["action"]].append(s)
    for action, ss in by_action.items():
        d = np.sign(contrib[ss].sum(1, keepdims=True))
        c = contrib[ss] * d
        total = c.sum()
        per: dict[str, dict[str, float]] = {}
        for g in sorted(set(groups)):
            idx = [m for m, gg in enumerate(groups) if gg == g]
            share = c[:, idx].sum() / total
            if share < 0.03:
                continue
            arm = np.abs(geom.arm[np.ix_(ss, idx)])
            w = f0[idx]
            mean_arm = float((arm * w).sum() / (w.sum() * len(ss)))
            fl = c[:, idx].sum(0) / (w * arm.mean(0) * len(ss) + 1e-12)
            per[g] = {
                "share": float(share),
                "arm_mm": 1000 * mean_arm,
                "f0_n": float(w.sum()),
                "effective_fl": float(np.dot(fl, w) / w.sum()),
            }
        out[action] = per
    return out


def cmd_joints(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {"fits": joint_fit_tables()}
    person = msv.PERSONS["ref_male"]
    items = msv.items_for(person)
    bodies = {b.name: b for b in ca.audited_bodies(sv.strength_variant_names())}
    probe = {}
    for name in ("v2_rigid", "v2_elastic", "ref_male_rigid", "default"):
        model = ca.compile_body(bodies[name])
        use = [
            i
            for i in items
            if i.target.velocity_deg_s == 0 or not name.endswith(("elastic", "toe"))
        ]
        rows, geom, contrib, _, _ = per_target_ratios(model, use)
        probe[name] = {
            "summary": action_ratio_summary(rows),
            "groups": group_breakdown(geom, contrib, rows, model),
            "rows": rows,
        }
    out["probe"] = probe
    return out


TORQUE_LOG_SD = 0.2
"""Assumed SD of a joint-strength target in log units (between-study spread of mean
isometric strength, about 20 %)."""

EXPLAIN_ACTIONS = (
    "shoulder_abduction",
    "shoulder_flexion",
    "shoulder_adduction",
    "elbow_extension",
    "elbow_flexion",
    "wrist_extension",
    "wrist_flexion",
    "trunk_extension",
    "trunk_flexion",
    "hip_extension",
    "hip_abduction",
    "hip_adduction",
    "hip_external_rotation",
    "ankle_plantarflexion",
    "knee_extension",
    "knee_flexion",
)


def cmd_explain(args: argparse.Namespace) -> dict[str, Any]:
    """Per-muscle decomposition at the largest target of each action: force, moment
    arm about the coordinate (and about the glenohumeral joint for the shoulder),
    force-length factor and torque share, on v2 elastic and the default."""
    person = msv.PERSONS["ref_male"]
    items = [
        i
        for i in msv.items_for(person)
        if i.role == "fit" and i.target.velocity_deg_s == 0
    ]
    bodies = {b.name: b for b in ca.audited_bodies(sv.strength_variant_names())}
    out: dict[str, Any] = {}
    for name in ("v2_elastic", "default"):
        model = ca.compile_body(bodies[name])
        rows, geom, contrib, protocol, ratios = per_target_ratios(model, items)
        f0 = np.array([ca.fp.peak_isometric_force(model, int(m)) for m in geom.muscles])
        res: dict[str, Any] = {}
        for action in EXPLAIN_ACTIONS:
            idx = [s for s, r in enumerate(rows) if r["action"] == action]
            if not idx:
                continue
            s = max(idx, key=lambda j: rows[j]["target_nm"])
            sample = protocol.samples[s]
            c = contrib[s] * sample.direction / ratios[s]
            arm = geom.arm[s] * sample.direction
            top = np.argsort(-c)[:12]
            entry: dict[str, Any] = {
                "target_nm": rows[s]["target_nm"],
                "model_nm": rows[s]["model_nm"],
                "angle_deg": rows[s]["angle_deg"],
                "source": rows[s]["source"],
                "transmission": ratios[s],
                "muscles": [
                    {
                        "name": geom.names[m],
                        "group": sv.strength_group(geom.names[m])[1],
                        "f0_n": float(f0[m]),
                        "arm_mm": float(1000 * arm[m]),
                        "torque_nm": float(c[m]),
                        "fl": float(c[m] * ratios[s] / (f0[m] * arm[m]))
                        if abs(arm[m]) > 1e-5
                        else float("nan"),
                    }
                    for m in top
                    if c[m] > 0
                ],
            }
            if action.startswith("shoulder"):
                entry["gh_per_coordinate"] = refs.segment_transmission(
                    model, sample, "scapula_r", "humerus_r"
                )
            res[action] = entry
        out[name] = res
    return out


# ------------------------------------------------------------------ dry run


def measured_pcsa(
    model: Any, names: tuple[str, ...], mass: float, height: float, regs: Any
) -> dict[str, tuple[str, float]]:
    """``muscle -> (region, measured PCSA share [cm2])`` for every muscle with a reference.

    Leg: Handsfield regression volume / Ward fibre length, split over a muscle's
    compartments in proportion to the model's F0. Arm: Holzbaur 2007b group PCSA x
    mass / 69.2 kg, split likewise. Trunk: the first published PCSA of each trunk
    group (unscaled), split likewise. Psoas (hip) takes the leg value.
    """
    import re  # noqa: PLC0415

    params = ca.muscle_parameters(model)
    present = set(names)
    out: dict[str, tuple[str, float]] = {}

    def split(region: str, ms: list[str], pcsa: float) -> None:
        ms = [m for m in ms if m in params]
        f = np.array([params[m]["f0_n"] for m in ms])
        for m, w in zip(ms, f / f.sum(), strict=True):
            out[m] = (region, float(pcsa * w))

    sig = ca.leg_specific_tension(params, mass, height, regs)
    for k, ms in ca.LEG_MUSCLES.items():
        if "pcsa_cm2" in sig[k]:
            split("leg", [f"{m}_r" for m in ms], sig[k]["pcsa_cm2"])
    s = mass / ul.HOLZBAUR2007B_MASS_KG
    for g, ms in ul.VOLUME_GROUPS.items():
        keys = ARM_PCSA_KEYS.get(g, (g,))
        split("arm", list(ms), sum(ul.HOLZBAUR2007B_PCSA_CM2[k][0] for k in keys) * s)
    for g, pat in tn.GROUP_PATTERNS.items():
        if g not in tn.PCSA_CM2:
            continue
        rx = re.compile(pat)
        ms = [n for n in params if rx.match(n)]
        if ms:
            split("trunk", ms, tn.PCSA_CM2[g][0].mean)
    for m in list(out):
        if m.endswith("_r") and m[:-2] + "_l" in present:
            out[m[:-2] + "_l"] = out[m]
    return {m: v for m, v in out.items() if m in present}


def constrained_fit(
    contrib: np.ndarray,
    rows: list[dict[str, Any]],
    names: tuple[str, ...],
    f0: np.ndarray,
    pcsa: dict[str, tuple[str, float]],
    band: tuple[float, float],
    group_sd: float,
) -> dict[str, Any]:
    """Fit one specific tension per region (within *band*) and per-group log deviations
    (Gaussian prior ``group_sd``, bounded at 2 ``group_sd``) to the isometric fit targets.

    Muscles without a measured PCSA keep the v2 force times their region's
    ``sigma / sigma_v2`` (median over measured muscles). Objective: squared log
    model/target per sample over :data:`TORQUE_LOG_SD`, each action weighted equally.
    """
    from scipy.optimize import minimize  # noqa: PLC0415

    regions = sorted({r for r, _ in pcsa.values()})
    groups = sorted({sv.strength_group(n)[1] for n in names})
    m_region = [sv.strength_group(n)[0] for n in names]
    m_group = np.array([groups.index(sv.strength_group(n)[1]) for n in names])
    fit = [
        s
        for s, r in enumerate(rows)
        if r["role"] == "fit" and r["velocity_deg_s"] == 0 and r["target_nm"] > 0
    ]
    target = np.array([rows[s]["target_nm"] for s in fit])
    sign = np.array([np.sign(contrib[s].sum()) or 1.0 for s in fit])
    base_ratio = {}
    for reg in regions:
        v = [
            pcsa[n][1] / f0[i]
            for i, n in enumerate(names)
            if n in pcsa and pcsa[n][0] == reg
        ]
        base_ratio[reg] = float(np.median(v))
    per_unit = np.array(
        [
            pcsa[n][1] if n in pcsa else f0[i] * base_ratio.get(m_region[i], 0.0)
            for i, n in enumerate(names)
        ]
    )
    reg_idx = np.array([regions.index(r) if r in regions else -1 for r in m_region])
    actions = [rows[s]["action"] for s in fit]
    w = np.array([1.0 / actions.count(a) for a in actions])

    def k_of(x: np.ndarray) -> np.ndarray:
        sigma = np.exp(x[: len(regions)])
        dev = np.exp(x[len(regions) :])
        sig_m = np.where(reg_idx >= 0, sigma[np.maximum(reg_idx, 0)], 0.0)
        k = per_unit * sig_m * dev[m_group] / f0
        return np.where(reg_idx >= 0, k, 1.0)

    def loss(x: np.ndarray) -> float:
        t = sign * (contrib[fit] @ k_of(x))
        e = np.log(np.maximum(t, 1e-3) / target)
        prior = (
            0.0 if group_sd == 0 else 0.5 * np.sum((x[len(regions) :] / group_sd) ** 2)
        )
        return float(0.5 * np.sum(w * (e / TORQUE_LOG_SD) ** 2) + prior)

    lb = [math.log(band[0])] * len(regions) + [-2 * group_sd] * len(groups)
    ub = [math.log(band[1])] * len(regions) + [2 * group_sd] * len(groups)
    x0 = np.array([math.log(30.0)] * len(regions) + [0.0] * len(groups))
    res = minimize(loss, x0, method="L-BFGS-B", bounds=list(zip(lb, ub, strict=True)))
    k = k_of(res.x)
    return {
        "sigma": dict(
            zip(regions, np.exp(res.x[: len(regions)]).tolist(), strict=True)
        ),
        "group_dev": {
            g: float(v)
            for g, v in zip(groups, np.exp(res.x[len(regions) :]), strict=True)
            if abs(v - 1) > 1e-6
        },
        "at_bound": [
            (regions + groups)[i]
            for i, (x, lo, hi) in enumerate(zip(res.x, lb, ub, strict=True))
            if hi - lo > 1e-9 and (x <= lo + 1e-6 or x >= hi - 1e-6)
        ],
        "k": k,
        "objective": float(res.fun),
    }


def cmd_dryrun(args: argparse.Namespace) -> dict[str, Any]:
    elastic = args.tendon == "elastic"
    body = ca.Body(f"v2_{args.tendon}", None, f"v2_{args.tendon}")
    model = ca.compile_body(body)
    person = msv.PERSONS["ref_male"]
    items = [
        i for i in msv.items_for(person) if i.target.velocity_deg_s == 0 or not elastic
    ]
    rows, geom, contrib, protocol, ratios = per_target_ratios(model, items)
    f0 = np.array([ca.fp.peak_isometric_force(model, int(m)) for m in geom.muscles])
    regs = ca.handsfield_regressions(biomech_refs_path(ca.HANDSFIELD_DOCX))
    pcsa = measured_pcsa(model, geom.names, person.mass, person.height, regs)
    v2_sigma = {n: f0[i] / pcsa[n][1] for i, n in enumerate(geom.names) if n in pcsa}
    out: dict[str, Any] = {
        "body": body.name,
        "uncalibrated": action_ratio_summary(rows),
        "v2_sigma_by_region": {
            reg: ca.summarise([v for n, v in v2_sigma.items() if pcsa[n][0] == reg])
            for reg in ("leg", "arm", "trunk")
        },
        "unmapped_muscles": sorted({ca.base(n) for n in geom.names if n not in pcsa}),
        "runs": {},
    }
    for label, band, gsd in (
        ("one_sigma_free", (2.0, 200.0), 0.0),
        ("one_sigma_band", tuple(ca.SPECIFIC_TENSION_BAND), 0.0),
        ("band_group_sd0.25", tuple(ca.SPECIFIC_TENSION_BAND), 0.25),
        ("persad_band_group_sd0.25", (15.0, 73.0), 0.25),
        ("band_group_sd0.5", tuple(ca.SPECIFIC_TENSION_BAND), 0.5),
    ):
        fit = constrained_fit(contrib, rows, geom.names, f0, pcsa, band, gsd)
        new_rows = target_rows(items, protocol, ratios, contrib @ fit["k"])
        out["runs"][label] = {
            "band": band,
            "group_sd": gsd,
            "sigma": fit["sigma"],
            "group_dev": fit["group_dev"],
            "at_bound": fit["at_bound"],
            "objective": fit["objective"],
            "summary": action_ratio_summary(new_rows),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand and write its JSON."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("muscles")
    m.add_argument("--body", required=True)
    sub.add_parser("joints")
    sub.add_parser("explain")
    d = sub.add_parser("dryrun")
    d.add_argument("--tendon", choices=("rigid", "elastic"), required=True)
    for p in sub.choices.values():
        p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "muscles":
        res, name = cmd_muscles(args), f"muscles_{args.body}.json"
    elif args.cmd == "joints":
        res, name = cmd_joints(args), "joints.json"
    elif args.cmd == "explain":
        res, name = cmd_explain(args), "explain.json"
    else:
        res, name = cmd_dryrun(args), f"dryrun_{args.tendon}.json"
    (args.out / name).write_text(json.dumps(jsonable(res), indent=1))
    print("wrote", args.out / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
