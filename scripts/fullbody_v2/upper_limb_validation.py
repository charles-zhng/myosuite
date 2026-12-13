# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Shoulder, arm and hand of ``myofullbody_v2`` against measured human data.

Writes ``upper_limb.json`` and ``upper_limb.md`` (one table per check) to ``--out``.
Bodies: ``calf_elastic_toe`` (``ref_male_calf_elastic`` with the toe fixes) and,
for comparison, the uncalibrated default v2. See
:mod:`myosuite.biomechanics.upper_limb_refs` for the references and grading.

Example::

    python scripts/fullbody_v2/upper_limb_validation.py --out /tmp/upper_limb
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.biomechanics import upper_limb_refs as ul
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.strength_variants import strength_variant


def calf_config(**changes: Any) -> FullbodyV2SpecConfig:
    """``myofullbody_v2_calf_elastic_toe`` (with *changes*)."""
    cfg = dataclasses.replace(
        strength_variant("ref_male_calf_elastic"),
        fix_toe_range=True,
        fix_windlass_pulley=True,
    )
    return dataclasses.replace(cfg, **changes)


BODIES = {
    "calf_elastic_toe": calf_config,
    "v2_default": FullbodyV2SpecConfig,
}


def compile_cfg(cfg: FullbodyV2SpecConfig) -> mujoco.MjModel:
    return build_fullbody_v2_spec(cfg).compile()


def architecture(model: mujoco.MjModel) -> dict[str, Any]:
    arch = ul.muscle_architecture(model, ul.VOLUME_GROUPS_FLAT)
    frac = ul.model_volume_fractions(arch)
    refs = ul.volume_fraction_refs()
    rows = {}
    for g, v in frac.items():
        r = refs[g]
        rows[g] = {
            "model_pct": v,
            "refs": [dataclasses.asdict(x) for x in r],
            "gating": ul.agree(r),
            "pass": ul.within_any(v, r),
        }
    # implied specific tension against Holzbaur 2007b PCSA scaled to the reference mass
    k = ul.REF_MASS / ul.HOLZBAUR2007B_MASS_KG
    hol = {
        "INFRA": ("INFSP",),
        "TMIN": ("TMIN",),
        "ECRB": ("ECRB",),
        "ECRL": ("ECRL",),
        "FCR": ("FCR",),
        "PL": ("PL",),
    }
    sigma = {}
    for g, (pcsa, sd) in ul.HOLZBAUR2007B_PCSA_CM2.items():
        ms = hol.get(g, ul.VOLUME_GROUPS.get(g))
        f0 = sum(arch[m]["f0_n"] for m in ms)
        sigma[g] = {
            "f0_n": f0,
            "pcsa_cm2_scaled": pcsa * k,
            "sigma_n_cm2": f0 / (pcsa * k),
        }
    fibre = {}
    for m, (mean, sd) in ul.MURRAY2000_FIBRE_CM.items():
        ref = [
            ul.Measurement(mean, sd, ul.MURRAY2000, "10 cadaver arms"),
            ul.Measurement(
                ul.AN1981_FIBRE_CM[m],
                float("nan"),
                "An et al. 1981 via Murray 2000 Table 3",
                "4 cadavers",
            ),
        ]
        v = 100 * arch[m]["l_opt_m"]
        fibre[m] = {
            "model_cm": v,
            "refs": [dataclasses.asdict(x) for x in ref],
            "gating": ref[0].band()[0] <= ref[1].mean <= ref[0].band()[1],
            "pass": ref[0].band()[0] <= v <= ref[0].band()[1],
        }
    return {
        "muscles": arch,
        "volume_fraction": rows,
        "specific_tension": sigma,
        "fibre_length": fibre,
    }


def elbow_arms(model: mujoco.MjModel) -> dict[str, Any]:
    angles = np.arange(0.0, 131.0, 1.0)
    out = {}
    for meas, ms in ul.ELBOW_ARM_MUSCLES.items():
        r = ul.moment_arms(
            model,
            ms,
            "elbow_flexion_r",
            angles,
            {"pro_sup_r": 0.0, "shoulder_elv_r": 0.0},
        ).mean(axis=1)
        sign = -1.0 if meas == "TRI" else 1.0
        i = int(np.argmax(sign * r))
        mean, sd, peak_ang, ang_range = ul.MURRAY2002_PEAK_ARM[meas]
        ref = ul.Measurement(mean, sd, ul.MURRAY2002, "10 cadaver arms")
        out[meas] = {
            "model_peak_mm": float(sign * r[i]),
            "model_peak_angle_deg": float(angles[i]),
            "ref": dataclasses.asdict(ref),
            "ref_peak_angle_deg": peak_ang,
            "ref_angle_range_deg": ang_range,
            "pass_peak": ul.within_any(float(sign * r[i]), [ref]),
            "pass_angle": ang_range[0] <= angles[i] <= ang_range[1],
            "curve_mm": (sign * r).round(2).tolist(),
        }
    return out


def wrist_arms(model: mujoco.MjModel) -> dict[str, Any]:
    pose = {"pro_sup_r": 0.0, "elbow_flexion_r": 90.0}
    ms = list(ul.WRIST_ARM_NEUTRAL_MM)
    flex = ul.moment_arms(model, ms, "flexion_r", [0.0], pose)[0]
    dev = ul.moment_arms(model, ms, "deviation_r", [0.0], pose)[0]
    out = {}
    tol = ul.WRIST_ARM_TOLERANCE_MM
    for i, m in enumerate(ms):
        vals = {"flex": float(flex[i]), "ulnar": float(-dev[i])}
        row = {"model_mm": vals}
        for ax in ("flex", "ulnar"):
            refs = [v[ax] for v in ul.WRIST_ARM_NEUTRAL_MM[m].values()]
            lo, hi = min(refs) - tol, max(refs) + tol
            row[ax] = {
                "refs_mm": refs,
                "band_mm": (lo, hi),
                "gating": len(refs) >= 2 and max(refs) - min(refs) <= 2 * tol,
                "pass": lo <= vals[ax] <= hi,
            }
        out[m] = row
    return out


def shoulder_signs(model: mujoco.MjModel) -> dict[str, Any]:
    angles = np.arange(30.0, 91.0, 10.0)
    out = {}
    for plane, signs in ul.ACKLAND2008_SIGNS.items():
        elv = 0.0 if plane == "abduction" else 90.0
        ms = list(signs)
        r = ul.moment_arms(model, ms, "shoulder_elv_r", angles, {"elv_angle_r": elv})
        for i, m in enumerate(ms):
            mean = float(r[:, i].mean())
            out[f"{plane}/{m}"] = {
                "model_mean_mm": mean,
                "model_range_mm": (float(r[:, i].min()), float(r[:, i].max())),
                "expected_sign": signs[m],
                "pass": np.sign(mean) == signs[m],
            }
    return out


def strength(model: mujoco.MjModel) -> dict[str, Any]:
    out = {}
    for c in ul.STRENGTH_CHECKS:
        meas = ul.strength_measurement(c)
        xs = (
            np.arange(c.peak_over_deg[0], c.peak_over_deg[1] + 0.1, 5.0)
            if c.peak_over_deg
            else [c.angle_deg]
        )
        tot = max(ul.isometric_moment(model, c.action, x, c.posture_deg) for x in xs)
        act = max(
            ul.isometric_moment(model, c.action, x, c.posture_deg, measure="active")
            for x in xs
        )
        out[c.key] = {
            "model_total_nm": tot,
            "model_active_nm": act,
            "ref": dataclasses.asdict(meas),
            "role": c.role,
            "ratio": tot / meas.mean,
            "within_2sd": ul.within_any(tot, [meas]),
        }
    pairs = {}
    for action, keys in ul.STRENGTH_PAIRS.items():
        refs = [ul.Measurement(**out[k]["ref"]) for k in keys]
        vals = [out[k]["model_total_nm"] for k in keys]
        pairs[action] = {
            "gating": ul.agree(refs),
            "model_nm": vals,
            "pass": any(ul.within_any(v, [r]) for v, r in zip(vals, refs, strict=True)),
        }
    curves = {}
    # Aronis 2026: shoulder flexion 90-160 deg, standing, straight arm
    ang = np.arange(90.0, 161.0, 10.0)
    t = [
        ul.isometric_moment(
            model, "shoulder_flexion", a, {"elbow_flexion": 0.0, "pro_sup": 0.0}
        )
        for a in ang
    ]
    rows = [
        r for r in ul.strength_rows("aronis2026_shoulder_flexion") if r["sex"] == "M"
    ]
    meas = [
        float(r["torque_nm"])
        * ul.REF_MASS
        * ul.REF_HEIGHT
        / (float(r["mean_mass_kg"]) * float(r["mean_height_m"]))
        for r in rows
    ]
    curves["shoulder_flexion_aronis"] = {
        "angle_deg": ang.tolist(),
        "model_nm": t,
        "measured_nm": meas,
        "model_rel": (np.array(t) / max(t)).tolist(),
        "measured_rel": (np.array(meas) / max(meas)).tolist(),
    }
    # Chen 2026: elbow flexion by angle x forearm (relative effects)
    grid = {}
    for fore, ps in (("pronation", 90.0), ("neutral", 0.0), ("supination", -90.0)):
        grid[fore] = [
            ul.isometric_moment(
                model, "elbow_flexion", a, {"shoulder_elv": 0.0, "pro_sup": ps}
            )
            for a in (60, 75, 90, 105)
        ]
    rows = [r for r in ul.strength_rows("chen2026_elbow_flexion") if r["sex"] == "M"]
    ch = {}
    for r in rows:
        fore = next(
            f
            for f in ("pronation", "neutral", "supination")
            if f in r["posture"].split("forearm in")[-1]
        )
        ch.setdefault(fore, {})[float(r["tested_angle_deg"])] = float(r["torque_nm"])
    curves["elbow_flexion_chen"] = {
        "angles_deg": [60, 75, 90, 105],
        "model_nm": grid,
        "measured_median_nm": {
            f: [ch[f][a] for a in (60.0, 75.0, 90.0, 105.0)] for f in ch
        },
    }
    # Delp 1996: wrist flexion and extension against angle (digitised)
    for act in ("wrist_flexion", "wrist_extension"):
        rows = [
            r
            for r in ul.strength_rows("delp1996_wrist")
            if r["joint_action"] == act and r["status"] == "unverified"
        ]
        a = [float(r["tested_angle_deg"]) for r in rows]
        lo, hi = -45.0, 45.0
        model_t = [
            ul.isometric_moment(model, act, x, {**ul.DELP_POSTURE, "pro_sup": -90.0})
            if lo <= x <= hi
            else float("nan")
            for x in a
        ]
        curves[f"{act}_delp"] = {
            "angle_deg": a,
            "measured_nm": [
                float(r["torque_nm"]) * ul.REF_MASS * ul.REF_HEIGHT / (81.6 * 1.778)
                for r in rows
            ],
            "model_nm": model_t,
        }
    # Peleg 2025 concentric 90 deg/s (independent of the calibration): peak over the test range
    conc = {}
    for act, src, span, pose in (
        ("wrist_flexion", "peleg2025_wrist_isokinetic", (-5.0, 40.0), ul.PELEG_POSTURE),
        (
            "wrist_extension",
            "peleg2025_wrist_isokinetic",
            (-5.0, 40.0),
            ul.PELEG_POSTURE,
        ),
        # deviation in the model's radial+ coordinate: 40 deg ulnar to 5 deg radial
        (
            "wrist_ulnar_deviation",
            "peleg2025_wrist_isokinetic",
            (-40.0, 5.0),
            ul.PELEG_POSTURE,
        ),
        (
            "wrist_radial_deviation",
            "peleg2025_wrist_isokinetic",
            (-40.0, 5.0),
            ul.PELEG_POSTURE,
        ),
    ):
        r = next(
            r
            for r in ul.strength_rows(src)
            if r["joint_action"] == act
            and r["sex"] == "M"
            and r["contraction"] == "concentric"
        )
        k = (
            ul.REF_MASS
            * ul.REF_HEIGHT
            / (float(r["mean_mass_kg"]) * float(r["mean_height_m"]))
        )
        stem = "flexion" if "flexion" in act or "extension" in act else "deviation"
        lim = np.degrees(model.jnt_range[model.joint(f"{stem}_r").id])
        xs = [
            float(x)
            for x in np.arange(span[0], span[1] + 0.1, 5.0)
            if lim[0] - 1e-6 <= x <= lim[1] + 1e-6
        ]
        vals = [
            ul.isometric_moment(model, act, x, pose, velocity_deg_s=90.0) for x in xs
        ]
        conc[f"{act}/peleg"] = {
            "measured_nm": float(r["torque_nm"]) * k,
            "measured_sd_nm": float(r["torque_sd_nm"]) * k,
            "model_peak_nm": max(vals),
            "model_angles_deg": xs,
            "model_span_reachable_deg": (min(xs), max(xs)),
        }
    return {"isometric": out, "pairs": pairs, "curves": curves, "concentric": conc}


def rom(model: mujoco.MjModel) -> dict[str, Any]:
    out = {}
    for act, refs in ul.ROM_REFS.items():
        lim = ul.joint_limit_deg(model, act)
        need = max(r.mean for r in refs)
        out[act] = {
            "model_limit_deg": lim,
            "reached_by_subjects_deg": [dataclasses.asdict(r) for r in refs],
            "gating": len(refs) >= 2,
            "pass": lim >= min(r.mean for r in refs) - 2.0,
            "deficit_deg": need - lim,
        }
    return out


def passive_wrist(model: mujoco.MjModel) -> dict[str, Any]:
    from myosuite.biomechanics import joint_moment_curves as jmc

    cond = jmc.Condition.make(
        "passive",
        "flexion",
        {
            "elv_angle": 0.0,
            "shoulder_elv": 90.0,
            "elbow_flexion": 90.0,
            "pro_sup": -90.0,
        },
    )
    a = np.arange(-45.0, 45.1, 15.0)
    t = jmc.condition_torque(model, cond, a)
    cond_d = jmc.Condition.make(
        "passive",
        "deviation",
        {"elv_angle": 0.0, "shoulder_elv": 90.0, "elbow_flexion": 90.0, "pro_sup": 0.0},
    )
    lim = np.degrees(model.jnt_range[model.joint("deviation_r").id])
    ad = np.linspace(lim[0], lim[1], 7)
    td = jmc.condition_torque(model, cond_d, ad)
    return {
        "flexion_angle_deg": a.tolist(),
        "flexion_passive_nm": t.tolist(),
        "deviation_angle_deg": ad.tolist(),
        "deviation_passive_nm": td.tolist(),
        "delp1996": "about 0 N m over the central 150 deg of flexion-extension; 0.5 N m at 90 deg flexion, "
        "1.2 N m at 90 deg extension; deviation about 0 except 0.9 N m at full ulnar (10 men, text only)",
    }


def passive_shoulder(model: mujoco.MjModel) -> dict[str, Any]:
    from myosuite.biomechanics import joint_moment_curves as jmc

    out = {}
    for name, joint, pose, angles in (
        (
            "rotation@abd0",
            "shoulder_rot",
            {"elv_angle": 0.0, "shoulder_elv": 10.0, "elbow_flexion": 90.0},
            np.arange(-90.0, 121.0, 15.0),
        ),
        (
            "rotation@abd90",
            "shoulder_rot",
            {"elv_angle": 0.0, "shoulder_elv": 90.0, "elbow_flexion": 90.0},
            np.arange(-90.0, 121.0, 15.0),
        ),
        (
            "elevation@abd_plane",
            "shoulder_elv",
            {"elv_angle": 0.0},
            np.arange(0.0, 181.0, 15.0),
        ),
        (
            "elbow",
            "elbow_flexion",
            {"shoulder_elv": 0.0, "pro_sup": 0.0},
            np.arange(0.0, 131.0, 10.0),
        ),
    ):
        cond = jmc.Condition.make("passive", joint, pose)
        out[name] = {
            "angle_deg": angles.tolist(),
            "passive_nm": jmc.condition_torque(model, cond, angles).tolist(),
        }
    return out


def rhythm(model: mujoco.MjModel) -> dict[str, Any]:
    from myosuite.core.fullbody_v2 import scapula_glide as sg
    from myosuite.core.fullbody_v2.data.scapula_params import load_scapula_params
    from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

    d = mujoco.MjData(model)
    c = JointCouplings.from_model(model)
    out = []
    for elv in (15.0, 30.0, 60.0, 90.0, 120.0, 150.0):
        q = model.qpos0.copy()
        q[model.joint("shoulder_elv_r").qposadr[0]] = math.radians(elv)
        q[model.joint("elv_angle_r").qposadr[0]] = 0.62
        project_joint_couplings(c, q)
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        ang = sg.isb_scapula_angles(sg.landmarks_in_torso(model, d, "r"))
        rt = d.xmat[model.body("torso").id].reshape(3, 3)
        rh = d.xmat[model.body("humerus_r").id].reshape(3, 3)
        axis = rt.T @ rh @ np.array([0.0, 1.0, 0.0])
        ht = math.degrees(math.acos(np.clip(axis[1], -1.0, 1.0)))
        out.append(
            {
                "shoulder_elv_deg": elv,
                "humerothoracic_elevation_deg": ht,
                "scapula_ir_ur_pt_deg": ang.tolist(),
            }
        )
    ref = load_scapula_params().reference
    ur = [o["scapula_ir_ur_pt_deg"][1] for o in out]
    ht = [o["humerothoracic_elevation_deg"] for o in out]
    i0, i1 = 0, 4  # 15 -> 120 deg
    st = ur[i1] - ur[i0]
    gh = (ht[i1] - ht[i0]) - st
    lud = ref["ludewig2009_range"]["value"][1]
    return {
        "samples": out,
        "model_upward_rotation_change_deg": st,
        "model_gh_st_ratio": gh / st,
        "ludewig_upward_rotation_15_120_deg": lud,
        "ludewig_gh_st_ratio": (105.0 - (lud[1] - lud[0])) / (lud[1] - lud[0]),
        "mcclure2001": ref["mcclure2001_change"],
    }


def segments(model: mujoco.MjModel) -> dict[str, Any]:
    seg = ul.segment_inertia(model)
    out = {"segments": seg}
    for s, pct in ul.DE_LEVA_MASS_PCT.items():
        v = seg[s]["mass_pct"]
        out[f"mass/{s}"] = {
            "model_pct": v,
            "de_leva_pct": pct,
            "pass": abs(v / pct - 1) <= ul.SEGMENT_MASS_TOLERANCE,
        }
    for s, pct in ul.DE_LEVA_COM_PCT.items():
        v = seg[s]["com_pct"]
        out[f"com/{s}"] = {
            "model_pct": v,
            "de_leva_pct": pct,
            "pass": abs(v - pct) <= ul.SEGMENT_COM_TOLERANCE_PCT,
        }
    for b, refs in ul.BONE_LENGTH_CM.items():
        try:
            v = 100 * ul.bone_length(model, b)
        except LookupError as e:
            out[f"bone/{b}"] = {"error": str(e)}
            continue
        out[f"bone/{b}"] = {
            "model_cm": v,
            "refs": [dataclasses.asdict(r) for r in refs],
            "gating": ul.agree(refs),
            "pass": ul.within_any(v, refs),
        }
    return out


GH_POSTURES = {
    "abduction90": {
        "elv_angle": 0.0,
        "shoulder_elv": 90.0,
        "elbow_flexion": 0.0,
        "pro_sup": 0.0,
    },
    "flexion90": {
        "elv_angle": 90.0,
        "shoulder_elv": 90.0,
        "elbow_flexion": 0.0,
        "pro_sup": 0.0,
    },
    "abduction45": {
        "elv_angle": 0.0,
        "shoulder_elv": 45.0,
        "elbow_flexion": 0.0,
        "pro_sup": 0.0,
    },
}


def rigid_twin_mismatch(model: mujoco.MjModel, twin: mujoco.MjModel) -> list[str]:
    """Right-arm muscles whose force parameters differ between the body and its twin."""
    arm = [m for ms in ul.VOLUME_GROUPS.values() for m in ms]
    bad = []
    for m in arm:
        a, b = model.actuator(m), twin.actuator(m)
        if not (
            np.allclose(a.gainprm, b.gainprm)
            and np.allclose(a.biasprm, b.biasprm)
            and np.allclose(a.lengthrange, b.lengthrange)
        ):
            bad.append(m)
    return bad


def gh_loads(ligaments: bool, reference: mujoco.MjModel) -> dict[str, Any]:
    # static optimisation needs rigid tendons; the leg-only passive strain shifts go
    # too, and the windlass pulley needs the plantar-fascia ligament
    cfg = calf_config(
        enable_elastic_muscles=False,
        passive_strain_shifts=None,
        enable_jrf_sensors=True,
        jrf_sensor_groups=("joint_loads",),
        enable_ligaments=ligaments,
        fix_windlass_pulley=ligaments,
    )
    model = compile_cfg(cfg)
    out: dict[str, Any] = {
        "arm_parameter_mismatch": rigid_twin_mismatch(reference, model)
    }
    for name, pose in GH_POSTURES.items():
        for kg in (0.0, 2.0):
            out[f"{name}/{kg:g}kg"] = ul.glenohumeral_load(model, pose, hand_load_kg=kg)
    return out


def grip() -> dict[str, Any]:
    from myosuite.biomechanics import hand_strength as hs
    from myosuite.core.fullbody_v2.strength_variants import base_body

    cfg = strength_variant(
        "ref_male_calf_elastic",
        dataclasses.replace(base_body("v2", True), enable_fingers=True),
    )
    cfg = dataclasses.replace(cfg, fix_toe_range=True, fix_windlass_pulley=True)
    rep = hs.strength_report(cfg)
    rep.pop("grip_result", None)
    rep.pop("pinch_result", None)
    return rep


def _f(x: Any, nd: int = 1) -> str:
    if isinstance(x, bool) or x is None:
        return str(x)
    if isinstance(x, (int, float)):
        return "nan" if math.isnan(x) else f"{x:.{nd}f}"
    return str(x)


def _ref(r: dict[str, Any], nd: int = 1) -> str:
    sd = "" if math.isnan(r["sd"]) else f" ± {_f(r['sd'], nd)}"
    return f"{_f(r['mean'], nd)}{sd} ({r['source'][:48]}; {r['sample'][:40]})"


def _table(head: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += [
        "| " + " | ".join(_f(c) if not isinstance(c, str) else c for c in r) + " |"
        for r in rows
    ]
    return out + [""]


def markdown(res: dict[str, Any]) -> str:
    """One table per check (model value, references, grade, pass)."""
    md: list[str] = ["# myofullbody_v2 upper limb against measured data", ""]
    for body in BODIES:
        b = res[body]
        md += [f"## {body}", "", "### Muscle volume fraction [% of the 20 groups]", ""]
        md += _table(
            ["group", "model", "references", "grade", "pass"],
            [
                [
                    g,
                    v["model_pct"],
                    "; ".join(_ref(r, 2) for r in v["refs"]),
                    "gating" if v["gating"] else "informational",
                    v["pass"],
                ]
                for g, v in b["architecture"]["volume_fraction"].items()
            ],
        )
        md += [
            "### Implied specific tension (F0 / Holzbaur 2007b PCSA scaled by mass) [N/cm2], informational",
            "",
        ]
        md += _table(
            ["group", "F0 [N]", "PCSA scaled [cm2]", "sigma"],
            [
                [g, v["f0_n"], v["pcsa_cm2_scaled"], v["sigma_n_cm2"]]
                for g, v in b["architecture"]["specific_tension"].items()
            ],
        )
        md += ["### Optimal fibre length [cm]", ""]
        md += _table(
            ["muscle", "model", "references", "grade", "pass"],
            [
                [
                    m,
                    v["model_cm"],
                    "; ".join(_ref(r) for r in v["refs"]),
                    "gating" if v["gating"] else "informational",
                    v["pass"],
                ]
                for m, v in b["architecture"]["fibre_length"].items()
            ],
        )
        md += ["### Elbow flexion moment arm peaks (Murray 2002), informational", ""]
        md += _table(
            [
                "muscle",
                "model peak [mm]",
                "at [deg]",
                "reference",
                "ref angle (range)",
                "pass peak",
                "pass angle",
            ],
            [
                [
                    m,
                    v["model_peak_mm"],
                    v["model_peak_angle_deg"],
                    _ref(v["ref"]),
                    f"{v['ref_peak_angle_deg']} ({v['ref_angle_range_deg'][0]}-{v['ref_angle_range_deg'][1]})",
                    v["pass_peak"],
                    v["pass_angle"],
                ]
                for m, v in b["elbow_moment_arms"].items()
            ],
        )
        md += [
            f"### Wrist moment arms at neutral [mm] (tolerance ± {ul.WRIST_ARM_TOLERANCE_MM} mm beyond the reference span)",
            "",
        ]
        md += _table(
            ["muscle", "axis", "model", "references", "grade", "pass"],
            [
                [
                    m,
                    ax,
                    v["model_mm"][ax],
                    ", ".join(_f(x) for x in v[ax]["refs_mm"]),
                    "gating" if v[ax]["gating"] else "informational",
                    v[ax]["pass"],
                ]
                for m, v in b["wrist_moment_arms"].items()
                for ax in ("flex", "ulnar")
            ],
        )
        md += [
            "### Shoulder moment-arm signs (Ackland 2008 abstract), informational",
            "",
        ]
        md += _table(
            ["plane/muscle", "model mean [mm]", "range", "expected sign", "pass"],
            [
                [
                    k,
                    v["model_mean_mm"],
                    f"{_f(v['model_range_mm'][0])} to {_f(v['model_range_mm'][1])}",
                    v["expected_sign"],
                    v["pass"],
                ]
                for k, v in b["shoulder_signs"].items()
            ],
        )
        s = b["strength"]
        md += [
            "### Maximal isometric moments [N m], references scaled to 84.3 kg x 1.70 m by m h",
            "",
        ]
        md += _table(
            [
                "check",
                "model total",
                "model active",
                "reference",
                "role",
                "ratio",
                "within 2 SD",
            ],
            [
                [
                    k,
                    v["model_total_nm"],
                    v["model_active_nm"],
                    _ref(v["ref"]),
                    v["role"],
                    f"{v['ratio']:.2f}",
                    v["within_2sd"],
                ]
                for k, v in s["isometric"].items()
            ],
        )
        md += _table(
            ["pair (gating if the studies agree)", "model", "grade", "pass"],
            [
                [
                    k,
                    ", ".join(_f(x) for x in v["model_nm"]),
                    "gating" if v["gating"] else "informational",
                    v["pass"],
                ]
                for k, v in s["pairs"].items()
            ],
        )
        c = s["curves"]["shoulder_flexion_aronis"]
        md += [
            "Shoulder flexion against angle (Aronis 2026, 14 men), relative to each curve's peak:",
            "",
        ]
        md += _table(
            ["angle", "model [N m]", "model rel", "measured [N m]", "measured rel"],
            [
                list(r)
                for r in zip(
                    c["angle_deg"],
                    c["model_nm"],
                    c["model_rel"],
                    c["measured_nm"],
                    c["measured_rel"],
                    strict=True,
                )
            ],
        )
        c = s["curves"]["elbow_flexion_chen"]
        md += ["Elbow flexion by angle and forearm (Chen 2026 medians, men) [N m]:", ""]
        md += _table(
            ["forearm", "model 60/75/90/105", "measured 60/75/90/105"],
            [
                [
                    f,
                    ", ".join(_f(x) for x in c["model_nm"][f]),
                    ", ".join(_f(x) for x in c["measured_median_nm"].get(f, [])),
                ]
                for f in c["model_nm"]
            ],
        )
        for act in ("wrist_flexion", "wrist_extension"):
            c = s["curves"][f"{act}_delp"]
            md += [
                f"{act} against angle (Delp 1996 Fig. 2, digitised, unverified) [N m]:",
                "",
            ]
            md += _table(
                ["angle", "model", "measured"],
                [
                    list(r)
                    for r in zip(
                        c["angle_deg"], c["model_nm"], c["measured_nm"], strict=True
                    )
                ],
            )
        md += [
            "Concentric 90 deg/s (Peleg 2025, 20 men; peak over the reachable test span), independent:",
            "",
        ]
        md += _table(
            ["action", "model peak", "measured ± SD", "model span [deg]"],
            [
                [
                    k,
                    v["model_peak_nm"],
                    f"{_f(v['measured_nm'])} ± {_f(v['measured_sd_nm'])}",
                    str(v["model_span_reachable_deg"]),
                ]
                for k, v in s["concentric"].items()
            ],
        )
        md += ["### Range of motion: angles every measured subject reached [deg]", ""]
        md += _table(
            ["action", "model limit", "references", "grade", "pass"],
            [
                [
                    k,
                    v["model_limit_deg"],
                    "; ".join(_ref(r) for r in v["reached_by_subjects_deg"]),
                    "gating" if v["gating"] else "informational",
                    v["pass"],
                ]
                for k, v in b["rom"].items()
            ],
        )
        pw = b["passive_wrist"]
        md += [
            "### Passive moments [N m], informational",
            "",
            f"Delp 1996: {pw['delp1996']}.",
            "",
        ]
        md += _table(
            ["curve", "angles", "passive"],
            [
                [
                    "wrist flexion",
                    ", ".join(_f(x, 0) for x in pw["flexion_angle_deg"]),
                    ", ".join(_f(x, 2) for x in pw["flexion_passive_nm"]),
                ],
                [
                    "wrist deviation",
                    ", ".join(_f(x, 0) for x in pw["deviation_angle_deg"]),
                    ", ".join(_f(x, 2) for x in pw["deviation_passive_nm"]),
                ],
            ]
            + [
                [
                    k,
                    ", ".join(_f(x, 0) for x in v["angle_deg"]),
                    ", ".join(_f(x, 1) for x in v["passive_nm"]),
                ]
                for k, v in b["passive_shoulder_elbow"].items()
            ],
        )
        rh = b["rhythm"]
        md += ["### Scapulohumeral rhythm, informational", ""]
        md += _table(
            ["quantity", "model", "Ludewig 2009"],
            [
                [
                    "upward rotation change 15-120 deg elevation [deg]",
                    rh["model_upward_rotation_change_deg"],
                    _f(
                        rh["ludewig_upward_rotation_15_120_deg"][1]
                        - rh["ludewig_upward_rotation_15_120_deg"][0]
                    ),
                ],
                ["GH:ST ratio", rh["model_gh_st_ratio"], rh["ludewig_gh_st_ratio"]],
            ],
        )
        sg = b["segments"]
        md += ["### Segments", ""]
        md += _table(
            ["quantity", "model", "reference", "pass"],
            [
                [k, v["model_pct"], v["de_leva_pct"], v["pass"]]
                for k, v in sg.items()
                if k.startswith(("mass/", "com/"))
            ]
            + [
                [
                    k,
                    v.get("model_cm", float("nan")),
                    "; ".join(_ref(r) for r in v.get("refs", [])) or v.get("error", ""),
                    v.get("pass", False),
                ]
                for k, v in sg.items()
                if k.startswith("bone/")
            ],
        )
    if "glenohumeral" in res:
        md += [
            "## Glenohumeral load (static optimisation, rigid-tendon twin) [% body weight]",
            "",
        ]
        rows = []
        for lig, d in res["glenohumeral"].items():
            md += [
                f"{lig}: arm muscles differing from the elastic body: {d['arm_parameter_mismatch'] or 'none'}",
                "",
            ]
            for k, v in d.items():
                if k != "arm_parameter_mismatch":
                    rows.append(
                        [
                            lig,
                            k,
                            v["force_pct_bw"],
                            v["force_n"],
                            v["status"],
                            v["reserve_max_nm"],
                            v["max_arm_activation"],
                        ]
                    )
        md += _table(
            [
                "ligaments",
                "posture/hand load",
                "|F| [%BW]",
                "|F| [N]",
                "SO",
                "max reserve [N m]",
                "max arm activation",
            ],
            rows,
        )
        md += _table(
            ["reference", "value", "status"],
            [[k, _ref(v), v["status"]] for k, v in res["glenohumeral_refs"].items()],
        )
    if "grip" in res:
        md += [
            "## Hand strength (articulated fingers)",
            "",
            "```",
            json.dumps(res["grip"], indent=1, default=float)[:3000],
            "```",
            "",
        ]
    return "\n".join(md)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--skip",
        nargs="*",
        default=[],
        help="parts to skip: bodies (reuse upper_limb.json) gh grip",
    )
    ap.add_argument(
        "--from-json",
        action="store_true",
        help="only rewrite upper_limb.md from upper_limb.json",
    )
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.from_json:
        res = json.loads((args.out / "upper_limb.json").read_text())
        (args.out / "upper_limb.md").write_text(markdown(res))
        return 0
    out_json = args.out / "upper_limb.json"
    res: dict[str, Any] = (
        json.loads(out_json.read_text()) if "bodies" in args.skip else {}
    )
    for body, make in BODIES.items():
        if "bodies" in args.skip:
            break
        model = compile_cfg(make())
        res[body] = {
            "architecture": architecture(model),
            "elbow_moment_arms": elbow_arms(model),
            "wrist_moment_arms": wrist_arms(model),
            "shoulder_signs": shoulder_signs(model),
            "strength": strength(model),
            "rom": rom(model),
            "passive_wrist": passive_wrist(model),
            "passive_shoulder_elbow": passive_shoulder(model),
            "rhythm": rhythm(model),
            "segments": segments(model),
        }
        print(body, "done", flush=True)
        out_json.write_text(json.dumps(res, indent=1, default=float))
    if "gh" not in args.skip:
        ref = compile_cfg(calf_config())
        res["glenohumeral_refs"] = {
            k: dataclasses.asdict(v) for k, v in ul.BERGMANN.items()
        }
        res["glenohumeral"] = {}
        for lig in (True, False):
            res["glenohumeral"][f"ligaments_{'on' if lig else 'off'}"] = gh_loads(
                lig, ref
            )
            out_json.write_text(json.dumps(res, indent=1, default=float))
        print("gh done", flush=True)
    if "grip" not in args.skip:
        res["grip"] = grip()
        print("grip done", flush=True)
    out_json.write_text(json.dumps(res, indent=1, default=float))
    (args.out / "upper_limb.md").write_text(
        markdown(json.loads(json.dumps(res, default=float)))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
