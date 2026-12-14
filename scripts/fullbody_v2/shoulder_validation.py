"""Shoulder of the v2 bodies against measured moment arms, rhythm and strength.

Writes ``shoulder.json`` to ``--out``: glenohumeral peak moment arms (scapula held,
:data:`~myosuite.biomechanics.upper_limb_refs.GH_PEAK_ARMS`), the informational
Ackland 2008 / Kuechle 1997 coronal curves, thoracohumeral (coupled) moment arms at
the strength-test postures, the glenohumeral rotation per unit of the shoulder
coordinates, the shoulder strengths and their per-muscle decomposition.

Run: ``python scripts/fullbody_v2/shoulder_validation.py --out <dir>``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from myosuite.biomechanics import cmaes_calibration as cc
from myosuite.biomechanics import cmaes_calibration_refs as cr
from myosuite.biomechanics import upper_limb_refs as ul
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.strength_variants import strength_variant
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

SHOULDER = (
    "DELT1",
    "DELT2",
    "DELT3",
    "SUPSP",
    "INFSP",
    "SUBSC",
    "TMIN",
    "TMAJ",
    "PECM1",
    "PECM2",
    "PECM3",
    "LAT1",
    "LAT2",
    "LAT3",
    "CORB",
    "TRIlong",
    "BIClong",
    "BICshort",
)


def bodies() -> dict[str, FullbodyV2SpecConfig]:
    """The two evaluation bodies of the geometry round, from explicit options."""
    elastic = FullbodyV2SpecConfig(enable_elastic_muscles=True)
    calf = dataclasses.replace(
        strength_variant("ref_male_calf_elastic", elastic),
        fix_toe_range=True,
        fix_windlass_pulley=True,
    )
    return {"v2_elastic": elastic, "calf_elastic_toe": calf}


def gh_per_coordinate(model: mujoco.MjModel, plane_deg: float, elv_deg: float) -> float:
    """Glenohumeral rotation [rad] per rad of ``shoulder_elv`` along the rhythm."""
    cp = JointCouplings.from_model(model)
    data = mujoco.MjData(model)
    sc, hu = model.body("scapula_r").id, model.body("humerus_r").id

    def rel(e: float) -> np.ndarray:
        q = model.qpos0.copy()
        q[model.joint("elv_angle_r").qposadr[0]] = math.radians(plane_deg)
        q[model.joint("shoulder_elv_r").qposadr[0]] = e
        project_joint_couplings(cp, q)
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        return data.xmat[sc].reshape(3, 3).T @ data.xmat[hu].reshape(3, 3)

    h, e = 1e-4, math.radians(elv_deg)
    r = rel(e + h) @ rel(e - h).T
    return float(np.linalg.norm(Rotation.from_matrix(r).as_rotvec()) / (2 * h))


def decomposition(model: mujoco.MjModel, chk: ul.StrengthCheck) -> dict:
    """Per-muscle share [N m] of a test's maximal moment (activation 1, agonists)."""
    t = cr.StrengthTarget(chk.action, chk.angle_deg, 0.0, dict(chk.posture_deg), 0.0)
    s = cr.target_sample(t, side="r")
    ratio = cr.segment_transmission(model, s, "torso", "humerus_r")
    g = cc.probe_protocol(
        model,
        cc.Protocol(samples=(dataclasses.replace(s, torque=None),), active_only=True),
    )
    out = {}
    for i, name in enumerate(g.names):
        if name not in SHOULDER:
            continue
        one = np.zeros(g.n_muscles)
        one[i] = 1.0
        tau = float(g.directions[0] * cc.torque_numpy(g, one, one)[0]) / ratio
        a = model.actuator(name).id
        lr, prm = model.actuator_lengthrange[a], model.actuator_gainprm[a]
        l0 = (lr[1] - lr[0]) / (prm[1] - prm[0])
        lt = lr[0] - prm[0] * l0
        out[name] = {
            "moment_nm": tau,
            "arm_mm": 1e3 * float(g.arm[0, i]),
            "f0_n": float(prm[2]),
            "norm_fibre_length": float((g.length[0, i] - lt) / l0),
        }
    return out


def evaluate(model: mujoco.MjModel) -> dict:
    """Every shoulder check of :mod:`upper_limb_refs` on *model* (right arm)."""
    res: dict = {"gh_peak": {}, "coronal_curves": {}, "coupled_arm": {}, "strength": {}}
    for key, ref in ul.GH_PEAK_ARMS.items():
        val = ul.glenohumeral_peak(model, key)
        lo, hi = ref.ref.band()
        res["gh_peak"][key] = {
            "model_mm": val,
            "model_left_mm": ul.glenohumeral_peak(model, key, side="l"),
            "ref_mm": ref.ref.mean,
            "sd_mm": ref.ref.sd,
            "n_studies": ref.n,
            "z": (val - ref.ref.mean) / ref.ref.sd,
            "pass": bool(lo <= val <= hi),
        }
    angles = ul.ACKLAND_KUECHLE_ANGLES_DEG
    for mus, refs in ul.ACKLAND_KUECHLE_CORONAL_MM.items():
        arms = ul.glenohumeral_moment_arms(model, (mus,), "coronal", angles)[:, 0]
        res["coronal_curves"][mus] = {"model_mm": arms.tolist(), **refs}
    for plane, elv in ((0.0, 60.0), (90.0, 90.0)):
        arms = ul.moment_arms(
            model, SHOULDER, "shoulder_elv_r", [elv], posture_deg={"elv_angle_r": plane}
        )
        res["coupled_arm"][f"plane{plane:.0f}_elv{elv:.0f}"] = dict(
            zip(SHOULDER, arms[0].tolist(), strict=True)
        )
    res["gh_per_coordinate"] = {
        f"plane{p:.0f}_elv{e:.0f}": gh_per_coordinate(model, p, e)
        for p in (0.0, 30.0, 90.0)
        for e in (30.0, 60.0, 90.0)
    }
    for chk in ul.STRENGTH_CHECKS:
        if not chk.action.startswith("shoulder"):
            continue
        ref = ul.strength_measurement(chk)
        tau = ul.isometric_moment(model, chk.action, chk.angle_deg, chk.posture_deg)
        res["strength"][chk.key] = {
            "model_nm": tau,
            "ref_nm": ref.mean,
            "sd_nm": ref.sd,
            "ratio": tau / ref.mean,
            "decomposition": decomposition(model, chk),
        }
    return res


def main() -> None:
    """Evaluate both bodies and write ``shoulder.json``."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, cfg in bodies().items():
        out[name] = evaluate(build_fullbody_v2_spec(cfg).compile())
        print(name)
        for key, v in out[name]["gh_peak"].items():
            print(
                f"  {key:16s} model {v['model_mm']:6.1f} (left {v['model_left_mm']:6.1f})"
                f"  ref {v['ref_mm']:5.1f} +/- {v['sd_mm']:4.1f}  z {v['z']:+5.1f}"
                f"  {'pass' if v['pass'] else 'FAIL'}"
            )
        for key, v in out[name]["strength"].items():
            print(
                f"  {key:28s} {v['model_nm']:6.1f} N m against {v['ref_nm']:5.1f}"
                f" +/- {v['sd_nm']:4.1f} ({v['ratio']:.2f})"
            )
    (args.out / "shoulder.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
