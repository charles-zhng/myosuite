#!/usr/bin/env python
"""Why could the hamstrings stay silent under an effort penalty? Geometry and strength evidence.

For the original body, the default v2 body and the strength-calibrated v2 body
(``ref_male_rigid``) this writes, per hamstring and per candidate replacement
(gluteus maximus, adductor magnus, gastrocnemius):

* peak isometric force;
* hip-extension and knee-flexion moment arms at walking postures;
* active force per unit activation (force-length at zero velocity), passive force,
  and their product with the moment arm (joint torque per unit activation);
* a joint-level static optimization of one walking gait cycle: the right-leg
  activations that minimise ``sum(a^2) + sum((reserve / 1 N m)^2)`` while
  producing the measured hip (3 DoF), knee, ankle and subtalar moments
  (Camargo et al. 2021, subject AB06, treadmill 1.25 m/s; moments scaled to the
  model by mass x height), at the measured joint angles, with the hamstring EMG
  envelope of the same trial for timing.

The static optimization is a reduced model of the training objective (mean
squared activation; no co-contraction term, dynamics or tendon compliance), so
it shows what geometry and strength favour, not what the policy learned.
Reads data under ``$MYOSUITE_BIOMECH_REFS``; run with ``python -I``::

    python -I scripts/fullbody_v2/hamstring_effort_analysis.py --out <dir>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.biomechanics import fullbody_parity as fp
from myosuite.biomechanics import moment_arm_refs as mar
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
from myosuite.core.fullbody_v2.strength_variants import strength_variant

CALIBRATION = "ref_male_rigid"
HAMSTRINGS = ("bflh", "bfsh", "semiten", "semimem")
CANDIDATES = (
    *HAMSTRINGS,
    "glmax1",
    "glmax2",
    "glmax3",
    "addmagDist",
    "addmagIsch",
    "addmagMid",
    "addmagProx",
    "gasmed",
    "gaslat",
)
HF = "Hip extension(-)/flexion(+)"
KF = "Knee extension(-)/flexion(+)"
HAD = "Hip abduction(-)/adduction(+)"
POSTURES: dict[str, dict[str, float]] = {
    "terminal swing (hip 30, knee 5)": {HF: 30.0, KF: 5.0},
    "initial contact (hip 25, knee 5)": {HF: 25.0, KF: 5.0},
    "loading response (hip 20, knee 20)": {HF: 20.0, KF: 20.0},
    "mid stance (hip 0, knee 10)": {HF: 0.0, KF: 10.0},
    "mid swing (hip 20, knee 60)": {HF: 20.0, KF: 60.0},
}
"""Approximate sagittal joint angles of walking phases [deg]."""
GAIT_DOFS = (
    ("hip_flexion", 1.0),
    ("hip_adduction", 1.0),
    ("hip_rotation", 1.0),
    ("knee_angle", -1.0),
    ("ankle_angle", 1.0),
    ("subtalar_angle", 1.0),
)
"""Camargo 2021 coordinate and its sign in the model (their knee is negative in flexion)."""
WASTED_DOFS = [0, 1, 3, 4]
"""Rows of :data:`GAIT_DOFS` the wasted torque scores (``cocontraction.FULLBODY_LEG_JOINTS``)."""
EFFORT = {"activation": 0.1, "wasted_torque": 0.005}
"""``EffortCfg`` weights of the ``fullbody_v2`` preset (tracking ``config.py``)."""
TRIAL = Path("gait/camargo2021/AB06/treadmill/treadmill_08_01_speed125")
SUBJECT = {"mass_kg": 74.84, "height_m": 1.80}
"""AB06 (camargo2021/SubjectInfo.csv; gait/README.md)."""
MODEL_HEIGHT_M = 1.70


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--refs", type=Path, default=None)
    p.add_argument("--bin-pct", type=float, default=2.0)
    p.add_argument("--skip-s", type=float, default=5.0, help="trial start dropped [s]")
    return p.parse_args(argv)


def bodies() -> dict[str, FullbodyV2SpecConfig]:
    """Original, v2, calibrated v2, and calibrated v2 with the hamstrings' calibration undone."""
    cal = strength_variant(CALIBRATION)
    out = {
        "native": FullbodyV2SpecConfig.all_passes_off(),
        "v2": FullbodyV2SpecConfig(),
        "v2_calibrated": cal,
    }
    model = build_fullbody_v2_spec(FullbodyV2SpecConfig()).compile()
    names = [model.actuator(a).name for a in range(model.nu)]
    k = np.array(cal.strength_factors, dtype=float)
    for i, n in enumerate(names):
        if n.rsplit("_", 1)[0] in HAMSTRINGS:
            k[i] = 1.0
    out["v2_calibrated_hamstrings_uncalibrated"] = dataclasses.replace(
        cal, strength_factors=tuple(k)
    )
    return out


def active_passive(
    probe: mar.MomentArmProbe, acts: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Active force at full activation and passive force [N] at the current pose."""
    full = probe.probe.muscle_force(acts, 1.0)
    passive = probe.probe.muscle_force(acts, 0.0)
    return full - passive, passive


def posture_table(probe: mar.MomentArmProbe) -> dict[str, Any]:
    """Per muscle: F0 and, per posture, moment arms, force-length factor and torque per activation."""
    acts = probe.actuators(CANDIDATES)
    f0 = probe.peak_forces(CANDIDATES)
    table: dict[str, Any] = {
        m: {"F0_N": float(f)} for m, f in zip(CANDIDATES, f0, strict=True)
    }
    for label, angles in POSTURES.items():
        hip = probe.moment_arms(
            CANDIDATES, HF, np.array([angles[HF]]), KF, np.array([angles[KF]])
        )[0]
        knee = probe.moment_arms(
            CANDIDATES, KF, np.array([angles[KF]]), HF, np.array([angles[HF]])
        )[0]
        add = probe.moment_arms(CANDIDATES, HAD, np.array([0.0]), fixed=angles)[0]
        probe.pose(angles)
        active, passive = active_passive(probe, acts)
        for i, m in enumerate(CANDIDATES):
            table[m][label] = {
                "hip_ext_ma_mm": float(-hip[i]),
                "knee_flex_ma_mm": float(knee[i]),
                "hip_add_ma_mm": float(add[i]),
                "fl_factor": float(active[i] / f0[i]),
                "passive_N": float(passive[i]),
                "hip_ext_Nm_per_act": float(-hip[i] * 1e-3 * active[i]),
                "knee_flex_Nm_per_act": float(knee[i] * 1e-3 * active[i]),
            }
    return table


def gait_cycle(refs: Path, bin_pct: float, skip_s: float) -> dict[str, np.ndarray]:
    """Mean right-leg angles [deg], moments [N m] and hamstring EMG envelopes per gait-phase bin."""
    from scipy.signal import butter, filtfilt  # noqa: PLC0415

    def read(name: str) -> tuple[list[str], np.ndarray]:
        path = refs / TRIAL / name
        with path.open() as f:
            head = f.readline().strip().split(",")
        return head, np.loadtxt(path, delimiter=",", skiprows=1)

    hik, ik = read("ik_data.csv")
    hid, idd = read("id_data.csv")
    _, gc = read("gcRight_data.csv")
    hem, emg = read("emg_data.csv")
    t0 = ik[0, 0] + skip_s
    keep = ik[:, 0] >= t0
    phase = gc[keep, 1]
    bins = np.floor(phase / bin_pct).astype(int)
    nb = int(round(100 / bin_pct))
    out: dict[str, np.ndarray] = {"phase_pct": (np.arange(nb) + 0.5) * bin_pct}
    for coord, _ in GAIT_DOFS:
        a = ik[keep, hik.index(f"{coord}_r")]
        m = idd[keep, hid.index(f"{coord}_r_moment")]
        out[f"{coord}_deg"] = np.array([a[bins == b].mean() for b in range(nb)])
        out[f"{coord}_Nm"] = np.array([m[bins == b].mean() for b in range(nb)])
    fs = 1000.0
    bb, aa = butter(4, 6.0 / (fs / 2))
    ekeep = emg[:, 0] >= t0
    ephase = np.interp(emg[ekeep, 0], ik[keep, 0], phase)
    ebins = np.minimum(np.floor(ephase / bin_pct).astype(int), nb - 1)
    for ch in ("bicepsfemoris", "semitendinosus", "gluteusmedius", "gastrocmed"):
        env = filtfilt(bb, aa, np.abs(emg[:, hem.index(ch)]))[ekeep]
        prof = np.array([env[ebins == b].mean() for b in range(nb)])
        out[f"emg_{ch}"] = prof / prof.max()
    return out


def static_optimization(
    model: mujoco.MjModel,
    gait: dict[str, np.ndarray],
    reserve_nm: float = 1.0,
    wasted_weight: float = 0.0,
) -> dict[str, Any]:
    """Right-leg activations per gait bin minimising ``sum a^2 + w W + sum (reserve / reserve_nm)^2``.

    ``W`` is the wasted torque (N m) of :mod:`myosuite.terms.cocontraction` on the
    sagittal and frontal hip, knee and ankle, linearised about the sign of the
    demanded net torque (exact when the reserves are small); the passive part is
    a constant and left out.
    """
    from scipy.optimize import lsq_linear  # noqa: PLC0415

    probe = mar.MomentArmProbe(model)
    kp = probe.probe
    joints = [fp.resolve_joint(model, f"{c}_r") for c, _ in GAIT_DOFS]
    names = [model.actuator(a).name for a in range(model.nu)]
    scale = (model.body_subtreemass[0] * MODEL_HEIGHT_M) / (
        SUBJECT["mass_kg"] * SUBJECT["height_m"]
    )
    q0 = probe.q0
    kp.set(q0)
    cand = []
    for a in fp.muscle_actuators(model):
        if not names[a].endswith("_r"):
            continue
        cand.append(a)
    nb = gait["phase_pct"].size
    acts_out = np.zeros((nb, len(cand)))
    reserves = np.zeros((nb, len(joints)))
    demand = np.zeros((nb, len(joints)))
    cap_pos = np.zeros((nb, len(joints)))
    cap_neg = np.zeros((nb, len(joints)))
    waste = np.zeros((nb, len(cand)))
    used: set[int] = set()
    for b in range(nb):
        q = q0.copy()
        for (c, s), j in zip(GAIT_DOFS, joints, strict=True):
            q[model.jnt_qposadr[j]] = np.radians(s * gait[f"{c}_deg"][b])
        kp.set(q)
        mom = kp.moment()
        dirs = np.stack([kp.direction(j) for j in joints], axis=1)
        arms = -(mom[cand] @ dirs)
        active, passive = active_passive(probe, cand)
        tau = (
            np.array([s * gait[f"{c}_Nm"][b] * scale for c, s in GAIT_DOFS])
            - arms.T @ passive
        )
        A = arms.T * active
        used |= {i for i in range(len(cand)) if np.abs(arms[i]).max() > 1e-4}
        net = np.sign(tau + arms.T @ passive)
        opposing = np.clip(-net[WASTED_DOFS, None] * arms.T[WASTED_DOFS], 0.0, None)
        waste[b] = 2.0 * opposing.sum(axis=0) * active
        c = wasted_weight * waste[b]
        lhs = np.vstack([np.eye(len(cand)), A / reserve_nm])
        rhs = np.concatenate([-c / 2.0, tau / reserve_nm])
        sol = lsq_linear(lhs, rhs, bounds=(0.0, 1.0), method="bvls")
        acts_out[b] = sol.x
        reserves[b] = tau - A @ sol.x
        demand[b] = tau + arms.T @ passive
        cap_pos[b] = np.clip(A, 0, None).sum(axis=1) + arms.T @ passive
        cap_neg[b] = np.clip(A, None, 0).sum(axis=1) + arms.T @ passive
    idx = sorted(used)
    return {
        "muscles": [names[cand[i]] for i in idx],
        "activation": acts_out[:, idx].T.tolist(),
        "wasted_Nm_per_activation": waste[:, idx].T.tolist(),
        "mean_activation": {names[cand[i]]: float(acts_out[:, i].mean()) for i in idx},
        "reserve_Nm": reserves.T.tolist(),
        "reserve_rms_Nm": [float(np.sqrt(np.mean(r**2))) for r in reserves.T],
        "moment_scale": float(scale),
        "dofs": [c for c, _ in GAIT_DOFS],
        "demand_Nm": demand.T.tolist(),
        "capacity_pos_Nm": cap_pos.T.tolist(),
        "capacity_neg_Nm": cap_neg.T.tolist(),
    }


def figure(res: dict[str, Any], gait: dict[str, np.ndarray], out: Path) -> None:
    """Hamstring and replacement activations over the cycle, per body, with EMG timing."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    groups = {
        "hamstrings": ("bflh_r", "semiten_r", "semimem_r", "bfsh_r"),
        "gluteus maximus": ("glmax1_r", "glmax2_r", "glmax3_r"),
        "adductor magnus": (
            "addmagDist_r",
            "addmagIsch_r",
            "addmagMid_r",
            "addmagProx_r",
        ),
        "gastrocnemius": ("gasmed_r", "gaslat_r"),
    }
    colors = ("#257de0", "#f47230", "#00b894", "#f2a600")
    names = list(res["static_optimization"])
    fig, axes = plt.subplots(
        len(names), 1, figsize=(6.4, 2.2 * len(names)), dpi=130, sharex=True
    )
    ph = gait["phase_pct"]
    for ax, body in zip(np.atleast_1d(axes), names, strict=True):
        so = res["static_optimization"][body]
        act = dict(zip(so["muscles"], np.array(so["activation"]), strict=True))
        for (g, ms), col in zip(groups.items(), colors, strict=True):
            ax.plot(
                ph,
                np.mean([act[m] for m in ms if m in act], axis=0),
                color=col,
                lw=2,
                label=f"{g} (mean)",
            )
        top = ax.get_ylim()[1]
        ax.fill_between(
            ph,
            0,
            gait["emg_semitendinosus"] * top,
            color="#d9d9d9",
            lw=0,
            label="semitendinosus EMG (scaled)",
        )
        ax.set_title(body, fontsize=8.5)
        ax.set_ylabel("activation", fontsize=8)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    np.atleast_1d(axes)[0].legend(fontsize=6.5, frameon=False, ncol=2)
    np.atleast_1d(axes)[-1].set_xlabel(
        "right gait cycle [% from heel strike]", fontsize=8
    )
    fig.tight_layout()
    fig.savefig(out / "hamstring_static_optimization.png")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Run the analysis and write ``hamstring_effort.json`` and a figure."""
    args = parse_args(argv)
    refs = args.refs or biomech_refs_root()
    args.out.mkdir(parents=True, exist_ok=True)
    gait = gait_cycle(refs, args.bin_pct, args.skip_s)
    res: dict[str, Any] = {"postures": {}, "static_optimization": {}}
    for name, cfg in bodies().items():
        model = build_fullbody_v2_spec(cfg).compile()
        res["postures"][name] = posture_table(mar.MomentArmProbe(model))
        w = (
            EFFORT["wasted_torque"]
            / EFFORT["activation"]
            * model.nu
            / model.body_subtreemass[0]
        )
        for objective, weight in (("a2", 0.0), ("a2+wasted", w)):
            key = f"{name} / {objective}"
            so = static_optimization(model, gait, wasted_weight=weight)
            so["wasted_weight_per_Nm"] = weight
            res["static_optimization"][key] = so
            print(
                f"== {key}: reserve rms {np.round(so['reserve_rms_Nm'], 2)} N m",
                flush=True,
            )
            for m in (
                "bflh_r",
                "bfsh_r",
                "semiten_r",
                "semimem_r",
                "glmax1_r",
                "glmax2_r",
                "glmax3_r",
                "addmagIsch_r",
                "addmagDist_r",
                "gasmed_r",
                "gaslat_r",
                "vaslat_r",
                "soleus_r",
            ):
                print(
                    f"   {m:14s} F0 {res['postures'][name].get(m[:-2], {}).get('F0_N', float('nan')):7.0f} N"
                    f"  mean a {so['mean_activation'].get(m, float('nan')):.4f}",
                    flush=True,
                )
    res["gait"] = {k: v.tolist() for k, v in gait.items()}
    (args.out / "hamstring_effort.json").write_text(json.dumps(res, indent=1))
    figure(res, gait, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
