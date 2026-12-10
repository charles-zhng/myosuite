# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Ankle push-off of the myofullbody_v2 bodies against Camargo et al. 2021 (AB06, 1.25 m/s).

Expected values are the subject's own inverse dynamics: the peak of the mean ankle
power curve in 40-70 % of the gait cycle (A2), scaled to the body by stature (moment
per kg scales with height at matched joint kinematics).

* ``test_plantarflexor_capacity_reaches_measured_pushoff``: no training. Every right-leg
  ankle muscle is driven along the musculotendon lengths of the AB06 clip with the
  plantarflexors fully excited; the resulting ankle power (capacity torque times the
  clip's ankle velocity) must reach the measured A2.
* ``test_policy_pushoff_power``: rollouts named by ``$MYOSUITE_FULLBODY_V2_ROLLOUTS``
  (a directory of rollout ``.npz`` files); their A2 must reach the subject's lowest
  per-stride A2.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from typing import Any

import mujoco
import numpy as np
import pytest

pytestmark = pytest.mark.tier2

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
SUBJECT, TRIAL, SPEED = "AB06", "treadmill/treadmill_08_01_speed125", 1.25
CLIP = "AB06_treadmill_speed125.npz"
A2_WINDOW = (40, 71)
SIM_DT = 0.002
needs_refs = pytest.mark.biomech_refs("gait/camargo2021", "clips/camargo2021")
weak = pytest.mark.xfail(
    strict=True, reason="plantarflexor strength below the measured push-off demand"
)
BODIES = [
    pytest.param("v2", marks=needs_refs),
    pytest.param("elastic", marks=needs_refs),
    pytest.param("native", marks=needs_refs),
    pytest.param("calibrated", marks=(needs_refs, weak)),
    pytest.param("calibrated_elastic", marks=(needs_refs, weak)),
    pytest.param("native_calibrated", marks=(needs_refs, weak)),
]
CALIBRATION = {
    "calibrated": "ref_male_rigid",
    "calibrated_elastic": "ref_male_elastic",
    "native_calibrated": "ref_male_native_rigid",
}


def _script(name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _body_config(body: str) -> Any:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
    from myosuite.core.fullbody_v2.strength_variants import strength_variant

    if body in CALIBRATION:
        return strength_variant(CALIBRATION[body])
    if body == "native":
        return FullbodyV2SpecConfig.all_passes_off()
    return FullbodyV2SpecConfig(enable_elastic_muscles=body == "elastic")


def _stature(model: mujoco.MjModel) -> float:
    from myosuite.core import segment_lengths as sl

    return float(sl.model_segment_lengths(model)["stature"])


def measured_a2(stature: float) -> tuple[float, np.ndarray]:
    """AB06's A2 [W/kg] (mean curve) and per-stride A2, scaled to *stature*."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
    from myosuite.integrations import camargo2021

    root = camargo2021.dataset_root(biomech_refs_root())
    mass = camargo2021.subject_mass(root, SUBJECT)
    height = camargo2021.subject_data(root, SUBJECT).height
    kc = camargo2021.read_kinetic_cycles(root / SUBJECT / TRIAL, SUBJECT, mass, SPEED)
    p = kc.power[:, slice(*A2_WINDOW), kc.coordinates.index("ankle_angle")]
    scale = stature / height
    return float(np.nanmax(np.nanmean(p, 0))) * scale, np.nanmax(p, 1) * scale


def _fitted_clip(cfg: Any) -> Path:
    from myosuite.biomechanics.retarget import clip_fits
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        V2_MODEL,
        kinematic_fingerprint,
        model_cfg,
        resolve_model,
    )

    name = resolve_model(V2_MODEL, cfg)
    family, fp = model_cfg(name).clip_family, kinematic_fingerprint(name)
    found = [
        p
        for p in sorted(biomech_refs_path("clips/camargo2021").glob(f"*/{CLIP}"))
        if clip_fits(p, family, fp)
    ]
    if not found:
        pytest.skip(f"no {CLIP} fitted to {name}")
    return found[0]


def _ankle_series(
    m: mujoco.MjModel, q: np.ndarray, ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Musculotendon lengths and ankle moment arms (torque per unit actuator force)."""
    d = mujoco.MjData(m)
    dof = m.jnt_dofadr[m.joint("ankle_angle_r").id]
    dense = np.zeros((m.nu, m.nv))
    lengths, arms = np.empty((len(q), len(ids))), np.empty((len(q), len(ids)))
    for k, qk in enumerate(q):
        d.qpos[:] = qk
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_tendon(m, d)
        mujoco.mj_transmission(m, d)
        mujoco.mju_sparse2dense(
            dense, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
        )
        lengths[k], arms[k] = d.actuator_length[ids], dense[ids, dof]
    return lengths, arms


def capacity_a2(body: str) -> tuple[float, float]:
    """A2 [W/kg] of the fully excited plantarflexors along the AB06 clip, and the body stature [m]."""
    import json

    from myosuite.biomechanics import fascicle_gait as fg
    from myosuite.biomechanics import joint_kinetics as jk
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec
    from myosuite.physics import elastic_muscle as em

    cfg = _body_config(body)
    m = em.compile_spec(build_fullbody_v2_spec(cfg))
    with np.load(_fitted_clip(cfg), allow_pickle=False) as z:
        clip = {k: z[k] for k in z.files}
    meta = json.loads(str(clip["refit_meta"]))
    rate = float(clip["frequency"])
    q = _script("score_fascicles").clip_qpos(m, clip)
    tc = np.arange(len(q)) / rate
    ts = np.arange(0.0, tc[-1], SIM_DT)
    ids = [i for i in range(m.nu) if m.actuator(i).name.endswith("_r")]
    lengths, arms = _ankle_series(m, q, ids)
    keep = np.abs(arms).max(0) > 1e-3
    ids, lengths, arms = (
        [i for i, k in zip(ids, keep) if k],
        lengths[:, keep],
        arms[:, keep],
    )

    def fine(x: np.ndarray) -> np.ndarray:
        return np.interp(ts, tc, jk.lowpass(x, rate, 6.0))

    lengths = np.stack([fine(c) for c in lengths.T], 1)
    arms = np.stack([fine(c) for c in arms.T], 1)
    angle = fine(q[:, m.jnt_qposadr[m.joint("ankle_angle_r").id]])
    plantar = arms.mean(0) > 0
    elastic = em.elastic_actuator_mask(m)[ids]
    force = np.zeros_like(lengths)
    velocity = np.gradient(lengths, SIM_DT, axis=0)
    for j in np.flatnonzero(~elastic):
        i = ids[j]
        lr, acc0 = m.actuator_lengthrange[i], m.actuator_acc0[i]
        gain, bias = m.actuator_gainprm[i][:9].copy(), m.actuator_biasprm[i][:9].copy()
        act = float(plantar[j])
        force[:, j] = [
            mujoco.mju_muscleGain(lv, vv, lr, acc0, gain) * act
            + mujoco.mju_muscleBias(lv, lr, acc0, bias)
            for lv, vv in zip(lengths[:, j], velocity[:, j])
        ]
    cols = np.flatnonzero(elastic)
    if len(cols):
        p = em.ElasticMuscleParams.from_model(m, [ids[j] for j in cols])
        exc = np.tile(plantar[cols].astype(float), (len(ts), 1))
        force[:, cols] = -fg.simulate_mtu(p, lengths[:, cols], exc, SIM_DT).tendon_force
    torque = (arms * force).sum(1)
    power = torque * np.gradient(angle, SIM_DT) / float(np.sum(m.body_mass))
    hs = np.asarray(meta["gait_events_s"]["right_heel_strike"], float)
    cycles = np.stack([hs[:-1], hs[1:]], 1)
    curve = np.nanmean(jk.cycle_average(power, ts, cycles)[0], 0)
    return float(np.nanmax(curve[slice(*A2_WINDOW)])), _stature(m)


@pytest.mark.parametrize("body", BODIES)
def test_plantarflexor_capacity_reaches_measured_pushoff(body: str) -> None:
    capacity, stature = capacity_a2(body)
    demand, _ = measured_a2(stature)
    print(f"{body}: capacity A2 {capacity:.2f} W/kg, measured {demand:.2f} W/kg")
    assert capacity >= demand


def _rollouts() -> list[str]:
    root = os.environ.get("MYOSUITE_FULLBODY_V2_ROLLOUTS")
    return sorted(str(p) for p in Path(root).glob("*.npz")) if root else []


@needs_refs
@pytest.mark.skipif(not _rollouts(), reason="set MYOSUITE_FULLBODY_V2_ROLLOUTS")
@pytest.mark.xfail(strict=True, reason="trained policies under-produce ankle push-off")
@pytest.mark.parametrize("path", _rollouts() or ["none"])
def test_policy_pushoff_power(path: str) -> None:
    from myosuite.biomechanics.rollout_record import load_rollout

    jks = _script("score_joint_kinetics")
    r = load_rollout(path)
    a = jks.analyse_rollout(r, Namespace(skip_s=1.0, lowpass_hz=6.0))
    curve = a["coords"]["ankle_angle"]["power"]
    a2 = float(np.nanmax(np.nanmean(curve, 0)[slice(*A2_WINDOW)]))
    _, strides = measured_a2(_stature(jks.model_for(r)[0]))
    print(
        f"{Path(path).name}: A2 {a2:.2f} W/kg, AB06 strides {strides.min():.2f}-{strides.max():.2f}"
    )
    assert a2 >= strides.min()
