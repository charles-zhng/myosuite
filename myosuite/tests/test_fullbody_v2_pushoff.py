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
* ``test_emg_shaped_drive_reaches_measured_pf_moment``: no training. The plantarflexors
  follow AB06's soleus / medial gastrocnemius EMG envelopes scaled to peak at maximal
  excitation; the peak ankle moment along the clip must reach the measured peak.
* ``test_emg_driven_gastrocnemius_fascicles_match_walking_ultrasound``: under the same
  drive, the elastic calf body's medial gastrocnemius fascicle range over the mean
  cycle lies within Hamard et al. 2021's subjects (level walking).
* ``test_policy_pushoff_power``: rollouts named by ``$MYOSUITE_FULLBODY_V2_ROLLOUTS``
  (a directory of rollout ``.npz`` files); their A2 must reach the subject's lowest
  per-stride A2.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import sys
from argparse import Namespace
from dataclasses import dataclass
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
PF_WINDOW = (20, 66)
SIM_DT = 0.002
needs_refs = pytest.mark.biomech_refs("gait/camargo2021", "clips/camargo2021")
weak = pytest.mark.xfail(
    strict=True, reason="plantarflexor strength below the measured push-off demand"
)
BODIES = [
    pytest.param("rigid", marks=needs_refs),
    pytest.param("default", marks=needs_refs),
    pytest.param("elastic", marks=needs_refs),
    pytest.param("native", marks=needs_refs),
    pytest.param("calibrated", marks=(needs_refs, weak)),
    pytest.param("calibrated_elastic", marks=(needs_refs, weak)),
    pytest.param("native_calibrated", marks=(needs_refs, weak)),
    pytest.param("wide", marks=(needs_refs, weak)),
    pytest.param("wide_elastic", marks=needs_refs),
    pytest.param("calf_elastic", marks=needs_refs),
]
EMG_BODIES = [
    pytest.param("rigid", marks=needs_refs),
    pytest.param("default", marks=needs_refs),
    pytest.param("elastic", marks=needs_refs),
    pytest.param("native", marks=needs_refs),
    pytest.param("calibrated", marks=(needs_refs, weak)),
    pytest.param("calibrated_elastic", marks=(needs_refs, weak)),
    pytest.param("native_calibrated", marks=(needs_refs, weak)),
    pytest.param("wide", marks=(needs_refs, weak)),
    pytest.param("wide_elastic", marks=(needs_refs, weak)),
    pytest.param("calf_elastic", marks=needs_refs),
]
CALIBRATION = {
    "calibrated": "ref_male_rigid",
    "calibrated_elastic": "ref_male_elastic",
    "native_calibrated": "ref_male_native_rigid",
    "wide": "ref_male_wide_rigid",
    "wide_elastic": "ref_male_wide_elastic",
    "calf_elastic": "ref_male_calf_elastic",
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
    if body == "default":
        return FullbodyV2SpecConfig()
    return FullbodyV2SpecConfig.rigid(enable_elastic_muscles=body == "elastic")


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


@dataclass
class _Drive:
    """Right-leg ankle muscles moved along the AB06 clip (samples every ``SIM_DT``)."""

    model: mujoco.MjModel
    ids: list[int]
    lengths: np.ndarray
    arms: np.ndarray
    angle: np.ndarray
    plantar: np.ndarray
    elastic: np.ndarray
    times: np.ndarray
    header_t0: float
    cycles: np.ndarray


@functools.cache
def _drive(body: str) -> _Drive:
    import json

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

    hs = np.asarray(meta["gait_events_s"]["right_heel_strike"], float)
    return _Drive(
        model=m,
        ids=ids,
        lengths=np.stack([fine(c) for c in lengths.T], 1),
        arms=np.stack([fine(c) for c in arms.T], 1),
        angle=fine(q[:, m.jnt_qposadr[m.joint("ankle_angle_r").id]]),
        plantar=arms.mean(0) > 0,
        elastic=em.elastic_actuator_mask(m)[ids],
        times=ts,
        header_t0=float(meta["header_time_frame0_s"]),
        cycles=np.stack([hs[:-1], hs[1:]], 1),
    )


def _activation(u: np.ndarray, dynprm: np.ndarray) -> np.ndarray:
    """MuJoCo's muscle activation dynamics (``mju_muscleDynamics``) along excitation *u* ``(T, n)``."""
    a = np.empty_like(u)
    a[0] = u[0]
    tau_act, tau_deact = dynprm[:, 0], dynprm[:, 1]
    for k in range(1, len(u)):
        level = np.clip(a[k - 1], 0.0, 1.0)
        tau = np.where(
            u[k] > a[k - 1],
            tau_act * (0.5 + 1.5 * level),
            tau_deact / (0.5 + 1.5 * level),
        )
        a[k] = np.clip(a[k - 1] + SIM_DT * (u[k] - a[k - 1]) / tau, 0.0, 1.0)
    return a


def ankle_curves(d: _Drive, excitation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean-cycle ankle moment [N m/kg] and power [W/kg] for excitation ``(T, n)`` of the drive's muscles."""
    from myosuite.biomechanics import fascicle_gait as fg
    from myosuite.biomechanics import joint_kinetics as jk
    from myosuite.physics import elastic_muscle as em

    m = d.model
    force = np.zeros_like(d.lengths)
    velocity = np.gradient(d.lengths, SIM_DT, axis=0)
    rigid = np.flatnonzero(~d.elastic)
    act = _activation(
        excitation[:, rigid], m.actuator_dynprm[[d.ids[j] for j in rigid]]
    )
    for c, j in enumerate(rigid):
        i = d.ids[j]
        lr, acc0 = m.actuator_lengthrange[i], m.actuator_acc0[i]
        gain, bias = m.actuator_gainprm[i][:9].copy(), m.actuator_biasprm[i][:9].copy()
        force[:, j] = [
            mujoco.mju_muscleGain(lv, vv, lr, acc0, gain) * a
            + mujoco.mju_muscleBias(lv, lr, acc0, bias)
            for lv, vv, a in zip(d.lengths[:, j], velocity[:, j], act[:, c])
        ]
    cols = np.flatnonzero(d.elastic)
    if len(cols):
        p = em.ElasticMuscleParams.from_model(m, [d.ids[j] for j in cols])
        s = fg.simulate_mtu(p, d.lengths[:, cols], excitation[:, cols], SIM_DT)
        force[:, cols] = -s.tendon_force
    mass = float(np.sum(m.body_mass))
    torque = (d.arms * force).sum(1) / mass
    power = torque * np.gradient(d.angle, SIM_DT)
    moment = np.nanmean(jk.cycle_average(torque, d.times, d.cycles)[0], 0)
    return moment, np.nanmean(jk.cycle_average(power, d.times, d.cycles)[0], 0)


def capacity_a2(body: str) -> tuple[float, float]:
    """A2 [W/kg] of the fully excited plantarflexors along the AB06 clip, and the body stature [m]."""
    d = _drive(body)
    exc = np.tile(d.plantar.astype(float), (len(d.times), 1))
    _, power = ankle_curves(d, exc)
    return float(np.nanmax(power[slice(*A2_WINDOW)])), _stature(d.model)


def emg_shapes(times: np.ndarray) -> dict[str, np.ndarray]:
    """AB06's soleus and medial gastrocnemius EMG envelopes (6 Hz) at *times* [s, trial header], peak 1."""
    from myosuite.biomechanics.emg import EMGFilterConfig, process_emg
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
    from myosuite.integrations import camargo2021

    path = camargo2021.dataset_root(biomech_refs_root()) / SUBJECT / TRIAL
    path = path / "emg_data.csv"
    with path.open() as f:
        header = f.readline().strip().split(",")
    raw = np.loadtxt(path, delimiter=",", skiprows=1)
    cfg = EMGFilterConfig(bandpass_hz=None, lowpass_hz=6.0, order=2, normalize="none")
    env = process_emg(np.nan_to_num(raw[:, 1:]), 1000.0, cfg)
    out = {}
    for ch in ("soleus", "gastrocmed"):
        e = np.interp(times, raw[:, 0], env[:, header.index(ch) - 1])
        out[ch] = e / e.max()
    return out


def measured_pf_moment(stature: float) -> float:
    """AB06's peak plantarflexion moment [N m/kg] (mean curve, 20-66 % of the cycle; negative), scaled to *stature*."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
    from myosuite.integrations import camargo2021

    root = camargo2021.dataset_root(biomech_refs_root())
    mass = camargo2021.subject_mass(root, SUBJECT)
    height = camargo2021.subject_data(root, SUBJECT).height
    kc = camargo2021.read_kinetic_cycles(root / SUBJECT / TRIAL, SUBJECT, mass, SPEED)
    curve = np.nanmean(kc.moment[:, :, kc.coordinates.index("ankle_angle")], 0)
    return float(np.nanmin(curve[slice(*PF_WINDOW)])) * stature / height


def emg_driven_pf_moment(body: str) -> float:
    """Peak plantarflexion moment [N m/kg] when every plantarflexor's excitation is AB06's EMG shape at peak 1.

    Gastrocnemii follow the medial gastrocnemius envelope, every other plantarflexor
    the soleus envelope; dorsiflexors stay off.
    """
    d = _drive(body)
    shape = emg_shapes(d.times + d.header_t0)
    names = [d.model.actuator(i).name for i in d.ids]
    exc = np.zeros_like(d.lengths)
    for j, name in enumerate(names):
        if d.plantar[j]:
            exc[:, j] = shape["gastrocmed" if name.startswith("gas") else "soleus"]
    moment, _ = ankle_curves(d, exc)
    return float(np.nanmin(moment[slice(*PF_WINDOW)]))


@pytest.mark.parametrize("body", BODIES)
def test_plantarflexor_capacity_reaches_measured_pushoff(body: str) -> None:
    capacity, stature = capacity_a2(body)
    demand, _ = measured_a2(stature)
    print(f"{body}: capacity A2 {capacity:.2f} W/kg, measured {demand:.2f} W/kg")
    assert capacity >= demand


@pytest.mark.parametrize("body", EMG_BODIES)
def test_emg_shaped_drive_reaches_measured_pf_moment(body: str) -> None:
    """Calf excitation shaped like AB06's calf EMG, peaking at maximal excitation, gives the measured peak
    plantarflexion moment along the clip (a stronger condition than capacity at full activation)."""
    produced = emg_driven_pf_moment(body)
    demand = measured_pf_moment(_stature(_drive(body).model))
    print(
        f"{body}: EMG-shaped peak moment {produced:.2f} N m/kg, measured {demand:.2f} N m/kg"
    )
    assert produced <= demand


HAMARD = "ultrasound/hamard2021/data/JEB_2021/Data.mat"
"""Hamard R, Aeles J, Kelp NY, Feigean R, Hug F, Dick TJM 2021, J Exp Biol 224:jeb242626
(doi:10.1242/jeb.242626); data figshare doi:10.6084/m9.figshare.14251130.v4 (CC BY 4.0)."""


def emg_driven_fascicle_range(body: str, muscle: str) -> tuple[float, float]:
    """Shortest and longest fascicle length [mm] of the mean gait cycle under the EMG-shaped drive."""
    from myosuite.biomechanics import fascicle_gait as fg
    from myosuite.biomechanics import joint_kinetics as jk
    from myosuite.physics import elastic_muscle as em

    d = _drive(body)
    names = [d.model.actuator(i).name for i in d.ids]
    j = names.index(muscle)
    shape = emg_shapes(d.times + d.header_t0)
    p = em.ElasticMuscleParams.from_model(d.model, [d.ids[j]])
    u = shape["gastrocmed" if muscle.startswith("gas") else "soleus"][:, None]
    s = fg.simulate_mtu(p, d.lengths[:, j : j + 1], u, SIM_DT)
    cycle = np.nanmean(jk.cycle_average(s.fiber_length[:, 0], d.times, d.cycles)[0], 0)
    return float(np.nanmin(cycle) * 1e3), float(np.nanmax(cycle) * 1e3)


@pytest.mark.biomech_refs("gait/camargo2021", "clips/camargo2021", HAMARD)
def test_emg_driven_gastrocnemius_fascicles_match_walking_ultrasound() -> None:
    """The elastic calf body's medial gastrocnemius fascicle minimum and maximum over the cycle each lie within
    the 5th-95th percentile of Hamard 2021's subjects' minima and maxima in level walking."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path
    from myosuite.integrations import fascicle_ultrasound as fu

    lo, hi = emg_driven_fascicle_range("calf_elastic", "gasmed_r")
    mm = fu.read_hamard2021(biomech_refs_path(HAMARD))[("MG", "level")].length_mm
    mins, maxs = mm.min(1), mm.max(1)
    print(
        f"model {lo:.1f}-{hi:.1f} mm; subjects' minima "
        f"{np.percentile(mins, 5):.1f}-{np.percentile(mins, 95):.1f}, maxima "
        f"{np.percentile(maxs, 5):.1f}-{np.percentile(maxs, 95):.1f} mm"
    )
    assert np.percentile(mins, 5) <= lo <= np.percentile(mins, 95)
    assert np.percentile(maxs, 5) <= hi <= np.percentile(maxs, 95)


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
