# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Correlated signal-dependent motor noise sized to isometric force variability.

``MotorNoiseCfg.isometric_force_cv()`` must give a muscle held isometric at a constant
excitation a force coefficient of variation inside the measured range of isometric
torque and force, 0.5-3.3 % (Hamilton, Jones & Wolpert 2004, Exp Brain Res
157:417-430; Jones, Hamilton & Wolpert 2002, J Neurophysiol 88:1533-1544), at every
force level (constant CV: the SD grows with the mean), with most of the fluctuation
power below 2 Hz (Taylor, Christou & Enoka 2003, J Neurophysiol 90:1350-1361). The
force is analysed as Jones et al. did: 4 s segments, each detrended with a second-order
polynomial.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_V2_ENV_ID
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    V2_MODEL,
    compiled_body,
    resolve_model,
)
from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip
from myosuite.physics import elastic_muscle as em
from myosuite.terms.base_action import MotorNoiseCfg, advance_motor_noise, motor_noise

pytestmark = pytest.mark.tier2

CV_RANGE = (0.005, 0.033)
LEVELS = (0.1, 0.3, 0.6)
MUSCLES = ("soleus_r", "vaslat_r", "tibant_r")
CTRL_DT = 0.02
SEGMENT_S, SEGMENTS, WARMUP_S = 4.0, 5, 1.0
DEFAULT = FullbodyV2SpecConfig()
"""The default body (elastic leg muscles), which training uses."""


def _isometric_forces(
    cfg: MotorNoiseCfg, level: float, seed: int
) -> tuple[np.ndarray, float]:
    """``(T, n)`` tendon forces (N) of :data:`MUSCLES` and one native muscle held at the
    default pose with excitation *level* under the noise *cfg*, sampled every physics step."""
    m = compiled_body(resolve_model(V2_MODEL, DEFAULT))
    m.opt.disableflags |= int(
        mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    )
    native = int(np.flatnonzero(m.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE)[0])
    ids = np.array([m.actuator(n).id for n in MUSCLES] + [native])
    assert em.elastic_actuator_mask(m)[ids[:-1]].all()
    d = mujoco.MjData(m)
    q0 = m.qpos0.copy()
    skip = round(CTRL_DT / m.opt.timestep)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(len(ids))
    rho = cfg.rho(CTRL_DT)
    n_ctrl = round((WARMUP_S + SEGMENTS * SEGMENT_S) / CTRL_DT)
    out = np.empty((n_ctrl * skip, len(ids)))
    with em.install_cpu_callbacks():
        mujoco.mj_forward(m, d)
        em.initialize_fiber_lengths(m, d)
        for k in range(n_ctrl):
            z = advance_motor_noise(z, rng.standard_normal(len(ids)), rho, np)
            d.ctrl[ids] = motor_noise(np.full(len(ids), level), z, 0.0,
                                      cfg.signal_dependent_std, 0.0, np)  # fmt: skip
            for s in range(skip):
                d.qpos[:], d.qvel[:] = q0, 0.0
                mujoco.mj_step(m, d)
                out[k * skip + s] = -d.actuator_force[ids]
    return out[round(WARMUP_S / m.opt.timestep) :], m.opt.timestep


def _segments(force: np.ndarray, dt: float) -> np.ndarray:
    """``(segments, T, n)`` 4 s segments, each minus its fitted second-order polynomial."""
    n = round(SEGMENT_S / dt)
    seg = force[: SEGMENTS * n].reshape(SEGMENTS, n, -1)
    t = np.arange(n) * dt
    basis = np.stack([np.ones(n), t, t * t], 1)
    coef = np.linalg.lstsq(basis, seg.transpose(1, 0, 2).reshape(n, -1), rcond=None)[0]
    trend = (basis @ coef).reshape(n, SEGMENTS, -1).transpose(1, 0, 2)
    return seg - trend


@pytest.fixture(scope="module")
def isometric() -> dict[float, tuple[np.ndarray, np.ndarray, float]]:
    """Per level: ``(mean force, detrended segments, dt)``."""
    cfg = MotorNoiseCfg.isometric_force_cv()
    out = {}
    for i, level in enumerate(LEVELS):
        force, dt = _isometric_forces(cfg, level, seed=i)
        out[level] = (force.mean(0), _segments(force, dt), dt)
    return out


@pytest.mark.slow
def test_isometric_force_cv_in_measured_range(isometric) -> None:
    """Every muscle, every level: CV inside 0.5-3.3 %, and near-constant across levels."""
    cvs = []
    for level, (mean, seg, _) in isometric.items():
        cv = seg.std(1).mean(0) / mean
        print(
            f"excitation {level}: force {np.round(mean, 1)} N, CV {np.round(100 * cv, 3)} %"
        )
        assert (mean > 0).all()
        assert ((cv > CV_RANGE[0]) & (cv < CV_RANGE[1])).all(), (level, cv)
        cvs.append(cv)
    cvs = np.array(cvs)
    assert (cvs.max(0) / cvs.min(0) < 2.0).all(), cvs


@pytest.mark.slow
def test_isometric_force_fluctuations_mostly_below_2_hz(isometric) -> None:
    for level, (_, seg, dt) in isometric.items():
        power = (
            np.abs(np.fft.rfft(seg * np.hanning(seg.shape[1])[:, None], axis=1)) ** 2
        )
        freq = np.fft.rfftfreq(seg.shape[1], dt)
        frac = power[:, (freq > 0) & (freq <= 2.0)].sum((0, 1)) / power[
            :, freq > 0
        ].sum((0, 1))
        print(f"excitation {level}: power fraction below 2 Hz {np.round(frac, 3)}")
        assert (frac > 0.5).all(), (level, frac)


def test_cfg_correlation_and_white_default() -> None:
    cfg = MotorNoiseCfg.isometric_force_cv()
    assert (
        cfg.signal_dependent_std > 0 and cfg.constant_std == 0 and cfg.correlation_s > 0
    )
    assert cfg.rho(0.02) == pytest.approx(np.exp(-0.02 / cfg.correlation_s))
    assert MotorNoiseCfg(signal_dependent_std=0.1).rho(0.02) == 0.0
    with pytest.raises(ValueError):
        MotorNoiseCfg(correlation_s=-1.0)


def test_correlated_factor_is_stationary_with_the_set_correlation() -> None:
    """The factor stays N(0, 1) and its lag-1 correlation is ``rho``."""
    rng = np.random.default_rng(0)
    rho, n, k = 0.85, 20000, 64
    z = rng.standard_normal(k)
    rows = []
    for _ in range(n):
        z = advance_motor_noise(z, rng.standard_normal(k), rho, np)
        rows.append(z)
    x = np.array(rows)
    assert abs(x.std() - 1) < 0.02
    lag1 = (x[1:] * x[:-1]).mean() / (x * x).mean()
    assert abs(lag1 - rho) < 0.01


# ---------------------------------------------------------------- the CPU task


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("clips") / "v2.npz"
    write_synthetic_clip(path, compiled_body(resolve_model(V2_MODEL)), 1.5, 1.0, 0.3, 0,
                         model_name=V2_MODEL)  # fmt: skip
    return str(path)


def _task(clip: str, noise: MotorNoiseCfg | None) -> dict:
    over = {"motion.clips": clip, "reset.mode": "start"}
    if noise is not None:
        over |= {"noise.motor.signal_dependent_std": noise.signal_dependent_std,
                 "noise.motor.correlation_s": noise.correlation_s}  # fmt: skip
    return {"preset": "fullbody_v2_activation", "overrides": over, "body": DEFAULT}


def _ctrl_rollout(
    clip: str, noise: MotorNoiseCfg | None, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    env = make_env(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=_task(clip, noise)))
    try:
        u = env.unwrapped
        obs, _ = env.reset(seed=seed)
        ctrl, obs_all = [], [obs]
        for a in (0.2, 0.5, 0.3, 0.4):
            obs, *_ = env.step(np.full(u.model.nu, a))
            ctrl.append(u.data.ctrl.copy())
            obs_all.append(obs)
    finally:
        env.close()  # releases the process-global CPU callbacks (mjlab compiles fail under them)
    return np.array(ctrl), np.array(obs_all)


def test_cpu_task_noise_is_seeded_and_reaches_elastic_muscles(clip: str) -> None:
    """``noise.motor`` on the CPU task: ``reset(seed)`` fixes the noise, another seed
    changes it, every muscle (elastic ones included) is noised, and without it the
    ctrl is the action."""
    noise = MotorNoiseCfg.isometric_force_cv()
    c3, o3 = _ctrl_rollout(clip, noise, 3)
    c3b, o3b = _ctrl_rollout(clip, noise, 3)
    c4, _ = _ctrl_rollout(clip, noise, 4)
    np.testing.assert_array_equal(c3, c3b)
    np.testing.assert_array_equal(o3, o3b)
    assert not np.array_equal(c3, c4)
    clean, _ = _ctrl_rollout(clip, None, 3)
    np.testing.assert_array_equal(clean[1], np.full(clean.shape[1], 0.5))
    m = compiled_body(resolve_model(V2_MODEL, DEFAULT))
    elastic = em.elastic_actuator_mask(m)
    rel = c3[1] / 0.5 - 1
    assert elastic.any() and (rel[elastic] != 0).all() and (rel[~elastic] != 0).all()
    assert np.abs(rel).max() < 6 * noise.signal_dependent_std


def test_mjlab_noise_reaches_elastic_muscles(clip: str) -> None:
    """The mjlab twin noises the elastic (user-dynamics) muscles too, with the
    stationary std and the set step-to-step correlation."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("mjlab")
    noise = MotorNoiseCfg.isometric_force_cv()
    tk = {**_task(clip, noise), "model": V2_MODEL}
    env = make_env(EnvConfig(MIMIC_V2_ENV_ID, backend="mjlab", num_envs=8, task_kwargs=tk),
                   device="cpu")  # fmt: skip
    u = env.unwrapped
    from myosuite.envs.myo.backends.mjlab.tasks.mimic_tracking.env_cfg import ENTITY

    term = u.action_manager.get_term(next(iter(u.cfg.actions)))
    ctrl_ids = u.scene[ENTITY].indexing.ctrl_ids.cpu().numpy()
    elastic = em.elastic_actuator_mask(u.sim.mj_model)[ctrl_ids]
    rho = noise.rho(u.step_dt)
    actions = torch.full((u.num_envs, term.action_dim), 0.5)
    rows = []
    for _ in range(400):
        term.process_actions(actions)
        rows.append(term.processed_action.clone())
    env.close()
    z = (torch.stack(rows).numpy() / 0.5 - 1) / noise.signal_dependent_std
    assert elastic.any() and rho > 0
    for cols in (elastic, ~elastic):
        x = z[..., cols]
        assert abs(x.std() - 1) < 0.05
        lag1 = (x[1:] * x[:-1]).mean() / (x * x).mean()
        assert abs(lag1 - rho) < 0.03
