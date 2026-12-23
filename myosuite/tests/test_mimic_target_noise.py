# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Target noise (``noise.target``): smooth drift on the reference clips.

The perturbation has the configured size and bandwidth, every reference quantity comes
from the perturbed trajectory, the lower foot keeps its clean position, the policy's
observation and the reward read the same perturbed library, and zero amplitude leaves
the task bit-identical.
"""

from __future__ import annotations

import contextlib
import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.core.config import EnvConfig
from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_V2_ENV_ID
from myosuite.envs.myo.tasks.mimic.tracking.config import TargetNoiseCfg
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    V2_MODEL,
    ModelInfo,
    compiled_body,
    model_cfg,
    resolve_model,
)
from myosuite.envs.myo.tasks.mimic.tracking.motion import (
    ANCHOR_BODIES,
    build_motion_lib,
    smooth_drift,
    write_synthetic_clip,
)
from myosuite.envs.myo.tasks.mimic.tracking.sampling import ResetSampler
from myosuite.physics.joint_coupling import project_joint_couplings
from myosuite.terms import mimic_track as mt

pytestmark = pytest.mark.tier2

DT = 0.02
NAME = resolve_model(V2_MODEL)
TARGET = TargetNoiseCfg(joint_deg=1.5, root_rot_deg=1.0, copies=3, seed=7)


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("clips") / "v2.npz"
    write_synthetic_clip(
        path, compiled_body(NAME), 6.0, 1.0, 0.3, 0, model_name=V2_MODEL
    )
    return str(path)


@pytest.fixture(scope="module")
def libs(clip: str):
    m = compiled_body(NAME)
    tracked = model_cfg(NAME).tracked_bodies
    clean = build_motion_lib([clip], m, tracked, DT)
    noisy = build_motion_lib([clip], m, tracked, DT, target=TARGET)
    return m, clean, noisy


def test_drift_has_the_set_std_and_no_power_above_the_cutoff() -> None:
    rng = np.random.default_rng(0)
    std, cutoff, dt = 0.02, 2.0, 0.01
    x = smooth_drift(rng, 60000, dt, 200, std, cutoff, 8)
    assert x.shape == (60000, 200)
    assert x.std() == pytest.approx(std, rel=0.05)
    power = np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2
    freq = np.fft.rfftfreq(len(x), dt)
    assert power[freq > 1.05 * cutoff].sum() / power.sum() < 1e-4
    assert power[freq <= cutoff / 2].sum() / power.sum() > 0.3


def test_zero_amplitude_is_bit_identical(clip: str, libs) -> None:
    m, clean, _ = libs
    tracked = model_cfg(NAME).tracked_bodies
    off = build_motion_lib([clip], m, tracked, DT, target=TargetNoiseCfg(copies=4))
    assert off.names == clean.names and off.source_clip == []
    for k, v in clean.frames.items():
        np.testing.assert_array_equal(off.frames[k], v, err_msg=k)
    obs = []
    for over in ({}, {"noise.target.copies": 4, "noise.target.seed": 3}):
        tk = {"overrides": {"motion.clips": clip, **over}}
        env = make_env(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk))
        o, _ = env.reset(seed=2)
        steps = [env.step(np.full(env.action_space.shape, a))[:2] for a in (0.1, 0.4)]
        obs.append((o, steps))
        env.close()
    np.testing.assert_array_equal(obs[0][0], obs[1][0])
    for (o0, r0), (o1, r1) in zip(obs[0][1], obs[1][1], strict=True):
        np.testing.assert_array_equal(o0, o1)
        assert r0 == r1


def test_copies_are_clips_with_the_set_size(clip: str, libs) -> None:
    """``copies`` perturbed clips; each joint drifts by about ``joint_deg`` (std over
    the clip), the root rotation by about ``root_rot_deg`` per axis; seeded."""
    m, clean, noisy = libs
    n = int(clean.clip_len[0])
    assert noisy.names == [f"{clean.names[0]}~target{k}" for k in range(3)]
    assert noisy.source_clip == [0, 0, 0] and (noisy.clip_len == n).all()
    cols = np.asarray(ModelInfo(m).indep_cols)
    q0 = clean.frames["joint_pos"][:, cols]
    R0 = clean.frames["root_rot"]
    jd, rd = [], []
    for k in range(3):
        sl = slice(int(noisy.clip_start[k]), int(noisy.clip_start[k]) + n)
        jd.append(noisy.frames["joint_pos"][sl][:, cols] - q0)
        rel = R0.swapaxes(-1, -2) @ noisy.frames["root_rot"][sl]
        rd.append(mt.so3_log(np, rel.astype(np.float64)))
    jd, rd = np.rad2deg(np.concatenate(jd)), np.rad2deg(np.concatenate(rd))
    assert jd.std() == pytest.approx(TARGET.joint_deg, rel=0.3)
    assert rd.std() == pytest.approx(TARGET.root_rot_deg, rel=0.5)
    tracked = model_cfg(NAME).tracked_bodies
    again = build_motion_lib([clip], m, tracked, DT, target=TARGET)
    np.testing.assert_array_equal(again.frames["joint_pos"], noisy.frames["joint_pos"])
    other = build_motion_lib(
        [clip], m, tracked, DT, target=dataclasses.replace(TARGET, seed=8)
    )
    assert not np.array_equal(other.frames["joint_pos"], noisy.frames["joint_pos"])


def _fk(m: mujoco.MjModel, qpos: np.ndarray, bodies: list[int]) -> np.ndarray:
    d = mujoco.MjData(m)
    out = np.empty((len(qpos), len(bodies), 3))
    for k, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        out[k] = d.xpos[bodies]
    return out


def _qpos(m: mujoco.MjModel, lib, sl: slice) -> np.ndarray:
    info = ModelInfo(m)
    fr = lib.frames
    q = np.tile(m.qpos0, (len(fr["root_pos"][sl]), 1))
    q[:, info.root_qadr : info.root_qadr + 3] = fr["root_pos"][sl]
    q[:, info.root_qadr + 3 : info.root_qadr + 7] = mt.mat_to_quat(
        np, fr["root_rot"][sl].astype(np.float64)
    )
    q[:, info.joint_qadr] = fr["joint_pos"][sl]
    project_joint_couplings(info.couplings, q, np.zeros((len(q), m.nv)))
    return q


def test_reference_quantities_come_from_the_perturbed_trajectory(libs) -> None:
    """Body positions are the forward kinematics of the perturbed root and joints, and
    the velocities are their rates."""
    m, _, noisy = libs
    tracked = [m.body(b).id for b in model_cfg(NAME).tracked_bodies]
    sl = slice(int(noisy.clip_start[1]), int(noisy.clip_end[1]) + 1)
    pos = _fk(m, _qpos(m, noisy, sl), tracked)
    np.testing.assert_allclose(noisy.frames["body_pos"][sl], pos, atol=2e-5)
    fr = noisy.frames
    cols = np.asarray(ModelInfo(m).indep_cols)
    jv = np.gradient(fr["joint_pos"][sl][:, cols].astype(np.float64), DT, axis=0)
    np.testing.assert_allclose(fr["joint_vel"][sl][1:-1, cols], jv[1:-1], atol=2e-3)
    v = np.gradient(fr["root_pos"][sl].astype(np.float64), DT, axis=0)
    np.testing.assert_allclose(fr["root_qvel"][sl][1:-1, :3], v[1:-1], atol=2e-3)


def test_the_feet_keep_their_stance_weighted_position(libs) -> None:
    """The stance-weighted mean of the feet's offsets is zero in every frame (weights
    ``exp(-(z - min z) / anchor_m)`` of the clean heights), so a foot that carries the
    stance alone keeps its clean position; the feet themselves do move."""
    m, clean, noisy = libs
    feet = [[m.body(b).id for b in side] for side in ANCHOR_BODIES]
    n = int(clean.clip_len[0])
    c = _fk(m, _qpos(m, clean, slice(0, n)), sum(feet, []))
    c = np.stack([c[:, :2].mean(1), c[:, 2:].mean(1)], 1)
    z = c[..., 2]
    w = np.exp(-(z - z.min(1, keepdims=True)) / TARGET.anchor_m)
    w /= w.sum(1, keepdims=True)
    for k in range(3):
        s = int(noisy.clip_start[k])
        p = _fk(m, _qpos(m, noisy, slice(s, s + n)), sum(feet, []))
        p = np.stack([p[:, :2].mean(1), p[:, 2:].mean(1)], 1)
        anchored = (w[..., None] * (p - c)).sum(1)
        assert np.abs(anchored).max() < 5e-5, np.abs(anchored).max()  # float32 frames
        assert np.abs(p - c).max() > 1e-3


@contextlib.contextmanager
def _envs(clip: str):  # noqa: ANN202
    """A perturbed-library env and a clean one on *clip*, closed on exit."""
    over = {"motion.clips": clip, "noise.target.joint_deg": 1.5,
            "noise.target.root_rot_deg": 1.0, "noise.target.copies": 3}  # fmt: skip
    noisy = make_env(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs={"overrides": over}))
    try:
        clean = make_env(
            EnvConfig(
                MIMIC_V2_ENV_ID, task_kwargs={"overrides": {"motion.clips": clip}}
            )
        )
        try:
            yield noisy, clean
        finally:
            clean.close()
    finally:
        noisy.close()


@pytest.mark.xfail(
    strict=True,
    reason="g94: the default's lumbar master range (-9.0/+3.6 deg) and thoracic levels "
    "(+/-2.9 deg) are narrow against the 1.5 deg drift: the reset clips the perturbed "
    "joints to their ranges. 27 of 60 resets deviate from the perturbed reference by more "
    "than 0.1 of their deviation from the clean clip (32 of 60 before 2026-12-22)",
)
def test_reset_state_is_the_perturbed_reference(clip: str) -> None:
    """Its reset states are the perturbed reference (deviation ~0 against it, not
    against the clean clip)."""
    with _envs(clip) as (noisy, clean):
        un, lib_c = noisy.unwrapped, clean.unwrapped.motion
        for seed in range(10):
            noisy.reset(seed=seed)
            f = un.frame
            s, feats = un._state_features()
            fc = f % int(lib_c.clip_len[0]) + int(lib_c.clip_start[0])
            dev_n = mt.deviation(np, s, feats, un.motion.ref(f), "rel_site")
            dev_c = mt.deviation(np, s, feats, lib_c.ref(fc), "rel_site")
            assert float(dev_n) < 0.1 * float(dev_c), seed


def test_observation_and_reward_read_the_perturbed_library(clip: str) -> None:
    """The env's library is the perturbed one; an env given that library otherwise
    clean observes and earns exactly the same."""
    with _envs(clip) as (noisy, clean):
        un, uc = noisy.unwrapped, clean.unwrapped
        assert len(un.motion.names) == 3 and un.motion.names[0].endswith("~target0")
        o_n, _ = noisy.reset(seed=4)
        uc._motion = un.motion
        uc._sampler = ResetSampler(un.motion, uc.task.reset, uc.max_step_reward)
        o_c, _ = clean.reset(seed=4)
        np.testing.assert_array_equal(o_n, o_c)
        for a in (0.2, 0.5, 0.3):
            sn, sc = (
                noisy.step(np.full(noisy.action_space.shape, a)),
                clean.step(np.full(clean.action_space.shape, a)),
            )
            np.testing.assert_array_equal(sn[0], sc[0])
            assert sn[1] == sc[1]
