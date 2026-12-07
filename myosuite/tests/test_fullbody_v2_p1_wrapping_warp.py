"""P1.4 wrapping pass on MuJoCo Warp 4.1 (float32): tendon lengths against float64 CPU MuJoCo.

Configurations: single-joint sweeps of every independent joint, poses bisected to
the wrap onset of every geom wrap along those sweeps (the tendon just touching
the geom, +-1e-6 and +-1e-4 rad), and random poses. Both backends get the same
float32-rounded ``qpos``, so the difference is the wrap geometry alone.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import fullbody_parity as fp
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec

pytestmark = pytest.mark.tier2

wp = pytest.importorskip("warp")
mjw = pytest.importorskip("mujoco_warp")

TOL = 1e-4
"""Phase 2 gate: CPU/Warp wrapped length < 1e-4 m."""


def _active(model: mujoco.MjModel, data: mujoco.MjData) -> set[tuple[int, int]]:
    """(tendon, geom) pairs whose geom wrap is engaged."""
    obj = data.wrap_obj.reshape(-1)
    out = set()
    for t in range(model.ntendon):
        a, n = data.ten_wrapadr[t], data.ten_wrapnum[t]
        out.update((t, int(g)) for g in obj[a : a + n] if g >= 0)
    return out


def configurations(
    model: mujoco.MjModel, *, n_sweep: int = 41, n_random: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Coupling-projected ``qpos`` rows, and a mask of the wrap-onset rows."""
    probe = fp.KinematicProbe(model)
    q0 = probe.default_qpos()
    rows, onset = [], []

    def state(q: np.ndarray) -> set[tuple[int, int]]:
        probe.set(q)
        return _active(model, probe.data)

    for j in fp.independent_joints(model, probe.couplings):
        adr = model.jnt_qposadr[j]
        lo, hi = fp.joint_sweep_range(model, j)
        angles = np.linspace(lo, hi, n_sweep)
        prev = None
        for k, a in enumerate(angles):
            q = q0.copy()
            q[adr] = a
            cur = state(q)
            rows.append(probe.data.qpos.copy())
            onset.append(False)
            if prev is not None and cur != prev:
                x0, x1, s0 = angles[k - 1], a, prev
                for _ in range(40):
                    xm = 0.5 * (x0 + x1)
                    qm = q0.copy()
                    qm[adr] = xm
                    if state(qm) == s0:
                        x0 = xm
                    else:
                        x1 = xm
                for eps in (-1e-4, -1e-6, 0.0, 1e-6, 1e-4):
                    qe = q0.copy()
                    qe[adr] = 0.5 * (x0 + x1) + eps
                    probe.set(qe)
                    rows.append(probe.data.qpos.copy())
                    onset.append(True)
            prev = cur
    rng = np.random.default_rng(0)
    ind = fp.independent_joints(model, probe.couplings)
    for _ in range(n_random):
        q = q0.copy()
        for j in ind:
            q[model.jnt_qposadr[j]] = rng.uniform(*fp.joint_sweep_range(model, j))
        probe.set(q)
        rows.append(probe.data.qpos.copy())
        onset.append(False)
    return np.array(rows), np.array(onset)


def cpu_lengths(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """float64 tendon lengths at each ``qpos`` row."""
    data = mujoco.MjData(model)
    out = np.empty((len(qpos), model.ntendon))
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_tendon(model, data)
        out[i] = data.ten_length
    return out


def warp_lengths(
    model: mujoco.MjModel, qpos: np.ndarray, *, batch: int = 2048
) -> np.ndarray:
    """float32 MuJoCo Warp tendon lengths, one world per ``qpos`` row."""
    wm = mjw.put_model(model)
    out = []
    for start in range(0, len(qpos), batch):
        q = qpos[start : start + batch]
        wd = mjw.put_data(
            model, mujoco.MjData(model), nworld=len(q), nconmax=8, njmax=64
        )
        wd.qpos.assign(q.astype(np.float32))
        mjw.kinematics(wm, wd)
        mjw.com_pos(wm, wd)
        mjw.tendon(wm, wd)
        wp.synchronize()
        out.append(wd.ten_length.numpy().astype(np.float64))
    return np.concatenate(out)


@pytest.mark.parametrize("fingers", [False, True])
def test_wrapped_lengths_match_cpu(fingers: bool) -> None:
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    cfg = FullbodyV2SpecConfig(enable_v4_wraps=True)
    model = build_fullbody_v2_spec(
        dataclasses.replace(cfg, enable_fingers=fingers)
    ).compile()
    qpos, onset = configurations(model)
    q32 = qpos.astype(np.float32).astype(np.float64)
    with wp.ScopedDevice("cuda:0"):
        gpu = warp_lengths(model, q32)
    diff = np.abs(gpu - cpu_lengths(model, q32))
    t, i = np.unravel_index(np.argmax(diff.T), diff.T.shape)
    print(
        f"fingers={fingers}: {len(qpos)} poses ({int(onset.sum())} at wrap onset); "
        f"max |L_warp - L_cpu| {diff.max():.3e} m ({model.tendon(int(t)).name}), "
        f"at onset {diff[onset].max():.3e} m, median {np.median(diff):.1e} m"
    )
    assert onset.sum() > 100
    assert diff.max() < TOL
