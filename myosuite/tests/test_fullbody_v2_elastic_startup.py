"""Startup of the default body's elastic-tendon muscles after a proper reset.

The reset (``mj_forward`` on the reset pose, then ``CpuElasticRuntime.reset``) puts every
fibre at static equilibrium, so a passive rollout with the root pinned starts without a
muscle-driven transient, alike on both sides. Measured on the default body (pinned root,
default pose, zero control, 2 ms step): largest initial joint acceleration 464 rad/s^2
(ankle), largest joint speed in the first 0.2 s 3.25 rad/s (ankle, at 16 ms), largest
tendon force 0.063 F_max. Calling ``reset`` on an ``MjData`` whose ``actuator_length`` was
never computed (no ``mj_forward``) starts every fibre at its minimum length: tendon
forces up to 21.5 F_max, 55,800 rad/s^2 and 111.6 rad/s at both ankles in the first step.
"""

from __future__ import annotations

import functools

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics.fullbody_parity import pinned_root_spec
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.physics import elastic_muscle as em
from myosuite.physics.joint_coupling import JointCouplings, project_joint_couplings

pytestmark = pytest.mark.tier2

ROLLOUT_S = 0.2
QACC_BOUND = 2000.0
"""rad/s^2; 4x the measured 464, a 120th of the unforwarded start."""
QVEL_BOUND = 10.0
"""rad/s; 3x the measured 3.25, a 11th of the unforwarded start."""
TENDON_FORCE_BOUND = 0.2
"""Largest tendon force at reset over F_max; measured 0.063 (21.5 unforwarded)."""


@functools.cache
def _pinned() -> mujoco.MjModel:
    spec = pinned_root_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig()))
    return em.compile_spec(spec)


def _hinges(m: mujoco.MjModel) -> tuple[np.ndarray, list[str]]:
    js = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    return np.asarray(m.jnt_dofadr[js]), [m.joint(j).name for j in js]


@functools.cache
def _startup() -> tuple[np.ndarray, np.ndarray, float]:
    """``(qacc0, peak |qvel| over ROLLOUT_S, largest tendon force / F_max)`` per hinge."""
    m = _pinned()
    dofs, _ = _hinges(m)
    rt = em.CpuElasticRuntime.acquire(m)
    assert rt is not None
    try:
        d = mujoco.MjData(m)
        project_joint_couplings(JointCouplings.from_model(m), d.qpos, d.qvel)
        mujoco.mj_forward(m, d)
        rt.reset(m, d)
        ids = em.elastic_actuator_ids(m)
        f_max = em.ElasticMuscleParams.from_model(m).f_max
        tendon = float(np.max(-d.actuator_force[ids] / f_max))
        qacc0 = d.qacc[dofs].copy()
        peak = np.zeros(len(dofs))
        for _ in range(round(ROLLOUT_S / m.opt.timestep)):
            mujoco.mj_step(m, d)
            peak = np.maximum(peak, np.abs(d.qvel[dofs]))
    finally:
        rt.release()
    return qacc0, peak, tendon


def test_reset_starts_the_tendons_near_slack() -> None:
    assert _startup()[2] < TENDON_FORCE_BOUND


def test_reset_bounds_every_initial_joint_acceleration() -> None:
    qacc0 = np.abs(_startup()[0])
    names = _hinges(_pinned())[1]
    worst = int(np.argmax(qacc0))
    assert qacc0[worst] < QACC_BOUND, f"{names[worst]}: {qacc0[worst]:.0f} rad/s^2"


def test_pinned_passive_rollout_is_bounded_and_symmetric() -> None:
    peak = _startup()[1]
    names = _hinges(_pinned())[1]
    worst = int(np.argmax(peak))
    assert peak[worst] < QVEL_BOUND, f"{names[worst]}: {peak[worst]:.1f} rad/s"
    pairs = [
        (n, n[:-2] + "_r") for n in names if n.endswith("_l") and n[:-2] + "_r" in names
    ]
    assert any(n.startswith("ankle_angle") for n, _ in pairs)
    for left, right in pairs:
        pl, pr = peak[names.index(left)], peak[names.index(right)]
        assert abs(pl - pr) <= 1e-6 + 1e-3 * max(pl, pr), f"{left} {pl} vs {right} {pr}"
