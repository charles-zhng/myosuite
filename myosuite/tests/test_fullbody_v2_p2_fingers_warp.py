"""P2.9 hand pass on MuJoCo Warp: CPU parity of the hand scenarios and contact buffers."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import hand_strength as hs
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2 import anatomy_fingers as af
from myosuite.core.fullbody_v2.contacts import SIDES, warp_buffer_usage

pytest.importorskip("myo_sim")
wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

pytestmark = pytest.mark.tier2

if not wp.is_cuda_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

FINGERS = FullbodyV2SpecConfig(enable_fingers=True)
NWORLD = 8
PARITY_STEPS = 10
"""Steps over which Warp (float32) must follow CPU before contact chaos sets in."""
PARITY_ATOL = 2e-3
"""Hand-joint angle tolerance [rad] after :data:`PARITY_STEPS`."""
RUN_STEPS = 400


def _setup(scenario: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = hs.rig_spec(FINGERS, scenario).compile()
    return model, hs.scenario_data(model, scenario)


def _warp(model: mujoco.MjModel, data: mujoco.MjData, nconmax: int):
    wm = mjwarp.put_model(model)
    wm.opt.warn_overflow = 0
    wd = mjwarp.put_data(
        model, data, nworld=NWORLD, nconmax=nconmax, njmax=FINGERS.njmax
    )
    wd.ctrl.assign(np.tile(data.ctrl.astype(np.float32), (NWORLD, 1)))
    wd.xfrc_applied.assign(
        np.tile(data.xfrc_applied.astype(np.float32), (NWORLD, 1, 1))
    )
    return wm, wd


def _hand_qadr(model: mujoco.MjModel) -> np.ndarray:
    return np.array(
        [
            model.jnt_qposadr[model.joint(f"{stem}_{s}").id]
            for stem in af.joint_ranges()
            for s in SIDES
        ]
    )


def _hand_penetration(model: mujoco.MjModel, wd) -> float:
    hand = np.zeros(model.ngeom, bool)
    for s in SIDES:
        hand[af.hand_geom_ids(model, s)] = True
    n = min(int(wd.nacon.numpy()[0]), int(wd.naconmax))
    geom = wd.contact.geom.numpy()[:n]
    dist = wd.contact.dist.numpy()[:n]
    sel = hand[geom[:, 0]] & hand[geom[:, 1]]
    return float(max(0.0, -dist[sel].min())) if sel.any() else 0.0


@pytest.mark.parametrize("scenario", ["fist", "pinch", "floor"])
def test_warp_follows_cpu(scenario: str) -> None:
    model, data = _setup(scenario)
    wm, wd = _warp(model, data, FINGERS.nconmax)
    for _ in range(PARITY_STEPS):
        mujoco.mj_step(model, data)
        mjwarp.step(wm, wd)
    wp.synchronize()
    adr = _hand_qadr(model)
    q = wd.qpos.numpy()[:, adr]
    np.testing.assert_allclose(
        q, np.broadcast_to(data.qpos[adr], q.shape), atol=PARITY_ATOL
    )


@pytest.mark.parametrize("scenario", ["fist", "pinch", "grip", "floor"])
def test_warp_scenario_buffers_and_penetration(scenario: str) -> None:
    model, data = _setup(scenario)
    wm, wd = _warp(model, data, FINGERS.nconmax)
    worst = 0.0
    peak = (0, 0)
    pose_from = RUN_STEPS - int(round(hs.AVERAGE_S / model.opt.timestep))
    for k in range(RUN_STEPS):
        mjwarp.step(wm, wd)
        if k % 10 == 9:
            wp.synchronize()
            if k >= pose_from:
                worst = max(worst, _hand_penetration(model, wd))
            u = warp_buffer_usage(wd)
            peak = (max(peak[0], u.max_contacts), max(peak[1], u.max_constraints))
    usage = warp_buffer_usage(wd)
    print(
        scenario, "peak contacts/rows", peak, "pool", usage.pool_fraction, "pen", worst
    )
    assert usage.ok, usage
    assert np.isfinite(wd.qpos.numpy()).all()
    assert worst < 0.002


def test_overflow_is_detected() -> None:
    """The buffer check sees an overflow when the contact pool is too small."""
    model, data = _setup("fist")
    wm, wd = _warp(model, data, nconmax=4)
    for _ in range(20):
        mjwarp.step(wm, wd)
    wp.synchronize()
    assert not warp_buffer_usage(wd).ok
