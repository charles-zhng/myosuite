"""``fix_shoulder_damping`` on MuJoCo Warp: damping forces, one step and a passive arm swing
match CPU MuJoCo."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

pytest.importorskip("myo_sim")
wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

from myosuite.core.fullbody_v2 import (  # noqa: E402
    FullbodyV2SpecConfig,
    build_fullbody_v2_spec,
)
from myosuite.core.fullbody_v2 import shoulder_damping as sd  # noqa: E402
from myosuite.core.fullbody_v2.data.ligament_params import coupled_qpos  # noqa: E402

pytestmark = pytest.mark.tier2

FORCE_RTOL = 1e-3
"""Damping force per arm: ``test_fullbody_v2_p1_ligaments_warp``'s force tolerance."""
NENV = 64
ROLLOUT_STEPS, ROLLOUT_ATOL = 250, 0.02
"""0.5 s; joint angle [rad]: ``test_fullbody_v2_p2_midfoot_neck_warp``'s tolerance."""


@pytest.fixture(scope="module", params=["cpu", "cuda:0"])
def device(request: pytest.FixtureRequest) -> str:
    wp.init()
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    return request.param


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    cfg = FullbodyV2SpecConfig(
        enable_elastic_muscles=False,
        fix_hip_extensor_passive=False,
        fix_shoulder_damping=True,
    )
    return build_fullbody_v2_spec(cfg).compile()


def _pose(model: mujoco.MjModel, plane: float, elevation: float) -> np.ndarray:
    return coupled_qpos(
        model,
        {f"elv_angle_{s}": plane for s in sd.SIDES}
        | {f"shoulder_elv_{s}": elevation for s in sd.SIDES},
    )


@pytest.mark.parametrize("distance", [0.0, 30.0])
def test_damping_forces_match_cpu(
    model: mujoco.MjModel, device: str, distance: float
) -> None:
    """Also with the body *distance* m from the origin, where float32 positions are coarser."""
    rng = np.random.default_rng(0)
    qpos = np.stack(
        [
            _pose(model, p, e)
            for p in np.radians([-45.0, 0.0, 45.0, 90.0])
            for e in np.radians([2.0, 10.0, 30.0, 90.0])
        ]
    )
    qpos[:, 0] += distance
    qvel = rng.uniform(-3.0, 3.0, (len(qpos), model.nv))
    cpu = []
    data = mujoco.MjData(model)
    for q, v in zip(qpos, qvel):
        data.qpos[:], data.qvel[:] = q, v
        mujoco.mj_forward(model, data)
        cpu.append(data.qfrc_damper.copy())
    with wp.ScopedDevice(device):
        wm = mjwarp.put_model(model)
        wd = mjwarp.put_data(
            model, data, nworld=len(qpos), nconmax=model.nconmax, njmax=model.njmax
        )
        wd.qpos.assign(qpos.astype(np.float32))
        wd.qvel.assign(qvel.astype(np.float32))
        mjwarp.forward(wm, wd)
        gpu = wd.qfrc_damper.numpy()
    error = np.abs(gpu - np.array(cpu)).max(axis=1)
    scale = np.abs(np.array(cpu)).max(axis=1)
    print(f"{device}: worst relative damping force error {(error / scale).max():.2e}")
    assert (error < FORCE_RTOL * scale).all()


def test_passive_arm_swing_matches_cpu(model: mujoco.MjModel, device: str) -> None:
    data = mujoco.MjData(model)
    data.qpos[:] = _pose(model, np.radians(60.0), np.radians(35.0))
    mujoco.mj_forward(model, data)
    with wp.ScopedDevice(device):
        wm = mjwarp.put_model(model)
        wd = mjwarp.put_data(
            model, data, nworld=1, nconmax=model.nconmax, njmax=model.njmax
        )
        for _ in range(ROLLOUT_STEPS):
            mjwarp.step(wm, wd)
        gpu = wd.qpos.numpy()[0]
    for _ in range(ROLLOUT_STEPS):
        mujoco.mj_step(model, data)
    adr = [model.joint(f"{j}_{s}").qposadr[0] for j in sd.JOINTS for s in sd.SIDES]
    moved = np.abs(data.qpos - _pose(model, np.radians(60.0), np.radians(35.0)))[adr]
    error = np.abs(gpu - data.qpos)[adr]
    print(f"{device}: moved {moved.max():.2f} rad, worst difference {error.max():.2e}")
    assert moved.max() > 0.2
    assert error.max() < ROLLOUT_ATOL


def test_option_runs_in_the_mjlab_twin(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """The mimic task's mjlab twin steps 5 s of random excitation with finite observations."""
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")
    torch = pytest.importorskip("torch")
    pytest.importorskip("mjlab")
    from myosuite import make_env  # noqa: PLC0415
    from myosuite.core.config import EnvConfig  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_V2_ENV_ID  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        compiled_body,
        resolve_model,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.motion import (  # noqa: PLC0415
        write_synthetic_clip,
    )

    body = FullbodyV2SpecConfig(fix_shoulder_damping=True)
    name = resolve_model(V2_MODEL, body)
    clip = tmp_path_factory.mktemp("clips") / "v2.npz"
    write_synthetic_clip(clip, compiled_body(name), 6.0, 1.0, 0.3, 0, model_name=name)
    tk = {"overrides": {"motion.clips": str(clip)}, "body": body}
    env = make_env(
        EnvConfig(MIMIC_V2_ENV_ID, backend="mjlab", num_envs=NENV, task_kwargs=tk),
        device="cuda:0",
    )
    built = env.unwrapped.sim.mj_model
    added = built.tendon(f"robot/{sd.tendon_names('r')[0]}").id
    assert built.tendon_damping[added] > 0
    env.reset()
    nu = env.unwrapped.action_manager.total_action_dim
    gen = torch.Generator(device="cuda:0").manual_seed(0)
    for _ in range(int(round(5.0 / env.unwrapped.step_dt))):
        act = torch.rand((NENV, nu), device="cuda:0", generator=gen)
        obs, *_ = env.step(act)
        assert torch.isfinite(obs["policy"]).all()
    env.close()
