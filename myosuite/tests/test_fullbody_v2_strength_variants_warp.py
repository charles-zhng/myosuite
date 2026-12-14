"""Strength-calibrated ``myofullbody_v2`` variants on MuJoCo Warp and the mjlab twin."""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import strength_variants as sv

pytest.importorskip("myo_sim")
wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")
torch = pytest.importorskip("torch")

pytestmark = pytest.mark.tier2

NWORLD = 1024
SECONDS = 5.0
ROTATORS = "+deep_hip_rotators"
"""Name suffix: the variant on its base body with ``enable_deep_hip_rotators``."""


def _gpu() -> None:
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")


def _variant(name: str):  # noqa: ANN202
    if not name.endswith(ROTATORS):
        return sv.strength_variant(name)
    name = name.removesuffix(ROTATORS)
    base = FullbodyV2SpecConfig.rigid(
        enable_elastic_muscles=name.endswith("_elastic"), enable_deep_hip_rotators=True
    )
    return sv.strength_variant(name, base)


@pytest.mark.parametrize(
    "name",
    [
        "ref_male_rigid",
        "AB06_rigid",
        "AB07_rigid",
        "ref_male_native_rigid",
        "ref_male_rigid" + ROTATORS,
        "ref_male_pcsa",
    ],
)
def test_batched_five_second_rollouts_are_stable(name: str) -> None:
    """1024 worlds of the variant (``discrete``) dropped 5 cm: half passive, half random
    excitation resampled every 50 ms, 5 s; every world stays finite, ``|qvel| < 1e3``."""
    _gpu()
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    cfg = _variant(name)
    m = build_fullbody_v2_spec(cfg).compile()
    assert int(m.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_DISCRETE)
    probe = fp.KinematicProbe(m)
    q0 = probe.default_qpos()
    q0[2] += 0.05
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(0)
    hold = int(round(0.05 / m.opt.timestep))
    steps = int(round(SECONDS / m.opt.timestep))
    excite = np.arange(NWORLD) >= NWORLD // 2
    with wp.ScopedDevice("cuda:0"):
        wm = mjwarp.put_model(m)
        wm.opt.warn_overflow = 0
        wd = mjwarp.put_data(m, d, nworld=NWORLD, nconmax=m.nconmax, njmax=m.njmax)
        mjwarp.step(wm, wd)
        with wp.ScopedCapture() as capture:
            for _ in range(hold):
                mjwarp.step(wm, wd)
        qvel_max = 0.0
        for _ in range(steps // hold):
            ctrl = rng.uniform(0.0, 1.0, (NWORLD, m.nu)) * excite[:, None]
            wd.ctrl.assign(ctrl.astype(np.float32))
            wp.capture_launch(capture.graph)
            qvel_max = max(qvel_max, float(np.nanmax(np.abs(wd.qvel.numpy()))))
        wp.synchronize()
        q = wd.qpos.numpy()
    print(name, "max |qvel|", qvel_max)
    assert np.isfinite(q).all()
    assert qvel_max < 1e3


@pytest.mark.parametrize(
    "name",
    [
        "ref_male_rigid",
        "ref_male_elastic",
        "ref_male_native_rigid",
        "ref_male_rigid" + ROTATORS,
        "ref_male_elastic" + ROTATORS,
        "ref_male_pcsa",
    ],
)
def test_variant_runs_the_mjlab_twin(
    name: str, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """The variant body builds the registered task's mjlab twin and steps."""
    _gpu()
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

    body = _variant(name)
    model = resolve_model(V2_MODEL, body)
    clip = tmp_path_factory.mktemp("clips") / "v2.npz"
    write_synthetic_clip(clip, compiled_body(model), 1.5, 1.0, 0.3, 0, model_name=model)
    tk = {"overrides": {"motion.clips": str(clip)}, "body": body}
    env = make_env(
        EnvConfig(MIMIC_V2_ENV_ID, backend="mjlab", num_envs=4, task_kwargs=tk),
        device="cuda:0",
    )
    sim = env.unwrapped.sim
    if not body.enable_elastic_muscles:
        f = np.asarray(body.strength_factors)
        gain = sim.mj_model.actuator_gainprm[:, 2]
        base = build_fullbody_v2_spec(
            dataclasses.replace(body, strength_factors=None)
        ).compile()
        np.testing.assert_allclose(gain, base.actuator_gainprm[:, 2] * f, rtol=1e-6)
    env.reset()
    nu = env.unwrapped.action_manager.total_action_dim
    for _ in range(5):
        obs, rew, term, trunc, _ = env.step(torch.full((4, nu), 0.2, device="cuda:0"))
        assert torch.isfinite(obs["policy"]).all()
    env.close()
