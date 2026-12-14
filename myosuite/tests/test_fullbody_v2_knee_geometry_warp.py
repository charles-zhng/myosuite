"""``fix_gastrocnemius_condyles`` on MuJoCo Warp 4.1 (float32).

The condyle cylinders' wrapped gastrocnemius lengths match float64 CPU MuJoCo within
the wrapping pass's gate, and the calf-calibrated body with the option runs 5 s in the
mjlab twin.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import knee_geometry as kg

pytestmark = pytest.mark.tier2

wp = pytest.importorskip("warp")
mjw = pytest.importorskip("mujoco_warp")
pytest.importorskip("myo_sim")

NENV = 64
SECONDS = 5.0
GASTROC = [f"{h}_{s}_tendon" for s in ("r", "l") for h in ("gasmed", "gaslat")]


def _gpu() -> None:
    if not wp.is_cuda_available():
        pytest.skip("needs a CUDA device")


def _calf_body() -> FullbodyV2SpecConfig:
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant,
    )

    return dataclasses.replace(
        strength_variant("ref_male_calf_elastic"),
        fix_toe_range=True,
        fix_windlass_pulley=True,
        fix_gastrocnemius_condyles=True,
    )


def test_condyle_wrapped_lengths_match_cpu() -> None:
    from myosuite.tests.test_fullbody_v2_p1_wrapping_warp import (  # noqa: PLC0415
        TOL,
        configurations,
        cpu_lengths,
        warp_lengths,
    )

    _gpu()
    cfg = FullbodyV2SpecConfig(
        enable_elastic_muscles=True, fix_gastrocnemius_condyles=True
    )
    model = build_fullbody_v2_spec(cfg).compile()
    qpos, onset = configurations(model)
    q32 = qpos.astype(np.float32).astype(np.float64)
    with wp.ScopedDevice("cuda:0"):
        gpu = warp_lengths(model, q32)
    ids = [model.tendon(n).id for n in GASTROC]
    diff = np.abs(gpu[:, ids] - cpu_lengths(model, q32)[:, ids])
    print(
        f"{len(qpos)} poses ({int(onset.sum())} at wrap onset); max {diff.max():.3e} m"
    )
    assert diff.max() < TOL


def test_calf_body_runs_the_mjlab_twin_for_five_seconds(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """The calf body with the option builds the mimic task's mjlab twin (elastic muscles on
    Warp) and steps 5 s of random excitation in every env with finite observations."""
    _gpu()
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

    body = _calf_body()
    model = resolve_model(V2_MODEL, body)
    clip = tmp_path_factory.mktemp("clips") / "v2.npz"
    write_synthetic_clip(clip, compiled_body(model), 6.0, 1.0, 0.3, 0, model_name=model)
    tk = {"overrides": {"motion.clips": str(clip)}, "body": body}
    env = make_env(
        EnvConfig(MIMIC_V2_ENV_ID, backend="mjlab", num_envs=NENV, task_kwargs=tk),
        device="cuda:0",
    )
    assert (
        env.unwrapped.sim.mj_model.geom(f"robot/{kg.geom_name('gasmed', 'r')}").size[0]
        > 0
    )
    env.reset()
    nu = env.unwrapped.action_manager.total_action_dim
    gen = torch.Generator(device="cuda:0").manual_seed(0)
    for _ in range(int(round(SECONDS / env.unwrapped.step_dt))):
        act = torch.rand((NENV, nu), device="cuda:0", generator=gen)
        obs, *_ = env.step(act)
        assert torch.isfinite(obs["policy"]).all()
    env.close()
