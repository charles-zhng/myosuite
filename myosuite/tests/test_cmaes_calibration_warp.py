"""GPU tests of the strength calibration: MuJoCo Warp per-world parameters, CUDA evaluator."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch

wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

from myosuite.biomechanics import cmaes_calibration as cc  # noqa: E402
from myosuite.biomechanics.cmaes import CMAESConfig  # noqa: E402
from myosuite.biomechanics.cmaes_calibration_warp import WarpTorqueEvaluator  # noqa: E402
from myosuite.tests.test_cmaes_calibration import _leg_protocol  # noqa: E402

pytestmark = pytest.mark.tier2


def _require_gpu() -> None:
    wp.init()
    if not wp.is_cuda_available() or not torch.cuda.is_available():
        pytest.skip("CUDA device required")


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )

    return build_fullbody_v2_spec(FullbodyV2SpecConfig()).compile()


@pytest.mark.parametrize("active_only", [False, True])
def test_warp_per_world_parameters_match_cpu(
    model: mujoco.MjModel, active_only: bool
) -> None:
    """Each world's own gainprm/biasprm/lengthrange: Warp float32 == CPU float64."""
    _require_gpu()
    g = cc.probe_protocol(model, _leg_protocol(active_only=active_only))
    p = cc.group_parameterisation(list(g.names), grouping="muscle")
    th = np.random.default_rng(0).normal(0.0, 0.25, (6, p.size))
    th[0] = 0.0
    kf, kl = p.multipliers(th)
    ev = WarpTorqueEvaluator(model, g, nworld=256)
    t_w = ev.torque_from_multipliers(kf, kl)
    t_cpu = np.stack([cc.torque_numpy(g, kf[b], kl[b]) for b in range(len(th))])
    scale = np.abs(t_cpu).max()
    err = np.abs(t_w - t_cpu).max() / scale
    assert err < 5e-5, err
    # The candidates differ, so per-world parameters were really used.
    assert np.abs(t_cpu[1] - t_cpu[0]).max() > 1e-2 * scale


def test_cuda_evaluator_matches_cpu(model: mujoco.MjModel) -> None:
    _require_gpu()
    g = cc.probe_protocol(model, _leg_protocol())
    p = cc.group_parameterisation(list(g.names))
    th = torch.as_tensor(np.random.default_rng(1).normal(0.0, 0.3, (64, p.size)))
    t64 = cc.TorqueEvaluator(g, p).torque(th).numpy()
    t32 = (
        cc.TorqueEvaluator(g, p, device="cuda", dtype=torch.float32)
        .torque(th.float().cuda())
        .cpu()
        .numpy()
    )
    assert np.abs(t32 - t64).max() <= 2e-5 * np.abs(t64).max()


def test_cuda_calibration_is_deterministic(model: mujoco.MjModel) -> None:
    _require_gpu()
    g = cc.probe_protocol(model, _leg_protocol(include_passive=False))
    p = cc.group_parameterisation(list(g.names))
    true = np.random.default_rng(2).uniform(-0.2, 0.2, p.size)
    target = cc.TorqueEvaluator(g, p).torque(torch.as_tensor(true[None]))[0].numpy()
    proto = _leg_protocol(include_passive=False).with_torques(target.tolist())
    cfg = cc.CalibrationConfig(
        cmaes=CMAESConfig(sigma0=0.2, max_evals=1500, popsize=50, seed=7),
        device="cuda",
        dtype=torch.float32,
        identifiability=False,
    )
    a = cc.calibrate(model, proto, p, cfg)
    b = cc.calibrate(model, proto, p, cfg)
    np.testing.assert_array_equal(a.theta, b.theta)
    assert a.objective < 0.1 * a.objective_initial
