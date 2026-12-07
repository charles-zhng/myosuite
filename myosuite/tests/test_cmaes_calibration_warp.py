"""GPU tests of the strength calibration: MuJoCo Warp per-world parameters, CUDA evaluator."""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

wp = pytest.importorskip("warp")
mjwarp = pytest.importorskip("mujoco_warp")

from myosuite.biomechanics import cmaes_calibration as cc  # noqa: E402
from myosuite.biomechanics import cmaes_calibration_refs as refs  # noqa: E402
from myosuite.biomechanics.cmaes import CMAESConfig  # noqa: E402
from myosuite.biomechanics.cmaes_calibration_warp import WarpTorqueEvaluator  # noqa: E402
from myosuite.physics import elastic_muscle as em  # noqa: E402
from myosuite.tests.test_cmaes_calibration import _leg_protocol  # noqa: E402

pytestmark = pytest.mark.tier2

REPO = Path(__file__).resolve().parents[2]
REFS = Path(
    os.environ.get(
        "MYOSUITE_BIOMECH_REFS",
        "$MYOSUITE_BIOMECH_REFS",
    )
)
FLOAT32_FORCE_EPS = 5e-5
"""Float32 error of one muscle's force on Warp, as a fraction of its peak force.

Elastic muscles: the kernels' Bezier curve values are within 2e-5 of the exact curves
(``test_elastic_muscle_warp.test_warp_curves_match_exact_bezier``), and the float32
equilibrium fiber length (bisection to one ulp, ~6e-8) moves the tendon force by at most
``k_T l_opt / l_ts`` (~28 x 4.2 on the leg) times that, ~1e-5; MTU lengths from float32
kinematics enter through the series fiber-tendon stiffness, which is below the rigid
fiber's. Native muscles stay below 2e-6. The torque bound of a sample is this times
``sum |r| k_F F_max`` (twice that for active-only torques, two evaluations)."""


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


# ------------------------------------------------------------------ elastic muscles


@pytest.fixture(scope="module")
def elastic_model() -> mujoco.MjModel:
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )

    cfg = FullbodyV2SpecConfig(enable_elastic_muscles=True)
    return em.compile_spec(build_fullbody_v2_spec(cfg))


def _isometric(proto: cc.Protocol) -> cc.Protocol:
    return dataclasses.replace(
        proto, samples=tuple(s for s in proto.samples if s.velocity == 0)
    )


def _bound_thetas(p: cc.Parameterisation, n_random: int, seed: int) -> np.ndarray:
    """θ = 0, all at the lower and at the upper bounds, two alternating patterns of
    the bounds, then uniform draws inside them."""
    alt = np.arange(p.size) % 2 == 0
    rng = np.random.default_rng(seed)
    return np.vstack(
        [
            np.zeros(p.size),
            p.lower,
            p.upper,
            np.where(alt, p.lower, p.upper),
            np.where(alt, p.upper, p.lower),
            rng.uniform(p.lower, p.upper, (n_random, p.size)),
        ]
    )


def _float32_bound(g: cc.ProtocolGeometry, kf: np.ndarray) -> np.ndarray:
    """``(B, S)`` torque error bound of the Warp evaluator (:data:`FLOAT32_FORCE_EPS`)."""
    peak = np.where(g.elastic, g.gainprm[:, 0], g.gainprm[:, 2])
    passes = 2.0 if g.active_only else 1.0
    return (
        passes
        * FLOAT32_FORCE_EPS
        * (np.abs(g.arm)[None] * (kf * peak)[:, None]).sum(-1)
    )


def _tensor(
    g: cc.ProtocolGeometry, p: cc.Parameterisation, th: np.ndarray
) -> np.ndarray:
    with torch.no_grad():
        return cc.TorqueEvaluator(g, p).torque(torch.as_tensor(th)).numpy()


@pytest.mark.parametrize("active_only", [False, True])
def test_warp_elastic_matches_tensor_and_mj_forward(
    elastic_model: mujoco.MjModel, active_only: bool
) -> None:
    """Elastic body, force and length multipliers at and inside their bounds: Warp
    float32 within the float32 bound of the tensor path; CPU ``mj_forward`` with the
    callbacks equals the tensor path."""
    _require_gpu()
    g = cc.probe_protocol(
        elastic_model, _isometric(_leg_protocol(active_only=active_only))
    )
    # every leg muscle is elastic here; native muscles: the preset test below
    assert g.elastic.sum() >= 40
    p = cc.group_parameterisation(list(g.names))
    th = _bound_thetas(p, 6, seed=3)
    kf, kl = p.multipliers(th)
    t_w = WarpTorqueEvaluator(elastic_model, g, nworld=512).torque_from_multipliers(
        kf, kl
    )
    t_t = _tensor(g, p, th)
    err = np.abs(t_w - t_t)
    bound = _float32_bound(g, kf)
    print(
        f"\n[active_only={active_only}] max|dtau| {err.max():.3e} N m, max rel "
        f"{(err / np.abs(t_t).max(axis=1, keepdims=True)).max():.3e}, "
        f"max err/bound {(err / bound).max():.3f}"
    )
    assert np.all(err <= bound)
    for b in (0, 2, 5):
        m = cc.apply_multipliers(elastic_model, g.names, kf[b], kl[b])
        t_cpu = cc.torque_mj_forward(m, g)
        assert np.abs(t_cpu - t_t[b]).max() <= 1e-6 * np.abs(t_t[b]).max()


def test_warp_elastic_mutations_are_caught(
    elastic_model: mujoco.MjModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Known-bad variants exceed the bound: an equilibrium solved with the unscaled
    parameters (caught by length multipliers; force multipliers alone leave the
    normalised equilibrium unchanged), and the native ``k_F`` rule on elastic rows."""
    _require_gpu()
    g = cc.probe_protocol(elastic_model, _isometric(_leg_protocol()))
    p = cc.group_parameterisation(list(g.names))
    th = _bound_thetas(p, 2, seed=4)
    force_only = th * (np.arange(p.size) < p.size // 2)
    solve = WarpTorqueEvaluator._solve_fibers

    def stale(self: WarpTorqueEvaluator) -> None:
        scaled = wp.clone(self.wm.actuator_gainprm)
        base = np.broadcast_to(
            self.model.actuator_gainprm.astype(np.float32),
            (self.nworld, self.model.nu, 10),
        )
        self.wm.actuator_gainprm.assign(np.ascontiguousarray(base))
        solve(self)
        wp.copy(self.wm.actuator_gainprm, scaled)

    def worst(thetas: np.ndarray) -> float:
        kf, kl = p.multipliers(thetas)
        t_w = WarpTorqueEvaluator(elastic_model, g, nworld=512).torque_from_multipliers(
            kf, kl
        )
        return float(
            (np.abs(t_w - _tensor(g, p, thetas)) / _float32_bound(g, kf)).max()
        )

    with monkeypatch.context() as mp:
        mp.setattr(WarpTorqueEvaluator, "_solve_fibers", stale)
        stale_len, stale_force = worst(th), worst(force_only)
    rows = WarpTorqueEvaluator.parameter_rows

    def native_rule(self: WarpTorqueEvaluator, kf: np.ndarray, kl: np.ndarray):
        out = rows(self, kf, kl)
        ela = self.geometry.elastic
        out[:, ela, 0] = self.geometry.gainprm[ela, 0]
        out[:, ela, 2] *= np.atleast_2d(kf)[:, ela]
        return out

    with monkeypatch.context() as mp:
        mp.setattr(WarpTorqueEvaluator, "parameter_rows", native_rule)
        wrong_rule = worst(force_only)
    print(
        f"\nerr/bound: stale equilibrium {stale_len:.1f} (force only {stale_force:.3f}),"
        f" native k_F rule {wrong_rule:.1f}"
    )
    assert stale_len > 10.0 and wrong_rule > 10.0
    assert stale_force <= 1.0


def test_warp_elastic_rejects_velocities(elastic_model: mujoco.MjModel) -> None:
    _require_gpu()
    g = cc.probe_protocol(elastic_model, _leg_protocol())
    with pytest.raises(ValueError, match="isometric"):
        WarpTorqueEvaluator(elastic_model, g, nworld=256)


def test_warp_calibration_on_elastic_body(elastic_model: mujoco.MjModel) -> None:
    """``evaluator="warp"`` fits an elastic body (no other switch): known knee
    extensor/flexor force multipliers are recovered as by the tensor fit."""
    _require_gpu()
    groups = dict.fromkeys(("vasint", "vaslat", "vasmed", "recfem"), "ext")
    groups.update(dict.fromkeys(("bflh", "bfsh", "semimem", "semiten"), "flex"))
    proto = _isometric(_leg_protocol(include_passive=False))
    g = cc.probe_protocol(elastic_model, proto)
    p = cc.group_parameterisation(
        list(g.names),
        calibrate=lambda n: cc.base_name(n) in groups and n.endswith("_r"),
        grouping=groups,
        fit_length=False,
    )
    assert g.elastic[[g.names.index(n) for n in p.groups["ext"]]].any()
    true = np.log([0.7, 1.3])
    target = _tensor(g, p, true[None])[0]
    proto = proto.with_torques(target.tolist())
    res = {}
    for evaluator in ("tensor", "warp"):
        cfg = cc.CalibrationConfig(
            cmaes=CMAESConfig(sigma0=0.2, max_evals=1500, popsize=16, seed=1),
            torque_noise=0.01,
            device="cuda",
            identifiability=False,
            evaluator=evaluator,
        )
        res[evaluator] = cc.calibrate(elastic_model, proto, p, cfg)
    w, t = res["warp"], res["tensor"]
    print(
        f"\nθ tensor {t.theta}, warp {w.theta}, true {true}; objective tensor "
        f"{t.objective:.4g}, warp {w.objective:.4g}"
    )
    assert w.config["evaluator"] == "warp"
    np.testing.assert_allclose(w.theta, true, atol=0.02)
    np.testing.assert_allclose(w.theta, t.theta, atol=0.01)


def _script():
    path = REPO / "scripts" / "fullbody_v2" / "make_strength_variants.py"
    spec = importlib.util.spec_from_file_location("make_strength_variants", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(
    not (REFS / "joint_strength").is_dir(), reason="needs the staged biomech_refs"
)
def test_warp_matches_tensor_on_the_elastic_preset_fit() -> None:
    """The ref_male_elastic fit (its samples and regional force parameterisation),
    multipliers at and inside the bounds: Warp within the float32 bound."""
    _require_gpu()
    ms = _script()
    person = ms.PERSONS["ref_male"]
    model = ms.compile_cfg(ms.base_config(person, True))
    fit = [i.target for i in ms.items_for(person) if i.role == "fit"]
    protocol, _ = refs.normative_protocol(model, fit)
    g = cc.probe_protocol(model, protocol)
    p = cc.regional_parameterisation(list(g.names), ms.sv.strength_group)
    th = _bound_thetas(p, 11, seed=6)
    kf, kl = p.multipliers(th)
    t_w = WarpTorqueEvaluator(model, g, nworld=4096).torque_from_multipliers(kf, kl)
    t_t = _tensor(g, p, th)
    err = np.abs(t_w - t_t)
    bound = _float32_bound(g, kf)
    print(
        f"\npreset: {g.n_samples} samples, {g.elastic.sum()} elastic of {g.n_muscles}; "
        f"max|dtau| {err.max():.3e} N m, max err/bound {(err / bound).max():.3f}"
    )
    assert np.all(err <= bound)
