"""CPU tests of the CMA-ES optimiser and the dynamometer strength calibration."""

from __future__ import annotations

import dataclasses
import json
import math

import mujoco
import numpy as np
import pytest
import torch

from myosuite.biomechanics import cmaes_calibration as cc
from myosuite.biomechanics import cmaes_calibration_refs as refs
from myosuite.biomechanics.cmaes import CMAESConfig, minimize, mirror
from myosuite.core.muscle_strength import scaled_lengthrange
from myosuite.physics import elastic_muscle as em
from myosuite.tests.test_elastic_muscle_cpu import (  # noqa: F401
    build_spec,
    callbacks,
    rajagopal_params,
)

pytestmark = pytest.mark.tier1

N = 10


def sphere(x: torch.Tensor) -> torch.Tensor:
    return (x**2).sum(-1)


def ellipsoid(x: torch.Tensor) -> torch.Tensor:
    c = torch.as_tensor(1e6 ** (np.arange(N) / (N - 1)), dtype=x.dtype)
    return (c * x**2).sum(-1)


def rosenbrock(x: torch.Tensor) -> torch.Tensor:
    return (100 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (1 - x[..., :-1]) ** 2).sum(-1)


def _runs(fn, x0, sigma0, separable=False, seeds=range(5)):
    return [
        minimize(
            fn,
            [x0] * N,
            CMAESConfig(
                sigma0=sigma0,
                ftarget=1e-10,
                max_evals=100_000,
                seed=s,
                separable=separable,
            ),
        )
        for s in seeds
    ]


# Budgets: the tutorial's reference code (purecmaes.m, arXiv:1604.00772 Appendix) stops at
# 1e3 n^2 = 1e5 evaluations; these bounds are ~1.5x the medians measured over 20 seeds
# (sphere 1695, ellipsoid 5905, Rosenbrock 6290; sep-CMA sphere 1380, ellipsoid 2650).
# Rosenbrock (n >= 4) has a local minimum near x_1 = -1 that a run can converge to; it
# must reach the global one in at least 8 of 10 seeds (CPU-dependent rounding changes
# which seeds do).
@pytest.mark.parametrize(
    ("fn", "x0", "sigma0", "separable", "budget", "min_success"),
    [
        (sphere, 1.0, 1.0, False, 2_500, 10),
        (ellipsoid, 1.0, 1.0, False, 9_000, 10),
        (rosenbrock, 0.1, 0.5, False, 10_000, 8),
        (sphere, 1.0, 1.0, True, 2_000, 10),
        (ellipsoid, 1.0, 1.0, True, 4_500, 10),
    ],
)
def test_cmaes_solves_test_functions(
    fn, x0, sigma0, separable, budget, min_success
) -> None:
    runs = _runs(fn, x0, sigma0, separable, seeds=range(10))
    ok = [r for r in runs if r.f <= 1e-10]
    assert len(ok) >= min_success
    assert max(r.evals for r in ok) <= budget


def test_covariance_learns_ellipsoid_hessian() -> None:
    """After adaptation the ellipsoid converges at the sphere's rate (tutorial Sec. 4)."""

    def rate(r) -> float:
        b, e = np.array(r.trace.best), np.array(r.trace.evals)
        k = (b < 1e-3) & (b > 1e-10)
        return float(np.polyfit(e[k], np.log(b[k]), 1)[0])

    rs = np.median([rate(r) for r in _runs(sphere, 1.0, 1.0)])
    re = np.median([rate(r) for r in _runs(ellipsoid, 1.0, 1.0)])
    assert 0.7 < re / rs < 1.4
    r = _runs(ellipsoid, 1.0, 1.0, seeds=[0])[0]
    assert r.trace.axis_ratio[-1] == pytest.approx(1e3, rel=0.3)


def test_cmaes_is_deterministic_and_respects_bounds() -> None:
    cfg = CMAESConfig(sigma0=0.5, max_evals=3000, seed=3, lower=0.5, upper=2.0)
    a = minimize(sphere, [1.0] * N, cfg)
    b = minimize(sphere, [1.0] * N, cfg)
    assert torch.equal(a.x, b.x) and a.evals == b.evals
    assert torch.all(a.x >= 0.5) and torch.all(a.x <= 2.0)
    assert torch.allclose(a.x, torch.full((N,), 0.5, dtype=a.x.dtype), atol=1e-3)


def test_ipop_restarts_double_population() -> None:
    r = minimize(
        rosenbrock,
        [0.1] * N,
        CMAESConfig(sigma0=0.5, max_evals=40_000, restarts=2, tol_fun=1e-3, seed=0),
    )
    runs = sorted(set(r.trace.restart))
    assert runs == [0, 1, 2]


def test_mirror() -> None:
    lo, hi = torch.tensor(0.0), torch.tensor(1.0)
    x = torch.tensor([-0.25, 0.5, 1.25, 2.5, -3.0])
    assert torch.allclose(mirror(x, lo, hi), torch.tensor([0.25, 0.5, 0.75, 0.5, 1.0]))


# ------------------------------------------------------------------ full-body evaluator


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )

    return build_fullbody_v2_spec(FullbodyV2SpecConfig()).compile()


def _leg_protocol(
    include_passive: bool = True, active_only: bool = False
) -> cc.Protocol:
    samples = []
    for joint, (lo, hi) in (
        ("knee_angle_r", (0.1, 1.9)),
        ("hip_flexion_r", (-0.4, 1.4)),
        ("hip_adduction_l", (-0.3, 0.3)),
        ("ankle_angle_r", (-0.6, 0.4)),
    ):
        for a in np.linspace(lo, hi, 4):
            for d in (1, -1):
                for v in (0.0, 1.5 * d, -2.0 * d):
                    samples.append(
                        cc.TorqueSample(
                            joint,
                            float(a),
                            d,
                            None,
                            velocity=v,
                            posture={"knee_angle_l": 0.4},
                        )
                    )
    return cc.Protocol(
        tuple(samples),
        include_joint_passive=include_passive and not active_only,
        active_only=active_only,
    )


@pytest.mark.parametrize("active_only", [False, True])
def test_evaluator_equals_mj_forward_on_full_model(
    model: mujoco.MjModel, active_only: bool
) -> None:
    """Torch == MuJoCo's own muscle curves == mj_forward, isometric and isokinetic."""
    g = cc.probe_protocol(model, _leg_protocol(active_only=active_only))
    assert g.n_muscles >= 60 and np.any(g.velocity != 0)
    p = cc.group_parameterisation(list(g.names))
    ev = cc.TorqueEvaluator(g, p)
    rng = np.random.default_rng(0)
    for trial in range(3):
        th = rng.normal(0.0, 0.3, p.size) if trial else np.zeros(p.size)
        kf, kl = p.multipliers(th)
        t_torch = ev.torque(torch.as_tensor(th[None]))[0].numpy()
        t_np = cc.torque_numpy(g, kf, kl)
        t_mj = cc.torque_mj_forward(cc.apply_multipliers(model, g.names, kf, kl), g)
        scale = np.abs(t_mj).max()
        assert np.abs(t_torch - t_np).max() <= 1e-9 * scale
        assert np.abs(t_np - t_mj).max() <= 1e-9 * scale


def test_float32_matches_float64(model: mujoco.MjModel) -> None:
    g = cc.probe_protocol(model, _leg_protocol())
    p = cc.group_parameterisation(list(g.names), grouping="muscle")
    th = torch.as_tensor(np.random.default_rng(1).normal(0.0, 0.2, (8, p.size)))
    t64 = cc.TorqueEvaluator(g, p).torque(th).numpy()
    t32 = cc.TorqueEvaluator(g, p, dtype=torch.float32).torque(th.float()).numpy()
    assert np.abs(t32 - t64).max() <= 2e-5 * np.abs(t64).max()


def test_builder_factors_reproduce_evaluator(model: mujoco.MjModel) -> None:
    """strength_factors + optimal_length_factors through the builder == the evaluator."""
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )

    g = cc.probe_protocol(model, _leg_protocol(include_passive=False))
    p = cc.group_parameterisation(list(g.names))
    th = np.random.default_rng(2).uniform(-0.3, 0.3, p.size)
    kf, kl = p.multipliers(th)
    fk, lk = cc.full_factors(model, g.names, kf, kl)
    built = build_fullbody_v2_spec(
        FullbodyV2SpecConfig(
            strength_factors=tuple(fk.tolist()),
            optimal_length_factors=tuple(lk.tolist()),
        )
    ).compile()
    mus = np.flatnonzero(cc.muscle_mask(model))
    want = scaled_lengthrange(
        model.actuator_lengthrange[mus], model.actuator_gainprm[mus, :2], lk[mus]
    )
    np.testing.assert_allclose(
        built.actuator_lengthrange[mus], want, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        built.actuator_gainprm[mus, 2],
        model.actuator_gainprm[mus, 2] * fk[mus],
        rtol=1e-12,
    )
    t_built = cc.torque_mj_forward(
        built, cc.probe_protocol(built, _leg_protocol(False))
    )
    t_ev = cc.TorqueEvaluator(g, p).torque(torch.as_tensor(th[None]))[0].numpy()
    assert np.abs(t_built - t_ev).max() <= 1e-9 * np.abs(t_ev).max()


def test_optimal_length_rule_keeps_peak_posture() -> None:
    lr = np.array([[0.30, 0.42]])
    rng = np.array([[0.5, 1.6]])
    l0 = 0.12 / 1.1
    c = 0.30 + 0.5 * l0
    for k in (0.5, 1.0, 1.7):
        new = scaled_lengthrange(lr, rng, np.array([k]))
        l0n = (new[0, 1] - new[0, 0]) / 1.1
        assert l0n == pytest.approx(k * l0)
        assert new[0, 0] + (1 - 0.5) * l0n == pytest.approx(c)


def test_synthetic_recovery_knee(model: mujoco.MjModel) -> None:
    """Known knee extensor/flexor force factors are recovered from their own torques."""
    groups = {**dict.fromkeys(("vasint", "vaslat", "vasmed", "recfem"), "ext")}
    groups.update(dict.fromkeys(("bflh", "bfsh", "semimem", "semiten"), "flex"))
    samples = [
        cc.TorqueSample(
            "knee_angle_r", float(a), d, None, posture={"hip_flexion_r": 1.4}
        )
        for a in np.linspace(0.2, 1.8, 7)
        for d in (1, -1)
    ]
    proto = cc.Protocol(tuple(samples))
    g = cc.probe_protocol(model, proto)
    p = cc.group_parameterisation(
        list(g.names),
        calibrate=lambda n: cc.base_name(n) in groups and n.endswith("_r"),
        grouping=groups,
    )
    true = np.zeros(p.size)
    true[p.names.index("F:ext")] = math.log(0.7)
    true[p.names.index("F:flex")] = math.log(1.3)
    true[p.names.index("L:ext")] = math.log(1.15)
    target = cc.TorqueEvaluator(g, p).torque(torch.as_tensor(true[None]))[0].numpy()
    res = cc.calibrate(
        model,
        proto.with_torques(target.tolist()),
        p,
        cc.CalibrationConfig(
            cmaes=CMAESConfig(sigma0=0.2, max_evals=6000, seed=0), torque_noise=0.01
        ),
    )
    np.testing.assert_allclose(res.theta[[0, 1]], true[[0, 1]], atol=0.02)
    assert res.joints["after"]["knee_angle_r-"]["max_rel_err"] < 0.01
    ident = res.identifiability["parameters"]
    assert ident["F:ext"]["shrinkage"] > 0.99
    d = res.to_dict()
    assert d["muscles"]["vaslat_r"]["k_force"] == pytest.approx(math.exp(res.theta[0]))


def test_regional_parameterisation_pools_groups(model: mujoco.MjModel) -> None:
    """``log k = R:<region> + F:<group>``; a group no sample loads stays at its
    region's fitted scale (prior-centred deviation)."""
    proto = cc.Protocol(
        tuple(
            cc.TorqueSample(
                "knee_angle_r", float(a), -1, None, posture={"hip_flexion_r": 1.2}
            )
            for a in np.linspace(0.3, 1.5, 5)
        ),
        active_only=True,
    )
    g = cc.probe_protocol(model, proto)
    names = list(g.names) + ["tibant_r"]

    def group_of(n: str) -> tuple[str, str]:
        return "leg", (
            "ext" if cc.base_name(n).startswith(("vas", "recfem")) else "other"
        )

    p = cc.regional_parameterisation(names, group_of)
    assert p.names == ("R:leg", "F:ext", "F:other")
    assert np.all(p.length_map == 0)
    theta = np.array([math.log(0.5), math.log(0.8), 0.0])
    kf, _ = p.multipliers(theta)
    assert kf[names.index("vaslat_r")] == pytest.approx(0.4)
    assert kf[names.index("tibant_r")] == pytest.approx(0.5)
    gp = cc.regional_parameterisation(list(g.names), group_of)
    target = cc.TorqueEvaluator(g, gp).torque(
        torch.as_tensor([[math.log(0.5), 0.0, 0.0]])
    )[0]
    res = cc.calibrate(
        model,
        proto.with_torques(target.numpy().tolist()),
        gp,
        cc.CalibrationConfig(
            cmaes=CMAESConfig(sigma0=0.2, max_evals=4000, seed=0), torque_noise=0.01
        ),
    )
    k = np.exp(res.theta)
    assert k[0] * k[1] == pytest.approx(0.5, rel=0.01)
    # the prior splits the scale 4:1 (variances 1 and 0.25) between region and group
    assert math.log(k[0]) / math.log(k[1]) == pytest.approx(4.0, rel=0.1)


def test_normative_actions_follow_prime_movers(model: mujoco.MjModel) -> None:
    """Each action's effort direction is that of a prime mover's moment arm."""
    prime = {
        "hip_flexion": "iliacus_r",
        "hip_abduction": "glmed2_r",
        "hip_internal_rotation": "glmin1_r",
        "ankle_inversion": "tibpost_r",
        "trunk_flexion": "rect_abd_r",
        "trunk_lateral_bending": "rect_abd_r",
        "trunk_axial_rotation": "IO1_r",
        "shoulder_flexion": "DELT1",
        "shoulder_abduction": "DELT2",
        "shoulder_internal_rotation": "SUBSC",
        "elbow_flexion": "BIClong",
        "forearm_pronation": "PT",
        "wrist_flexion": "FCR",
        "wrist_radial_deviation": "ECRL",
    }
    for action, muscle in prime.items():
        angle = {"elbow_flexion": 90.0, "hip_flexion": 30.0}.get(action, 0.0)
        angle = 30.0 if "shoulder" in action else angle
        t = refs.StrengthTarget(action, angle, 1.0)
        g = cc.probe_protocol(model, cc.Protocol((refs.target_sample(t),)))
        i = g.names.index(muscle)
        assert g.directions[0] * g.arm[0, i] > 0, action


# ------------------------------------------------------------------ elastic mapping


def _elastic_setup():
    params = rajagopal_params(("soleus_r", "tibant_r", "glmax1_r"))
    model = em.compile_spec(build_spec(params))
    samples = [
        cc.TorqueSample("ankle", float(a), d, None)
        for a in np.linspace(-0.3, 0.3, 5)
        for d in (1, -1)
    ]
    proto = cc.Protocol(tuple(samples))
    return model, cc.probe_protocol(model, proto)


def test_elastic_evaluator_matches_isometric_state() -> None:
    model, g = _elastic_setup()
    assert g.elastic.all() and g.n_muscles == 3
    p = cc.group_parameterisation(list(g.names), grouping="muscle")
    ev = cc.TorqueEvaluator(g, p)
    for th in (np.zeros(p.size), np.random.default_rng(4).normal(0.0, 0.25, p.size)):
        kf, kl = p.multipliers(th)
        t_np = cc.torque_numpy(g, kf, kl)
        t_t = ev.torque(torch.as_tensor(th[None]))[0].numpy()
        assert np.abs(t_t - t_np).max() <= 1e-9 * np.abs(t_np).max()


def test_elastic_curve_torch_matches_tables() -> None:
    """CurveTables.curve_torch == the NumPy tables, including the extrapolation cells."""
    p = rajagopal_params(("soleus_r", "tibant_r", "glmax1_r"))
    x = np.linspace(-1.5, 2.5, 4001)[:, None] + np.zeros(len(p))
    for name in em.CURVES:
        y, dy = p.curves.curve(name, x)
        yt, dyt = p.curves.curve_torch(name, torch.as_tensor(x))
        np.testing.assert_array_equal(yt.numpy(), y)
        np.testing.assert_array_equal(dyt.numpy(), dy)


def test_elastic_tension_gradient_is_the_equilibrium_gradient() -> None:
    """Autograd through the bisection == central differences of the tension."""
    model, g = _elastic_setup()
    p = cc.group_parameterisation(list(g.names), grouping="muscle")
    ev = cc.TorqueEvaluator(g, p)
    th = torch.as_tensor(np.random.default_rng(6).normal(0.0, 0.2, p.size))
    J = torch.autograd.functional.jacobian(lambda x: ev.torque(x[None])[0], th)
    h = 1e-6
    with torch.no_grad():
        fd = torch.stack(
            [
                (ev.torque((th + h * e)[None])[0] - ev.torque((th - h * e)[None])[0])
                / (2 * h)
                for e in torch.eye(p.size, dtype=th.dtype)
            ],
            dim=1,
        )
    assert torch.abs(J - fd).max() <= 1e-5 * torch.abs(fd).max()


def test_native_evaluator_does_not_touch_elastic_params(
    model: mujoco.MjModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("elastic parameters built for a native-only geometry")

    monkeypatch.setattr(em.ElasticMuscleParams, "from_prm", fail)
    g = cc.probe_protocol(model, _leg_protocol())
    assert not g.elastic.any()
    p = cc.group_parameterisation(list(g.names))
    cc.TorqueEvaluator(g, p).torque(torch.zeros(1, p.size, dtype=torch.float64))


def test_calibration_uses_no_private_names_of_other_modules() -> None:
    """``module._name`` accesses on imported modules break silently on refactors."""
    import ast  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    from myosuite.biomechanics import cmaes  # noqa: PLC0415
    from myosuite.biomechanics import cmaes_calibration_warp as ccw  # noqa: PLC0415

    for mod in (cc, cmaes, refs, ccw):
        tree = ast.parse(inspect.getsource(mod))
        aliases = {
            a.asname or a.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for a in node.names
        }
        bad = [
            f"{node.value.id}.{node.attr}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
            and node.attr.startswith("_")
            and not node.attr.startswith("__")
        ]
        names = [
            a.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for a in node.names
            if a.name.startswith("_")
        ]
        assert not bad and not names, (mod.__name__, bad, names)


def test_elastic_multipliers_match_model_physics(callbacks) -> None:  # noqa: F811
    """apply_multipliers on an elastic model + fiber equilibrium + mj_forward == evaluator."""
    model, g = _elastic_setup()
    p = cc.group_parameterisation(list(g.names), grouping="muscle")
    th = np.random.default_rng(5).normal(0.0, 0.2, p.size)
    kf, kl = p.multipliers(th)
    m2 = cc.apply_multipliers(model, g.names, kf, kl)
    d = mujoco.MjData(m2)
    adr = m2.actuator_actadr[g.muscles] + 1
    out = np.zeros(g.n_samples)
    for s in range(g.n_samples):
        mujoco.mj_resetData(m2, d)
        d.qpos[:] = g.qpos[s]
        d.act[adr] = g.activation[s]
        d.ctrl[g.muscles] = g.activation[s]
        mujoco.mj_forward(m2, d)
        em.initialize_fiber_lengths(m2, d)
        mujoco.mj_forward(m2, d)
        out[s] = -(d.actuator_force[g.muscles] * g.arm[s]).sum()
    want = cc.TorqueEvaluator(g, p).torque(torch.as_tensor(th[None]))[0].numpy()
    assert np.abs(out - want).max() <= 1e-6 * np.abs(want).max()


def test_torque_mj_forward_puts_elastic_fibers_at_equilibrium() -> None:
    """``torque_mj_forward`` on an elastic model (callbacks installed for the call) ==
    the tensor evaluator; nonzero velocities are rejected."""
    model, g = _elastic_setup()
    p = cc.group_parameterisation(list(g.names), grouping="muscle")
    th = np.random.default_rng(7).normal(0.0, 0.2, p.size)
    kf, kl = p.multipliers(th)
    got = cc.torque_mj_forward(cc.apply_multipliers(model, g.names, kf, kl), g)
    want = cc.TorqueEvaluator(g, p).torque(torch.as_tensor(th[None]))[0].numpy()
    assert np.abs(got - want).max() <= 1e-6 * np.abs(want).max()
    moving = dataclasses.replace(g, velocities=np.ones(g.n_samples))
    with pytest.raises(ValueError, match="isometric"):
        cc.torque_mj_forward(model, moving)


# ------------------------------------------------------------------ protocol and refs


def test_protocol_json_round_trip(tmp_path) -> None:
    raw = {
        "name": "t",
        "posture_deg": {"hip_flexion_r": 80},
        "include_joint_passive": True,
        "samples": [
            {
                "joint": "knee_angle_r",
                "angle_deg": 90,
                "direction": -1,
                "torque_nm": -80.0,
            },
            {
                "joint": "knee_angle_r",
                "angle_deg": 60,
                "direction": 1,
                "torque_nm": 30.0,
                "velocity_deg_s": 60,
            },
        ],
    }
    p = cc.Protocol.from_dict(raw)
    assert p.posture["hip_flexion_r"] == pytest.approx(math.radians(80))
    assert p.samples[1].velocity == pytest.approx(math.radians(60))
    path = tmp_path / "p.json"
    path.write_text(json.dumps(p.to_dict()))
    q = cc.Protocol.from_json(path)
    assert q.samples == tuple(dataclasses.replace(s, curve=s.label) for s in p.samples)


def test_anderson_velocity_factor() -> None:
    row = {
        "C1": 0.163,
        "C2": 1.258,
        "C3": 1.133,
        "C4": 1.517,
        "C5": 3.952,
        "C6": 0.095,
        "B1": 0.0,
        "k1": 0.0,
        "B2": 0.0,
        "k2": 0.0,
    }
    kw = {"mass": 1.0 / 9.81, "height": 1.0, "passive": False}
    iso = refs.anderson2007_torque(row, np.array([1.133]), np.array([0.0]), **kw)[0]
    assert iso == pytest.approx(0.163)
    for w, f in ((1.517, 0.75), (3.952, 0.5)):
        t = refs.anderson2007_torque(row, np.array([1.133]), np.array([w]), **kw)[0]
        assert t == pytest.approx(f * 0.163)
    ecc = refs.anderson2007_torque(row, np.array([1.133]), np.array([-1.0]), **kw)[0]
    con = refs.anderson2007_torque(row, np.array([1.133]), np.array([1.0]), **kw)[0]
    assert ecc == pytest.approx(con * 1.095)


@pytest.mark.skipif(
    not refs.BIODEX_DIR.is_dir(), reason="Grand Challenge data not staged"
)
def test_biodex_peaks() -> None:
    peaks = refs.biodex_isometric_peaks()
    assert 70 < peaks["extension"]["torque_nm"] < 90
    assert 15 < peaks["flexion"]["torque_nm"] < 30
    assert abs(peaks["extension"]["knee_flexion_deg"] - 89.5) < 1.5
