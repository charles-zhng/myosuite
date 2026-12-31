# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Muscle metabolic energy models (``myosuite.biomechanics.metabolics``).

Reference muscle for the hand-computed cases: ``F_max = 1000 N``, ``l_opt = 0.1 m``,
``v_max = 10 l_opt/s``, slow-twitch fraction ``r = 0.5``, mass ``m = 1 kg``.
Umberger: ``S = 1.5``, ``h_AM = 128 (1 - r) + 25 = 89 W/kg``,
``alpha_ST = 100 / (v_max / 2.5) = 25``, ``alpha_FT = 153 / v_max = 15.3`` (W/kg per
l_opt/s). Bhargava: at full excitation ``u_ST = r sin(pi/2) = 0.5`` and
``u_FT = (1 - r)(1 - cos(pi/2)) = 0.5``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from myosuite.biomechanics.metabolics import (
    EnergyModelCfg,
    MuscleEnergyRates,
    MuscleParameters,
    MuscleState,
    bhargava2004,
    integrate_metabolics,
    muscle_mass,
    mujoco_muscle_inputs,
    umberger2010,
)

pytestmark = pytest.mark.tier1

PARAMS = MuscleParameters(
    max_isometric_force=1000.0,
    optimal_fiber_length=0.1,
    max_contraction_velocity=10.0,
    slow_twitch_fraction=0.5,
    mass=1.0,
)
UMB = {"bhargava_recruitment": False}


def _state(
    u: float = 1.0,
    a: float = 1.0,
    *,
    l_norm: float = 1.0,
    v: float = 0.0,
    f_act: float = 1000.0,
    f_pass: float = 0.0,
    f_l: float = 1.0,
) -> MuscleState:
    return MuscleState(
        excitation=np.array([u]),
        activation=np.array([a]),
        fiber_length=np.array([l_norm * 0.1]),
        fiber_velocity=np.array([v]),
        active_fiber_force=np.array([f_act]),
        passive_fiber_force=np.array([f_pass]),
        active_force_length=np.array([f_l]),
    )


def _check(
    rates: MuscleEnergyRates, am: float, s: float, w: float, total: float
) -> None:
    np.testing.assert_allclose(rates.activation_maintenance_w, [am], rtol=1e-12)
    np.testing.assert_allclose(rates.shortening_w, [s], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rates.mechanical_w, [w], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rates.total_w, [total], rtol=1e-12)


def test_muscle_mass_estimate() -> None:
    """PCSA = 1000 N / 0.25 MPa = 0.004 m^2; m = 0.004 * 1059.7 * 0.1 = 0.42388 kg."""
    assert muscle_mass(1000.0, 0.1) == pytest.approx(0.42388)
    assert muscle_mass(
        1000.0, 0.1, specific_tension_pa=0.5e6, density_kg_m3=1000.0
    ) == pytest.approx(0.2)


def test_umberger_isometric_full_activation() -> None:
    """A = (1 + 1) / 2 = 1; AM = 1.5 * 1 * 89 = 133.5 W; no shortening heat or work."""
    _check(umberger2010(_state(), PARAMS, **UMB), 133.5, 0.0, 0.0, 133.5)


def test_umberger_concentric() -> None:
    """v = -0.2 m/s = -2 l_opt/s, F = 500 N.

    SL = 1.5 * 1^2 * (25 * 2 * 0.5 + 15.3 * 2 * 0.5) = 60.45 W; W = 500 * 0.2 = 100 W;
    total 133.5 + 60.45 + 100 = 293.95 W.
    """
    _check(
        umberger2010(_state(v=-0.2, f_act=500.0), PARAMS, **UMB),
        133.5,
        60.45,
        100.0,
        293.95,
    )


def test_umberger_slow_twitch_shortening_cap() -> None:
    """v~ = -5 l_opt/s: alpha_ST |v~| = 125 is capped at 100.

    SL = 1.5 * (100 * 0.5 + 15.3 * 5 * 0.5) = 132.375 W; F = 0 so no work.
    """
    _check(
        umberger2010(_state(v=-0.5, f_act=0.0), PARAMS, **UMB),
        133.5,
        132.375,
        0.0,
        265.875,
    )


def test_umberger2010_eccentric_excludes_negative_work() -> None:
    """v = +0.1 m/s = 1 l_opt/s: SL = 1.5 * 1 * 0.3 * 25 * 1 = 11.25 W; W = 0 (2010)."""
    _check(
        umberger2010(_state(v=0.1, f_act=1500.0), PARAMS, **UMB),
        133.5,
        11.25,
        0.0,
        144.75,
    )


def test_umberger2003_eccentric_negative_work_and_clamp() -> None:
    """2003 treatment: alpha_L = 4 * 25 = 100, SL = 1.5 * 100 * 1 = 150 W.

    F = 1500 N: W = -150 W, total 133.5 + 150 - 150 = 133.5 W (no clamp).
    F = 3000 N: W = -300 W, total -16.5 W, so SL rises to 166.5 W and total is 0.
    """
    kw = {**UMB, "include_negative_work": True}
    _check(
        umberger2010(_state(v=0.1, f_act=1500.0), PARAMS, **kw),
        133.5,
        150.0,
        -150.0,
        133.5,
    )
    _check(
        umberger2010(_state(v=0.1, f_act=3000.0), PARAMS, **kw),
        133.5,
        166.5,
        -300.0,
        0.0,
    )


def test_umberger_zero_activation_hits_heat_floor() -> None:
    """u = a = 0 gives A = 0: every term is 0, and the heat floor is 1 W/kg * 1 kg."""
    _check(umberger2010(_state(0.0, 0.0, f_act=0.0), PARAMS, **UMB), 0.0, 0.0, 0.0, 1.0)
    rates = umberger2010(
        _state(0.0, 0.0, f_act=0.0), PARAMS, min_heat_rate_w_per_kg=0.0, **UMB
    )
    np.testing.assert_allclose(rates.total_w, [0.0])


def test_umberger_activation_rule_and_stretched_fiber() -> None:
    """A = u when u > a, else (u + a) / 2; beyond l_opt, h_AM -> 0.4 h_AM + 0.6 h_AM f_L.

    u = 0.2, a = 0.6: A = 0.4, AM = 1.5 * 0.4^0.6 * 89. u = 0.8, a = 0.2: A = 0.8.
    l = 1.2 l_opt, f_L = 0.5, full activation: AM = 1.5 * (35.6 + 26.7) = 93.45 W.
    """
    for u, a, big_a in [(0.2, 0.6, 0.4), (0.8, 0.2, 0.8)]:
        rates = umberger2010(_state(u, a), PARAMS, **UMB)
        np.testing.assert_allclose(
            rates.activation_maintenance_w, [1.5 * big_a**0.6 * 89.0]
        )
    rates = umberger2010(_state(l_norm=1.2, f_l=0.5), PARAMS, **UMB)
    np.testing.assert_allclose(rates.activation_maintenance_w, [93.45])


def test_umberger_bhargava_recruitment_fraction() -> None:
    """u = 0.5: u_ST = 0.5 sin(pi/4), u_FT = 0.5 (1 - cos(pi/4)), r = u_ST / (u_ST + u_FT).

    r = sin(pi/4) / (sin(pi/4) + 1 - cos(pi/4)) = 1/sqrt(2); A = 0.5 (u = a).
    """
    r = 1.0 / math.sqrt(2.0)
    rates = umberger2010(_state(0.5, 0.5), PARAMS)
    np.testing.assert_allclose(
        rates.activation_maintenance_w, [1.5 * 0.5**0.6 * (128.0 * (1.0 - r) + 25.0)]
    )


def test_bhargava_isometric_full_excitation() -> None:
    """A = 40 * 0.5 + 133 * 0.5 = 86.5 W; M = g(1) (74 * 0.5 + 111 * 0.5) = 92.5 W."""
    _check(bhargava2004(_state(), PARAMS), 179.0, 0.0, 0.0, 179.0)


def test_bhargava_concentric() -> None:
    """v = -0.2 m/s, F = 500 N, no passive force.

    Default: alpha = 0.25 * 500 = 125 N, S = 25 W; W = 100 W; total 304 W.
    Force-dependent: F_iso = a f_L F_max = 1000 N, alpha = 160 + 90 = 250 N, S = 50 W.
    """
    _check(bhargava2004(_state(v=-0.2, f_act=500.0), PARAMS), 179.0, 25.0, 100.0, 304.0)
    rates = bhargava2004(
        _state(v=-0.2, f_act=500.0), PARAMS, force_dependent_shortening=True
    )
    _check(rates, 179.0, 50.0, 100.0, 329.0)


def test_bhargava_eccentric() -> None:
    """v = +0.1 m/s, F = 1500 N: W = -150 W.

    Default: S = 0, total 179 - 150 = 29 W.
    Force-dependent: alpha = 0.157 * 1500 = 235.5 N, S = -23.55 W, total 5.45 W.
    """
    _check(bhargava2004(_state(v=0.1, f_act=1500.0), PARAMS), 179.0, 0.0, -150.0, 29.0)
    rates = bhargava2004(
        _state(v=0.1, f_act=1500.0), PARAMS, force_dependent_shortening=True
    )
    _check(rates, 179.0, -23.55, -150.0, 5.45)


def test_bhargava_zero_excitation_and_length_factor() -> None:
    """u = 0: u_ST = u_FT = 0, all terms 0, heat floor 1 W.

    g(l) through (0.5, 0.5), (1, 1), (1.5, 0): g(0.25) = 0.5, g(0.75) = 0.75,
    g(1.25) = 0.5, g(1.75) = 0; maintenance = 92.5 g.
    """
    _check(bhargava2004(_state(0.0, 0.0, f_act=0.0), PARAMS), 0.0, 0.0, 0.0, 1.0)
    for l_norm, g in [(0.25, 0.5), (0.75, 0.75), (1.25, 0.5), (1.75, 0.0)]:
        rates = bhargava2004(_state(l_norm=l_norm), PARAMS)
        np.testing.assert_allclose(rates.activation_maintenance_w, [86.5 + 92.5 * g])


def _random_inputs(
    rng: np.random.Generator, shape: tuple[int, ...]
) -> tuple[MuscleState, MuscleParameters]:
    n = shape[-1]
    u = rng.uniform(0.0, 1.0, shape)
    f_max = rng.uniform(100.0, 3000.0, n)
    l_opt = rng.uniform(0.03, 0.3, n)
    f_l = rng.uniform(0.2, 1.0, shape)
    state = MuscleState(
        excitation=np.where(rng.uniform(size=shape) < 0.1, 0.0, u),
        activation=rng.uniform(0.0, 1.0, shape),
        fiber_length=rng.uniform(0.5, 1.6, shape) * l_opt,
        fiber_velocity=rng.uniform(-8.0, 8.0, shape) * l_opt,
        active_fiber_force=rng.uniform(0.0, 1.5, shape) * f_max,
        passive_fiber_force=rng.uniform(0.0, 0.3, shape) * f_max,
        active_force_length=f_l,
    )
    params = MuscleParameters(
        max_isometric_force=f_max,
        optimal_fiber_length=l_opt,
        max_contraction_velocity=rng.uniform(6.0, 12.0, n),
        slow_twitch_fraction=rng.uniform(0.2, 0.8, n),
        mass=muscle_mass(f_max, l_opt),
    )
    return state, params


MODELS = [umberger2010, bhargava2004]


@pytest.mark.parametrize("model", MODELS)
def test_heat_non_negative_without_floor(model) -> None:
    state, params = _random_inputs(np.random.default_rng(0), (50, 8))
    rates = model(
        state, params, min_heat_rate_w_per_kg=0.0, forbid_negative_total=False
    )
    assert np.all(rates.heat_w >= 0.0)
    assert np.all(rates.activation_maintenance_w >= 0.0)


def test_umberger2010_total_non_negative_without_clamp() -> None:
    """2010: lengthening heat is positive and negative work is excluded, so no clamp is needed."""
    state, params = _random_inputs(np.random.default_rng(1), (50, 8))
    rates = umberger2010(
        state, params, min_heat_rate_w_per_kg=0.0, forbid_negative_total=False
    )
    assert np.all(rates.mechanical_w >= 0.0)
    assert np.all(rates.total_w >= 0.0)


@pytest.mark.parametrize("model", MODELS)
def test_clamp_keeps_total_non_negative(model) -> None:
    state, params = _random_inputs(np.random.default_rng(2), (50, 8))
    rates = model(state, params, include_negative_work=True)
    assert np.any(rates.mechanical_w < 0.0)
    assert np.all(rates.total_w >= -1e-9)


@pytest.mark.parametrize("model", MODELS)
def test_heat_scales_linearly_with_muscle_mass(model) -> None:
    """Mass-specific heat terms scale with mass; fiber work F v does not depend on it.

    Umberger scales all heat by m. Bhargava's shortening heat is -alpha v (N m/s), so only
    its activation/maintenance heat scales. Floors and clamps are off to keep it linear.
    """
    state, params = _random_inputs(np.random.default_rng(3), (20, 5))
    kw = {"min_heat_rate_w_per_kg": 0.0, "forbid_negative_total": False}
    base = model(state, params, **kw)
    heavy = model(
        state, MuscleParameters(**{**vars(params), "mass": 3.0 * params.mass}), **kw
    )
    np.testing.assert_allclose(
        heavy.activation_maintenance_w, 3.0 * base.activation_maintenance_w
    )
    np.testing.assert_allclose(heavy.mechanical_w, base.mechanical_w)
    expected_short = (
        3.0 * base.shortening_w if model is umberger2010 else base.shortening_w
    )
    np.testing.assert_allclose(heavy.shortening_w, expected_short)


@pytest.mark.parametrize("model", MODELS)
def test_batched_matches_looped(model) -> None:
    state, params = _random_inputs(np.random.default_rng(4), (3, 6, 4))
    batched = model(state, params)
    for i in range(3):
        for t in range(6):
            single = model(
                MuscleState(**{k: v[i, t] for k, v in vars(state).items()}), params
            )
            for field in vars(batched):
                np.testing.assert_allclose(
                    getattr(batched, field)[i, t], getattr(single, field), rtol=1e-12
                )


@pytest.mark.parametrize("model", MODELS)
def test_numpy_and_torch_agree(model) -> None:
    torch = pytest.importorskip("torch")
    state, params = _random_inputs(np.random.default_rng(5), (10, 7))
    ref = model(state, params, include_negative_work=True)
    t_state = MuscleState(**{k: torch.as_tensor(v) for k, v in vars(state).items()})
    out = model(t_state, params, include_negative_work=True)
    for field in vars(ref):
        value = getattr(out, field)
        assert torch.is_tensor(value)
        np.testing.assert_allclose(
            value.numpy(), getattr(ref, field), rtol=1e-6, atol=1e-6
        )
    np_cost = integrate_metabolics(
        ref, 0.01, 70.0, 1.0, basal_w_per_kg=1.2, standing_w_per_kg=1.5
    )
    t_cost = integrate_metabolics(
        out, 0.01, 70.0, 1.0, basal_w_per_kg=1.2, standing_w_per_kg=1.5
    )
    np.testing.assert_allclose(
        t_cost.net.cot_j_per_kg_m.numpy(), np_cost.net.cot_j_per_kg_m, rtol=1e-6
    )


def test_integrate_steady_trajectory() -> None:
    """Two reference muscles held 1 s (100 steps of 10 ms), 70 kg body, 1.25 m.

    Isometric full activation: 133.5 W each, so 267 J of heat and no work.
    Gross = 267 + 1.2 * 70 * 1 = 351 J: 351 / 70 = 5.0143 W/kg, 351 / 87.5 = 4.0114 J/(kg m).
    Net = 351 - 1.5 * 70 = 246 J: 3.5143 W/kg, 2.8114 J/(kg m).
    """
    state = MuscleState(**{k: np.tile(v, (100, 2)) for k, v in vars(_state()).items()})
    rates = umberger2010(state, PARAMS, bhargava_recruitment=False)
    out = integrate_metabolics(
        rates, 0.01, 70.0, 1.25, basal_w_per_kg=1.2, standing_w_per_kg=1.5
    )
    assert out.duration_s == pytest.approx(1.0)
    assert out.heat_j == pytest.approx(267.0)
    assert out.mechanical_work_j == pytest.approx(0.0)
    assert out.muscle_energy_j == pytest.approx(267.0)
    assert out.gross.energy_j == pytest.approx(351.0)
    assert out.gross.power_w_per_kg == pytest.approx(351.0 / 70.0)
    assert out.gross.cot_j_per_kg_m == pytest.approx(351.0 / 87.5)
    assert out.net.energy_j == pytest.approx(246.0)
    assert out.net.power_w_per_kg == pytest.approx(246.0 / 70.0)
    assert out.net.cot_j_per_kg_m == pytest.approx(246.0 / 87.5)


def test_integrate_batched_work() -> None:
    """Batch of 2 trials, 50 steps of 20 ms (1 s); concentric muscle doing 100 W of work.

    Trial distances 1 m and 2 m: muscle energy 293.95 J, work 100 J; with basal = standing = 0,
    gross = net, COT = 293.95 / (10 * d) for a 10 kg body.
    """
    state = MuscleState(
        **{
            k: np.tile(v, (2, 50, 1))
            for k, v in vars(_state(v=-0.2, f_act=500.0)).items()
        }
    )
    rates = umberger2010(state, PARAMS, bhargava_recruitment=False)
    out = integrate_metabolics(
        rates,
        0.02,
        10.0,
        np.array([1.0, 2.0]),
        basal_w_per_kg=0.0,
        standing_w_per_kg=0.0,
    )
    np.testing.assert_allclose(out.mechanical_work_j, [100.0, 100.0])
    np.testing.assert_allclose(out.gross.cot_j_per_kg_m, [29.395, 14.6975])
    np.testing.assert_allclose(out.net.power_w_per_kg, [29.395, 29.395])


_MUSCLE_XML = """
<mujoco>
  <worldbody>
    <body><joint type="slide" axis="1 0 0"/><geom size=".05" mass="1"/><site name="s1"/></body>
    <site name="s0" pos="-0.5 0 0"/>
  </worldbody>
  <tendon><spatial name="t"><site site="s0"/><site site="s1"/></spatial></tendon>
  <actuator>
    <muscle tendon="t" force="200" lengthrange="0.3 0.7" range="0.5 1.5"/>
    <motor tendon="t"/>
  </actuator>
</mujoco>
"""


def test_mujoco_muscle_inputs() -> None:
    """Rigid-tendon geometry: L0 = (0.7 - 0.3) / (1.5 - 0.5) = 0.4 m, L_T = 0.3 - 0.5 * 0.4 = 0.1 m.

    At actuator length 0.5 m the fiber is 0.4 m = l_opt, so f_L = 1. At rest the active
    force is a F_max f_L f_V(0) = 0.6 * 200 N; the forces must add up to MuJoCo's own
    ``actuator_force`` when the fiber moves.
    """
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(_MUSCLE_XML)
    data = mujoco.MjData(model)
    data.act[:] = 0.6
    data.ctrl[:] = [1.3, 0.0]
    mujoco.mj_forward(model, data)
    force = EnergyModelCfg(muscle_mass="force_over_tension")
    state, params = mujoco_muscle_inputs(
        model, data, slow_twitch_fraction=0.7, energy=force
    )
    np.testing.assert_allclose(params.optimal_fiber_length, [0.4])
    np.testing.assert_allclose(params.max_isometric_force, [200.0])
    np.testing.assert_allclose(
        params.max_contraction_velocity, [model.actuator_gainprm[0, 6]]
    )
    np.testing.assert_allclose(params.slow_twitch_fraction, [0.7])
    np.testing.assert_allclose(params.mass, [200.0 / 0.25e6 * 1059.7 * 0.4])
    np.testing.assert_allclose(state.fiber_length, [0.4])
    np.testing.assert_allclose(state.active_force_length, [1.0])
    np.testing.assert_allclose(state.active_fiber_force, [120.0])
    np.testing.assert_allclose(state.excitation, [1.0])

    data.qpos[0] = 0.08
    data.qvel[0] = -0.3
    mujoco.mj_forward(model, data)
    state, _ = mujoco_muscle_inputs(model, data, energy=force)
    np.testing.assert_allclose(state.fiber_length, [0.48])
    np.testing.assert_allclose(state.fiber_velocity, [-0.3])
    assert state.passive_fiber_force[0] > 0.0
    total = state.active_fiber_force + state.passive_fiber_force
    np.testing.assert_allclose(-total, data.actuator_force[:1], rtol=1e-12)
