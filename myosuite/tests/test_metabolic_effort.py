# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The metabolic effort cost (``EffortCfg.metabolic``) agrees with metabolic scoring.

The scoring reference is ``umberger2010(*mujoco_muscle_inputs(m, d))`` summed over
muscles per body mass, evaluated on states the CPU env recorded, for the rigid-tendon
body (``FullbodyV2SpecConfig.rigid()``) and the default body (elastic leg muscles), the
latter also with the measured muscle masses (``EnergyModelCfg(muscle_mass="measured_volume")``).
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from myosuite import make_env
from myosuite.biomechanics import calibration_audit as ca
from myosuite.biomechanics.metabolics import (
    EnergyModelCfg,
    mujoco_muscle_inputs,
    muscle_mass,
    umberger2010,
)
from myosuite.core.config import EnvConfig
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig
from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_V2_ENV_ID
from myosuite.envs.myo.tasks.mimic.tracking.config import PRESETS, EffortCfg
from myosuite.envs.myo.tasks.mimic.tracking.env import effort_metabolic_index
from myosuite.envs.myo.tasks.mimic.tracking.models import (
    V2_MODEL,
    V2_NATIVE_MODEL,
    compiled_body,
    resolve_model,
)
from myosuite.envs.myo.tasks.mimic.tracking.motion import write_synthetic_clip
from myosuite.terms.metabolic_effort import (
    MetabolicIndex,
    metabolic_power,
    metabolic_power_from_data,
    muscle_state,
)

pytestmark = pytest.mark.tier2

MEASURED = EnergyModelCfg(muscle_mass="measured_volume")
BODIES = {
    "rigid": (FullbodyV2SpecConfig.rigid(), None),
    "default": (None, None),
    "default_measured": (None, MEASURED),
}
"""Body config and energy model (``None``: the defaults) of each recorded setting."""


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("clips") / "v2.npz"
    write_synthetic_clip(path, compiled_body(resolve_model(V2_MODEL)), 1.5, 1.0, 0.3, 0,
                         model_name=V2_MODEL)  # fmt: skip
    return str(path)


def _scored(
    m: mujoco.MjModel, d: mujoco.MjData, energy: EnergyModelCfg | None = None
) -> float:
    state, params = mujoco_muscle_inputs(m, d, energy=energy or EnergyModelCfg())
    return float(umberger2010(state, params).total_w.sum() / mujoco.mj_getTotalmass(m))


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(k, marks=pytest.mark.biomech_refs(str(ca.HANDSFIELD_DOCX)))
        if BODIES[k][1] is not None
        else k
        for k in BODIES
    ],
)
def recorded(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[mujoco.MjModel, list, EnergyModelCfg | None]:
    """``(model, [(info, MjData copy, scored), ...], energy)`` of four steps of random
    excitations."""
    body, energy = BODIES[request.param]
    name = resolve_model(V2_MODEL, body)
    clip = tmp_path_factory.mktemp(f"clips_{request.param}") / "v2.npz"
    write_synthetic_clip(clip, compiled_body(name), 1.5, 1.0, 0.3, 0, model_name=name)
    overrides = {"motion.clips": str(clip), "reset.mode": "start"}
    if energy is not None:
        overrides["effort.metabolic_model.muscle_mass"] = energy.muscle_mass
    tk = {"preset": "fullbody_v2_metabolic", "overrides": overrides}
    if body is not None:
        tk["body"] = body
    env = make_env(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk))
    try:
        u = env.unwrapped
        env.reset(seed=1)
        rng = np.random.default_rng(0)
        out = []
        for _ in range(4):
            _, _, _, _, info = env.step(rng.uniform(0.0, 0.8, u.model.nu))
            d = mujoco.MjData(u.model)
            mujoco.mj_copyData(d, u.model, u.data)
            out.append((info, d, _scored(u.model, u.data, energy)))
        m = u.model
    finally:
        env.close()  # releases the process-global CPU callbacks (mjlab compiles fail under them)
    return m, out, energy


def test_metabolic_preset_is_activation_cost_plus_metabolic_cost() -> None:
    """``fullbody_v2_metabolic``: the SuperMimic preset with a small squared-activation
    cost and the metabolic cost; no wasted-torque cost; the other presets unchanged."""
    sm, met = PRESETS["supermimic"], PRESETS["fullbody_v2_metabolic"]
    assert met == dataclasses.replace(
        sm, effort=EffortCfg(activation=0.025, metabolic=0.005)
    )
    assert met.effort.wasted_torque == 0.0
    assert met.effort.step_weights(0.02, met.reward.ref_dt).keys() == {
        "activation",
        "metabolic",
    }
    pinned = {"supermimic": "99f34245c0ea5cab", "fullbody_v2": "601630d665b1b630",
              "fullbody_v2_activation": "e3440ffec944ba24",
              "fullbody_v2_contact": "35ae4b515ea20b1a"}  # fmt: skip
    assert {k: PRESETS[k].fingerprint() for k in pinned} == pinned
    assert met.fingerprint() not in pinned.values()
    assert all(p.effort.metabolic == 0.0 for k, p in PRESETS.items() if p is not met)


@pytest.mark.parametrize(
    ("body", "mass_kg", "power"),
    [
        (V2_MODEL, 42.780251566886726, 38.953274250859415),
        (V2_NATIVE_MODEL, 69.74036330327492, 39.903133381814534),
    ],
)
def test_training_cost_keeps_the_force_masses(
    body: str, mass_kg: float, power: float
) -> None:
    """The preset charges ``F_max / 25 N/cm2`` masses whatever the scorers use: total
    mass, power on a fixed state and config fingerprint recorded before the scorers
    took measured volumes."""
    met = PRESETS["fullbody_v2_metabolic"]
    assert met.fingerprint() == "a59d64a117ca7edc"
    assert met.effort.metabolic_model.muscle_mass == "force_over_tension"
    m = compiled_body(resolve_model(body))
    index = effort_metabolic_index(m, met.effort)
    p = index.params
    np.testing.assert_array_equal(
        p.mass, muscle_mass(p.max_isometric_force, p.optimal_fiber_length)
    )
    assert float(np.sum(p.mass)) == pytest.approx(mass_kg, rel=1e-9)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    act = np.full(m.na, 0.3)
    act[index.fib_adr] = 1.0
    got = metabolic_power_from_data(
        np, index, d.actuator_length, np.zeros(m.nu), act, np.full(m.nu, 0.4)
    )
    assert float(got) == pytest.approx(power, rel=1e-6)


def test_cpu_cost_matches_scoring_on_recorded_states(recorded) -> None:
    """The env's ``effort_metabolic`` is the scored metabolic power per body mass."""
    m, steps, _ = recorded
    for info, _, scored in steps:
        assert scored > 0
        assert info["effort_metabolic"] == pytest.approx(scored, rel=1e-6)


def test_cost_detects_a_wrong_muscle_parameter(recorded) -> None:
    """Mutation check: another slow-twitch fraction moves the cost outside the tolerance."""
    m, steps, energy = recorded
    bad = MetabolicIndex.from_model(m, slow_twitch_fraction=0.6, energy=energy)
    _, d, scored = steps[-1]
    value = float(metabolic_power_from_data(np, bad, d.actuator_length, d.actuator_velocity,
                                            d.act, d.ctrl))  # fmt: skip
    assert abs(value / scored - 1) > 1e-3


def test_torch_matches_numpy_and_is_differentiable(recorded) -> None:
    """The torch evaluation (what learning methods and the mjlab term run) matches the
    NumPy one, and the cost has finite gradients with respect to the excitations,
    activations, muscle-tendon lengths and (elastic) fiber lengths."""
    torch = pytest.importorskip("torch")
    m, steps, energy = recorded
    index = MetabolicIndex.from_model(m, energy=energy)
    ti = index.to_torch("cpu")
    for _, d, scored in steps:
        arr = {k: torch.tensor(getattr(d, k), dtype=torch.float32, requires_grad=True)
               for k in ("actuator_length", "actuator_velocity", "act", "ctrl")}  # fmt: skip
        value = metabolic_power_from_data(torch, ti, *arr.values())
        assert float(value) == pytest.approx(scored, rel=1e-4)
        value.backward()
        ids = index.actuator_ids
        for k, g in ((k, v.grad) for k, v in arr.items()):
            assert torch.isfinite(g).all(), k
        assert (arr["ctrl"].grad[ids].abs() > 0).any()
        assert (arr["act"].grad[index.act_adr].abs() > 0).any()
        if index.num_compliant:
            assert (arr["act"].grad[index.fib_adr].abs() > 0).any()


def test_muscle_state_matches_scoring_inputs(recorded) -> None:
    """Per-muscle fiber length, velocity and forces equal ``mujoco_muscle_inputs``."""
    m, steps, energy = recorded
    index = MetabolicIndex.from_model(m, energy=energy)
    _, d, _ = steps[-1]
    ref, _ = mujoco_muscle_inputs(m, d, energy=energy or EnergyModelCfg())
    ids = index.actuator_ids
    mine = muscle_state(np, index, d.actuator_length[ids], d.actuator_velocity[ids],
                        d.act[index.act_adr], d.ctrl[ids], d.act[index.fib_adr])  # fmt: skip
    for f in dataclasses.fields(ref):
        np.testing.assert_allclose(getattr(mine, f.name), getattr(ref, f.name),
                                   rtol=1e-6, atol=1e-8, err_msg=f.name)  # fmt: skip
    assert float(metabolic_power(np, index, mine)) > 0


def test_mjlab_term_matches_the_cpu_cost(recorded) -> None:
    """The mjlab twin's ``metabolic_power`` term on the same simulator arrays gives the
    CPU env's cost under the same energy model (muscle masses)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks import mdp

    m, steps, energy = recorded
    info, d, _ = steps[-1]
    data = SimpleNamespace(**{k: torch.tensor(getattr(d, k)[None], dtype=torch.float32)
                              for k in ("actuator_length", "actuator_velocity", "act", "ctrl")})  # fmt: skip
    env = SimpleNamespace(
        sim=SimpleNamespace(mj_model=m, data=data), device="cpu", num_envs=1
    )
    term = mdp.metabolic_power(
        SimpleNamespace(weight=-1.0, params={"body_mass": None, "energy": energy}), env
    )
    value = term(env)
    assert value.shape == (1,)
    assert float(value[0]) == pytest.approx(info["effort_metabolic"], rel=1e-4)
    if energy is not None:  # mutation: the default masses move the cost off
        plain = mdp.metabolic_power(
            SimpleNamespace(weight=-1.0, params={"body_mass": None}), env
        )
        assert abs(float(plain(env)[0]) / info["effort_metabolic"] - 1) > 1e-2


def test_twin_cfg_has_the_metabolic_term(clip: str) -> None:
    pytest.importorskip("mjlab")
    from myosuite.envs.myo.backends.mjlab.tasks.registration import rebuild_twin_cfg

    tk = {"overrides": {"motion.clips": clip}, "model": V2_MODEL}
    met = rebuild_twin_cfg(
        MIMIC_V2_ENV_ID, task_kwargs={**tk, "preset": "fullbody_v2_metabolic"}
    )
    act = rebuild_twin_cfg(
        MIMIC_V2_ENV_ID, task_kwargs={**tk, "preset": "fullbody_v2_activation"}
    )
    effort = PRESETS["fullbody_v2_metabolic"].effort
    ref_dt = PRESETS["fullbody_v2_metabolic"].reward.ref_dt
    assert met.rewards["effort_metabolic"].weight == pytest.approx(
        -effort.metabolic / ref_dt
    )
    assert "effort_metabolic" not in act.rewards
    assert met.observations == act.observations and met.actions == act.actions
