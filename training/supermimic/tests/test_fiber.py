# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The elastic muscles' fiber dynamics and forces in torch (``supermimic.fiber``) against CPU MuJoCo with the elastic
muscle callbacks, on the elastic bodies under random excitations."""

from __future__ import annotations

from typing import Any

import pytest

from tests.conftest import body_model

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
mujoco = pytest.importorskip("mujoco")

pytestmark = pytest.mark.tier2

ELASTIC = "myofullbody_v2_elastic"
COMPLIANT = "myofullbody_v2_elastic_compliant"
# One control step from the simulator's fiber state, about 3x the errors measured on this rollout (median and largest
# over muscles and steps: fiber 2.1e-4 and 8.3e-3, tendon force 1.3e-3 and 6.2e-2, the largest on the first step from
# rest). Holding the fiber length gives 1.0e-2 / 0.11 and 5.9e-2 / 0.79, holding the activation 6.4e-3 / 0.11 and
# 3.3e-2 / 0.55: each fails every bound.
_FIBER_ATOL = (1e-3, 2.5e-2)  # optimal fiber lengths: median, largest
_TENDON_ATOL = (4e-3, 0.2)  # maximum isometric force: median, largest


@pytest.fixture(scope="module", name="rollout", params=[ELASTIC, COMPLIANT])
def rollout_fixture(request: pytest.FixtureRequest) -> dict[str, Any]:
    """20 control steps of an elastic body (no floor) from its default pose under uniform random excitations: the
    compliant muscles' fiber lengths, muscle-tendon lengths and velocities, activations and forces at every control
    step boundary, and the excitations."""
    from supermimic.activation import MuscleActivation
    from supermimic.fiber import FiberDynamics

    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body
    from myosuite.physics import elastic_muscle as em

    m = compiled_body(body_model(request.param))
    n, dt = 10, float(m.opt.timestep)
    fb = FiberDynamics(m, n, dt, "cpu")
    muscle = MuscleActivation(m, n, dt, "cpu")
    d = mujoco.MjData(m)
    fadr = m.actuator_actadr[fb.cols]
    aadr = m.actuator_actadr + m.actuator_actnum - 1
    rng = np.random.default_rng(0)
    rec: dict[str, list] = {k: [] for k in ("fib", "act", "L", "Ld", "F", "Fel", "Lel", "Ldel", "ctrl")}

    def record() -> None:
        el = fb.elastic_cols
        for k, v in (("fib", d.act[fadr]), ("act", d.act[aadr]), ("L", d.actuator_length[fb.cols]),
                     ("Ld", d.actuator_velocity[fb.cols]), ("F", -d.actuator_force[fb.cols]),
                     ("Fel", d.actuator_force[el]), ("Lel", d.actuator_length[el]), ("Ldel", d.actuator_velocity[el])):
            rec[k].append(np.array(v))

    with em.install_cpu_callbacks():
        mujoco.mj_forward(m, d)
        em.initialize_fiber_lengths(m, d)
        mujoco.mj_forward(m, d)
        record()
        for _ in range(20):
            d.ctrl[:] = rng.random(m.nu)
            rec["ctrl"].append(d.ctrl.copy())
            for _ in range(n):
                mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            record()
    out = {k: torch.tensor(np.stack(v), dtype=torch.float32) for k, v in rec.items()}
    return {**out, "fb": fb, "muscle": muscle, "m": m}


def _one_step(r: dict[str, Any], hold_activation: bool = False) -> torch.Tensor:
    """The fiber model's step from every recorded state, ``(20, nf)``."""
    fb = r["fb"]
    out = []
    for t in range(20):
        acts = r["muscle"].trajectory(r["act"][t], r["ctrl"][t])
        sub = [x[fb.index] for x in acts]
        if hold_activation:
            sub = [sub[0]] * len(sub)
        out.append(fb.step(r["fib"][t], r["L"][t], r["Ld"][t], r["L"][t + 1], r["Ld"][t + 1], sub))
    return torch.stack(out)


def _gaps(r: dict[str, Any], fib1: torch.Tensor) -> tuple[tuple[float, float], tuple[float, float]]:
    """Median and largest fiber gap (optimal lengths) and tendon-force gap (maximum isometric force) after the step."""
    fb = r["fb"]
    fib = (fib1 - r["fib"][1:]).abs()
    tendon = (fb.tendon(fib1, r["L"][1:]) - r["F"][1:] / fb.f_max).abs()
    return (float(fib.median()), float(fib.max())), (float(tendon.median()), float(tendon.max()))


def _within(gaps: tuple, tols: tuple) -> list[bool]:
    return [g < t for gap, tol in zip(gaps, tols, strict=True) for g, t in zip(gap, tol, strict=True)]


def test_the_fiber_step_follows_the_simulator(rollout: dict[str, Any]) -> None:
    """One control step from the simulator's state gives its fiber lengths and tendon forces; holding the fiber
    length, or the activation over the step, does not."""
    tols = (_FIBER_ATOL, _TENDON_ATOL)
    gaps = _gaps(rollout, _one_step(rollout))
    assert all(_within(gaps, tols)), gaps
    held = _gaps(rollout, rollout["fib"][:-1])
    assert not any(_within(held, tols)), held
    stale = _gaps(rollout, _one_step(rollout, hold_activation=True))
    assert not any(_within(stale, tols)), stale
    # the simulator's own fibers and the torch tendon curve give its tendon forces
    fb = rollout["fb"]
    torch.testing.assert_close(fb.tendon(rollout["fib"], rollout["L"]), rollout["F"] / fb.f_max, atol=1e-4, rtol=0)


def test_elastic_forces_match_the_simulator(rollout: dict[str, Any]) -> None:
    """Every elastic muscle's force (compliant: the tendon; rigid branch: the Hill fiber) from the fiber state;
    MuJoCo's muscle law on the same lengths does not give it."""
    fb, m = rollout["fb"], rollout["m"]
    el = fb.elastic_cols
    act = rollout["act"][:, el]
    F = fb.force(rollout["Lel"], rollout["Ldel"], act, rollout["fib"])
    scale = float(rollout["Fel"].abs().max())
    torch.testing.assert_close(F, rollout["Fel"], atol=1e-4 * scale, rtol=0)
    native = fb.geo  # the compliant muscles' geometry evaluates MuJoCo's muscle curves on their parameters
    wrong = native.force(rollout["L"], rollout["Ld"], rollout["act"][:, fb.cols])
    assert float((wrong + rollout["F"]).abs().max()) > 1e-4 * scale
    del m


def test_the_fiber_gradient_is_the_implicit_derivative(rollout: dict[str, Any]) -> None:
    """The gradient of the step's fiber lengths in the end-of-step muscle-tendon lengths matches finite differences;
    without the differentiable Newton step it would vanish."""
    fb, r = rollout["fb"], rollout
    t = 3
    acts = [x[fb.index] for x in r["muscle"].trajectory(r["act"][t], r["ctrl"][t])]
    L1 = r["L"][t + 1].clone().requires_grad_(True)
    w = torch.linspace(0.5, 1.5, fb.num)

    def f(L: torch.Tensor) -> torch.Tensor:
        return (w * fb.step(r["fib"][t], r["L"][t], r["Ld"][t], L, r["Ld"][t + 1], acts)).sum()

    (g,) = torch.autograd.grad(f(L1), L1)
    eps = 1e-4
    fd = torch.stack([(f(L1.detach() + eps * e) - f(L1.detach() - eps * e)) / (2 * eps)
                      for e in torch.eye(fb.num)])  # fmt: skip
    assert float(g.abs().max()) > 1.0
    torch.testing.assert_close(g, fd, atol=0.05 * float(fd.abs().max()), rtol=0.05)


def test_the_fiber_mirror_pairs_left_and_right() -> None:
    """The fiber state's left-right map is an involution that swaps ``_r`` and ``_l`` muscles."""
    from supermimic.fiber import FiberDynamics
    from supermimic.mirror import partner_index

    from myosuite.envs.myo.tasks.mimic.tracking.models import compiled_body

    m = compiled_body(body_model(ELASTIC))
    fb = FiberDynamics(m, 10, 0.002, "cpu")
    names = [m.actuator(i).name for i in range(m.nu)]
    perm = fb.mirror_perm(torch.tensor(partner_index(names, "muscle")))
    assert torch.equal(perm[perm], torch.arange(fb.num)) and not torch.equal(perm, torch.arange(fb.num))
    for i, j in enumerate(perm.tolist()):
        assert fb.names[j] == fb.names[i][:-2] + {"_r": "_l", "_l": "_r"}[fb.names[i][-2:]]
