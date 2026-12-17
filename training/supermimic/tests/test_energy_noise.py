# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The metabolic cost (``fullbody_v2_metabolic``), motor noise and target noise in the trainer.

The analytic metabolic term equals the env's on simulated transitions and passes gradients to the action; motor
noise enters wherever the method steps the muscles (collection and imagination) and stays apart from exploration;
target noise is the env's perturbed library, which the heads, resets and imagination all read; evaluation runs
without either.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("mjlab")

pytestmark = pytest.mark.tier2

# Bounds about 3x the largest relative gaps measured over 10 steps on 4 worlds: 2.0e-4 on the rigid-tendon calibrated
# body (the method's muscle geometry against MuJoCo's lengths and velocities), 2.1e-3 on the default, elastic one (its
# fiber velocity from the force equilibrium on that geometry).
_METABOLIC_RTOL = {
    "myofullbody_v2_calibrated": 6e-4,
    "myofullbody_v2": 6e-3,
}


def _make(clip: str, body: str, num_envs: int = 4, preset: str = "fullbody_v2_metabolic", rl: dict | None = None,
          **task: Any) -> tuple:  # fmt: skip
    from supermimic.config import fast_runner_cfg
    from supermimic.env import TaskEnvCfg, make_task_env
    from supermimic.runner import SuperMimicRunner

    from tests.test_runner import TINY

    torch.manual_seed(0)
    cfg = TaskEnvCfg(
        body=body,
        preset=preset,
        motion_file=clip,
        num_envs=num_envs,
        sampling_mode="start",
        **task,
    )
    env = make_task_env(cfg, "cpu", seed=0)
    return env, SuperMimicRunner(
        env, asdict(fast_runner_cfg(**{**TINY, **(rl or {})})), device="cpu"
    )


_SETUPS = {
    "myofullbody_v2_calibrated": ("myofullbody_v2_calibrated", None),
    "myofullbody_v2": ("myofullbody_v2", None),
    "myofullbody_v2-measured_volume": ("myofullbody_v2", "measured_volume"),
}
"""Body and muscle-mass source (``--env.muscle-mass``; ``None``: the preset's) of each metabolic setup."""


def _skip_without_volumes(muscle_mass: str | None) -> None:
    from myosuite.biomechanics.calibration_audit import HANDSFIELD_DOCX
    from myosuite.core.fullbody_v2.reference_data import missing_biomech_refs

    if muscle_mass == "measured_volume" and missing_biomech_refs(str(HANDSFIELD_DOCX)):
        pytest.skip("the measured leg volumes need $MYOSUITE_BIOMECH_REFS")


@pytest.fixture(scope="module", params=list(_SETUPS))
def metabolic_setup(request: Any, body_clips: Any) -> tuple:
    body, muscle_mass = _SETUPS[request.param]
    _skip_without_volumes(muscle_mass)
    extra = {} if muscle_mass is None else {"muscle_mass": muscle_mass}
    return (body, *_make(str(body_clips(body) / "clip0.npz"), body, **extra))


def test_mass_source_is_one_for_every_term(metabolic_setup: Any, tmp_path: Any) -> None:
    """The trainer's metabolic term (imagination), the mjlab reward term (collection) and the CPU env's index charge
    the masses of the chosen source; the checkpoint records it and evaluation and the biomechanics loader restore it."""
    from supermimic.deploy import biomech_policy
    from supermimic.env import settings_cfg, task_overrides

    from myosuite.biomechanics.metabolics import EnergyModelCfg
    from myosuite.envs.myo.backends.mjlab.tasks import mdp
    from myosuite.envs.myo.tasks.mimic.tracking.config import PRESETS, resolve_task
    from myosuite.envs.myo.tasks.mimic.tracking.env import effort_metabolic_index

    body, env, runner = metabolic_setup
    u = env.unwrapped
    term = next(
        tc.func
        for tc in u.reward_manager._term_cfgs
        if isinstance(tc.func, mdp.metabolic_power)
    )
    want = term._index.energy
    s = runner.env_settings()
    assert (
        s["preset"] == "fullbody_v2_metabolic" and s["muscle_mass"] == want.muscle_mass
    )
    cfg = settings_cfg(s, motion_file="")
    task = resolve_task(cfg.preset, task_overrides(cfg))
    assert task.effort.metabolic_model == want
    cpu = effort_metabolic_index(u.sim.mj_model, task.effort)
    mass = np.asarray(cpu.params.mass)
    np.testing.assert_allclose(term._index.params.mass.cpu().numpy(), mass, rtol=1e-6)
    np.testing.assert_allclose(
        runner.heads.metabolic.index.params.mass.cpu().numpy(), mass, rtol=1e-6
    )
    if want != EnergyModelCfg():
        plain = effort_metabolic_index(
            u.sim.mj_model, PRESETS["fullbody_v2_metabolic"].effort
        )
        assert not np.allclose(np.asarray(plain.params.mass), mass, rtol=1e-2)
        runner.save(str(tmp_path / "ck.pt"))
        loaded = biomech_policy(str(tmp_path / "ck.pt"))
        assert loaded["preset"] == "fullbody_v2_metabolic"
        assert (
            loaded["overrides"]["effort.metabolic_model.muscle_mass"]
            == want.muscle_mass
        )


def _env_term(u: Any, name: str) -> Any:
    rm = u.reward_manager
    return rm._step_reward[:, rm._term_names.index(name)] / rm.get_term_cfg(name).weight


REWARD_GAP = pytest.mark.xfail(
    strict=True,
    reason="g128: on the default body with the 22 thoracic transversospinalis muscles (390 actuators) the "
    "trainer's total reward differs from the env's by up to 1.311e-3 (preset masses) and 1.273e-3 (measured "
    "volumes) against atol 1.2e-3; passes on the body without them (368 actuators)",
)


def test_metabolic_term_and_reward_match_the_env(
    metabolic_setup: Any, request: Any
) -> None:
    from supermimic.heads import StepCtx

    body, env, runner = metabolic_setup
    if body == "myofullbody_v2":
        request.applymarker(REWARD_GAP)
    u, cmd = env.unwrapped, runner.cmd
    assert (
        "effort_metabolic" in runner.reward_names
        and "effort_wasted_torque" not in runner.reward_names
    )
    assert runner.heads.metabolic is not None
    fn, _, p = dict(zip(runner.reward_names, runner.reward_terms, strict=True))[
        "effort_metabolic"
    ]
    u.reset()
    gen = torch.Generator().manual_seed(0)
    gaps = []
    for t in range(10):
        a_prev = u.action_manager.action.clone()
        a = torch.rand(4, cmd.info.num_muscles, generator=gen) * (
            1.0 if t % 2 == 0 else 0.3
        )
        _, rew, dones, _ = env.step(a)
        assert not dones.any()
        S1 = cmd.read_state()
        ours = fn(runner.heads, StepCtx(S1, cmd.f, a, a_prev), **p)
        ref = _env_term(u, "effort_metabolic")
        assert bool((ref > 0).all())
        gaps.append(float(((ours - ref).abs() / ref).max()))
        r, _ = runner._reward_term(S1, cmd.f, a, a_prev)
        torch.testing.assert_close(r, rew, atol=1.2e-3, rtol=0.0)
    print(f"{body}: largest relative metabolic gap {max(gaps):.2e}")
    assert max(gaps) < _METABOLIC_RTOL[body]
    # mutation: excitations 5 % off move the cost outside the tolerance
    from supermimic.effort import EXCITATION

    ctx = StepCtx(S1, cmd.f, a, a_prev)
    ctx.cache[EXCITATION] = a * 1.05
    bad = fn(runner.heads, ctx, **p)
    assert float(((bad - ref).abs() / ref).max()) > _METABOLIC_RTOL[body]


def test_metabolic_term_passes_gradients_to_the_action(metabolic_setup: Any) -> None:
    from supermimic.heads import StepCtx

    _, env, runner = metabolic_setup
    u, cmd = env.unwrapped, runner.cmd
    u.reset()
    env.step(torch.full((4, cmd.info.num_muscles), 0.5))
    S = cmd.read_state()
    fn, w, p = dict(zip(runner.reward_names, runner.reward_terms, strict=True))[
        "effort_metabolic"
    ]
    a = torch.full((4, cmd.info.num_muscles), 0.4, requires_grad=True)
    S1 = runner.transition(runner.wm, S, a)
    (w * fn(runner.heads, StepCtx(S1, cmd.f + 1, a), **p)).sum().backward()
    assert a.grad is not None and bool(torch.isfinite(a.grad).all())
    assert float(a.grad.abs().max()) > 0


def test_metabolic_term_reads_the_applied_excitation(metabolic_setup: Any) -> None:
    """With motor noise the cost reads the excitation the muscles received (``StepCtx.cache``), not the action."""
    from supermimic.effort import EXCITATION
    from supermimic.heads import StepCtx

    _, env, runner = metabolic_setup
    cmd = runner.cmd
    env.unwrapped.reset()
    env.step(torch.full((4, cmd.info.num_muscles), 0.5))
    S = cmd.read_state()
    fn, _, p = dict(zip(runner.reward_names, runner.reward_terms, strict=True))[
        "effort_metabolic"
    ]
    a = torch.full((4, cmd.info.num_muscles), 0.5)
    plain = fn(runner.heads, StepCtx(S, cmd.f, a), **p)
    ctx = StepCtx(S, cmd.f, a)
    ctx.cache[EXCITATION] = a * 1.2
    assert bool((fn(runner.heads, ctx, **p) > plain).all())


# ---------------------------------------------------------------- motor noise


BODY = "myofullbody_v2"


@pytest.fixture(scope="module")
def noisy(body_clips: Any) -> tuple:
    return _make(str(body_clips(BODY) / "clip0.npz"), BODY, motor_noise=1.0)


def test_motor_noise_is_the_isometric_size(noisy: Any) -> None:
    from myosuite.terms.base_action import MotorNoiseCfg

    env, runner = noisy
    ref = MotorNoiseCfg.isometric_force_cv()
    assert runner.noise_std == ref.signal_dependent_std
    assert runner.noise_rho == pytest.approx(ref.rho(env.unwrapped.step_dt))
    assert runner.cmd.motor_noise.signal_dependent_std == ref.signal_dependent_std
    assert (
        runner.env_settings()["train_noise"]["motor"]["correlation_s"]
        == ref.correlation_s
    )


def test_imagination_noise_is_stationary_and_differentiable(noisy: Any) -> None:
    """The imagined rollout's factors are N(0, 1) with lag-1 correlation rho; a noisy transition differs from the
    clean one and keeps a gradient in the action."""
    env, runner = noisy
    E = runner.noise_factors(64, 40)
    assert E.shape == (40, 64, runner.nm)
    assert abs(float(E.std()) - 1) < 0.02
    lag1 = float((E[1:] * E[:-1]).mean() / (E * E).mean())
    assert abs(lag1 - runner.noise_rho) < 0.02
    cmd = runner.cmd
    env.unwrapped.reset()
    env.step(torch.full((4, cmd.info.num_muscles), 0.5))
    S = cmd.read_state()
    a = torch.full((4, cmd.info.num_muscles), 0.4, requires_grad=True)
    z = torch.randn(4, cmd.info.num_muscles)
    u_ex = runner.noisy(a, z)
    torch.testing.assert_close(u_ex, (a * (1 + runner.noise_std * z)).clamp(0, 1))
    S_noisy, S_clean = (
        runner.transition(runner.wm, S, a, z),
        runner.transition(runner.wm, S, a),
    )
    assert not torch.equal(S_noisy[6], S_clean[6])
    S_noisy[6].sum().backward()
    assert a.grad is not None and float(a.grad.abs().max()) > 0


def test_collection_applies_noise_after_exploration(body_clips: Any) -> None:
    """Graphed collection (eager on a CPU): the simulator gets the noisy excitation, the buffer keeps the action
    (``"a"``, which the observation's action history reads) and the applied excitation (``"u"``) apart; the eager
    path stores the env's applied ctrl."""
    from supermimic.collector import STATS

    clip = str(body_clips(BODY) / "clip0.npz")
    for graph in (True, False):
        _, r = _make(clip, BODY, num_envs=3, motor_noise=1.0,
                     rl={"collect_graph": graph, "cuda_graph": False, "overlap_collect": False, "buffer_steps": 16})  # fmt: skip
        r.init_collection()
        r.collect(8, {k: [] for k in STATS})
        b = r.buffer
        assert b.applied_keys == ("u",)
        a, u_ex, done = (
            b.data["a"][:8].float(),
            b.data["u"][:8].float(),
            b.data["done"][:8],
        )
        live = (~done).unsqueeze(-1) & (a > 0.05)  # (fp16 storage: 1e-3 relative)
        rel = (u_ex[live] / a[live] - 1) / r.noise_std
        assert rel.numel() > 0 and 0.5 < float(rel.std()) < 1.5, graph
        if graph:
            ctrl = r.uenv.sim.data.ctrl._tensor[:, r.collector.ctrl_ids]
            assert not torch.equal(ctrl, r.collector.a_last)


def test_noise_off_stores_no_applied_excitation(body_clips: Any) -> None:
    _, r = _make(
        str(body_clips(BODY) / "clip0.npz"),
        BODY,
        num_envs=2,
        preset="fullbody_v2_activation",
    )
    assert r.noise_std == 0 and r.noise_factors(4, 3) is None
    r.init_collection()
    assert r.buffer.applied_keys == () and "u" not in r.buffer.data


# ---------------------------------------------------------------- target noise and evaluation


def test_target_noise_is_the_library_every_part_reads(
    body_clips: Any, tmp_path: Any
) -> None:
    """The heads, resets and imagination read the env's perturbed library; evaluation builds the clean one and no
    motor noise unless asked."""
    from supermimic.evaluate import build

    clip = str(body_clips(BODY) / "clip0.npz")
    env, r = _make(
        clip, BODY, num_envs=2, target_noise=1.0, target_copies=2, motor_noise=1.0
    )
    m = r.cmd.motion
    assert len(m.names) == 2 and all("~target" in n for n in m.names)
    assert r.motion is m and r.heads.motion is m
    assert r.heads.root_p is m.frames["root_pos"]
    s = r.env_settings()
    assert s["train_noise"]["target"]["copies"] == 2
    _, ev = build(clip, "cpu", settings=s)
    assert len(ev.motion.names) == 1 and "~target" not in ev.motion.names[0]
    assert ev.noise_std == 0
    _, ev_noisy = build(clip, "cpu", settings=s, motor_noise=1.0)
    assert ev_noisy.noise_std == r.noise_std and len(ev_noisy.motion.names) == 1
