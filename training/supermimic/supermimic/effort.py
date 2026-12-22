# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The task's effort penalties (``EffortCfg``) on method states, differentiable.

The env scores the mean squared muscle activation (``mimic_tracking.mdp.muscle_effort``) and the wasted muscle torque
per body mass (``mdp.wasted_torque``, :mod:`myosuite.terms.cocontraction`) of the post-step state. Here the activation
is the state's, the moment arms are the rates of the muscle lengths under unit velocities of the scored joints
(:meth:`~.muscle_geometry.MuscleGeometry.length_velocities`; MuJoCo's ``actuator_moment`` with the coupled joints'
chain rule, as ``cocontraction.muscle_moment_arms``) and the forces are the muscle force law on the state, an elastic
body's from its fiber state (:class:`~.fiber.FiberDynamics`). The torque sum is ``cocontraction.wasted_muscle_torque``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np
import torch

from myosuite.envs.myo.tasks.mimic.tracking.models import ModelInfo
from myosuite.terms.cocontraction import (
    MomentArmIndex,
    WastedTorqueCfg,
    wasted_muscle_torque,
)

from .muscle_geometry import MuscleGeometry


class WastedTorque:
    """Wasted muscle torque per body mass (N·m/kg) of states ``S``.

    Args:
        m: The compiled body (actuators in action order).
        joints: Independent hinge or slide joints whose DOFs are scored.
        body_mass: Normaliser in kg.
        device: Torch device.
        fiber: An elastic body's :class:`~.fiber.FiberDynamics` (its muscles' forces read the fiber state ``S[8]``).
    """

    def __init__(self, m: mujoco.MjModel, joints: tuple[str, ...], body_mass: float, device: str,
                 fiber: Any = None) -> None:  # fmt: skip
        index = MomentArmIndex.from_model(
            m, joints, body_mass=body_mass
        )  # validates the joints
        cols = set(index.actuator_ids.tolist())
        if (
            fiber is not None
        ):  # every elastic muscle: their force law takes them together
            cols |= set(np.asarray(fiber.elastic_cols).tolist())
        cols = np.array(sorted(cols), dtype=np.int64)
        self.joints, self.body_mass, self.fiber = (
            tuple(joints),
            float(index.body_mass),
            fiber,
        )
        self.cols = torch.as_tensor(cols, device=device)
        """Actuator indices of the muscles evaluated (those crossing the scored joints, and an elastic body's)."""
        self.geo = MuscleGeometry(m, device, actuators=cols)
        names = ModelInfo(m).indep_names
        basis = np.zeros((len(joints), len(names)), dtype=np.float32)
        basis[np.arange(len(joints)), [names.index(j) for j in joints]] = 1.0
        self.basis = torch.as_tensor(basis, device=device)
        if fiber is not None:
            self._el = torch.as_tensor(
                np.searchsorted(cols, fiber.elastic_cols), device=device
            )

    def moment_arms_forces(self, S: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        """Moment arms (m), ``(..., n_m, n_d)``, and forces (N, negative = pulling), ``(..., n_m)``, of the muscles
        :attr:`cols` about the scored joints."""
        q, qd, act = S[4], S[5], S[6][..., self.cols]
        qds = torch.cat(
            (qd.unsqueeze(-2), self.basis.expand(qd.shape[:-1] + self.basis.shape)), -2
        )
        L, Ld = self.geo.length_velocities(q, qds)
        v = Ld[..., 0, :]
        F = self.geo.force(L, v, act)
        if self.fiber is not None:
            el = self._el
            F = F.index_copy(
                -1, el, self.fiber.force(L[..., el], v[..., el], act[..., el], S[8])
            )
        return Ld[..., 1:, :].transpose(-1, -2), F

    def __call__(self, S: tuple) -> torch.Tensor:
        """``sum_j (sum_m |tau_mj| - |sum_m tau_mj|) / body_mass``, ``(...)``."""
        arms, F = self.moment_arms_forces(S)
        return wasted_muscle_torque(torch, arms, F) / self.body_mass


def wasted_torque_of_env(
    env: Any, m: mujoco.MjModel, device: str, fiber: Any = None
) -> WastedTorque | None:
    """The :class:`WastedTorque` of the env's wasted-torque reward term (``None`` without one), with its joints and
    body mass (the term's, else the env's scene mass, as the term computes it).

    Raises:
        NotImplementedError: If the env has more than one such term.
    """
    from myosuite.envs.myo.backends.mjlab.tasks import mdp  # noqa: PLC0415

    rm = env.reward_manager
    cfgs = [tc for tc in rm._term_cfgs if isinstance(tc.func, mdp.wasted_torque)]
    if not cfgs:
        return None
    if len(cfgs) > 1:
        raise NotImplementedError("more than one wasted-torque reward term")
    cost: WastedTorqueCfg = cfgs[0].params.get("cfg") or WastedTorqueCfg()
    mass = (
        cost.body_mass
        if cost.body_mass is not None
        else mujoco.mj_getTotalmass(env.sim.mj_model)
    )
    return WastedTorque(m, cost.joints, mass, device, fiber)


class MetabolicCost:
    """Muscle metabolic power per body mass (W/kg) of states ``S`` (``myosuite.terms.metabolic_effort``, Umberger
    2010), as the env's ``mdp.metabolic_power`` scores the simulator's arrays.

    The lengths and velocities are the heads' muscle geometry, the activations ``S[6]``, an elastic body's compliant
    fiber lengths ``S[8]`` and the excitations the ones applied in the step that led to ``S``.

    Args:
        m: The compiled body (actuators in action order).
        body_mass: Normaliser in kg.
        device: Torch device.
        energy: The env term's energy-model options (``None``: the defaults).
    """

    def __init__(
        self, m: mujoco.MjModel, body_mass: float, device: str, energy: Any = None
    ) -> None:
        from myosuite.terms.metabolic_effort import MetabolicIndex  # noqa: PLC0415

        self.index = MetabolicIndex.from_model(
            m, body_mass=body_mass, energy=energy
        ).to_torch(device)
        self.body_mass = float(body_mass)

    def __call__(
        self, S: tuple, L: torch.Tensor, Ld: torch.Tensor, u: torch.Tensor
    ) -> torch.Tensor:
        """W/kg, ``(...)``, of states ``S`` with all muscles' lengths ``L`` and velocities ``Ld`` and excitations
        ``u`` (action order)."""
        from myosuite.terms.metabolic_effort import metabolic_power, muscle_state  # noqa: PLC0415

        ids = self.index.actuator_ids
        fib = S[8] if len(S) > 8 else None
        # the activation heat's u^0.6 has an infinite slope at 0
        u = u[..., ids].clamp(min=1e-6)
        state = muscle_state(
            torch, self.index, L[..., ids], Ld[..., ids], S[6][..., ids], u, fib
        )
        return metabolic_power(torch, self.index, state)


def metabolic_of_env(env: Any, m: mujoco.MjModel, device: str) -> MetabolicCost | None:
    """The :class:`MetabolicCost` of the env's metabolic reward term (``None`` without one), with its body mass.

    Raises:
        NotImplementedError: If the env has more than one such term.
    """
    from myosuite.envs.myo.backends.mjlab.tasks import mdp  # noqa: PLC0415

    terms = [
        tc.func
        for tc in env.reward_manager._term_cfgs
        if isinstance(tc.func, mdp.metabolic_power)
    ]
    if not terms:
        return None
    if len(terms) > 1:
        raise NotImplementedError("more than one metabolic reward term")
    return MetabolicCost(m, terms[0]._index.body_mass, device, terms[0]._index.energy)


EXCITATION = "excitation"
"""``StepCtx.cache`` key of the excitations applied in the step that led to the state (the action with motor
noise; absent: the action itself)."""


def _metabolic(
    h: Any, ctx: Any, body_mass: float | None = None, energy: Any = None
) -> torch.Tensor:
    """Metabolic power per body mass of the state (the heads' :class:`MetabolicCost`, which carries the term's
    body mass and energy model)."""
    del body_mass, energy
    cost = h.metabolic
    if cost is None:
        raise ValueError("the heads were built without the metabolic term")
    if "metabolic" not in ctx.cache:
        L, Ld, _ = h.muscles(ctx)
        ctx.cache["metabolic"] = cost(ctx.S, L, Ld, ctx.cache.get(EXCITATION, ctx.a))
    return ctx.cache["metabolic"]


def _activation(h: Any, ctx: Any) -> torch.Tensor:
    """Mean squared muscle activation of the state."""
    act = ctx.S[6]
    return (act * act).mean(-1)


def _wasted_torque(
    h: Any, ctx: Any, entity_name: str, cfg: WastedTorqueCfg | None = None
) -> torch.Tensor:
    """Wasted muscle torque per body mass of the state (the heads' :class:`WastedTorque`)."""
    del entity_name
    w = h.wasted_torque
    if w is None or (cfg is not None and tuple(cfg.joints) != w.joints):
        raise ValueError("the heads were built without this wasted-torque term")
    if "wasted_torque" not in ctx.cache:
        ctx.cache["wasted_torque"] = w(ctx.S)
    return ctx.cache["wasted_torque"]


_LIMIT_SCALE = 1e3
"""The state carries the joint-limit cost (a mean squared activation, 0.001-0.1 on a limit) in thousandths, so that the
world model's touch normalizer, whose standard deviation has a floor of 0.01, resolves it."""


def limit_torque_of_env(env: Any) -> Callable[[], torch.Tensor] | None:
    """The env's joint-limit cost of the simulator's state in thousandths, ``() -> (N,)`` (``None`` without that
    reward term).

    Raises:
        NotImplementedError: If the env has more than one such term.
    """
    from myosuite.envs.myo.backends.mjlab.tasks import mdp  # noqa: PLC0415

    cfgs = [
        tc
        for tc in env.reward_manager._term_cfgs
        if isinstance(tc.func, mdp.limit_torque)
    ]
    if not cfgs:
        return None
    if len(cfgs) > 1:
        raise NotImplementedError("more than one limit-torque reward term")
    return lambda: _LIMIT_SCALE * cfgs[0].func(env, **cfgs[0].params)


def _limit_torque(h: Any, ctx: Any, entity_name: str) -> torch.Tensor:
    """Joint-limit cost of the state: the simulator's, or in imagination the world model's prediction of it."""
    del entity_name
    n = h.num_touch
    if n is None or ctx.S[7].shape[-1] != n + 1:
        raise ValueError("the state carries no joint-limit cost")
    return ctx.S[7][..., n] / _LIMIT_SCALE


def analytic_effort(func: Any) -> Callable[..., torch.Tensor] | None:
    """The implementation ``fn(heads, ctx, **params)`` of an effort reward term of the env cfg (``None`` if ``func``
    is not one)."""
    from myosuite.envs.myo.backends.mjlab.tasks import mdp  # noqa: PLC0415
    from myosuite.envs.myo.backends.mjlab.tasks.mimic_tracking import mdp as mimic_mdp  # noqa: PLC0415

    if func is mimic_mdp.muscle_effort:
        return _activation
    if isinstance(func, mdp.wasted_torque):
        return _wasted_torque
    if isinstance(func, mdp.metabolic_power):
        return _metabolic
    if isinstance(func, mdp.limit_torque):
        return _limit_torque
    return None
