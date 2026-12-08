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
from myosuite.terms.cocontraction import MomentArmIndex, WastedTorqueCfg, wasted_muscle_torque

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
        index = MomentArmIndex.from_model(m, joints, body_mass=body_mass)  # validates the joints
        cols = set(index.actuator_ids.tolist())
        if fiber is not None:  # every elastic muscle: their force law takes them together
            cols |= set(np.asarray(fiber.elastic_cols).tolist())
        cols = np.array(sorted(cols), dtype=np.int64)
        self.joints, self.body_mass, self.fiber = tuple(joints), float(index.body_mass), fiber
        self.cols = torch.as_tensor(cols, device=device)
        """Actuator indices of the muscles evaluated (those crossing the scored joints, and an elastic body's)."""
        self.geo = MuscleGeometry(m, device, actuators=cols)
        names = ModelInfo(m).indep_names
        basis = np.zeros((len(joints), len(names)), dtype=np.float32)
        basis[np.arange(len(joints)), [names.index(j) for j in joints]] = 1.0
        self.basis = torch.as_tensor(basis, device=device)
        if fiber is not None:
            self._el = torch.as_tensor(np.searchsorted(cols, fiber.elastic_cols), device=device)

    def moment_arms_forces(self, S: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        """Moment arms (m), ``(..., n_m, n_d)``, and forces (N, negative = pulling), ``(..., n_m)``, of the muscles
        :attr:`cols` about the scored joints."""
        q, qd, act = S[4], S[5], S[6][..., self.cols]
        qds = torch.cat((qd.unsqueeze(-2), self.basis.expand(qd.shape[:-1] + self.basis.shape)), -2)
        L, Ld = self.geo.length_velocities(q, qds)
        v = Ld[..., 0, :]
        F = self.geo.force(L, v, act)
        if self.fiber is not None:
            el = self._el
            F = F.index_copy(-1, el, self.fiber.force(L[..., el], v[..., el], act[..., el], S[8]))
        return Ld[..., 1:, :].transpose(-1, -2), F

    def __call__(self, S: tuple) -> torch.Tensor:
        """``sum_j (sum_m |tau_mj| - |sum_m tau_mj|) / body_mass``, ``(...)``."""
        arms, F = self.moment_arms_forces(S)
        return wasted_muscle_torque(torch, arms, F) / self.body_mass


def wasted_torque_of_env(env: Any, m: mujoco.MjModel, device: str, fiber: Any = None) -> WastedTorque | None:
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
    mass = cost.body_mass if cost.body_mass is not None else mujoco.mj_getTotalmass(env.sim.mj_model)
    return WastedTorque(m, cost.joints, mass, device, fiber)


def _activation(h: Any, ctx: Any) -> torch.Tensor:
    """Mean squared muscle activation of the state."""
    act = ctx.S[6]
    return (act * act).mean(-1)


def _wasted_torque(h: Any, ctx: Any, entity_name: str, cfg: WastedTorqueCfg | None = None) -> torch.Tensor:
    """Wasted muscle torque per body mass of the state (the heads' :class:`WastedTorque`)."""
    del entity_name
    w = h.wasted_torque
    if w is None or (cfg is not None and tuple(cfg.joints) != w.joints):
        raise ValueError("the heads were built without this wasted-torque term")
    if "wasted_torque" not in ctx.cache:
        ctx.cache["wasted_torque"] = w(ctx.S)
    return ctx.cache["wasted_torque"]


def analytic_effort(func: Any) -> Callable[..., torch.Tensor] | None:
    """The implementation ``fn(heads, ctx, **params)`` of an effort reward term of the env cfg (``None`` if ``func``
    is not one)."""
    from myosuite.envs.myo.backends.mjlab.tasks import mdp  # noqa: PLC0415
    from myosuite.envs.myo.backends.mjlab.tasks.mimic_tracking import mdp as mimic_mdp  # noqa: PLC0415

    if func is mimic_mdp.muscle_effort:
        return _activation
    if isinstance(func, mdp.wasted_torque):
        return _wasted_torque
    return None
