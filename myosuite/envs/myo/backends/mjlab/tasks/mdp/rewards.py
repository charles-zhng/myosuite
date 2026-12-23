# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Reward and metric terms shared by the MyoSuite mjlab tasks."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import mujoco
import torch
import warp as wp
from mjlab.managers.manager_base import ManagerTermBase

from myosuite.envs.myo.backends.mjlab.mjlab_env_base import MjlabEnvAccessor
from myosuite.terms.cocontraction import (
    MomentArmIndex,
    WastedTorqueCfg,
    wasted_torque_reward,
)
from myosuite.terms.joint_limits import activation_prices, joint_limit_torque
from myosuite.terms.metabolic_effort import MetabolicIndex, metabolic_power_from_data

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class wasted_torque(ManagerTermBase):  # noqa: N801  (mjlab term style)
    """Wasted muscle torque per body mass (N·m/kg), shape ``(N,)``.

    The mjlab half of :func:`myosuite.terms.cocontraction.wasted_torque_reward`, usable as a
    reward term (with a negative weight) and as a metric. Reads ``actuator_force`` and
    ``actuator_moment``, so the task needs ``mdp.sync_forward`` as its first termination term.

    Params:
        entity_name: Scene entity of the muscles.
        cfg: :class:`~myosuite.terms.cocontraction.WastedTorqueCfg` (joints, body mass).
    """

    def __init__(self, cfg: Any, env: ManagerBasedRlEnv) -> None:
        weight = float(getattr(cfg, "weight", 0.0))
        if not math.isfinite(weight) or weight > 0:
            raise ValueError(
                "Wasted torque reward weight must be finite and non-positive."
            )
        super().__init__(env)
        name: str = cfg.params["entity_name"]
        cost: WastedTorqueCfg = cfg.params.get("cfg") or WastedTorqueCfg()
        index = MomentArmIndex.from_model(
            env.sim.mj_model,
            cost.joints,
            body_mass=cost.body_mass,
            name_prefix=f"{name}/",
        )
        self._index = index.to_backend(
            lambda a: torch.as_tensor(
                a,
                dtype=torch.float32 if a.dtype.kind == "f" else torch.int64,
                device=env.device,
            )
        )

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        entity_name: str,
        cfg: WastedTorqueCfg | None = None,
    ) -> torch.Tensor:
        del cfg, entity_name
        accessor = MjlabEnvAccessor(env.sim.model, env.sim.data, env.step_dt)
        return wasted_torque_reward(accessor, {}, moment_index=self._index)[
            "wasted_torque"
        ]


class metabolic_power(ManagerTermBase):  # noqa: N801  (mjlab term style)
    """Muscle metabolic power per body mass (W/kg), shape ``(N,)``.

    The mjlab half of :func:`myosuite.terms.metabolic_effort.metabolic_power_from_data`
    (Umberger 2010), usable as a reward term (with a negative weight) and as a metric.
    Reads ``actuator_length``, ``actuator_velocity``, ``act`` and ``ctrl``, so the task
    needs ``mdp.sync_forward`` as its first termination term.

    Params:
        body_mass: Normaliser in kg (``None``: the scene's total mass).
        energy: :class:`~myosuite.biomechanics.metabolics.EnergyModelCfg`
            (``None``: the defaults).
    """

    def __init__(self, cfg: Any, env: ManagerBasedRlEnv) -> None:
        weight = float(getattr(cfg, "weight", 0.0))
        if not math.isfinite(weight) or weight > 0:
            raise ValueError("Metabolic reward weight must be finite and non-positive.")
        super().__init__(env)
        index = MetabolicIndex.from_model(
            env.sim.mj_model,
            body_mass=cfg.params.get("body_mass"),
            energy=cfg.params.get("energy"),
        )
        self._index = index.to_torch(env.device)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        body_mass: float | None = None,
        energy: Any = None,
    ) -> torch.Tensor:
        del body_mass, energy
        d = env.sim.data
        return metabolic_power_from_data(
            torch, self._index, d.actuator_length, d.actuator_velocity, d.act, d.ctrl
        )


def limit_torque_from_sim(sim: Any, share: torch.Tensor) -> torch.Tensor:
    """:func:`~myosuite.terms.joint_limits.joint_limit_torque` of every env, ``(N,)``.

    Args:
        sim: The mjlab simulation (after its ``forward``).
        share: ``(njnt,)`` factor of each joint of the scene.
    """
    # accepted: no entity.data API for the constraint rows
    d = sim.wp_data
    kind = wp.to_torch(d.efc.type)
    rows = torch.arange(kind.shape[1], device=kind.device)
    return joint_limit_torque(
        torch,
        kind,
        wp.to_torch(d.efc.id).long(),
        wp.to_torch(d.efc.force),
        rows < wp.to_torch(d.nefc)[:, None],
        int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT),
        share,
    )


class limit_torque(ManagerTermBase):  # noqa: N801  (mjlab term style)
    """Joint-limit torque priced as mean squared muscle activation, shape ``(N,)``.

    The mjlab half of the CPU envs' ``effort_limit_torque``
    (:mod:`myosuite.terms.joint_limits`). Reads the constraint rows, so the task needs
    ``mdp.sync_forward`` as its first termination term.

    Params:
        entity_name: Scene entity of the body.
    """

    def __init__(self, cfg: Any, env: ManagerBasedRlEnv) -> None:
        weight = float(getattr(cfg, "weight", 0.0))
        if not math.isfinite(weight) or weight > 0:
            raise ValueError(
                "Limit torque reward weight must be finite and non-positive."
            )
        super().__init__(env)
        prices = activation_prices(
            env.sim.mj_model, name_prefix=f"{cfg.params['entity_name']}/"
        )
        self._prices = torch.as_tensor(prices, dtype=torch.float32, device=env.device)

    def __call__(self, env: ManagerBasedRlEnv, entity_name: str) -> torch.Tensor:
        del entity_name
        return limit_torque_from_sim(env.sim, self._prices)
