# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Elastic-tendon muscles (:mod:`myosuite.physics.elastic_muscle`) on the mjlab backend.

Add :func:`elastic_muscle_event_cfg` to a task's events. Its term installs the MuJoCo
Warp callbacks when the env is built (:func:`install_elastic_muscles`) and puts the
fibers of the reset envs at static equilibrium in ``reset(env_ids)``. The event manager
calls that hook after every reset event and after the command resets (which write the
reference pose of the tracking tasks), so the equilibrium sees the final reset pose and
activation. A model without elastic muscles makes the term a no-op.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.manager_base import ManagerTermBase

from myosuite.envs.myo.backends.mjlab.elastic_muscle_warp import (
    ElasticMuscleCallbacks,
    elastic_actuator_ids,
    initialize_fiber_lengths,
    make_callbacks,
)
from myosuite.envs.myo.backends.mjlab.mjlab_env_base import normalize_mjlab_env_ids

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def install_elastic_muscles(env: ManagerBasedRlEnv) -> ElasticMuscleCallbacks | None:
    """Install the elastic-muscle Warp callbacks on ``env.sim`` (re-captures the graphs).

    Only ``act_dyn`` and ``act_gain`` are set: the force kernel writes the whole force,
    and leaving ``act_bias`` out keeps any other bias callback in place.

    Returns:
        The callbacks, or ``None`` if the model has no elastic muscles.
    """
    ids = elastic_actuator_ids(env.sim.mj_model)
    if ids.size == 0:
        return None
    callbacks = make_callbacks(env.sim.wp_model, ids)
    env.sim.set_callbacks(act_dyn=callbacks.act_dyn, act_gain=callbacks.act_gain)
    return callbacks


class reset_elastic_fiber_lengths(ManagerTermBase):  # noqa: N801  (mjlab term style)
    """Static-equilibrium fiber lengths of the reset envs (and the callback installer).

    ``params["install"]`` (default ``True``) installs the callbacks at construction.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(env)
        ids = elastic_actuator_ids(env.sim.mj_model).astype(np.int32)
        self._ids = wp.array(
            ids, dtype=int, device=env.sim.wp_model.actuator_actadr.device
        )
        self.callbacks = (
            install_elastic_muscles(env) if cfg.params.get("install", True) else None
        )

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        install: bool = True,
    ) -> None:
        """No-op: the reset pose may still change; :meth:`reset` does the work."""
        del env, env_ids, install

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Forward the reset state and write the equilibrium fiber lengths of *env_ids*."""
        if self._ids.shape[0] == 0:
            return
        env_ids = normalize_mjlab_env_ids(self._env, env_ids)
        if env_ids.numel() == 0:
            return
        sim = self._env.sim
        sim.forward()
        worlds = wp.from_torch(env_ids.to(torch.int32).contiguous(), dtype=wp.int32)
        initialize_fiber_lengths(sim.wp_model, sim.wp_data, self._ids, worlds)


def elastic_muscle_event_cfg(install: bool = True) -> EventTermCfg:
    """The reset event that turns elastic muscles on for an mjlab task.

    Args:
        install: Install the Warp callbacks when the env is built.
    """
    return EventTermCfg(
        func=reset_elastic_fiber_lengths, mode="reset", params={"install": install}
    )
