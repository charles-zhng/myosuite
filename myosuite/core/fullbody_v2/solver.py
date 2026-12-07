# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Solver pass: integrator, timestep, iterations and buffer sizes from the config."""

from __future__ import annotations

import mujoco

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

INTEGRATORS: dict[str, mujoco.mjtIntegrator] = {
    "euler": mujoco.mjtIntegrator.mjINT_EULER,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    "discrete": mujoco.mjtIntegrator.mjINT_DISCRETE,
}

_EULERDAMP = int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Write the solver options of *cfg* to *spec* in place.

    Sets ``integrator``, ``timestep``, ``iterations``, ``ls_iterations``,
    ``njmax``, ``nconmax`` and the ``mjDSBL_EULERDAMP`` bit; other options and
    disable flags are left as the spec has them.

    Args:
        spec: Uncompiled spec.
        cfg: Builder config.

    Returns:
        *spec*.
    """
    opt = spec.option
    opt.integrator = int(INTEGRATORS[cfg.integrator])
    opt.timestep = float(cfg.sim_dt)
    opt.iterations = int(cfg.iterations)
    opt.ls_iterations = int(cfg.ls_iterations)
    if cfg.disable_eulerdamp:
        opt.disableflags |= _EULERDAMP
    else:
        opt.disableflags &= ~_EULERDAMP
    spec.njmax = int(cfg.njmax)
    spec.nconmax = int(cfg.nconmax)
    return spec
