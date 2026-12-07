# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint contact loads and plantar telemetry of ``myofullbody_v2`` on mjlab.

The P2.12 sensors (:mod:`myosuite.core.fullbody_v2.sensors`) are part of the
entity spec, so mjlab's scene wraps each one as a ``BuiltinSensor`` named
``"<entity>/<sensor>"`` whose ``data`` is a ``(num_envs, dim)`` view into MuJoCo
Warp's ``sensordata``: no host copies. The functions here read those views and
apply :mod:`myosuite.biomechanics.plantar` in batch (the joint-load sensors need
no post-processing; :mod:`myosuite.biomechanics.joint_loads` converts frames). They have the mjlab observation-term signature.

Sensors are evaluated in every physics substep's ``forward``; after
``env.step`` they describe the state ``env.sim.forward()`` last saw (observation
terms see the current state; rewards and terminations see the last substep's
pre-integration state unless ``mdp.sync_forward`` runs first). The task's
``SimulationCfg`` should set ``contact_sensor_maxmatch`` to
:data:`~myosuite.core.fullbody_v2.sensors.CONTACT_SENSOR_MAXMATCH`: mjlab
overrides the model's own value (default 64).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from myosuite.biomechanics import plantar
from myosuite.core.fullbody_v2 import sensors

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def _sensor(env: ManagerBasedRlEnv, entity: str, name: str) -> torch.Tensor:
    return env.scene.sensors[f"{entity}/{name}"].data


def body_weight(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> float:
    """Weight [N] of the entity: its mass times ``|gravity|``."""
    model = env.sim.mj_model
    prefix = f"{asset_cfg.name}/"
    mass = sum(
        float(model.body_mass[b])
        for b in range(model.nbody)
        if model.body(b).name.startswith(prefix)
    )
    return mass * float(sum(g * g for g in model.opt.gravity) ** 0.5)


def joint_contact_wrench(
    env: ManagerBasedRlEnv, cut: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """``(num_envs, 6)`` contact force [N] and moment [N m] of joint *cut*.

    The load the parent applies to the child at the joint centre, in the child
    body frame (x anterior, y superior, z right), e.g. ``cut="knee_r"``.
    """
    c = next(c for c in sensors.JOINT_CUTS if c.name == cut)
    force = _sensor(env, asset_cfg.name, sensors.joint_force_sensor(c))
    torque = _sensor(env, asset_cfg.name, sensors.joint_torque_sensor(c))
    return torch.cat((force, torque), -1)


def joint_contact_force_bw(
    env: ManagerBasedRlEnv, cut: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """``(num_envs, 3)`` contact force of joint *cut* in body weights."""
    force = joint_contact_wrench(env, cut, asset_cfg)[:, :3]
    return force / body_weight(env, asset_cfg)


def plantar_regions(
    env: ManagerBasedRlEnv, side: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """``(num_envs, 7, 10)`` plantar region rows ``found, force, torque, pos``.

    Regions in :data:`~myosuite.core.fullbody_v2.sensors.PLANTAR_REGIONS` order;
    force [N] on the foot and moment [N m] about ``pos`` [m], world frame.
    """
    rows = [
        _sensor(env, asset_cfg.name, sensors.plantar_name(r.name, side))
        for r in sensors.PLANTAR_REGIONS
    ]
    return torch.stack(rows, 1)


def plantar_normal_forces(
    env: ManagerBasedRlEnv, side: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """``(num_envs, 7)`` vertical force [N] of each plantar region (world z)."""
    return plantar_regions(env, side, asset_cfg)[..., 3]


def ground_reaction(
    env: ManagerBasedRlEnv,
    side: str,
    plane_height: float = 0.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """``(num_envs, 7)`` foot GRF [N], centre of pressure [m] and free moment [N m].

    Columns ``F_x, F_y, F_z, CoP_x, CoP_y, CoP_z, T_z`` in the world frame, from
    the whole-foot sensor; the CoP and ``T_z`` are NaN while ``F_z`` is below
    :data:`~myosuite.biomechanics.plantar.MIN_VERTICAL_FORCE`.
    """
    row = _sensor(env, asset_cfg.name, sensors.plantar_name(sensors.FOOT_TOTAL, side))
    _, force, torque, pos = plantar.split_contact_data(row)
    total, moment = plantar.wrench_about_origin(
        force[:, None], torque[:, None], pos[:, None]
    )
    cop = plantar.center_of_pressure(total, moment, plane_height)
    tz = plantar.free_moment(total, moment, cop)
    return torch.cat((total, cop, tz[:, None]), -1)


__all__ = [
    "body_weight",
    "ground_reaction",
    "joint_contact_force_bw",
    "joint_contact_wrench",
    "plantar_normal_forces",
    "plantar_regions",
]
