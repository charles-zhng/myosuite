# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""mjlab twin of the directional walking task; importing registers it."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from myosuite.envs.myo.backends.mjlab.tasks.registration import register_cpu_twins
from myosuite.envs.myo.backends.mjlab.tasks.rl import myo_ppo_runner_cfg
from myosuite.envs.myo.tasks.mimic.directional import DIRECTIONAL_V2_ENV_ID

from .env_cfg import make_directional_env_cfg


def directional_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """The tracking task's generic PPO defaults, on the ``policy`` and ``command`` groups.

    Not tuned for this task.
    """
    cfg = myo_ppo_runner_cfg(
        "myo_fullbody_directional_v2",
        hidden_dims=(1024, 512, 256),
        critic_hidden_dims=(1024, 512, 256),
        gamma=0.99,
    )
    groups = ("policy", "command")
    cfg.obs_groups = {"actor": groups, "critic": groups}
    return cfg


register_cpu_twins(
    (DIRECTIONAL_V2_ENV_ID,), make_directional_env_cfg, directional_ppo_runner_cfg
)
