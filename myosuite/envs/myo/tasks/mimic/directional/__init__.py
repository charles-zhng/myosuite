# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Directional walking without a reference clip (``myoFullBodyDirectionalV2-v0``).

The body walks at a commanded planar velocity (heading and speed). It runs on the
bodies of the tracking task (:mod:`..tracking.models`; the ``myofullbody_v2`` family by
default, ``EnvConfig.model`` or ``task_kwargs={"body": FullbodyV2SpecConfig(...)}``
picks one), with its body-state observations and effort penalties, and reuses the
locomotion terms of the leg directional tasks (``base_reward.heading_reward``,
``base_obs.heading_cmd_obs``). Build it with ``make_env(DIRECTIONAL_V2_ENV_ID)`` on the
CPU or ``backend="mjlab"``.
"""

DIRECTIONAL_V2_ENV_ID = "myoFullBodyDirectionalV2-v0"
"""Id of the task (rename here only)."""
