# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Static parameter tables for ``myofullbody_v2`` passes.

- :mod:`.opensim_params`: per-muscle Hill parameters from the OpenSim source
  models, aligned to a compiled model's actuators, plus the equivalent
  parameters of MuJoCo's rigid-tendon muscles for comparison.
- :mod:`.ligament_params`: ligament strands with attachments, slack lengths,
  stiffness and per-number citations, plus geometry sanity checks.
"""

from myosuite.core.fullbody_v2.data.ligament_params import (
    LIGAMENTS,
    LigamentStrand,
    ligament_geometry_sanity,
)
from myosuite.core.fullbody_v2.data.opensim_params import (
    OPENSIM_DEFAULT_SLOW_TWITCH,
    MujocoMuscleEquivalent,
    MuscleParamArrays,
    SlowTwitchFallback,
    compare_with_mujoco,
    load_muscle_params,
    mujoco_equivalent_params,
)

__all__ = [
    "LIGAMENTS",
    "OPENSIM_DEFAULT_SLOW_TWITCH",
    "LigamentStrand",
    "MujocoMuscleEquivalent",
    "MuscleParamArrays",
    "SlowTwitchFallback",
    "compare_with_mujoco",
    "ligament_geometry_sanity",
    "load_muscle_params",
    "mujoco_equivalent_params",
]
