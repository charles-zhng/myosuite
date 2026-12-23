# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Fore-aft position of the trunk slices' centres of mass (``fix_trunk_com``).

Without it the thoracic slices keep the fore-aft line of myo_sim's one-piece torso and the lumbar
ones Christophy et al. 2012's positions, so a slice's centre of mass does not follow
the vertebra it belongs to. This pass moves the centre of mass of every T1-L5 body
along the standing (``qpos0``) anterior direction to the measured distance in front of
its vertebral body centre: the mean of Pearsall et al. 1996 (CT, 4 adults) and Fasser
et al. 2021 (biplanar radiographs, 145 adults)
(:mod:`~myosuite.biomechanics.trunk_com_refs`). Masses, inertias about the centre of
mass and the height of each centre of mass are kept; head and arms do not move.
"""

from __future__ import annotations

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.trunk_mass import LEVELS


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Move the T1-L5 centres of mass to their measured fore-aft position (in place).

    Idempotent.

    Args:
        spec: Uncompiled full-body spec with the thoracic vertebral bodies.
        cfg: Builder config (unused; the pass has no parameters).

    Returns:
        *spec*.
    """
    from myosuite.biomechanics import trunk_com_refs as refs  # noqa: PLC0415

    del cfg
    model = spec.copy().compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    forward = refs.anterior_axis(model, data)
    target = np.array([refs.slice_com_mm(v) for v in refs.VERTEBRAE])
    shifts = 1e-3 * (target - refs.slice_com_offsets_mm(model))
    for name, shift in zip(LEVELS, shifts, strict=True):
        i = model.body(name).id
        local = data.xmat[i].reshape(3, 3).T @ (shift * forward)
        body = spec.body(name)
        body.explicitinertial = True
        body.mass = float(model.body_mass[i])
        body.ipos = [float(x) for x in model.body_ipos[i] + local]
        body.iquat = [float(x) for x in model.body_iquat[i]]
        body.inertia = [float(x) for x in model.body_inertia[i]]
        body.fullinertia = [np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]
    return spec
