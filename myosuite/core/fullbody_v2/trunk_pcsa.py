# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Trunk cross-sections from in-vivo MRI of young men (``fix_trunk_pcsa``, opt-in).

The measured-PCSA strength (:mod:`~myosuite.core.fullbody_v2.muscle_pcsa`) gives the
trunk groups the mean of cadaver and CT cross-sections
(:data:`~myosuite.biomechanics.trunk_neck_refs.PCSA_CM2`, donors up to 84 years). This
pass multiplies the peak force of every muscle of a gating group
(:func:`~myosuite.biomechanics.trunk_pcsa_refs.gating_groups`: the rectus abdominis)
by the in-vivo cross-section over that cadaver one (:func:`pcsa_ratios`), so on the
``ref_male_pcsa`` calibration the group's force is the trunk specific tension times
its in-vivo cross-section. It runs after strength calibration and subject scaling
(both are kept: the ratio multiplies them); optimal fibre and tendon lengths are
unchanged. The trunk specific tension of ``ref_male_pcsa`` was fitted with the
cadaver cross-sections and is not refitted here.
"""

from __future__ import annotations

import re

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.muscle_strength import scale_muscle_strength_spec
from myosuite.physics import elastic_muscle as em

_SIDE = re.compile(r"_(r|l)$")


def pcsa_ratios() -> dict[str, float]:
    """In-vivo over cadaver cross-section of each gating trunk group."""
    from myosuite.biomechanics import trunk_pcsa_refs as tp  # noqa: PLC0415
    from myosuite.core.fullbody_v2.muscle_pcsa import muscle_groups  # noqa: PLC0415

    cadaver = {
        g.name: float(g.pcsa_cm2)
        for g in muscle_groups()
        if g.region == "trunk" and g.pcsa_cm2 is not None
    }
    return {g: tp.invivo_pcsa_cm2(g) / cadaver[g] for g in tp.gating_groups()}


def factors(names: list[str]) -> np.ndarray:
    """``(len(names),)`` peak-force factors: :func:`pcsa_ratios` on the muscles of the
    gating groups (matched as :data:`~myosuite.core.fullbody_v2.muscle_pcsa.TRUNK_PATTERNS`
    after the side suffix), 1 elsewhere."""
    from myosuite.core.fullbody_v2.muscle_pcsa import TRUNK_PATTERNS  # noqa: PLC0415

    out = np.ones(len(names))
    for group, ratio in pcsa_ratios().items():
        rx = re.compile(TRUNK_PATTERNS[group])
        for i, n in enumerate(names):
            if rx.search(_SIDE.sub("", n)):
                out[i] = ratio
    return out


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Scale the peak forces of the gating trunk groups to their in-vivo size (both sides).

    Args:
        spec: Uncompiled spec after scaling and the muscle-model passes.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.
    """
    del cfg
    model = em.compile_spec(spec.copy())
    muscle = model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
    elastic = em.elastic_actuator_mask(model)
    k = factors([model.actuator(a).name for a in range(model.nu)])
    k[~(muscle | elastic)] = 1.0
    for i in np.flatnonzero(elastic & (k != 1.0)):
        spec.actuators[int(i)].gainprm[0] *= float(k[i])
    k[elastic] = 1.0
    if np.any(k != 1.0):
        scale_muscle_strength_spec(spec, k)
    return spec
