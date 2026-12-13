# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Long toe flexors sized by their measured cross-section (``fix_toe_flexor_strength``, opt-in).

The strength variants scale ``fhl`` and ``fdl`` with the ankle-plantarflexor
group, whose fit is set by the triceps surae (the two toe flexors give about 2 %
of the plantarflexion moment), and the calf variant then refits the triceps
alone. On ``ref_male_calf_elastic`` that leaves them at 77 % (``fhl``) and
68 % (``fdl``) of their measured size relative to the triceps.

This pass sets each one's peak force to the triceps surae's summed peak force
(soleus and both gastrocnemii of the same side, as built) times
:data:`PCSA_RATIO_TO_TRICEPS`, the mean of an MRI and a cadaver measurement of
its physiological cross-section over the triceps', so it gets the specific
tension the triceps has. It runs after every other pass, on native or elastic
muscles (passive force scales with active force in both). Optimal fibre and
tendon lengths are unchanged. Toe-flexion strength itself is not a target.
"""

from __future__ import annotations

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.muscle_strength import scale_muscle_strength_spec
from myosuite.physics import elastic_muscle as em

SIDES = ("r", "l")

TRICEPS = ("soleus", "gasmed", "gaslat")

PCSA_CM2: dict[str, tuple[float, float]] = {
    "soleus": (124.1, 58.8),
    "gasmed": (50.1, 21.4),
    "gaslat": (23.0, 9.9),
    "fhl": (16.9, 7.2),
    "fdl": (7.5, 4.5),
}
"""Physiological cross-section [cm^2], ``(MRI, cadaver)``: MRI volume over
fibre length in 24 young adults (Handsfield et al. 2014, J Biomech 47:631,
Table S1) and the cadaver values that table compares them with."""

PCSA_RATIO_TO_TRICEPS: dict[str, float] = {
    m: float(
        np.mean(
            [PCSA_CM2[m][k] / sum(PCSA_CM2[t][k] for t in TRICEPS) for k in range(2)]
        )
    )
    for m in ("fhl", "fdl")
}
"""Cross-section of each long toe flexor over the triceps surae's, mean of the
MRI (fhl 0.086, fdl 0.038) and cadaver (0.080, 0.050) ratios."""


def peak_forces(model: mujoco.MjModel) -> np.ndarray:
    """Peak isometric force [N] of every actuator of a compiled model (0 for non-muscles).

    Elastic muscles: ``gainprm[0]``; native muscles: ``gainprm[2]``.

    Raises:
        ValueError: If a native muscle has no explicit peak force.
    """
    elastic = em.elastic_actuator_mask(model)
    native = (model.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE) & ~elastic
    force = np.zeros(model.nu)
    force[elastic] = model.actuator_gainprm[elastic, 0]
    force[native] = model.actuator_gainprm[native, 2]
    if np.any(force[native] <= 0):
        raise ValueError("native muscles need an explicit peak force")
    return force


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Set ``fhl`` and ``fdl`` peak forces from the triceps surae's (both sides).

    Runs last among the passes, on native or elastic muscles. Idempotent: the
    targets depend only on the triceps.

    Args:
        spec: Uncompiled spec after scaling and the muscle-model passes.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.
    """
    del cfg
    model = em.compile_spec(spec.copy())
    force = peak_forces(model)
    elastic = em.elastic_actuator_mask(model)
    factors = np.ones(model.nu)
    for side in SIDES:
        triceps = sum(force[model.actuator(f"{t}_{side}").id] for t in TRICEPS)
        for muscle, ratio in PCSA_RATIO_TO_TRICEPS.items():
            i = model.actuator(f"{muscle}_{side}").id
            if elastic[i]:
                spec.actuators[int(i)].gainprm[0] = float(ratio * triceps)
            else:
                factors[i] = ratio * triceps / force[i]
    if np.any(factors != 1.0):
        scale_muscle_strength_spec(spec, factors)
    return spec
