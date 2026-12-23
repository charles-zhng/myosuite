# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Passive stretch curve of the hip extensors from the measured hip moment (``fix_hip_extensor_passive``).

Without it the elastic leg muscles all carry OpenSim's default passive fibre curve, which reaches the peak isometric
force at a strain of 0.7. In flexion with the knee straight that makes the hamstrings and gluteus
maximus several times too stiff: 54 N m of passive hip extension moment at hip 60, knee 15 deg
against 9.1 (Silder et al. 2007, 20 adults, scaled) and 8.8 N m (Riener & Edrich 1999, 10 adults).

This pass gives the hamstrings and gluteus maximus one wider curve: strain :data:`PASSIVE_STRAIN` at
peak isometric force, the onset (the optimal fibre length) kept. One value for all of them, because
bent-knee moments alone do not bound a separate gluteus maximus value. It is the least-squares fit to
Silder's hip moment at hip 45-80 deg (knee 15 and 60 deg) and 60-80 deg (knee 90 and 110 deg).

Direct support: in the only whole human muscle measured in vivo (gracilis, 11 patients, Persad et al.
2021, J Exp Biol 224:jeb242722) the passive stress was 27.8 (SE 5.5) kPa at 3.63 um sarcomeres (strain
0.34 from optimal length); at the leg's specific tension the default curve gives 51 kPa, and curves
of strain 0.79 to 1.98 lie within 2 SE.

Active curves, paths, fibre and tendon lengths, peak forces and all other muscles are unchanged.
"""

from __future__ import annotations

import mujoco

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.physics import elastic_muscle as em

MUSCLES = ("semimem", "semiten", "bflh", "glmax1", "glmax2", "glmax3")
"""Muscles (no side suffix) that take the fitted curve."""

SIDES = ("r", "l")

PASSIVE_STRAIN = 1.40
"""Passive fibre strain at one peak isometric force (Rajagopal 2016 / OpenSim default: 0.7)."""

_STRAIN_SLOT = em.GAINPRM_LAYOUT.index("passive_fiber_strain")


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Set the passive strain of :data:`MUSCLES` on both sides. Idempotent.

    Args:
        spec: Uncompiled spec after the elastic-muscle pass.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.

    Raises:
        ValueError: If one of the muscles is not elastic.
    """
    del cfg
    for name in (f"{m}_{s}" for m in MUSCLES for s in SIDES):
        act = spec.actuator(name)
        if not em.is_elastic_spec_actuator(act):
            raise ValueError(f"fix_hip_extensor_passive: {name} is not elastic")
        act.gainprm[_STRAIN_SLOT] = PASSIVE_STRAIN
    return spec


__all__ = ["MUSCLES", "PASSIVE_STRAIN", "SIDES", "apply"]
