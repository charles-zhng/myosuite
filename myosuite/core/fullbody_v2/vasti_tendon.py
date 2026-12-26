# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Tendon stretch of the vasti from ultrasound (``fix_vasti_tendon_strain``, opt-in).

Rajagopal 2016 gives every leg tendon a strain of 0.049 at peak isometric force. The vastus
lateralis tendon then stretches 7.6 mm from rest to full activation. Ultrasound of the tendon
and aponeurosis, corrected for the knee's rotation, measures 23.7 mm (Kubo et al. 2013,
Springerplus 2:343, 100 men), 27 mm (Stafilidis et al. 2005, Eur J Appl Physiol 94:317, 12
sprinters; abstract) and 19.6 mm (Sasajima et al. 2026, Physiol Rep 14:e70859, 15 untrained
men).

:data:`TENDON_STRAIN` gives their mean weighted by sample size, 23.5 mm from rest, at Kubo's
posture as reached in the effort (:mod:`~myosuite.biomechanics.dynamometer_posture`); 19.6 and
27.0 mm would need 0.111 and 0.151. It was set from the elongations alone. It exceeds the
measured tissue strain (0.08, Stafilidis) because the model's 221 mm slack length stands for
about 340 mm of tendon and aponeurosis.

Only the vastus lateralis was measured. The other two vasti take the same strain (they share the
quadriceps and patellar tendons); the rectus femoris, with its own long proximal tendon, keeps
its value. Slack lengths, paths, fibres and peak forces are unchanged.
"""

from __future__ import annotations

import mujoco

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.physics import elastic_muscle as em

MUSCLES = ("vasmed", "vaslat", "vasint")
"""Muscles (no side suffix) that take the strain."""

SIDES = ("r", "l")

TENDON_STRAIN = 0.132
"""Tendon strain at one peak isometric force (Rajagopal 2016: 0.049)."""

_STRAIN_SLOT = em.GAINPRM_LAYOUT.index("tendon_strain")


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Set the tendon strain of :data:`MUSCLES` on both sides. Idempotent.

    A muscle named in ``cfg.elastic_tendon_strain`` keeps that value.

    Args:
        spec: Uncompiled spec after the elastic-muscle pass.
        cfg: Builder config.

    Returns:
        *spec*.

    Raises:
        ValueError: If one of the muscles is not elastic.
    """
    named = {muscle for muscle, _ in cfg.elastic_tendon_strain}
    for name in (f"{m}_{s}" for m in MUSCLES if m not in named for s in SIDES):
        act = spec.actuator(name)
        if not em.is_elastic_spec_actuator(act):
            raise ValueError(f"fix_vasti_tendon_strain: {name} is not elastic")
        act.gainprm[_STRAIN_SLOT] = TENDON_STRAIN
    return spec


__all__ = ["MUSCLES", "SIDES", "TENDON_STRAIN", "apply"]
