# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Trunk mass per vertebral level, without the duplicated pelvis (opt-in).

myo_sim's ``myofullbody`` joins the ``myolegs`` pelvis (10.96 kg, centre of mass
behind the hip line) to the ``myotorso`` chain, whose ``sacrum`` carries the pelvis
mass of Christophy et al.'s torso-only model (7.486 kg at the frame origin; its own
``pelvis`` body is massless). The full body therefore holds the pelvis twice: after
:mod:`~myosuite.core.fullbody_v2.leg_inertia` the pelvis and sacrum carry 15.66 kg,
18.6 % of body mass, the sacrum's 6.36 kg at the midpoint of the anterior superior
iliac spines, 11 cm in front of the sacrum. Measured, the trunk below L5 is 10.7 %
(Pearsall et al. 1996, CT, 4 adults) or 11.17 % (de Leva 1996, males); the
``myolegs`` pelvis alone is 11.04 %. The T1-L5 levels hold 25.5 % (Pearsall 30.9 %)
and the body above L5-S1 41.7 % (de Leva 49.1 %).

With ``fix_trunk_mass`` the sacrum's mass goes to the seventeen T1-L5 bodies, which
together are then given the measured level-by-level profile: Keenan et al. 2014
(CT, 20 adolescents, Table 2) torso segment volumes at one density, whose T1 and L5
fractions (1.1 % and 2.6 % of body mass) agree with Pearsall et al. 1996. Each level
keeps its centre of mass and radii of gyration (its inertia scales with its mass), so
the whole trunk mass and the total body mass are unchanged and no joint, geometry or
muscle moves. The pass needs the thoracic vertebral bodies of
:mod:`~myosuite.core.fullbody_v2.thoracic_spine`.

Keenan SD, Izatt MT, Askin GN, Labrom RD, Pettet GJ, Pearcy MJ, Adam CJ (2014)
Segmental torso masses in adolescent idiopathic scoliosis. Clin Biomech
29(7):773-779, doi:10.1016/j.clinbiomech.2014.06.002.
Pearsall DJ, Reid JG, Livingston LA (1996) Segmental inertial parameters of the
human trunk as determined from computed tomography. Ann Biomed Eng 24(2):198-210.
"""

from __future__ import annotations

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

SACRUM = "sacrum"
"""Body that holds the duplicated pelvis mass."""

LEVELS: tuple[str, ...] = (
    "torso",
    *(f"thoracic{k}" for k in range(2, 13)),
    *(f"lumbar{k}" for k in range(1, 6)),
)
"""Bodies of vertebral levels T1 ... T12, L1 ... L5 (``torso`` is T1)."""

KEENAN_2014_VOLUME: tuple[float, ...] = (
    6.2, 6.5, 6.5, 6.1, 6.3, 6.6, 7.0, 7.5, 7.7, 8.5, 9.9, 11.0,
    12.0, 12.0, 12.0, 13.0, 14.0,
)  # fmt: skip
"""Mean torso segment volume [1e5 mm^3] of T1 ... L5 (Keenan et al. 2014, Table 2)."""


def level_shares() -> np.ndarray:
    """Each level's share of the T1-L5 mass, in :data:`LEVELS` order."""
    v = np.asarray(KEENAN_2014_VOLUME)
    return v / v.sum()


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Move the sacrum's mass to the vertebral levels and give them the measured profile.

    Idempotent: a second application finds the sacrum empty and the levels at their
    targets.

    Args:
        spec: Uncompiled full-body spec with the thoracic vertebral bodies.
        cfg: Builder config (unused; the pass has no parameters).

    Returns:
        *spec*.

    Raises:
        ValueError: If the sacrum or a level body is missing.
    """
    del cfg
    missing = [n for n in (SACRUM, *LEVELS) if spec.body(n) is None]
    if missing:
        raise ValueError(f"trunk_mass needs bodies {missing}; enable_thoracic_spine?")
    model = spec.copy().compile()
    total = sum(float(model.body(n).mass[0]) for n in (SACRUM, *LEVELS))
    for name, share in zip(LEVELS, level_shares(), strict=True):
        i = model.body(name).id
        k = share * total / float(model.body_mass[i])
        body = spec.body(name)
        body.explicitinertial = True
        body.mass = float(model.body_mass[i] * k)
        body.ipos = [float(x) for x in model.body_ipos[i]]
        body.iquat = [float(x) for x in model.body_iquat[i]]
        body.inertia = [float(x * k) for x in model.body_inertia[i]]
        body.fullinertia = [np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]
    sacrum = spec.body(SACRUM)
    sacrum.explicitinertial = True
    sacrum.mass = 0.0
    sacrum.ipos = [0.0, 0.0, 0.0]
    sacrum.iquat = [1.0, 0.0, 0.0, 0.0]
    sacrum.inertia = [0.0, 0.0, 0.0]
    sacrum.fullinertia = [np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]
    return spec
