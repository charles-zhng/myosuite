# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Heel-pad compliance of the calcaneal sole capsules (``enable_heel_pad``).

With :data:`~myosuite.core.fullbody_v2.contacts.CONTACT_SOLIMP` alone the heel
compresses 2.5 mm under one body weight (BW) and its calcaneus sits
11.2 mm above the floor when the first force appears. The human heel pad measured
barefoot in vivo is 16.9 +- 2.3 mm thick unloaded and 11.5, 9.1 and 8.2 mm thick
with 8.4 %, 50 % and 80 % of the body weight on the foot (Matsumoto et al. 2025,
J Phys Ther Sci 37:145, Table 2, ultrasound, 40 adults; unloaded 18.70 +- 2.46 mm
on radiographs of 400 adults, Prichasuk 1994, Clin Orthop 300:197), and deforms
10.3 mm at the walking peak (Wearing et al. 2014, Med Sci Sports Exerc 46:1588,
16 adults) or 0.70 of a 15.4 mm pad, 10.8 mm (Teng et al. 2022, BMC
Musculoskelet Disord 23:254, Table 1, 10 adults).

This pass gives ``foot_col1_{r,l}`` and ``foot_col3_{r,l}`` :data:`SOLIMP` and
:data:`MARGIN`; ``solref``, geometry and every other geom are unchanged, so the
kinematic fingerprint and the clips are those of the body without it. The two
``solimp`` parameters (``d0``, ``width``) are fitted to Matsumoto's three loaded
points on the body with a rigid foot, the heel taking 60 % of the foot load (Cavanagh et
al. 1987, Foot Ankle 7:262); residuals -0.01, +0.03, -0.02 mm. Held out, the
model compresses 10.5 mm at 1.1 BW. The margin puts the calcaneus 16.9 mm above
the floor at the first force: Matsumoto's unloaded thickness minus the 10.16 mm
from the lowest posterior calcaneus vertex to the capsules' lower surface.

Without ``enable_midfoot`` the two capsules run from the heel to the plantar plate
behind the metatarsal heads, and their front ends carry the same law: the first
metatarsal head is then 20.3 mm instead of 14.6 mm above the floor at the first
force (15.2 mm of unloaded tissue under the second head; Cavanagh 1999, J Biomech
32:623, 5 adults). With one body weight on the flat foot the bone heights are
those of the body without the pad within 0.2 mm. On the midfoot body the calcaneal
capsules end at the Chopart joint, so only the heel changes.
"""

from __future__ import annotations

import mujoco

from myosuite.core.fullbody_v2 import contacts
from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

SOLIMP: tuple[float, float, float, float, float] = (0.1020, 0.95, 0.02503, 0.5, 2.0)
"""``(d0, dmax, width, midpoint, power)``; ``dmax``, midpoint and power of
:data:`~myosuite.core.fullbody_v2.contacts.CONTACT_SOLIMP`."""

MARGIN = 0.0067
"""Contact margin [m] of the heel capsules."""


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Set :data:`SOLIMP` and :data:`MARGIN` on the calcaneal sole capsules in place.

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config (unused).

    Returns:
        *spec*.

    Raises:
        ValueError: If a sole capsule is missing.
    """
    del cfg
    for name in contacts.side_names(contacts.SOLE_CAPSULES):
        geom = spec.geom(name)
        if geom is None:
            raise ValueError(f"heel_pad: geom {name!r} not found")
        geom.solimp = list(SOLIMP)
        geom.margin = MARGIN
    return spec
