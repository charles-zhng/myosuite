# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint angles a seated dynamometer test really reaches, from its nominal angles.

Strength norms are reported at the angle set before the effort (dynamometer arm or
goniometer at rest) and at a trunk-thigh angle. Neither is the bone-to-bone angle of a
model joint during the effort:

* The knee extends under a maximal isometric knee extension, as the seat, pad and soft
  tissue give way: 13.6 +- 5.9 deg (Stafilidis et al. 2005, Eur J Appl Physiol 94:317,
  12 sprinters, motion capture; abstract), 10-15 deg (Arampatzis et al. 2004, Clin
  Biomech 19:277, 27 adults, motion capture; range as cited by Tsaopoulos), 19.8 and
  17.6 deg at 90 and 20 deg (Tsaopoulos et al. 2011, J Appl Physiol 111:68, Table 1, 6
  men, X-ray video; 93.4 -> 73.6 and 25.8 -> 8.2 deg).
* The pelvis tilts backwards from standing to sitting, so the hip flexes less than the
  trunk-thigh angle: pelvic tilt +16.6 deg (Zhao et al. 2022, Front Surg 9:977505,
  Table 2, 145 volunteers of 23 years, 11.8 -> 28.4 deg) and +18.3 deg (Endo et al.
  2012, J Orthop Sci 17:682, 50 adults; abstract), radiographs. No study read here
  measured the pelvis strapped into a dynamometer seat.

For studies that state only the nominal angles. The strength checks keep a norm's nominal
angles; the knee extension limits come from studies that measured the angle in the effort and
need no correction.
"""

from __future__ import annotations

KNEE_EXTENSION_ROTATION_DEG = 13.6
"""Knee extension from rest to a maximal isometric effort [deg]: Stafilidis' mean, also
the mean of the three samples weighted by size (Arampatzis at the middle of its range)."""

SEATED_PELVIC_TILT_DEG = 17.0
"""Backward pelvic tilt from standing to sitting [deg], mean weighted by sample size."""


def knee_angle_in_effort(nominal_deg: float) -> float:
    """Knee flexion [deg] during a maximal isometric extension set up at *nominal_deg*."""
    return max(nominal_deg - KNEE_EXTENSION_ROTATION_DEG, 0.0)


def seated_hip_flexion(trunk_thigh_deg: float) -> float:
    """Hip flexion [deg] relative to the standing pelvis of a person seated at a
    trunk-thigh flexion of *trunk_thigh_deg* (0 = straight)."""
    return trunk_thigh_deg - SEATED_PELVIC_TILT_DEG


__all__ = [
    "KNEE_EXTENSION_ROTATION_DEG",
    "SEATED_PELVIC_TILT_DEG",
    "knee_angle_in_effort",
    "seated_hip_flexion",
]
