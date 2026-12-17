# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured optimal fibre lengths of subscapularis and supraspinatus (opt-in).

The arm muscles take MoBL-ARMS's optimal fibre lengths (Holzbaur et al. 2005, from
cadaver dissections; Saul et al. 2014 Table 3): subscapularis 87 mm and supraspinatus
68 mm. Two independent measurements give shorter fibres for both:

* Vila-Dieguez et al. 2026 (Ann Anat 269:153367, Table 1; 12 donors, 50 +/- 6 yr,
  fibre bundles normalised to a 2.7 um sarcomere): subscapularis 63.6 +/- 3.7 mm,
  supraspinatus 56.5 +/- 2.8 mm (mean +/- SE);
* Zhang et al. 2024 (J Anat 245:258, Table 2; 20 young adults in vivo, diffusion
  tensor MRI, arm at the side, not normalised): 61.8 +/- 8.7 and 59.8 +/- 7.2 mm
  (mean +/- SD).

With ``fix_shoulder_fibre_lengths`` both muscles (both sides) get the normalised
cadaver value (:data:`OPTIMAL_FIBRE_LENGTH_M`), the quantity a Hill muscle's ``L0``
is, measured at the 2.7 um optimum the leg's Ward 2009 lengths also use. The tendon
slack length absorbs the change: ``LT`` is re-solved so that the normalised fibre
length at the neutral pose (arms hanging, couplings projected) is kept, so the
musculotendon length at which the fibre has a given length is unchanged there and
the path, its length range and peak force are untouched. With a shorter fibre the
same path excursion spans a wider part of the force-length curve
(``L0_old / L0_new``: 1.37 and 1.21). Peak force is left to the strength
calibration: ``ref_male_pcsa`` divides the measured volume by the new ``L0``.

Teres major (107 mm, Vila-Dieguez only) and the other shoulder muscles are not
changed: one measurement each, or measurements that disagree
(:mod:`~myosuite.biomechanics.upper_limb_refs`, ``SHOULDER_FIBRE_REFS``).

Runs before scaling, after the muscle-parameter and clavicle passes.
"""

from __future__ import annotations

from collections.abc import Mapping

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

OPTIMAL_FIBRE_LENGTH_M: Mapping[str, float] = {
    "SUBSC": 0.06364,
    "SUPSP": 0.05646,
}
"""Optimal fibre length [m] per muscle (no side suffix): Vila-Dieguez et al. 2026
Table 1, normalised to 2.7 um sarcomeres; gating with Zhang et al. 2024 in vivo."""

SIDES: tuple[str, ...] = ("", "_l")
"""Actuator name suffixes (the right arm carries none)."""

_GAIN_MUSCLE = int(mujoco.mjtGain.mjGAIN_MUSCLE)


def neutral_fibre_lengths(model: mujoco.MjModel, names: list[str]) -> np.ndarray:
    """Normalised fibre length ``(L - LT) / L0`` of native muscles at the neutral pose."""
    from myosuite.biomechanics.fullbody_parity import KinematicProbe  # noqa: PLC0415

    probe = KinematicProbe(model)
    probe.set(probe.default_qpos())
    out = []
    for n in names:
        a = model.actuator(n).id
        lr, rng = model.actuator_lengthrange[a], model.actuator_gainprm[a, :2]
        l0 = (lr[1] - lr[0]) / (rng[1] - rng[0])
        lt = lr[0] - rng[0] * l0
        out.append((probe.data.actuator_length[a] - lt) / l0)
    return np.array(out)


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Set :data:`OPTIMAL_FIBRE_LENGTH_M`, re-solving tendon slack at the neutral pose.

    Idempotent: a muscle already at its target ``L0`` keeps its ``LT``.

    Args:
        spec: Uncompiled spec with native arm muscles, before scaling.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.

    Raises:
        ValueError: If a target muscle is missing or not a native muscle, or its two
            sides have different length ranges.
    """
    del cfg
    names = [f"{m}{s}" for m in OPTIMAL_FIBRE_LENGTH_M for s in SIDES]
    model = spec.copy().compile()
    for n in names:
        a = model.actuator(n).id
        if int(model.actuator_gaintype[a]) != _GAIN_MUSCLE:
            raise ValueError(f"{n} is not a native muscle")
    right = list(OPTIMAL_FIBRE_LENGTH_M)
    nfl = neutral_fibre_lengths(model, right)
    for m, x in zip(right, nfl, strict=True):
        # solved on the right side and written to both, so the mirror is exact
        a = model.actuator(m).id
        lr, rng = model.actuator_lengthrange[a], model.actuator_gainprm[a, :2]
        old = (lr[1] - lr[0]) / (rng[1] - rng[0])
        neutral = lr[0] - rng[0] * old + x * old
        l0 = OPTIMAL_FIBRE_LENGTH_M[m]
        lt = neutral - x * l0
        lo, hi = (float(v) for v in lr)
        lr_l = model.actuator(m + "_l").lengthrange
        if not np.allclose(lr_l, lr, rtol=0.0, atol=1e-9):
            raise ValueError(f"{m}: left length range {lr_l} differs from right {lr}")
        prm = [(lo - lt) / l0, (hi - lt) / l0]
        for side in SIDES:
            act = spec.actuator(m + side)
            act.gainprm[:2] = prm
            act.biasprm[:2] = prm
            act.lengthrange = [lo, hi]
    return spec


__all__ = ["OPTIMAL_FIBRE_LENGTH_M", "SIDES", "apply", "neutral_fibre_lengths"]
