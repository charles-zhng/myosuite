# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Wrist deviation range with the sign of its coordinate (opt-in, ``fix_wrist_range``).

myo_sim's ``deviation`` coordinate is radial-positive: ECU and FCU shorten as it
falls, ECRL and ECRB as it rises, and a positive angle turns the third metacarpal
toward the radius (``upper_limb_refs.hand_radial_angle_deg``), on both arms. Its range
``[-10, 25]`` deg is MoBL-ARMS's, whose coordinate is ulnar-positive ("-10 deg
(radial) and 25 deg (ulnar)", Holzbaur et al. 2005, and its Fig. 6; MoBL-ARMS's
deviation axis has a component of -0.78 along the radius frame's z axis, myo_sim's is
+z): the axis was flipped and the range was not, so the wrist reaches only 10 deg
ulnar.

This pass sets both wrists to :data:`DEVIATION_RANGE_DEG`. Each limit lies within
2 SD of both goniometric norms of ``upper_limb_refs.WRIST_ROM_NORMS`` (Boone & Azen
1979, 109 men; Kim et al. 2014, 52 adults), which agree; 40 deg ulnar is also the
end of Peleg et al. 2025's test span (40 adults) and the most ulnar deviation daily
tasks need (Ryu et al. 1991), and 25 deg radial lies within Delp et al. 1996's
full-radial span (20-40 deg, mean 29).

Wrist flexion and extension go from myo_sim's +/- 45 deg to :data:`FLEXION_RANGE_DEG`,
75 deg of flexion and 73 deg of extension, the means of the same two norms (both
limits within 2 SD of each). Beyond about 55 deg the myo_sim paths of FCR, FCU and PL
cross the flexion axis (FCR moment arm 4.6 mm at 55 deg, -7.9 mm at 70 deg) and
ECRL's does beyond about 65 deg of extension, so this option also turns on the
retinacular pulleys of :mod:`~myosuite.core.fullbody_v2.wrist_wraps`, which run
first.

Muscles whose paths now sweep beyond their ``lengthrange`` get it widened with their
optimal fibre and tendon lengths kept (MuJoCo derives both from ``lengthrange`` and
``gainprm[0:2]``), so muscle forces at any pose are unchanged. Upstream, the range
belongs in myo_sim's ``myoarm_r_chain.xml`` (``deviation_r``) and its mirrored left arm.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.muscle_params import (
    MIN_PAD,
    RANGE_MARGIN,
    path_length_ranges,
)

DEVIATION_RANGE_DEG = (-40.0, 25.0)
"""Wrist deviation range [deg]: ulnar (negative) to radial (positive)."""

FLEXION_RANGE_DEG = (-73.0, 75.0)
"""Wrist flexion range [deg]: extension (negative) to flexion (positive)."""

JOINTS = ("deviation_r", "deviation_l")
FLEXION_JOINTS = ("flexion_r", "flexion_l")
_PROBE = 0.3
"""Wrist perturbation [rad] that selects the muscles whose length it changes."""


def _wrist_muscles(model: mujoco.MjModel) -> list[int]:
    """Muscle actuators whose length changes with wrist deviation or flexion."""
    data = mujoco.MjData(model)
    muscles = [
        a
        for a in range(model.nu)
        if model.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_MUSCLE
    ]

    def lengths(q: np.ndarray) -> np.ndarray:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_tendon(model, data)
        mujoco.mj_transmission(model, data)
        return data.actuator_length[muscles].copy()

    base = lengths(model.qpos0)
    moved = np.zeros(len(muscles), dtype=bool)
    for name in (*JOINTS, *FLEXION_JOINTS):
        for s in (-1, 1):
            q = model.qpos0.copy()
            q[model.jnt_qposadr[model.joint(name).id]] += s * _PROBE
            moved |= np.abs(lengths(q) - base) > 1e-6
    return [a for a, m in zip(muscles, moved, strict=True) if m]


def mirrored_path_length_ranges(
    model: mujoco.MjModel, acts: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`~myosuite.core.fullbody_v2.muscle_params.path_length_ranges` over both arms.

    The random poses set each arm's joints independently, so a muscle and its mirror
    reach different extremes. A path's length at a pose equals its mirror's at the
    mirrored pose, so each of a mirrored pair in *acts* gets the extremes over both
    sides' poses.

    Args:
        model: Compiled model.
        acts: Actuator ids.

    Returns:
        ``(lo, hi)``, each ``(len(acts),)`` [m].
    """
    from myosuite.biomechanics.fullbody_parity import symmetry_maps  # noqa: PLC0415

    lo, hi = path_length_ranges(model, acts)
    index = {a: k for k, a in enumerate(acts)}
    maps, _ = symmetry_maps(model)
    for right, left in maps.actuators.pairs:
        r, le = index.get(model.actuator(right).id), index.get(model.actuator(left).id)
        if r is not None and le is not None:
            lo[[r, le]] = min(lo[r], lo[le])
            hi[[r, le]] = max(hi[r], hi[le])
    return lo, hi


def widen_length_ranges(
    spec: mujoco.MjSpec,
    before: mujoco.MjModel,
    after: mujoco.MjModel,
    acts: list[int],
) -> mujoco.MjSpec:
    """Widen the length ranges of *acts* to bracket their paths in *after*.

    The paths are swept by :func:`mirrored_path_length_ranges`, so a muscle and its
    mirror in *acts* get the same range. Optimal fibre and tendon lengths are kept from *before* (MuJoCo derives both
    from ``lengthrange`` and ``gainprm[0:2]``), so muscle forces at any pose of the
    same path are unchanged.

    Args:
        spec: Uncompiled spec of *after*, edited in place.
        before: Compiled model whose muscle parameters are kept.
        after: Compiled *spec* (the new paths and ranges).
        acts: Actuator ids (the same in both models).

    Returns:
        *spec*.
    """
    lo, hi = mirrored_path_length_ranges(after, acts)
    for a, lo_a, hi_a in zip(acts, lo, hi, strict=True):
        # written even when unchanged, so a compiler-computed range is not redone
        lr0, lr1 = (float(x) for x in before.actuator_lengthrange[a])
        pad = max(RANGE_MARGIN * (hi_a - lo_a), MIN_PAD)
        new0 = lo_a - pad if lo_a < lr0 else lr0
        new1 = hi_a + pad if hi_a > lr1 else lr1
        act = spec.actuator(before.actuator(a).name)
        act.lengthrange = [float(new0), float(new1)]
        prms = [(act.gainprm, before.actuator_gainprm[a])]
        if act.biastype == mujoco.mjtBias.mjBIAS_MUSCLE:
            prms.append((act.biasprm, before.actuator_biasprm[a]))
        for prm, old in prms:
            l0 = (lr1 - lr0) / (old[1] - old[0])
            lt = lr0 - old[0] * l0
            prm[:2] = [float((new0 - lt) / l0), float((new1 - lt) / l0)]
    return spec


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Set both wrists' deviation and flexion ranges; widen the affected length ranges.

    Runs the :mod:`~myosuite.core.fullbody_v2.wrist_wraps` pass first (a no-op if it
    has run), so the flexion moment arms hold over the wider range. Idempotent: a
    second application finds the ranges set and the paths inside the length ranges.

    Args:
        spec: Uncompiled full-body spec (after the muscle-parameter pass).
        cfg: Builder config, passed to the wrist_wraps pass.

    Returns:
        *spec*.

    Raises:
        ValueError: If a wrist joint is missing.
    """
    from myosuite.core.fullbody_v2 import wrist_wraps  # noqa: PLC0415

    spec = wrist_wraps.apply(spec, cfg)
    before = spec.copy().compile()
    for names, rng in (
        (JOINTS, DEVIATION_RANGE_DEG),
        (FLEXION_JOINTS, FLEXION_RANGE_DEG),
    ):
        for name in names:
            joint = spec.joint(name)
            if joint is None:
                raise ValueError(f"wrist joint {name} not found")
            joint.range = [math.radians(a) for a in rng]
    after = spec.copy().compile()
    return widen_length_ranges(spec, before, after, _wrist_muscles(after))
