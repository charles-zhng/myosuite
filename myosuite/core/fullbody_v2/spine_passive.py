# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Measured intervertebral moment-rotation curves on every articulated level (``fix_spine_passive``).

Zhang et al. (2020) meta-regressed the moment-rotation curves of 45 in vitro studies
(about 1648 joints from 518 cadavers, mean age 54, 16-95 y) into one curve per joint
from C0-C1 to L5-S1 and axis (:data:`~myosuite.core.fullbody_v2.data.spine_passive_params.ZHANG2020`)::

    M = C3 theta^3 + C2 theta^2 + C1 theta + Cf F theta

with ``theta`` [deg] (flexion, right bending and left rotation positive), ``M`` [N m]
and ``F`` the compressive preload [N]; ``C2 = 0`` in lateral bending and axial
rotation. The curves pass through the origin with the low near-neutral stiffness
``C1`` (zero where the term was dropped), which is how the neutral zone enters: the
hysteresis width that defines the neutral zone of a flexibility test is not elastic
and is not modelled.

This pass sets the polynomial joint spring of every level hinge the body has (the
five lumbar levels of ``fix_lumbar_range``, the twelve thoracic levels of
``enable_thoracic_spine``, the eight cervical levels of ``enable_neck``) to its
curve, in the hinge's coordinate (+FE is extension): ``k1 = (C1 + Cf F) d``,
``k2 = -C2 d^2``, ``k3 = C3 d^3`` with ``d = 180 / pi``. It replaces the Yamamoto
1989 springs ``fix_lumbar_range`` puts on the lumbar levels, the Liebsch 2017
lumped stiffness the thoracic pass spreads over its levels, and the neck source's
linear bushings; ranges, rhythms, couplings and damping are kept.

Rib cage. Zhang's thoracic data exclude it. The thoracic levels with ribs joined to
the sternum (T1-T2 ... T10-T11, :data:`~myosuite.core.fullbody_v2.data.spine_passive_params.RIB_LEVELS`) get one factor per axis on
their curve, set so that the coupled thoracic column turns through Liebsch et al.
(2017)'s intact T1-T12 range at +/- 2 N m (:data:`~myosuite.core.fullbody_v2.data.spine_passive_params.LIEBSCH2017_INTACT_DEG`).

Preload. ``spine_passive_preload`` times the weight of the body above a level (the
final, scaled masses: the pass runs after subject scaling) is
its ``F``, constant (not coupled to the simulated joint load); 0 (the default) is
the pure-moment cadaver test. Zhang's compressive term is linear in ``F`` and does
not follow the simulated load: with 1 (the body's weight) the whole-trunk lateral
bending and axial rotation stiffness exceed the in vivo values (Watt et al. 2022).
"""

from __future__ import annotations

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.spine_passive_params import (
    AXES,
    RIB_LEVELS,
    level_polynomial,
    rib_cage_factor,
)


def level_hinges(model: mujoco.MjModel) -> dict[tuple[str, str], str]:
    """``(axis, level) -> hinge name`` of every articulated level *model* has."""
    from myosuite.core.fullbody_v2 import anatomy_spine as asp  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415
    from myosuite.core.fullbody_v2.data.neck_params import (  # noqa: PLC0415
        LEVELS as NECK_LEVELS,
    )
    from myosuite.core.fullbody_v2.data.spine_params import (  # noqa: PLC0415
        LEVELS as LUMBAR_LEVELS,
    )
    from myosuite.core.fullbody_v2.data.thoracic_params import (  # noqa: PLC0415
        LEVELS as THORACIC_LEVELS,
    )

    names = {model.joint(j).name for j in range(model.njnt)}
    thoracic = THORACIC_LEVELS if ts.has_thoracic_spine(model) else ()
    out = {}
    for axis in AXES:
        candidates = [(lv, asp.level_joint(lv, axis)) for lv in LUMBAR_LEVELS]
        candidates += [(lv, f"{lv}_{axis}") for lv in thoracic + NECK_LEVELS]
        for lv, name in candidates:
            if name in names:
                out[(axis, lv)] = name
    return out


def weight_above(model: mujoco.MjModel, joint: str) -> float:
    """Weight [N] of the subtree the hinge *joint* turns (the body above its level)."""
    body = int(model.jnt_bodyid[model.joint(joint).id])
    subtree = [b for b in range(model.nbody) if _descends(model, b, body)]
    return float(model.body_mass[subtree].sum() * np.linalg.norm(model.opt.gravity))


def _descends(model: mujoco.MjModel, b: int, root: int) -> bool:
    while b > 0:
        if b == root:
            return True
        b = int(model.body_parentid[b])
    return root == 0


def level_springs(
    model: mujoco.MjModel, preload: float = 0.0
) -> dict[str, tuple[float, float, float]]:
    """Hinge name -> polynomial spring of every articulated level of *model*.

    Args:
        model: Compiled model (before this pass or after it).
        preload: Compressive preload as a multiple of the weight above each level.
    """
    hinges = level_hinges(model)
    factors = {a: rib_cage_factor(a) if (a, "T7_T8") in hinges else 1.0 for a in AXES}
    out = {}
    for (axis, lv), name in hinges.items():
        force = preload * weight_above(model, name) if preload else 0.0
        r = factors[axis] if lv in RIB_LEVELS else 1.0
        out[name] = level_polynomial(axis, lv, force, r)
    return out


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Put Zhang et al.'s curve on every articulated level hinge of *spec* (in place).

    Idempotent: the springs are recomputed from the table.

    Args:
        spec: Uncompiled spec after subject scaling.
        cfg: Builder config; reads ``spine_passive_preload``.

    Returns:
        *spec*.

    Raises:
        ValueError: If the body has no articulated lumbar levels
            (``fix_lumbar_range`` or ``enable_flexible_spine``).
    """
    model = spec.copy().compile()
    springs = level_springs(model, cfg.spine_passive_preload)
    if not any(n.startswith("L4_L5") for n in springs):
        raise ValueError("fix_spine_passive found no lumbar level hinges")
    for name, k in springs.items():
        joint = spec.joint(name)
        joint.stiffness = [float(x) for x in k]
        joint.springref = 0.0
    return spec
