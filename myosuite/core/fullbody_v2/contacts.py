# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P1.8: foot and hand contact mechanics, and contact-buffer overflow checks.

myo_sim's full body collides through a pyramidal friction cone with
``condim=3`` and MuJoCo's default friction ``(1, 0.005, 1e-4)``. Body geoms
have ``contype=1, conaffinity=0``, so they touch only the floor (and any scene
geom with ``conaffinity=1``); self-collision is the 75 explicit pairs. A
floor-contact's parameters are mixed from both geoms (element-wise max of the
friction, max ``condim``), so the floor decides them: myo_sim's floor has
torsional and rolling friction 0.1 m, which would give each foot contact
point 0.1 m x N of spin resistance once ``condim`` is raised.

This pass:

* switches the friction cone to elliptic (isotropic sliding friction; the
  pyramid is weaker by up to 1/sqrt(2) along its diagonals);
* gives the foot geoms ``condim=4`` (torsional friction) and the foot and hand
  geoms ``priority=1``, so their own friction is used against any floor;
* sets foot/hand friction to :data:`FOOT_FRICTION` / :data:`HAND_FRICTION`.

The explicit self-collision pairs are left as they are, after asserting that
each has its left/right mirror (myo_sim 0.3.0 has no asymmetric pair or
exclude; ``(humerus_coll_l, thorax_coll1)`` is present).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

SIDES = ("r", "l")

FOOT_GEOMS: tuple[str, ...] = (
    "foot_col1",
    "foot_col3",
    "foot_col4",
    "bofoot_col1",
    "bofoot_col2",
)
"""Foot collision geoms per side (``_r``/``_l`` appended): medial and lateral
heel-to-metatarsal-head capsules, the arch ellipsoid, and the two toe capsules."""

HAND_GEOMS: tuple[str, ...] = (
    "1mcskin",
    "proximal_thumb_coll",
    "distal_thumb_coll",
    "distal_thumb_coll_2",
    "2mcskin_coll",
    "proxph2_coll",
    "midph2_coll",
    "distph2_coll",
    "distph2_coll_2",
    "3mcskin_coll",
    "proxph3_coll",
    "midph3_coll",
    "distph3_coll",
    "distph3_coll_2",
    "4mcski",
    "proxph4_coll",
    "midph4_coll",
    "distph4_coll",
    "distph4_coll_2",
    "5mcskin",
    "5proxph_coll",
    "5midph_coll",
    "5distph_coll",
    "5distph_coll_2",
)
"""Hand collision geoms per side (``_r``/``_l`` appended)."""

FOOT_CONDIM = 4
"""Sliding plus torsional friction. Rolling (``condim=6``) is not used: a foot
or palm does not roll on the floor, and the per-point torsional term already
covers the spin resistance of a finite contact patch."""

HAND_CONDIM = 3

SLIDING_FRICTION = 0.8
"""Sliding friction of skin or shoe sole on a dry floor. Available friction of
dry shoe/floor and skin/floor contacts is about 0.5-1.0 (Redfern et al. 2001,
Ergonomics 44:1138; Derler & Gerhardt 2012, Tribol. Lett. 45:1), and walking
needs about 0.2 (required COF, Redfern et al. 2001)."""

CONTACT_PATCH_RADIUS = 0.025
"""Radius [m] of the patch one foot contact point stands for (heel pad or one
metatarsal head)."""

TORSIONAL_FRICTION = 2.0 / 3.0 * SLIDING_FRICTION * CONTACT_PATCH_RADIUS
"""Spin resistance [m] of a uniformly loaded disc: ``M = 2/3 mu a N``."""

FOOT_FRICTION: tuple[float, float, float] = (
    SLIDING_FRICTION,
    TORSIONAL_FRICTION,
    1e-4,
)
HAND_FRICTION: tuple[float, float, float] = (SLIDING_FRICTION, 0.005, 1e-4)
"""Hand friction; torsional and rolling are MuJoCo's defaults (unused at condim 3)."""

CONTACT_PRIORITY = 1
"""Above any floor's default 0, so the foot/hand ``condim`` and friction win."""

IMPRATIO = 1.0
"""Friction-to-normal impedance ratio, left at MuJoCo's default."""

_SIDE = re.compile(r"_(r|l)$")


def mirror_name(name: str) -> str:
    """Swap a trailing ``_r``/``_l``; other names are their own mirror."""
    return _SIDE.sub(lambda m: "_l" if m.group(1) == "r" else "_r", name)


def side_names(stems: Iterable[str]) -> tuple[str, ...]:
    """``stem_r`` and ``stem_l`` of every stem."""
    return tuple(f"{stem}_{side}" for side in SIDES for stem in stems)


def mirror_asymmetries(spec: mujoco.MjSpec) -> list[str]:
    """Contact pairs and excludes whose left/right mirror is missing or differs.

    A pair's mirror swaps the side suffix of both geoms (order-free); it must
    have the same ``condim``, friction, ``solref``, ``solimp``, margin and gap.

    Args:
        spec: Uncompiled spec.

    Returns:
        One message per asymmetry; empty when the spec is mirrored.
    """
    problems = []
    pairs = {frozenset((p.geomname1, p.geomname2)): p for p in spec.pairs}
    for key, pair in pairs.items():
        mirror = pairs.get(frozenset(mirror_name(n) for n in key))
        if mirror is None:
            problems.append(f"pair {sorted(key)} has no mirror")
            continue
        for attr in ("condim", "friction", "solref", "solimp", "margin", "gap"):
            if not np.array_equal(getattr(pair, attr), getattr(mirror, attr)):
                problems.append(f"pair {sorted(key)} differs from its mirror in {attr}")
    excludes = {frozenset((e.bodyname1, e.bodyname2)) for e in spec.excludes}
    for key in excludes:
        if frozenset(mirror_name(n) for n in key) not in excludes:
            problems.append(f"exclude {sorted(key)} has no mirror")
    return problems


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Apply the elliptic cone and the foot/hand contact parameters in place.

    Sets ``option.cone`` and ``option.impratio``, and ``condim``, ``friction``
    and ``priority`` of the :data:`FOOT_GEOMS` and :data:`HAND_GEOMS` of both
    sides; nothing else. Idempotent.

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config (unused; the pass has no parameters).

    Returns:
        *spec*.

    Raises:
        ValueError: If a named geom is missing or does not collide, or if a
            contact pair or exclude lacks its left/right mirror.
    """
    del cfg
    problems = mirror_asymmetries(spec)
    if problems:
        raise ValueError("Asymmetric contacts: " + "; ".join(problems))
    edits = [(n, FOOT_CONDIM, FOOT_FRICTION) for n in side_names(FOOT_GEOMS)]
    edits += [(n, HAND_CONDIM, HAND_FRICTION) for n in side_names(HAND_GEOMS)]
    geoms = []
    for name, condim, friction in edits:
        geom = spec.geom(name)
        if geom is None:
            raise ValueError(f"Contact geom {name!r} not found in the spec")
        if geom.contype == 0 and geom.conaffinity == 0:
            raise ValueError(f"Contact geom {name!r} has collisions disabled")
        geoms.append((geom, condim, friction))
    for geom, condim, friction in geoms:
        geom.condim = condim
        geom.friction = list(friction)
        geom.priority = CONTACT_PRIORITY
    spec.option.cone = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    spec.option.impratio = IMPRATIO
    return spec


@dataclass(frozen=True)
class BufferUsage:
    """Contact/constraint buffer use of a CPU or MuJoCo Warp data.

    Attributes:
        max_contacts: Largest contact count of one world.
        max_constraints: Largest constraint-row count of one world.
        overflow: Names of the overflows that occurred (empty if none).
        pool_fraction: MuJoCo Warp only: broadphase candidates (or contacts,
            if more) over the shared contact pool ``naconmax``.
    """

    max_contacts: int
    max_constraints: int
    overflow: tuple[str, ...]
    pool_fraction: float | None = None

    @property
    def ok(self) -> bool:
        """No overflow."""
        return not self.overflow


def cpu_buffer_usage(data: mujoco.MjData) -> BufferUsage:
    """Contact/constraint use of a CPU ``MjData`` after a step.

    The overflow flags are MuJoCo's sticky ``mjWARN_CONTACTFULL`` and
    ``mjWARN_CNSTRFULL`` warnings, raised when the arena cannot hold the
    contacts or constraint rows; the counts are the current step's.
    """
    overflow = tuple(
        name
        for name, warning in (
            ("CONTACTFULL", mujoco.mjtWarning.mjWARN_CONTACTFULL),
            ("CNSTRFULL", mujoco.mjtWarning.mjWARN_CNSTRFULL),
        )
        if data.warning[int(warning)].number > 0
    )
    return BufferUsage(int(data.ncon), int(data.nefc), overflow)


_WARP_BUFFER_OVERFLOWS = ("NEFC", "NJMAX_NNZ", "BROADPHASE", "NARROWPHASE", "CCD")


def warp_buffer_usage(data: Any) -> BufferUsage:
    """Contact/constraint use of a MuJoCo Warp ``Data`` after a step.

    MuJoCo Warp drops contacts beyond ``naconmax = nworld * nconmax`` (a pool
    shared by all worlds) and constraint rows beyond ``njmax`` per world
    without stopping; it ORs a per-world ``overflow`` bitmask that stays set
    until ``mujoco_warp.reset_data`` clears that world (mjlab does on episode
    resets, so read it before them). This reads that mask (buffer overflows
    only, not the solver-iteration flags) and the current per-world counts.

    Args:
        data: ``mujoco_warp.Data``.

    Returns:
        The usage; :attr:`BufferUsage.ok` is the "zero overflows" assertion.
    """
    import mujoco_warp as mjwarp  # noqa: PLC0415

    bits = int(np.bitwise_or.reduce(data.overflow.numpy()))
    overflow = tuple(
        name for name in _WARP_BUFFER_OVERFLOWS if bits & int(mjwarp.OverflowType[name])
    )
    nacon = int(data.nacon.numpy()[0])
    used = min(nacon, int(data.naconmax))
    worlds = data.contact.worldid.numpy()[:used]
    per_world = np.bincount(worlds, minlength=1) if used else np.zeros(1, int)
    pool = max(nacon, int(data.ncollision.numpy()[0])) / int(data.naconmax)
    return BufferUsage(
        int(per_world.max()), int(data.nefc.numpy().max()), overflow, pool
    )
