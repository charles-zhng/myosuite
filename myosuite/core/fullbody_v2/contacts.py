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
* sets foot/hand friction to :data:`FOOT_FRICTION` / :data:`HAND_FRICTION`;
* levels the proximal toe capsule (:data:`TOE_CAPSULE`) onto the sole plane
  of the heel-to-metatarsal-head capsules;
* gives every colliding body geom :data:`CONTACT_SOLREF` /
  :data:`CONTACT_SOLIMP` and priority 1, so they hold against the floor, and
  sets :data:`IMPRATIO` so the soft normal impedance does not let feet creep.
  MuJoCo's default ``solref`` (20 ms) let a passive drop sink the skull
  4.5 cm and adversarial poses the toes and fingers 5-6 cm (p99 of 1024 Warp
  worlds, 5 s; maxima 8 cm); with these the drop p99 is 4-13 mm, adversarial
  poses 10-16 mm, and resting feet sink at most 1.5 mm (p99).

The sole. At ``mtp_angle = 0`` the heel and metatarsal-head ends of
``foot_col1/3`` lie in one plane (calcaneus-frame y = -0.020 m), the arch
ellipsoid 5 mm above it, and the toe capsules ``bofoot_col1/2`` 0.5 mm above
and 2.0 mm below it. ``bofoot_col2`` runs along the MTP axis 2.5-3.7 cm
distal to the metatarsal-head capsule ends, under the proximal phalanges
(the toe sulcus, which carries little load in stance). Being lowest, it took
the whole forefoot load: in held quiet stance heel 62%, metatarsal heads 0%,
toes 38%, against 60% heel, 8% midfoot, 28% forefoot and the remainder (about
4%) on the toes in Cavanagh et al. 1987 (Foot Ankle 7:262, 107 feet; abstract
read). Levelled, it gives heel 55-57%, metatarsal heads 37-40%, toes 5-8%. The
metatarsal-head capsule ends are where the bone is: they lie under the lowest
``r_foot`` mesh vertices of MT1 (x = 0.17 m, z = -0.027 m) and MT5 (x = 0.14 m,
z = 0.03-0.04 m), 15 mm below them (unloaded tissue under MTH2 15.2 mm;
Cavanagh 1999, J Biomech 32:623, abstract read; the coarse mesh has no
sesamoids), and the heel ends 10.2 mm below the calcaneal tuberosity, about
the loaded heel-pad thickness (18.7 mm unloaded x compressibility index 0.53
= 9.9 mm; Prichasuk et al. 1994, Clin Orthop 300:197, abstract read). They are
left in place; only the toe capsule moves, and only vertically.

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

IMPRATIO = 4.0
"""Friction-to-normal impedance ratio of the elliptic cone. The soft normal
impedance of :data:`CONTACT_SOLIMP` (tissue compliance) would otherwise let a
loaded foot creep under shear 4 times faster than with MuJoCo's default
contact parameters (rig, 0.2 body weight: 1.38 mm/s at ratio 1, 0.69 at 2,
0.35 at 4, default parameters 0.34); 4 restores the default's creep and the
single-contact torsional capacity ``mu_t N`` without changing the friction
coefficients."""

CONTACT_TIMECONST = 0.004
"""Contact ``solref`` time constant [s]: twice the 2 ms default ``sim_dt``, the
smallest that MuJoCo's ``refsafe`` leaves unclamped under ``euler`` and
``implicitfast`` (``max(timeconst, 2 dt)``) and above the ``discrete``
integrator's own cap (stiffness capped where ``dt^2 k imp > 1``, i.e. a time
constant below about ``dt``). It is the time scale on which a penetration is
corrected, so it sets the impact overshoot (about ``v tau / e`` for a critically
damped constraint): MuJoCo's default 20 ms let falling bodies sink 3-5 cm."""

CONTACT_DAMPRATIO = 1.0
"""Critical damping: no rebound. The heel pad returns part of the impact
energy (it dissipates 18%, Gefen et al. 2001, J Biomech 34:1661; energy
dissipation ratio 0.66, Wearing et al. 2014, Med Sci Sports Exerc 46:1588;
abstracts read); a critically damped constraint returns none, which is kept
for stability."""

CONTACT_SOLREF: tuple[float, float] = (CONTACT_TIMECONST, CONTACT_DAMPRATIO)

CONTACT_SOLIMP: tuple[float, float, float, float, float] = (0.3, 0.95, 0.005, 0.5, 2.0)
"""Contact impedance rising from 0.3 at the surface to 0.95 (MuJoCo's default
maximum) over 5 mm of penetration (past the 1 mm margin of myo_sim's geoms).

With MuJoCo's soft constraints a contact at rest carries ``F`` at a
penetration ``r`` where ``F / r = imp^2 / ((1 - imp) dmax^2 tau^2 invweight)``,
``invweight`` being the contact body's inverse mass (``body_invweight0``), so
the stiffness grows 140-fold from ``imp = 0.3`` to ``0.95``. At the surface it
is 24 N/mm per heel contact point (calcaneus ``invweight`` 0.375 /kg), 7 N/mm
per toe point (1.26 /kg), 2 N/mm per fingertip (4.5-5 /kg) and 120 N/mm under
the skull (0.075 /kg); in vivo the heel pad stiffens from 32 to 212 N/mm in
walking (Wearing et al. 2014, abstract) and the index pulp from 0.25 N/mm to
about 10 N/mm at 4 N (Jindrich et al. 2003, J Biomech 36:497, Table 2 fit).
The soft start lets the four sole points of a rigid foot share the load
despite sub-millimetre misalignment (with ``0.9`` the stance load collapsed onto
two points); 5 mm is about half the loaded heel-pad thickness the sole
geometry leaves below the calcaneus (9.9 mm, Prichasuk et al. 1994, abstract),
beyond which the tissue is treated as bottomed out."""

BODY_PRIORITY = 1
"""Priority of every other colliding body geom (head, trunk, limbs), so that
:data:`CONTACT_SOLREF` / :data:`CONTACT_SOLIMP` hold against a priority-0 floor
instead of being averaged with it. Their friction then is their own
``(1, 0.005, 1e-4)`` at ``condim=3``, the same sliding friction as before
(the mix took the element-wise maximum, 1)."""

SOLE_CAPSULES: tuple[str, ...] = ("foot_col1", "foot_col3")
"""Heel-to-metatarsal-head capsules whose (horizontal) lower edge is the sole plane."""

TOE_CAPSULE = "bofoot_col2"
"""Toe capsule levelled onto the sole plane: myo_sim puts its lower edge 2.0 mm
below that plane at ``mtp_angle = 0``, under the proximal phalanges, so in
quiet stance it, not the metatarsal heads, carried the forefoot load."""

LEVEL_TOL = 1e-9
"""Tolerance [m] of the horizontality preconditions."""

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


def capsule_ends(geom: mujoco.MjsGeom) -> np.ndarray:
    """``(2, 3)`` end-sphere centres of a capsule in its body frame.

    Reads ``fromto``, or ``pos`` with a ``quat`` or ``zaxis`` orientation.

    Raises:
        ValueError: If the capsule is oriented another way.
    """
    fromto = np.asarray(geom.fromto, dtype=float)
    if not np.isnan(fromto[0]):
        return fromto.reshape(2, 3)
    kind = geom.alt.type
    if kind == mujoco.mjtOrientation.mjORIENTATION_ZAXIS:
        axis = np.asarray(geom.alt.zaxis, dtype=float)
        axis = axis / np.linalg.norm(axis)
    elif kind == mujoco.mjtOrientation.mjORIENTATION_QUAT:
        axis = np.zeros(3)
        mujoco.mju_rotVecQuat(axis, np.array([0.0, 0.0, 1.0]), np.asarray(geom.quat))
    else:
        raise ValueError(f"Capsule {geom.name!r} has an unsupported orientation {kind}")
    pos = np.asarray(geom.pos, dtype=float)
    return np.stack([pos - geom.size[1] * axis, pos + geom.size[1] * axis])


def sole_height(spec: mujoco.MjSpec, side: str) -> float:
    """Calcaneus-frame y [m] of the sole plane: the lower edge of :data:`SOLE_CAPSULES`.

    Raises:
        ValueError: If those capsules are not horizontal at one common height.
    """
    bottoms = []
    for stem in SOLE_CAPSULES:
        geom = spec.geom(f"{stem}_{side}")
        if geom is None or geom.parent.name != f"calcn_{side}":
            raise ValueError(f"Sole capsule {stem}_{side} is not on calcn_{side}")
        ends = capsule_ends(geom)
        bottoms += list(ends[:, 1] - geom.size[0])
    if np.ptp(bottoms) > LEVEL_TOL:
        raise ValueError(
            f"The sole capsules of side {side!r} are not coplanar: {bottoms}"
        )
    return float(bottoms[0])


def toe_capsule_offset(spec: mujoco.MjSpec, side: str) -> float:
    """Height [m] of :data:`TOE_CAPSULE`'s lower edge above the sole plane at ``mtp_angle = 0``.

    Raises:
        ValueError: If the toes body is rotated against the calcaneus, or the toe
            capsule is not horizontal.
    """
    toes = spec.body(f"toes_{side}")
    geom = spec.geom(f"{TOE_CAPSULE}_{side}")
    if toes is None or toes.parent.name != f"calcn_{side}":
        raise ValueError(f"toes_{side} is not a child of calcn_{side}")
    if geom is None or geom.parent.name != toes.name:
        raise ValueError(f"{TOE_CAPSULE}_{side} is not on toes_{side}")
    if not np.allclose(toes.quat, [1.0, 0.0, 0.0, 0.0], atol=LEVEL_TOL):
        raise ValueError(f"toes_{side} is rotated against calcn_{side}: {toes.quat}")
    ends = capsule_ends(geom)
    if abs(ends[0, 1] - ends[1, 1]) > LEVEL_TOL:
        raise ValueError(f"{TOE_CAPSULE}_{side} is not horizontal: {ends}")
    bottom = float(toes.pos[1] + ends[0, 1] - geom.size[0])
    return bottom - sole_height(spec, side)


def level_toe_capsule(spec: mujoco.MjSpec, side: str) -> None:
    """Move :data:`TOE_CAPSULE` vertically so its lower edge lies on the sole plane."""
    toe_capsule_offset(spec, side)
    geom = spec.geom(f"{TOE_CAPSULE}_{side}")
    y = sole_height(spec, side) + geom.size[0] - spec.body(f"toes_{side}").pos[1]
    geom.pos = [geom.pos[0], y, geom.pos[2]]


def body_contact_geoms(spec: mujoco.MjSpec) -> list[mujoco.MjsGeom]:
    """Colliding geoms on bodies other than the world that are neither foot nor hand geoms.

    In myo_sim 0.3.0 these are the 27 head, trunk, pelvis and limb geoms (one of
    them, the torso capsule, unnamed).
    """
    named = set(side_names(FOOT_GEOMS + HAND_GEOMS))
    return [
        g
        for g in spec.geoms
        if g.parent.name != "world"
        and (g.contype != 0 or g.conaffinity != 0)
        and g.name not in named
    ]


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Apply the elliptic cone and the foot/hand contact parameters in place.

    Sets ``option.cone`` and ``option.impratio``; ``condim``, ``friction``
    and ``priority`` of the :data:`FOOT_GEOMS` and :data:`HAND_GEOMS` of both
    sides; ``solref``/``solimp`` (:data:`CONTACT_SOLREF`,
    :data:`CONTACT_SOLIMP`) of those and of :func:`body_contact_geoms`, and the
    latter's ``priority`` (:data:`BODY_PRIORITY`); and the vertical position of
    :data:`TOE_CAPSULE` (both sides, by the same amount); nothing else. The
    explicit self-collision pairs keep their own parameters. Idempotent.

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config (unused; the pass has no parameters).

    Returns:
        *spec*.

    Raises:
        ValueError: If a named geom is missing or does not collide, if a
            contact pair or exclude lacks its left/right mirror, if the sole or
            toe capsules are not horizontal, or if the two feet differ.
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
    offsets = [toe_capsule_offset(spec, side) for side in SIDES]
    if abs(offsets[0] - offsets[1]) > LEVEL_TOL:
        raise ValueError(f"The toe capsules of the two feet differ: {offsets}")
    for side in SIDES:
        level_toe_capsule(spec, side)
    others = body_contact_geoms(spec)
    for geom, condim, friction in geoms:
        geom.condim = condim
        geom.friction = list(friction)
        geom.priority = CONTACT_PRIORITY
    for geom in others:
        geom.priority = BODY_PRIORITY
    for geom in [g for g, _, _ in geoms] + others:
        geom.solref = list(CONTACT_SOLREF)
        geom.solimp = list(CONTACT_SOLIMP)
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
