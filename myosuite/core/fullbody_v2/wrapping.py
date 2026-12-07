# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P1.4: muscle paths of ``myofullbody`` on MuJoCo 4.

Every edit below names the elements it changes, asserts that they are in the
state myo_sim 0.3.0 ships (or already edited, so the pass is idempotent) and
is mirrored exactly to the left side (body-frame ``z`` negated).

1. **Knee centre.** The three knee hinges of each tibia rotate about the tibia
   origin; Rajagopal 2016 rotates the tibia about ``tibia_offset``, 8.8 mm
   away in the sagittal plane. The tibia translated by ``2 sin(q/2) 8.8 mm``
   relative to OpenSim (15.5 mm at 120 deg), which put every knee muscle 3-9 mm
   off in moment arm and length. The hinges get OpenSim's joint centre.
2. **Patella couplings.** Refitted quartics of the three patellofemoral
   couplings: the quadriceps moment arms improve and the patella pose stays
   within myo_sim's own fit of OpenSim's splines (a quartic cannot follow
   them; see :data:`PATELLA_COEFFICIENTS`).
3. **Psoas brim wrap.** ``PS_at_brim`` (myo_sim's sphere) is back on
   ``psoas``. Rajagopal's other hip wraps (``Gmax1/Gmax2_at_pelvis``, the
   cylindrical brim wraps) are continuous only on single-joint sweeps: the
   femoral insertion enters them in combined hip poses and the length jumps,
   as OpenSim's own does, so they are left to :func:`apply_opensim_hip_wraps`.
   The gastrocnemii keep only their shank wrap, which is OpenSim's path with
   ``Gastroc_at_condyles`` off; with both wraps OpenSim reports a length that
   no path around the shank cylinder has (see the tests).
4. **Side sites under the MuJoCo 4.0 rule.** ``SUP`` snaps off its cylinder
   on 4.x but not on MuJoCo 3; ``LAT1`` snapped off its own in combined
   shoulder motions (``LAT3``: item 6). Each side site is turned about its
   geom axis to the middle of the angles that fix it (:data:`SIDE_SITES`).
5. **Continuity.** ``rect_abd`` and (with fingers) ``RI2`` lose a wrap whose
   endpoint enters the geom, the only place it acts, which made their length
   jump (``rect_abd`` then matches Christophy 2012 to 0.7 mm in moment arm);
   ``FDS5`` (with fingers) gets back its metacarpal-head wrap.
6. **Side sites that flip the wrap.** Under the MuJoCo 4 rule a side site
   sets the wrap orientation by the winding of ``end0 -> side -> end1``; that
   winding jumps by 2 pi where the side site, projected into the wrap plane,
   passes opposite an endpoint, and the path then switches to the long way
   round. The four shoulder ligaments, ``BIClong``, ``DELT1``, ``TMAJ``,
   ``SUPSP`` and ``LAT3`` jumped there (up to 20 mm; the energy check's
   ``s_glenohum_ligament``). Without the side site the wrap takes the shorter
   way, which is continuous; the path is unchanged elsewhere
   (:data:`SIDE_SITE_DROPS`).
7. **DELT1 sphere radius.** Its scapular point entered the humeral-head
   sphere in 3 % of shoulder poses, where the wrap drops and the length jumps
   (:data:`WRAP_RADII`).
8. **SUPSP via point.** Back at MoBL-ARMS' ``SUPSP-P2`` (:data:`PATH_POINTS`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

_SITE = int(mujoco.mjtWrap.mjWRAP_SITE)
_SPHERE = int(mujoco.mjtWrap.mjWRAP_SPHERE)
_CYLINDER = int(mujoco.mjtWrap.mjWRAP_CYLINDER)
_GEOM_SPHERE = int(mujoco.mjtGeom.mjGEOM_SPHERE)
_GEOM_CYLINDER = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
_TOL = 1e-9


def mirror(v: Sequence[float]) -> tuple[float, ...]:
    """The left-side counterpart of a right-side body-frame position."""
    return (float(v[0]), float(v[1]), -float(v[2]))


KNEE_HINGES: tuple[str, ...] = (
    "knee_angle",
    "knee_angle_rotation2",
    "knee_angle_rotation3",
)
"""Hinges of each tibia (suffix ``_r``/``_l``) that rotate about the knee centre."""

KNEE_CENTER_R: tuple[float, float, float] = (-0.00808954, -0.0035348, -0.00148474)
"""Rajagopal 2016 ``walker_knee_r`` child frame ``tibia_r_offset`` in the tibia [m]."""

PATELLA_COEFFICIENTS: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "knee_angle_beta_translation2_constraint": (
        (-0.0108281, -0.0487847, 0.00927644, 0.0131673, -0.00349673),
        (-0.0108281, -0.0503859067, 0.0138663654, 0.00933049339, -0.00251703695),
    ),
    "knee_angle_beta_translation1_constraint": (
        (0.0524192, -0.0150188, -0.0340522, 0.0133393, -0.000879151),
        (0.0524192, -0.0156419565, -0.0325465045, 0.0122232723, -0.000621069387),
    ),
    "knee_angle_beta_rotation1_constraint": (
        (0.010506, 0.0247615, -1.31647, 0.716337, -0.138302),
        (0.010506, 0.02534204, -1.32503073, 0.729955124, -0.14339921),
    ),
}
"""Patella coupling quartics (suffix ``_r``/``_l``): myo_sim's, then the refit.

The refit keeps ``c0`` (the default pose) and minimises the quadriceps' moment
arm and length error against Rajagopal 2016 at every staged knee sweep, plus
the patella's deviation from OpenSim's splines (rotation weighted by a 5 cm
lever, weight 3). Quadriceps knee moment arm: median 0.78 -> 0.50 mm, max
5.0 -> 4.7 mm; patella pose stays within 0.46 mm / 0.90 deg of OpenSim (myo_sim's
fit: 0.14 mm / 0.88 deg). With OpenSim's exact patella kinematics the
quadriceps would agree to 0.03 mm; the rest is the quartic's limit.
"""

BRIM_CYLINDERS: dict[str, tuple[float, float]] = {
    "PS_at_brim_wrap": (0.05, 0.05),
    "IL_at_brim_wrap": (0.0549, 0.05),
}
"""Pelvic-brim wraps (suffix ``_r``/``_l``): Rajagopal radius and half-length [m].

myo_sim made them spheres of the same radius; their position and orientation
are already OpenSim's.
"""


@dataclass(frozen=True)
class SideSiteMove:
    """A side site turned about its geom's axis (radius and height kept).

    Attributes:
        site: Right-side site; the left one is ``site[:-2] + "_l"``.
        geom: Right-side wrap geom the site belongs to.
        old: myo_sim 0.3.0 body-frame position [m].
        new: New body-frame position [m].
        angle_deg: New angle about the geom axis.
        valid_deg: Angles (geom frame, 0.5-2.5 deg grid) that meet *criterion*;
            the new angle is their middle.
        criterion: ``"mujoco3"``: the 4.x path equals the MuJoCo 3.11 path at
            every sample of every single-joint sweep (4331 poses);
            ``"continuity"``: no length jump on 150 random straight segments
            in the joints the tendon spans, single-joint sweeps unchanged.
    """

    site: str
    geom: str
    old: tuple[float, float, float]
    new: tuple[float, float, float]
    angle_deg: float
    valid_deg: tuple[float, float]
    criterion: str


SIDE_SITES: tuple[SideSiteMove, ...] = (
    SideSiteMove(
        "SUP_cylinder_SUP_2_sidesite_r",
        "SUP_cylinder",
        (0.00511946, -0.043905, 0.0155965),
        (0.001133849, -0.04525285, 0.01488363),
        -105.5,
        (-111.0, -100.0),
        "mujoco3",
    ),
    SideSiteMove(
        "LAT_TMAJ2hh_sphere_LAT1_2_sidesite_r",
        "delt2hum_cylinder",
        (-0.01849985, -0.0389514, -0.024259),
        (-0.01525295, -0.03906594, -0.02676969),
        -127.5,
        (-132.5, -122.5),
        "continuity",
    ),
)
"""Side sites whose 4.0 path differed from the MuJoCo 3 path.

SUP snapped off its cylinder at ``pro_sup`` 1.18 rad (28.5 mm); the MuJoCo 3
path is continuous and follows MoBL-ARMS below ``pro_sup`` 0, where MoBL's own
path jumps (+41 mm) while its ``computeMomentArm`` stays at -9 to -11 mm.
TMAJ and LAT2 also changed on 4.0 (14.8 / 12.8 mm shorter, constant), but
MoBL-ARMS agrees with the 4.0 path, so they are left alone. LAT1 snapped off
``delt2hum_cylinder`` in combined shoulder motions (its insertion crossed the
ray opposite the side site) in 2 of 150 random segments. LAT3 did too; turning
its side site left a 0.2 mm jump, so it lost the side site instead
(:data:`SIDE_SITE_DROPS`).
"""


PATH_POINTS: dict[
    str, tuple[tuple[float, float, float], tuple[float, float, float]]
] = {
    "SUPSP_SUPSP-P2_r": (
        (-0.0071293297535122493, 0.0061517049319610526, 0.011581990794449191),
        (-0.01918, 0.00127, -0.01271),
    ),
}
"""Path points (right side; left ``_r`` -> ``_l``, mirrored): myo_sim's, then MoBL-ARMS' [m].

myo_sim moved SUPSP's scapular via point 27.6 mm from MoBL-ARMS' ``SUPSP-P2``. Back at
MoBL's point, SUPSP's moment arms match MoBL-ARMS (median error, mm: ``elv_angle``
0.62 -> 0.17, ``shoulder_elv`` 7.0 -> 0.16, ``shoulder_rot`` 13.1 -> 0.27; R^2 -8.5 /
-0.11 -> 0.99 / 1.00) and its length to 0.4 mm (was 8-16 mm longer). Its stored
``lengthrange`` (myo_sim, 80-142 mm) matches neither path (94-163 mm before,
69-137 mm after, over the shoulder range).
"""


@dataclass(frozen=True)
class SideSiteDrop:
    """A geom wrap that loses its side site.

    Attributes:
        tendon: Right-side tendon; the left one has suffix ``_l``.
        geom: Right-side wrap geom; the left one has suffix ``_l``.
        sidesite: myo_sim 0.3.0 side site of the right wrap (``_r`` -> ``_l``).
        jump_mm: Largest length jump on 256 random combined segments before.
    """

    tendon: str
    geom: str
    sidesite: str
    jump_mm: float

    def names(self, side: int) -> tuple[str, str, str]:
        """``(tendon, geom, sidesite)`` of the right (0) or left (1) side."""
        if side == 0:
            return self.tendon, self.geom, self.sidesite
        return self.tendon + "_l", self.geom + "_l", self.sidesite[:-2] + "_l"


SIDE_SITE_DROPS: tuple[SideSiteDrop, ...] = (
    SideSiteDrop(
        "s_glenohum_ligament",
        "LIGhh_s_ellipsoid_s_glenohum",
        "LIGhh_s_ellipsoid_s_glenohum_1_sidesite_r",
        16.0,
    ),
    SideSiteDrop(
        "m_glenohum_ligament",
        "LIGhh_mi_ellipsoid_m_glenohum",
        "LIGhh_mi_ellipsoid_m_glenohum_1_sidesite_r",
        10.1,
    ),
    SideSiteDrop(
        "i_glenohum_ligament",
        "LIGhh_mi_ellipsoid_i_glenohum",
        "LIGhh_mi_ellipsoid_i_glenohum_1_sidesite_r",
        0.0,
    ),
    SideSiteDrop(
        "coracohum_ligament",
        "LIGhh_s_ellipsoid_coracohum",
        "LIGhh_s_ellipsoid_coracohum_1_sidesite_r",
        0.0,
    ),
    SideSiteDrop(
        "BIClong_tendon",
        "BIClong_ellipsoid_BIClong",
        "BIClong_ellipsoid_BIClong_2_sidesite_r",
        20.2,
    ),
    SideSiteDrop(
        "DELT1_tendon",
        "DELT1hh_ellipsoid_DELT1",
        "DELT1hh_ellipsoid_DELT1_2_sidesite_r",
        18.6,
    ),
    SideSiteDrop(
        "TMAJ_tendon",
        "LAT_TMAJ2hh_sphere",
        "LAT_TMAJ2hh_sphere_TMAJ_2_sidesite_r",
        17.2,
    ),
    SideSiteDrop(
        "SUPSP_tendon",
        "SUPSP_ellipsoid_SUPSP",
        "SUPSP_ellipsoid_SUPSP_1_sidesite_r",
        3.6,
    ),
    SideSiteDrop(
        "LAT3_tendon",
        "delt2hum_cylinder",
        "LAT_TMAJ2hh_sphere_LAT3_2_sidesite_r",
        0.26,
    ),
)
"""Wraps whose side site flipped the path (MuJoCo 4.1, v2 with and without fingers).

Without a side site a wrap engages only where the straight segment crosses the
geom and takes the shorter way round: continuous unless an endpoint enters the
geom. Over 4000 random in-range arm poses the path is unchanged in 98.5-99.97 %
of them; where it differs the side-site path had gone the long way (2-20 mm
longer), and MoBL-ARMS (OpenSim) agrees with the new path in 96 % (BIClong) and
69 % (TMAJ) of those poses. The MoBL single-joint tables are unchanged. The
ligaments' length within the joint range differs in 0.05-0.1 % of poses (their
engagement angles are unchanged), and the passive-energy rollout, which leaves
the joint range, no longer jumps. ``i_glenohum`` and ``coracohum`` did not jump
in the sampled segments but use the same rule on the same sphere.
"""

WRAP_RADII: dict[str, tuple[float, float]] = {
    "DELT1hh_ellipsoid_DELT1": (0.029726, 0.0216),
}
"""Wrap sphere radii (suffix ``""``/``"_l"``): myo_sim's, then the new one [m].

``DELT1``'s scapular point ``DELT1-P3`` comes to 23.1 mm from the sphere centre
in range; the radius leaves 1.5 mm. Where the old sphere wrapped (7 % of random
arm poses) DELT1's length was 2.1 mm (median) / 10 mm (p95) off its MoBL-ARMS
offset; with the new radius 1.3 / 4.1 mm. The MoBL single-joint tables are
unchanged.
"""


@dataclass(frozen=True)
class PathEdit:
    """Insert a geom wrap after a site, or remove a geom wrap, in a tendon path.

    Attributes:
        tendons: ``(right, left)`` tendon names.
        geoms: ``(right, left)`` wrap geom names.
        after: ``(right, left)`` site the geom follows (``None`` for a removal).
        sidesites: ``(right, left)`` side sites of an inserted geom, or ``None``.
        fingers: The tendon is a finger muscle, absent when fingers are removed.
    """

    tendons: tuple[str, str]
    geoms: tuple[str, str]
    after: tuple[str, str] | None = None
    sidesites: tuple[str, str] | None = None
    fingers: bool = False

    @property
    def insert(self) -> bool:
        """Whether the edit inserts (else removes) the geom."""
        return self.after is not None


def _pair(right: str, left: str) -> tuple[str, str]:
    return right, left


PATH_EDITS: tuple[PathEdit, ...] = (
    PathEdit(
        _pair("psoas_r_tendon", "psoas_l_tendon"),
        _pair("PS_at_brim_wrap_r", "PS_at_brim_wrap_l"),
        _pair("psoas-P2_r", "psoas-P2_l"),
        _pair("PS_at_brim_site_psoas_r", "PS_at_brim_site_psoas_l"),
    ),
    PathEdit(
        _pair("rect_abd_r_tendon", "rect_abd_l_tendon"),
        _pair("Cylinder_abdomen", "Cylinder_abdomen"),
    ),
    PathEdit(
        _pair("RI2_tendon", "RI2_tendon_l"),
        _pair("2ndmcp_ellipsoid_wrap", "2ndmcp_ellipsoid_wrap_l"),
        fingers=True,
    ),
    PathEdit(
        _pair("FDS5_tendon", "FDS5_tendon_l"),
        _pair("5thmcp_ellipsoid_wrap", "5thmcp_ellipsoid_wrap_l"),
        _pair("FDS5-P5_r", "FDS5-P5_l"),
        _pair("5thmcp_ellipsoid_site_FDS5_side_r", "5thmcp_ellipsoid_site_FDS5_side_l"),
        fingers=True,
    ),
)
"""Tendon path edits of :func:`apply`, in the order applied."""

GLUTEUS_EDITS: tuple[PathEdit, ...] = tuple(
    PathEdit(
        _pair(f"glmax{k}_r_tendon", f"glmax{k}_l_tendon"),
        _pair(f"Gmax{k}_at_pelvis_wrap_r", f"Gmax{k}_at_pelvis_wrap_l"),
        _pair(f"glmax{k}-P2_r", f"glmax{k}-P2_l"),
        _pair(
            f"Gmax{k}_at_pelvis_site_glmax{k}_r", f"Gmax{k}_at_pelvis_site_glmax{k}_l"
        ),
    )
    for k in (1, 2)
)
"""Rajagopal's gluteus maximus wraps, for :func:`apply_opensim_hip_wraps` only."""

_TENDON_SKIP = frozenset(
    {"name", "path", "id", "signature", "default", "compiler", "info"}
)
_TENDON_ATTRS: tuple[str, ...] = tuple(
    a
    for a in dir(mujoco.MjsTendon)
    if not a.startswith("_") and a not in _TENDON_SKIP and not a.startswith("wrap_")
)

PathElement = tuple[int, str | None, str | None, float | None, float | None]


def tendon_path(tendon: Any) -> list[PathElement]:
    """``(type, target, sidesite, coef, divisor)`` of each element of a spec tendon's path."""
    out = []
    for w in tendon.path:
        out.append(
            (
                int(w.type),
                None if w.target is None else w.target.name,
                None if w.sidesite is None else w.sidesite.name,
                w.coef,
                w.divisor,
            )
        )
    return out


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"{msg}; myo_sim changed upstream, revisit wrapping.py")


Edit = Callable[[], None]


def _setter(obj: Any, attr: str, value: Any) -> Edit:
    def edit() -> None:
        setattr(obj, attr, value)

    return edit


def _close(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> bool:
    return bool(
        np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=_TOL)
    )


def _knee_centre(spec: mujoco.MjSpec) -> list[Edit]:
    edits = []
    for side, centre in (("r", KNEE_CENTER_R), ("l", mirror(KNEE_CENTER_R))):
        joints = [spec.joint(f"{j}_{side}") for j in KNEE_HINGES]
        for name, j in zip(KNEE_HINGES, joints):
            _require(j is not None, f"knee hinge {name}_{side} missing")
            _require(
                _close(j.pos, (0, 0, 0)) or _close(j.pos, centre),
                f"knee hinge {j.name} is at {list(j.pos)}, not the tibia origin",
            )
        edits += [_setter(j, "pos", list(centre)) for j in joints]
    return edits


def _patella(spec: mujoco.MjSpec) -> list[Edit]:
    edits = []
    for base, (old, new) in PATELLA_COEFFICIENTS.items():
        for side in ("r", "l"):
            eq = spec.equality(f"{base}_{side}")
            _require(eq is not None, f"equality {base}_{side} missing")
            coef = np.asarray(eq.data[:5], float)
            _require(
                _close(coef, old) or _close(coef, new),
                f"{eq.name} has polycoef {coef.tolist()}",
            )
            data = np.asarray(eq.data, float).copy()
            data[:5] = new
            edits.append(_setter(eq, "data", data))
    return edits


def _brim_cylinders(spec: mujoco.MjSpec) -> list[Edit]:
    edits = []
    for base, (radius, half) in BRIM_CYLINDERS.items():
        for side in ("r", "l"):
            g = spec.geom(f"{base}_{side}")
            _require(g is not None, f"geom {base}_{side} missing")
            sphere = int(g.type) == _GEOM_SPHERE and abs(g.size[0] - radius) < _TOL
            done = int(g.type) == _GEOM_CYLINDER and _close(g.size[:2], (radius, half))
            _require(
                sphere or done, f"{g.name} is type {int(g.type)} size {list(g.size)}"
            )
            edits.append(_setter(g, "type", mujoco.mjtGeom.mjGEOM_CYLINDER))
            edits.append(_setter(g, "size", [radius, half, 0.0]))
    return edits


def _side_sites(spec: mujoco.MjSpec) -> list[Edit]:
    edits = []
    for move in SIDE_SITES:
        for name, old, new in (
            (move.site, move.old, move.new),
            (move.site[:-2] + "_l", mirror(move.old), mirror(move.new)),
        ):
            s = spec.site(name)
            _require(s is not None, f"side site {name} missing")
            _require(
                _close(s.pos, old) or _close(s.pos, new),
                f"side site {name} is at {list(s.pos)}",
            )
            edits.append(_setter(s, "pos", list(new)))
    return edits


def _wrap_radii(spec: mujoco.MjSpec) -> list[Edit]:
    edits = []
    for base, (old, new) in WRAP_RADII.items():
        for name in (base, base + "_l"):
            g = spec.geom(name)
            _require(g is not None, f"geom {name} missing")
            _require(
                int(g.type) == _GEOM_SPHERE
                and min(abs(g.size[0] - old), abs(g.size[0] - new)) < _TOL,
                f"{name} is type {int(g.type)} size {list(g.size)}",
            )
            size = np.asarray(g.size, float).copy()
            size[0] = new
            edits.append(_setter(g, "size", size))
    return edits


def _path_points(spec: mujoco.MjSpec) -> list[Edit]:
    edits = []
    for name, (old, new) in PATH_POINTS.items():
        for site, o, n in (
            (name, old, new),
            (name[:-2] + "_l", mirror(old), mirror(new)),
        ):
            s = spec.site(site)
            _require(s is not None, f"path point {site} missing")
            _require(
                _close(s.pos, o) or _close(s.pos, n),
                f"path point {site} is at {list(s.pos)}",
            )
            edits.append(_setter(s, "pos", list(n)))
    return edits


def _side_site_drops(spec: mujoco.MjSpec) -> dict[str, list[PathElement]]:
    out = {}
    for drop in SIDE_SITE_DROPS:
        for side in (0, 1):
            tname, geom, site = drop.names(side)
            tendon = spec.tendon(tname)
            _require(tendon is not None, f"tendon {tname} missing")
            path = tendon_path(tendon)
            at = [
                k
                for k, w in enumerate(path)
                if w[0] in (_SPHERE, _CYLINDER) and w[1] == geom
            ]
            _require(len(at) == 1, f"{tname} does not wrap {geom} once")
            k = at[0]
            _require(
                path[k][2] in (site, None),
                f"{tname}: {geom} has side site {path[k][2]}, not {site}",
            )
            if path[k][2] is not None:
                path[k] = (path[k][0], geom, None, path[k][3], path[k][4])
                out[tname] = path
    return out


def _edited_path(
    spec: mujoco.MjSpec, edit: PathEdit, side: int
) -> list[PathElement] | None:
    """The new path of one side of *edit*, or ``None`` when it is already applied."""
    tendon = spec.tendon(edit.tendons[side])
    path = tendon_path(tendon)
    geom = edit.geoms[side]
    _require(spec.geom(geom) is not None, f"geom {geom} missing")
    at = [
        k for k, w in enumerate(path) if w[0] in (_SPHERE, _CYLINDER) and w[1] == geom
    ]
    if edit.after is None or edit.sidesites is None:
        return None if not at else path[: at[0]] + path[at[0] + 1 :]
    after, side_site = edit.after[side], edit.sidesites[side]
    sites = [k for k, w in enumerate(path) if w[0] == _SITE and w[1] == after]
    _require(len(sites) == 1, f"{tendon.name} has no site {after}")
    k = sites[0]
    if at:
        _require(
            at == [k + 1] and path[k + 1][2] == side_site,
            f"{tendon.name} already wraps {geom} elsewhere",
        )
        return None
    _require(
        path[k + 1][0] == _SITE, f"{tendon.name}: {after} is not followed by a site"
    )
    _require(spec.site(side_site) is not None, f"side site {side_site} missing")
    gtype = _SPHERE if int(spec.geom(geom).type) == _GEOM_SPHERE else _CYLINDER
    return path[: k + 1] + [(gtype, geom, side_site, None, None)] + path[k + 1 :]


def rewrite_tendon_paths(
    spec: mujoco.MjSpec, paths: dict[str, list[PathElement]]
) -> mujoco.MjSpec:
    """Replace the paths of the named tendons, keeping every tendon's order and attributes.

    MjSpec cannot insert or delete a single path element, so the first named
    tendon and every tendon after it are re-created in order with their
    attributes copied; actuators refer to tendons by name.

    Args:
        spec: Uncompiled spec, edited in place.
        paths: Tendon name -> new path, as :func:`tendon_path` returns it.

    Returns:
        *spec*.
    """
    if not paths:
        return spec
    tendons = list(spec.tendons)
    names = [t.name for t in tendons]
    first = min(names.index(n) for n in paths)
    saved = []
    for t in tendons[first:]:
        attrs = {}
        for a in _TENDON_ATTRS:
            v = getattr(t, a)
            attrs[a] = v.copy() if isinstance(v, np.ndarray) else v
        saved.append((t.name, attrs, paths.get(t.name, tendon_path(t))))
    for t in tendons[first:]:
        spec.delete(t)
    for name, attrs, path in saved:
        t = spec.add_tendon(name=name)
        for a, v in attrs.items():
            setattr(t, a, v)
        for wtype, target, side, coef, divisor in path:
            if wtype == _SITE:
                t.wrap_site(target)
            elif wtype in (_SPHERE, _CYLINDER):
                t.wrap_geom(target, side or "")
            elif wtype == int(mujoco.mjtWrap.mjWRAP_PULLEY):
                t.wrap_pulley(divisor)
            elif wtype == int(mujoco.mjtWrap.mjWRAP_JOINT):
                t.wrap_joint(target, coef)
            else:
                raise ValueError(f"tendon {name}: unsupported wrap type {wtype}")
    return spec


def _paths(
    spec: mujoco.MjSpec,
    cfg: FullbodyV2SpecConfig | None,
    edits: Sequence[PathEdit] = PATH_EDITS,
) -> dict[str, list[PathElement]]:
    out = {}
    fingers = cfg is not None and cfg.enable_fingers
    for edit in edits:
        present = [spec.tendon(n) is not None for n in edit.tendons]
        if edit.fingers and not any(present) and not fingers:
            continue
        _require(all(present), f"tendons {edit.tendons} missing")
        for side in (0, 1):
            new = _edited_path(spec, edit, side)
            if new is not None:
                out[edit.tendons[side]] = new
    return out


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Apply the P1.4 path edits to *spec* in place.

    All preconditions are checked before anything is edited. Idempotent: an
    element already in its edited state is left as it is. Finger edits are
    skipped when the finger muscles were removed (``enable_fingers=False``).

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config (``enable_fingers`` selects the finger edits).

    Returns:
        *spec*.

    Raises:
        ValueError: If an edited element is missing or not in the state
            myo_sim 0.3.0 ships (it changed upstream, so this pass needs
            revisiting).
    """
    paths = _paths(spec, cfg)
    drops = _side_site_drops(spec)
    _require(not set(paths) & set(drops), "a tendon is in two path edits")
    paths.update(drops)
    edits = (
        _knee_centre(spec)
        + _patella(spec)
        + _side_sites(spec)
        + _wrap_radii(spec)
        + _path_points(spec)
    )
    for edit in edits:
        edit()
    return rewrite_tendon_paths(spec, paths)


def apply_opensim_hip_wraps(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Rajagopal's hip wraps: ``Gmax1/Gmax2_at_pelvis`` and cylindrical pelvic-brim wraps.

    Not part of :func:`apply`. They bring ``glmax1/glmax2/iliacus/psoas`` to
    Rajagopal's moment arms (within 1 mm on every staged sweep instead of 34 mm),
    but the femoral insertion enters these cylinders in combined hip poses
    (``glmax1`` in 6 % of uniform random hip poses), where the path jumps by
    up to 18 mm, as it does in OpenSim (3.8 mm at hip flexion 30 deg, rotation
    -30.5 deg). myo_sim removed them for that reason.
    Apply after :func:`apply`; idempotent.

    Args:
        spec: Uncompiled spec, edited in place.

    Returns:
        *spec*.

    Raises:
        ValueError: If an edited element is not in its myo_sim 0.3.0 state.
    """
    paths = _paths(spec, None, GLUTEUS_EDITS)
    for edit in _brim_cylinders(spec):
        edit()
    return rewrite_tendon_paths(spec, paths)
