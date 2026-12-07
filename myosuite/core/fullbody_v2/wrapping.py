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
   so they are left to :func:`apply_opensim_hip_wraps`.
4. **Side sites under the MuJoCo 4.0 rule.** ``SUP``, ``TMAJ`` and ``LAT2``
   took a different path on 4.x than on MuJoCo 3 (the path their
   ``lengthrange`` was calibrated on); ``LAT1``/``LAT3`` snapped off their
   cylinder in combined shoulder motions. Each side site is turned about its
   geom axis to the middle of the angles that fix it (:data:`SIDE_SITES`).
5. **Continuity.** ``rect_abd`` and (with fingers) ``RI2`` lose a wrap whose
   endpoint enters the geom, the only place it acts, which made their length
   jump; ``FDS5`` (with fingers) gets back its metacarpal-head wrap.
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
        "TMAJ_LAThum_cylinder_TMAJ_1_sidesite_r",
        "TMAJ_LAThum_cylinder",
        (0.0707, 0.0257, 0.0645),
        (-0.03975751, 0.03323625, 0.07847214),
        36.5,
        (-22.0, 95.0),
        "mujoco3",
    ),
    SideSiteMove(
        "TMAJ_LAThum_cylinder_LAT2_1_sidesite_r",
        "TMAJ_LAThum_cylinder",
        (0.0707, 0.0257, 0.0645),
        (-0.03283645, 0.03290892, 0.08175875),
        32.0,
        (-31.0, 95.0),
        "mujoco3",
    ),
    SideSiteMove(
        "LAT_TMAJ2hh_sphere_LAT3_2_sidesite_r",
        "delt2hum_cylinder",
        (-0.014069, -0.0219399, -0.00787017),
        (-0.01025885, -0.02212791, -0.01352355),
        -139.0,
        (-145.0, -132.5),
        "continuity",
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

SUP snapped off its cylinder at ``pro_sup`` 1.18 rad (28.5 mm); TMAJ and LAT2
wrapped their humeral cylinder the other way, 14.8 / 12.8 mm shorter in every
pose, below their ``lengthrange``. LAT3 and LAT1 snapped off ``delt2hum_cylinder``
in combined shoulder motions (their insertion crossed the ray opposite the side
site), in 14 and 2 of 150 random segments.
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
    edits = _knee_centre(spec) + _patella(spec) + _side_sites(spec)
    for edit in edits:
        edit()
    return rewrite_tendon_paths(spec, paths)


def apply_opensim_hip_wraps(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Rajagopal's hip wraps: ``Gmax1/Gmax2_at_pelvis`` and cylindrical pelvic-brim wraps.

    Not part of :func:`apply`. They bring ``glmax1/glmax2/iliacus/psoas`` to
    Rajagopal's moment arms (within 1 mm on every staged sweep instead of 34 mm),
    but the femoral insertion enters these cylinders in combined hip poses
    (``glmax1`` in 6 % of uniform random hip poses), where the path jumps by
    up to 18 mm, as it does in OpenSim. myo_sim removed them for that reason.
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
