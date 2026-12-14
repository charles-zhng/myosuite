# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Trunk muscle paths at their measured distance from the lumbar spine (``fix_trunk_muscle_paths``, opt-in).

Christophy 2012's paths, which the native torso keeps, put the rectus abdominis
5.7 cm in front of the L4-L5 joint (a straight line from the pubis to the
ribs) and the erector spinae and multifidus 4.5 cm behind it, against 10.3 cm
and 5.9 cm measured by imaging (:mod:`myosuite.biomechanics.trunk_muscle_refs`).
They also put ``rect_abd_r`` left of the midline and ``rect_abd_l`` right of
it. This pass:

* **Rectus abdominis.** Mirrors both attachments to their own side and adds one
  via site per lumbar level, on the vertebra above the joint, at the joint's
  height and :data:`RA_ANTERIOR_M` in front of it (McGill 1988's L4/L5 centroid
  distance, which Kumar 1988's L3 and L5 values match), at the lateral offset of
  the original line. The path then bowstrings with the vertebrae, so its moment
  arm stays that distance at every level.
* **Erector spinae and multifidus** (``IL_*``, ``LTp*``, ``MF_*``). At each
  lumbar level :data:`ERECTOR_POSTERIOR_M` (Jorgensen 2003, men) is the measured
  distance of the erector-plus-multifidus centroid behind the disc; the level's
  offset is that minus the peak-force-weighted mean of the source paths there.
  Each fascicle's sites on the lumbar vertebrae and the sacrum (attachments
  included; rib and thoracic attachments stay) move back, and a via site is
  added where the fascicle crosses a level's plane more than
  :data:`VIA_MIN_GAP_M` from its other path points, before and after the fit
  (:func:`close_vias`). The posterior offsets are
  fitted per fascicle (:func:`refine_erector`) so that its arm at every lumbar
  level it crosses is its source arm plus that level's offset: the
  arrangement of the fascicles relative to each other is the source's. The
  lumbar wraps of a changed fascicle are dropped (the vias replace them); a
  wrap above L1-L2 and beyond all of them, the chest wrap of the upper
  longissimus slips, stays.
* **Operating lengths.** Each changed muscle's tendon length is solved so that
  its normalized fibre length at ``qpos0`` (upright neutral spine) is the
  cadaver neutral-posture sarcomere length over the optimal one
  (:data:`NEUTRAL_LNORM`). The rectus keeps its present value, which lies
  between Delp 2001's and Brown 2011's.
* **Obliques.** Optimal fibre length is Brown 2011's dissected value
  (:data:`OBLIQUE_FIBRE_M`); where the source path is too short to hold it at
  the neutral fibre length (the external oblique), the fibre takes the whole
  path and the tendon length is zero. Paths are unchanged.

Peak forces and curve shapes are unchanged. The site positions, paths and
parameters are in :data:`TABLE_FILE`, which :func:`derive_table` writes from the
rigid build (``scripts/fullbody_v2/trunk_muscle_paths.py``; every body shares its
trunk geometry); the length ranges are the union over it and its flexible-spine
build.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.opensim_params import DATA_DIR

TABLE_FILE = DATA_DIR / "trunk_muscle_paths.json"
"""Sites, path insertions and muscle parameters written by :func:`derive_table`."""

LEVELS: tuple[str, ...] = ("L1_L2", "L2_L3", "L3_L4", "L4_L5", "L5_S1")
LEVEL_BODY: Mapping[str, str] = {
    "L1_L2": "lumbar1",
    "L2_L3": "lumbar2",
    "L3_L4": "lumbar3",
    "L4_L5": "lumbar4",
    "L5_S1": "lumbar5",
}
"""Vertebra carrying each level's hinges (the joint sits at its origin)."""

_RANK = {"lumbar5": 1, "Abdomen": 1, "lumbar4": 2, "lumbar3": 3, "lumbar2": 4}
_RANK.update({"lumbar1": 5, "torso": 6, "thorax_lower": 6})

RA_ANTERIOR_M = 0.1028
"""Rectus abdominis centroid in front of the disc centre at L4/L5: McGill, Patt
& Norman 1988 (J Biomech 21:329; 13 men, CT, supine) 10.28 +/- 2.07 cm. Kumar
1988 (Clin Biomech 3:137; CT) gives 10.4 +/- 2.8 at L3 and 10.6 +/- 2.8
cm at L5 (as tabulated by Jorgensen et al. 2005, Table 2), so one value is used
at every level."""

ERECTOR_POSTERIOR_M: Mapping[str, float] = {
    "L1_L2": 0.0526,
    "L2_L3": 0.0546,
    "L3_L4": 0.0574,
    "L4_L5": 0.0590,
    "L5_S1": 0.0640,
}
"""Centroid of the erector muscle mass (longissimus, iliocostalis, multifidus)
behind the disc centroid, neutral posture: Jorgensen, Marras, Gupta & Waters
2003 (Spine J 3:363; 12 men, MRI parallel to each disc), Table 3. SDs 4.4, 4.2,
3.4, 4.4, 4.3 mm. McGill 1988 gives 5.90 +/- 0.52 cm at L4/L5."""

ERECTOR_LEVELS: tuple[str, ...] = LEVELS
"""Levels where the erector paths are moved."""

ERECTOR_MAX_SHIFT_M = 0.04
"""Largest posterior offset of one site from its source position."""

LENGTH_WEIGHT = 0.5
"""Weight of a fascicle's path-length change against its arm errors in
:func:`refine_erector`."""

VIA_MIN_GAP_M = 0.02
"""No via site closer than this to a source path point: the nearby site moves
instead (a via next to it would only kink the path)."""

VIA_SWEEP_GAP_M = 0.003
"""No via site closer than this to a neighbouring path site anywhere in the
trunk joint sweeps. Only one fascicle pair's lumbar-4 via came closer (1.5 mm
from its sacral origin, a 6 mm moment-arm jump); the next closest is 5.4 mm."""

SITE_LEVEL: Mapping[str, str] = {
    **{b: lv for lv, b in LEVEL_BODY.items()},
    "sacrum": "L5_S1",
}
"""Level whose offset an erector site on each body takes."""

ERECTOR_PATTERN = r"^(IL_|LTp|MF_).*_[rl]$"
RA_PATTERN = r"^rect_abd_[rl]$"

NEUTRAL_LNORM: Mapping[str, float] = {
    "EO": 3.18 / 2.70,
    "IO": 2.61 / 2.70,
    "IL": 2.37 / 2.80,
    "LTp": 2.31 / 2.80,
    "MF": 2.27 / 2.70,
}
"""Normalized fibre length at the neutral spine: cadaver sarcomere length over the
optimal one used by each source. Obliques: Brown, Ward, Cook & Lieber 2011
(Spine 36:355; 11 cadavers; 3.18 +/- 0.37 and 2.61 +/- 0.21 um over 2.70 um).
Iliocostalis lumborum and longissimus thoracis: Delp et al. 2001 (J Biomech
34:371; 2.37 +/- 0.17 and 2.31 +/- 0.17 um over 2.80 um). Multifidus: Ward et
al. 2009 (JBJS 91:176; 8 cadavers; 2.27 +/- 0.06 (SE) um over 2.70 um)."""

OBLIQUE_FIBRE_M: Mapping[str, float] = {"EO": 0.146, "IO": 0.078}
"""Optimal fascicle length, Brown et al. 2011: external oblique 14.6 +/- 3.3 cm,
internal oblique 7.8 +/- 1.3 cm (SD from the SEM)."""

RANGE_MARGIN = 0.02
"""Fraction of the swept span added on each side of ``lengthrange`` (as
:data:`~myosuite.core.fullbody_v2.muscle_params.RANGE_MARGIN`)."""

_SITE = int(mujoco.mjtWrap.mjWRAP_SITE)
_GEOMS = (int(mujoco.mjtWrap.mjWRAP_CYLINDER), int(mujoco.mjtWrap.mjWRAP_SPHERE))


def muscle_family(name: str) -> str | None:
    """``"RA"``, ``"EO"``, ``"IO"``, ``"IL"``, ``"LTp"``, ``"MF"`` or ``None``."""
    for fam, pat in (
        ("RA", RA_PATTERN),
        ("EO", r"^EO\d_[rl]$"),
        ("IO", r"^IO\d_[rl]$"),
        ("IL", r"^IL_.*_[rl]$"),
        ("LTp", r"^LTp.*_[rl]$"),
        ("MF", r"^MF_.*_[rl]$"),
    ):
        if re.match(pat, name):
            return fam
    return None


def load_table(path: Path = TABLE_FILE) -> dict[str, Any]:
    """The table :func:`derive_table` wrote."""
    return json.loads(Path(path).read_text())


def _actuator_tendons(spec: mujoco.MjSpec) -> dict[str, str]:
    return {a.name: a.target for a in spec.actuators}


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Move the trunk muscle sites, insert the via sites and set the muscle parameters.

    Runs after ``muscle_params`` and before scaling. The changed muscles' optimal
    fibre length, tendon length and length range are set absolutely (peak force
    and curve shapes are kept), so the pass also applies without
    ``enable_muscle_params``. Idempotent.

    Args:
        spec: Uncompiled full-body spec.
        cfg: Builder config (unused: the table is fixed).

    Returns:
        *spec*.

    Raises:
        ValueError: If a site, tendon or actuator of the table is missing.
    """
    del cfg
    return apply_table(spec, load_table())


def mirrored_positions(
    sites: Mapping[str, Mapping[str, Any]], key: str
) -> dict[str, np.ndarray]:
    """Site positions of a table section, each left site the mirror of its right one.

    Every site of the table lies on a midline body, whose local ``z`` is normal to
    the sagittal plane, so a left position is the right one with ``z`` negated.

    Raises:
        ValueError: If a left site has no right partner on the same body.
    """
    from myosuite.core.fullbody_v2.symmetry import MIRROR  # noqa: PLC0415

    out = {}
    for name, s in sites.items():
        if name.endswith("_l"):
            right = sites.get(name[:-2] + "_r")
            if right is None or right["body"] != s["body"]:
                raise ValueError(f"fix_trunk_muscle_paths: {name} has no right partner")
            out[name] = MIRROR @ np.asarray(right[key], dtype=float)
        else:
            out[name] = np.asarray(s[key], dtype=float)
    return out


def apply_table(spec: mujoco.MjSpec, table: Mapping[str, Any]) -> mujoco.MjSpec:
    """Apply *table* (:func:`load_table`'s layout) to *spec* in place."""
    from myosuite.core.fullbody_v2.wrapping import (  # noqa: PLC0415
        rewrite_tendon_paths,
        tendon_path,
    )

    moved = mirrored_positions(table["moved_sites"], "new_pos")
    for name, pos in moved.items():
        site = spec.site(name)
        if site is None:
            raise ValueError(f"fix_trunk_muscle_paths: site {name} missing")
        site.pos = pos
    new = mirrored_positions(table["new_sites"], "pos")
    for name, s in table["new_sites"].items():
        if spec.site(name) is None:
            spec.body(s["body"]).add_site(name=name, pos=new[name], group=3)
    tendons = _actuator_tendons(spec)
    paths = {}
    for muscle, edit in table["paths"].items():
        tendon = spec.tendon(tendons[muscle])
        if tendon is None:
            raise ValueError(f"fix_trunk_muscle_paths: tendon of {muscle} missing")
        path = tendon_path(tendon)
        have = {w[1] for w in path if w[0] == _SITE}
        todo = [i for i in edit["vias"] if i["site"] not in have]
        if not todo:
            continue
        drop = set(edit["drop_wraps"])
        path = [w for w in path if not (w[0] in _GEOMS and w[1] in drop)]
        for ins in todo:
            at = [k for k, w in enumerate(path) if w[1] == ins["before"]]
            if len(at) != 1:
                raise ValueError(f"{muscle}: no single path element {ins['before']}")
            path.insert(at[0], (_SITE, ins["site"], None, None, None))
        paths[tendon.name] = path
    rewrite_tendon_paths(spec, paths)
    acts = {a.name: a for a in spec.actuators}
    for name, p in table["muscles"].items():
        act = acts[name]
        r0 = (p["lr_min"] - p["l_tendon"]) / p["l_opt"]
        r1 = (p["lr_max"] - p["l_tendon"]) / p["l_opt"]
        act.gainprm[0:2] = [r0, r1]
        act.biasprm[0:2] = [r0, r1]
        act.lengthrange = [p["lr_min"], p["lr_max"]]
    return spec


# --- generation -------------------------------------------------------------------


def _rank(model: mujoco.MjModel, body: int) -> int:
    while body > 0:
        name = model.body(body).name
        if name in _RANK:
            return _RANK[name]
        body = int(model.body_parentid[body])
    return 0


def path_elements(model: mujoco.MjModel, tendon: int) -> list[tuple[int, int]]:
    """``(wrap type, object id)`` of every element of *tendon*'s path."""
    adr, num = model.tendon_adr[tendon], model.tendon_num[tendon]
    return [
        (int(model.wrap_type[w]), int(model.wrap_objid[w]))
        for w in range(adr, adr + num)
    ]


def path_polyline(
    model: mujoco.MjModel, data: mujoco.MjData, tendon: int
) -> np.ndarray:
    """World points of *tendon*'s wrapped path ``(n, 3)`` in *data*."""
    del model
    adr, num = data.ten_wrapadr[tendon], data.ten_wrapnum[tendon]
    return data.wrap_xpos.reshape(-1, 3)[adr : adr + num].copy()


def plane_crossing(
    poly: np.ndarray, origin: np.ndarray, normal: np.ndarray
) -> np.ndarray | None:
    """First point where polyline *poly* crosses the plane through *origin* normal
    to *normal* (``None`` if it does not)."""
    h = (poly - origin) @ normal
    for k in range(len(h) - 1):
        if h[k] == 0.0:
            return poly[k]
        if h[k] * h[k + 1] < 0.0:
            t = h[k] / (h[k] - h[k + 1])
            return poly[k] + t * (poly[k + 1] - poly[k])
    return None


def _side_sign(name: str) -> float:
    return 1.0 if name.endswith("_r") else -1.0


def derive_paths(
    model: mujoco.MjModel, skip: frozenset[str] = frozenset()
) -> dict[str, Any]:
    """New and moved sites and path insertions on a compiled build without the pass.

    Args:
        model: Compiled build without the pass.
        skip: Via site names not to add (see :func:`close_vias`).
    """
    from myosuite.biomechanics.trunk_muscle_refs import (  # noqa: PLC0415
        crossing_mask,
        group_arm,
        level_moment_arms,
    )

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    arms = level_moment_arms(model)
    level_frame = {}
    for lv in LEVELS:
        b = model.body(LEVEL_BODY[lv]).id
        level_frame[lv] = (b, data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy())
    shift = {}
    for lv in ERECTOR_LEVELS:
        mean = group_arm(
            model, arms[lv]["FE"], r"^(IL_|LTp|MF_).*_r$", crossing_mask(arms[lv])
        )
        shift[lv] = ERECTOR_POSTERIOR_M[lv] - mean
    users = np.zeros(model.nsite, dtype=int)
    for t in range(model.ntendon):
        for typ, oid in path_elements(model, t):
            if typ == _SITE:
                users[oid] += 1
    new_sites: dict[str, Any] = {}
    moved: dict[str, Any] = {}
    edits: dict[str, dict[str, list]] = {}
    for a in range(model.nu):
        name = model.actuator(a).name
        fam = muscle_family(name)
        if fam not in ("RA", "IL", "LTp", "MF"):
            continue
        tendon = int(model.actuator_trnid[a, 0])
        elements = path_elements(model, tendon)
        site_at = [k for k, (t, _) in enumerate(elements) if t == _SITE]
        sites = [elements[k][1] for k in site_at]
        ranks = [_rank(model, int(model.site_bodyid[s])) for s in sites]
        poly = path_polyline(model, data, tendon)
        base, side = name[:-2], name[-1]
        ins: list[dict[str, str]] = []
        ins_pair: list[int] = []
        drop: list[str] = []
        planes: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        levels = LEVELS if fam == "RA" else ERECTOR_LEVELS
        if fam == "RA":
            sign = _side_sign(name)
            for s in (sites[0], sites[-1]):
                p = model.site_pos[s].copy()
                if np.sign(p[2]) != sign:
                    p[2] = -p[2]
                    moved[model.site(s).name] = {
                        "body": model.body(model.site_bodyid[s]).name,
                        "old_pos": model.site_pos[s].tolist(),
                        "new_pos": p.tolist(),
                    }
        lo_first = ranks[0] <= ranks[-1]
        order = levels[::-1] if lo_first else levels
        for lv in order:
            b, origin, rot = level_frame[lv]
            r = _rank(model, b)
            pair = None
            for k in range(len(sites) - 1):
                lo, hi = sorted((ranks[k], ranks[k + 1]))
                if lo < r <= hi:
                    pair = k
                    break
            if pair is None:
                continue
            x = plane_crossing(poly, origin, rot[:, 1])
            if x is None:
                continue
            if fam != "RA" and np.min(np.linalg.norm(poly - x, axis=1)) < VIA_MIN_GAP_M:
                continue
            local = rot.T @ (x - origin)
            site = f"{base}_{lv}_via_{side}"
            if site in skip:
                continue
            if fam == "RA":
                local = np.array([RA_ANTERIOR_M, 0.0, abs(local[2]) * _side_sign(name)])
                new_sites[site] = {"body": model.body(b).name, "pos": local.tolist()}
            else:
                new_sites[site] = {
                    "body": model.body(b).name,
                    "pos": (local - np.array([shift[lv], 0.0, 0.0])).tolist(),
                    "crossing": local.tolist(),
                    "level": lv,
                    "muscle": name,
                }
                planes.setdefault(pair, []).append((origin, rot[:, 1]))
            ins.append({"site": site, "before": model.site(sites[pair + 1]).name})
            ins_pair.append(pair)
        # A wrap between two bracket sites stays if it lies above L1-L2 and beyond
        # every new via (the chest wrap), and the vias go before it; a lumbar wrap
        # is dropped (the vias replace it; kept, it engages abruptly in flexion).
        _, o12, rot12 = level_frame["L1_L2"]
        for pair, pl in planes.items():
            far = data.site_xpos[sites[pair + 1]]
            keep = []
            for k in range(site_at[pair] + 1, site_at[pair + 1]):
                g = elements[k][1]
                gx = data.geom_xpos[g]
                thoracic = (gx - o12) @ rot12[:, 1] > 0.0
                if thoracic and all(
                    ((gx - o) @ n) * ((far - o) @ n) > 0.0 for o, n in pl
                ):
                    keep.append(model.geom(g).name)
                else:
                    drop.append(model.geom(g).name)
            for i, ip in zip(ins, ins_pair, strict=True):
                if keep and ip == pair:
                    i["before"] = keep[0]
        # A wrap dropped from one site pair is dropped from the whole path.
        for i, ip in zip(ins, ins_pair, strict=True):
            if i["before"] in drop:
                i["before"] = model.site(sites[ip + 1]).name
        if fam != "RA":
            for s in sites:
                bname = model.body(model.site_bodyid[s]).name
                site_lv = SITE_LEVEL.get(bname)
                if site_lv is None or site_lv not in shift or users[s] > 1:
                    continue
                p = model.site_pos[s].copy()
                p[0] -= shift[site_lv]
                moved[model.site(s).name] = {
                    "body": bname,
                    "old_pos": model.site_pos[s].tolist(),
                    "new_pos": p.tolist(),
                    "level": site_lv,
                    "muscle": name,
                }
        edits[name] = {"vias": ins, "drop_wraps": sorted(set(drop))}
    return {
        "erector_shift_m": shift,
        "new_sites": new_sites,
        "moved_sites": moved,
        "paths": edits,
    }


def refine_erector(
    model: mujoco.MjModel,
    table: dict[str, Any],
    source_arms: Mapping[str, Mapping[str, np.ndarray]],
    source_length: np.ndarray,
    n_iter: int = 8,
    reg: float = 0.05,
    length_weight: float = LENGTH_WEIGHT,
) -> dict[str, Any]:
    """Place each erector fascicle's via sites so that its flexion moment arm at every
    level it crosses is its source arm plus that level's offset.

    The offset is :data:`ERECTOR_POSTERIOR_M` minus the source group's
    peak-force-weighted arm. Moving one site tilts the fascicle's segments, so
    its arms change by less than the site moves; the posterior offsets of one
    fascicle's moved and via sites (in ``[0, ERECTOR_MAX_SHIFT_M]`` from the
    source position or crossing) are fitted by damped Gauss-Newton on *model*'s
    compiled site positions, regularized by *reg* towards the level offsets,
    with the change of its path length at ``qpos0`` as a further residual
    weighted by *length_weight* (the fascicle is moved, not reshaped). One
    fascicle's sites change only its own arms, so the fits are independent;
    a fascicle that crosses no lumbar level keeps its sites.

    Args:
        model: Compiled build with :func:`derive_paths`'s sites (edited in place).
        table: :func:`derive_paths` output, updated in place.
        source_arms: :func:`~myosuite.biomechanics.trunk_muscle_refs.level_moment_arms` of the build without the pass.
        source_length: Actuator lengths ``(nu,)`` at ``qpos0`` without the pass.
        n_iter: Gauss-Newton iterations.
        reg: Weight of the offsets' pull towards the level offsets.
        length_weight: Weight of the path-length change.

    Returns:
        *table*, with each fitted site's ``offset_m``, ``residual_m`` (largest
        arm error of its fascicle) and ``length_change_m``.
    """
    from myosuite.biomechanics.trunk_muscle_refs import crossing_mask  # noqa: PLC0415
    from myosuite.core.fullbody_v2.anatomy_spine import level_joint  # noqa: PLC0415

    data = mujoco.MjData(model)
    delta = table["erector_shift_m"]
    act = {model.actuator(a).name: a for a in range(model.nu)}
    dofs = np.array(
        [model.jnt_dofadr[model.joint(level_joint(lv, "FE")).id] for lv in LEVELS]
    )
    # Fit variables: (table entry, source position, position key) per fascicle.
    by_muscle: dict[str, list[tuple[dict, np.ndarray, str, str]]] = {}
    for k, v in table["moved_sites"].items():
        if "muscle" in v:
            by_muscle.setdefault(v["muscle"], []).append(
                (v, np.asarray(v["old_pos"]), "new_pos", k)
            )
    for k, v in table["new_sites"].items():
        if "crossing" in v:
            by_muscle.setdefault(v["muscle"], []).append(
                (v, np.asarray(v["crossing"]), "pos", k)
            )

    def arms(a: int) -> np.ndarray:
        mujoco.mj_fwdPosition(model, data)
        row = np.zeros(model.nv)
        adr, nnz = data.moment_rowadr[a], data.moment_rownnz[a]
        row[data.moment_colind[adr : adr + nnz]] = data.actuator_moment[adr : adr + nnz]
        return -row[dofs]

    for muscle, items in by_muscle.items():
        a = act[muscle]
        sids = [model.site(k).id for *_, k in items]
        cross = np.array([crossing_mask(source_arms[lv])[a] for lv in LEVELS])
        if not cross.any():
            for _, b, _, k in items:
                model.site_pos[model.site(k).id] = b
                table["moved_sites"].pop(k, None)
            continue
        want = np.array([source_arms[lv]["FE"][a] + delta[lv] for lv in LEVELS])[cross]
        base = np.array([b for _, b, _, _ in items])
        o0 = np.array([delta[v["level"]] for v, *_ in items])

        def resid(o: np.ndarray) -> np.ndarray:
            model.site_pos[sids] = base - np.outer(o, [1.0, 0.0, 0.0])
            arm = arms(a)[cross] - want
            dl = data.actuator_length[a] - source_length[a]
            return np.append(arm, length_weight * dl)

        o = o0.copy()
        for _ in range(n_iter):
            r = resid(o)
            jac = np.empty((r.size, o.size))
            for j in range(o.size):
                step = o.copy()
                step[j] += 1e-4
                jac[:, j] = (resid(step) - r) / 1e-4
            lhs = jac.T @ jac + reg * np.eye(o.size)
            rhs = -(jac.T @ r + reg * (o - o0))
            o = np.clip(o + np.linalg.solve(lhs, rhs), 0.0, ERECTOR_MAX_SHIFT_M)
        r = resid(o)
        for (v, _, key, k), ok in zip(items, o, strict=True):
            v["offset_m"] = float(ok)
            v["residual_m"] = float(np.abs(r[:-1]).max())
            v["length_change_m"] = float(r[-1] / length_weight)
            v[key] = model.site_pos[model.site(k).id].tolist()
    return table


def close_vias(model: mujoco.MjModel, table: Mapping[str, Any]) -> set[str]:
    """Erector via sites too close to a neighbouring path site on the fitted *model*.

    Too close is under :data:`VIA_MIN_GAP_M` at ``qpos0`` (the fit moves the
    sites, so :func:`derive_paths`'s rule is checked again), or under
    :data:`VIA_SWEEP_GAP_M` anywhere in the coupled sweeps of the trunk joints:
    a via on a lumbar vertebra that reaches a sacral attachment swings across
    it, a moment-arm kink.
    """
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    vias = {k for k, v in table["new_sites"].items() if "crossing" in v}
    pairs = []
    for t in range(model.ntendon):
        sites = [o for typ, o in path_elements(model, t) if typ == _SITE]
        for s0, s1 in zip(sites[:-1], sites[1:], strict=True):
            if {model.site(s0).name, model.site(s1).name} & vias:
                pairs.append((s0, s1))
    ids = np.array(pairs).reshape(-1, 2)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gap = np.linalg.norm(data.site_xpos[ids[:, 0]] - data.site_xpos[ids[:, 1]], axis=1)
    close = gap < VIA_MIN_GAP_M
    probe = fp.KinematicProbe(model)
    q0 = probe.default_qpos()
    for jn in ("flex_extension", "lat_bending", "axial_rotation"):
        j = model.joint(jn).id
        lo, hi = fp.joint_sweep_range(model, j)
        for q in np.linspace(lo, hi, 61):
            fp.sweep_tendons(probe, q0, j, np.array([q]))
            xp = probe.data.site_xpos
            close |= (
                np.linalg.norm(xp[ids[:, 0]] - xp[ids[:, 1]], axis=1) < VIA_SWEEP_GAP_M
            )
    return {
        n
        for (s0, s1) in ids[close]
        for n in (model.site(s0).name, model.site(s1).name)
        if n in vias
    }


def normalized_fibre_length(model: mujoco.MjModel) -> np.ndarray:
    """``(L - LT) / L0`` ``(nu,)`` at ``qpos0`` from the native gain parameters."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lr = model.actuator_lengthrange
    r0, r1 = model.actuator_gainprm[:, 0], model.actuator_gainprm[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        l_opt = (lr[:, 1] - lr[:, 0]) / (r1 - r0)
        return (data.actuator_length - (lr[:, 0] - r0 * l_opt)) / l_opt


def solve_parameters(
    model: mujoco.MjModel,
    ranges: Sequence[tuple[np.ndarray, np.ndarray]],
    source_lnorm: np.ndarray,
    changed: set[str],
) -> dict[str, dict[str, Any]]:
    """Optimal fibre length, tendon length and length range of every changed muscle.

    Args:
        model: Compiled build with the new paths (its native parameters still
            the ``muscle_params`` table's).
        ranges: ``(lo, hi)`` path-length bounds ``(nu,)`` of each build swept.
        source_lnorm: :func:`normalized_fibre_length` of the build without the
            pass (kept for the rectus).
        changed: Muscles whose path or sites the pass changes (the obliques are
            always included).

    Returns:
        ``{actuator: {l_opt, l_tendon, lr_min, lr_max, lnorm0, rule}}``.
    """
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lo = np.min([r[0] for r in ranges], axis=0)
    hi = np.max([r[1] for r in ranges], axis=0)
    out = {}
    for a in range(model.nu):
        name = model.actuator(a).name
        fam = muscle_family(name)
        if fam is None or (fam not in OBLIQUE_FIBRE_M and name not in changed):
            continue
        lr = model.actuator_lengthrange[a]
        r0, r1 = model.actuator_gainprm[a, 0:2]
        l_opt = float((lr[1] - lr[0]) / (r1 - r0))
        length = float(data.actuator_length[a])
        if fam == "RA":
            lnorm = float(source_lnorm[a])
            rule = "keep_lnorm0"
        else:
            lnorm = NEUTRAL_LNORM[fam]
            rule = "measured_lnorm0"
        if fam in OBLIQUE_FIBRE_M:
            l_opt = min(OBLIQUE_FIBRE_M[fam], length / lnorm)
            rule = "measured_fibre" if l_opt == OBLIQUE_FIBRE_M[fam] else "path_fibre"
        l_tendon = max(length - lnorm * l_opt, 0.0)
        if l_tendon == 0.0 and rule == "measured_lnorm0":
            # Path shorter than the fibre at its measured length: no tendon.
            rule = "path_short"
        span = hi[a] - lo[a]
        out[name] = {
            "l_opt": l_opt,
            "l_tendon": l_tendon,
            "lr_min": float(lo[a] - RANGE_MARGIN * span),
            "lr_max": float(hi[a] + RANGE_MARGIN * span),
            "lnorm0": (length - l_tendon) / l_opt,
            "rule": rule,
        }
    # Mirror pairs share one set: the right side's, over both sides' swept range.
    for name in [n for n in out if n.endswith("_r")]:
        left = name[:-2] + "_l"
        if left in out:
            r, lft = out[name], out[left]
            r["lr_min"] = min(float(r["lr_min"]), float(lft["lr_min"]))  # type: ignore[arg-type]
            r["lr_max"] = max(float(r["lr_max"]), float(lft["lr_max"]))  # type: ignore[arg-type]
            out[left] = dict(r)
    return out


def derive_table(n_random: int = 2000) -> dict[str, Any]:
    """Derive :data:`TABLE_FILE`'s contents from the rigid build.

    Args:
        n_random: Random poses of each length-range sweep.

    Returns:
        The table (``write_table`` stores it).
    """
    from myosuite.biomechanics.trunk_muscle_refs import level_moment_arms  # noqa: PLC0415
    from myosuite.core.fullbody_v2.builder import (  # noqa: PLC0415
        build_fullbody_v2_spec,
        unscaled_config,
    )
    from myosuite.core.fullbody_v2.muscle_params import (  # noqa: PLC0415
        path_length_ranges,
    )

    base = unscaled_config(FullbodyV2SpecConfig.rigid())
    model = build_fullbody_v2_spec(base).copy().compile()
    src = mujoco.MjData(model)
    mujoco.mj_forward(model, src)
    # Refit without any via the fit brought too close to a neighbouring site.
    skip: frozenset[str] = frozenset()
    while True:
        table = derive_paths(model, skip)
        edited = _apply_paths(build_fullbody_v2_spec(base), table).copy().compile()
        refine_erector(
            edited, table, level_moment_arms(model), src.actuator_length.copy()
        )
        close = close_vias(edited, table)
        if not close:
            break
        skip |= close
    for section, key in (("moved_sites", "new_pos"), ("new_sites", "pos")):
        for name, pos in mirrored_positions(table[section], key).items():
            table[section][name][key] = pos.tolist()
    ranges = []
    built = None
    for cfg in (base, dataclasses.replace(base, enable_flexible_spine=True)):
        spec = _apply_paths(build_fullbody_v2_spec(cfg), table)
        m = spec.copy().compile()
        if built is None:
            built = m
        acts = list(range(m.nu))
        ranges.append(path_length_ranges(m, acts, n_random=n_random))
    changed = {m for m, e in table["paths"].items() if e["vias"]}
    changed |= {v["muscle"] for v in table["moved_sites"].values() if "muscle" in v}
    changed |= {
        model.actuator(a).name
        for a in range(model.nu)
        if muscle_family(model.actuator(a).name) == "RA"
    }
    table["muscles"] = solve_parameters(
        built, ranges, normalized_fibre_length(model), changed
    )
    table["meta"] = {
        "generator": "myosuite.core.fullbody_v2.trunk_muscles.derive_table",
        "builds": "rigid(); enable_flexible_spine=True",
        "n_random": n_random,
        "mujoco": mujoco.__version__,
    }
    return table


def _apply_paths(spec: mujoco.MjSpec, table: Mapping[str, Any]) -> mujoco.MjSpec:
    """:func:`apply_table` without the parameters (for the sweeps)."""
    return apply_table(spec, {**table, "muscles": {}})


def write_table(table: Mapping[str, Any], path: Path = TABLE_FILE) -> None:
    """Write *table* as indented JSON."""
    Path(path).write_text(json.dumps(table, indent=1) + "\n")
