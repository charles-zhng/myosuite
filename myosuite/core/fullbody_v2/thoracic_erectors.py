# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Erector spinae paths at their measured distance behind the thoracic discs (``fix_thoracic_erector_paths``, opt-in).

With ``enable_thoracic_spine`` every thoracic level is a joint, but Christophy
2012's erector paths (``IL_*``, ``LTp*``) run as chords across the kyphosis: the
longissimus slips to T1-T5 go straight from the lumbar spine over the chest wrap
to their insertions, and the other fascicles' thoracic path points lie 2.5-3.5 cm
behind the discs. Their extension moment arms about T4-T12 are 1.1-3.6 cm,
against 4.6-5.4 cm of erector centroid distance measured by CT and MRI
(:data:`~myosuite.biomechanics.trunk_muscle_refs.VERTEBRA_POSTERIOR_CM`). This pass, for every routed level
(:data:`ROUTED_LEVELS`, T4/T5-T11/T12, the levels with a measurement above and
below them):

* moves each fascicle's interior path sites on the thoracic vertebrae (not its
  origin or insertion) along the normal of the spine's chord to the level
  distance, interpolated between the neighbouring levels;
* adds a via site on the upper vertebra of each level the fascicle crosses more
  than :data:`VIA_MIN_GAP_M` from its path sites, in the level's plane at that
  distance behind the joint, at the fascicle's own lateral offset; a wrap in a
  path segment that gets a via is dropped (the chest wrap of the upper
  longissimus slips);
* keeps each changed muscle's fibre length at ``qpos0``: the tendon takes the
  change of path length (``lengthrange`` shifts by it, optimal fibre length and
  the normalized operating range are kept).

The level distances are fitted once (:func:`derive_table`) so that the
peak-force-weighted extension arm of the erector group at each routed level
equals its measured distance; peak forces are unchanged. Sites and paths are in
:data:`TABLE_FILE`, right side fitted and left mirrored. T1/T2-T3/T4 and T12/L1
keep their source paths: no measurement covers T1-T3, and T12 and L1 are
extrapolated in the only thoracolumbar data set.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.opensim_params import DATA_DIR

TABLE_FILE = DATA_DIR / "thoracic_erector_paths.json"
"""Sites and path insertions written by :func:`derive_table`."""

ROUTED_LEVELS: tuple[str, ...] = (
    "T4_T5",
    "T5_T6",
    "T6_T7",
    "T7_T8",
    "T8_T9",
    "T9_T10",
    "T10_T11",
    "T11_T12",
)
"""Levels whose erector paths are moved: the discs with a measured erector distance
for both neighbouring vertebrae
(:data:`~myosuite.biomechanics.trunk_muscle_refs.THORACIC_ROUTED_LEVELS`)."""


def level_target_m(level: str) -> float:
    """Measured erector distance behind the disc of *level* [m]
    (:func:`~myosuite.biomechanics.trunk_muscle_refs.thoracic_level_target_cm`)."""
    from myosuite.biomechanics.trunk_muscle_refs import (  # noqa: PLC0415
        thoracic_level_target_cm,
    )

    return 0.01 * thoracic_level_target_cm(level)


ERECTOR_PATTERN = r"^(IL_|LTp).*_[rl]$"
VIA_MIN_GAP_M = 0.02
"""No via site closer than this to a path site at ``qpos0`` (as
:data:`~myosuite.core.fullbody_v2.trunk_muscles.VIA_MIN_GAP_M`): the site moves instead."""
MAX_SHIFT_M = 0.04
"""Largest move of one source site."""
DISTANCE_BOUNDS_M = (0.02, 0.09)
"""Bounds of a fitted level distance."""

_SITE = int(mujoco.mjtWrap.mjWRAP_SITE)


def load_table(path: Path = TABLE_FILE) -> dict[str, Any]:
    """The table :func:`derive_table` wrote."""
    return json.loads(Path(path).read_text())


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Move the thoracic erector sites, insert the via sites and shift the tendons.

    Runs after ``thoracic_spine`` and ``trunk_muscles``, before scaling.
    Idempotent: a second run changes no path, so no length.

    Args:
        spec: Uncompiled full-body spec with the thoracic spine.
        cfg: Builder config (unused: the table is fixed).

    Returns:
        *spec*.
    """
    del cfg
    return apply_table(spec, load_table())


def _lengths(spec: mujoco.MjSpec) -> tuple[mujoco.MjModel, np.ndarray]:
    model = spec.copy().compile()
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    return model, data.actuator_length.copy()


def apply_table(spec: mujoco.MjSpec, table: Mapping[str, Any]) -> mujoco.MjSpec:
    """Apply *table* to *spec* in place, keeping the changed muscles' fibre length at ``qpos0``."""
    from myosuite.core.fullbody_v2 import trunk_muscles as tm  # noqa: PLC0415

    before, length0 = _lengths(spec)
    tm.apply_table(spec, {**table, "muscles": {}})
    after, length1 = _lengths(spec)
    acts = {a.name: a for a in spec.actuators}
    for a in range(after.nu):
        name = after.actuator(a).name
        delta = float(length1[a] - length0[before.actuator(name).id])
        if name in table["paths"] and delta != 0.0:
            acts[name].lengthrange = (
                before.actuator_lengthrange[before.actuator(name).id] + delta
            )
    return spec


# --- generation -------------------------------------------------------------------


def _torso_frame(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[np.ndarray, np.ndarray]:
    b = model.body("torso").id
    return data.xmat[b].reshape(3, 3), data.xpos[b]


def level_geometry(
    model: mujoco.MjModel,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """``(centre, tangent, posterior normal)`` of every thoracic level in the torso frame.

    The centre is the level's joint; the tangent the chord between the
    neighbouring levels' joints (L1/L2 below T12/L1), pointing up; the normal is
    perpendicular to it in the sagittal plane, pointing back.
    """
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    rot, pos = _torso_frame(model, data)

    def anchor(joint: str) -> np.ndarray:
        j = model.joint(joint).id
        b = model.jnt_bodyid[j]
        x = data.xpos[b] + data.xmat[b].reshape(3, 3) @ model.jnt_pos[j]
        return rot.T @ (x - pos)

    chain = [anchor(ts.level_joint(lv, "FE")) for lv in ts.LEVELS]
    chain.append(anchor("L1_L2_FE"))
    out = {}
    for k, lv in enumerate(ts.LEVELS):
        up = chain[max(k - 1, 0)]
        down = chain[k + 1]
        t = (up - down) / np.linalg.norm(up - down)
        n = np.array([-t[1], t[0], 0.0])
        out[lv] = (chain[k], t, n)
    return out


def _level_body(level: str) -> str:
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    return ts.vertebra_body(int(level.split("_")[0][1:]))


THORACIC_BODIES = frozenset({"torso", *(f"thoracic{k}" for k in range(2, 13))})


def _moved_position(
    p: np.ndarray,
    geometry: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    distance: Mapping[str, float],
) -> np.ndarray | None:
    """*p* moved along the chord normal to the distance interpolated between the
    routed levels it lies between (``None`` outside them)."""
    for upper, lower in zip(ROUTED_LEVELS[:-1], ROUTED_LEVELS[1:], strict=True):
        ca, cb = geometry[upper][0], geometry[lower][0]
        chord = ca - cb
        u = float((p - cb) @ chord / (chord @ chord))
        if 0.0 <= u <= 1.0:
            t = chord / np.linalg.norm(chord)
            n = np.array([-t[1], t[0], 0.0])
            s = float((p - (cb + u * chord)) @ n)
            target = distance[lower] + u * (distance[upper] - distance[lower])
            step = float(np.clip(target - s, -MAX_SHIFT_M, MAX_SHIFT_M))
            return p + step * n
    return None


def _mirror_name(name: str) -> str:
    return name[:-2] + "_l" if name.endswith("_r") else name


def derive_paths(model: mujoco.MjModel) -> dict[str, Any]:
    """Via sites, moved sites and path edits of the right erector fascicles.

    Positions are the unfitted ones (each level at its measured distance); the
    returned ``"plan"`` holds what :func:`place` needs to recompute them.
    """
    from myosuite.biomechanics.trunk_neck_refs import actuator_moment  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415
    from myosuite.core.fullbody_v2.trunk_muscles import (  # noqa: PLC0415
        path_elements,
        path_polyline,
        plane_crossing,
    )

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rot, pos = _torso_frame(model, data)
    geometry = level_geometry(model)
    mom = actuator_moment(model, model.qpos0)
    users = np.zeros(model.nsite, dtype=int)
    for t in range(model.ntendon):
        for typ, oid in path_elements(model, t):
            if typ == _SITE:
                users[oid] += 1
    rx = re.compile(ERECTOR_PATTERN)
    plan: dict[str, Any] = {"vias": {}, "moved": {}}
    paths: dict[str, Any] = {}
    for a in range(model.nu):
        name = model.actuator(a).name
        if not (rx.match(name) and name.endswith("_r")):
            continue
        tendon = int(model.actuator_trnid[a, 0])
        elements = path_elements(model, tendon)
        site_at = [k for k, (typ, _) in enumerate(elements) if typ == _SITE]
        sites = [elements[k][1] for k in site_at]
        local = np.array([rot.T @ (data.site_xpos[s] - pos) for s in sites])
        poly = (path_polyline(model, data, tendon) - pos) @ rot
        per_pair: dict[int, list[tuple[float, str, str]]] = {}
        for lv in ROUTED_LEVELS:
            dof = model.jnt_dofadr[model.joint(ts.level_joint(lv, "FE")).id]
            if abs(mom[a, dof]) < 1e-6:
                continue
            c, tangent, _ = geometry[lv]
            x = plane_crossing(poly, c, tangent)
            if x is None:
                continue
            if np.min(np.linalg.norm(local - x, axis=1)) < VIA_MIN_GAP_M:
                continue
            h = (local - c) @ tangent
            pair = next(k for k in range(len(sites) - 1) if h[k] * h[k + 1] < 0.0)
            via = f"{name[:-2]}_{lv}_via_r"
            plan["vias"][via] = {"level": lv, "z": float(x[2]), "muscle": name}
            along = float((x - local[pair]) @ (local[pair + 1] - local[pair]))
            per_pair.setdefault(pair, []).append(
                (along, via, model.site(sites[pair + 1]).name)
            )
        vias, drop = [], []
        for pair, items in sorted(per_pair.items()):
            for _, via, before in sorted(items):
                vias.append({"site": via, "before": before})
            for k in range(site_at[pair] + 1, site_at[pair + 1]):
                drop.append(model.geom(elements[k][1]).name)
        for s, p in zip(sites[1:-1], local[1:-1], strict=True):
            body = model.body(model.site_bodyid[s]).name
            if body in THORACIC_BODIES and users[s] == 1:
                if (
                    _moved_position(p, geometry, {lv: 0.05 for lv in ROUTED_LEVELS})
                    is not None
                ):
                    plan["moved"][model.site(s).name] = {
                        "body": body,
                        "old_pos": model.site_pos[s].tolist(),
                        "torso": p.tolist(),
                        "muscle": name,
                    }
        if vias or any(v["muscle"] == name for v in plan["moved"].values()):
            paths[name] = {"vias": vias, "drop_wraps": sorted(set(drop))}
    return {"plan": plan, "paths": paths}


def place(
    model: mujoco.MjModel, plan: Mapping[str, Any], distance: Mapping[str, float]
) -> dict[str, dict[str, Any]]:
    """Right-side site positions (each body's frame is the torso's at ``qpos0``)."""
    geometry = level_geometry(model)
    out = {}
    for via, v in plan["vias"].items():
        c, _, n = geometry[v["level"]]
        p = c + distance[v["level"]] * n
        p[2] = v["z"]
        out[via] = {"body": _level_body(v["level"]), "pos": p.tolist()}
    for site, v in plan["moved"].items():
        moved = _moved_position(np.asarray(v["torso"]), geometry, distance)
        assert moved is not None, site
        out[site] = {"body": v["body"], "pos": moved.tolist(), "old_pos": v["old_pos"]}
    return out


def group_arms(model: mujoco.MjModel) -> dict[str, float]:
    """Peak-force-weighted extension arm [m] of the right erectors at each routed level."""
    from myosuite.biomechanics.trunk_muscle_refs import (  # noqa: PLC0415
        crossing_mask,
        group_arm,
        thoracic_level_moment_arms,
    )

    arms = thoracic_level_moment_arms(model)
    pattern = ERECTOR_PATTERN.replace("[rl]", "r")
    return {
        lv: group_arm(model, arms[lv]["FE"], pattern, crossing_mask(arms[lv]))
        for lv in ROUTED_LEVELS
    }


def _table(
    edits: Mapping[str, Any], sites: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Right and mirrored left entries in :func:`load_table`'s layout."""
    from myosuite.core.fullbody_v2.symmetry import MIRROR  # noqa: PLC0415

    new, moved, paths = {}, {}, {}
    for name, s in sites.items():
        left = {"body": s["body"]}
        if "old_pos" in s:
            moved[name] = {
                "body": s["body"],
                "old_pos": s["old_pos"],
                "new_pos": s["pos"],
            }
            moved[_mirror_name(name)] = {
                **left,
                "old_pos": (MIRROR @ np.asarray(s["old_pos"])).tolist(),
                "new_pos": (MIRROR @ np.asarray(s["pos"])).tolist(),
            }
        else:
            new[name] = {"body": s["body"], "pos": s["pos"]}
            new[_mirror_name(name)] = {
                **left,
                "pos": (MIRROR @ np.asarray(s["pos"])).tolist(),
            }
    for muscle, e in edits.items():
        paths[muscle] = e
        paths[_mirror_name(muscle)] = {
            "vias": [
                {"site": _mirror_name(v["site"]), "before": _mirror_name(v["before"])}
                for v in e["vias"]
            ],
            "drop_wraps": [_mirror_name(g) for g in e["drop_wraps"]],
        }
    return {"new_sites": new, "moved_sites": moved, "paths": paths}


def derive_table(n_iter: int = 8, reg: float = 1e-4) -> dict[str, Any]:
    """Derive :data:`TABLE_FILE`'s contents.

    The source is the rigid body with ``fix_lumbar_range``, ``enable_thoracic_spine``
    and ``fix_trunk_muscle_paths``. The level distances start at the measured ones
    (:func:`level_target_m`) and are fitted by damped Gauss-Newton so that
    :func:`group_arms` equals them.
    """
    from myosuite.core.fullbody_v2.builder import (  # noqa: PLC0415
        build_fullbody_v2_spec,
        unscaled_config,
    )

    base = unscaled_config(
        FullbodyV2SpecConfig.rigid(
            fix_lumbar_range=True,
            enable_thoracic_spine=True,
            fix_trunk_muscle_paths=True,
        )
    )
    model = build_fullbody_v2_spec(base).copy().compile()
    derived = derive_paths(model)
    target = {lv: level_target_m(lv) for lv in ROUTED_LEVELS}
    sites = place(model, derived["plan"], target)
    spec = build_fullbody_v2_spec(base)
    _apply_paths(spec, _table(derived["paths"], sites))
    edited = spec.copy().compile()
    ids = {name: edited.site(name).id for name in sites}

    def resid(d: np.ndarray) -> np.ndarray:
        dist = dict(zip(ROUTED_LEVELS, d, strict=True))
        for name, s in place(model, derived["plan"], dist).items():
            edited.site_pos[ids[name]] = s["pos"]
        arms = group_arms(edited)
        return np.array([arms[lv] - target[lv] for lv in ROUTED_LEVELS])

    d0 = np.array([target[lv] for lv in ROUTED_LEVELS])
    d = d0.copy()
    for _ in range(n_iter):
        r = resid(d)
        jac = np.empty((r.size, d.size))
        for j in range(d.size):
            step = d.copy()
            step[j] += 1e-4
            jac[:, j] = (resid(step) - r) / 1e-4
        d = np.clip(
            d + np.linalg.solve(jac.T @ jac + reg * np.eye(d.size), -jac.T @ r),
            *DISTANCE_BOUNDS_M,
        )
    r = resid(d)
    dist = dict(zip(ROUTED_LEVELS, d.tolist(), strict=True))
    table = _table(derived["paths"], place(model, derived["plan"], dist))
    table["levels"] = {
        lv: {"target_m": target[lv], "distance_m": dist[lv], "residual_m": float(r[k])}
        for k, lv in enumerate(ROUTED_LEVELS)
    }
    table["meta"] = {
        "generator": "myosuite.core.fullbody_v2.thoracic_erectors.derive_table",
        "builds": "rigid(fix_lumbar_range, enable_thoracic_spine, fix_trunk_muscle_paths)",
        "mujoco": mujoco.__version__,
    }
    return table


def _apply_paths(spec: mujoco.MjSpec, table: Mapping[str, Any]) -> mujoco.MjSpec:
    from myosuite.core.fullbody_v2 import trunk_muscles as tm  # noqa: PLC0415

    return tm.apply_table(spec, {**table, "muscles": {}})


def write_table(table: Mapping[str, Any], path: Path = TABLE_FILE) -> None:
    """Write *table* as indented JSON."""
    Path(path).write_text(json.dumps(table, indent=1) + "\n")
