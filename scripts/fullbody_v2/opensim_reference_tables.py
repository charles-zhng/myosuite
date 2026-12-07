"""Write OpenSim reference tables (moment arms, isometric forces, geometry) for an .osim model.

Runs in a separate OpenSim conda env, not the project venv; imports only ``opensim``, ``numpy``
and the standard library. Every number comes from OpenSim's own API (``computeMomentArm``,
``equilibrateMuscles``, ``Coordinate.setValue(..., enforceConstraints=True)``), with OpenSim sign
conventions unchanged. See the README.md written next to the tables for the schema.

Example:
    python opensim_reference_tables.py --osim Rajagopal2016.osim --model-id rajagopal2016 \
        --out-dir biomech_refs/opensim_models/derived
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import opensim as osim

TENDON_MODELS = ("model", "rigid")
# Muscle classes that implement ignore_tendon_compliance; others (Thelen2003Muscle,
# Schutte1993Muscle_Deprecated) throw at initSystem if it is set.
RIGID_CAPABLE = ("Millard2012EquilibriumMuscle", "DeGrooteFregly2016Muscle")
# Range span (rad or m) above which a coordinate is treated as unbounded and not swept.
UNBOUNDED_RANGE = 100.0
DEFAULT_SECONDARY_POSES: dict[str, dict[str, float]] = {
    "knee_flex_45deg": {r"^knee_angle_[rl]$": 45.0},
    "knee_flex_90deg": {r"^knee_angle_[rl]$": 90.0},
    "hip_flex_45deg": {r"^hip_flexion_[rl]$": 45.0},
    "hip_flex_90deg": {r"^hip_flexion_[rl]$": 90.0},
    "ankle_plantarflex_30deg": {r"^ankle_angle_[rl]$": -30.0},
    "ankle_dorsiflex_15deg": {r"^ankle_angle_[rl]$": 15.0},
}


@dataclass
class ModelCtx:
    """A loaded model, its working state and lookup tables."""

    model: osim.Model
    state: osim.State
    coords: dict[str, osim.Coordinate]
    muscles: dict[str, osim.Muscle]
    dependent: dict[str, str] = field(default_factory=dict)
    rigid: set[str] = field(default_factory=set)


def load_model(osim_path: Path, rigid_tendon: bool) -> ModelCtx:
    """Load a model with every coordinate unlocked and unclamped, optionally with rigid tendons.

    Locked coordinates are unlocked so that the moment-arm solver's constraint projection
    does not zero their coupling vector; they are still held at their default value
    unless swept. Clamping is removed so the assembler hits range endpoints exactly.
    With ``rigid_tendon``, only muscles of a ``RIGID_CAPABLE`` class become rigid; they are
    listed in ``ModelCtx.rigid``.
    """
    model = osim.Model(str(osim_path))
    cs = model.updCoordinateSet()
    for i in range(cs.getSize()):
        cs.get(i).set_locked(False)
        cs.get(i).set_clamped(False)
    ms = model.updMuscles()
    rigid = set()
    for i in range(ms.getSize()):
        if rigid_tendon and ms.get(i).getConcreteClassName() in RIGID_CAPABLE:
            ms.get(i).set_ignore_tendon_compliance(True)
            rigid.add(ms.get(i).getName())
    state = model.initSystem()
    coords = {cs.get(i).getName(): cs.get(i) for i in range(cs.getSize())}
    muscles = {ms.get(i).getName(): ms.get(i) for i in range(ms.getSize())}
    ctx = ModelCtx(model, state, coords, muscles, rigid=rigid)
    con = model.getConstraintSet()
    for i in range(con.getSize()):
        cc = osim.CoordinateCouplerConstraint.safeDownCast(con.get(i))
        if cc is not None and cc.get_isEnforced():
            ctx.dependent[cc.getDependentCoordinateName()] = con.get(i).getName()
    return ctx


def flags_in_file(osim_path: Path) -> dict[str, tuple[bool, bool]]:
    """Return each coordinate's (locked, clamped) flags as stored in the .osim file."""
    model = osim.Model(str(osim_path))
    cs = model.getCoordinateSet()
    return {
        cs.get(i).getName(): (
            bool(cs.get(i).get_locked()),
            bool(cs.get(i).get_clamped()),
        )
        for i in range(cs.getSize())
    }


def set_pose(ctx: ModelCtx, values: dict[str, float], swept: str | None = None) -> None:
    """Set coordinate values, zero speeds, and enforce constraints the way OpenSim does.

    All values are written without assembly, then the swept coordinate (or the last pose
    coordinate) is set again with ``enforceConstraints=True``, which runs the assembler.
    """
    s = ctx.state
    for name, val in values.items():
        ctx.coords[name].setValue(s, val, False)
    s.setU(osim.Vector(s.getNU(), 0.0))
    key = swept if swept is not None else next(iter(values))
    ctx.coords[key].setValue(s, values[key], True)
    ctx.model.realizePosition(s)


def resolve_poses(
    ctx: ModelCtx, extra: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """Expand pose specs (regex -> degrees or native units) into full coordinate dicts.

    Values in ``DEFAULT_SECONDARY_POSES`` are degrees for rotational coordinates; values in a
    user ``--poses`` file are in native units (rad or m). Poses that match no coordinate, or
    that equal an earlier pose, are dropped.
    """
    default = {n: c.getDefaultValue() for n, c in ctx.coords.items()}
    poses: dict[str, dict[str, float]] = {"default": dict(default)}
    specs = [(k, v, True) for k, v in DEFAULT_SECONDARY_POSES.items()]
    specs += [(k, v, False) for k, v in extra.items()]
    for pose_id, spec, in_deg in specs:
        pose = dict(default)
        hit = False
        for pat, val in spec.items():
            for name, c in ctx.coords.items():
                if re.search(pat, name):
                    rot = c.getMotionType() == osim.Coordinate.Rotational
                    pose[name] = math.radians(val) if (in_deg and rot) else val
                    hit = True
        if hit and all(pose != p for p in poses.values()):
            poses[pose_id] = pose
    return poses


def unbounded(c: osim.Coordinate) -> bool:
    """True for a coordinate with OpenSim's placeholder range (about +/-1e5 rad or m)."""
    return c.getRangeMax() - c.getRangeMin() > UNBOUNDED_RANGE


def sweepable(ctx: ModelCtx, coord_filter: str | None) -> list[str]:
    """Independent coordinates to sweep.

    Dependent coupler coordinates and coordinates with an unbounded range (such as the
    locked wrap-body translations of the Christophy lumbar model) are excluded.
    """
    out = []
    for name in ctx.coords:
        if name in ctx.dependent or unbounded(ctx.coords[name]):
            continue
        if coord_filter and not re.search(coord_filter, name):
            continue
        out.append(name)
    return out


def coord_grid(c: osim.Coordinate, n: int) -> np.ndarray:
    """Evenly spaced values over the coordinate's range, endpoints included."""
    return np.linspace(c.getRangeMin(), c.getRangeMax(), n)


def find_spans(
    ctx: ModelCtx,
    muscles: list[str],
    coords: list[str],
    default: dict[str, float],
    tol: float,
    log,
) -> dict[str, list[str]]:
    """Map coordinate -> muscles that span it, from 7 samples over its range.

    A muscle spans a coordinate if its |moment arm| exceeds ``tol`` somewhere and its MTU
    length actually changes over the range (> 1 um). Pairs that fail only the length test
    are logged as moment-arm-solver artifacts and excluded.
    """
    spans: dict[str, list[str]] = {}
    for cname in coords:
        c = ctx.coords[cname]
        peak = dict.fromkeys(muscles, 0.0)
        lens: dict[str, list[float]] = {m: [] for m in muscles}
        for val in coord_grid(c, 7):
            set_pose(ctx, {**default, cname: float(val)}, swept=cname)
            for m in muscles:
                peak[m] = max(
                    peak[m], abs(ctx.muscles[m].computeMomentArm(ctx.state, c))
                )
                lens[m].append(ctx.muscles[m].getLength(ctx.state))
        spans[cname] = []
        for m in muscles:
            moves = np.ptp(lens[m]) > 1e-6
            if peak[m] > tol and moves:
                spans[cname].append(m)
            elif peak[m] > tol:
                log(
                    f"ARTIFACT {m} about {cname}: |moment arm| up to {peak[m]:.3e} m but MTU "
                    f"length varies only {np.ptp(lens[m]):.1e} m over the range; excluded"
                )
    return spans


def pose_matters(
    ctx: ModelCtx,
    default: dict[str, float],
    pose: dict[str, float],
    cname: str,
    mus: list[str],
) -> bool:
    """True if ``pose`` changes any spanning muscle's length relative to ``default``.

    Compared with the swept coordinate at its default value; a sweep under a pose that only
    moves unrelated joints duplicates the default sweep and is skipped.
    """
    lengths = []
    for p in (default, pose):
        set_pose(ctx, {**p, cname: default[cname]}, swept=cname)
        lengths.append(np.array([ctx.muscles[m].getLength(ctx.state) for m in mus]))
    return bool(np.max(np.abs(lengths[0] - lengths[1])) > 1e-9)


def fd_moment_arms(
    ctx: ModelCtx, vals: dict[str, float], cname: str, mus: list[str], h: float = 1e-5
) -> dict[str, float]:
    """Central-difference -dL/dq about ``cname`` with constraints re-assembled at each side.

    The stencil is clipped to the coordinate's range (one-sided at the range ends), since
    conditional path points may switch off just outside it.
    """
    c = ctx.coords[cname]
    q = vals[cname]
    hi, lo = min(q + h, c.getRangeMax()), max(q - h, c.getRangeMin())
    lens = []
    for v in (hi, lo):
        set_pose(ctx, {**vals, cname: v}, swept=cname)
        lens.append({m: ctx.muscles[m].getLength(ctx.state) for m in mus})
    return {m: -(lens[0][m] - lens[1][m]) / (hi - lo) for m in mus}


def equilibrate(ctx: ModelCtx, names: list[str], activation: float) -> list[str]:
    """Set every muscle's activation and solve fiber equilibrium; return muscles that failed."""
    s = ctx.state
    for m in ctx.muscles.values():
        m.setActivation(s, activation)
    failed: list[str] = []
    try:
        ctx.model.equilibrateMuscles(s)
    except RuntimeError:
        ctx.model.realizeVelocity(s)
        for n in names:
            try:
                ctx.muscles[n].computeEquilibrium(s)
            except RuntimeError:
                failed.append(n)
    ctx.model.realizeDynamics(s)
    return failed


def muscle_state(m: osim.Muscle, s: osim.State) -> dict[str, float]:
    """Fiber/tendon quantities of one muscle at a dynamics-realized state."""
    return {
        "activation": m.getActivation(s),
        "fiber_force_along_tendon_n": m.getTendonForce(s),
        "passive_fiber_force_n": m.getPassiveFiberForce(s),
        "passive_fiber_force_along_tendon_n": m.getPassiveFiberForceAlongTendon(s),
        "norm_fiber_length": m.getNormalizedFiberLength(s),
        "pennation_rad": m.getPennationAngle(s),
        "tendon_strain": m.getTendonStrain(s),
    }


def fmt(x: float) -> str:
    """Round-trippable float formatting."""
    return repr(float(x))


def property_dump(obj: osim.Object, prefix: str = "") -> dict[str, str]:
    """Flatten an object's simple properties (and nested curve objects) to strings."""
    skip = {
        "GeometryPath",
        "path",
        "appearance",
        "geometry",
        "components",
        "ExternalForce",
    }
    out: dict[str, str] = {}
    for i in range(obj.getNumProperties()):
        p = obj.getPropertyByIndex(i)
        name = p.getName()
        if name in skip:
            continue
        if p.isObjectProperty():
            if p.size() == 1 and p.getTypeName() not in ("GeometryPath",):
                sub = p.getValueAsObject(0)
                if sub.getConcreteClassName() in ("GeometryPath", "Appearance"):
                    continue
                out[f"{prefix}{name}.class"] = sub.getConcreteClassName()
                out.update(property_dump(sub, f"{prefix}{name}."))
        else:
            out[f"{prefix}{name}"] = p.toString()
    return out


def object_xml(obj: osim.Object, scratch: Path) -> str:
    """Serialize an OpenSim object to an XML string via a scratch file."""
    f = scratch / "obj.xml"
    obj.printToXML(str(f))
    txt = f.read_text()
    f.unlink()
    return re.sub(r"\s+", " ", txt.split("?>", 1)[-1]).strip()


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    """Write rows with a header."""
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_coordinates(
    ctx: ModelCtx, flags: dict[str, tuple[bool, bool]], out: Path
) -> None:
    """coordinates.csv: one row per coordinate."""
    rows = []
    for name, c in ctx.coords.items():
        mt = {
            osim.Coordinate.Rotational: "rotational",
            osim.Coordinate.Translational: "translational",
            osim.Coordinate.Coupled: "coupled",
        }.get(c.getMotionType(), "undefined")
        rows.append(
            [
                name,
                c.getJoint().getName(),
                mt,
                fmt(c.getRangeMin()),
                fmt(c.getRangeMax()),
                fmt(c.getDefaultValue()),
                flags[name][0],
                flags[name][1],
                ctx.dependent.get(name, ""),
            ]
        )
    write_csv(
        out / "coordinates.csv",
        [
            "coordinate",
            "joint",
            "motion_type",
            "range_min_rad",
            "range_max_rad",
            "default_rad",
            "locked",
            "clamped",
            "dependent_in_constraint",
        ],
        rows,
    )


def write_muscle_params(ctx: ModelCtx, names: list[str], out: Path) -> None:
    """muscle_params.csv: core Hill parameters plus every other scalar property."""
    core = [
        "max_isometric_force",
        "optimal_fiber_length",
        "tendon_slack_length",
        "pennation_angle_at_optimal",
        "max_contraction_velocity",
    ]
    dumps = {n: property_dump(ctx.muscles[n]) for n in names}
    extra = sorted({k for d in dumps.values() for k in d} - set(core))
    rows = []
    for n in names:
        m = ctx.muscles[n]
        rows.append(
            [
                n,
                m.getConcreteClassName(),
                fmt(m.getMaxIsometricForce()),
                fmt(m.getOptimalFiberLength()),
                fmt(m.getTendonSlackLength()),
                fmt(m.getPennationAngleAtOptimalFiberLength()),
                fmt(m.getMaxContractionVelocity()),
            ]
            + [dumps[n].get(k, "") for k in extra]
        )
    write_csv(
        out / "muscle_params.csv",
        [
            "muscle",
            "muscle_class",
            "max_isometric_force_n",
            "optimal_fiber_length_m",
            "tendon_slack_length_m",
            "pennation_angle_rad",
            "max_contraction_velocity_lopt_s",
        ]
        + extra,
        rows,
    )


def write_geometry(ctx: ModelCtx, names: list[str], out: Path, scratch: Path) -> None:
    """wraps.csv, path_wraps.csv and path_points.csv."""
    users: dict[str, list[str]] = {}
    pw_rows, pp_rows = [], []
    for n in names:
        gp = osim.GeometryPath.safeDownCast(ctx.muscles[n].getPath())
        if gp is None:
            continue
        wset = gp.getWrapSet()
        for i in range(wset.getSize()):
            pw = wset.get(i)
            wo = pw.getWrapObject()
            users.setdefault(wo.getName(), []).append(n)
            rng = pw.get_range(0), pw.get_range(1)
            pw_rows.append([n, i, wo.getName(), pw.getMethodName(), rng[0], rng[1]])
        pset = gp.getPathPointSet()
        for i in range(pset.getSize()):
            pp = pset.get(i)
            cls = pp.getConcreteClassName()
            row = [n, i, pp.getName(), cls, pp.getParentFrame().getName()]
            extra = ["", "", "", ""]
            if cls == "ConditionalPathPoint":
                cp = osim.ConditionalPathPoint.safeDownCast(pp)
                loc = cp.get_location()
                extra = [
                    cp.getSocket("coordinate").getConnecteePath(),
                    fmt(cp.get_range(0)),
                    fmt(cp.get_range(1)),
                    "",
                ]
            elif cls == "MovingPathPoint":
                mp = osim.MovingPathPoint.safeDownCast(pp)
                ctx.model.realizePosition(ctx.state)
                loc = mp.getLocation(ctx.state)
                fx = {
                    ax: object_xml(getattr(mp, f"get_{ax}_location")(), scratch)
                    for ax in "xyz"
                }
                extra = ["", "", "", json.dumps(fx)]
            else:
                loc = osim.PathPoint.safeDownCast(pp).get_location()
            pp_rows.append(
                row + [fmt(loc.get(0)), fmt(loc.get(1)), fmt(loc.get(2))] + extra
            )
    write_csv(
        out / "path_wraps.csv",
        ["muscle", "wrap_index", "wrap_object", "method", "range_start", "range_end"],
        pw_rows,
    )
    write_csv(
        out / "path_points.csv",
        [
            "muscle",
            "index",
            "name",
            "type",
            "body",
            "loc_x_m",
            "loc_y_m",
            "loc_z_m",
            "conditional_coordinate",
            "conditional_range_min",
            "conditional_range_max",
            "moving_location_functions_xml",
        ],
        pp_rows,
    )

    w_rows = []
    bs = ctx.model.getBodySet()
    frames = [ctx.model.getGround()] + [bs.get(i) for i in range(bs.getSize())]
    for fr in frames:
        ws = fr.getWrapObjectSet()
        for i in range(ws.getSize()):
            wo = ws.get(i)
            cls = wo.getConcreteClassName()
            dims = {}
            if cls == "WrapCylinder":
                c = osim.WrapCylinder.safeDownCast(wo)
                dims = {"radius": c.get_radius(), "length": c.get_length()}
            elif cls == "WrapSphere":
                dims = {"radius": osim.WrapSphere.safeDownCast(wo).get_radius()}
            elif cls == "WrapEllipsoid":
                d = osim.WrapEllipsoid.safeDownCast(wo).get_dimensions()
                dims = {"radii": [d.get(k) for k in range(3)]}
            elif cls == "WrapTorus":
                t = osim.WrapTorus.safeDownCast(wo)
                dims = {
                    "inner_radius": t.get_inner_radius(),
                    "outer_radius": t.get_outer_radius(),
                }
            else:
                dims = {"xml": object_xml(wo, scratch)}
            tr, rot = wo.get_translation(), wo.get_xyz_body_rotation()
            w_rows.append(
                [
                    wo.getName(),
                    cls,
                    fr.getName(),
                    json.dumps(dims),
                    fmt(tr.get(0)),
                    fmt(tr.get(1)),
                    fmt(tr.get(2)),
                    fmt(rot.get(0)),
                    fmt(rot.get(1)),
                    fmt(rot.get(2)),
                    wo.get_quadrant(),
                    wo.get_active(),
                    ";".join(users.get(wo.getName(), [])),
                ]
            )
    write_csv(
        out / "wraps.csv",
        [
            "wrap_object",
            "type",
            "body",
            "dimensions_m_json",
            "translation_x_m",
            "translation_y_m",
            "translation_z_m",
            "xyz_body_rotation_x_rad",
            "xyz_body_rotation_y_rad",
            "xyz_body_rotation_z_rad",
            "quadrant",
            "active",
            "muscles",
        ],
        w_rows,
    )


def run_sweeps(
    ctxs: dict[str, ModelCtx],
    poses: dict[str, dict[str, float]],
    spans: dict[str, list[str]],
    n_points: int,
    out: Path,
    log,
) -> dict[str, int]:
    """Sweep every spanned coordinate under every pose; write moment-arm and isometric tables."""
    comp = ctxs["model"]
    ma_f = (out / "moment_arms.csv").open("w", newline="")
    tq_f = (out / "isometric_torque.csv").open("w", newline="")
    mf_f = (out / "isometric_muscle_force.csv").open("w", newline="")
    ma_w, tq_w, mf_w = csv.writer(ma_f), csv.writer(tq_f), csv.writer(mf_f)
    ma_w.writerow(
        [
            "pose_id",
            "muscle",
            "coordinate",
            "angle_rad",
            "moment_arm_m",
            "mtu_length_m",
            "moment_arm_fd_m",
        ]
    )
    tq_cols = []
    for tm in TENDON_MODELS:
        sfx = "" if tm == "model" else "_rigid"
        tq_cols += [
            f"torque_max_activation{sfx}_nm",
            f"torque_passive{sfx}_nm",
            f"torque_passive_fiber_only{sfx}_nm",
            f"torque_max_positive{sfx}_nm",
            f"torque_max_negative{sfx}_nm",
        ]
    tq_w.writerow(
        ["pose_id", "coordinate", "angle_rad", "n_muscles"]
        + tq_cols
        + ["equilibrium_failures"]
    )
    mf_cols = [
        "activation",
        "fiber_force_along_tendon_n",
        "passive_fiber_force_n",
        "passive_fiber_force_along_tendon_n",
        "norm_fiber_length",
        "pennation_rad",
        "tendon_strain",
    ]
    mf_w.writerow(
        [
            "pose_id",
            "muscle",
            "coordinate",
            "angle_rad",
            "tendon_model",
            "activation_cmd",
            "moment_arm_m",
            "moment_arm_fd_m",
        ]
        + mf_cols
    )
    counts = {
        "moment_arms": 0,
        "isometric_torque": 0,
        "isometric_muscle_force": 0,
        "skipped_sweeps": 0,
    }
    default = poses["default"]
    for pose_id, pose in poses.items():
        for cname, mus in spans.items():
            if not mus:
                continue
            if pose_id != "default" and not pose_matters(
                comp, default, pose, cname, mus
            ):
                counts["skipped_sweeps"] += 1
                continue
            t0 = time.time()
            for val in coord_grid(comp.coords[cname], n_points):
                vals = {**pose, cname: float(val)}
                fd = fd_moment_arms(comp, vals, cname, mus)
                set_pose(comp, vals, swept=cname)
                actual = comp.coords[cname].getValue(comp.state)
                if abs(actual - val) > 1e-9:
                    log(f"WARNING {pose_id} {cname}: assembler moved {val} -> {actual}")
                angle = fmt(actual)
                c = comp.coords[cname]
                mas = {}
                for m in mus:
                    mas[m] = comp.muscles[m].computeMomentArm(comp.state, c)
                    ma_w.writerow(
                        [
                            pose_id,
                            m,
                            cname,
                            angle,
                            fmt(mas[m]),
                            fmt(comp.muscles[m].getLength(comp.state)),
                            fmt(fd[m]),
                        ]
                    )
                counts["moment_arms"] += len(mus)
                torques: list[str] = []
                fails: list[str] = []
                for tm in TENDON_MODELS:
                    ctx = ctxs[tm]
                    # The rigid model covers only muscles that support rigid tendons.
                    sub = mus if tm == "model" else [m for m in mus if m in ctx.rigid]
                    if not sub:
                        torques += [""] * 5
                        continue
                    if ctx is not comp:
                        ctx.state.setQ(comp.state.getQ())
                        ctx.state.setU(osim.Vector(ctx.state.getNU(), 0.0))
                        ctx.model.realizePosition(ctx.state)
                    res = {}
                    for a in (1.0, 0.0):
                        fails += [f"{tm}:a{a:g}:{f}" for f in equilibrate(ctx, sub, a)]
                        res[a] = {
                            m: muscle_state(ctx.muscles[m], ctx.state) for m in sub
                        }
                        for m in sub:
                            r = res[a][m]
                            mf_w.writerow(
                                [
                                    pose_id,
                                    m,
                                    cname,
                                    angle,
                                    tm,
                                    a,
                                    fmt(mas[m]),
                                    fmt(fd[m]),
                                ]
                                + [fmt(r[k]) for k in mf_cols]
                            )
                        counts["isometric_muscle_force"] += len(sub)
                    if len(sub) < len(mus):
                        # A partial sum over spanning muscles is not a joint torque.
                        torques += [""] * 5
                        continue
                    f1 = np.array(
                        [res[1.0][m]["fiber_force_along_tendon_n"] for m in mus]
                    )
                    f0 = np.array(
                        [res[0.0][m]["fiber_force_along_tendon_n"] for m in mus]
                    )
                    fp = np.array(
                        [res[0.0][m]["passive_fiber_force_along_tendon_n"] for m in mus]
                    )
                    r_ = np.array([mas[m] for m in mus])
                    pos, neg = r_ > 0, r_ < 0
                    torques += [
                        fmt(f1 @ r_),
                        fmt(f0 @ r_),
                        fmt(fp @ r_),
                        fmt(f1[pos] @ r_[pos] + f0[neg] @ r_[neg]),
                        fmt(f1[neg] @ r_[neg] + f0[pos] @ r_[pos]),
                    ]
                tq_w.writerow(
                    [pose_id, cname, angle, len(mus)] + torques + [";".join(fails)]
                )
                counts["isometric_torque"] += 1
            log(
                f"{pose_id:>24s} {cname:<22s} {len(mus):3d} muscles  {time.time() - t0:6.1f}s"
            )
    for f in (ma_f, tq_f, mf_f):
        f.close()
    return counts


# ---------------------------------------------------------------- Millard curves and dynamics
# ``--millard`` writes three extra tables and nothing else (the existing tables are left as
# they are): the curve parameters each Millard2012EquilibriumMuscle uses (with the
# optional ones OpenSim resolves at build time), the curves sampled densely through
# OpenSim's own SmoothSegmentedFunction, and single-muscle simulations at prescribed
# musculotendon length integrated by OpenSim's Manager.

CURVE_GRIDS: dict[str, tuple[float, float, float]] = {
    "active_force_length": (0.0, 2.2, 0.0005),
    "passive_force_length": (0.8, 2.6, 0.0005),
    "tendon_force_length": (0.98, 1.15, 0.00005),
    "force_velocity": (-1.3, 1.3, 0.0005),
}
DYNAMIC_MUSCLES = ("soleus_r", "gasmed_r", "vaslat_r", "semimem_r", "tibant_r")


def curve_params_in_use(m: osim.Millard2012EquilibriumMuscle) -> dict[str, float]:
    """Every parameter of the four Millard curves, optional ones as OpenSim resolves them."""
    afl = m.getActiveForceLengthCurve()
    fpl = m.getFiberForceLengthCurve()
    tfl = m.getTendonForceLengthCurve()
    fv = m.getForceVelocityCurve()
    return {
        "afl_min_norm_active_fiber_length": afl.getMinActiveFiberLength(),
        "afl_transition_norm_fiber_length": afl.getTransitionFiberLength(),
        "afl_max_norm_active_fiber_length": afl.getMaxActiveFiberLength(),
        "afl_shallow_ascending_slope": afl.getShallowAscendingSlope(),
        "afl_minimum_value": afl.getMinValue(),
        "fpl_strain_at_zero_force": fpl.getStrainAtZeroForce(),
        "fpl_strain_at_one_norm_force": fpl.getStrainAtOneNormForce(),
        "fpl_stiffness_at_low_force_in_use": fpl.getStiffnessAtLowForceInUse(),
        "fpl_stiffness_at_one_norm_force_in_use": fpl.getStiffnessAtOneNormForceInUse(),
        "fpl_curviness_in_use": fpl.getCurvinessInUse(),
        "fpl_optional_set": float(fpl.getPropertyByName("curviness").size() > 0),
        "tfl_strain_at_one_norm_force": tfl.getStrainAtOneNormForce(),
        "tfl_stiffness_at_one_norm_force_in_use": tfl.getStiffnessAtOneNormForceInUse(),
        "tfl_norm_force_at_toe_end_in_use": tfl.getNormForceAtToeEndInUse(),
        "tfl_curviness_in_use": tfl.getCurvinessInUse(),
        "tfl_optional_set": float(tfl.getPropertyByName("curviness").size() > 0),
        "fv_concentric_slope_at_vmax": fv.getConcentricSlopeAtVmax(),
        "fv_concentric_slope_near_vmax": fv.getConcentricSlopeNearVmax(),
        "fv_isometric_slope": fv.getIsometricSlope(),
        "fv_eccentric_slope_at_vmax": fv.getEccentricSlopeAtVmax(),
        "fv_eccentric_slope_near_vmax": fv.getEccentricSlopeNearVmax(),
        "fv_max_eccentric_velocity_force_multiplier": fv.getMaxEccentricVelocityForceMultiplier(),
        "fv_concentric_curviness": fv.getConcentricCurviness(),
        "fv_eccentric_curviness": fv.getEccentricCurviness(),
        "fiber_damping": m.getFiberDamping(),
        "minimum_fiber_length_m": m.getMinimumFiberLength(),
        "minimum_fiber_length_along_tendon_m": m.getMinimumFiberLengthAlongTendon(),
        "maximum_pennation_angle_rad": m.get_maximum_pennation_angle(),
        "minimum_activation": m.getMinimumActivation(),
    }


def write_millard_curves(ctx: ModelCtx, names: list[str], out: Path) -> list[str]:
    """millard_curve_params.csv (per muscle) and millard_curves.csv (one sample set per
    distinct parameter set, evaluated with OpenSim's calcValue / calcDerivative)."""
    params: dict[str, dict[str, float]] = {}
    for n in names:
        m = osim.Millard2012EquilibriumMuscle.safeDownCast(ctx.muscles[n])
        if m is not None:
            params[n] = curve_params_in_use(m)
    keys = list(next(iter(params.values())))
    sets: dict[tuple, int] = {}
    set_of: dict[str, int] = {}
    for n, p in params.items():
        sig = tuple(
            p[k]
            for k in keys
            if not k.startswith(("minimum_fiber", "maximum_pennation", "fiber_damping"))
        )
        set_of[n] = sets.setdefault(sig, len(sets))
    write_csv(
        out / "millard_curve_params.csv",
        ["muscle", "curve_set", *keys],
        [[n, set_of[n], *(fmt(p[k]) for k in keys)] for n, p in params.items()],
    )
    rows = []
    done: set[int] = set()
    for n in params:
        sid = set_of[n]
        if sid in done:
            continue
        done.add(sid)
        m = osim.Millard2012EquilibriumMuscle.safeDownCast(ctx.muscles[n])
        curves = {
            "active_force_length": m.getActiveForceLengthCurve(),
            "passive_force_length": m.getFiberForceLengthCurve(),
            "tendon_force_length": m.getTendonForceLengthCurve(),
            "force_velocity": m.getForceVelocityCurve(),
        }
        for cname, c in curves.items():
            lo, hi, step = CURVE_GRIDS[cname]
            for x in np.arange(lo, hi + 0.5 * step, step):
                rows.append(
                    [
                        cname,
                        sid,
                        n,
                        fmt(x),
                        fmt(c.calcValue(x)),
                        fmt(c.calcDerivative(x, 1)),
                    ]
                )
    write_csv(
        out / "millard_curves.csv",
        ["curve", "curve_set", "sampled_from_muscle", "x", "y", "dydx"],
        rows,
    )
    return [f"{len(params)} Millard muscles, {len(sets)} distinct curve parameter sets"]


def single_muscle_model(
    src: osim.Millard2012EquilibriumMuscle,
) -> tuple[osim.Model, osim.Millard2012EquilibriumMuscle, osim.Coordinate]:
    """The muscle of ``src`` (all properties but its path) between ground and a slider.

    The path is a straight line along the slider axis, so the musculotendon length equals
    the slider coordinate. Activation dynamics are ignored (activation = excitation), so a
    comparison sees the fiber and tendon dynamics alone.
    """
    model = osim.Model()
    model.setGravity(osim.Vec3(0, 0, 0))
    body = osim.Body("block", 1.0, osim.Vec3(0), osim.Inertia(1e-3))
    model.addBody(body)
    joint = osim.SliderJoint("slide", model.getGround(), body)
    coord = joint.updCoordinate()
    coord.setName("mtu_length")
    coord.setRangeMin(0.0)
    coord.setRangeMax(2.0)
    model.addJoint(joint)
    m = osim.Millard2012EquilibriumMuscle(
        src.getName(),
        src.getMaxIsometricForce(),
        src.getOptimalFiberLength(),
        src.getTendonSlackLength(),
        src.getPennationAngleAtOptimalFiberLength(),
    )
    m.setMaxContractionVelocity(src.getMaxContractionVelocity())
    m.setActiveForceLengthCurve(src.getActiveForceLengthCurve())
    m.setFiberForceLengthCurve(src.getFiberForceLengthCurve())
    m.setTendonForceLengthCurve(src.getTendonForceLengthCurve())
    m.setForceVelocityCurve(src.getForceVelocityCurve())
    m.setFiberDamping(src.getFiberDamping())
    m.set_maximum_pennation_angle(src.get_maximum_pennation_angle())
    m.setMinimumActivation(src.getMinimumActivation())
    m.set_ignore_tendon_compliance(False)
    m.set_ignore_activation_dynamics(True)
    m.addNewPathPoint("origin", model.getGround(), osim.Vec3(0, 0, 0))
    m.addNewPathPoint("insertion", body, osim.Vec3(0, 0, 0))
    model.addForce(m)
    return model, m, coord


def dynamic_scenarios(
    m: osim.Millard2012EquilibriumMuscle,
) -> dict[str, tuple[osim.Function, float, float]]:
    """``{name: (prescribed MTU length function, activation, duration)}``.

    The reference length ``l0 = l_opt cos(alpha_0) + 1.02 l_ts`` puts the fiber near its
    optimum under full activation. ``sine_*``: 3 Hz, amplitude ``0.3 l_opt`` (peak MTU
    speed about 0.57 v_max). ``release``/``stretch``: a smooth 10 ms length step of
    ``0.01 l_ts + 0.1 l_opt`` (shortening / lengthening) at 0.2 s.
    """
    lo, lts = m.getOptimalFiberLength(), m.getTendonSlackLength()
    l0 = lo * math.cos(m.getPennationAngleAtOptimalFiberLength()) + 1.02 * lts
    amp = 0.3 * lo
    step = 0.01 * lts + 0.1 * lo
    sine = osim.Sine(amp, 2 * math.pi * 3.0, 0.0, l0)
    return {
        "sine_a1": (sine, 1.0, 1.0),
        "sine_a0": (sine.clone(), 0.01, 1.0),
        "release_a1": (osim.StepFunction(0.2, 0.21, l0, l0 - step), 1.0, 0.5),
        "stretch_a1": (osim.StepFunction(0.2, 0.21, l0, l0 + step), 1.0, 0.5),
    }


def simulate_prescribed(
    src: osim.Millard2012EquilibriumMuscle,
    func: osim.Function,
    activation: float,
    duration: float,
    report_dt: float,
    accuracy: float,
) -> list[list[float]]:
    """Integrates one muscle at prescribed MTU length and constant activation."""
    model, m, coord = single_muscle_model(src)
    coord.setPrescribedFunction(func)
    coord.setDefaultIsPrescribed(True)
    ctrl = osim.PrescribedController()
    ctrl.addActuator(m)
    ctrl.prescribeControlForActuator(m.getName(), osim.Constant(activation))
    model.addController(ctrl)
    state = model.initSystem()
    coord.setValue(state, func.calcValue(osim.Vector(1, 0.0)))
    model.equilibrateMuscles(state)
    manager = osim.Manager(model)
    manager.setIntegratorAccuracy(accuracy)
    manager.setIntegratorMaximumStepSize(1e-3)
    state.setTime(0.0)
    manager.initialize(state)
    rows = []
    n = int(round(duration / report_dt))
    for k in range(n + 1):
        t = k * report_dt
        if k:
            state = manager.integrate(t)
        model.realizeDynamics(state)
        rows.append(
            [
                t,
                m.getLength(state),
                m.getLengtheningSpeed(state),
                m.getActivation(state),
                m.getTendonForce(state),
                m.getNormalizedFiberLength(state),
                m.getNormalizedFiberVelocity(state),
                m.getTendonStrain(state),
                m.getPennationAngle(state),
            ]
        )
    return rows


def write_millard_dynamics(
    ctx: ModelCtx, names: list[str], out: Path, report_dt: float, accuracy: float
) -> list[str]:
    """millard_dynamics.csv: prescribed-length simulations of ``DYNAMIC_MUSCLES``."""
    rows = []
    for n in names:
        src = osim.Millard2012EquilibriumMuscle.safeDownCast(ctx.muscles[n])
        for scen, (func, act, dur) in dynamic_scenarios(src).items():
            for r in simulate_prescribed(src, func, act, dur, report_dt, accuracy):
                rows.append([n, scen, *(fmt(x) for x in r)])
    write_csv(
        out / "millard_dynamics.csv",
        [
            "muscle",
            "scenario",
            "time_s",
            "mtu_length_m",
            "mtu_lengthening_speed_m_s",
            "activation",
            "tendon_force_n",
            "norm_fiber_length",
            "norm_fiber_velocity",
            "tendon_strain",
            "pennation_rad",
        ],
        rows,
    )
    return [
        f"millard_dynamics: {len(rows)} rows, accuracy {accuracy}, report dt {report_dt}"
    ]


def main_millard(args: argparse.Namespace) -> int:
    """``--millard``: write only the Millard curve and dynamics tables."""
    out = args.out_dir / args.model_id
    out.mkdir(parents=True, exist_ok=True)
    log_f = (out / "run_millard.log").open("w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(
        f"opensim {osim.__version__}  numpy {np.__version__}  python {sys.version.split()[0]}"
    )
    log("command: " + " ".join([Path(sys.executable).name] + sys.argv))
    t0 = time.time()
    ctx = load_model(args.osim, False)
    names = [
        n
        for n in ctx.muscles
        if not args.muscle_filter or re.search(args.muscle_filter, n)
    ]
    for msg in write_millard_curves(ctx, names, out):
        log(msg)
    dyn = [n for n in DYNAMIC_MUSCLES if n in ctx.muscles]
    for msg in write_millard_dynamics(ctx, dyn, out, 5e-4, args.millard_accuracy):
        log(msg)
    log(f"total {time.time() - t0:.1f}s")
    log_f.close()
    return 0


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--osim", type=Path, required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="parent directory; tables go to <out-dir>/<model-id>/",
    )
    ap.add_argument(
        "--n-points", type=int, default=41, help="samples per coordinate sweep"
    )
    ap.add_argument("--coord-filter", help="regex; only sweep matching coordinates")
    ap.add_argument("--muscle-filter", help="regex; only include matching muscles")
    ap.add_argument(
        "--ma-tol",
        type=float,
        default=1e-4,
        help="|moment arm| (m) above which a muscle counts as spanning a coordinate",
    )
    ap.add_argument(
        "--poses",
        type=Path,
        help="JSON {pose_id: {coord_regex: value_native_units}} of extra poses",
    )
    ap.add_argument(
        "--no-default-poses",
        action="store_true",
        help="skip the built-in hip/knee/ankle secondary poses",
    )
    ap.add_argument(
        "--millard",
        action="store_true",
        help="only write the Millard curve and single-muscle dynamics tables",
    )
    ap.add_argument(
        "--millard-accuracy",
        type=float,
        default=1e-9,
        help="integrator accuracy of the --millard simulations",
    )
    args = ap.parse_args()
    if args.millard:
        return main_millard(args)

    out = args.out_dir / args.model_id
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / ".scratch"
    scratch.mkdir(exist_ok=True)
    log_f = (out / "run.log").open("w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(
        f"opensim {osim.__version__}  numpy {np.__version__}  python {sys.version.split()[0]}"
    )
    log("command: " + " ".join([Path(sys.executable).name] + sys.argv))
    t_start = time.time()
    flags = flags_in_file(args.osim)
    ctxs = {"model": load_model(args.osim, False), "rigid": load_model(args.osim, True)}
    comp = ctxs["model"]
    names = [
        n
        for n in comp.muscles
        if not args.muscle_filter or re.search(args.muscle_filter, n)
    ]
    log(
        f"{len(comp.coords)} coordinates ({sum(f[0] for f in flags.values())} locked in file; all unlocked and unclamped here), "
        f"{len(comp.muscles)} muscles ({len(names)} selected), couplers: {comp.dependent}"
    )
    no_rigid = sorted(set(comp.muscles) - ctxs["rigid"].rigid)
    if no_rigid:
        log(
            f"rigid tendon model unsupported for {len(no_rigid)} muscles (class not in "
            f"{RIGID_CAPABLE}); their rigid rows are omitted and rigid torques left empty: {no_rigid}"
        )

    if args.no_default_poses:
        DEFAULT_SECONDARY_POSES.clear()
    extra = json.loads(args.poses.read_text()) if args.poses else {}
    poses = resolve_poses(comp, extra)
    set_pose(comp, poses["default"])
    for pid, pose in poses.items():
        set_pose(comp, pose)
        for k, v in pose.items():
            got = comp.coords[k].getValue(comp.state)
            if k not in comp.dependent and abs(got - v) > 1e-6:
                log(f"WARNING pose {pid}: {k} assembled to {got} (wanted {v})")
            pose[k] = got
    (out / "poses.json").write_text(json.dumps(poses, indent=1))
    log(f"poses: {list(poses)}")

    # Moving path point locations are reported at the default pose.
    set_pose(comp, poses["default"])
    write_coordinates(comp, flags, out)
    write_muscle_params(comp, names, out)
    write_geometry(comp, names, out, scratch)

    coords = sweepable(comp, args.coord_filter)
    skipped = [
        n for n, c in comp.coords.items() if n not in comp.dependent and unbounded(c)
    ]
    if skipped:
        log(f"not swept (unbounded range, independent): {skipped}")
    spans = find_spans(comp, names, coords, poses["default"], args.ma_tol, log)
    (out / "spans.json").write_text(
        json.dumps({c: m for c, m in spans.items() if m}, indent=1)
    )
    log(
        f"{sum(map(len, spans.values()))} muscle-coordinate pairs over "
        f"{sum(1 for m in spans.values() if m)} coordinates"
    )
    counts = run_sweeps(ctxs, poses, spans, args.n_points, out, log)
    log(f"counts: {counts}")
    log(f"total {time.time() - t_start:.1f}s")
    shutil.rmtree(scratch)
    log_f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
