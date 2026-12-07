"""OpenSim joint reaction loads of the Rajagopal legs in static poses with prescribed muscle forces.

Runs in the OpenSim env (imports only ``opensim``, ``numpy`` and the standard library). For each
pose and load case the model is held static: every coordinate gets a CoordinateActuator whose
force is the inverse-dynamics generalized force for zero velocity and acceleration, given gravity
and the prescribed muscle tensions (``overrideActuation``; every other muscle at zero force). The
reaction of each leg joint is ``Joint.calcReactionOnChildExpressedInGround`` (what the
JointReaction analysis reports: the load the joint applies to its child, mobility forces
included), re-expressed in the child body frame about the child body origin. A Newton-Euler
reconstruction (gravity of the child subtree plus the muscle point forces of
``GeometryPath.getPointForceDirections`` on it) is written next to it as a check of that
definition. See the README.md written with the tables.

Example:
    python -I opensim_joint_reaction.py --osim Rajagopal2016.osim \
        --out-dir biomech_refs/opensim_models/derived/rajagopal2016/joint_reaction
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import opensim as osim

POSES: dict[str, dict[str, float]] = {
    "standing": {},
    "knee30_hip20": {"hip_flexion": 20.0, "knee_angle": 30.0},
    "knee60_hip45_dorsi10": {
        "hip_flexion": 45.0,
        "knee_angle": 60.0,
        "ankle_angle": 10.0,
    },
    "late_stance": {"hip_flexion": -10.0, "knee_angle": 10.0, "ankle_angle": 10.0},
    "hip_abd_rot": {
        "hip_adduction": -15.0,
        "hip_rotation": 10.0,
        "knee_angle": 20.0,
        "ankle_angle": -15.0,
        "subtalar_angle": 5.0,
    },
}
"""Leg coordinates [deg] per pose, applied to both legs; unnamed coordinates stay 0."""

LOAD_CASES: dict[str, dict[str, float]] = {
    "gravity": {},
    "stance": {
        "vasmed": 600.0,
        "vaslat": 800.0,
        "vasint": 500.0,
        "recfem": 300.0,
        "glmed1": 400.0,
        "glmed2": 400.0,
        "glmed3": 400.0,
        "glmax1": 200.0,
        "soleus": 1200.0,
        "gasmed": 500.0,
        "gaslat": 250.0,
        "tibant": 100.0,
        "bflh": 150.0,
        "semimem": 200.0,
        "semiten": 50.0,
        "tfl": 150.0,
    },
    "swing": {
        "iliacus": 400.0,
        "psoas": 400.0,
        "recfem": 200.0,
        "sart": 50.0,
        "tibant": 300.0,
        "edl": 100.0,
        "ehl": 50.0,
        "bfsh": 200.0,
        "semimem": 100.0,
        "addlong": 150.0,
    },
    "all_100N": {"*": 100.0},
}
"""Muscle tensions [N] per load case, by muscle stem (both legs); ``*`` is every leg muscle."""

JOINTS = ("hip", "walker_knee", "patellofemoral", "ankle", "subtalar", "mtp")
UNIT_TENSION = 1000.0


def vec(v: object) -> np.ndarray:
    """SimTK Vec3 as a numpy array."""
    return np.array([v.get(i) for i in range(3)], dtype=float)


def rot(frame: osim.Frame, s: osim.State) -> np.ndarray:
    """Rotation matrix (frame axes in ground) of *frame*."""
    r = frame.getTransformInGround(s).R()
    return np.array([[r.get(i, j) for j in range(3)] for i in range(3)])


def build_model(
    osim_path: Path,
) -> tuple[osim.Model, dict[str, osim.CoordinateActuator]]:
    """The model with every coordinate unlocked and a residual actuator on each."""
    model = osim.Model(str(osim_path))
    cs = model.updCoordinateSet()
    residuals = {}
    for i in range(cs.getSize()):
        c = cs.get(i)
        c.set_locked(False)
        c.set_clamped(False)
        act = osim.CoordinateActuator(c.getName())
        act.setName(f"residual_{c.getName()}")
        act.setOptimalForce(1.0)
        act.setMinControl(-math.inf)
        act.setMaxControl(math.inf)
        model.addForce(act)
        residuals[c.getName()] = act
    return model, residuals


def set_pose(
    model: osim.Model, s: osim.State, pose: dict[str, float]
) -> dict[str, float]:
    """Set *pose* on both legs (others 0), assemble, zero speeds; return the coordinates."""
    cs = model.getCoordinateSet()
    for i in range(cs.getSize()):
        c = cs.get(i)
        if c.getName() == "pelvis_ty":
            c.setValue(s, c.getDefaultValue(), False)
        elif not c.getName().endswith("_beta"):
            c.setValue(s, 0.0, False)
        c.setSpeedValue(s, 0.0)
    for stem, deg in pose.items():
        for side in "rl":
            cs.get(f"{stem}_{side}").setValue(s, math.radians(deg), False)
    model.assemble(s)
    model.realizeVelocity(s)
    return {cs.get(i).getName(): cs.get(i).getValue(s) for i in range(cs.getSize())}


def tensions(model: osim.Model, case: dict[str, float]) -> dict[str, float]:
    """Muscle name -> tension of a load case."""
    out = {}
    ms = model.getMuscles()
    for i in range(ms.getSize()):
        name = ms.get(i).getName()
        stem = name.rsplit("_", 1)[0]
        if "*" in case:
            out[name] = case["*"]
        elif stem in case:
            out[name] = case[stem]
    return out


def speed_indices(model: osim.Model, s: osim.State) -> dict[str, int]:
    """Coordinate name -> index of its speed in ``State.getU()``."""
    cs = model.getCoordinateSet()
    out = {}
    for i in range(cs.getSize()):
        for j in range(cs.getSize()):
            cs.get(j).setSpeedValue(s, 0.0)
        cs.get(i).setSpeedValue(s, 1.0)
        u = s.getU()
        hits = [k for k in range(s.getNU()) if u.get(k) == 1.0]
        if len(hits) != 1:
            raise RuntimeError(f"no unique speed index for {cs.get(i).getName()}")
        out[cs.get(i).getName()] = hits[0]
    for j in range(cs.getSize()):
        cs.get(j).setSpeedValue(s, 0.0)
    return out


def hold_static(
    model: osim.Model,
    s: osim.State,
    residuals: dict[str, osim.CoordinateActuator],
    muscle_force: dict[str, float],
    u_index: dict[str, int],
) -> float:
    """Apply *muscle_force*, solve the residuals for zero acceleration; return max |udot|."""
    ms = model.getMuscles()
    for i in range(ms.getSize()):
        m = ms.get(i)
        m.overrideActuation(s, True)
        m.setOverrideActuation(s, muscle_force.get(m.getName(), 0.0))
    for act in residuals.values():
        act.overrideActuation(s, True)
        act.setOverrideActuation(s, 0.0)
    model.realizeDynamics(s)
    solver = osim.InverseDynamicsSolver(model)
    tau = solver.solve(s, osim.Vector(s.getNU(), 0.0))
    for name, act in residuals.items():
        act.setOverrideActuation(s, tau.get(u_index[name]))
    model.realizeAcceleration(s)
    udot = s.getUDot()
    return max(abs(udot.get(k)) for k in range(s.getNU()))


def subtree(model: osim.Model, root: str) -> list[str]:
    """Bodies of the subtree of body *root* (joint tree, root included)."""
    children: dict[str, list[str]] = {}
    for j in model.getJointSet():
        parent = j.getParentFrame().findBaseFrame().getName()
        children.setdefault(parent, []).append(
            j.getChildFrame().findBaseFrame().getName()
        )
    out, todo = [], [root]
    while todo:
        b = todo.pop()
        out.append(b)
        todo += children.get(b, [])
    return out


def reaction(
    model: osim.Model, s: osim.State, joint: osim.Joint
) -> dict[str, np.ndarray]:
    """Reaction on the child about the child body origin, in the child body frame."""
    sv = joint.calcReactionOnChildExpressedInGround(s)
    moment_g, force_g = vec(sv.get(0)), vec(sv.get(1))
    child = joint.getChildFrame().findBaseFrame()
    body = model.getBodySet().get(child.getName())
    p_joint = vec(joint.getChildFrame().getPositionInGround(s))
    p_body = vec(body.getPositionInGround(s))
    moment_o = moment_g + np.cross(p_joint - p_body, force_g)
    r = rot(body, s)
    return {"force": r.T @ force_g, "moment": r.T @ moment_o}


def newton_euler(
    model: osim.Model, s: osim.State, child: str, muscle_force: dict[str, float]
) -> dict[str, np.ndarray]:
    """Static Newton-Euler reaction on *child*: minus gravity and muscle forces on its subtree."""
    bodies = set(subtree(model, child))
    bs = model.getBodySet()
    g = vec(model.getGravity())
    o = vec(bs.get(child).getPositionInGround(s))
    force, moment = np.zeros(3), np.zeros(3)
    for name in bodies:
        b = bs.get(name)
        com = rot(b, s) @ vec(b.getMassCenter()) + vec(b.getPositionInGround(s))
        f = b.getMass() * g
        force -= f
        moment -= np.cross(com - o, f)
    ms = model.getMuscles()
    for name, tension in muscle_force.items():
        if tension == 0.0:
            continue
        pfds = osim.ArrayPointForceDirection()
        ms.get(name).getGeometryPath().getPointForceDirections(s, pfds)
        for k in range(pfds.getSize()):
            pfd = pfds.get(k)
            frame = pfd.frame()
            if frame.findBaseFrame().getName() not in bodies:
                continue
            p = vec(frame.findStationLocationInGround(s, pfd.point()))
            f = tension * pfd.scale() * vec(pfd.direction())
            force -= f
            moment -= np.cross(p - o, f)
    r = rot(bs.get(child), s)
    return {"force": r.T @ force, "moment": r.T @ moment}


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--osim", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--no-unit", action="store_true", help="skip the per-muscle unit-tension table"
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(p.name for p in args.out_dir.iterdir())
    if existing:
        print(
            f"refusing to overwrite {args.out_dir}: holds {existing}", file=sys.stderr
        )
        return 1
    t0 = time.time()
    log_lines = [
        f"opensim {osim.GetVersion()}  numpy {np.__version__}  python {sys.version.split()[0]}",
        "command: " + " ".join(sys.argv),
    ]
    model, residuals = build_model(args.osim)
    s = model.initSystem()
    u_index = speed_indices(model, s)
    joints = [model.getJointSet().get(f"{j}_{side}") for side in "rl" for j in JOINTS]
    leg_muscles = [
        model.getMuscles().get(i).getName() for i in range(model.getMuscles().getSize())
    ]

    vec_cols = ["fx", "fy", "fz", "mx", "my", "mz"]
    head = ["pose_id", "load_case", "joint", "child_body"]
    rows, ne_rows, kin_rows, unit_rows = [], [], [], []
    poses_out: dict[str, dict[str, float]] = {}
    worst_udot = 0.0
    for pose_id, pose in POSES.items():
        poses_out[pose_id] = set_pose(model, s, pose)
        for j in joints:
            child = j.getChildFrame().findBaseFrame().getName()
            body = model.getBodySet().get(child)
            pelvis = model.getBodySet().get("pelvis")
            r_rel = rot(pelvis, s).T @ rot(body, s)
            p_rel = rot(pelvis, s).T @ (
                vec(body.getPositionInGround(s)) - vec(pelvis.getPositionInGround(s))
            )
            joint_in_child = vec(j.getChildFrame().findTransformInBaseFrame().p())
            kin_rows.append(
                [
                    pose_id,
                    j.getName(),
                    child,
                    *p_rel.tolist(),
                    *r_rel.ravel().tolist(),
                    *joint_in_child.tolist(),
                ]
            )
        for case_id, case in LOAD_CASES.items():
            forces = tensions(model, case)
            udot = hold_static(model, s, residuals, forces, u_index)
            worst_udot = max(worst_udot, udot)
            for j in joints:
                child = j.getChildFrame().findBaseFrame().getName()
                rx = reaction(model, s, j)
                ne = newton_euler(model, s, child, forces)
                rows.append(
                    [
                        pose_id,
                        case_id,
                        j.getName(),
                        child,
                        *rx["force"],
                        *rx["moment"],
                        udot,
                    ]
                )
                ne_rows.append(
                    [pose_id, case_id, j.getName(), child, *ne["force"], *ne["moment"]]
                )
        if args.no_unit:
            continue
        base = {}
        hold_static(model, s, residuals, {}, u_index)
        for j in joints:
            base[j.getName()] = reaction(model, s, j)
        for name in leg_muscles:
            hold_static(model, s, residuals, {name: UNIT_TENSION}, u_index)
            for j in joints:
                rx = reaction(model, s, j)
                d = {k: (rx[k] - base[j.getName()][k]) / UNIT_TENSION for k in rx}
                if np.abs(np.concatenate([d["force"], d["moment"]])).max() < 1e-12:
                    continue
                child = j.getChildFrame().findBaseFrame().getName()
                unit_rows.append(
                    [pose_id, name, j.getName(), child, *d["force"], *d["moment"]]
                )
        log_lines.append(
            f"pose {pose_id}: {len(leg_muscles)} unit cases, {time.time() - t0:.1f} s"
        )

    out = args.out_dir
    write_csv(out / "joint_reaction.csv", head + vec_cols + ["max_abs_udot"], rows)
    write_csv(out / "newton_euler_check.csv", head + vec_cols, ne_rows)
    write_csv(
        out / "pose_kinematics.csv",
        ["pose_id", "joint", "child_body", "px", "py", "pz"]
        + [f"r{i}{j}" for i in range(3) for j in range(3)]
        + ["joint_x", "joint_y", "joint_z"],
        kin_rows,
    )
    if unit_rows:
        write_csv(
            out / "unit_muscle_reaction.csv",
            ["pose_id", "muscle", "joint", "child_body"] + vec_cols,
            unit_rows,
        )
    bodies = []
    for b in model.getBodySet():
        inertia = b.getInertia()
        moments, products = vec(inertia.getMoments()), vec(inertia.getProducts())
        bodies.append(
            [b.getName(), b.getMass(), *vec(b.getMassCenter()), *moments, *products]
        )
    write_csv(
        out / "body_inertia.csv",
        [
            "body",
            "mass",
            "com_x",
            "com_y",
            "com_z",
            "ixx",
            "iyy",
            "izz",
            "ixy",
            "ixz",
            "iyz",
        ],
        bodies,
    )
    cases = {k: tensions(model, v) for k, v in LOAD_CASES.items()}
    (out / "load_cases.json").write_text(
        json.dumps(cases, indent=1, sort_keys=True) + "\n"
    )
    (out / "poses.json").write_text(
        json.dumps(poses_out, indent=1, sort_keys=True) + "\n"
    )
    log_lines.append(
        f"gravity {vec(model.getGravity()).tolist()}  total mass {model.getTotalMass(s)}"
    )
    log_lines.append(f"worst max|udot| while held static: {worst_udot:.3e}")
    log_lines.append(f"wall {time.time() - t0:.1f} s")
    (out / "run.log").write_text("\n".join(log_lines) + "\n")
    print("\n".join(log_lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
