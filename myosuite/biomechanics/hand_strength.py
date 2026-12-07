# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Hand self-contact scenarios and grip / key-pinch strength of ``myofullbody_v2`` (CPU MuJoCo).

Each scenario runs the full body without gravity, both wrists locked at neutral
(joint equalities on ``deviation``/``flexion``) and, except ``floor``, both
hands welded to the world in their ``qpos0`` pose, from ``qpos0`` with a fixed
excitation:

* ``fist``: finger flexors (FDS, FDP), intrinsics (interossei, lumbricals) and
  the thumb flexor and opponens (FPL, OP) at 1;
* ``pinch``: the index muscles of ``fist`` and the thumb's at 1, the other
  fingers relaxed; the key-pinch force is the normal force of the thumb on the
  index (no gauge between them);
* ``grip``: ``fist`` around a fixed cylinder of :data:`GRIP_DIAMETER` lying
  across each palm along the MCP heads; the grip force is the force of the
  fingers (index to little) on the cylinder toward the palm, as a dynamometer
  handle measures it;
* ``floor``: muscles off, each palm pushed with :data:`FLOOR_PUSH` onto a fixed
  box (the hand welds are dropped; the arm and body follow).

The hand-hand penetration, contact count and constraint rows of every step
are recorded. Muscle names: the right arm's carry no suffix in myo_sim (``FDS2``),
the left ``_l``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.anatomy_fingers import hand_geom_ids, palm_frame
from myosuite.core.fullbody_v2.contacts import HAND_GEOMS, SIDES

LB_TO_N = 4.4482216152605
"""Pound-force to newton."""

GRIP_NORM_N = 121.0 * LB_TO_N
"""Grip strength [N] of right hands of men aged 20-24: 121.0 lb (SD 20.6, n = 29),
Jamar dynamometer at the second handle position, seated, elbow at 90 deg, mean of
three trials. Mathiowetz V, Kashman N, Volland G, Weber K, Dowe M, Rogers S
(1985) Arch Phys Med Rehabil 66:69-72, Table 2 (read in full)."""

GRIP_NORM_SD_N = 20.6 * LB_TO_N

KEY_PINCH_NORM_N = 26.0 * LB_TO_N
"""Key (lateral) pinch [N], right hands of men aged 20-24: 26.0 lb (SD 3.5), B&L
pinch gauge between the thumb pad and the lateral side of the index middle
phalanx. Mathiowetz et al. (1985) Table 4."""

KEY_PINCH_NORM_SD_N = 3.5 * LB_TO_N

GRIP_DIAMETER = 0.040
"""Grip cylinder diameter [m]; the Jamar's second handle position grips 4.8 cm
(1 7/8 in) between the handles."""

FLOOR_PUSH = 350.0
"""Force [N] pushing each palm onto the floor box: about half the weight of a
70 kg body, a push-up's load per hand."""

FINGER_FLEXORS = tuple(f"{m}{d}" for m in ("FDS", "FDP") for d in range(2, 6))
INTRINSICS = tuple(f"{m}{d}" for m in ("RI", "LU_RB", "UI_UB") for d in range(2, 6))
THUMB_FLEXORS = ("FPL", "OP")
INDEX_MUSCLES = ("FDS2", "FDP2", "RI2", "LU_RB2", "UI_UB2")
WRIST_JOINTS = ("deviation", "flexion")
GRIP_HALF_LENGTH = 0.03
"""Half length [m] of the grip cylinder, centred between the MCP heads: it spans
the index to little fingers (MCP heads 2 and 5 are 42 mm apart), so the thumb
closes on its radial end."""

GRIP_OPEN_THUMB = ("cmc_flexion",)
"""Thumb joints started at their upper limit (CMC extension, radially) in ``grip``,
so the thumb starts clear of the cylinder."""

SCENARIOS = ("fist", "pinch", "grip", "floor")


def muscle(model: mujoco.MjModel, stem: str, side: str) -> int:
    """Actuator id of muscle *stem* on *side* (``FDS2`` / ``FDS2_l``).

    Raises:
        KeyError: If neither name exists.
    """
    for name in (f"{stem}_{side}", stem if side == "r" else None):
        if (
            name
            and (a := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)) >= 0
        ):
            return int(a)
    raise KeyError(f"muscle {stem} ({side}) not found")


def scenario_ctrl(model: mujoco.MjModel, scenario: str) -> np.ndarray:
    """``(nu,)`` excitation of *scenario* on both hands."""
    stems: Sequence[str] = {
        "fist": FINGER_FLEXORS + INTRINSICS + THUMB_FLEXORS,
        "grip": FINGER_FLEXORS + INTRINSICS + THUMB_FLEXORS,
        "pinch": INDEX_MUSCLES + THUMB_FLEXORS,
        "floor": (),
    }[scenario]
    ctrl = np.zeros(model.nu)
    for side in SIDES:
        for stem in stems:
            ctrl[muscle(model, stem, side)] = 1.0
    return ctrl


def joint(model: mujoco.MjModel, stem: str, side: str) -> int:
    """Joint id of *stem* on *side*; the right side falls back to myo_sim's
    unsuffixed names (``cmc_flexion``) of the hand without the P2.9 pass.

    Raises:
        KeyError: If neither name exists.
    """
    for name in (f"{stem}_{side}", stem if side == "r" else None):
        if (
            name
            and (j := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)) >= 0
        ):
            return int(j)
    raise KeyError(f"joint {stem} ({side}) not found")


def _kinematics(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return data


def _support(
    model: mujoco.MjModel, data: mujoco.MjData, g: int, n: np.ndarray
) -> float:
    """Largest ``x . n`` over geom *g* (capsule exact, other types by bounding sphere)."""
    c = data.geom_xpos[g] @ n
    if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        axis = data.geom_xmat[g].reshape(3, 3)[:, 2]
        return float(c + model.geom_size[g][1] * abs(axis @ n) + model.geom_size[g][0])
    return float(c + model.geom_rbound[g])


def rig_spec(cfg: FullbodyV2SpecConfig, scenario: str) -> mujoco.MjSpec:
    """Full-body spec of *cfg* rigged for *scenario* (see the module docstring).

    Raises:
        ValueError: If *cfg* has no fingers or *scenario* is unknown.
    """
    if not cfg.enable_fingers:
        raise ValueError("hand scenarios need enable_fingers=True")
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    spec = build_fullbody_v2_spec(cfg)
    for key in list(spec.keys):
        spec.delete(key)
    spec.option.gravity = [0.0, 0.0, 0.0]
    model = spec.compile()
    data = _kinematics(model)
    for side in SIDES:
        for joint in WRIST_JOINTS:
            eq = spec.add_equality(
                type=mujoco.mjtEq.mjEQ_JOINT, name1=f"{joint}_{side}"
            )
            eq.name = f"rig_lock_{joint}_{side}"
            eq.data = np.zeros(mujoco.mjNEQDATA)
        if scenario != "floor":
            eq = spec.add_equality(
                type=mujoco.mjtEq.mjEQ_WELD,
                objtype=mujoco.mjtObj.mjOBJ_BODY,
                name1=f"lunate_{side}",
            )
            eq.name = f"rig_weld_{side}"
            data_w = np.zeros(mujoco.mjNEQDATA)
            data_w[10] = 1.0  # torquescale; zero relpose quat = qpos0 pose
            eq.data = data_w
        frame = palm_frame(data, model, side)
        distal, radial, palmar = frame
        if scenario == "grip":
            mcp = np.mean(
                [data.xpos[model.body(f"{d}proxph_{side}").id] for d in range(2, 6)],
                axis=0,
            )
            mc = [
                model.geom(n).id
                for n in (f"{s}_{side}" for s in HAND_GEOMS)
                if "mcsk" in n and not n.startswith("1")
            ]
            surface = max(_support(model, data, g, palmar) for g in mc)
            r = GRIP_DIAMETER / 2
            centre = mcp - 0.01 * distal
            centre = centre + (surface + r + 0.001 - centre @ palmar) * palmar
            _add_world_geom(
                spec,
                f"rig_grip_{side}",
                mujoco.mjtGeom.mjGEOM_CYLINDER,
                [r, GRIP_HALF_LENGTH, 0.0],
                centre,
                _frame(radial, distal),
            )
        if scenario == "floor":
            ids = hand_geom_ids(model, side)
            surface = max(_support(model, data, g, palmar) for g in ids)
            centre = np.mean([data.geom_xpos[g] for g in ids], axis=0)
            half = 0.02
            centre = centre + (surface + 0.002 + half - centre @ palmar) * palmar
            _add_world_geom(
                spec,
                f"rig_floor_{side}",
                mujoco.mjtGeom.mjGEOM_BOX,
                [0.15, 0.15, half],
                centre,
                _frame(palmar, distal),
            )
    return spec


def _frame(z: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Right-handed rotation whose z axis is *z* and x axis *x* (orthogonalised)."""
    z = z / np.linalg.norm(z)
    x = x - (x @ z) * z
    x = x / np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def _add_world_geom(
    spec: mujoco.MjSpec,
    name: str,
    kind: mujoco.mjtGeom,
    size: Sequence[float],
    pos: np.ndarray,
    rot: np.ndarray,
) -> None:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rot).ravel())
    spec.worldbody.add_geom(
        name=name,
        type=kind,
        size=list(size),
        pos=list(pos),
        quat=list(quat),
        contype=1,
        conaffinity=1,
        group=3,
    )


@dataclasses.dataclass(frozen=True)
class ScenarioResult:
    """Peaks and forces of one scenario run.

    Attributes:
        scenario: Scenario name.
        max_contacts: Largest ``ncon``.
        max_constraints: Largest ``nefc``.
        max_hand_contacts: Largest number of hand-hand contacts.
        max_self_penetration: Deepest hand-hand penetration [m] (0 if none).
        max_object_penetration: Deepest hand-object (rig geom) penetration [m].
        force: Scenario force over the last :data:`AVERAGE_S` [N]: grip
            (fingers on the cylinders), key pinch (thumb on index) or floor
            (hands on the boxes); mean of the two hands; ``nan`` for ``fist``.
        force_per_side: ``{side: force}``.
        thumb_force_per_side: Grip only: the thumb's force on the cylinder toward
            the palm.
        finite: The state stayed finite.
        overflow: CPU arena warnings raised (``CONTACTFULL``, ``CNSTRFULL``).
    """

    scenario: str
    max_contacts: int
    max_constraints: int
    max_hand_contacts: int
    max_self_penetration: float
    max_object_penetration: float
    force: float
    force_per_side: dict[str, float]
    thumb_force_per_side: dict[str, float]
    finite: bool
    overflow: tuple[str, ...]


AVERAGE_S = 0.2
"""Window [s] at the end of a run over which forces are averaged."""


def _contact_world_force(
    model: mujoco.MjModel, data: mujoco.MjData, i: int
) -> np.ndarray:
    """Force [N] on ``geom2`` of contact *i*, world frame."""
    f = np.zeros(6)
    mujoco.mj_contactForce(model, data, i, f)
    return data.contact.frame[i].reshape(3, 3).T @ f[:3]


def scenario_data(model: mujoco.MjModel, scenario: str) -> mujoco.MjData:
    """Initial state of *scenario* on a compiled rig: pose, excitation, palm pushes.

    ``qpos0`` (the thumb opened to its upper CMC limits for ``grip``),
    :func:`scenario_ctrl` and, for ``floor``, :data:`FLOOR_PUSH` on each
    ``lunate`` toward its palm; ``mj_forward`` done.
    """
    data = mujoco.MjData(model)
    if scenario == "grip":
        for s in SIDES:
            for stem in GRIP_OPEN_THUMB:
                j = joint(model, stem, s)
                data.qpos[model.jnt_qposadr[j]] = model.jnt_range[j, 1]
    mujoco.mj_forward(model, data)
    data.ctrl[:] = scenario_ctrl(model, scenario)
    if scenario == "floor":
        for s in SIDES:
            push = FLOOR_PUSH * palm_frame(data, model, s)[2]
            data.xfrc_applied[model.body(f"lunate_{s}").id, :3] = push
    return data


def run_scenario(
    cfg: FullbodyV2SpecConfig,
    scenario: str,
    duration: float = 0.8,
    spec: mujoco.MjSpec | None = None,
) -> ScenarioResult:
    """Run *scenario* on CPU MuJoCo for *duration* s and record its peaks and forces.

    Args:
        cfg: Builder config (needs ``enable_fingers``).
        scenario: One of :data:`SCENARIOS`.
        duration: Simulated time [s].
        spec: A rig already built by :func:`rig_spec` (otherwise built here).
    """
    model = (spec or rig_spec(cfg, scenario)).compile()
    data = scenario_data(model, scenario)
    frames = {s: palm_frame(data, model, s) for s in SIDES}
    hand = {s: set(hand_geom_ids(model, s)) for s in SIDES}
    all_hand = hand["r"] | hand["l"]
    thumb = {
        s: {
            model.geom(f"{n}_{s}").id
            for n in HAND_GEOMS
            if "thumb" in n or n == "1mcskin"
        }
        for s in SIDES
    }
    index = {
        s: {
            g
            for g in hand[s]
            if model.body(int(model.geom_bodyid[g])).name
            in (f"2proxph_{s}", f"midph2_{s}", f"distph2_{s}")
        }
        for s in SIDES
    }
    fingers = {
        s: {
            g
            for g in hand[s]
            if "ph" in model.body(int(model.geom_bodyid[g])).name and g not in thumb[s]
        }
        for s in SIDES
    }
    rig = {
        s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"rig_{k}_{s}")
        for s in SIDES
        for k in ("grip", "floor")
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"rig_{k}_{s}") >= 0
    }
    steps = int(round(duration / model.opt.timestep))
    avg_from = steps - int(round(AVERAGE_S / model.opt.timestep))
    peaks = dict(con=0, efc=0, hand=0, self_pen=0.0, obj_pen=0.0)
    force_sum = {s: 0.0 for s in SIDES}
    thumb_sum = {s: 0.0 for s in SIDES}
    finite = True
    for k in range(steps):
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            finite = False
            break
        peaks["con"] = max(peaks["con"], int(data.ncon))
        peaks["efc"] = max(peaks["efc"], int(data.nefc))
        n_hand = 0
        step_force = {s: 0.0 for s in SIDES}
        step_thumb = {s: 0.0 for s in SIDES}
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            pen = max(0.0, -float(c.dist))
            if g1 in all_hand and g2 in all_hand:
                n_hand += 1
                peaks["self_pen"] = max(peaks["self_pen"], pen)
            for s in SIDES:
                obj = rig.get(s, -2)
                if obj in (g1, g2) and (g1 in hand[s] or g2 in hand[s]):
                    peaks["obj_pen"] = max(peaks["obj_pen"], pen)
                    if k < avg_from:
                        continue
                    other = g2 if g1 == obj else g1
                    f2 = _contact_world_force(model, data, i)
                    on_obj = f2 if g2 == obj else -f2
                    if scenario == "grip":
                        toward_palm = float(-on_obj @ frames[s][2])
                        if other in fingers[s]:
                            step_force[s] += toward_palm
                        elif other in thumb[s]:
                            step_thumb[s] += toward_palm
                    else:
                        step_force[s] += float(on_obj @ frames[s][2])
                if scenario == "pinch" and k >= avg_from:
                    if (g1 in thumb[s] and g2 in index[s]) or (
                        g2 in thumb[s] and g1 in index[s]
                    ):
                        f = np.zeros(6)
                        mujoco.mj_contactForce(model, data, i, f)
                        step_force[s] += float(f[0])
        peaks["hand"] = max(peaks["hand"], n_hand)
        if k >= avg_from:
            for s in SIDES:
                force_sum[s] += step_force[s]
                thumb_sum[s] += step_thumb[s]
    n_avg = max(steps - avg_from, 1)
    per_side = {s: force_sum[s] / n_avg for s in SIDES}
    overflow = tuple(
        name
        for name, w in (
            ("CONTACTFULL", mujoco.mjtWarning.mjWARN_CONTACTFULL),
            ("CNSTRFULL", mujoco.mjtWarning.mjWARN_CNSTRFULL),
        )
        if data.warning[int(w)].number > 0
    )
    return ScenarioResult(
        scenario=scenario,
        max_contacts=peaks["con"],
        max_constraints=peaks["efc"],
        max_hand_contacts=peaks["hand"],
        max_self_penetration=peaks["self_pen"],
        max_object_penetration=peaks["obj_pen"],
        force=float(np.mean(list(per_side.values())))
        if scenario != "fist"
        else float("nan"),
        force_per_side=per_side,
        thumb_force_per_side={s: thumb_sum[s] / n_avg for s in SIDES},
        finite=finite,
        overflow=overflow,
    )


def strength_report(cfg: FullbodyV2SpecConfig | None = None) -> dict[str, Any]:
    """Grip and key-pinch force of *cfg* (default: fingers on) against Mathiowetz 1985."""
    cfg = cfg or FullbodyV2SpecConfig(enable_fingers=True)
    grip = run_scenario(cfg, "grip", duration=1.0)
    pinch = run_scenario(cfg, "pinch", duration=1.0)
    return {
        "grip_n": grip.force,
        "grip_per_side_n": grip.force_per_side,
        "grip_thumb_n": grip.thumb_force_per_side,
        "grip_norm_n": GRIP_NORM_N,
        "grip_ratio": grip.force / GRIP_NORM_N,
        "key_pinch_n": pinch.force,
        "key_pinch_per_side_n": pinch.force_per_side,
        "key_pinch_norm_n": KEY_PINCH_NORM_N,
        "key_pinch_ratio": pinch.force / KEY_PINCH_NORM_N,
        "grip_result": dataclasses.asdict(grip),
        "pinch_result": dataclasses.asdict(pinch),
    }
