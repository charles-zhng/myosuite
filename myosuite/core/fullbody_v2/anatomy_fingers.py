# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""P2.9: the articulated hands (``enable_fingers=True``).

myo_sim's hands (2nd-Hand finger and MoBL-ARMS thumb kinematics) are kept by
``enable_fingers``; this pass (toggle ``fix_hands``) edits them and does
nothing while the fingers are removed, so the model without fingers is
unchanged. Values and sources are in ``data/finger_params.json``.

* **Names.** Four right-hand joints carry no side suffix in myo_sim
  (``cmc_flexion``, ``cmc_abduction``, ``md3_flexion``, ``pm4_flexion``); they
  become ``*_r`` like every other right-side joint. Nothing in the spec refers
  to them by name (no equality, fixed tendon, joint actuator or joint sensor);
  the OpenSim coordinate maps of ``biomech_refs`` still use the old names and
  are resolved through
  :func:`~myosuite.biomechanics.fullbody_parity.resolve_joint`.
* **Ranges.** Finger MCP/PIP/DIP and thumb MCP/IP ranges from the AAOS
  goniometric norms (MCP hyperextension 45 deg, PIP flexion 100 deg, thumb MCP
  50/0, IP 80/20); thumb CMC ranges from White et al. (2018), converted from
  the clinical angle between metacarpals 1 and 2 to the model's oblique
  2nd-Hand axes (:func:`thumb_cmc_angles`). Both hands get the same values;
  the left joints are mirrored so that equal values are equal postures.
* **Collision.** Every hand collision geom gets the contact bit
  ``hand_contact_bit`` on ``contype`` and ``conaffinity``, so the fingers, palm
  and thumb (and the two hands) collide with each other with the hand geoms'
  own parameters (those of :mod:`~myosuite.core.fullbody_v2.contacts` when that
  pass is on), and still with the floor; the rest of the body keeps colliding
  with the floor only. myo_sim's excludes between neighbouring proximal
  phalanges (2-3, 3-4, 4-5) are deleted, and three proximal-phalanx capsules
  are thinned so that no pair of colliding hand geoms is within its 2 mm
  contact margin (the sum of the geoms' 1 mm margins) at the neutral pose.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.contacts import HAND_GEOMS, SIDES, side_names

PARAMS_FILE = Path(__file__).resolve().parent / "data" / "finger_params.json"

_EQ_JOINT = int(mujoco.mjtEq.mjEQ_JOINT)
_TRN_JOINT = (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
_OBJ_JOINT = int(mujoco.mjtObj.mjOBJ_JOINT)


@cache
def load_finger_params() -> Mapping[str, Any]:
    """Parsed ``data/finger_params.json`` (cached)."""
    return json.loads(PARAMS_FILE.read_text())


def renames() -> dict[str, str]:
    """Old -> new name of the unsuffixed right-hand joints."""
    return dict(load_finger_params()["rename"])


def joint_ranges() -> dict[str, tuple[float, float]]:
    """``{joint stem: (low, high)}`` [rad] of every edited hand joint (``_r``/``_l`` appended)."""
    out = {}
    for group in load_finger_params()["ranges"].values():
        lo, hi = (np.radians(float(c["value"])) for c in group["range"])
        for stem in group["joints"]:
            out[stem] = (float(lo), float(hi))
    return out


def proxy_radii() -> dict[str, float]:
    """``{geom stem: radius [m]}`` of the resized hand collision capsules."""
    return {
        k: float(v["value"]) for k, v in load_finger_params()["proxy_radii"].items()
    }


def hand_contact_bit() -> int:
    """The ``contype``/``conaffinity`` bit shared by the hand collision geoms."""
    return int(load_finger_params()["hand_contact_bit"]["value"])


def rename_right_joints(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Give the unsuffixed right-hand joints their ``_r`` suffix, with their references.

    Raises:
        ValueError: If a joint is missing under both names.
    """
    for old, new in renames().items():
        joint = spec.joint(old)
        if joint is None:
            if spec.joint(new) is None:
                raise ValueError(f"Hand joint {old!r} / {new!r} not found")
            continue
        joint.name = new
        for eq in spec.equalities:
            if int(eq.type) == _EQ_JOINT:
                eq.name1 = new if eq.name1 == old else eq.name1
                eq.name2 = new if eq.name2 == old else eq.name2
        for act in spec.actuators:
            if int(act.trntype) in _TRN_JOINT and act.target == old:
                act.target = new
        for sensor in spec.sensors:
            if int(sensor.objtype) == _OBJ_JOINT and sensor.objname == old:
                sensor.objname = new
    return spec


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Rename, re-range and make self-colliding the hands of *spec*, in place.

    A no-op unless ``cfg.enable_fingers``. Idempotent.

    Args:
        spec: Uncompiled full-body spec with myo_sim's hands.
        cfg: Builder config.

    Returns:
        *spec*.

    Raises:
        ValueError: If a hand joint or collision geom is missing, or a geom
            listed in ``proxy_radii`` is not a capsule.
    """
    if not cfg.enable_fingers:
        return spec
    rename_right_joints(spec)
    for stem, (lo, hi) in joint_ranges().items():
        for side in SIDES:
            joint = spec.joint(f"{stem}_{side}")
            if joint is None:
                raise ValueError(f"Hand joint {stem}_{side} not found")
            joint.range = [lo, hi]
            joint.limited = int(mujoco.mjtLimited.mjLIMITED_TRUE)
    for stem, radius in proxy_radii().items():
        for side in SIDES:
            geom = spec.geom(f"{stem}_{side}")
            if geom is None or int(geom.type) != int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                raise ValueError(f"Hand capsule {stem}_{side} not found")
            geom.size = [radius, geom.size[1], geom.size[2]]
    bit = hand_contact_bit()
    for name in side_names(HAND_GEOMS):
        geom = spec.geom(name)
        if geom is None:
            raise ValueError(f"Hand collision geom {name!r} not found")
        geom.contype = int(geom.contype) | bit
        geom.conaffinity = int(geom.conaffinity) | bit
    hand = set(side_names(HAND_GEOMS))
    hand_bodies = {b.name for b in spec.bodies if any(g.name in hand for g in b.geoms)}
    for ex in list(spec.excludes):
        if ex.bodyname1 in hand_bodies and ex.bodyname2 in hand_bodies:
            spec.delete(ex)
    return spec


def hand_geom_ids(model: mujoco.MjModel, side: str) -> list[int]:
    """Ids of the colliding geoms of one hand (:data:`~.contacts.HAND_GEOMS`)."""
    return [model.geom(f"{stem}_{side}").id for stem in HAND_GEOMS]


def palm_frame(data: mujoco.MjData, model: mujoco.MjModel, side: str) -> np.ndarray:
    """``(3, 3)`` rows: distal (along metacarpal 2), radial, palmar unit vectors.

    *palmar* is the direction a fingertip moves under positive middle-finger MCP
    flexion, orthogonalised; needs ``mj_kinematics`` (``xpos``, ``xaxis``).
    """
    xpos = lambda b: data.xpos[model.body(f"{b}_{side}").id]  # noqa: E731
    distal = xpos("2proxph") - xpos("secondmc")
    distal /= np.linalg.norm(distal)
    radial = xpos("2proxph") - xpos("5proxph")
    radial -= radial @ distal * distal
    radial /= np.linalg.norm(radial)
    axis = data.xaxis[model.joint(f"mcp3_flexion_{side}").id]
    palmar = np.cross(axis, xpos("distph3") - xpos("3proxph"))
    palmar -= palmar @ distal * distal + palmar @ radial * radial
    palmar /= np.linalg.norm(palmar)
    return np.stack([distal, radial, palmar])


def thumb_cmc_angles(
    model: mujoco.MjModel, data: mujoco.MjData, side: str
) -> tuple[float, float]:
    """Clinical thumb CMC angles [deg]: metacarpal 1 against metacarpal 2.

    Returns:
        ``(radial, palmar)``: the angle of metacarpal 1 from metacarpal 2
        projected on the palm plane (positive radial, i.e. CMC extension) and on
        the plane normal to the palm through metacarpal 2 (positive palmar
        abduction), as a goniometer on the two metacarpals measures them.
    """
    distal, radial, palmar = palm_frame(data, model, side)
    mc1 = (
        data.xpos[model.body(f"proximal_thumb_{side}").id]
        - (data.xpos[model.body(f"firstmc_{side}").id])
    )
    return (
        float(np.degrees(np.arctan2(mc1 @ radial, mc1 @ distal))),
        float(np.degrees(np.arctan2(mc1 @ palmar, mc1 @ distal))),
    )
