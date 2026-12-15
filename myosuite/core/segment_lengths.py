# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint-centre segment lengths of a model or an OpenSim file, and per-segment factors.

The measured segments are joint-centre distances between body origins (the bodies of
the gait2392, gait2354 and Rajagopal families, and myo_sim's legs built from them, put
each origin at a joint centre): ``thigh`` hip to knee, ``shank`` knee to ankle,
``foot`` ankle to MTP and ``pelvis_width`` hip to hip. Left and right are averaged.

Thigh and shank are not measured separately: ``leg`` (hip to knee plus knee to ankle)
sets one factor for both. The knee centre's height is a model convention. Every
scaled model of the Camargo, Dimitrov and Scherpereel data is gait2392-based: its
femur and tibia mass centres, which OpenSim's Scale tool scales with the bodies,
give generic lengths of 0.3958 m and 0.4300 m for every subject, against 0.4044 m and
0.4001 m here (Rajagopal-based). Separate ratios would shorten every thigh by 2 % and
lengthen every shank by 7.5 % whatever the subject's anatomy. The leg sum still
carries that convention's +2.6 % (0.8258 m against 0.8045 m).

:func:`segment_factors` turns them into one isotropic factor per segment: a measured
length sets its segments' factor unless it is implausible next to the subject's size
(:data:`PLAUSIBLE_BAND`); ``trunk`` takes what is left of the stature; ``arm`` and
anything else unmeasured take the size ratio. :func:`body_factors` hands each
segment's factor to its bodies, for ``myo_sim.scaling.scale_spec``.

These functions are model mechanics and candidates to move to ``myo_sim``.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path

import mujoco
import numpy as np

MEASURED: tuple[str, ...] = ("leg", "foot", "pelvis_width")
"""Joint-centre lengths that set segment factors (``leg``: hip to knee plus knee to
ankle)."""
MEASURED_SEGMENTS: dict[str, tuple[str, ...]] = {
    "leg": ("thigh", "shank"),
    "foot": ("foot",),
    "pelvis_width": ("pelvis",),
}
"""Segments whose factor each measured length sets."""
PLAUSIBLE_BAND = 0.15
"""Largest relative difference of a measured length's ratio from the subject's size
ratio before the measurement is rejected. Our choice: marker-scaled dataset models
contain implausible segments (hip-centre widths and feet 18-20 % off the legs' size)
that we cannot check without the markers."""
SEGMENTS: tuple[str, ...] = ("pelvis", "thigh", "shank", "foot", "trunk", "arm")
"""Segments with a factor; ``pelvis`` takes the ``pelvis_width`` ratio."""
LENGTH_BODIES: dict[str, tuple[tuple[str, str], ...]] = {
    "thigh": (("femur_r", "tibia_r"), ("femur_l", "tibia_l")),
    "shank": (("tibia_r", "talus_r"), ("tibia_l", "talus_l")),
    "foot": (("talus_r", "toes_r"), ("talus_l", "toes_l")),
    "pelvis_width": (("femur_r", "femur_l"),),
}
"""Body-origin pairs whose distance is each measured length."""
SEGMENT_HEADS: dict[str, str] = {
    "Full Body": "pelvis",
    "lumbar5": "trunk",
    "femur_r": "thigh",
    "femur_l": "thigh",
    "tibia_r": "shank",
    "tibia_l": "shank",
    "talus_r": "foot",
    "talus_l": "foot",
    "humerus_r": "arm",
    "humerus_l": "arm",
}
"""First body of each segment of ``myofullbody`` (v2 included); its descendants follow
until the next head. The pelvis segment holds the root, sacrum and pelvis; the trunk
holds the lumbar spine, thorax, head and shoulder girdle; the arm starts at the humerus."""
_FACTOR_BOUNDS = (0.5, 2.0)


def _floats(text: str | None) -> np.ndarray:
    return np.array((text or "").split(), dtype=float)


def _rot_xyz(angles: np.ndarray) -> np.ndarray:
    """OpenSim orientation: body-fixed X-Y-Z Euler angles."""
    (cx, cy, cz), (sx, sy, sz) = np.cos(angles), np.sin(angles)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ ry @ rz


_FUNCTIONS = (
    "Constant",
    "LinearFunction",
    "SimmSpline",
    "NaturalCubicSpline",
    "MultiplierFunction",
)


def _function(owner: ET.Element) -> ET.Element:
    """The function element of a ``TransformAxis`` or ``MultiplierFunction``."""
    for child in owner:
        if child.tag == "function" and len(child):
            return child[0]
        if child.tag in _FUNCTIONS:
            return child
    raise ValueError(f"no function in <{owner.tag} name={owner.get('name')!r}>")


def _number(elem: ET.Element, tag: str) -> float:
    text = elem.findtext(tag)
    if text is None:
        raise ValueError(f"<{elem.tag} name={elem.get('name')!r}> has no <{tag}>")
    return float(text)


def _value(fn: ET.Element, x: float) -> float:
    """An OpenSim function's value at *x*."""
    if fn.tag == "Constant":
        return _number(fn, "value")
    if fn.tag == "LinearFunction":
        a, b = _floats(fn.findtext("coefficients"))
        return float(a * x + b)
    if fn.tag in ("SimmSpline", "NaturalCubicSpline"):
        xs, ys = _floats(fn.findtext("x")), _floats(fn.findtext("y"))
        if len(xs) < 4:
            return float(np.interp(x, xs, ys))
        from scipy.interpolate import CubicSpline  # noqa: PLC0415

        return float(CubicSpline(xs, ys)(x))
    if fn.tag == "MultiplierFunction":
        return _number(fn, "scale") * _value(_function(fn), x)
    raise NotImplementedError(f"OpenSim function {fn.tag!r} is not supported")


def _joint_transform(joint: ET.Element) -> np.ndarray:
    """Translation of a joint at every coordinate zero, in its parent frame."""
    out = np.zeros(3)
    for axis in joint.iter("TransformAxis"):
        value = _value(_function(axis), 0.0)
        if axis.get("name", "").startswith("translation"):
            out += value * _floats(axis.findtext("axis"))
        elif abs(value) > 1e-12:
            raise NotImplementedError(
                f"joint {joint.get('name')!r} rotates at zero coordinates"
            )
    return out


_Frame = tuple[str, np.ndarray, np.ndarray]  # body, translation, rotation
_LEG_CHAIN = frozenset(
    f"{b}_{s}" for b in ("femur", "tibia", "talus", "calcn", "toes") for s in "rl"
)


def _opensim_joints(root: ET.Element) -> list[tuple[_Frame, _Frame, ET.Element]]:
    """``(parent frame, child frame, joint)`` of each joint of an OpenSim model."""
    out: list[tuple[_Frame, _Frame, ET.Element]] = []
    model = root.find("Model")
    if model is None:
        raise ValueError("not an OpenSim model file")
    if int(root.get("Version", "0")) >= 40000:
        joints = model.find("JointSet/objects")
        for joint in joints if joints is not None else ():
            frames: dict[str, _Frame] = {
                f.get("name", ""): (
                    f.findtext("socket_parent", "").rsplit("/", 1)[-1],
                    _floats(f.findtext("translation")),
                    _rot_xyz(_floats(f.findtext("orientation"))),
                )
                for f in joint.iter("PhysicalOffsetFrame")
            }
            ends: list[_Frame] = []
            for tag in ("socket_parent_frame", "socket_child_frame"):
                name = (
                    joint.findtext(tag) or joint.findtext(f"{tag}_connectee_name") or ""
                )
                ends.append(
                    frames.get(name, (name.rsplit("/", 1)[-1], np.zeros(3), np.eye(3)))
                )
            out.append((ends[0], ends[1], joint))
    else:
        for body in model.iter("Body"):
            for joint in body.findall("Joint/*"):
                parent = (
                    joint.findtext("parent_body", ""),
                    _floats(joint.findtext("location_in_parent")),
                    _rot_xyz(_floats(joint.findtext("orientation_in_parent"))),
                )
                child = (
                    body.get("name", ""),
                    _floats(joint.findtext("location")),
                    _rot_xyz(_floats(joint.findtext("orientation"))),
                )
                out.append((parent, child, joint))
    return out


def opensim_segment_lengths(path: str | Path) -> dict[str, float]:
    """Joint-centre lengths of a (scaled) OpenSim model, at every coordinate zero.

    Reads the joint offsets and the joints' translation functions (the knee's), not
    the scale factors, so it does not depend on the generic model the file was scaled
    from. OpenSim 3 (``location_in_parent``) and 4 (``PhysicalOffsetFrame``) files.

    Args:
        path: ``.osim`` file.

    Returns:
        Each segment of :data:`LENGTH_BODIES` whose bodies are in the file [m].

    Raises:
        NotImplementedError: For a joint of the leg chain whose function the reader
            does not evaluate, or that rotates at zero coordinates.
    """
    joints = _opensim_joints(ET.parse(path).getroot())
    pose: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "pelvis": (np.eye(3), np.zeros(3))
    }
    added = True
    while added:
        added = False
        for (pb, p, rp), (cb, c, rc), joint in joints:
            if pb in pose and cb not in pose and cb in _LEG_CHAIN:
                t = _joint_transform(joint)
                r0, x0 = pose[pb]
                pose[cb] = (r0 @ rp @ rc.T, x0 + r0 @ (p + rp @ (t - rc.T @ c)))
                added = True
    return _lengths({b: x for b, (_, x) in pose.items()})


def _lengths(origins: Mapping[str, np.ndarray]) -> dict[str, float]:
    out = {}
    for seg, pairs in LENGTH_BODIES.items():
        d = [
            float(np.linalg.norm(origins[a] - origins[b]))
            for a, b in pairs
            if a in origins and b in origins
        ]
        if d:
            out[seg] = float(np.mean(d))
    if "thigh" in out and "shank" in out:
        out["leg"] = out["thigh"] + out["shank"]
    return out


def _assembled(model: mujoco.MjModel) -> mujoco.MjData:
    from myo_sim.scaling import assemble_qpos  # noqa: PLC0415

    data = mujoco.MjData(model)
    assemble_qpos(model, data)
    mujoco.mj_forward(model, data)
    return data


def _mesh_extremes(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[tuple[float, int], tuple[float, int]]:
    """``((z, body), (z, body))`` of the lowest and highest mesh vertex."""
    lo, hi = (np.inf, -1), (-np.inf, -1)
    for g in np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH):
        mesh = model.geom_dataid[g]
        v = model.mesh_vert[
            model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh]
            + model.mesh_vertnum[mesh]
        ]
        z = v @ data.geom_xmat[g].reshape(3, 3)[2] + data.geom_xpos[g, 2]
        body = int(model.geom_bodyid[g])
        lo = min(lo, (float(z.min()), body))
        hi = max(hi, (float(z.max()), body))
    return lo, hi


def model_segment_lengths(model: mujoco.MjModel) -> dict[str, float]:
    """Joint-centre lengths, stature and mass of a compiled model.

    Measured in the assembled default pose (``qpos0`` with the couplings satisfied):
    the :data:`LENGTH_BODIES` distances, ``stature`` (lowest to highest mesh vertex)
    and ``mass`` (every body).

    Args:
        model: Compiled model.

    Returns:
        Lengths [m] and ``mass`` [kg].
    """
    data = _assembled(model)
    names = {model.body(b).name: data.xpos[b] for b in range(1, model.nbody)}
    out = _lengths(names)
    (lo, _), (hi, _) = _mesh_extremes(model, data)
    out["stature"] = hi - lo
    out["mass"] = float(model.body_mass.sum())
    return out


def segment_of_bodies(
    spec: mujoco.MjSpec, heads: Mapping[str, str] = SEGMENT_HEADS
) -> dict[str, str]:
    """The segment of every body under the free-joint roots.

    Args:
        spec: Model whose body tree is walked.
        heads: First body of each segment (``body -> segment``).

    Returns:
        ``body -> segment``.

    Raises:
        KeyError: If a head is not in the model, or the root is not a head.
    """
    missing = set(heads) - {b.name for b in spec.bodies}
    if missing:
        raise KeyError(f"segment heads not in the model: {sorted(missing)}")
    out: dict[str, str] = {}

    def walk(body: mujoco.MjsBody, segment: str | None) -> None:
        segment = heads.get(body.name, segment)
        if segment is None:
            raise KeyError(f"root body {body.name!r} is not a segment head")
        out[body.name] = segment
        for child in body.bodies:
            walk(child, segment)

    for root in spec.worldbody.bodies:
        if any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in root.joints):
            walk(root, None)
    return out


def stature_coefficients(
    model: mujoco.MjModel, segments: Mapping[str, str]
) -> dict[str, float]:
    """Each segment's share of the stature: ``stature = sum_s c_s * f_s``.

    With one isotropic factor per segment and the pose fixed, a child body's offset
    scales with its parent's factor and a vertex with its own body's, so the height
    from the lowest to the highest mesh vertex is linear in the factors.

    Args:
        model: Compiled unscaled model.
        segments: ``body -> segment`` (:func:`segment_of_bodies`).

    Returns:
        ``segment -> metres of stature per unit factor``; they sum to the stature.
    """
    data = _assembled(model)
    (z_lo, b_lo), (z_hi, b_hi) = _mesh_extremes(model, data)
    out = dict.fromkeys(sorted(set(segments.values())), 0.0)

    def chain(body: int, z_point: float, sign: float) -> None:
        out[segments[model.body(body).name]] += sign * (z_point - data.xpos[body, 2])
        while (
            model.body_parentid[body] > 0
            and model.body(model.body_parentid[body]).name in segments
        ):
            parent = int(model.body_parentid[body])
            out[segments[model.body(parent).name]] += sign * (
                data.xpos[body, 2] - data.xpos[parent, 2]
            )
            body = parent

    chain(b_hi, z_hi, 1.0)
    chain(b_lo, z_lo, -1.0)
    return out


def measured_lengths(lengths: Mapping[str, float]) -> dict[str, float]:
    """The :data:`MEASURED` lengths of *lengths*: ``leg`` given, or ``thigh + shank``.

    Raises:
        ValueError: For an unknown name, or a thigh or shank without the other.
    """
    unknown = set(lengths) - {*MEASURED, "thigh", "shank"}
    if unknown:
        raise ValueError(
            f"unknown segment lengths {sorted(unknown)}; expected {MEASURED}"
        )
    out = {s: float(lengths[s]) for s in MEASURED if s in lengths}
    parts = [s for s in ("thigh", "shank") if s in lengths]
    if "leg" not in out and parts:
        if len(parts) == 1:
            raise ValueError("give both thigh and shank, or leg")
        out["leg"] = float(lengths["thigh"] + lengths["shank"])
    return out


def segment_factors(
    lengths: Mapping[str, float],
    model_lengths: Mapping[str, float],
    coefficients: Mapping[str, float],
    height: float | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """One isotropic factor per segment of :data:`SEGMENTS`, and the rejected lengths.

    * The size ratio is ``height`` over the model's stature; without a height, the
      ``leg`` ratio.
    * A measured length (:data:`MEASURED`) gives its segments (:data:`MEASURED_SEGMENTS`)
      subject length over model length, unless that ratio is more than
      :data:`PLAUSIBLE_BAND` from the size ratio: then it is rejected and its
      segments take the size ratio.
    * ``trunk`` takes what is left of the stature (:func:`stature_coefficients`);
      without a height, the size ratio.
    * Every other unmeasured segment takes the size ratio.

    Args:
        lengths: Subject's joint-centre lengths [m] (:func:`measured_lengths`).
        model_lengths: The model's (:func:`model_segment_lengths`).
        coefficients: :func:`stature_coefficients` of the model.
        height: Subject's stature [m], if known.

    Returns:
        ``segment -> factor``, and ``length -> {"length_m", "factor",
        "size_ratio"}`` of each rejected length.

    Raises:
        ValueError: Without a height and a leg length, for an unknown length, or
            for a factor outside 0.5 to 2.
    """
    measured = measured_lengths(lengths)
    ratio = {s: v / model_lengths[s] for s, v in measured.items()}
    if height is not None:
        size = height / model_lengths["stature"]
    elif "leg" in ratio:
        size = ratio["leg"]
    else:
        raise ValueError("need a height, or a leg (thigh and shank) length")
    rejected = {
        s: {"length_m": measured[s], "factor": r, "size_ratio": size}
        for s, r in ratio.items()
        if abs(r / size - 1.0) > PLAUSIBLE_BAND
    }
    out = dict.fromkeys(SEGMENTS, size)
    for s, r in ratio.items():
        if s not in rejected:
            out.update(dict.fromkeys(MEASURED_SEGMENTS[s], r))
    if height is not None:
        # plain additions in name order: the rounding follows neither the mapping's
        # order nor sum()'s choice of compensated summation by element type
        rest = 0.0
        for s, c in sorted(coefficients.items()):
            if s != "trunk":
                rest += c * out[s]
        out["trunk"] = (height - rest) / coefficients["trunk"]
    bad = {
        s: f for s, f in out.items() if not _FACTOR_BOUNDS[0] <= f <= _FACTOR_BOUNDS[1]
    }
    if bad:
        raise ValueError(f"segment factors outside {_FACTOR_BOUNDS}: {bad}")
    return out, rejected


def body_factors(
    segments: Mapping[str, str], factors: Mapping[str, float]
) -> dict[str, float]:
    """``body -> factor`` for ``scale_spec``, every body named.

    Args:
        segments: ``body -> segment`` (:func:`segment_of_bodies`).
        factors: ``segment -> factor`` (:func:`segment_factors`).
    """
    return {b: float(factors[s]) for b, s in segments.items()}


__all__ = [
    "LENGTH_BODIES",
    "MEASURED",
    "MEASURED_SEGMENTS",
    "PLAUSIBLE_BAND",
    "SEGMENTS",
    "SEGMENT_HEADS",
    "body_factors",
    "measured_lengths",
    "model_segment_lengths",
    "opensim_segment_lengths",
    "segment_factors",
    "segment_of_bodies",
    "stature_coefficients",
]
