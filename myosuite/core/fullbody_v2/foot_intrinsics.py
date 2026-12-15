# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Plantar intrinsic foot muscles (``enable_foot_intrinsics``, opt-in).

myo_sim's foot has no intrinsic muscles. Its toes are one segment per foot on
one oblique MTP hinge, and the optional midfoot pass adds one sagittal arch
hinge. The muscles can therefore act only on toe (MTP) flexion and, with the
midfoot joint, on the arch. Abduction and adduction of the toes and the
interphalangeal joints do not exist in the model, so:

* modelled individually, from Kusagawa et al. (2023, :data:`ARCHITECTURE`):
  abductor hallucis (``abdhal``), flexor digitorum brevis (``fdb``) and abductor
  digiti minimi (``abddm``), which run from the calcaneus to the toes and span
  the arch; quadratus plantae (``quadpl``), which pulls the flexor digitorum
  longus tendon from the calcaneus and so follows that tendon to the toes; and
  flexor hallucis brevis (``fhb``, both heads), which runs from the
  cuboid and lateral cuneiform to the hallux and does not span the
  Chopart joint;
* left out: adductor hallucis (its action on the model's joints would be its
  adduction pull projected onto the oblique MTP axis; the transverse head acts
  only in adduction), and the lumbricals, interossei and flexor digiti minimi
  brevis (no architecture read: Kura et al. 1997 tabulate them, but the full
  text was not accessible).

Each muscle is a native rigid-tendon MuJoCo muscle on a spatial tendon:

* peak force: its cross-section times the specific tension that ``fhl`` and
  ``fdl`` of the same body imply against their MRI cross-section before
  strength factors (:func:`specific_tension`: 44.3 N/cm^2 native, 54.5
  elastic); strength variants then scale them with the leg region;
* optimal fibre length: the measured fibre length times the cosine of the
  pennation angle;
* tendon slack length: fibres at optimal length in the neutral pose (ankle,
  toes and midfoot at 0), the unloaded posture in which the fibre lengths
  were measured;
* curve shape, speed and activation dynamics: those of ``fhl`` in the same spec.

Attachments are anatomical (origins and insertions from Jastifer 2023, Table 1)
on myo_sim's foot meshes, right foot in the ``calcn_r`` frame (x anterior, y up,
z lateral), left foot mirrored. The tendons crossing the MTP wrap over a cylinder
on its axis with the metatarsal-head radius of their ray (Caravaggi et al.
2009, Table 2). With the midfoot pass, a point distal to the Chopart line is on
the forefoot, so the muscles from the calcaneus span the midfoot hinge.

The pass runs before subject scaling, after every other geometry pass.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from myosuite.core.fullbody_v2.anatomy_midfoot_neck import (
    TOE_JOINT,
    forefoot_body,
    on_forefoot,
)
from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig
from myosuite.core.fullbody_v2.data.midfoot_params import load_midfoot_params
from myosuite.core.fullbody_v2.toe_flexors import PCSA_CM2

SIDES = ("r", "l")


@dataclass(frozen=True)
class Architecture:
    """Measured architecture of one muscle (mean of 26 young men).

    Attributes:
        pcsa_cm2: Physiological cross-section [cm^2] (volume x cos(pennation) /
            fibre length).
        fibre_length: Fibre length [m].
        pennation_deg: Pennation angle [deg].
    """

    pcsa_cm2: float
    fibre_length: float
    pennation_deg: float


ARCHITECTURE: dict[str, Architecture] = {
    "abdhal": Architecture(7.81, 0.0256, 16.5),
    "fdb": Architecture(5.99, 0.0272, 11.4),
    "abddm": Architecture(5.15, 0.0283, 19.1),
    "quadpl": Architecture(2.51, 0.0432, 8.1),
    "fhb": Architecture(6.33, 0.0203, 7.8),
}
"""Kusagawa et al. (2023) J Foot Ankle Res 16:75, Table 1 and Results: MRI volume
and muscle length of the right foot in 26 young men (171.5 +- 5.2 cm), fibre
length from Kura et al. (1997)'s cadaver fibre-to-muscle-length ratios,
pennation from Ledoux et al. (2001). SD of the cross-section 0.5-1.5 cm^2."""

METATARSAL_HEAD_RADII = (0.0092, 0.0075, 0.0069, 0.0067, 0.0059)
"""Metatarsal-head radii MH1-5 [m], ultrasound (Caravaggi et al. 2009, J Exp
Biol 212:2491, Table 2)."""

PULLEYS: dict[str, float] = {
    "mth1": METATARSAL_HEAD_RADII[0],
    "mth25": float(np.mean(METATARSAL_HEAD_RADII[1:])),
    "mth5": METATARSAL_HEAD_RADII[4],
}
"""Pulley radius [m] by ray: the hallux, the lesser toes (mean of MH2-5) and the
fifth toe."""

Point = tuple[str, tuple[float, float, float]]

PATHS: dict[str, tuple[tuple[Point, ...], str | None]] = {
    "abdhal": (
        (
            ("rear", (0.008, -0.004, -0.028)),
            ("rear", (0.065, 0.006, -0.034)),
            ("rear", (0.168, -0.006, -0.032)),
            ("toes", (0.012, -0.007, -0.032)),
        ),
        "mth1",
    ),
    "fdb": (
        (
            ("rear", (0.012, -0.007, -0.008)),
            ("rear", (0.090, -0.003, 0.004)),
            ("rear", (0.160, -0.009, 0.006)),
            ("toes", (0.025, -0.007, 0.012)),
        ),
        "mth25",
    ),
    "abddm": (
        (
            ("rear", (0.010, -0.004, 0.010)),
            ("rear", (0.070, 0.002, 0.034)),
            ("rear", (0.135, -0.005, 0.042)),
            ("toes", (-0.010, -0.005, 0.045)),
        ),
        "mth5",
    ),
    "quadpl": (
        (
            ("rear", (0.025, 0.000, 0.000)),
            ("rear", (0.090, 0.0124, -0.0186)),
        ),
        None,
    ),
    "fhb": (
        (
            ("rear", (0.080, 0.005, 0.002)),
            ("rear", (0.165, -0.008, -0.026)),
            ("toes", (0.012, -0.008, -0.026)),
        ),
        "mth1",
    ),
}
"""Right-foot path points (``"rear"``: ``calcn_r`` frame before the midfoot
split; ``"toes"``: ``toes_r`` frame) and the MTP pulley each muscle wraps over.

- ``abdhal``: medial process of the calcaneal tuberosity; under the navicular,
  where its fascial sling sits (Kelly et al. 2015); plantar-medial to the first
  metatarsal head; medial base of the hallux proximal phalanx.
- ``fdb``: medial process, deep to the plantar fascia; along the central sole;
  under the second to fourth metatarsal heads; middle phalanges of toes 2-5.
- ``abddm``: lateral process; under the fifth-metatarsal tuberosity; under its
  head; lateral base of the fifth proximal phalanx.
- ``quadpl``: plantar calcaneus between the processes; the lateral border of
  the flexor digitorum longus tendon at its division, on that tendon's path 65
  mm from the origin (Kelly et al. 2014 measured 65.5 +- 3.9 mm), then the
  ``fdl`` path (:data:`QUADPL_FDL_SITES`).
- ``fhb``: plantar cuboid and lateral cuneiform; between the sesamoids under
  the first metatarsal head; base of the hallux proximal phalanx."""

QUADPL_FDL_SITES = ("fdl-P5", "fdl-P6", "fdl-P7", "fdl-P8")
"""``fdl`` path sites (side suffix added) that ``quadpl`` follows to the toes."""

_MIRROR = np.array([1.0, 1.0, -1.0])


def muscle_name(stem: str, side: str) -> str:
    """Actuator name of muscle *stem* on *side*."""
    return f"{stem}_{side}"


def pulley_geom(stem: str, side: str) -> str:
    """Name of MTP pulley cylinder *stem* on *side*."""
    return f"{stem}_pulley_{side}"


LONG_TOE_FLEXORS = ("fhl", "fdl")


def specific_tension(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> float:
    """Specific tension [N/cm^2] that the long toe flexors of *cfg*'s body imply.

    Summed ``fhl`` and ``fdl`` peak force (both sides) over their MRI
    cross-section (:data:`~myosuite.core.fullbody_v2.toe_flexors.PCSA_CM2`),
    before scaling and strength factors. The force is the one the build gives
    them: their OpenSim source's when the elastic pass converts them, otherwise
    the native spec's.

    Args:
        spec: Native spec before scaling.
        cfg: Builder config.

    Raises:
        ValueError: If a long toe flexor has no explicit native peak force.
    """
    names = [f"{m}_{s}" for s in SIDES for m in LONG_TOE_FLEXORS]
    force = {}
    for name in names:
        act = spec.actuator(name)
        if act is None or act.gaintype != mujoco.mjtGain.mjGAIN_MUSCLE:
            raise ValueError(f"{name} is not a native muscle")
        if act.gainprm[2] <= 0:
            raise ValueError(f"{name} has no explicit peak force")
        force[name] = float(act.gainprm[2])
    if cfg.enable_elastic_muscles:
        from myosuite.core.fullbody_v2.data.opensim_params import (  # noqa: PLC0415
            load_muscle_params,
        )

        sources = sorted(cfg.elastic_muscle_sources)
        osim = load_muscle_params(spec.copy().compile(), only_sources=sources)
        for i, name in enumerate(osim.names):
            if name in force and osim.valid[i]:
                if osim.source[i].split(":", 1)[0] in sources:
                    force[name] = float(osim.f_max[i])
    area = sum(PCSA_CM2[n[:-2]][0] for n in names)
    return sum(force.values()) / area


def _local(
    model: mujoco.MjModel, side: str, segment: str, pos: Sequence[float]
) -> tuple[str, np.ndarray]:
    """Body and local position of a right-foot path point on *side*."""
    p = np.asarray(pos, dtype=float) * (1.0 if side == "r" else _MIRROR)
    if segment == "toes":
        return f"toes_{side}", p
    fore = forefoot_body(side)
    try:
        fid = model.body(fore).id
    except KeyError:
        return f"calcn_{side}", p
    if on_forefoot(p, side, load_midfoot_params())[0]:
        return fore, p - model.body_pos[fid]
    return f"calcn_{side}", p


def _add_pulleys(spec: mujoco.MjSpec, model: mujoco.MjModel, side: str) -> None:
    toes = spec.body(f"toes_{side}")
    if not np.allclose(toes.quat, [1.0, 0.0, 0.0, 0.0]):
        raise ValueError(f"toes_{side} is rotated against its parent")
    jid = model.joint(f"{TOE_JOINT}_{side}").id
    centre = np.asarray(toes.pos) + model.jnt_pos[jid]
    quat = np.zeros(4)
    mujoco.mju_quatZ2Vec(quat, model.jnt_axis[jid])
    for stem, radius in PULLEYS.items():
        name = pulley_geom(stem, side)
        toes.parent.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[radius, 0.04, 0.0],
            pos=centre.tolist(),
            quat=quat.tolist(),
            contype=0,
            conaffinity=0,
            group=3,
            density=0.0,
            rgba=[0.7, 0.4, 0.4, 0.3],
        )
        toes.parent.add_site(
            name=f"{name}_side", pos=(centre - [0.0, 2.0 * radius, 0.0]).tolist()
        )


def _add_tendon(
    spec: mujoco.MjSpec, model: mujoco.MjModel, stem: str, side: str
) -> mujoco.MjsTendon:
    points, pulley = PATHS[stem]
    name = muscle_name(stem, side)
    tendon = spec.add_tendon(name=f"{name}_tendon")
    for i, (segment, pos) in enumerate(points):
        body, local = _local(model, side, segment, pos)
        if segment == "toes" and pulley is not None:
            geom = pulley_geom(pulley, side)
            tendon.wrap_geom(geom, f"{geom}_side")
        site = spec.body(body).add_site(
            name=f"{name}-P{i + 1}", pos=local.tolist(), group=3
        )
        site.size = [0.002, 0.0, 0.0]
        tendon.wrap_site(site.name)
    if stem == "quadpl":
        for s in QUADPL_FDL_SITES:
            if spec.site(f"{s}_{side}") is None:
                raise ValueError(f"{s}_{side} not found; revisit the quadpl path")
            tendon.wrap_site(f"{s}_{side}")
    return tendon


def _add_muscle(
    spec: mujoco.MjSpec,
    stem: str,
    side: str,
    sigma: float,
    template: mujoco.MjsActuator,
) -> mujoco.MjsActuator:
    arch = ARCHITECTURE[stem]
    name = muscle_name(stem, side)
    act = spec.add_actuator(name=name, target=f"{name}_tendon")
    act.trntype = mujoco.mjtTrn.mjTRN_TENDON
    act.dyntype = mujoco.mjtDyn.mjDYN_MUSCLE
    act.gaintype = mujoco.mjtGain.mjGAIN_MUSCLE
    act.biastype = mujoco.mjtBias.mjBIAS_MUSCLE
    prm = list(template.gainprm)
    prm[2] = sigma * arch.pcsa_cm2
    prm[3] = 1.0
    act.gainprm = prm
    act.biasprm = prm
    act.dynprm = list(template.dynprm)
    act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    act.ctrlrange = [0.0, 1.0]
    act.group = template.group
    return act


def optimal_length(stem: str) -> float:
    """Optimal fibre length along the tendon [m] (fibre length x cos(pennation))."""
    arch = ARCHITECTURE[stem]
    return arch.fibre_length * float(np.cos(np.radians(arch.pennation_deg)))


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the plantar intrinsic muscles of :data:`ARCHITECTURE` to both feet.

    Idempotent: a spec that already has them is returned unchanged.

    Args:
        spec: Uncompiled spec after the other geometry passes (before scaling).
        cfg: Builder config (its tendon model sets the specific tension).

    Returns:
        *spec*.

    Raises:
        ValueError: If the foot differs from what the pass assumes.
    """
    if spec.actuator(muscle_name("fdb", "r")) is not None:
        return spec
    sigma = specific_tension(spec, cfg)
    model = spec.copy().compile()
    for side in SIDES:
        _add_pulleys(spec, model, side)
        template = spec.actuator(f"fhl_{side}")
        for stem in ARCHITECTURE:
            _add_tendon(spec, model, stem, side)
            _add_muscle(spec, stem, side, sigma, template)
    # the probe reads tendon lengths only; skip the compiler's length-range
    # simulation of the new muscles
    probe_spec = spec.copy()
    probe_spec.compiler.LRopt.mode = mujoco.mjtLRMode.mjLRMODE_NONE
    probe = probe_spec.compile()
    data = mujoco.MjData(probe)
    mujoco.mj_forward(probe, data)
    for side in SIDES:
        for stem in ARCHITECTURE:
            name = muscle_name(stem, side)
            act = spec.actuator(name)
            length = float(data.ten_length[probe.tendon(f"{name}_tendon").id])
            l0 = optimal_length(stem)
            slack = length - l0
            if slack <= 0:
                raise ValueError(f"{name}: path shorter than its fibres")
            r0, r1 = act.gainprm[0], act.gainprm[1]
            act.lengthrange = [slack + r0 * l0, slack + r1 * l0]
    return spec
