# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Iliocostalis and spinalis thoracis (``enable_iliocostalis_spinalis``, opt-in).

Christophy 2012's erectors all end on the lumbar spine or pelvis; the two that stay
in the thorax are absent. Bayoglu 2017 dissected them in one small old man
(:data:`~myosuite.biomechanics.thoracic_extensor_refs.BAYOGLU_ELEMENTS`). Per side:

* fascicles ``ICT_R3_R9``, ``ICT_R4_R10``, ``ICT_R5_R11`` (rib to rib) and
  ``SPT_T3_L1``, ``SPT_T4_L1``, ``SPT_T5_T12`` (spinous process to spinous process;
  the elements to T6 and T7, 4 % of the area, join the last);
* cross-section: the dissected one times :func:`area_scale`, the living over the
  dissected transversospinalis area at T7-T11; peak force follows as
  ``sigma_trunk x PCSA`` through ``ref_male_pcsa`` (:func:`muscle_groups`);
* path: one site per crossed rib, on its posterior surface at the dissected distance
  from the midline (scaled by stature), or per crossed vertebra, beside the tip of
  its spinous process. No moment arm is fitted;
* fibres: optimal fibre length is the dissected share of the muscle-tendon length
  times the path length at ``qpos0``; tendon slack puts the fibre at the lumbar
  multifidus' normalized length there
  (:func:`~myosuite.core.fullbody_v2.thoracic_extensors.fibre_template`), as Delp
  2001 measured for the erector columns (sarcomeres of 2.26-2.37 um).

Requires ``enable_thoracic_spine``. Runs after ``thoracic_extensors``, before scaling.
"""

from __future__ import annotations

from typing import NamedTuple

import mujoco
import numpy as np

from myosuite.biomechanics import thoracic_extensor_refs as refs
from myosuite.core.fullbody_v2 import thoracic_extensors as te
from myosuite.core.fullbody_v2.config import FullbodyV2SpecConfig

STATURE_SCALE = 1.70 / 1.54
"""Reference person's stature over the dissected man's."""
MUSCLES = {"ICT": "iliocostalis_thoracis", "SPT": "spinalis_thoracis"}
"""Name prefix -> muscle of the reference table."""
SPINALIS_INSERTIONS = {3: (3,), 4: (4,), 5: (5, 6, 7)}
"""Fascicle insertion vertebra -> insertions of the dissected elements it holds."""


class Fascicle(NamedTuple):
    """One modelled fascicle: insertion and origin (rib or vertebra number, 13 is L1),
    dissected area [cm2] and optimal fibre length over muscle-tendon length."""

    muscle: str
    upper: int
    lower: int
    dissected_cm2: float
    fibre_ratio: float


def fascicles() -> tuple[Fascicle, ...]:
    """The fascicles of one side."""
    out = [
        Fascicle(
            "ICT",
            e.upper,
            e.lower,
            e.pcsa_cm2,
            e.optimal_fibre_mm / (e.fibre_mm + e.tendon_mm),
        )
        for e in refs.BAYOGLU_ELEMENTS["iliocostalis_thoracis"]
    ]
    for upper, inserts in SPINALIS_INSERTIONS.items():
        part = [
            e for e in refs.BAYOGLU_ELEMENTS["spinalis_thoracis"] if e.upper in inserts
        ]
        area = [e.pcsa_cm2 for e in part]
        # the spinalis tendons run from origin to insertion, the fibres beside them
        ratio = [e.optimal_fibre_mm / e.tendon_mm for e in part]
        out.append(
            Fascicle(
                "SPT",
                upper,
                part[0].lower,
                sum(area),
                float(np.average(ratio, weights=area)),
            )
        )
    return tuple(out)


def area_scale() -> float:
    """Reference person's over the dissected man's cross-section: the living
    transversospinalis area (gating levels T7-T11) over his summed PCSA there."""
    gated = [
        k
        for k, r in refs.TS_REFS["csa"].items()
        if k <= 12 and any(x.grade == "gating" for x in r)
    ]
    disc = refs.BAYOGLU_TS_DISC_CM2
    living = np.mean([refs.ts_value(k, "csa") for k in gated])
    return float(living / np.mean([0.5 * (disc[k - 2] + disc[k - 1]) for k in gated]))


def muscle_groups():  # noqa: ANN201
    """The two muscles as :class:`~myosuite.core.fullbody_v2.muscle_pcsa.MuscleGroup`."""
    from myosuite.core.fullbody_v2.muscle_pcsa import MuscleGroup  # noqa: PLC0415

    return [
        MuscleGroup(
            "trunk",
            name,
            rf"^{prefix}_",
            f"{refs.BAYOGLU2017} (one cadaver) x {area_scale():.2f}, the living over "
            "the dissected transversospinalis area",
            pcsa_cm2=area_scale()
            * sum(f.dissected_cm2 for f in fascicles() if f.muscle == prefix),
        )
        for prefix, name in MUSCLES.items()
    ]


def _bone(muscle: str, k: int) -> str:
    return f"R{k}" if muscle == "ICT" else te.vertebra_name(k)


def muscle_name(f: Fascicle, side: str) -> str:
    """Actuator name, e.g. ``ICT_R3_R9_r``."""
    return f"{f.muscle}_{_bone(f.muscle, f.upper)}_{_bone(f.muscle, f.lower)}_{side}"


def site_name(muscle: str, k: int, side: str) -> str:
    """Path site of *muscle* on rib or vertebra *k*."""
    return f"{muscle}_{_bone(muscle, k)}_site_{side}"


def _rib_surface(model: mujoco.MjModel, k: int, z: float) -> np.ndarray:
    """Most posterior point of rib *k* at lateral distance *z* [m], body frame."""
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415
    from myosuite.core.fullbody_v2.anatomy_midfoot_neck import (  # noqa: PLC0415
        geom_vertices,
    )

    geom = f"{ts.RIB_CAGE_GEOM}_{ts.vertebra_body(k)}"
    mesh = int(model.geom_dataid[model.geom(geom).id])
    adr, num = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
    tri = geom_vertices(model, geom)[model.mesh_face[adr : adr + num]]
    a, b = tri.reshape(-1, 3), np.roll(tri, -1, axis=1).reshape(-1, 3)
    cut = (a[:, 2] - z) * (b[:, 2] - z) < 0
    a, b = a[cut], b[cut]
    p = a + ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None] * (b - a)
    return p[np.argmin(p[:, 0])]


def _spinous_tip(model: mujoco.MjModel, k: int) -> np.ndarray:
    """Most posterior point of vertebra *k*'s mesh, in its body frame."""
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415
    from myosuite.core.fullbody_v2.anatomy_midfoot_neck import (  # noqa: PLC0415
        geom_vertices,
    )

    v = geom_vertices(model, ts.vertebra_geom(k) if k <= 12 else ts.LUMBAR1_GEOM)
    return v[np.argmin(v[:, 0])]


def site_positions(model: mujoco.MjModel) -> dict[tuple[str, int], np.ndarray]:
    """Right-side sites ``(muscle, rib or vertebra) -> position`` [m] in the frame of
    the vertebra's body (:func:`~myosuite.core.fullbody_v2.thoracic_extensors.vertebra_body`)."""
    lateral = refs.BAYOGLU_RIB_LATERAL_MM
    out = {}
    for muscle in MUSCLES:
        spans = [(f.upper, f.lower) for f in fascicles() if f.muscle == muscle]
        for k in range(min(u for u, _ in spans), max(lo for _, lo in spans) + 1):
            if muscle == "ICT":
                mm = np.interp(k, list(lateral), list(lateral.values()))
                p = _rib_surface(model, k, 1e-3 * STATURE_SCALE * float(mm))
            else:
                p = _spinous_tip(model, k)
                p[2] = 1e-3 * STATURE_SCALE * refs.BAYOGLU_SPINALIS_LATERAL_MM
            out[muscle, k] = p
    return out


def apply(spec: mujoco.MjSpec, cfg: FullbodyV2SpecConfig) -> mujoco.MjSpec:
    """Add the sites, tendons and native muscles of both sides. Idempotent.

    Args:
        spec: Uncompiled spec with the thoracic spine, before scaling.
        cfg: Builder config (unused beyond the toggle).

    Returns:
        *spec*.
    """
    from myosuite.core.fullbody_v2.symmetry import MIRROR  # noqa: PLC0415

    del cfg
    if spec.actuator(muscle_name(fascicles()[0], "r")) is not None:
        return spec
    model = spec.copy().compile()
    _, norm, sigma = te.fibre_template(model)
    sites = site_positions(model)
    for side in te.SIDES:
        for (muscle, k), p in sites.items():
            site = spec.body(te.vertebra_body(k)).add_site(
                name=site_name(muscle, k, side),
                pos=(p if side == "r" else MIRROR @ p).tolist(),
                group=3,
            )
            site.size = [0.002, 0.0, 0.0]
        template = spec.tendon(f"{te.TEMPLATE}_{side}_tendon")
        for f in fascicles():
            tendon = spec.add_tendon(name=f"{muscle_name(f, side)}_tendon")
            for k in range(f.upper, f.lower + 1):
                tendon.wrap_site(site_name(f.muscle, k, side))
            if template is not None:
                tendon.width = template.width
                tendon.rgba = template.rgba
    model = spec.copy().compile()
    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    for side in te.SIDES:
        for f in fascicles():
            tendon_id = model.tendon(f"{muscle_name(f, 'r')}_tendon").id
            length = float(data.ten_length[tendon_id])
            l0 = f.fibre_ratio * length
            te.add_muscle(
                spec,
                muscle_name(f, side),
                side,
                l0,
                length - norm * l0,
                sigma * area_scale() * f.dissected_cm2,
            )
    return spec


__all__ = [
    "Fascicle",
    "MUSCLES",
    "SPINALIS_INSERTIONS",
    "STATURE_SCALE",
    "apply",
    "area_scale",
    "fascicles",
    "muscle_groups",
    "muscle_name",
    "site_name",
    "site_positions",
]
