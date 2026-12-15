# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Shoulder-girdle bone geometry of a full-body model against measured anatomy.

The model is measured at its reference posture (``qpos0``, couplings projected: arms
hanging) on bone-mesh landmarks defined as in the upright-CT study of Matsumura et
al. 2020: on the thorax the sternal notch (IJ), xiphoid (PX), and the spinous
processes of C7 and T8; on the clavicle the most ventral point of its proximal end
(SC) and the most dorsal point of its distal end (AC); on the scapula the root of the
spine (TS), the inferior angle (AI) and the angulus acromialis (AA, the landmarks of
:mod:`~myosuite.core.fullbody_v2.data.scapula_params`). Positions are in the ISB
thorax frame (Wu et al. 2005) with its origin at IJ: anterior, superior, lateral
[mm]; the left side is mirrored onto the right.

Grading as in :mod:`~myosuite.biomechanics.upper_limb_refs`: a check is gating when
two independent measurements agree or one large-sample norm exists, and passes within
2 SD of at least one of them.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from myosuite.biomechanics.upper_limb_refs import Measurement

YANG2017 = (
    "Yang et al. 2017, BioMed Res Int (CT 3D models of right clavicles, 50 men of mean "
    "stature 171.1 cm; length between the proximal and distal ends)"
)
MCGRAW2009 = (
    "McGraw et al. 2009, J Pediatr Orthop 29:937 (chest radiographs, males aged 18, "
    "most lateral to most medial ossified border; magnification not corrected)"
)
MATSUMURA2020 = (
    "Matsumura et al. 2020, J Orthop Surg Res 15:411, Table 2 and text (upright CT standing, "
    "100 healthy adults, 200 shoulders, 40 M / 60 F, 30-60 yr)"
)
LUDEWIG2009 = (
    "Ludewig et al. 2009, J Bone Joint Surg Am 91:378, Table I (transcortical bone "
    "pins, 12 adults, relaxed standing; SD = SE sqrt(11))"
)

CLAVICLE_LENGTH_MM: list[Measurement] = [
    Measurement(156.0, 9.0, YANG2017, "CT, 50 men, 171.1 cm mean stature"),
    Measurement(161.3, 10.8, MCGRAW2009, "radiographs, male 18-year-olds"),
]
"""End-to-end clavicle length [mm] of adult men (both read in full; they agree)."""

CLAVICLE_RETRACTION_DEG: list[Measurement] = [
    Measurement(23.0, 5.0, MATSUMURA2020, "upright CT, 200 shoulders"),
    Measurement(19.2, 2.1 * math.sqrt(11), LUDEWIG2009, "bone pins, 11 subjects"),
]
"""Clavicle retraction relative to the thorax, standing, arm at the side [deg]."""

CLAVICLE_ELEVATION_DEG: list[Measurement] = [
    Measurement(7.0, 4.0, MATSUMURA2020, "upright CT, 200 shoulders"),
    Measurement(5.9, 1.1 * math.sqrt(11), LUDEWIG2009, "bone pins, 11 subjects"),
]
"""Clavicle elevation relative to the thorax, standing, arm at the side [deg]."""

CLAVICLE_CENTRE_MM: dict[str, Measurement] = {
    "posterior": Measurement(24.0, 7.7, MATSUMURA2020, "upright CT, 200 shoulders"),
    "superior": Measurement(14.2, 6.1, MATSUMURA2020, "upright CT, 200 shoulders"),
    "lateral": Measurement(86.7, 7.5, MATSUMURA2020, "upright CT, 200 shoulders"),
}
"""Midpoint of SC and AC relative to IJ, standing [mm]. The paper's text calls the
vertical offset superior and its table prints it negative; superior is taken (SC
lies at the level of the notch and the clavicle rises laterally)."""

SCAPULA_CENTRE_MM: dict[str, Measurement] = {
    "posterior": Measurement(82.0, 13.5, MATSUMURA2020, "upright CT, 200 shoulders"),
    "inferior": Measurement(22.0, 10.6, MATSUMURA2020, "upright CT, 200 shoulders"),
    "lateral": Measurement(138.5, 11.0, MATSUMURA2020, "upright CT, 200 shoulders"),
}
"""Centroid of the TS-AI-AA triangle relative to IJ, standing [mm] (one large-sample
norm: gating)."""

_TORSO = "torso"
_RIB_CAGE = "torso_geom_13"
_T8 = "torso_geom_5"
_T1 = "torso_geom_12"
_CERVICAL = "hat_cervical"


def reference_data(model: mujoco.MjModel) -> mujoco.MjData:
    """Kinematics at ``qpos0`` with the joint couplings projected (arms hanging)."""
    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    data = mujoco.MjData(model)
    q = model.qpos0.copy()
    project_joint_couplings(JointCouplings.from_model(model), q)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    return data


def mesh_points(model: mujoco.MjModel, data: mujoco.MjData, geom: str) -> np.ndarray:
    """World positions [m] of the vertices of mesh geom *geom*."""
    g = model.geom(geom).id
    mid = model.geom_dataid[g]
    v = model.mesh_vert[
        model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]
    ]
    return v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]


def _has_geom(model: mujoco.MjModel, name: str) -> bool:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0


def girdle_landmarks(model: mujoco.MjModel, side: str = "r") -> dict[str, np.ndarray]:
    """Thorax, clavicle and scapula landmarks [m] at the reference posture.

    Returned in the ``torso`` body frame (T1 with ``enable_thoracic_spine``, whose
    vertebrae share that frame at ``qpos0``; x anterior, y up, z right), the left side
    mirrored onto the right (z negated). C7 is the most posterior point of the lowest
    3 cm of the cervical mesh; without that mesh, T1's spinous process stands in.

    Args:
        model: Compiled full-body model.
        side: ``r`` or ``l``.

    Returns:
        ``IJ, PX, C7, T8, SC, AC, TS, AI, AA``.
    """
    from myosuite.core.fullbody_v2.data.scapula_params import (  # noqa: PLC0415
        load_scapula_params,
    )

    data = reference_data(model)
    t = model.body(_TORSO).id
    rot, origin = data.xmat[t].reshape(3, 3), data.xpos[t]
    mirror = np.array([1.0, 1.0, 1.0 if side == "r" else -1.0])

    def local(p: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(p) - origin) @ rot * mirror

    # enable_thoracic_spine splits the rib cage mesh by vertebra ("<name>_<body>")
    ribs = [
        model.geom(g).name
        for g in range(model.ngeom)
        if model.geom(g).name == _RIB_CAGE
        or model.geom(g).name.startswith(f"{_RIB_CAGE}_")
    ]
    rib = local(np.concatenate([mesh_points(model, data, g) for g in ribs]))
    mid = rib[(np.abs(rib[:, 2]) < 0.008) & (rib[:, 0] > 0.0)]
    t8 = local(mesh_points(model, data, _T8))
    if _has_geom(model, _CERVICAL):
        cv = local(mesh_points(model, data, _CERVICAL))
        cv = cv[cv[:, 1] < cv[:, 1].min() + 0.03]
    else:
        cv = local(mesh_points(model, data, _T1))
    out = {
        "IJ": mid[np.argmax(mid[:, 1])],
        "PX": mid[np.argmin(mid[:, 1])],
        "C7": cv[np.argmin(cv[:, 0])],
        "T8": t8[np.argmin(t8[:, 0])],
    }
    sc = local(data.xpos[model.body(f"clavicle_{side}").id])[0]
    ac = local(data.xpos[model.body(f"clavphant_{side}").id])[0]
    cl = local(mesh_points(model, data, f"clavicle_{side}"))
    s = (cl - sc) @ ((ac - sc) / np.linalg.norm(ac - sc))
    span = s.max() - s.min()
    prox, dist = cl[s < s.min() + 0.1 * span], cl[s > s.max() - 0.1 * span]
    out["SC"] = prox[np.argmax(prox[:, 0])]
    out["AC"] = dist[np.argmin(dist[:, 0])]
    params = load_scapula_params()
    b = model.body(f"scapula_{side}").id
    for name in ("TS", "AI", "AA"):
        p = data.xmat[b].reshape(3, 3) @ params.landmark(name, side) + data.xpos[b]
        out[name] = local(p)[0]
    return out


def thorax_frame(landmarks: dict[str, np.ndarray]) -> np.ndarray:
    """ISB thorax axes (columns: anterior, superior, lateral) in the torso frame."""
    low = (landmarks["PX"] + landmarks["T8"]) / 2
    y = (landmarks["IJ"] + landmarks["C7"]) / 2 - low
    y /= np.linalg.norm(y)
    z = np.cross(landmarks["IJ"] - low, landmarks["C7"] - low)
    z *= np.sign(z[2]) / np.linalg.norm(z)
    x = np.cross(y, z)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def clavicle_length(model: mujoco.MjModel, side: str = "r") -> float:
    """End-to-end length [m] of the clavicle mesh.

    The largest distance between a vertex of the sternal end and one of the acromial
    end, each end being the mesh within 1 cm of its extreme along the
    sternoclavicular to acromioclavicular joint axis.
    """
    data = reference_data(model)
    sc = data.xpos[model.body(f"clavicle_{side}").id]
    ac = data.xpos[model.body(f"clavphant_{side}").id]
    cl = mesh_points(model, data, f"clavicle_{side}")
    s = (cl - sc) @ ((ac - sc) / np.linalg.norm(ac - sc))
    prox, dist = cl[s < s.min() + 0.01], cl[s > s.max() - 0.01]
    return float(np.linalg.norm(prox[:, None, :] - dist[None, :, :], axis=-1).max())


def girdle_geometry(model: mujoco.MjModel, side: str = "r") -> dict[str, float]:
    """Clavicle orientation and clavicle and scapula positions at the reference posture.

    Returns:
        ``clavicle_length_mm``; ``clavicle_retraction_deg`` and
        ``clavicle_elevation_deg`` of SC->AC in the thorax frame; the SC-AC midpoint
        and the TS-AI-AA centroid relative to IJ, ``clavicle_{anterior,superior,
        lateral}_mm`` and ``scapula_{anterior,superior,lateral}_mm``.
    """
    lm = girdle_landmarks(model, side)
    rot = thorax_frame(lm)
    v = rot.T @ (lm["AC"] - lm["SC"])
    out = {
        "clavicle_length_mm": 1e3 * clavicle_length(model, side),
        "clavicle_retraction_deg": math.degrees(math.atan2(-v[0], v[2])),
        "clavicle_elevation_deg": math.degrees(
            math.atan2(v[1], math.hypot(v[0], v[2]))
        ),
    }
    centres = {
        "clavicle": (lm["SC"] + lm["AC"]) / 2,
        "scapula": (lm["TS"] + lm["AI"] + lm["AA"]) / 3,
    }
    for name, p in centres.items():
        a, s, lat = 1e3 * (rot.T @ (p - lm["IJ"]))
        out.update({f"{name}_anterior_mm": a, f"{name}_superior_mm": s})
        out[f"{name}_lateral_mm"] = lat
    return out
