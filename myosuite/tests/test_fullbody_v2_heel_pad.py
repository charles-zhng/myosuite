# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Quasi-static compression of myofullbody_v2's heel under load against the human heel pad.

The heel is posed alone on the floor (calcaneus sole plane horizontal, then the toes
raised 12 deg about the heel) and lowered in steps. At zero velocity and zero
constraint acceleration a soft MuJoCo contact row carries ``aref / R``, read from the
model's own constraint rows, so the load at each descent is the model's quasi-static
force. Compression is the descent of the calcaneus from the first load.

Measured, barefoot, in vivo (gating: two or more independent studies agree):

* standing: heel-pad thickness 16.9 +- 2.3 mm unloaded and 9.1 +- 2.4 mm with half the
  body weight on the foot (Matsumoto et al. 2025, J Phys Ther Sci 37:145, Table 2,
  ultrasound, 40 adults); unloaded 18.70 +- 2.46 mm (Prichasuk 1994, Clin Orthop
  300:197, radiographs, 400 adults; abstract);
* walking: peak heel-pad deformation 10.3 mm (Wearing et al. 2014, Med Sci Sports
  Exerc 46:1588, fluoroscopy, 16 adults; abstract) and peak strain 0.70 of a 15.4 mm
  pad, 10.8 mm (Teng et al. 2022, BMC Musculoskelet Disord 23:254, Table 1, dual
  fluoroscopy, 10 adults).

The heel's share of the standing foot load is taken as 0.6 (Cavanagh et al. 1987,
Foot Ankle 7:262: 60 % heel; abstract), so half the body weight on the foot is 0.3 BW
on the heel; the walking peaks are compared at 1.1 BW, the first vertical-force peak.
"""

from __future__ import annotations

import functools

import mujoco
import numpy as np
import pytest

from myosuite.core import trajectory_contacts as tc
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

STANDING_HEEL_BW = 0.3
"""Heel load with half the body weight on the foot (60 % heel share)."""
STANDING_COMPRESSION_MM = 16.9 - 9.1
"""Matsumoto 2025 Table 2: unloaded minus half-body-weight thickness."""
WALKING_HEEL_BW = 1.1
WALKING_PEAK_MM = (10.3, 0.70 * 15.4)
"""Wearing 2014 and Teng 2022 peak heel-pad deformation in barefoot walking."""
UNLOADED_THICKNESS_MM = ((16.9, 2.3), (18.70, 2.46))
"""Matsumoto 2025 and Prichasuk 1994: unloaded heel-pad thickness, mean and SD."""
TOL_MM = 1.0
GRID_M = np.arange(0.0, 0.016, 5e-5)


@functools.cache
def _scene(**fields: object) -> mujoco.MjModel:
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        compiled_scene,
        fullbody_v2_model,
    )

    return compiled_scene(fullbody_v2_model(FullbodyV2SpecConfig(**fields)))


def _quat(axis: np.ndarray, angle: float) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, axis / np.linalg.norm(axis), angle)
    return q


def _rotate(qpos: np.ndarray, quat: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    out = qpos.copy()
    rq = np.zeros(4)
    mujoco.mju_mulQuat(rq, quat, qpos[3:7].copy())
    out[3:7] = rq
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    out[:3] = pivot + mat.reshape(3, 3) @ (qpos[:3] - pivot)
    return out


def _foot_geoms(m: mujoco.MjModel) -> list[int]:
    ids = {m.body(b).id for b in ("calcn_r", "toes_r")}
    return [
        g
        for g in range(m.ngeom)
        if m.geom_bodyid[g] in ids and (m.geom_contype[g] or m.geom_conaffinity[g])
    ]


def _lowest_point(m: mujoco.MjModel, d: mujoco.MjData, g: int) -> np.ndarray:
    return d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ tc.lowest_point(m, d, g)


def _lowest(m: mujoco.MjModel, d: mujoco.MjData, geoms: list[int]) -> float:
    return min(float(_lowest_point(m, d, g)[2]) for g in geoms)


def _flat_pose(m: mujoco.MjModel) -> np.ndarray:
    """``qpos0`` turned about the calcaneus so its sole plane (frame y) is horizontal."""
    d = mujoco.MjData(m)
    q = m.qpos0.copy()
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    calc = m.body("calcn_r").id
    axis = np.cross(d.xmat[calc].reshape(3, 3)[:, 1], [0.0, 0.0, 1.0])
    if np.linalg.norm(axis) < 1e-12:
        return q
    return _rotate(q, _quat(axis, float(np.arcsin(np.linalg.norm(axis)))), d.xpos[calc])


def _heel_pose(m: mujoco.MjModel) -> np.ndarray:
    """The flat pose with the toes raised 12 deg about the lowest heel points."""
    d = mujoco.MjData(m)
    flat = _flat_pose(m)
    d.qpos[:] = flat
    mujoco.mj_kinematics(m, d)
    calc = m.body("calcn_r").id
    rot = d.xmat[calc].reshape(3, 3)
    geoms = _foot_geoms(m)
    heel = [g for g in geoms if m.geom(g).name.startswith(("foot_col1", "foot_col3"))]
    pivot = np.mean([_lowest_point(m, d, g) for g in heel], axis=0)
    for sign in (1.0, -1.0):
        cand = _rotate(flat, _quat(rot[:, 2], sign * np.radians(12.0)), pivot)
        d.qpos[:] = cand
        mujoco.mj_kinematics(m, d)
        low = min((_lowest_point(m, d, g) for g in geoms), key=lambda p: p[2])
        if low @ rot[:, 0] < pivot @ rot[:, 0] + 0.03:
            return cand
    raise AssertionError("no toes-up pose")


@functools.cache
def heel_curve(**fields: object) -> tuple[np.ndarray, np.ndarray, float]:
    """Heel load [BW] against calcaneus descent from the first load [m], and body weight."""
    m = _scene(**fields)
    d = mujoco.MjData(m)
    geoms = _foot_geoms(m)
    margin = float(max(m.geom_margin[g] for g in geoms))
    pose = _heel_pose(m)
    d.qpos[:] = pose
    mujoco.mj_kinematics(m, d)
    z0 = _lowest(m, d, geoms)
    gset = set(geoms)
    bw = float(m.body_mass.sum() * np.linalg.norm(m.opt.gravity))
    load = []
    for delta in GRID_M:
        d.qpos[:] = pose
        d.qpos[2] += margin - delta - z0
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        f = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.efc_address >= 0 and {int(c.geom1), int(c.geom2)} & gset:
                f += d.efc_aref[c.efc_address] / d.efc_R[c.efc_address]
        load.append(f / bw)
    return np.array(load), GRID_M.copy(), margin


def compression_mm(load_bw: float, **fields: object) -> float:
    load, descent, _ = heel_curve(**fields)
    assert load[-1] > load_bw, "grid too short"
    return 1e3 * float(np.interp(load_bw, load, descent))


def unloaded_thickness_mm(**fields: object) -> float:
    """Lowest posterior calcaneus vertex above the floor at the first load, foot flat."""
    m = _scene(**fields)
    d = mujoco.MjData(m)
    geoms = _foot_geoms(m)
    margin = float(max(m.geom_margin[g] for g in geoms))
    q = _flat_pose(m)
    calc = m.body("calcn_r").id
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    d.qpos[2] += margin - _lowest(m, d, geoms)
    mujoco.mj_kinematics(m, d)
    fwd = d.xmat[calc].reshape(3, 3)[:, 0]
    verts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == calc and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
            v = m.mesh_vert[a : a + n].astype(float)
            verts.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
    v = np.concatenate(verts)
    x = v @ fwd
    back = x < x.min() + 0.4 * np.ptp(x)
    return 1e3 * float(v[back, 2].min())


NO_PAD = {"enable_heel_pad": False}


def test_heel_compresses_like_the_standing_heel_pad() -> None:
    got = compression_mm(STANDING_HEEL_BW)
    assert abs(got - STANDING_COMPRESSION_MM) <= TOL_MM, (got, STANDING_COMPRESSION_MM)


@pytest.mark.parametrize("measured", WALKING_PEAK_MM)
def test_heel_compresses_like_the_walking_heel_pad(measured: float) -> None:
    got = compression_mm(WALKING_HEEL_BW)
    assert abs(got - measured) <= TOL_MM, (got, measured)


@pytest.mark.parametrize("measured", UNLOADED_THICKNESS_MM)
def test_unloaded_heel_pad_thickness(measured: tuple[float, float]) -> None:
    mean, sd = measured
    got = unloaded_thickness_mm()
    assert abs(got - mean) <= sd, (got, mean, sd)


def test_heel_pad_keeps_the_loaded_bone_height() -> None:
    """With half the body weight on the foot the calcaneus sits within the standing
    measurement's SD (9.1 +- 2.4 mm) above the floor, with and without the pad."""
    for fields in ({}, NO_PAD):
        got = unloaded_thickness_mm(**fields) - compression_mm(
            STANDING_HEEL_BW, **fields
        )
        assert abs(got - 9.1) <= 2.4, (fields, got)


def test_heel_without_the_pad_has_the_plain_contact() -> None:
    from myosuite.core.fullbody_v2 import contacts

    assert FullbodyV2SpecConfig().enable_heel_pad
    m = _scene(**NO_PAD)
    for side in "rl":
        for stem in contacts.SOLE_CAPSULES:
            g = m.geom(f"{stem}_{side}").id
            assert np.allclose(m.geom_solimp[g], contacts.CONTACT_SOLIMP)
            assert np.isclose(m.geom_margin[g], 0.001)


def test_heel_pad_changes_only_the_heel_capsules() -> None:
    from myosuite.core.fullbody_v2 import contacts

    base, pad = _scene(**NO_PAD), _scene()
    changed = {
        base.geom(g).name
        for g in range(base.ngeom)
        if not (
            np.array_equal(base.geom_solimp[g], pad.geom_solimp[g])
            and base.geom_margin[g] == pad.geom_margin[g]
            and np.array_equal(base.geom_solref[g], pad.geom_solref[g])
        )
    }
    assert changed == {f"{s}_{side}" for s in contacts.SOLE_CAPSULES for side in "rl"}
    assert base.ngeom == pad.ngeom and base.nq == pad.nq


def test_heel_pad_keeps_the_kinematic_fingerprint() -> None:
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        fullbody_v2_model,
        kinematic_fingerprint,
    )

    assert kinematic_fingerprint(
        fullbody_v2_model(FullbodyV2SpecConfig(**NO_PAD))
    ) == kinematic_fingerprint(fullbody_v2_model(FullbodyV2SpecConfig()))


def test_heel_pad_keeps_subject_bodies() -> None:
    """Contact parameters only: a subject body derived with the pad also scales the body
    without it."""
    from myosuite.core.fullbody_v2.subject_bodies import geometry_fields

    assert geometry_fields(FullbodyV2SpecConfig(**NO_PAD)) == {}
