# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Swing-foot clearance of the fitted myofullbody_v2 Camargo clips against the subject's markers.

Minimum toe clearance (MTC) of one swing: the lowest height above the floor reached by the
front of the foot over 25-75 % of the swing (toe-off to heel strike, from the belts' force).
The median over the clip's swings is taken per side.

* Clip: the lowest point of the foot's contact geoms (``calcn_*``, ``toes_*``) ahead of the
  ankle (capsules split into their end spheres), above the floor: the median height of the
  foot's lowest point over 20-50 % of each stance of the same foot.
* Subject: the toe markers (``Toe_Tip``, ``Toe_Med``, ``Toe_Lat``) of the authors' scaled
  OpenSim model, posed by their IK (``ik_data.csv``). The raw marker tables are not part
  of the staged data; the IK weights these markers 100-300, and on AB06/AB07 at 1.25 m/s
  the raw toe markers give an MTC within 1.4 mm of the posed ones. Each marker is replaced
  by a virtual sole point: the marker minus its midstance height above the floor along the
  foot's up axis (fixed in ``calcn``), so a pitched foot is not scored by the height of a
  marker on its upper. The floor is taken :data:`FLOOR_GAP_M` below the lowest foot marker
  in midstance; that guess only enters through ``1 - cos(pitch)`` and moves the subject's
  MTC by 0.4 mm per 10 mm.

The heel is not scored: late in swing the raw heel marker sits 6-8 mm below the posed one,
so its clearance is not known to the tolerance.

The test is one-sided: the clip must not lose clearance the subject had. A clip whose
model foot reaches further forward than the markers may sit lower than the markers at
equal pose, so a clip above the subject is not scored here.
"""

from __future__ import annotations

import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType

import mujoco
import numpy as np
import pytest

pytestmark = pytest.mark.tier2

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "mimic" / "retarget_opensim_ik.py"
)
needs_refs = pytest.mark.biomech_refs("gait/camargo2021", "clips/camargo2021")
CLIPS = ("AB06_treadmill_speed125.npz", "AB07_treadmill_speed125.npz")
TOE_MARKERS = ("Toe_Tip", "Toe_Med", "Toe_Lat")
FLOOR_GAP_M = 0.010
"""Height of the lowest foot marker's centre above the floor in midstance (marker radius
plus shoe); a guess, see the module docstring."""
TOLERANCE_MM = 3.0
"""Measurement budget of the subject's MTC: floor guess +-10 mm (0.4 mm), sampling at
100 Hz against 200 Hz (0.1 mm; 0.6 mm at a 50 Hz control rate), and shoe-sole compression
under load, which puts the stance level low (assumed up to 2 mm). Marker radius and
placement height cancel in the stance-relative measure."""
MTC_WINDOW = (0.25, 0.75)


@pytest.fixture(scope="module")
def rt() -> ModuleType:
    spec = importlib.util.spec_from_file_location("retarget_opensim_ik", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ OpenSim kinematics


def _vec(el: ET.Element, tag: str) -> np.ndarray:
    return np.array([float(x) for x in el.find(tag).text.split()])


def _rot(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotations about *axis* by each of *angle* (rad), ``(T, 3, 3)``."""
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    angle = np.asarray(angle, float)[..., None, None]
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def _function(el: ET.Element):  # noqa: ANN202
    f = next(c for c in el if c.tag in ("LinearFunction", "Constant", "SimmSpline",
                                        "MultiplierFunction", "PolynomialFunction"))  # fmt: skip
    if f.tag == "LinearFunction":
        a, b = _vec(f, "coefficients")
        return lambda x: a * x + b
    if f.tag == "Constant":
        v = float(f.find("value").text)
        return lambda x: np.full_like(x, v)
    if f.tag == "SimmSpline":
        from scipy.interpolate import CubicSpline

        return CubicSpline(_vec(f, "x"), _vec(f, "y"))
    if f.tag == "PolynomialFunction":
        c = _vec(f, "coefficients")
        return lambda x: np.polyval(c, x)
    inner, scale = _function(f.find("function")), float(f.find("scale").text)
    return lambda x: scale * inner(x)


def opensim_bodies(
    path: Path, q: dict[str, np.ndarray]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Ground position ``(T, 3)`` and rotation ``(T, 3, 3)`` of every body of an OpenSim 4
    CustomJoint model at coordinates *q* (rad, m)."""
    root = ET.parse(path).getroot()
    n = len(next(iter(q.values())))
    out = {"ground": (np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)))}
    joints = []
    for j in root.iter("CustomJoint"):
        frames = {}
        for pf in j.find("frames").iter("PhysicalOffsetFrame"):
            o = _vec(pf, "orientation")
            rot = (
                _rot(np.eye(3)[0], o[0])
                @ _rot(np.eye(3)[1], o[1])
                @ _rot(np.eye(3)[2], o[2])
            )
            frames[pf.get("name")] = (pf.find("socket_parent").text.split("/")[-1],
                                      _vec(pf, "translation"), rot)  # fmt: skip
        axes = []
        for ta in j.find("SpatialTransform").iter("TransformAxis"):
            coords = (ta.find("coordinates").text or "").split()
            axes.append((ta.get("name"), _vec(ta, "axis"), coords[0] if coords else None,
                         _function(ta)))  # fmt: skip
        joints.append((frames[j.find("socket_parent_frame").text],
                       frames[j.find("socket_child_frame").text], axes))  # fmt: skip
    while joints:
        for jt in list(joints):
            (pb, pt, pr), (cb, ct, cr), axes = jt
            if pb not in out:
                continue
            p, r = out[pb]
            pj, rj = p + np.einsum("tij,j->ti", r, pt), r @ pr
            trans, rot = np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1))
            for name, axis, coord, fn in axes:
                v = fn(q[coord] if coord is not None else np.zeros(n))
                if name.startswith("translation"):
                    trans += v[:, None] * axis
                else:
                    rot = rot @ _rot(axis, v)
            rb = rj @ rot @ cr.T
            out[cb] = (
                pj
                + np.einsum("tij,tj->ti", rj, trans)
                - np.einsum("tij,j->ti", rb, ct),
                rb,
            )
            joints.remove(jt)
    return out


def opensim_markers(path: Path) -> dict[str, tuple[str, np.ndarray]]:
    """Marker name -> (body, location in the body frame) of an OpenSim model."""
    return {
        mk.get("name"): (
            mk.find("socket_parent_frame").text.split("/")[-1],
            _vec(mk, "location"),
        )
        for mk in ET.parse(path).getroot().iter("Marker")
    }


# ------------------------------------------------------------------ clearance


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    v = np.r_[False, mask, False].astype(int)
    return list(zip(np.flatnonzero(np.diff(v) == 1), np.flatnonzero(np.diff(v) == -1)))


def stance_level(h: np.ndarray, stance: np.ndarray) -> float:
    """Median of *h* over 20-50 % of each stance run."""
    return float(np.median(np.concatenate(
        [h[a + int(0.2 * (b - a)) : a + int(0.5 * (b - a)) + 1] for a, b in _runs(stance)])))  # fmt: skip


def swing_mtc(h: np.ndarray, stance: np.ndarray) -> np.ndarray:
    """Per complete swing: the minimum of *h* over :data:`MTC_WINDOW` of the swing."""
    out = []
    for a, b in _runs(~stance):
        if a > 0 and b < len(stance):
            lo, hi = (
                a + int(MTC_WINDOW[0] * (b - a)),
                a + int(np.ceil(MTC_WINDOW[1] * (b - a))),
            )
            out.append(h[lo:hi].min())
    return np.array(out)


def _clip(name: str) -> Path:
    from myosuite.biomechanics.retarget import clip_fits
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_path
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        V2_MODEL,
        kinematic_fingerprint,
        model_cfg,
        resolve_model,
    )

    model = resolve_model(V2_MODEL)
    family, fp = model_cfg(model).clip_family, kinematic_fingerprint(model)
    found = [p for p in sorted(biomech_refs_path("clips/camargo2021").glob(f"*/{name}"))
             if clip_fits(p, family, fp)]  # fmt: skip
    if not found:
        pytest.skip(f"no {name} fitted to {model}")
    return found[0]


def clip_mtc(qpos: np.ndarray, stance: np.ndarray) -> dict[str, np.ndarray]:
    """Per side ("l", "r"): the clip's MTC (mm) of each swing."""
    from myosuite.core import trajectory_contacts as tc
    from myosuite.envs.myo.tasks.mimic.tracking.models import (
        V2_MODEL,
        compiled_body,
        resolve_model,
    )

    m = compiled_body(resolve_model(V2_MODEL))
    assert qpos.shape[1] == m.nq
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    capsule = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    out = {}
    for i, side in enumerate("lr"):
        calcn, toes = m.body(f"calcn_{side}").id, m.body(f"toes_{side}").id
        talus = m.body(f"talus_{side}").id
        fwd = d.xpos[toes] - d.xpos[calcn]
        fwd[2] = 0.0
        fwd_local = d.xmat[calcn].reshape(3, 3).T @ (fwd / np.linalg.norm(fwd))
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in (calcn, toes)
                 and (m.geom_contype[g] or m.geom_conaffinity[g])]  # fmt: skip
        low, front = np.empty(len(qpos)), np.empty(len(qpos))
        for t, q in enumerate(qpos):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            ahead = d.xmat[calcn].reshape(3, 3) @ fwd_local
            pts = []
            for g in geoms:
                rot = d.geom_xmat[g].reshape(3, 3)
                if m.geom_type[g] == capsule:
                    r, h = m.geom_size[g][:2]
                    pts += [
                        d.geom_xpos[g] + e * h * rot[:, 2] - [0, 0, r] for e in (1, -1)
                    ]
                else:
                    pts.append(d.geom_xpos[g] + rot @ tc.lowest_point(m, d, g))
            low[t] = min(p[2] for p in pts)
            front[t] = min(p[2] for p in pts if (p - d.xpos[talus]) @ ahead > 0)
        st = stance[:, i]
        out[side] = swing_mtc(front - stance_level(low, st), st) * 1e3
    return out


def subject_mtc(
    trial: Path, osim: Path, t: np.ndarray, stance: np.ndarray
) -> dict[str, np.ndarray]:
    """Per side: the subject's MTC (mm) of each swing, from the IK-posed foot markers."""
    from myosuite.integrations import camargo2021

    ik = camargo2021.read_table(trial / "ik_data.csv")
    metres = ("pelvis_tx", "pelvis_ty", "pelvis_tz")
    q = {k: np.interp(t, ik["Header"], v) * (1.0 if k in metres else np.pi / 180)
         for k, v in ik.items() if k != "Header"}  # fmt: skip
    bodies = opensim_bodies(osim, q)
    markers = opensim_markers(osim)
    pos = {}
    for side in "lr":
        for n in ("Heel", *TOE_MARKERS):
            body, loc = markers[f"{side.upper()}_{n}"]
            p, r = bodies[body]
            pos[side, n] = p + np.einsum("tij,j->ti", r, loc)
    floor = min(stance_level(pos[side, n][:, 1], stance[:, i]) for i, side in enumerate("lr")
                for n in ("Heel", *TOE_MARKERS)) - FLOOR_GAP_M  # fmt: skip
    out = {}
    for i, side in enumerate("lr"):
        st = stance[:, i]
        r = bodies[f"calcn_{side}"][1]
        mid = np.zeros(len(st), bool)
        for a, b in _runs(st):
            mid[a + int(0.2 * (b - a)) : a + int(0.5 * (b - a)) + 1] = True
        up_local = np.median(r[mid, 1, :], 0)  # ground y (up) in the calcn frame
        up = np.einsum("tij,j->ti", r, up_local / np.linalg.norm(up_local))
        sole = []
        for n in TOE_MARKERS:
            y = pos[side, n][:, 1]
            v = y - (stance_level(y, st) - floor) * up[:, 1]
            sole.append(v - stance_level(v, st))
        out[side] = swing_mtc(np.min(sole, 0), st) * 1e3
    return out


@needs_refs
@pytest.mark.xfail(
    strict=True,
    reason="the left toes of the fitted clips skim the floor in mid-swing (MTC 1.6 mm "
    "against the subject's 7.4 mm on AB06, 2.4 mm against 15.8 mm on AB07)",
)
@pytest.mark.parametrize("name", CLIPS)
def test_clip_keeps_subject_toe_clearance(name: str, rt: ModuleType) -> None:
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
    from myosuite.integrations import camargo2021

    path = _clip(name)
    with np.load(path, allow_pickle=False) as z:
        qpos, rate = z["qpos"], float(z["frequency"])
        meta = json.loads(str(z["refit_meta"]))
    root = camargo2021.dataset_root(biomech_refs_root())
    trial = root / meta["subject"] / "treadmill" / meta["trial"]
    (osim,) = sorted((root / meta["subject"] / "osimxml").glob("*.osim"))
    t_clip = meta["header_time_frame0_s"] + np.arange(len(qpos)) / rate
    got = clip_mtc(qpos, rt.trial_stance(trial, t_clip)["stance"])
    header = camargo2021.read_table(trial / "ik_data.csv")["Header"]
    t_ik = header[(header >= t_clip[0] - 1e-9) & (header <= t_clip[-1] + 1e-9)]
    want = subject_mtc(trial, osim, t_ik, rt.trial_stance(trial, t_ik)["stance"])
    report = {
        s: (float(np.median(got[s])), float(np.median(want[s])), len(got[s]))
        for s in "lr"
    }
    print(f"{name}: MTC median mm (clip, subject, swings): {report}")
    for side, (clip_mm, subject_mm, _) in report.items():
        assert clip_mm >= subject_mm - TOLERANCE_MM, (
            f"{side}: {clip_mm:.1f} < {subject_mm:.1f} mm"
        )
