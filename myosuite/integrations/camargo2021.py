# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Joint kinetics of the Camargo et al. 2021 treadmill trials (*J Biomech* 119:110320; CC BY 4.0).

The data are not distributed with MyoSuite; they live under
``$MYOSUITE_BIOMECH_REFS/gait/camargo2021`` (see its ``README.md``). Per trial folder this
module reads the OpenSim IK (``ik_data.csv``, deg, 200 Hz) and ID (``id_data.csv``,
absolute N m, 200 Hz; the authors' ID setup low-passes the coordinates at 6 Hz) and the
right/left gait phase (``gcRight_data.csv``, ``gcLeft_data.csv``: percent since the last
heel strike), the subject heights and masses (``SubjectInfo.csv``), the scaled
OpenSim models (``<subject>/osimxml``, for :func:`subject_data`) and the treadmill belts'
vertical forces (``fp_data.csv``, for :func:`belt_contact_timing`).

Conventions returned (:class:`~myosuite.biomechanics.joint_kinetics.KineticCycles`): the
authors' model is gait2392-derived, whose knee angle is negative in flexion; the knee
angle and moment are negated to the Rajagopal/model convention (flexion positive). All
other coordinates keep their sign. Moments are divided by the subject mass. Power is
the ID moment times the IK coordinate velocity, both low-passed at the ID's 6 Hz.

The authors' scaled models can be posed by their IK (:func:`opensim_body_poses`,
:func:`posed_markers`), which :func:`cop_outside_foot` uses to check a treadmill trial's
centre of pressure against the foot, and :func:`plate_stance` gives it relative to the
ankle for a clip's plate check. The published ID applies each belt's force at its
CoP, so a misplaced CoP carries into the joint moments (AB06's treadmill CoP is ahead of
the foot for most of stance; AB07's is not).
"""

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from myosuite.biomechanics import joint_kinetics as jk
from myosuite.biomechanics.measured_signals import Trace, body_weights, joint_power

if TYPE_CHECKING:
    from myosuite.biomechanics.clip_consistency import PlateStance
    from myosuite.biomechanics.contact_timing import ContactTiming
    from myosuite.core.fullbody_v2.subject_bodies import SubjectData

SIGN: dict[str, float] = {"knee_angle": -1.0}
"""gait2392 -> model sign changes (angle and moment); other coordinates keep theirs."""

RATE_HZ = 200.0
"""IK/ID sampling rate."""


def dataset_root(refs: Path) -> Path:
    """The Camargo folder under the reference-data root *refs*."""
    return Path(refs) / "gait" / "camargo2021"


def read_table(path: Path) -> dict[str, np.ndarray]:
    """Columns of a CSV table with a header row, as float arrays."""
    with Path(path).open(newline="") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], np.array(rows[1:], dtype=float)
    return {h: body[:, i] for i, h in enumerate(head)}


def _subject_row(root: Path, subject: str) -> dict[str, str]:
    with (Path(root) / "SubjectInfo.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["Subject"] == subject:
                return row
    raise KeyError(subject)


def subject_mass(root: Path, subject: str) -> float:
    """Body mass [kg] of *subject* from ``SubjectInfo.csv``."""
    return float(_subject_row(root, subject)["Weight"])


def subject_data(root: Path, subject: str) -> SubjectData:
    """What :func:`~myosuite.core.fullbody_v2.subject_bodies.subject_body` needs of a subject.

    Height [m] and mass [kg] from ``SubjectInfo.csv`` and the authors' scaled
    gait2392 model (``<subject>/osimxml/*.osim``, OpenSim 4).

    Returns:
        The subject's data.
    """
    from myosuite.core.fullbody_v2.subject_bodies import SubjectData  # noqa: PLC0415

    root = Path(root)
    row = _subject_row(root, subject)
    (osim,) = sorted((root / subject / "osimxml").glob("*.osim"))
    return SubjectData(
        subject=subject,
        dataset="camargo2021",
        height=float(row["Height"]),
        mass=float(row["Weight"]),
        scaled_model=str(osim),
        sources=(str(osim), str(root / "SubjectInfo.csv")),
    )


def heel_strikes(phase_pct: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Times where the ``HeelStrike`` percent drops (wraps from about 100 to 0)."""
    i = np.flatnonzero(np.diff(phase_pct) < -50.0) + 1
    return t[i]


def read_kinetic_cycles(
    trial: Path,
    subject: str,
    mass_kg: float,
    speed_m_s: float,
    side: str = "r",
    skip: int = 3,
    points: int = 101,
    lowpass_hz: float = 6.0,
) -> jk.KineticCycles:
    """Phase-normalised moments, powers and angles of one leg over a trial's strides.

    Args:
        trial: Trial folder (e.g. ``AB06/treadmill/treadmill_08_01_speed125``).
        subject: Subject id.
        mass_kg: Subject mass for the normalisation [kg].
        speed_m_s: Belt speed of the trial [m/s].
        side: ``"r"`` or ``"l"``.
        skip: Leading strides dropped (adaptation after a speed change).
        points: Samples per cycle.
        lowpass_hz: Low-pass of angles and moments before differentiation and power.

    Returns:
        Cycles of :data:`~myosuite.biomechanics.joint_kinetics.LEG_COORDINATES` (side
        *side*) and the three lumbar coordinates (moments only; the IK locks them).
    """
    trial = Path(trial)
    ik = read_table(trial / "ik_data.csv")
    idd = read_table(trial / "id_data.csv")
    gc = read_table(trial / ("gcRight_data.csv" if side == "r" else "gcLeft_data.csv"))
    t = ik["Header"]
    if not np.allclose(t, idd["Header"]):
        raise ValueError(f"{trial}: IK and ID time stamps differ")
    hs = heel_strikes(gc["HeelStrike"], gc["Header"])
    cyc = np.stack([hs[:-1], hs[1:]], 1)
    cyc = cyc[(np.diff(cyc, axis=1)[:, 0] > 0.6) & (np.diff(cyc, axis=1)[:, 0] < 2.0)][
        skip:
    ]
    coords = (*jk.LEG_COORDINATES, *jk.LUMBAR_COORDINATES)
    k, n = len(cyc), len(coords)
    mom, pw, ang = (np.full((k, points, n), np.nan) for _ in range(3))
    for c, name in enumerate(coords):
        col = name if name.startswith("lumbar") else f"{name}_{side}"
        s = SIGN.get(name, 1.0)
        m = jk.lowpass(s * idd[f"{col}_moment"] / mass_kg, RATE_HZ, lowpass_hz)
        mom[:, :, c] = jk.cycle_average(m, t, cyc, points)[0]
        if name.startswith("lumbar"):
            continue
        a = jk.lowpass(s * ik[col], RATE_HZ, lowpass_hz)
        v = np.gradient(np.radians(a), t)
        ang[:, :, c] = jk.cycle_average(a, t, cyc, points)[0]
        pw[:, :, c] = jk.cycle_average(m * v, t, cyc, points)[0]
    return jk.KineticCycles(
        source=f"camargo2021/{subject}/{trial.name}",
        subject=np.array([subject] * k),
        coordinates=coords,
        moment=mom,
        power=pw,
        angle=ang,
        stride_s=np.diff(cyc, axis=1)[:, 0],
        speed_m_s=np.full(k, float(speed_m_s)),
        notes={"side": side, "skip": skip, "lowpass_hz": lowpass_hz,
               "sign": "knee angle and moment negated (gait2392 -> flexion positive)",
               "power": "ID moment x d(IK angle)/dt, both low-passed",
               "lumbar": "IK locks the lumbar coordinates; moments only"},
    )  # fmt: skip


EMG_RATE_HZ = 1000.0
"""EMG and force-plate sampling rate (``emg_data.csv``, ``fp_data.csv``)."""


def read_trial_series(
    trial: Path, mass_kg: float, emg_lowpass_hz: float = 6.0
) -> dict[str, Trace]:
    """Measured time series of one trial on its ``Header`` clock [s].

    Keys (model conventions; *measured_signals* names):

    * ``grf_vertical_{r,l}``, ``grf_forward_{r,l}``: belt force on the subject [BW],
      1000 Hz; vertical is ``Treadmill_<S>_vy``, forward is ``-Treadmill_<S>_vz`` (as
      in ``scripts/eval_fullbody_v2_biomech.py``). Level-ground trials hold the
      walkway plates in the same columns.
    * ``{hip_flexion,knee_angle,ankle_angle}_r``: IK angles [deg], 200 Hz, knee
      negated (:data:`SIGN`).
    * ``ankle_power_r``: ID ankle moment per kg times the IK ankle velocity [W/kg],
      both low-passed at 6 Hz (as :func:`read_kinetic_cycles`).
    * ``emg_<channel>``: rectified, ``emg_lowpass_hz`` low-passed envelopes of
      ``emg_data.csv`` [V], 1000 Hz (the scorer's filter, no band-pass).

    Args:
        trial: Trial folder.
        mass_kg: Subject mass [kg] (:func:`subject_mass`).
        emg_lowpass_hz: Envelope low-pass [Hz].

    Returns:
        Key -> :class:`~myosuite.biomechanics.measured_signals.Trace`.
    """
    from myosuite.biomechanics.emg import EMGFilterConfig, process_emg  # noqa: PLC0415

    trial = Path(trial)
    out: dict[str, Trace] = {}
    fp = read_table(trial / "fp_data.csv")
    for s in "rl":
        pre = f"Treadmill_{s.upper()}"
        out[f"grf_vertical_{s}"] = Trace(
            fp["Header"], body_weights(fp[f"{pre}_vy"], mass_kg), "BW"
        )
        out[f"grf_forward_{s}"] = Trace(
            fp["Header"], body_weights(-fp[f"{pre}_vz"], mass_kg), "BW"
        )
    ik, idd = read_table(trial / "ik_data.csv"), read_table(trial / "id_data.csv")
    tk = ik["Header"]
    for c in ("hip_flexion", "knee_angle", "ankle_angle"):
        out[f"{c}_r"] = Trace(tk, SIGN.get(c, 1.0) * ik[f"{c}_r"], "deg")
    out["ankle_power_r"] = Trace(
        tk,
        joint_power(idd["ankle_angle_r_moment"] / mass_kg, ik["ankle_angle_r"], tk),
        "W/kg",
    )
    emg = read_table(trial / "emg_data.csv")
    names = [k for k in emg if k != "Header"]
    env = process_emg(
        np.nan_to_num(np.stack([emg[k] for k in names], 1)),
        EMG_RATE_HZ,
        EMGFilterConfig(bandpass_hz=None, lowpass_hz=emg_lowpass_hz, normalize="none"),
    )
    for i, k in enumerate(names):
        out[f"emg_{k}"] = Trace(emg["Header"], env[:, i], "V")
    return out


BELT_LOWPASS_HZ = 15.0
"""Low-pass of the belt forces before contact timing (removes the swing-phase spikes)."""


def belt_contact_timing(
    trial: Path,
    subject: str,
    window: tuple[float, float] | None = None,
    trailing: str = "r",
) -> ContactTiming:
    """Weight-transfer timing of a treadmill trial from the belts' vertical force.

    Args:
        trial: Treadmill trial folder (``fp_data.csv``, 1000 Hz, ``Header`` clock).
        subject: Subject id (its mass sets the contact threshold).
        window: ``(t0, t1)`` in the ``Header`` clock (e.g. a clip's frames); ``None``: all.
        trailing: The foot whose cycles the timing is a percentage of.

    Returns:
        :func:`~myosuite.biomechanics.contact_timing.contact_timing` of the trial.
    """
    from myosuite.biomechanics.contact_timing import contact_timing  # noqa: PLC0415

    trial = Path(trial)
    fp = read_table(trial / "fp_data.csv")
    t = fp["Header"]
    rate = 1.0 / float(np.median(np.diff(t)))
    force = {
        s: jk.lowpass(fp[f"Treadmill_{s.upper()}_vy"], rate, BELT_LOWPASS_HZ)
        for s in "lr"
    }
    sel = (
        np.ones(len(t), bool) if window is None else (t >= window[0]) & (t <= window[1])
    )
    lead = "l" if trailing == "r" else "r"
    weight = subject_mass(trial.parents[2], subject) * 9.81
    return contact_timing(force[trailing][sel], force[lead][sel], t[sel], weight)


# --------------------------------------------------------------------------- posed model


def _vec(el: ET.Element, tag: str) -> np.ndarray:
    return np.array([float(x) for x in el.find(tag).text.split()])


def _axis_rotation(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """``(T, 3, 3)`` rotations about *axis* by each *angle* [rad] (Rodrigues)."""
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    angle = np.asarray(angle, float)[..., None, None]
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def _function(el: ET.Element) -> Callable[[np.ndarray], np.ndarray]:
    kinds = ("LinearFunction", "Constant", "SimmSpline", "MultiplierFunction")
    f = next(c for c in el if c.tag in kinds)
    if f.tag == "LinearFunction":
        a, b = _vec(f, "coefficients")
        return lambda x: a * x + b
    if f.tag == "Constant":
        v = float(f.find("value").text)
        return lambda x: np.full_like(x, v)
    if f.tag == "SimmSpline":
        from scipy.interpolate import CubicSpline  # noqa: PLC0415

        return CubicSpline(_vec(f, "x"), _vec(f, "y"))
    inner, scale = _function(f.find("function")), float(f.find("scale").text)
    return lambda x: scale * inner(x)


def opensim_body_poses(
    osim: Path, q: Mapping[str, np.ndarray]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Ground pose of every body of an OpenSim 4 model built from ``CustomJoint`` s.

    Args:
        osim: ``.osim`` file (the authors' scaled gait2392 models).
        q: Coordinate name -> ``(T,)`` values [rad, m]; every joint coordinate.

    Returns:
        Body name -> (origin ``(T, 3)``, rotation body-to-ground ``(T, 3, 3)``).
    """
    root = ET.parse(osim).getroot()
    n = len(next(iter(q.values())))
    out = {"ground": (np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)))}
    joints = []
    for j in root.iter("CustomJoint"):
        frames = {}
        for pf in j.find("frames").iter("PhysicalOffsetFrame"):
            o = _vec(pf, "orientation")
            e = np.eye(3)
            rot = (
                _axis_rotation(e[0], o[0])
                @ _axis_rotation(e[1], o[1])
                @ _axis_rotation(e[2], o[2])
            )
            parent = pf.find("socket_parent").text.split("/")[-1]
            frames[pf.get("name")] = (parent, _vec(pf, "translation"), rot)
        axes = []
        for ta in j.find("SpatialTransform").iter("TransformAxis"):
            coords = (ta.find("coordinates").text or "").split()
            axes.append(
                (
                    ta.get("name"),
                    _vec(ta, "axis"),
                    coords[0] if coords else None,
                    _function(ta),
                )
            )
        joints.append((frames[j.find("socket_parent_frame").text],
                       frames[j.find("socket_child_frame").text], axes))  # fmt: skip
    while joints:
        ready = [jt for jt in joints if jt[0][0] in out]
        if not ready:
            raise ValueError(f"{osim}: joints not connected to ground")
        for jt in ready:
            (pb, pt, pr), (cb, ct, cr), axes = jt
            p, r = out[pb]
            pj, rj = p + np.einsum("tij,j->ti", r, pt), r @ pr
            trans, rot = np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1))
            for name, axis, coord, fn in axes:
                v = fn(q[coord] if coord is not None else np.zeros(n))
                if name.startswith("translation"):
                    trans += v[:, None] * axis
                else:
                    rot = rot @ _axis_rotation(axis, v)
            rb = rj @ rot @ cr.T
            out[cb] = (
                pj
                + np.einsum("tij,tj->ti", rj, trans)
                - np.einsum("tij,j->ti", rb, ct),
                rb,
            )
            joints.remove(jt)
    return out


def opensim_markers(osim: Path) -> dict[str, tuple[str, np.ndarray]]:
    """Marker name -> (body, location in the body frame [m]) of an OpenSim model."""
    return {
        mk.get("name"): (
            mk.find("socket_parent_frame").text.split("/")[-1],
            _vec(mk, "location"),
        )
        for mk in ET.parse(osim).getroot().iter("Marker")
    }


def ik_coordinates(ik: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """IK table columns as model coordinates: degrees to radians, pelvis translations in m."""
    metres = ("pelvis_tx", "pelvis_ty", "pelvis_tz")
    return {k: np.asarray(v, float) * (1.0 if k in metres else np.pi / 180)
            for k, v in ik.items() if k != "Header"}  # fmt: skip


def posed_markers(
    osim: Path, q: Mapping[str, np.ndarray], names: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Ground positions ``(T, 3)`` of model markers *names* at coordinates *q* [rad, m]."""
    bodies, mk = opensim_body_poses(osim, q), opensim_markers(osim)
    out = {}
    for name in names:
        body, loc = mk[name]
        p, r = bodies[body]
        out[name] = p + np.einsum("tij,j->ti", r, loc)
    return out


COP_TOLERANCE_M = 0.02
"""Allowance beyond the heel and toe-tip markers before the CoP counts as outside the foot [m].

Covers the shoe sole past the markers, marker and IK error (about 1 cm) and the treadmill's
CoP error (a few mm). With it, AB07's loaded CoP is outside in 2-8 % of samples (the
end of push-off, under the toes) and AB06's in 58-64 %."""

COP_MIN_LOAD_BW = 0.1
"""Vertical force below which the CoP is not checked [body weights] (CoP is noisy at low load)."""


def cop_outside_foot(
    trial: Path,
    root: Path,
    subject: str,
    side: str = "r",
    tolerance_m: float = COP_TOLERANCE_M,
    min_load_bw: float = COP_MIN_LOAD_BW,
) -> dict[str, float]:
    """How often a treadmill trial's centre of pressure lies outside the subject's foot.

    The foot is the horizontal segment from the heel marker to the toe-tip marker of the
    authors' scaled model posed by their IK (``osimxml/*.osim``, ``ik_data.csv``); the
    CoP is that belt's (``fp_data.csv``). Loaded samples (vertical force above
    *min_load_bw*) whose CoP projects more than *tolerance_m* behind the heel marker or
    ahead of the toe-tip marker count as outside. The toe-tip marker sits about 1 cm in
    front of the posed MTP joint, so "ahead" means under or beyond the toes.

    Args:
        trial: Treadmill trial folder.
        root: Camargo dataset root (for ``SubjectInfo.csv`` and the model).
        subject: Subject id.
        side: ``"r"`` or ``"l"`` (belt and foot).
        tolerance_m: Allowance beyond the markers [m].
        min_load_bw: Load threshold [body weights].

    Returns:
        ``fraction_outside``, ``fraction_ahead``, ``fraction_behind`` (of loaded samples),
        ``ahead_p95_m`` (95th percentile of the CoP's distance past the toe-tip marker),
        ``foot_length_m`` (heel to toe-tip marker), ``n_loaded``, ``tolerance_m``.
    """
    trial, root = Path(trial), Path(root)
    (osim,) = sorted((root / subject / "osimxml").glob("*.osim"))
    ik, fp = read_table(trial / "ik_data.csv"), read_table(trial / "fp_data.csv")
    tk, tf = ik["Header"], fp["Header"]
    keep = (tf >= tk[0]) & (tf <= tk[-1])
    tf = tf[keep]
    pre, mk = f"Treadmill_{side.upper()}", f"{side.upper()}_"
    pos = posed_markers(osim, ik_coordinates(ik), (f"{mk}Heel", f"{mk}Toe_Tip"))
    heel, toe = (np.stack([np.interp(tf, tk, pos[f"{mk}{n}"][:, i]) for i in range(3)], 1)
                 for n in ("Heel", "Toe_Tip"))  # fmt: skip
    u = toe - heel
    u[:, 1] = 0.0
    length = np.linalg.norm(u, axis=1)
    cop = np.stack([fp[f"{pre}_p{a}"][keep] for a in "xyz"], 1)
    along = np.einsum("ti,ti->t", cop - heel, u / length[:, None])
    loaded = fp[f"{pre}_vy"][keep] > min_load_bw * subject_mass(root, subject) * 9.81
    ahead = along[loaded] - length[loaded]
    is_ahead, is_behind = ahead > tolerance_m, along[loaded] < -tolerance_m
    n = int(loaded.sum())
    return {
        "fraction_outside": float(np.mean(is_ahead | is_behind)) if n else float("nan"),
        "fraction_ahead": float(np.mean(is_ahead)) if n else float("nan"),
        "fraction_behind": float(np.mean(is_behind)) if n else float("nan"),
        "ahead_p95_m": float(np.percentile(ahead, 95)) if n else float("nan"),
        "foot_length_m": float(np.median(length)),
        "n_loaded": n,
        "tolerance_m": float(tolerance_m),
    }


STANCE_N = 50.0
"""Belt vertical force (after :data:`BELT_LOWPASS_HZ`) above which a foot is in stance [N],
as the clips' stance (``scripts/mimic/retarget_opensim_ik.py``)."""
MIN_PHASE_S = 0.1
"""Stance or swing runs shorter than this are merged [s]."""


def plate_stance(trial: Path, root: Path, subject: str, side: str = "r") -> PlateStance:
    """A treadmill trial's stances of one leg with its centre of pressure from the ankle.

    The ankle centre is the talus origin of the authors' scaled model posed by their IK;
    the walking direction is the median horizontal heel-to-toe-tip axis of both posed
    feet. The centre of pressure is the belt's (``fp_data.csv``), counted where the
    belt carries over :data:`COP_MIN_LOAD_BW`. Stance and single support come from
    the belts' vertical force (:data:`STANCE_N`, runs under :data:`MIN_PHASE_S`
    merged); the ankle moment is the authors' ID (``id_data.csv``) per subject kg.

    Args:
        trial: Treadmill trial folder.
        root: Camargo dataset root.
        subject: Subject id.
        side: ``"r"`` or ``"l"``.

    Returns:
        The stances, on the trial's ``Header`` clock.
    """
    from myosuite.biomechanics.clip_consistency import PlateStance  # noqa: PLC0415
    from myosuite.core.trajectory_contacts import clean_runs  # noqa: PLC0415

    trial, root = Path(trial), Path(root)
    (osim,) = sorted((root / subject / "osimxml").glob("*.osim"))
    ik, fp = read_table(trial / "ik_data.csv"), read_table(trial / "fp_data.csv")
    idd = read_table(trial / "id_data.csv")
    tk, tf = ik["Header"], fp["Header"]
    keep = (tf >= tk[0]) & (tf <= tk[-1])
    tf = tf[keep]
    q = ik_coordinates(ik)
    names = tuple(f"{s}_{n}" for s in "RL" for n in ("Heel", "Toe_Tip"))
    mk = posed_markers(osim, q, names)
    axes = []
    for s in "RL":
        u = mk[f"{s}_Toe_Tip"] - mk[f"{s}_Heel"]
        u[:, 1] = 0.0
        axes.append(u / np.linalg.norm(u, axis=1, keepdims=True))
    w = np.median(np.concatenate(axes), axis=0)
    w[1] = 0.0
    w /= np.linalg.norm(w)
    talus = opensim_body_poses(osim, q)[f"talus_{side}"][0]
    ankle = np.stack([np.interp(tf, tk, talus[:, i]) for i in range(3)], 1)
    mass = subject_mass(root, subject)
    rate = 1.0 / float(np.median(np.diff(tf)))
    load = {
        s: jk.lowpass(fp[f"Treadmill_{s.upper()}_vy"][keep], rate, BELT_LOWPASS_HZ)
        for s in "lr"
    }
    on = clean_runs(
        np.stack([load[s] > STANCE_N for s in "lr"], 1), round(MIN_PHASE_S * rate)
    )
    k = "lr".index(side)
    edges = np.diff(np.r_[False, on[:, k], False].astype(int))
    a, b = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    whole = (a > 0) & (b < len(tf) - 1)
    pre = f"Treadmill_{side.upper()}"
    cop = np.stack([fp[f"{pre}_p{x}"][keep] for x in "xyz"], 1)
    loaded = fp[f"{pre}_vy"][keep] > COP_MIN_LOAD_BW * mass * 9.81
    moment = idd[f"ankle_angle_{side}_moment"] / mass
    return PlateStance(
        time=tf,
        cop_ahead_m=np.where(loaded, (cop - ankle) @ w, np.nan),
        single_support=on[:, k] & ~on[:, 1 - k],
        stances=np.stack([tf[a[whole]], tf[b[whole]]], 1),
        ankle_moment_nm_kg=np.interp(tf, idd["Header"], moment),
    )
