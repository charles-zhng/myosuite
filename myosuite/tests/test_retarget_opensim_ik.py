"""The contact fit of ``scripts/mimic/retarget_opensim_ik.py`` (OpenSim IK to clips).

The shared contact functions are tested in ``test_trajectory_contacts.py``. The
Camargo tests refit treadmill trials of one subject and check the clip against its
source: the stance feet must not slide, and the walking speed must keep the same
ratio to the belt at neighbouring belt speeds (the ratio is the model's leg length
against the subject's, the same in every trial).
"""

from __future__ import annotations

import functools
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import mujoco
import numpy as np
import pytest

from myosuite.core import trajectory_contacts as tc

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "mimic" / "retarget_opensim_ik.py"
)
CAMARGO = "gait/camargo2021/AB06/treadmill"
TRIALS = {
    1.20: "treadmill_07_01_speed120",
    1.25: "treadmill_08_01_speed125",
    1.30: "treadmill_01_01_speed130",
}


@pytest.fixture(scope="module")
def rt() -> ModuleType:
    spec = importlib.util.spec_from_file_location("retarget_opensim_ik", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@functools.cache
def _refits(rt: ModuleType, model: str) -> dict[float, dict]:
    """Per belt speed: the refit's contact kinematics on *model* against the trial's
    stance (from the belts' force) and its speed over the IK's (belt included)."""
    from myosuite.core.fullbody_v2 import reference_data as rd

    out = {}
    for v, name in TRIALS.items():
        trial = rd.biomech_refs_path(CAMARGO, name)
        m, qpos, meta = rt.retarget_trial(trial, model, v)
        t = meta["header_time_frame0_s"] + np.arange(len(qpos)) / meta["frequency"]
        stance = rt.trial_stance(trial, t)["stance"]
        r = meta["residuals"]
        out[v] = {
            **tc.contact_kinematics(m, qpos, stance, 1.0 / meta["frequency"]),
            "speed_ratio": r["root_speed_mps_fitted"] / r["root_speed_mps_ik"],
            "touchdown_pct": touchdown_pct(tc.foot_contacts(m, qpos)[0], stance),
        }
    return out


@pytest.fixture(scope="module")
def refits(rt: ModuleType) -> dict[float, dict]:
    """The refits on the rigid body, the one the bounds below were measured on."""
    return _refits(rt, "myofullbody_v2_rigid")


DEFAULT_DRIFT = pytest.mark.xfail(
    strict=True,
    reason="2026-12-13 default body (toe range -72 deg): at 1.25 m/s the stance foot "
    "drifts 2.12 cm/s along the walk (bound 2 cm/s; rigid body within it)",
)


def touchdown_pct(height: np.ndarray, stance: np.ndarray) -> float:
    """Mean time (% of a gait cycle, negative: before) from each heel strike (stance
    onset) to the first frame from 15 % of a cycle before it at which the striking
    foot's lowest point is within 5 mm of the floor (0 if none is)."""
    lags = []
    for s in range(2):
        hs = np.flatnonzero(np.diff(stance[:, s].astype(int)) == 1) + 1
        cycle = np.median(np.diff(hs))
        for a in hs[hs >= 0.15 * cycle]:
            lo = a - int(0.15 * cycle)
            low = np.flatnonzero(height[lo : a + 1, s] < 0.005)
            lags.append(100.0 * (lo + low[0] - a) / cycle if len(low) else 0.0)
    return float(np.mean(lags))


@pytest.mark.tier2
@pytest.mark.biomech_refs(*(f"{CAMARGO}/{t}" for t in TRIALS.values()))
@pytest.mark.parametrize(
    "model",
    [
        "myofullbody_v2_rigid",
        pytest.param("myofullbody_v2", marks=DEFAULT_DRIFT),
    ],
)
def test_camargo_refit_keeps_the_stance_feet_still(rt: ModuleType, model: str) -> None:
    """A person on a treadmill does not slide on the belt: in the clip (belt motion
    added) the lowest point of a stance foot moves at under 3 cm/s (median), under
    2 cm/s in mid-stance, with no mean drift along the walk over 2 cm/s. It rests on
    the floor in mid-stance (median height under 3 mm) and the heel lands within
    15 mm of it (the model's 30 deg MTP range leaves the push-off toes of the other
    foot about 1 cm low; with the IK's locked MTP the landing heel floats 28 mm)."""
    for speed, k in _refits(rt, model).items():
        assert k["stance_slip_mps_median"] < 0.03, (speed, k)
        assert k["midstance_slip_mps_median"] < 0.02, (speed, k)
        assert abs(k["stance_slip_fwd_mps_mean"]) < 0.02, (speed, k)
        assert k["midstance_float_mm_median"] < 3.0, (speed, k)
        assert k["early_stance_float_mm_median"] < 15.0, (speed, k)
        assert k["penetration_mm"] < tc.PENETRATION_MM + 0.5, (speed, k)


@pytest.mark.tier2
@pytest.mark.biomech_refs(*(f"{CAMARGO}/{t}" for t in TRIALS.values()))
def test_camargo_refit_swing_foot_does_not_skim_the_floor(refits: dict) -> None:
    """The subject's heel marker comes within 5 mm of its height at the belt-force heel
    strike about 4 % of a cycle before it; the clip's striking foot may come within
    5 mm of the floor at most 6 % before (without the landing term, 8-9 %)."""
    for speed, k in refits.items():
        assert k["touchdown_pct"] > -6.0, (speed, k["touchdown_pct"])


@pytest.mark.tier2
@pytest.mark.biomech_refs(f"{CAMARGO}/{TRIALS[1.25]}")
def test_camargo_treadmill_gait_events_per_foot(rt: ModuleType) -> None:
    """Treadmill events come from each belt: left toe-offs are the left foot's (the
    trial's gcLeft ToeOff column repeats the right foot's), at 55-65 % of the left
    cycle, and heel strikes agree with gcLeft/gcRight within 10 ms."""
    from myosuite.core.fullbody_v2 import reference_data as rd

    trial = rd.biomech_refs_path(CAMARGO, TRIALS[1.25])
    ev, _ = rt.gait_events(trial, rt._read_csv(trial / "gcRight_data.csv")[1][:, 0])
    for side, name in (("left", "gcLeft"), ("right", "gcRight")):
        head, gc = rt._read_csv(trial / f"{name}_data.csv")
        ref = rt._events(gc[:, 0], gc[:, head.index("HeelStrike")])
        hs = ev[f"{side}_heel_strike"]
        lag = np.array([np.abs(hs - x).min() for x in ref[1:-1]])
        assert np.median(lag) < 0.01, (side, np.median(lag))
        to = ev[f"{side}_toe_off"]
        phase = [
            (x - hs[hs < x][-1]) / np.median(np.diff(hs)) for x in to if (hs < x).any()
        ]
        assert 0.55 < np.median(phase) < 0.65, (side, np.median(phase))
    assert not np.allclose(ev["left_toe_off"][:5], ev["right_toe_off"][:5], atol=0.05)


def _write_csv(path: Path, head: list[str], data: np.ndarray) -> None:
    np.savetxt(path, data, delimiter=",", header=",".join(head), comments="")


def _overground_trial(path: Path) -> Path:
    """A level-ground trial in the Camargo layout: 1 s gait cycles (right heel strikes
    at whole seconds, left half a cycle later, toe-offs 0.62 s after them), standing on
    the walkway's treadmill belts for the first 4 s, then walking off them."""
    t = np.arange(0.0, 20.0, 0.005)
    for side, off in (("Right", 0.0), ("Left", 0.5)):
        hs = 100.0 * ((t - off) % 1.0)
        to = 100.0 * ((t - off - 0.62) % 1.0)
        _write_csv(
            path / f"gc{side}_data.csv",
            ["Header", "HeelStrike", "ToeOff"],
            np.stack([t, hs, to], 1),
        )
    tf = np.arange(0.0, 20.0, 0.001)
    belt = np.where(tf < 4.0, 400.0, 0.0)
    _write_csv(
        path / "fp_data.csv",
        ["Header", "Treadmill_R_vy", "Treadmill_L_vy", "FP1_vy"],
        np.stack([tf, belt, belt, np.zeros_like(tf)], 1),
    )
    return path


@pytest.mark.tier1
def test_overground_gait_events_follow_the_gait_phase(
    rt: ModuleType, tmp_path: Path
) -> None:
    """Off the belts the fit takes stance from the gait phase, and the clip's gait
    events must come from it too: belt force outside the clip gives it no events."""
    trial = _overground_trial(tmp_path)
    t = np.arange(6.2, 12.2 + 1e-9, 0.01)
    st = rt.trial_stance(trial, t)
    assert st["fp"] is None
    ev, source = rt.gait_events(trial, t)
    ev = {k: [x for x in e if t[0] - 1e-9 <= x <= t[-1]] for k, e in ev.items()}
    for side, i, off in (("right", 1, 0.0), ("left", 0, 0.5)):
        hs, to = ev[f"{side}_heel_strike"], ev[f"{side}_toe_off"]
        assert len(hs) and len(to), (side, source, ev)
        onsets = t[np.flatnonzero(np.diff(st["stance"][:, i].astype(int)) == 1) + 1]
        np.testing.assert_allclose(hs, onsets, atol=0.011)
        lag = np.subtract(to, off + 0.62)
        np.testing.assert_allclose(lag, np.round(lag), atol=0.006)


def _walk_window(trial: Path) -> tuple[float, float]:
    """Longest run of ``walk`` labels in ``conditions_labels.csv`` (``Header`` times)."""
    import csv  # noqa: PLC0415

    with (trial / "conditions_labels.csv").open() as fh:
        rows = list(csv.reader(fh))[1:]
    t = np.array([float(r[0]) for r in rows])
    walk = np.append([r[1] == "walk" for r in rows], False).astype(int)
    edges = np.flatnonzero(np.diff(np.append(0, walk)))
    starts, ends = edges[0::2], edges[1::2] - 1
    k = int(np.argmax(ends - starts))
    return float(t[starts[k]]), float(t[ends[k]])


LEVELGROUND = "gait/camargo2021/AB06/levelground/levelground_ccw_normal_01_01"


@pytest.mark.tier2
@pytest.mark.biomech_refs(LEVELGROUND)
def test_camargo_levelground_refit_has_gait_events(rt: ModuleType) -> None:
    """The level-ground clip (walking segment, as the installed clips are cut) records
    both feet's heel strikes and toe-offs; the clip starts at a right heel strike and
    every later heel strike is a stance onset of the fit (within one frame)."""
    from myosuite.core.fullbody_v2 import reference_data as rd

    trial = rd.biomech_refs_path(*LEVELGROUND.split("/"))
    _, qpos, meta = rt.retarget_trial(
        trial, "myofullbody_v2", 0.0, window=_walk_window(trial), skip=0.2
    )
    ev = meta["gait_events_s"]
    print(meta["gait_event_source"], ev)
    for k in ("left_heel_strike", "left_toe_off", "right_heel_strike", "right_toe_off"):
        assert len(ev[k]), (k, meta["gait_event_source"])
    assert ev["right_heel_strike"][0] < 0.01
    t = np.arange(len(qpos)) / meta["frequency"]
    stance = rt.trial_stance(trial, meta["header_time_frame0_s"] + t)["stance"]
    for i, side in enumerate(("left", "right")):
        onsets = t[np.flatnonzero(np.diff(stance[:, i].astype(int)) == 1) + 1]
        for hs in ev[f"{side}_heel_strike"]:
            if hs > 0.01:
                assert np.abs(onsets - hs).min() < 0.011, (side, hs, onsets)


@pytest.mark.tier2
@pytest.mark.biomech_refs(*(f"{CAMARGO}/{t}" for t in TRIALS.values()))
def test_camargo_refit_speed_follows_the_belt(refits: dict) -> None:
    """The fitted speed over the IK's (belt) speed is set by the model's leg length
    against the subject's, the same in every trial: it may differ by at most 0.03
    between 1.20, 1.25 and 1.30 m/s, and lies between 0.85 and 1.05 (AB06's hip is
    8 % higher than the model's on the subject's scaled OpenSim model)."""
    ratio = {v: k["speed_ratio"] for v, k in refits.items()}
    assert max(ratio.values()) - min(ratio.values()) < 0.03, ratio
    assert all(0.85 < r < 1.05 for r in ratio.values()), ratio


def _feet() -> mujoco.MjModel:
    """Free pelvis, two calcanei on ankle hinges and toes on MTP hinges (frames level at ``qpos0``)."""
    side = """<body name="calcn_{s}" pos="0 {y} -0.9">
          <joint name="ankle_angle_{s}" axis="0 1 0"/>
          <geom type="box" size="0.08 0.04 0.02" pos="0.05 0 0" mass="1"/>
          <body name="toes_{s}" pos="0.15 0 0">
            <joint name="mtp_angle_{s}" axis="0 1 0" range="-72 30" limited="true"/>
            <geom type="box" size="0.03 0.04 0.01" pos="0.03 0 0" mass="0.2"/>
          </body></body>"""
    xml = (
        '<mujoco><compiler angle="degree"/><worldbody><body name="pelvis" pos="0 0 1">'
        '<freejoint/><geom type="sphere" size="0.1" mass="10"/>'
        + side.format(s="l", y=0.1)
        + side.format(s="r", y=-0.1)
        + "</body></worldbody></mujoco>"
    )
    return mujoco.MjModel.from_xml_string(xml)


def _low(m: mujoco.MjModel, q: np.ndarray, body: str) -> float:
    """Lowest point of *body*'s geom at *q*."""
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    g = int(np.flatnonzero(m.geom_bodyid == m.body(body).id)[0])
    return float(
        (d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ tc.lowest_point(m, d, g))[2]
    )


@pytest.mark.tier1
@pytest.mark.parametrize("below", [None, 0.005], ids=["rest_of_foot", "floor"])
def test_rest_toes_lift_the_toes_only_out_of_the_floor(below: float | None) -> None:
    """Toes out of the floor keep the source angle (standing, toes up); toes the foot's
    pitch drives below the level (the floor, or the rest of the foot where that is
    lower) are dorsiflexed by the least angle that brings their lowest point onto it."""
    m = _feet()
    ankle, mtp = (
        m.jnt_qposadr[m.joint(f"{j}_r").id] for j in ("ankle_angle", "mtp_angle")
    )
    q = np.tile(m.qpos0, (3, 1))
    q[:, mtp] = 0.1
    q[1, ankle] = np.radians(-20.0)
    q[2, ankle] = np.radians(20.0)
    rest = _low(m, q[2], "calcn_r")
    floor = None if below is None else rest - below
    assert _low(m, q[2], "toes_r") < rest - 0.005
    out, info = tc.rest_toes(m, q, floor)
    np.testing.assert_array_equal(out[:2], q[:2])
    level = rest if floor is None else floor
    assert _low(m, out[2], "toes_r") == pytest.approx(level, abs=1e-6)
    less = out[2].copy()
    less[mtp] += 1e-3 * np.sign(q[2, mtp] - out[2, mtp])
    assert _low(m, less, "toes_r") < level
    assert info["mtp_angle_r"]["frames_changed"] == 1
    assert info["mtp_angle_l"]["frames_changed"] == 0


@pytest.mark.tier1
def test_fills_refuse_measured_joints(rt: ModuleType) -> None:
    motion = SimpleNamespace(
        labels=("lumbar_extension", "arm_flex_r"),
        values=np.array([[0.0, 0.0], [0.0, 5.0]]),
    )
    rt._require_unmeasured(motion, (), ["flex_extension"], rt.LUMBAR_COLUMNS)
    with pytest.raises(ValueError, match="arm_flex_r"):
        rt._require_unmeasured(motion, (), ["shoulder_elv_r"], rt.ARM_COLUMNS)
    with pytest.raises(ValueError, match="flex_extension"):
        rt._require_unmeasured(
            motion, ("flex_extension",), ["flex_extension"], rt.LUMBAR_COLUMNS
        )


EVALUATION = {
    (subject, speed): f"gait/camargo2021/{subject}/treadmill/{name}"
    for subject in ("AB06", "AB07")
    for speed, name in TRIALS.items()
}
"""The six treadmill trials the training clips are evaluated on."""
TOE_DORSIFLEXION_MAX_DEG = 40.2 + 2 * 5.5
"""Peak first-MTP dorsiflexion in barefoot walking, mean + 2 SD (40.2 +- 5.5 deg, n = 26,
1.3 m/s; Williams, Arch & Bruening 2023, J Foot Ankle Res 16:44, Table 1; 42 deg, n = 33,
Nawoczenski et al. 1999, J Bone Joint Surg Am 81:370)."""
BELT_SPEED_RANGE = 0.031
"""Intra-stride range (maximum less minimum) of an instrumented Bertec belt's speed under a
walking subject, as a fraction of the set speed: 3.1 % at 1.2 m/s (n = 20; Tielke, Ahn &
Lee 2019, Sci Rep 9:12755) and about 3 % on a high-power treadmill (Savelberg et al. 1998,
Gait Posture 7:26). Camargo et al. 2021 walked their subjects on a Bertec instrumented
treadmill."""


@functools.cache
def _evaluation_clip(rt: ModuleType, key: tuple[str, float]) -> dict[str, list[float]]:
    """Per foot (L, R) of the default-body clip of one trial, fitted as the training
    clips are (``level_feet``): the largest stance MTP dorsiflexion (deg) and the mean
    slip of the lowest foot point over the last 20 % of each stance (m/s)."""
    from myosuite.core.fullbody_v2 import reference_data as rd

    trial = rd.biomech_refs_path(*EVALUATION[key].split("/"))
    m, qpos, meta = rt.retarget_trial(trial, "myofullbody_v2", key[1], level_feet=True)
    dt = 1.0 / meta["frequency"]
    stance = rt.trial_stance(
        trial, meta["header_time_frame0_s"] + np.arange(len(qpos)) * dt
    )["stance"]
    _, disp = tc.foot_contacts(m, qpos)
    slip = np.linalg.norm(disp[..., :2], axis=-1) / dt
    late = tc.stance_part(stance, 0.8, 1.0)[:-1] & stance[:-1] & stance[1:]
    out: dict[str, list[float]] = {"peak_dorsiflexion_deg": [], "late_slip_mps": []}
    for s, side in enumerate("lr"):
        adr = m.jnt_qposadr[m.joint(f"mtp_angle_{side}").id]
        out["peak_dorsiflexion_deg"].append(
            float(np.degrees(-qpos[stance[:, s], adr]).max())
        )
        out["late_slip_mps"].append(float(slip[late[:, s], s].mean()))
    return out


@pytest.mark.tier2
@pytest.mark.biomech_refs(*EVALUATION.values())
@pytest.mark.parametrize(
    "key", list(EVALUATION), ids=[f"{s}-{v}" for s, v in EVALUATION]
)
def test_camargo_stance_toes_within_walking_dorsiflexion(
    rt: ModuleType, key: tuple[str, float]
) -> None:
    """No toe marker or angle is in the data, so the fitter sets the MTP: in belt stance it
    may not dorsiflex past the barefoot walking population's mean + 2 SD."""
    got = _evaluation_clip(rt, key)
    print(key, got)
    for v in got["peak_dorsiflexion_deg"]:
        assert v <= TOE_DORSIFLEXION_MAX_DEG


@pytest.mark.tier2
@pytest.mark.biomech_refs(*EVALUATION.values())
@pytest.mark.xfail(
    strict=True,
    reason="DEFECT: over the last 20 % of stance the lowest foot point slides at "
    "0.12-0.27 m/s (both feet, six trials; 0.16-0.35 m/s with the toes held at a pitch "
    "target), bound 3.1 % of the belt speed (0.037-0.040 m/s). In double support the two "
    "feet's lowest points move relative to each other at 0.39-0.52 m/s (AB06 and AB07 at "
    "1.25 m/s, AB07 at 1.30 m/s; last 10 % of right stance), which no root fit removes",
)
@pytest.mark.parametrize(
    "key", list(EVALUATION), ids=[f"{s}-{v}" for s, v in EVALUATION]
)
def test_camargo_push_off_foot_does_not_slide(
    rt: ModuleType, key: tuple[str, float]
) -> None:
    """A loaded foot does not slide on the belt; the clip adds the set belt speed, so in
    the last 20 % of stance (push-off) its lowest point may move at most as fast as the
    belt's own speed varies within a stride."""
    got = _evaluation_clip(rt, key)
    print(key, got)
    for v in got["late_slip_mps"]:
        assert v <= BELT_SPEED_RANGE * key[1]
