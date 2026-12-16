"""Cohort walking references: segment angles, arm swing, cohort scoring and the two readers."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import gait_cohort as gc
from myosuite.biomechanics import segment_motion as sm

pytestmark = pytest.mark.tier1


def _rot(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def test_segment_angles_recover_the_composed_rotation_and_signs() -> None:
    walk = sm.walking_frame(np.array([0.0, 1.0, 0.0]))
    local = _rot("z", 7.0) @ _rot("x", -4.0) @ _rot("y", 3.0)
    ang = sm.segment_angles(walk @ local, walk)
    np.testing.assert_allclose(ang, [3.0, -4.0, 7.0], atol=1e-9)
    lean = sm.frame_from_axes(np.array([1.0, 0, -0.1]), np.array([0.1, 0, 1.0]))
    assert sm.segment_angles(lean, np.eye(3))[0] > 5.0  # top forward: positive tilt
    drop_r = sm.frame_from_axes(np.array([1.0, 0, 0]), np.array([0, -0.1, 1.0]))
    assert sm.segment_angles(drop_r, np.eye(3))[1] > 5.0  # right side down: positive


def test_marker_frames_match_a_known_pose() -> None:
    rot = _rot("z", 30.0) @ _rot("y", 10.0)
    pts = {"lasis": [0.1, 0.12, 0], "rasis": [0.1, -0.12, 0], "lpsis": [-0.08, 0.04, 0.05],
           "rpsis": [-0.08, -0.04, 0.05], "c7": [-0.07, 0, 0.45], "t10": [-0.12, 0, 0.2],
           "ij": [0.06, 0, 0.42], "px": [0.1, 0, 0.25]}  # fmt: skip
    w = {k: rot @ np.array(v) for k, v in pts.items()}
    pel = sm.pelvis_frame_markers(w["lasis"], w["rasis"], w["lpsis"], w["rpsis"])
    tho = sm.thorax_frame_markers(w["c7"], w["t10"], w["ij"], w["px"])
    for f in (pel, tho):
        np.testing.assert_allclose(f.T @ f, np.eye(3), atol=1e-12)
        assert np.linalg.det(f) == pytest.approx(1.0)
        np.testing.assert_allclose(f[:, 1], rot[:, 1], atol=1e-12)  # left axis


def test_humerus_flexion_is_the_sagittal_angle_in_the_thorax() -> None:
    tho = np.repeat(np.eye(3)[None], 3, 0)
    sho = np.zeros((3, 3))
    a = np.radians([20.0, 0.0, -30.0])
    elb = np.stack([np.sin(a), np.full(3, 0.05), -np.cos(a)], 1) * 0.3
    np.testing.assert_allclose(
        sm.humerus_flexion(sho, elb, tho), [20.0, 0.0, -30.0], atol=1e-9
    )


def test_side_cycles_keep_plausible_strides_after_the_skip() -> None:
    c = gc.side_cycles(np.array([0.5, 1.5, 2.5, 2.7, 3.8, 6.0]))
    np.testing.assert_allclose(c, [[1.5, 2.5], [2.7, 3.8]])


ROCKER_XML = (
    "<mujoco><worldbody>"
    "<body name='pelvis'><freejoint/><geom size='.1'/>"
    "<body name='torso' pos='0 0 .3'><geom size='.1'/>"
    "<body name='humerus_r' pos='0 -.2 .2'><geom size='.05'/>"
    "<body name='ulna_r' pos='0 0 -.3'><geom size='.05'/></body></body>"
    "<body name='humerus_l' pos='0 .2 .2'><geom size='.05'/>"
    "<body name='ulna_l' pos='0 0 -.3'><geom size='.05'/></body></body>"
    "</body></body></worldbody></mujoco>"
)


def _rocking_qpos(t: np.ndarray, amplitude_deg: float = 4.0) -> np.ndarray:
    """Free-body poses rolling about the walking axis with one cycle per second."""
    qpos = np.zeros((len(t), 7))
    for i, a in enumerate(np.radians(amplitude_deg * np.sin(2 * np.pi * t))):
        mujoco.mju_axisAngle2Quat(qpos[i, 3:], np.array([1.0, 0, 0]), a)
    return qpos


def test_score_rollout_against_a_synthetic_cohort() -> None:
    """A model whose gluteus maximus follows the cohort mean scores r = 1 and no lag; its
    8 deg pelvic obliquity range is scored against the subjects' ranges."""
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, 101)
    s = 10
    burst = np.exp(-((x - 0.05) ** 2) / 0.004) + np.exp(-((x - 1.05) ** 2) / 0.004)
    emg = np.repeat((burst + 0.05)[None, :, None], 8, 2) * (
        1 + 0.05 * rng.random((s, 1, 8))
    )
    obl = np.stack([a * np.sin(2 * np.pi * x) for a in rng.uniform(3, 6, s)])
    angles = obl[:, :, None] * np.array([0.3, 1.0, 1.5])
    cohort = gc.Cohort("schreiber2019", {
        "code": np.array([f"S{i}" for i in range(s)]), "age": np.full(s, 30.0),
        "male": np.arange(s) % 2 == 0, "band/R/stride_s": np.full(s, 1.0),
        "band/R/emg": emg, "band/R/pelvis_angles": angles, "band/R/thorax_angles": angles,
        "band/R/arm_R": obl, "band/R/arm_L": obl,
    })  # fmt: skip
    t = np.arange(0.0, 6.0, 0.01)
    act = np.interp(t % 1.0, x, burst + 0.05)
    r = {"time": t, "qpos": _rocking_qpos(t), "heel_strike_r": np.arange(0.0, 6.5, 1.0),
         "heel_strike_l": np.arange(0.5, 6.5, 1.0), "muscle_names": np.array(["glmax1_r", "glmax2_r"]),
         "max_isometric_force": np.array([500.0, 500.0]), "activation": np.stack([act, act], 1)}  # fmt: skip
    m = mujoco.MjModel.from_xml_string(ROCKER_XML)
    out = gc.score_rollout(r, {"schreiber2019": cohort}, m)
    e = out["emg"]["schreiber2019/R/GMAX/all"]
    assert (
        e["r"] > 0.99
        and abs(e["lag_ms"]) < 11
        and e["muscles"] == ["glmax1_r", "glmax2_r"]
    )
    v = out["rom"]["schreiber2019/R/pelvis_obliquity/all"]
    assert v["model"] == pytest.approx(8.0, abs=0.1)
    assert v["mean"] == pytest.approx(np.ptp(obl, 1).mean())
    assert "schreiber2019/R/GMED/all" not in out["emg"]  # no model gluteus medius


def test_model_motion_and_frames_on_a_rocking_free_body() -> None:
    m = mujoco.MjModel.from_xml_string(ROCKER_XML)
    t = np.linspace(0, 2, 201)
    qpos = _rocking_qpos(t)
    seg = gc.anatomical_frames(
        m, qpos, ("pelvis", "torso", "humerus_r", "ulna_r", "humerus_l", "ulna_l")
    )
    curves = gc.model_motion(seg, t, np.array([[0.0, 1.0], [1.0, 2.0]]))
    rng = gc.curve_ranges(curves)
    assert rng["pelvis_obliquity"] == pytest.approx(8.0, abs=0.05)
    assert rng["thorax_obliquity"] == pytest.approx(8.0, abs=0.05)
    assert rng["pelvis_tilt"] < 1e-6 and rng["arm_swing_R"] < 1e-6


def test_score_shape_self_and_ceiling() -> None:
    x = np.linspace(0, 1, 101)
    rng = np.random.default_rng(0)
    subj = np.stack([np.exp(-((x - 0.1 - 0.01 * rng.standard_normal()) ** 2) / 0.003)
                     + 0.05 * rng.random(101) for _ in range(12)])  # fmt: skip
    s = gc.score_shape(subj.mean(0), subj, 1.05)
    assert s["r"] > 0.99 and s["n_subjects"] == 12
    late = gc.score_shape(np.roll(subj.mean(0), 20), subj, 1.05)
    assert late["lag_ms"] == pytest.approx(20 * 10.5, abs=11)
    assert s["ceiling"]["r"]["median"] > 0.9
    v = gc.score_value(3.0, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert v["z"] == pytest.approx(0.0) and v["within_2sd"]


VC_MAT = "gait/vancriekinge2023/archives/24192510_MAT_normalizedData_AbleBodiedAdults_v06-03-23.mat"


@pytest.mark.biomech_refs(VC_MAT)
def test_vancriekinge_reader_reproduces_the_published_cohort() -> None:
    """Table 1 of Van Criekinge 2023 (138 adults, 65 men, 21-86 y, 74 +/- 15 kg,
    1684 +/- 103 mm) and Table 2 of Van Criekinge 2024 (GeroScience 46:2545; 45 adults
    aged 21-39 at 1.25 +/- 0.17 m/s): pelvis range 2.76 / 10.19 / 9.92 deg and thorax
    range 3.00 / 4.44 / 6.90 deg (sagittal / frontal / transverse), the range of the
    subject-mean stride."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import vancriekinge2023 as vc  # noqa: PLC0415

    mat = vc.open_mat(vc.dataset_root(biomech_refs_root()))
    subs = vc.subjects(mat)
    assert len(subs) == 138 and sum(s.male for s in subs) == 65
    assert min(s.age for s in subs) == 21 and max(s.age for s in subs) == 86
    assert np.mean([s.mass_kg for s in subs]) == pytest.approx(74, abs=0.5)
    assert np.mean([s.height_m for s in subs]) == pytest.approx(1.684, abs=0.0005)
    young = [s for s in subs if 21 <= s.age <= 39]
    assert len(young) == 45
    speed, rom = [], []
    for s in young:
        speed.append(
            np.nanmean(
                np.concatenate([vc.strides(mat, s.index, x).speed_m_s for x in "LR"])
            )
        )
        rom.append([np.ptp(np.nanmean(vc.curves(mat, s.index, "R", "R", v, d), 0))
                    for v in ("PelvisAngles", "ThoraxAngles") for d in "xyz"])  # fmt: skip
    assert np.mean(speed) == pytest.approx(1.25, abs=0.01)
    assert np.std(speed, ddof=1) == pytest.approx(0.17, abs=0.01)
    np.testing.assert_allclose(
        np.nanmean(rom, 0), [2.76, 10.19, 9.92, 3.00, 4.44, 6.90], atol=0.15
    )


@pytest.mark.biomech_refs(
    "gait/schreiber2019/raw", "gait/schreiber2019/participants.csv"
)
def test_schreiber_reader_matches_the_published_participants() -> None:
    """Schreiber & Moissenet 2019: 50 adults, 24 women, 37.0 +/- 13.6 y, 1.74 +/- 0.09 m,
    71.0 +/- 12.3 kg; every subject folder has trials with the 8 right-leg EMG channels;
    the spontaneous speed (C4) lies in the asymptomatic range the authors cite (ref. 7,
    1.04-1.60 m/s)."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import schreiber2019 as sch  # noqa: PLC0415

    root = sch.dataset_root(biomech_refs_root())
    table = sch.read_participants(root)
    assert len(table) == 50 and sum(not p.male for p in table.values()) == 24
    for attr, (mean, sd) in {
        "age": (37.0, 13.6),
        "height_m": (1.74, 0.09),
        "mass_kg": (71.0, 12.3),
    }.items():
        v = [getattr(p, attr) for p in table.values()]
        assert np.mean(v) == pytest.approx(mean, abs=0.05 * sd)
        assert np.std(v, ddof=1) == pytest.approx(sd, abs=0.05 * sd)
    first = {}
    for tr in sch.trials(root, condition=4):
        first.setdefault(tr.subject, tr)
    assert set(first) == set(table)
    speeds = []
    for tr in first.values():
        d = sch.read_trial(tr.path)
        assert set(d.emg) == set(sch.EMG.values())
        cyc = sch.right_cycle(d)
        if cyc:
            speeds.append(sch.cycle_speed(d, cyc[0], cyc[1]))
    assert 1.04 <= np.median(speeds) <= 1.60
