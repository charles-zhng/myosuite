# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Quality of the Camargo 2021 reference trials: centre of pressure against the posed foot.

AB06's treadmill centre of pressure lies ahead of the toe-tip marker of its IK-posed model
for most of stance (from about 35 % of stance, on every speed and both belts) while AB07's
stays on the foot. The trial's published inverse dynamics are reproduced from these forces
and this CoP, so its ankle moments and push-off power inherit the error.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from myosuite.integrations import camargo2021

pytestmark = pytest.mark.tier2

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _scorer() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "score_joint_kinetics", SCRIPTS / "score_joint_kinetics.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _axis(name: str, coord: str, axis: str) -> str:
    return (
        f"<TransformAxis name='{name}'><coordinates>{coord}</coordinates><axis>{axis}</axis>"
        "<LinearFunction name='function'><coefficients>1 0</coefficients></LinearFunction></TransformAxis>"
    )


def _model() -> str:
    """Ground -> calcn_r through yaw and three translations; heel at the origin, toe 0.2 m ahead."""
    axes = (_axis("rotation1", "pelvis_rotation", "0 1 0") + _axis("translation1", "pelvis_tx", "1 0 0")
            + _axis("translation2", "pelvis_ty", "0 1 0") + _axis("translation3", "pelvis_tz", "0 0 1"))  # fmt: skip
    frame = "<translation>0 0 0</translation><orientation>0 0 0</orientation>"
    markers = "".join(
        f"<Marker name='R_{n}'><socket_parent_frame>/bodyset/calcn_r</socket_parent_frame>"
        f"<location>{x} 0 0</location></Marker>"
        for n, x in (("Heel", 0.0), ("Toe_Tip", 0.2))
    )
    return (
        "<OpenSimDocument Version='40000'><Model name='m'><JointSet><objects>"
        "<CustomJoint name='ground_calcn'><socket_parent_frame>ground_offset</socket_parent_frame>"
        "<socket_child_frame>calcn_offset</socket_child_frame><frames>"
        f"<PhysicalOffsetFrame name='ground_offset'><socket_parent>/ground</socket_parent>{frame}</PhysicalOffsetFrame>"
        f"<PhysicalOffsetFrame name='calcn_offset'><socket_parent>/bodyset/calcn_r</socket_parent>{frame}</PhysicalOffsetFrame>"
        f"</frames><SpatialTransform>{axes}</SpatialTransform></CustomJoint>"
        f"</objects></JointSet><MarkerSet><objects>{markers}</objects></MarkerSet></Model></OpenSimDocument>"
    )


def _write(path: Path, cols: dict[str, np.ndarray]) -> None:
    rows = np.stack(list(cols.values()), 1)
    lines = [",".join(cols)] + [",".join(f"{v:.6f}" for v in r) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def _trial(tmp: Path, along_m: np.ndarray) -> tuple[Path, Path]:
    """A 1 s right-belt stance on a 1.25 m/s belt; the foot points along -z as in the lab.

    *along_m*: CoP distance ahead of the heel marker, one value per 1 kHz sample.
    """
    root = tmp / "camargo2021"
    (root / "S1" / "osimxml").mkdir(parents=True)
    (root / "S1" / "osimxml" / "S1.osim").write_text(_model())
    (root / "SubjectInfo.csv").write_text(
        "Subject,Age,Gender,Height,Weight\nS1,20,M,1.8,70\n"
    )
    trial = root / "S1" / "treadmill" / "t"
    trial.mkdir(parents=True)
    tk = np.arange(201) * 0.005
    tz = lambda t: 0.3 + 1.25 * t  # noqa: E731
    _write(trial / "ik_data.csv", {"Header": tk, "pelvis_rotation": np.full_like(tk, 90.0),
                                   "pelvis_tx": np.zeros_like(tk), "pelvis_ty": np.zeros_like(tk),
                                   "pelvis_tz": tz(tk)})  # fmt: skip
    tf = np.arange(1001) * 0.001
    zero = np.zeros_like(tf)
    _write(trial / "fp_data.csv", {"Header": tf, "Treadmill_R_vx": zero, "Treadmill_R_vy": np.full_like(tf, 700.0),
                                   "Treadmill_R_vz": zero, "Treadmill_R_px": zero, "Treadmill_R_py": zero,
                                   "Treadmill_R_pz": tz(tf) - along_m})  # fmt: skip
    return root, trial


def test_posed_markers_follow_the_model(tmp_path: Path) -> None:
    root, trial = _trial(tmp_path, np.full(1001, 0.1))
    ik = camargo2021.read_table(trial / "ik_data.csv")
    pos = camargo2021.posed_markers(root / "S1" / "osimxml" / "S1.osim", camargo2021.ik_coordinates(ik),
                                    ("R_Heel", "R_Toe_Tip"))  # fmt: skip
    np.testing.assert_allclose(
        pos["R_Toe_Tip"] - pos["R_Heel"],
        np.tile([0.0, 0.0, -0.2], (201, 1)),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        pos["R_Heel"][:, 2], 0.3 + 1.25 * ik["Header"], atol=1e-12
    )


@pytest.mark.parametrize(
    "along,outside,ahead,behind",
    [
        (0.1, 0.0, 0.0, 0.0),
        (0.21, 0.0, 0.0, 0.0),
        (0.25, 1.0, 1.0, 0.0),
        (-0.05, 1.0, 0.0, 1.0),
    ],
    ids=["mid-foot", "within-tolerance", "ahead-of-toe", "behind-heel"],
)
def test_cop_outside_foot_constant(
    tmp_path: Path, along: float, outside: float, ahead: float, behind: float
) -> None:
    root, trial = _trial(tmp_path, np.full(1001, along))
    c = camargo2021.cop_outside_foot(trial, root, "S1")
    assert c["foot_length_m"] == pytest.approx(0.2)
    assert (
        c["fraction_outside"],
        c["fraction_ahead"],
        c["fraction_behind"],
    ) == pytest.approx((outside, ahead, behind))
    assert c["n_loaded"] == 1001


def test_cop_outside_foot_counts_the_part_of_stance(tmp_path: Path) -> None:
    along = np.where(np.arange(1001) < 700, 0.1, 0.26)
    root, trial = _trial(tmp_path, along)
    c = camargo2021.cop_outside_foot(trial, root, "S1")
    assert c["fraction_ahead"] == pytest.approx(301 / 1001)
    assert c["ahead_p95_m"] == pytest.approx(0.06, abs=1e-6)


def _talus_model() -> str:
    """:func:`_model` with left-foot markers on the same foot and a talus 5 cm ahead of and 8 cm above the heel."""
    frame = "<orientation>0 0 0</orientation>"
    talus = (
        "<CustomJoint name='calcn_talus'><socket_parent_frame>calcn_off</socket_parent_frame>"
        "<socket_child_frame>talus_off</socket_child_frame><frames>"
        f"<PhysicalOffsetFrame name='calcn_off'><socket_parent>/bodyset/calcn_r</socket_parent>"
        f"<translation>0.05 0.08 0</translation>{frame}</PhysicalOffsetFrame>"
        f"<PhysicalOffsetFrame name='talus_off'><socket_parent>/bodyset/talus_r</socket_parent>"
        f"<translation>0 0 0</translation>{frame}</PhysicalOffsetFrame>"
        "</frames><SpatialTransform></SpatialTransform></CustomJoint>"
    )
    left = "".join(
        f"<Marker name='L_{n}'><socket_parent_frame>/bodyset/calcn_r</socket_parent_frame>"
        f"<location>{x} 0 0</location></Marker>"
        for n, x in (("Heel", 0.0), ("Toe_Tip", 0.2))
    )
    return (
        _model()
        .replace("</objects></JointSet>", talus + "</objects></JointSet>")
        .replace("</objects></MarkerSet>", left + "</objects></MarkerSet>")
    )


def test_plate_stance_measures_the_cop_from_the_posed_ankle(tmp_path: Path) -> None:
    along = 0.15
    root, trial = _trial(tmp_path, np.full(1001, along))
    (root / "S1" / "osimxml" / "S1.osim").write_text(_talus_model())
    fp = camargo2021.read_table(trial / "fp_data.csv")
    tf = fp["Header"]
    fp["Treadmill_R_vy"] = np.where((tf >= 0.2) & (tf <= 0.8), 700.0, 0.0)
    fp["Treadmill_L_vy"] = np.where(tf >= 0.7, 700.0, 0.0)
    _write(trial / "fp_data.csv", fp)
    _write(trial / "id_data.csv", {"Header": tf, "ankle_angle_r_moment": np.full_like(tf, -35.0)})
    ps = camargo2021.plate_stance(trial, root, "S1", "r")
    np.testing.assert_allclose(ps.stances, [[0.2, 0.8]], atol=0.02)
    on = (tf > 0.21) & (tf < 0.79)
    np.testing.assert_allclose(ps.cop_ahead_m[on], along - 0.05, atol=1e-6)
    assert np.isnan(ps.cop_ahead_m[tf < 0.19]).all()
    assert ps.single_support[(tf > 0.3) & (tf < 0.6)].all()
    assert not ps.single_support[(tf > 0.75) & (tf < 0.79)].any()
    np.testing.assert_allclose(ps.ankle_moment_nm_kg, -0.5)


def test_reference_warnings_flag_only_bad_trials() -> None:
    sjk = _scorer()
    good = {
        "fraction_outside": 0.0,
        "fraction_ahead": 0.0,
        "fraction_behind": 0.0,
        "ahead_p95_m": -0.01,
        "tolerance_m": 0.02,
    }
    bad = dict(good, fraction_outside=0.6, fraction_ahead=0.6, ahead_p95_m=0.06)
    w = sjk.reference_warnings({"camargo_A_1.25": {"cop_check": good}, "camargo_B_1.25": {"cop_check": bad},
                                "scherpereel_1.2": {}})  # fmt: skip
    assert len(w) == 1 and w[0].startswith("camargo_B_1.25") and "60%" in w[0]


def test_population_pushoff_targets_average_subjects() -> None:
    sjk = _scorer()
    pct = np.linspace(0.0, 100.0, 101)
    bump = lambda c, w: np.exp(-0.5 * ((pct - c) / w) ** 2)  # noqa: E731
    pf = {"A": [1.4, 1.6], "B": [2.0, 2.0, 2.0]}
    a2 = {"A": [3.0, 3.0], "B": [4.0, 5.0, 6.0]}
    subj = np.array([s for s in pf for _ in pf[s]])
    moment = np.array([-p * bump(45, 6) for s in pf for p in pf[s]])
    power = np.array([p * bump(55, 4) for s in a2 for p in a2[s]])
    kc = SimpleNamespace(source="syn", subject=subj, coordinates=("ankle_angle",),
                         channel=lambda kind, c: moment if kind == "moment" else power)  # fmt: skip
    out = sjk.population_pushoff_targets(
        {"pop": {"kc": kc, "unit": "subject"}, "own": {"kc": kc, "unit": "stride"}}
    )
    assert list(out) == ["pop"] and out["pop"]["n_subjects"] == 2
    t = out["pop"]["pf_peak_per_stride_nm_kg"]
    assert (t["mean"], t["min"], t["max"]) == pytest.approx(
        (-1.75, -2.0, -1.5), abs=1e-6
    )
    t = out["pop"]["a2_per_stride_w_kg"]
    assert (t["mean"], t["min"], t["max"]) == pytest.approx((4.0, 3.0, 5.0), abs=1e-6)


def test_window_mean_uses_late_swing_only() -> None:
    sjk = _scorer()
    pct = np.linspace(0.0, 100.0, 101)
    c = np.where((pct >= 87) & (pct <= 98), 2.0, 0.0)
    c[99:] = 50.0
    assert sjk.window_mean(c) == pytest.approx(2.0)


def test_population_late_swing_signs_and_subjects() -> None:
    sjk = _scorer()
    pct = np.linspace(0.0, 100.0, 101)
    late = ((pct >= 87) & (pct <= 98)).astype(float)
    hip_ext = {"A": [0.2, 0.4], "B": [0.5]}
    subj = np.array([s for s in hip_ext for _ in hip_ext[s]])
    hip = np.array([-v * late for s in hip_ext for v in hip_ext[s]])
    knee = np.array([0.25 * late for s in hip_ext for _ in hip_ext[s]])
    chans = {"hip_flexion": hip, "knee_angle": knee}
    kc = SimpleNamespace(source="syn", subject=subj, coordinates=tuple(chans),
                         channel=lambda kind, c: chans[c])  # fmt: skip
    out = sjk.population_late_swing(
        {"pop": {"kc": kc, "unit": "subject"}, "own": {"kc": kc, "unit": "stride"}}
    )
    assert list(out) == ["pop"] and out["pop"]["n_subjects"] == 2
    h = out["pop"]["hip_extension_nm_kg"]
    assert (h["mean"], h["min"], h["max"]) == pytest.approx((0.4, 0.3, 0.5))
    assert out["pop"]["knee_flexion_nm_kg"]["mean"] == pytest.approx(0.25)


def test_cop_check_failed_threshold() -> None:
    sjk = _scorer()
    assert not sjk.cop_check_failed({})
    assert not sjk.cop_check_failed(
        {"cop_check": {"fraction_outside": sjk.COP_OUTSIDE_WARN}}
    )
    assert sjk.cop_check_failed({"cop_check": {"fraction_outside": 0.6}})


TRIALS = (
    "treadmill_07_01_speed120",
    "treadmill_08_01_speed125",
    "treadmill_01_01_speed130",
)


@pytest.mark.biomech_refs(
    *(
        f"gait/camargo2021/{s}/treadmill/{t}/fp_data.csv"
        for s in ("AB06", "AB07")
        for t in TRIALS
    )
)
@pytest.mark.parametrize("trial", TRIALS)
def test_ab06_treadmill_cop_artefact(trial: str) -> None:
    """Data-quality check: AB06's belt CoP is ahead of the foot for over 40 % of loaded stance
    on both belts at every installed speed (measured 58-64 %); AB07's, processed the same
    way, stays below the scorer's warning level (measured 2-8 %, the end of push-off)."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    root = camargo2021.dataset_root(biomech_refs_root())
    for side in "rl":
        ab06 = camargo2021.cop_outside_foot(
            root / "AB06" / "treadmill" / trial, root, "AB06", side
        )
        ab07 = camargo2021.cop_outside_foot(
            root / "AB07" / "treadmill" / trial, root, "AB07", side
        )
        print(
            trial,
            side,
            "AB06",
            round(ab06["fraction_outside"], 3),
            "AB07",
            round(ab07["fraction_outside"], 3),
        )
        assert ab06["fraction_ahead"] > 0.4 and ab06["ahead_p95_m"] > 0.04
        assert ab07["fraction_outside"] < _scorer().COP_OUTSIDE_WARN


def test_clip_plate_check_skips_clips_of_other_datasets(tmp_path: Path) -> None:
    import json  # noqa: PLC0415

    from myosuite.biomechanics.retarget import REFIT_META_KEY  # noqa: PLC0415

    clip = tmp_path / "c.npz"
    np.savez(clip, **{REFIT_META_KEY: json.dumps({"dataset": "kit2016"})})
    assert _scorer().clip_plate_check(None, str(clip), tmp_path) is None


def test_markdown_marks_groups_whose_clip_fails_the_plate_check() -> None:
    sjk = _scorer()
    ref = {"source": "s", "n_subjects": 9, "n_cycles": 9, "speed_m_s": 1.25, "stride_s": 1.1, "peaks": {}}
    run = {"camargo_trial": "camargo_AB07_1.25", "headline": {}, "vs": {}, "muscle": {}}
    rep = {
        "groups": {g: {"speed_m_s": {"mean": 1.2, "sd": 0.0, "n": 1}} for g in ("a", "b")},
        "references": {"vanderzee_1.25": ref},
        "runs": {"x": run | {"group": "a", "camargo_clip_consistent": False},
                 "y": run | {"group": "b", "camargo_clip_consistent": True}},
        "inconsistent_clip_groups": ["a"],
    }  # fmt: skip
    md = sjk.markdown(rep)
    assert f"| a{sjk.CLIP_FLAG} | 1 |" in md
    assert "| b | 1 |" in md
    assert md.count("reference clip inconsistent with its plates") == 1


def test_clip_plate_check_skips_clips_of_other_datasets(tmp_path: Path) -> None:
    import json  # noqa: PLC0415

    from myosuite.biomechanics.retarget import REFIT_META_KEY  # noqa: PLC0415

    clip = tmp_path / "c.npz"
    np.savez(clip, **{REFIT_META_KEY: json.dumps({"dataset": "kit2016"})})
    assert _scorer().clip_plate_check(None, str(clip), tmp_path) is None


def test_markdown_marks_groups_whose_clip_fails_the_plate_check() -> None:
    sjk = _scorer()
    ref = {"source": "s", "n_subjects": 9, "n_cycles": 9, "speed_m_s": 1.25, "stride_s": 1.1, "peaks": {}}
    run = {"camargo_trial": "camargo_AB07_1.25", "headline": {}, "vs": {}, "muscle": {}}
    rep = {
        "groups": {g: {"speed_m_s": {"mean": 1.2, "sd": 0.0, "n": 1}} for g in ("a", "b")},
        "references": {"vanderzee_1.25": ref},
        "runs": {"x": run | {"group": "a", "camargo_clip_consistent": False},
                 "y": run | {"group": "b", "camargo_clip_consistent": True}},
        "inconsistent_clip_groups": ["a"],
    }  # fmt: skip
    md = sjk.markdown(rep)
    assert f"| a{sjk.CLIP_FLAG} | 1 |" in md
    assert "| b | 1 |" in md
    assert md.count("reference clip inconsistent with its plates") == 1
