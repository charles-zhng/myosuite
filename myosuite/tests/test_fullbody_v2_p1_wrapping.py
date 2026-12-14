"""P1.4 wrapping pass: knee kinematics, muscle paths vs OpenSim and MuJoCo 3, continuity, symmetry.

Thresholds are the measured values (see the P1.4 report) rounded up, not targets.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import fullbody_parity as fp
from myosuite.biomechanics.parity_contracts import OpenSimRefBundle
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import wrapping
from myosuite.core.fullbody_v2.reference_data import (
    TABLES_DIR,
    biomech_refs_root,
    data_file,
)
from myosuite.core.fullbody_v2.symmetry import check_symmetry

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")

pytestmark = pytest.mark.tier2

DATA = Path(wrapping.__file__).parent / "data"
REFS = biomech_refs_root() / "opensim_models"
RAJAGOPAL = REFS / "derived" / "rajagopal2016"
OSIM = REFS / "rajagopal2016" / "Rajagopal2016.osim"
needs_opensim = pytest.mark.biomech_refs(
    "opensim_models/derived/rajagopal2016/moment_arms.csv"
)
needs_os_sweeps = pytest.mark.biomech_refs(
    f"{TABLES_DIR}/wrapping_rajagopal_refs.json",
    f"{TABLES_DIR}/wrapping_rajagopal_knee_pose.json",
)
"""OpenSim 4.5.2 sweeps of Rajagopal 2016, extracted for these tests."""


def needs_derived(model_id: str) -> pytest.MarkDecorator:
    """Needs the staged OpenSim tables of *model_id*."""
    return pytest.mark.biomech_refs(
        f"opensim_models/derived/{model_id}/coordinate_map_myo_sim.json"
    )


ON = FullbodyV2SpecConfig.rigid(
    enable_v4_wraps=True,
    enable_ligaments=True,
    enable_fingers=False,
    fix_couplings=True,
    enable_scapula_glide=False,
    enable_flexible_spine=False,
    enable_neck=False,
)
"""Pinned so the geometry the checks rely on does not follow other passes' defaults."""
OFF = dataclasses.replace(ON, enable_v4_wraps=False, enable_muscle_params=False)
"""myo_sim's paths; the muscle_params pass needs the wrapped paths, so it is off too."""
QUADS = ("recfem", "vasint", "vaslat", "vasmed")
HIP_MUSCLES = ("glmax1", "glmax2", "glmax3", "psoas", "iliacus")


def _compile(spec: mujoco.MjSpec) -> mujoco.MjModel:
    return spec.compile()


@pytest.fixture(scope="module")
def off() -> mujoco.MjModel:
    return _compile(build_fullbody_v2_spec(OFF))


@pytest.fixture(scope="module")
def on() -> mujoco.MjModel:
    return _compile(build_fullbody_v2_spec(ON))


@pytest.fixture(scope="module")
def on_fingers() -> mujoco.MjModel:
    return _compile(
        build_fullbody_v2_spec(dataclasses.replace(ON, enable_fingers=True))
    )


@pytest.fixture(scope="module")
def off_fingers() -> mujoco.MjModel:
    return _compile(
        build_fullbody_v2_spec(dataclasses.replace(OFF, enable_fingers=True))
    )


def _parity(model: mujoco.MjModel) -> dict[tuple[str, str], dict]:
    result = fp.opensim_parity(model, OpenSimRefBundle(RAJAGOPAL))
    return {(r["muscle"], r["coordinate"]): r for r in result.details["muscles"]}


@pytest.fixture(scope="module")
def parity_on(on) -> dict:
    return _parity(on)


@pytest.fixture(scope="module")
def parity_off(off) -> dict:
    return _parity(off)


def _rows(parity: dict, muscle: str, coordinate: str) -> list[dict]:
    return [
        r
        for (m, c), r in parity.items()
        if m.startswith(f"{muscle}_") and c.startswith(coordinate)
    ]


# --- knee kinematics -------------------------------------------------------------------


@pytest.mark.biomech_refs("opensim_models/rajagopal2016/Rajagopal2016.osim")
def test_knee_centre_is_rajagopals_tibia_offset() -> None:
    root = ET.parse(OSIM).getroot()
    for side in ("r", "l"):
        joint = root.find(f".//CustomJoint[@name='walker_knee_{side}']")
        frame = joint.find(f".//PhysicalOffsetFrame[@name='tibia_{side}_offset']")
        xyz = [float(v) for v in frame.find("translation").text.split()]
        want = (
            wrapping.KNEE_CENTER_R
            if side == "r"
            else wrapping.mirror(wrapping.KNEE_CENTER_R)
        )
        np.testing.assert_allclose(xyz, want, atol=1e-9)


def _femur_relative(model: mujoco.MjModel, body: str, side: str = "r") -> list:
    probe = fp.KinematicProbe(model)
    q0 = probe.default_qpos()
    ref = json.loads(data_file("wrapping_rajagopal_knee_pose.json").read_text())
    f, b = model.body(f"femur_{side}").id, model.body(f"{body}_{side}").id
    out = []
    for i, angle in enumerate(ref["knee_angle_rad"]):
        q = q0.copy()
        q[model.jnt_qposadr[model.joint(f"knee_angle_{side}").id]] = angle
        probe.set(q)
        d = probe.data
        Rf = d.xmat[f].reshape(3, 3)
        R = Rf.T @ d.xmat[b].reshape(3, 3)
        p = Rf.T @ (d.xpos[b] - d.xpos[f])
        Ro, po = np.array(ref[f"{body}_r"][i]["R"]), np.array(ref[f"{body}_r"][i]["p"])
        rot = np.degrees(np.arccos(np.clip((np.trace(Ro.T @ R) - 1) / 2, -1, 1)))
        out.append((np.linalg.norm(p - po), rot))
    return out


@needs_os_sweeps
def test_tibia_follows_opensim_and_did_not_before(on, off) -> None:
    after = np.array(_femur_relative(on, "tibia"))
    before = np.array(_femur_relative(off, "tibia"))
    # Residual: the quartic fit of the tibia rotations (8.8e-6 rad).
    assert after[:, 0].max() < 1e-6 and after[:, 1].max() < 1e-3
    # The defect: rotation about the tibia origin, 8.8 mm from OpenSim's centre.
    assert before[:, 1].max() < 1e-3
    assert 0.0150 < before[:, 0].max() < 0.0160


@needs_os_sweeps
def test_patella_stays_within_myo_sims_fit_of_opensim(on, off) -> None:
    after = np.array(_femur_relative(on, "patella"))
    before = np.array(_femur_relative(off, "patella"))
    assert after[:, 0].max() < 0.5e-3 and after[:, 1].max() < 0.95
    assert before[:, 0].max() < 0.2e-3 and before[:, 1].max() < 0.9


# --- moment arms and lengths vs OpenSim (Rajagopal 2016) ----------------------------------


@needs_opensim
def test_knee_muscles_match_opensim(parity_on, parity_off) -> None:
    others = [
        r
        for (m, c), r in parity_on.items()
        if c.startswith("knee_angle") and not m.startswith(QUADS + ("gas",))
    ]
    assert len(others) == 14
    assert max(r["max_abs_err_m"] for r in others) < 0.15e-3
    assert max(r["max_abs_len_err_m"] for r in others) < 0.1e-3
    before = [parity_off[(r["muscle"], r["coordinate"])] for r in others]
    assert min(r["median_abs_err_m"] for r in before) > 3e-3


@needs_opensim
def test_quadriceps_within_the_quartic_patella_limit(parity_on, parity_off) -> None:
    for q in QUADS:
        for after in _rows(parity_on, q, "knee_angle"):
            before = parity_off[(after["muscle"], after["coordinate"])]
            assert after["median_abs_err_m"] < 0.65e-3
            assert after["max_abs_err_m"] < 4.8e-3
            assert after["max_abs_len_err_m"] < 0.35e-3
            assert after["r2"] > 0.98
            assert before["median_abs_err_m"] > 3e-3


@needs_opensim
def test_gastrocnemius_error_is_confined_to_the_condyle_wrap(on) -> None:
    """Rajagopal wraps the gastrocnemii over two cylinders between the same two
    points (``Gastroc_at_condyles`` active below ~25 deg knee flexion); MuJoCo
    needs a site between geoms, so only the shank wrap is modelled. Below 25 deg
    the reference itself is not a path length (see
    :func:`test_opensim_two_wrap_gastrocnemius_length_is_not_a_path_length`)."""
    probe = fp.KinematicProbe(on)
    q0 = probe.default_qpos()
    for muscle in ("gasmed_r", "gaslat_r"):
        a = on.actuator(muscle).id
        for r in csv.DictReader((RAJAGOPAL / "moment_arms.csv").open()):
            if (
                r["pose_id"] != "default"
                or r["muscle"] != muscle
                or r["coordinate"] != "knee_angle_r"
            ):
                continue
            angle = float(r["angle_rad"])
            if angle < np.radians(30):
                continue
            q = q0.copy()
            j = on.joint("knee_angle_r").id
            q[on.jnt_qposadr[j]] = angle
            probe.set(q)
            ma = -(probe.moment()[a] @ probe.direction(j))
            assert abs(ma - float(r["moment_arm_fd_m"])) < 0.05e-3


@pytest.fixture(scope="module")
def os_sweeps() -> dict:
    """OpenSim 4.5.2 sweeps of Rajagopal 2016 (see the file's ``script`` and ``note``)."""
    return json.loads(data_file("wrapping_rajagopal_refs.json").read_text())


def _lengths(
    model: mujoco.MjModel, poses: list[dict[str, float]], tendons: list[str]
) -> np.ndarray:
    """Tendon lengths at the default pose with the named joints set (couplings projected)."""
    probe = fp.KinematicProbe(model)
    q0 = probe.default_qpos()
    out = []
    for pose in poses:
        q = q0.copy()
        for joint, value in pose.items():
            q[model.jnt_qposadr[model.joint(joint).id]] = value
        probe.set(q)
        out.append([probe.data.ten_length[model.tendon(t).id] for t in tendons])
    return np.array(out)


@needs_os_sweeps
def test_gastrocnemius_is_opensims_single_wrap_path(on, os_sweeps) -> None:
    """With ``Gastroc_at_condyles`` deactivated, OpenSim's gastrocnemius lengths are
    MuJoCo's over the whole knee range (ankle 0)."""
    ref = os_sweeps["gastrocnemius_ankle0"]
    poses = [{"knee_angle_r": k} for k in ref["knee_angle_rad"]]
    mj = _lengths(on, poses, ["gasmed_r_tendon", "gaslat_r_tendon"])
    for i, m in enumerate(("gasmed_r", "gaslat_r")):
        off = np.array(ref[m]["length_condyles_off_m"])
        assert np.abs(mj[:, i] - off).max() < 1e-6


@needs_os_sweeps
def test_opensim_two_wrap_gastrocnemius_length_is_not_a_path_length(
    os_sweeps,
) -> None:
    """Near extension OpenSim's reported length (and so ``moment_arm_fd_m``) is not
    the length of any path around the shank cylinder.

    Every path that clears the shank cylinder is at least as long as the shortest
    one, OpenSim's own condyles-off length; the reported two-wrap length is up to
    4.8 mm (gasmed) shorter. At full extension OpenSim sums the shank
    ``PathWrapPoint`` length (34.9 mm), which is shorter than the chord between
    that wrap's own tangent points (40.1 mm).
    """
    ref = os_sweeps["gastrocnemius_ankle0"]
    knee = np.degrees(ref["knee_angle_rad"])
    for m, deficit in (("gasmed_r", 4.8e-3), ("gaslat_r", 2.3e-3)):
        on = np.array(ref[m]["length_m"])
        off = np.array(ref[m]["length_condyles_off_m"])
        assert (off - on).max() > deficit
        assert np.all(off[knee >= 26] - on[knee >= 26] < 1e-9)
        dec = ref[m]["knee0_decomposition"]
        shank_arc, shank_chord = dec["wrap_lengths_m"][-1], dec["wrap_chords_m"][-1]
        assert shank_arc < shank_chord
        assert dec["straight_m"] + sum(dec["wrap_lengths_m"]) == pytest.approx(
            on[0], abs=1e-9
        )


@needs_os_sweeps
def test_opensim_gluteus_cylinder_jumps_inside_the_joint_range(os_sweeps) -> None:
    """OpenSim's own glmax1 path jumps by 3.8 mm at hip flexion 30 deg, rotation
    -30.5 deg (in range): femoral point P3 enters ``Gmax1_at_pelvis`` and OpenSim
    drops the wrap. :func:`wrapping.apply_opensim_hip_wraps` reproduces the jump;
    the default path is continuous there."""
    ref = os_sweeps["glmax_hip_rotation"]
    poses = [
        {"hip_flexion_r": np.radians(30), "hip_adduction_r": 0.0, "hip_rotation_r": r}
        for r in ref["hip_rotation_rad"]
    ]
    opensim = np.array(ref["glmax1_r"]["hip_flexion_30deg_length_m"])
    hip = wrapping.apply_opensim_hip_wraps(build_fullbody_v2_spec(ON)).compile()
    ported = _lengths(hip, poses, ["glmax1_r_tendon"])[:, 0]
    default = _lengths(build_fullbody_v2_spec(ON).compile(), poses, ["glmax1_r_tendon"])
    assert np.abs(np.diff(opensim)).max() > 3.5e-3
    assert np.abs(ported - opensim).max() < 1e-4
    assert np.abs(np.diff(default[:, 0])).max() < 0.2e-3


@needs_opensim
def test_hip_and_distal_muscles_match_opensim(parity_on) -> None:
    rest = [
        r
        for (m, c), r in parity_on.items()
        if not m.startswith(QUADS + ("gas",) + HIP_MUSCLES[:2] + ("iliacus", "psoas"))
    ]
    assert max(r["max_abs_err_m"] for r in rest) < 0.55e-3
    assert max(r["max_abs_len_err_m"] for r in rest) < 0.4e-3


def _psoas_errors(parity: dict) -> tuple[float, float]:
    flex = _rows(parity, "psoas", "hip_flexion")
    return max(r["max_abs_err_m"] for r in flex), min(r["r2"] for r in flex)


@needs_opensim
def test_psoas_brim_wrap_restored(parity_on, parity_off) -> None:
    err, r2 = _psoas_errors(parity_on)
    assert err < 1.4e-3 and r2 > 0.99
    err_off, r2_off = _psoas_errors(parity_off)
    assert err_off > 15e-3 and r2_off < 0.1
    for r in _rows(parity_on, "psoas", "hip_"):
        assert r["max_abs_err_m"] < 7e-3


@needs_opensim
def test_mutation_disabling_the_psoas_wrap_fails_the_check(on) -> None:
    spec = build_fullbody_v2_spec(ON)
    paths = {}
    for side in ("r", "l"):
        name = f"psoas_{side}_tendon"
        paths[name] = [
            w
            for w in wrapping.tendon_path(spec.tendon(name))
            if w[1] != f"PS_at_brim_wrap_{side}"
        ]
    mutated = wrapping.rewrite_tendon_paths(spec, paths).compile()
    err, r2 = _psoas_errors(_parity(mutated))
    assert not (err < 1.4e-3 and r2 > 0.99)


@needs_opensim
def test_opensim_hip_wraps_are_accurate_but_opt_in(on) -> None:
    spec = wrapping.apply_opensim_hip_wraps(build_fullbody_v2_spec(ON))
    parity = _parity(spec.compile())
    hip = [
        r
        for (m, c), r in parity.items()
        if c.startswith("hip_") and m.startswith(HIP_MUSCLES)
    ]
    assert all(
        r["max_abs_err_m"] < 1.2e-3 for r in hip if not r["muscle"].startswith("glmax1")
    )
    g1 = _rows(parity, "glmax1", "hip_")
    assert max(r["max_abs_err_m"] for r in g1) < 5e-3
    assert min(r["r2"] for r in g1) > 0.99


# --- arm and torso against MoBL-ARMS / Christophy 2012 -----------------------------------------


def _recipe_errors(
    model: mujoco.MjModel, model_id: str, muscle: str, coordinate: str
) -> list[tuple[float, float, float]]:
    """(angle, MA error, length error) at the default pose, joints set by the staged recipe."""
    root = REFS / "derived" / model_id
    recipe = json.loads((root / "coordinate_map_myo_sim.json").read_text())[
        "pose_recipe"
    ]
    pose = json.loads((root / "poses.json").read_text())["default"]
    data = mujoco.MjData(model)
    jac = np.zeros((model.ntendon, model.nv))
    t = model.actuator_trnid[model.actuator(muscle).id, 0]
    out = []
    for r in csv.DictReader((root / "moment_arms.csv").open()):
        if (r["pose_id"], r["muscle"], r["coordinate"]) != (
            "default",
            muscle,
            coordinate,
        ):
            continue
        q = model.qpos0.copy()
        for c in recipe:
            for j in recipe[c]["myo_sim_joints"]:
                q[model.jnt_qposadr[model.joint(j).id]] = 0.0
        for c, v in {**pose, coordinate: float(r["angle_rad"])}.items():
            for j, k in recipe.get(c, {}).get("myo_sim_joints", {}).items():
                q[model.jnt_qposadr[model.joint(j).id]] += k * v
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_tendon(model, data)
        mujoco.mju_sparse2dense(
            jac, data.ten_J, model.ten_J_rownnz, model.ten_J_rowadr, model.ten_J_colind
        )
        ma = -sum(
            k * jac[t, model.jnt_dofadr[model.joint(j).id]]
            for j, k in recipe[coordinate]["myo_sim_joints"].items()
        )
        out.append(
            (
                float(r["angle_rad"]),
                ma - float(r["moment_arm_fd_m"]),
                data.ten_length[t] - float(r["mtu_length_m"]),
            )
        )
    return out


@needs_derived("christophy2012_lumbar_c210")
def test_rect_abd_matches_christophy(on_fingers, off_fingers) -> None:
    for coordinate, ma_tol, len_tol in (
        ("flex_extension", 0.7e-3, 0.25e-3),
        ("lat_bending", 0.45e-3, 0.25e-3),
    ):
        after = np.array(
            _recipe_errors(
                on_fingers, "christophy2012_lumbar_c210", "rect_abd_r", coordinate
            )
        )
        assert (
            np.abs(after[:, 1]).max() < ma_tol and np.abs(after[:, 2]).max() < len_tol
        )
    before = np.array(
        _recipe_errors(
            off_fingers, "christophy2012_lumbar_c210", "rect_abd_r", "flex_extension"
        )
    )
    assert np.abs(before[:, 1]).max() > 0.1


@needs_derived("mobl_arms")
def test_sup_follows_mobl_up_to_its_path_jump(on_fingers) -> None:
    """MoBL's own SUP path jumps by 41 mm at pro_sup ~0.04 rad; below it MuJoCo
    agrees, above it the continuous branch keeps a supinator moment arm of the
    sign of MoBL's computeMomentArm (-9 to -11 mm)."""
    err = np.array(_recipe_errors(on_fingers, "mobl_arms", "SUP", "pro_sup"))
    below = err[err[:, 0] <= 0]
    assert np.abs(below[:, 2]).max() < 2.3e-3
    probe = fp.KinematicProbe(on_fingers)
    j = on_fingers.joint("pro_sup_r").id
    _, slopes = fp.sweep_tendons(
        probe,
        probe.default_qpos(),
        j,
        np.linspace(0, 1.5708, 41),
        np.array([on_fingers.tendon("SUP_tendon").id]),
    )
    assert np.all(-slopes[:, 0] < -5e-3)


@needs_derived("mobl_arms")
def test_tmaj_lat2_keep_the_path_mobl_agrees_with(on_fingers) -> None:
    for muscle in ("TMAJ", "LAT2"):
        err = np.array(_recipe_errors(on_fingers, "mobl_arms", muscle, "shoulder_elv"))
        assert np.median(err[:, 2]) < 14e-3, muscle


# --- MuJoCo 4.0 side sites -----------------------------------------------------------------


def test_side_site_moves_reproduce_mujoco3_paths(on) -> None:
    ref = json.loads((DATA / "wrapping_mujoco3_lengths.json").read_text())
    probe = fp.KinematicProbe(on)
    q0 = probe.default_qpos()
    worst = 0.0
    for sweep in ref["sweeps"]:
        t = on.tendon(sweep["tendon"]).id
        adr = on.jnt_qposadr[on.joint(sweep["joint"]).id]
        for angle, length in zip(sweep["angle_rad"], sweep["length_m"]):
            q = q0.copy()
            q[adr] = angle
            probe.set(q)
            worst = max(worst, abs(probe.data.ten_length[t] - length))
    assert worst < 1e-6


def test_side_site_moves_are_needed(off) -> None:
    ref = json.loads((DATA / "wrapping_mujoco3_lengths.json").read_text())
    probe = fp.KinematicProbe(off)
    q0 = probe.default_qpos()
    worst: dict[str, float] = {}
    for sweep in ref["sweeps"]:
        t = off.tendon(sweep["tendon"]).id
        adr = off.jnt_qposadr[off.joint(sweep["joint"]).id]
        for angle, length in zip(sweep["angle_rad"], sweep["length_m"]):
            q = q0.copy()
            q[adr] = angle
            probe.set(q)
            k = sweep["tendon"].split("_")[0]
            worst[k] = max(worst.get(k, 0.0), abs(probe.data.ten_length[t] - length))
    assert worst["SUP"] > 0.025


def test_side_site_moves_keep_radius_and_height() -> None:
    spec = myo_sim.load_spec("myofullbody")
    for move in wrapping.SIDE_SITES:
        g = spec.geom(move.geom)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(g.quat, float) / np.linalg.norm(g.quat))
        R = R.reshape(3, 3)
        old = R.T @ (np.asarray(move.old) - np.asarray(g.pos))
        new = R.T @ (np.asarray(move.new) - np.asarray(g.pos))
        assert np.hypot(*new[:2]) == pytest.approx(np.hypot(*old[:2]), abs=1e-7)
        assert new[2] == pytest.approx(old[2], abs=1e-7)
        assert np.degrees(np.arctan2(new[1], new[0])) == pytest.approx(
            move.angle_deg, abs=1e-4
        )
        assert move.valid_deg[0] <= move.angle_deg <= move.valid_deg[1]


# --- continuity -------------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", ["on", "on_fingers"])
def test_no_c0_jumps(fixture, request) -> None:
    result = fp.wrap_continuity(request.getfixturevalue(fixture))
    assert result.metrics["n_c0_jumps"] == 0
    assert result.metrics["n_ma_sign_flips"] == 0
    assert result.metrics["n_ma_jumps"] == 0


def test_c0_jumps_before(off_fingers) -> None:
    result = fp.wrap_continuity(off_fingers)
    assert set(result.details["tendons_with_c0_jumps"]) == {
        "SUP_tendon",
        "SUP_tendon_l",
        "RI2_tendon",
        "RI2_tendon_l",
        "rect_abd_r_tendon",
        "rect_abd_l_tendon",
    }


def _segment_jumps(
    model: mujoco.MjModel,
    tendons: list[str],
    joints: list[str],
    *,
    n: int = 120,
    seed: int = 11,
) -> dict[str, int]:
    """Segments (of *n* random straight lines in *joints*) on which a tendon's length jumps."""
    probe = fp.KinematicProbe(model)
    q0 = probe.default_qpos()
    rng = np.random.default_rng(seed)
    tid = [model.tendon(t).id for t in tendons]
    jid = [model.joint(j).id for j in joints]
    counts = dict.fromkeys(tendons, 0)
    for _ in range(n):
        a, b = q0.copy(), q0.copy()
        for j in jid:
            lo, hi = fp.joint_sweep_range(model, j)
            a[model.jnt_qposadr[j]] = rng.uniform(lo, hi)
            b[model.jnt_qposadr[j]] = rng.uniform(lo, hi)
        L = []
        for s in np.linspace(0, 1, 96):
            probe.set((1 - s) * a + s * b)
            L.append(probe.data.ten_length[tid].copy())
        dL = np.abs(np.diff(np.array(L), axis=0))
        jump = (dL > 10 * np.median(dL, axis=0) + 1e-3).any(axis=0)
        for t, hit in zip(tendons, jump):
            counts[t] += int(hit)
    return counts


HIP_JOINTS = ["hip_flexion_r", "hip_adduction_r", "hip_rotation_r"]
HIP_TENDONS = [f"{m}_r_tendon" for m in HIP_MUSCLES]
SHOULDER_JOINTS = ["elv_angle_r", "shoulder_elv_r", "shoulder_rot_r"]


def test_hip_paths_continuous_in_combined_motion(on) -> None:
    assert set(_segment_jumps(on, HIP_TENDONS, HIP_JOINTS).values()) == {0}


def test_opensim_hip_wraps_jump_in_combined_motion(on) -> None:
    model = wrapping.apply_opensim_hip_wraps(build_fullbody_v2_spec(ON)).compile()
    assert _segment_jumps(model, HIP_TENDONS, HIP_JOINTS)["glmax1_r_tendon"] > 0


def test_lat_side_sites_continuous_in_combined_motion(on, off) -> None:
    tendons = ["LAT1_tendon", "LAT3_tendon", "LAT1_tendon_l", "LAT3_tendon_l"]
    joints = SHOULDER_JOINTS + [j[:-2] + "_l" for j in SHOULDER_JOINTS]
    assert set(_segment_jumps(on, tendons, joints).values()) == {0}
    assert _segment_jumps(off, tendons, joints)["LAT3_tendon"] > 0


def _restore_side_sites(spec: mujoco.MjSpec, names: set[str]) -> mujoco.MjSpec:
    """Mutation: give the named right/left tendons of :data:`SIDE_SITE_DROPS` their side site back."""
    paths = {}
    for drop in wrapping.SIDE_SITE_DROPS:
        if drop.tendon not in names:
            continue
        for side in (0, 1):
            tname, geom, site = drop.names(side)
            paths[tname] = [
                (w[0], w[1], site if w[1] == geom else w[2], w[3], w[4])
                for w in wrapping.tendon_path(spec.tendon(tname))
            ]
    return wrapping.rewrite_tendon_paths(spec, paths)


@pytest.mark.parametrize("fixture", ["on", "on_fingers"])
def test_no_jumps_in_combined_motion(fixture, request) -> None:
    result = fp.wrap_continuity_combined(request.getfixturevalue(fixture))
    assert result.metrics["n_c0_jumps"] == 0, result.details["by_tendon"]


def test_restoring_a_side_site_brings_its_jumps_back() -> None:
    spec = _restore_side_sites(build_fullbody_v2_spec(ON), {"BIClong_tendon"})
    result = fp.wrap_continuity_combined(spec.compile())
    assert set(result.details["tendons_with_c0_jumps"]) == {
        "BIClong_tendon",
        "BIClong_tendon_l",
    }
    assert result.metrics["max_c0_jump_m"] > 0.015


def test_passive_energy_conserved() -> None:
    result = fp.passive_energy(build_fullbody_v2_spec(ON))
    assert result.metrics["max_rel_drift"] < 0.01
    assert result.metrics["n_spring_tendon_jumps"] == 0


FLIP_SEGMENT = (
    np.array([4.9383, -1.7386, 4.9695, 0.5042]),
    np.array([4.977, -1.7319, 5.0295, 0.4385]),
)
"""``elv_angle``, ``shoulder_elv``, ``shoulder_rot``, ``elbow_flexion`` at the ends of a
segment across a winding flip of ``s_glenohum_ligament`` (bisected on the seed-0 energy
rollout of the ``dd6979c0`` model, joint limits off). It lies outside the joint range
(``shoulder_elv`` < 0, ``shoulder_rot`` > 2.09 rad), where only a limit-free rollout goes."""


def _flip_sweep(spec: mujoco.MjSpec) -> np.ndarray:
    """``s_glenohum_ligament`` right/left lengths along :data:`FLIP_SEGMENT`, both arms
    set to the same joint values; scapula and other coupled joints at their reference."""
    model = fp.pinned_root_spec(spec, freeze_coupled=True).compile()
    data = mujoco.MjData(model)
    arm = ("elv_angle", "shoulder_elv", "shoulder_rot", "elbow_flexion")
    right = [model.jnt_qposadr[model.joint(f"{j}_r").id] for j in arm]
    left = [model.jnt_qposadr[model.joint(f"{j}_l").id] for j in arm]
    tendons = [
        model.tendon("s_glenohum_ligament").id,
        model.tendon("s_glenohum_ligament_l").id,
    ]
    a, b = FLIP_SEGMENT
    lengths = []
    for s in np.linspace(0, 1, 401):
        data.qpos[:] = model.qpos0
        data.qpos[right] = data.qpos[left] = (1 - s) * a + s * b
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_tendon(model, data)
        lengths.append(data.ten_length[tendons].copy())
    return np.array(lengths)


def test_ligament_side_site_flips_the_path_on_both_sides() -> None:
    """With myo_sim's side site the path jumps to the long way round where the side site
    passes opposite the scapular end. The left side jumps alike when driven by the same
    joint values (the energy rollout's one-sided jump was its asymmetric motion)."""
    spec = _restore_side_sites(build_fullbody_v2_spec(ON), {"s_glenohum_ligament"})
    lengths = _flip_sweep(spec)
    assert np.abs(np.diff(lengths[:, 0])).max() > 0.01
    np.testing.assert_allclose(lengths[:, 0], lengths[:, 1], atol=1e-12)


def test_ligament_path_continuous_across_the_flip() -> None:
    lengths = _flip_sweep(build_fullbody_v2_spec(ON))
    assert np.abs(np.diff(lengths, axis=0)).max() < 2e-4
    np.testing.assert_allclose(lengths[:, 0], lengths[:, 1], atol=1e-12)


def _delt1_clearance(model: mujoco.MjModel, side: str) -> float:
    """Smallest distance of DELT1-P3 outside the DELT1 sphere over a grid of in-range shoulder poses."""
    suffix = "" if side == "r" else "_l"
    probe = fp.KinematicProbe(model)
    q0 = probe.default_qpos()
    g = model.geom(f"DELT1hh_ellipsoid_DELT1{suffix}").id
    s = model.site(f"DELT1_DELT1-P3_{side}").id
    joints = [
        model.joint(f"{j}_{side}").id
        for j in ("elv_angle", "shoulder_elv", "shoulder_rot")
    ]
    grids = [np.linspace(*fp.joint_sweep_range(model, j), 13) for j in joints]
    worst = np.inf
    for v in np.stack(np.meshgrid(*grids), -1).reshape(-1, 3):
        q = q0.copy()
        q[model.jnt_qposadr[joints]] = v
        probe.set(q)
        d = np.linalg.norm(probe.data.site_xpos[s] - probe.data.geom_xpos[g])
        worst = min(worst, d - model.geom_size[g, 0])
    return worst


def test_delt1_insertion_stays_outside_its_sphere(on, off) -> None:
    for side in ("r", "l"):
        assert _delt1_clearance(on, side) > 1.2e-3
        assert _delt1_clearance(off, side) < -6e-3


@needs_derived("mobl_arms")
def test_side_site_drops_keep_the_mobl_tables(on_fingers, off_fingers) -> None:
    """MoBL-ARMS' staged single-joint sweeps do not reach the poses where the dropped
    side sites or the DELT1 radius change the path."""
    for drop in wrapping.SIDE_SITE_DROPS:
        muscle = drop.tendon.removesuffix("_tendon")
        if drop.tendon.endswith("ligament") or muscle == "SUPSP":
            continue
        for coordinate in (
            "elv_angle",
            "shoulder_elv",
            "shoulder_rot",
            "elbow_flexion",
        ):
            after = np.array(
                _recipe_errors(on_fingers, "mobl_arms", muscle, coordinate)
            )
            before = np.array(
                _recipe_errors(off_fingers, "mobl_arms", muscle, coordinate)
            )
            if after.size:
                np.testing.assert_allclose(after[:, 1:], before[:, 1:], atol=1e-9)


@needs_derived("mobl_arms")
def test_supsp_matches_mobl(on_fingers, off_fingers) -> None:
    for coordinate, ma_tol in (
        ("elv_angle", 7.5e-3),
        ("shoulder_elv", 0.5e-3),
        ("shoulder_rot", 1.2e-3),
    ):
        after = np.array(_recipe_errors(on_fingers, "mobl_arms", "SUPSP", coordinate))
        before = np.array(_recipe_errors(off_fingers, "mobl_arms", "SUPSP", coordinate))
        assert np.abs(after[:, 1]).max() < ma_tol, coordinate
        assert np.abs(np.median(after[:, 2])) < 0.6e-3, coordinate
        assert np.median(before[:, 2]) > 7e-3, coordinate
    assert np.abs(before[:, 1]).max() > 0.02


def test_rect_abd_and_ri2_moment_arms_keep_their_sign(on_fingers) -> None:
    """Rectus abdominis flexes the trunk (lengthens in extension, ``flex_extension``
    up to its length peak at 0.45 rad); RI2 flexes the MCP joint."""
    probe = fp.KinematicProbe(on_fingers)
    q0 = probe.default_qpos()
    for tendon, joint, lo, hi, sign in (
        ("rect_abd_r_tendon", "flex_extension", -1.35, 0.4, 1.0),
        ("RI2_tendon", "mcp2_flexion_r", 0.0, 1.5708, -1.0),
    ):
        _, slopes = fp.sweep_tendons(
            probe,
            q0,
            on_fingers.joint(joint).id,
            np.linspace(lo, hi, 81),
            np.array([on_fingers.tendon(tendon).id]),
        )
        assert np.all(sign * slopes[:, 0] > 2e-3), tendon


# --- symmetry, scope, idempotence, preconditions -----------------------------------------------


def test_symmetric(on) -> None:
    check_symmetry(on)


def test_functional_symmetry_not_worse(on, off) -> None:
    a, b = fp.functional_symmetry(on), fp.functional_symmetry(off)
    for key in ("max_abs_dma_m", "max_abs_dlen_m", "n_pairs_dma_over_target"):
        assert a.metrics[key] <= b.metrics[key] + 1e-12


def test_only_named_elements_change(off) -> None:
    # The wrapping pass alone: the muscle_params pass (on by default) re-derives
    # muscle force parameters on the wrapped paths, so it is off on both sides.
    on = _compile(
        build_fullbody_v2_spec(dataclasses.replace(ON, enable_muscle_params=False))
    )

    def changed(attr: str, n: int, name) -> set[str]:
        x, y = getattr(off, attr), getattr(on, attr)
        return {name(i) for i in range(n) if not np.array_equal(x[i], y[i])}

    knee = {f"{j}_{s}" for j in wrapping.KNEE_HINGES for s in ("r", "l")}
    assert changed("jnt_pos", on.njnt, lambda i: on.joint(i).name) == knee
    patella = {f"{b}_{s}" for b in wrapping.PATELLA_COEFFICIENTS for s in ("r", "l")}
    assert changed("eq_data", on.neq, lambda i: on.equality(i).name) == patella
    sites = {m.site for m in wrapping.SIDE_SITES} | {
        m.site[:-2] + "_l" for m in wrapping.SIDE_SITES
    }
    points = {p for s in wrapping.PATH_POINTS for p in (s, s[:-2] + "_l")}
    assert changed("site_pos", on.nsite, lambda i: on.site(i).name) == sites | points
    radii = {g + s for g in wrapping.WRAP_RADII for s in ("", "_l")}
    assert changed("geom_size", on.ngeom, lambda i: on.geom(i).name) == radii
    for attr in (
        "geom_type",
        "geom_pos",
        "body_pos",
        "body_mass",
        "jnt_axis",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_lengthrange",
        "tendon_stiffness",
        "tendon_damping",
        "tendon_range",
    ):
        np.testing.assert_array_equal(
            getattr(on, attr), getattr(off, attr), err_msg=attr
        )
    names = [on.tendon(i).name for i in range(on.ntendon)]
    assert names == [off.tendon(i).name for i in range(off.ntendon)]

    def path(m, t):
        a, n = m.tendon_adr[t], m.tendon_num[t]
        return [
            (int(m.wrap_type[w]), int(m.wrap_objid[w]), float(m.wrap_prm[w]))
            for w in range(a, a + n)
        ]

    edited = {n for e in wrapping.PATH_EDITS if not e.fingers for n in e.tendons} | {
        d.names(side)[0] for d in wrapping.SIDE_SITE_DROPS for side in (0, 1)
    }
    assert {
        names[t] for t in range(on.ntendon) if path(on, t) != path(off, t)
    } == edited
    # A tendon without springlength rests at its qpos0 length, which the edits
    # move; none of the tendons concerned has a spring.
    with_side = {
        names[t]
        for t in range(on.ntendon)
        for w in range(on.tendon_adr[t], on.tendon_adr[t] + on.tendon_num[t])
        if on.wrap_prm[w] >= 0
        and int(on.wrap_type[w]) in (4, 5)
        and on.site(int(on.wrap_prm[w])).name in sites
    }
    spring = np.flatnonzero(
        np.any(on.tendon_lengthspring != off.tendon_lengthspring, axis=1)
    )
    assert {names[t] for t in spring} <= edited | with_side
    assert np.all(on.tendon_stiffness[spring] == 0)


def test_edits_are_mirrored() -> None:
    spec = wrapping.apply(
        myo_sim.load_spec("myofullbody"), dataclasses.replace(ON, enable_fingers=True)
    )
    for j in wrapping.KNEE_HINGES:
        np.testing.assert_array_equal(
            spec.joint(f"{j}_l").pos, wrapping.mirror(spec.joint(f"{j}_r").pos)
        )
    for site in [m.site for m in wrapping.SIDE_SITES] + list(wrapping.PATH_POINTS):
        np.testing.assert_array_equal(
            spec.site(site[:-2] + "_l").pos,
            wrapping.mirror(spec.site(site).pos),
        )
    for base in wrapping.PATELLA_COEFFICIENTS:
        np.testing.assert_array_equal(
            spec.equality(f"{base}_l").data, spec.equality(f"{base}_r").data
        )
    for edit in wrapping.PATH_EDITS:
        right, left = (wrapping.tendon_path(spec.tendon(n)) for n in edit.tendons)
        assert len(right) == len(left)
        for (tr, *_), (tl, *_) in zip(right, left):
            assert tr == tl
    for drop in wrapping.SIDE_SITE_DROPS:
        for side in (0, 1):
            tname, geom, _ = drop.names(side)
            path = wrapping.tendon_path(spec.tendon(tname))
            assert [w[2] for w in path if w[1] == geom] == [None]
    for base in wrapping.WRAP_RADII:
        assert spec.geom(base).size[0] == spec.geom(base + "_l").size[0]


def test_pass_is_idempotent() -> None:
    cfg = dataclasses.replace(ON, enable_fingers=True)
    once = wrapping.apply(myo_sim.load_spec("myofullbody"), cfg)
    twice = wrapping.apply(wrapping.apply(myo_sim.load_spec("myofullbody"), cfg), cfg)
    assert scaling.model_digest(once.compile()) == scaling.model_digest(twice.compile())
    hip = wrapping.apply_opensim_hip_wraps(
        wrapping.apply(myo_sim.load_spec("myofullbody"), cfg)
    )
    hip2 = wrapping.apply_opensim_hip_wraps(
        wrapping.apply_opensim_hip_wraps(
            wrapping.apply(myo_sim.load_spec("myofullbody"), cfg)
        )
    )
    assert scaling.model_digest(hip.compile()) == scaling.model_digest(hip2.compile())


def test_noop_path_rewrite_changes_nothing() -> None:
    spec = myo_sim.load_spec("myofullbody")
    ref = scaling.model_digest(myo_sim.load_spec("myofullbody").compile())
    first = spec.tendons[0].name
    wrapping.rewrite_tendon_paths(
        spec, {first: wrapping.tendon_path(spec.tendon(first))}
    )
    assert scaling.model_digest(spec.compile()) == ref


def test_path_rewrite_keeps_tendon_info() -> None:
    """Re-created tendons keep ``info``, where the scapula glide pass stores its coupling slope."""
    spec = myo_sim.load_spec("myofullbody")
    first, last = spec.tendons[0].name, spec.tendons[-1].name
    spec.tendon(last).info = "c=0.5"
    wrapping.rewrite_tendon_paths(
        spec, {first: wrapping.tendon_path(spec.tendon(first))}
    )
    assert spec.tendon(last).info == "c=0.5"


def _wrong_tmaj_side_site(spec: mujoco.MjSpec) -> None:
    name = "TMAJ_tendon_l"
    path = [
        (w[0], w[1], "TMAJ_LAThum_cylinder_TMAJ_1_sidesite_l", w[3], w[4])
        if w[1] == "LAT_TMAJ2hh_sphere_l"
        else w
        for w in wrapping.tendon_path(spec.tendon(name))
    ]
    wrapping.rewrite_tendon_paths(spec, {name: path})


def _perturb_patella(spec: mujoco.MjSpec) -> None:
    eq = spec.equality("knee_angle_beta_rotation1_constraint_r")
    data = np.array(eq.data)
    data[1] = 0.5
    eq.data = data


@pytest.mark.parametrize(
    "mutate, match",
    [
        (
            lambda s: setattr(
                s.joint("knee_angle_rotation2_l"), "pos", [0.0, 0.01, 0.0]
            ),
            "knee_angle_rotation2_l",
        ),
        (
            lambda s: setattr(
                s.site("SUP_cylinder_SUP_2_sidesite_l"), "pos", [0.0, 0.0, 0.0]
            ),
            "SUP_cylinder_SUP_2_sidesite_l",
        ),
        (_perturb_patella, "beta_rotation1"),
        (
            lambda s: setattr(
                s.geom("DELT1hh_ellipsoid_DELT1_l"), "size", [0.03, 0, 0]
            ),
            "DELT1hh_ellipsoid_DELT1_l",
        ),
        (_wrong_tmaj_side_site, "TMAJ_tendon_l"),
        (
            lambda s: setattr(s.site("SUPSP_SUPSP-P2_l"), "pos", [0.0, 0.0, 0.0]),
            "SUPSP_SUPSP-P2_l",
        ),
        (lambda s: setattr(s.site("psoas-P2_l"), "name", "renamed"), "psoas"),
        (lambda s: s.delete(s.geom("Cylinder_abdomen")), "Cylinder_abdomen"),
    ],
)
def test_pass_raises_when_a_precondition_is_missing(mutate, match) -> None:
    spec = myo_sim.load_spec("myofullbody")
    mutate(spec)
    with pytest.raises(ValueError, match=match):
        wrapping.apply(spec, ON)


def test_failed_precondition_leaves_spec_untouched() -> None:
    spec = myo_sim.load_spec("myofullbody")
    spec.site("SUP_cylinder_SUP_2_sidesite_l").pos = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        wrapping.apply(spec, ON)
    np.testing.assert_array_equal(spec.joint("knee_angle_r").pos, [0.0, 0.0, 0.0])


def test_finger_edits_need_the_fingers() -> None:
    spec = build_fullbody_v2_spec(dataclasses.replace(OFF, enable_fingers=False))
    with pytest.raises(ValueError, match="RI2"):
        wrapping.apply(spec, dataclasses.replace(ON, enable_fingers=True))
