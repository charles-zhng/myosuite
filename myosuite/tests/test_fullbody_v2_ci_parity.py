"""Checks of the model-only parity suite against models with known answers."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import fullbody_parity as fp
from myosuite.biomechanics.parity_contracts import (
    CheckResult,
    OpenSimRefBundle,
    ParityScorecard,
    Threshold,
)

pytestmark = pytest.mark.tier2

# Torso with two arms mirrored across the world y = 0 plane (y is lateral). Hinge
# axes are pseudovectors: the shoulder abduction axis x flips sign on the left, the
# elbow flexion axis y does not.
TWO_ARMS = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body name="torso" pos="0 0 1">
      <geom name="torso_geom" type="box" size="0.1 0.15 0.2" mass="20"/>
      <site name="origin_r" pos="0.05 -0.12 0.15"/>
      <site name="origin_l" pos="0.05 0.12 0.15"/>
      <body name="upper_arm_r" pos="0 -0.2 0.15">
        <joint name="shoulder_r" type="hinge" axis="1 0 0" range="-1 1"/>
        <geom name="upper_arm_geom_r" type="capsule" fromto="0 0 0 0 -0.02 -0.3" size="0.04" mass="2"/>
        <site name="insertion_r" pos="0.03 -0.04 -0.08"/>
        <site name="via_r" pos="0.04 -0.01 -0.25"/>
        <geom name="elbow_wrap_r" type="cylinder" pos="0 -0.02 -0.3" zaxis="0 1 0" size="0.03 0.02" contype="0" conaffinity="0"/>
        <site name="elbow_side_r" pos="0.06 -0.02 -0.3"/>
        <body name="forearm_r" pos="0 -0.02 -0.3">
          <joint name="elbow_r" type="hinge" axis="0 1 0" range="-2 0"/>
          <geom name="forearm_geom_r" type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="1"/>
          <site name="forearm_site_r" pos="0.03 -0.01 -0.05"/>
        </body>
      </body>
      <body name="upper_arm_l" pos="0 0.2 0.15">
        <joint name="shoulder_l" type="hinge" axis="-1 0 0" range="-1 1"/>
        <geom name="upper_arm_geom_l" type="capsule" fromto="0 0 0 0 0.02 -0.3" size="0.04" mass="2"/>
        <site name="insertion_l" pos="0.03 0.04 -0.08"/>
        <site name="via_l" pos="0.04 0.01 -0.25"/>
        <geom name="elbow_wrap_l" type="cylinder" pos="0 0.02 -0.3" zaxis="0 1 0" size="0.03 0.02" contype="0" conaffinity="0"/>
        <site name="elbow_side_l" pos="0.06 0.02 -0.3"/>
        <body name="forearm_l" pos="0 0.02 -0.3">
          <joint name="elbow_l" type="hinge" axis="0 1 0" range="-2 0"/>
          <geom name="forearm_geom_l" type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="1"/>
          <site name="forearm_site_l" pos="0.03 0.01 -0.05"/>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="delt_r_tendon"><site site="origin_r"/><site site="insertion_r"/></spatial>
    <spatial name="delt_l_tendon"><site site="origin_l"/><site site="insertion_l"/></spatial>
    <spatial name="bic_r_tendon"><site site="origin_r"/><site site="via_r"/><geom geom="elbow_wrap_r" sidesite="elbow_side_r"/><site site="forearm_site_r"/></spatial>
    <spatial name="bic_l_tendon"><site site="origin_l"/><site site="via_l"/><geom geom="elbow_wrap_l" sidesite="elbow_side_l"/><site site="forearm_site_l"/></spatial>
  </tendon>
  <actuator>
    <muscle name="delt_r" tendon="delt_r_tendon" force="300"/>
    <muscle name="delt_l" tendon="delt_l_tendon" force="300"/>
    <muscle name="bic_r" tendon="bic_r_tendon" force="500"/>
    <muscle name="bic_l" tendon="bic_l_tendon" force="500"/>
  </actuator>
</mujoco>
"""


def two_arms(edit=None) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_string(TWO_ARMS)
    if edit is not None:
        edit(spec)
    return spec.compile()


def worst_row(result: CheckResult, kind: str = "positions") -> dict:
    return result.details["deviations"][kind][0]


# --- name pairing ------------------------------------------------------------------


def test_pair_names_conventions():
    names = [
        "femur_r",
        "femur_l",
        "r_foot_col1",
        "l_foot_col1",
        "DELT1",
        "DELT1_l",
        "s_glenohum_ligament",
        "s_glenohum_ligament_left",
        "ercspn_r_ercspn_r-P1",
        "ercspn_l_ercspn_l-P1",
        "MF_m5_l_MF-P2_r",
        "MF_m5_l_MF-P2_l",
        "Thorax_ellipsoid",
        "thorax_ellipsoid_l",
        "sternoclavicular_r2_r",
        "sternoclavicular_r2_l",
        "chest_r",
        "orphan_l",
        "pelvis",
        "",
    ]
    p = fp.pair_names(names)
    assert set(p.pairs) == {
        ("femur_r", "femur_l"),
        ("r_foot_col1", "l_foot_col1"),
        ("DELT1", "DELT1_l"),
        ("s_glenohum_ligament", "s_glenohum_ligament_left"),
        ("ercspn_r_ercspn_r-P1", "ercspn_l_ercspn_l-P1"),
        ("MF_m5_l_MF-P2_r", "MF_m5_l_MF-P2_l"),
        ("Thorax_ellipsoid", "thorax_ellipsoid_l"),
        ("sternoclavicular_r2_r", "sternoclavicular_r2_l"),
    }
    assert p.unpaired_right == ("chest_r",)
    assert p.unpaired_left == ("orphan_l",)
    assert p.midline == ("pelvis",)
    assert p.unnamed == 1
    assert {(r, rule) for r, _, rule in p.irregular} == {
        ("MF_m5_l_MF-P2_r", "swap_last"),
        ("Thorax_ellipsoid", "casefold"),
    }


# --- static and functional symmetry ---------------------------------------------------


def test_symmetric_toy_scores_exactly_symmetric():
    model = two_arms()
    static = fp.static_symmetry(model)
    assert static.metrics["max_pos_dev_m"] < 1e-12
    assert static.metrics["max_axis_dev"] < 1e-12
    assert static.metrics["max_param_rel_dev"] < 1e-12
    assert static.metrics["n_tendon_path_mismatches"] == 0
    assert static.metrics["n_joint_sign_flips"] == 0
    for kind in ("bodies", "joints", "sites", "tendons", "actuators"):
        assert static.details["unpaired"][kind]["n_unpaired_right"] == 0
        assert static.details["unpaired"][kind]["n_unpaired_left"] == 0
    func = fp.functional_symmetry(model)
    assert func.metrics["n_muscle_pairs_swept"] == 2
    assert func.metrics["max_abs_dma_m"] < 1e-12
    assert func.metrics["max_abs_dF_n"] < 1e-9
    assert func.status == "measured"


def test_moved_left_site_is_caught_with_its_name_and_size():
    def move(spec):
        spec.site("insertion_l").pos[2] += 0.002

    model = two_arms(move)
    static = fp.static_symmetry(model)
    row = worst_row(static)
    assert (row["right"], row["left"]) == ("insertion_r", "insertion_l")
    assert row["value"] == pytest.approx(0.002, abs=1e-12)
    assert static.metrics["worst_tendon_path_max_site_dev"] == pytest.approx(
        0.002, abs=1e-12
    )
    func = fp.functional_symmetry(model)
    worst = func.details["pairs"][0]
    assert (worst["right"], worst["left"]) == ("delt_r", "delt_l")
    assert func.metrics["max_abs_dma_m"] > 1e-4
    # A 2 mm site offset changes the path length by at most 2 mm.
    assert 5e-4 < func.metrics["max_abs_dlen_m"] <= 0.002 + 1e-12
    gated = fp.functional_symmetry(model, gate=True)
    assert gated.status == "fail"
    assert fp.functional_symmetry(two_arms(), gate=True).status == "pass"


def test_flipped_axis_and_strength_asymmetry_are_caught():
    def edit(spec):
        spec.joint("shoulder_l").axis = [1.0, 0.0, 0.0]
        spec.actuator("bic_l").gainprm[2] = 550.0

    model = two_arms(edit)
    static = fp.static_symmetry(model)
    assert static.details["joint_sign_flips"] == ["shoulder_r"]
    gain = [
        r
        for r in static.details["deviations"]["parameters"]
        if r["category"] == "actuator_gainprm"
    ]
    assert [(r["right"], r["note"]) for r in gain] == [("bic_r", "index 2")]
    assert gain[0]["value"] == pytest.approx(50 / 550)
    func = fp.functional_symmetry(model)
    bic = next(r for r in func.details["pairs"] if r["right"] == "bic_r")
    assert bic["dF0_n"] == pytest.approx(50.0)
    assert bic["max_abs_dF_n"] > 1.0
    # A flipped sign convention alone is not an asymmetry of the mechanics.
    delt = next(r for r in func.details["pairs"] if r["right"] == "delt_r")
    assert delt["max_abs_dma_m"] < 1e-12


def test_unpaired_and_misnamed_sites_are_reported():
    def edit(spec):
        spec.body("torso").add_site(name="marker_r", pos=[0.0, -0.1, 0.0])

    static = fp.static_symmetry(two_arms(edit))
    assert static.details["unpaired"]["sites"]["unpaired_right"] == ["marker_r"]


# --- inertia ------------------------------------------------------------------------------


def test_inertia_audit_flags_phantom_body_only():
    xml = """
    <mujoco><worldbody>
      <body name="box"><freejoint/><geom type="box" size="0.1 0.05 0.02" mass="2"/>
        <body name="phantom" pos="0 0 0.1"><joint type="hinge"/>
          <inertial pos="0 0 0" mass="0.001" diaginertia="1 1 1"/>
        </body>
      </body>
    </worldbody></mujoco>"""
    result = fp.inertia_audit(mujoco.MjModel.from_xml_string(xml))
    assert [a["body"] for a in result.details["anomalies"]] == ["phantom"]
    assert result.details["anomalies"][0]["radius_of_gyration_m"] == pytest.approx(
        np.sqrt(1 / 0.001)
    )


# --- wrap continuity --------------------------------------------------------------------

# A two-link chain whose tip site ``pb`` enters the wrap cylinder (radius 2 cm) only
# when both joints flex: a single joint keeps it at least 2.5 cm from the axis. Inside
# the cylinder MuJoCo drops the wrap, so the length jumps (8.7 mm along a = b).
TIP_IN_WRAP = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <geom name="cyl" type="cylinder" pos="0.262 0.135 0" size="0.02 0.1" contype="0" conaffinity="0"/>
    <site name="p0" pos="0.1 0.3 0"/>
    <body name="a">
      <joint name="ja" type="hinge" axis="0 0 1" range="0 0.3"/>
      <geom type="capsule" fromto="0 0 0 0.15 0 0" size="0.01" mass="1" contype="0" conaffinity="0"/>
      <body name="b" pos="0.15 0 0">
        <joint name="jb" type="hinge" axis="0 0 1" range="0 0.3"/>
        <geom type="capsule" fromto="0 0 0 0.15 0 0" size="0.01" mass="1" contype="0" conaffinity="0"/>
        <site name="pb" pos="0.15 0 0"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t"><site site="p0"/><geom geom="cyl"/><site site="pb"/></spatial>
  </tendon>
</mujoco>
"""


def test_combined_motion_finds_a_jump_single_joint_sweeps_miss():
    model = mujoco.MjModel.from_xml_string(TIP_IN_WRAP)
    assert fp.wrap_continuity(model).metrics["n_c0_jumps"] == 0
    result = fp.wrap_continuity_combined(model, n_segments=32)
    assert result.metrics["n_c0_jumps"] > 0
    assert result.details["tendons_with_c0_jumps"] == ["t"]
    assert result.metrics["max_c0_jump_m"] > 5e-3
    assert result.details["by_tendon"]["t"]["mirror"] is None


def test_combined_motion_of_smooth_paths_has_no_jumps():
    result = fp.wrap_continuity_combined(two_arms(), n_segments=32, gate=True)
    assert result.metrics["n_c0_jumps"] == 0
    assert result.status == "pass"


# --- passive energy ---------------------------------------------------------------------

PENDULUM = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body name="link" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="{damping}"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.02" mass="1"/>
    </body>
  </worldbody>
  <tendon><fixed name="t"><joint joint="hinge" coef="1"/></fixed></tendon>
  <actuator>
    <muscle name="m" tendon="t" force="100" lengthrange="-1 0" fpmax="1.3" lmax="1.6"/>
  </actuator>
</mujoco>
"""


def pendulum(damping: float = 0.0) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_string(PENDULUM.format(damping=damping))


def test_frictionless_pendulum_conserves_energy():
    result = fp.passive_energy(pendulum(), perturb_std=0.5, seed=1)
    assert result.metrics["finite"]
    assert result.metrics["max_kinetic_j"] > 0.1
    assert result.metrics["max_rel_drift"] < 1e-6


def test_damped_pendulum_is_flagged_unless_damping_is_zeroed():
    kept = fp.passive_energy(
        pendulum(damping=0.5), perturb_std=0.5, seed=1, zero_damping=False
    )
    assert kept.metrics["final_rel_drift"] < -0.05
    assert (
        fp.passive_energy(
            pendulum(damping=0.5),
            perturb_std=0.5,
            seed=1,
            gate=True,
            zero_damping=False,
        ).status
        == "fail"
    )
    zeroed = fp.passive_energy(
        pendulum(damping=0.5), perturb_std=0.5, seed=1, gate=True
    )
    assert zeroed.metrics["max_rel_drift"] < 1e-6
    assert zeroed.status == "pass"


def test_muscle_passive_force_needs_actuation_disabled():
    # At act = 0 the muscle's passive force still acts and MuJoCo's energy omits it.
    act_zero = fp.passive_energy(
        pendulum(), perturb_std=0.5, seed=1, disable_actuation=False
    )
    assert act_zero.metrics["max_rel_drift"] > 0.01
    assert (
        fp.passive_energy(pendulum(), perturb_std=0.5, seed=1).metrics["max_rel_drift"]
        < 1e-6
    )


# --- OpenSim comparison ---------------------------------------------------------------------

# Knee-like coordinate with a coupled joint dep = 0.5 q^2 and a fixed tendon
# L = 0.02 q + 0.04 dep, so the OpenSim moment arm is -dL/dq = -(0.02 + 0.04 q). The
# muscle's lengthrange puts L = 0 at optimal length: full-activation force = F0 there.
COUPLED = """
<mujoco>
  <worldbody>
    <body name="shank">
      <joint name="q" type="hinge" axis="0 0 1" range="-0.5 0.5"/>
      <geom type="sphere" size="0.05" mass="1"/>
      <body name="patella">
        <joint name="dep" type="hinge" axis="0 0 1" range="-1 1"/>
        <geom type="sphere" size="0.02" mass="0.1"/>
      </body>
    </body>
  </worldbody>
  <equality><joint joint1="dep" joint2="q" polycoef="0 0 0.5 0 0"/></equality>
  <tendon><fixed name="mus_tendon"><joint joint="q" coef="0.02"/><joint joint="dep" coef="0.04"/></fixed></tendon>
  <actuator><muscle name="mus" tendon="mus_tendon" force="1000" lengthrange="-0.1 0.02"/></actuator>
</mujoco>
"""
ANGLES = np.linspace(-0.5, 0.5, 11)
F0 = 1000.0


def exact_moment_arm(q: float) -> float:
    return -(0.02 + 0.04 * q)


def write_tables(
    root: Path,
    ma_offset: float = 0.0,
    len_offset: float = 0.0,
    torque_offset: float = 0.0,
    muscle: str = "mus",
    len_jump: float = 0.0,
    muscle_class: str = "Millard2012EquilibriumMuscle",
) -> OpenSimRefBundle:
    root.mkdir(parents=True, exist_ok=True)

    def write(name: str, header: list[str], rows: list[list]) -> None:
        with (root / name).open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    write(
        "coordinates.csv",
        [
            "coordinate",
            "joint",
            "range_min_rad",
            "range_max_rad",
            "default_rad",
            "locked",
        ],
        [["knee_angle_r", "knee_r", -0.5, 0.5, 0.0, False]],
    )
    (root / "poses.json").write_text(
        json.dumps({"default": {"knee_angle_r": 0.0, "pelvis_ty": 0.94}})
    )
    # moment_arm_m carries a 5 mm error: the suite must score on moment_arm_fd_m.
    write(
        "moment_arms.csv",
        [
            "pose_id",
            "muscle",
            "coordinate",
            "angle_rad",
            "moment_arm_m",
            "mtu_length_m",
            "moment_arm_fd_m",
        ],
        [
            [
                "default",
                muscle,
                "knee_angle_r",
                q,
                exact_moment_arm(q) + 0.005,
                0.02 * q + 0.02 * q**2 + len_offset + (len_jump if q > 0.25 else 0.0),
                exact_moment_arm(q) + ma_offset,
            ]
            for q in ANGLES
        ],
    )
    write(
        "muscle_params.csv",
        [
            "muscle",
            "muscle_class",
            "max_isometric_force_n",
            "optimal_fiber_length_m",
            "tendon_slack_length_m",
            "pennation_angle_rad",
            "max_contraction_velocity_lopt_s",
        ],
        [[muscle, muscle_class, F0, 0.4, -0.4, 0.0, 10.0]],
    )
    write(
        "isometric_torque.csv",
        [
            "pose_id",
            "coordinate",
            "angle_rad",
            "torque_max_activation_nm",
            "torque_passive_nm",
        ],
        [
            [
                "default",
                "knee_angle_r",
                0.0,
                exact_moment_arm(0.0) * F0 + torque_offset,
                0.0,
            ]
        ],
    )
    return OpenSimRefBundle(root, model_id="synthetic")


COORD_MAP = {"knee_angle_r": ("q", 1.0)}


def coupled_parity(bundle: OpenSimRefBundle) -> CheckResult:
    return fp.opensim_parity(
        mujoco.MjModel.from_xml_string(COUPLED), bundle, coordinate_map=COORD_MAP
    )


def test_opensim_tables_matching_the_model_give_zero_error(tmp_path):
    result = coupled_parity(write_tables(tmp_path))
    assert result.status == "measured"
    assert result.metrics["hinge_max_abs_err_m"] < 1e-12
    assert result.metrics["hinge_min_r2"] == pytest.approx(1.0)
    assert result.metrics["median_abs_len_err_m"] < 1e-12
    assert result.details["groups"]["hinge"][
        "max_abs_err_vs_computeMomentArm_m"
    ] == pytest.approx(0.005)
    torque = result.details["isometric_torque"][0]
    assert torque["mj_max_nm"] == pytest.approx(-20.0, rel=1e-9)
    assert result.metrics["max_rel_torque_err"] < 1e-9
    params = result.details["muscle_params"][0]
    assert params["F0_rel_err"] == pytest.approx(0.0, abs=1e-12)
    assert params["L0_m"] == pytest.approx(0.4)
    assert result.details["unmapped_pose_coordinates_ignored"] == []


def test_opensim_offsets_are_reported_as_that_error(tmp_path):
    result = coupled_parity(
        write_tables(tmp_path, ma_offset=0.001, len_offset=0.003, torque_offset=-2.0)
    )
    assert result.metrics["hinge_median_abs_err_m"] == pytest.approx(0.001, abs=1e-12)
    assert result.metrics["hinge_max_abs_err_m"] == pytest.approx(0.001, abs=1e-12)
    assert result.metrics["median_abs_len_err_m"] == pytest.approx(0.003, abs=1e-12)
    assert result.metrics["max_rel_torque_err"] == pytest.approx(2.0 / 22.0)


def test_opensim_name_map_and_reference_jumps(tmp_path):
    bundle = write_tables(tmp_path, muscle="MUS", len_jump=0.01)
    result = fp.opensim_parity(
        mujoco.MjModel.from_xml_string(COUPLED),
        bundle,
        coordinate_map=COORD_MAP,
        name_map={"MUS": "mus"},
    )
    # The jump between q = 0.2 and 0.3 is the reference's own: both samples are excluded.
    assert result.metrics["n_reference_artifact_samples"] == 2
    assert result.metrics["hinge_max_abs_err_m"] < 1e-12
    assert result.details["groups"]["muscle:mus"]["n"] == len(ANGLES) - 2
    assert result.details["not_comparable"] == []


def test_opensim_reference_window_scores_against_compute_moment_arm(tmp_path):
    # In the window the reference length is not a path length: moment arms are
    # scored on moment_arm_m (5 mm off here) and lengths are dropped.
    bundle = write_tables(tmp_path, muscle="mus_r", len_offset=0.003)

    def run(hi: float) -> CheckResult:
        return fp.opensim_parity(
            mujoco.MjModel.from_xml_string(COUPLED),
            bundle,
            coordinate_map=COORD_MAP,
            name_map={"mus_r": "mus"},
            reference_windows=(
                fp.ReferenceWindow(r"^mus_r$", "knee_angle_{side}", -np.pi, hi, "t"),
            ),
        )

    result = run(-0.05)
    n_in = int((ANGLES < -0.05).sum())
    assert n_in == 5
    assert result.metrics["n_reference_window_samples"] == n_in
    assert result.metrics["n_reference_window_moment_arm_samples"] == n_in
    row = result.details["muscles"][0]
    assert row["n_reference_window"] == n_in
    assert row["max_abs_err_m"] == pytest.approx(0.005, abs=1e-12)
    assert row["median_abs_err_m"] < 1e-12  # the 6 samples outside are exact
    assert result.details["groups"]["hinge"]["n"] == len(ANGLES)
    assert result.metrics["median_abs_len_err_m"] == pytest.approx(0.003, abs=1e-12)
    assert result.metrics["max_rel_torque_err"] < 1e-9
    assert result.config["reference_windows"][0]["reason"] == "t"
    # The summed reference torque at q = 0 cannot leave a windowed muscle out.
    result = run(0.05)
    assert result.metrics["n_torque_samples_at_reference_artifacts"] == 1
    assert result.metrics["max_rel_torque_err"] is None


def test_opensim_recipe_sets_joints_without_following_couplings(tmp_path):
    # A recipe moves only q: dep stays at 0, so r = -0.02 instead of -(0.02 + 0.04 q).
    result = fp.opensim_parity(
        mujoco.MjModel.from_xml_string(COUPLED),
        write_tables(tmp_path),
        coordinate_map={"knee_angle_r": {"q": 1.0}},
        follow_couplings=False,
    )
    assert result.metrics["max_abs_err_m"] == pytest.approx(0.02, abs=1e-9)


def test_opensim_compliant_only_reference_torque_is_not_comparable(tmp_path):
    result = fp.opensim_parity(
        mujoco.MjModel.from_xml_string(COUPLED),
        write_tables(tmp_path, muscle_class="Thelen2003Muscle"),
        coordinate_map=COORD_MAP,
    )
    assert result.metrics["max_rel_torque_err"] is None
    assert [n["item"] for n in result.details["not_comparable"]] == ["isometric torque"]
    assert result.metrics["hinge_max_abs_err_m"] < 1e-12


def test_opensim_missing_tables_are_not_run(tmp_path):
    result = fp.opensim_parity(
        mujoco.MjModel.from_xml_string(COUPLED), OpenSimRefBundle(tmp_path / "absent")
    )
    assert result.status == "not_run"
    assert "moment_arms.csv" in result.reason


# --- scorecard ------------------------------------------------------------------------------


def test_scorecard_round_trips_through_json(tmp_path):
    check = fp.inertia_audit(two_arms())
    card = ParityScorecard(
        model_id="toy",
        model_source="test",
        model_digest=fp.model_digest(two_arms()),
        model_summary=fp.model_summary(two_arms()),
        git_sha="0" * 40,
        package_versions={"mujoco": mujoco.__version__},
        created_utc="2026-12-07T00:00:00+00:00",
        host="test",
        device="cpu",
        gated=False,
        checks=(
            check,
            CheckResult(
                name="x",
                status="not_run",
                reason="why",
                thresholds=(Threshold("m", 1.0, "<"),),
            ),
        ),
    )
    loaded = ParityScorecard.load(card.save(tmp_path / "card.json"))
    assert loaded == card
    assert loaded.check("x").reason == "why"
    assert fp.model_digest(two_arms()) != fp.model_digest(
        two_arms(lambda s: s.actuator("bic_l").gainprm.__setitem__(2, 1.0))
    )


@pytest.mark.parametrize(
    "edit",
    [
        lambda s: setattr(s.geom("forearm_geom_l"), "friction", [0.8, 0.005, 1e-4]),
        lambda s: setattr(s.geom("forearm_geom_l"), "condim", 4),
        lambda s: setattr(s.geom("forearm_geom_l"), "priority", 1),
        lambda s: setattr(s.option, "cone", int(mujoco.mjtCone.mjCONE_ELLIPTIC)),
        lambda s: setattr(s.option, "impratio", 10.0),
    ],
    ids=["friction", "condim", "priority", "cone", "impratio"],
)
def test_model_digest_covers_contact_parameters(edit):
    assert fp.model_digest(two_arms()) == fp.model_digest(two_arms())
    assert fp.model_digest(two_arms()) != fp.model_digest(two_arms(edit))


def test_callable_models_keep_their_own_solver():
    assert fp.training_solver("native") == fp.NATIVE_SOLVER
    assert fp.training_solver("v1") == fp.MIMIC_SOLVER
    assert fp.training_solver("v2") is None
    assert fp.training_solver("pkg.mod:build") is None


def test_model_digest_covers_equality_solref():
    def couple(solref: list[float] | None):
        def edit(s: mujoco.MjSpec) -> None:
            eq = s.add_equality(
                type=mujoco.mjtEq.mjEQ_JOINT, name1="elbow_l", name2="elbow_r"
            )
            if solref is not None:
                eq.solref = solref

        return edit

    assert fp.model_digest(two_arms(couple(None))) != fp.model_digest(
        two_arms(couple([0.0005, 1.0]))
    )
