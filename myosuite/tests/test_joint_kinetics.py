# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``myosuite.biomechanics.joint_kinetics`` on synthetic data with known moment, power and
work, and the Camargo, Scherpereel and van der Zee readers' conventions on the real data
(``biomech_refs``)."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import emg_cohort as ec
from myosuite.biomechanics import joint_kinetics as jk
from myosuite.physics.joint_coupling import JointCouplings

pytestmark = pytest.mark.tier1

PHASE = np.linspace(0.0, 1.0, 101)

COUPLED_XML = """
<mujoco>
  <option gravity="0 0 -9.81" timestep="0.001"/>
  <worldbody>
    <body name="thigh" pos="0 0 1">
      <joint name="knee" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.05" mass="3"/>
      <body name="shank" pos="0 0 -0.4">
        <joint name="slide" type="slide" axis="1 0 0"/>
        <geom type="box" size="0.05 0.05 0.05" mass="1"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint joint1="slide" joint2="knee" polycoef="0 0.02 -0.03 0 0"/>
  </equality>
</mujoco>
"""

PENDULUM_XML = """
<mujoco>
  <option gravity="0 0 -9.81" timestep="0.0005" integrator="RK4"/>
  <worldbody>
    <body name="link" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0" armature="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 -0.3" size="0.03" mass="2"/>
      <body name="foot" pos="0.3 0 -0.3">
        <geom type="sphere" size="0.04" mass="0.5"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_stride_work_of_a_sine() -> None:
    """P = A sin(2 pi phase) over a stride T: +A T / pi and -A T / pi."""
    a, t = 2.0, 1.2
    pos, neg = jk.stride_work(a * np.sin(2 * np.pi * PHASE), t)
    assert pos == pytest.approx(a * t / np.pi, rel=1e-3)
    assert neg == pytest.approx(-a * t / np.pi, rel=1e-3)
    pos2, _ = jk.stride_work(
        np.stack([np.ones(101), 2 * np.ones(101)]), np.array([1.0, 0.5])
    )
    np.testing.assert_allclose(pos2, [1.0, 1.0])


def test_power_and_work_of_a_constant_moment() -> None:
    """A constant moment through an angle excursion does work moment x excursion."""
    t = 1.0
    theta = 0.3 * np.sin(2 * np.pi * PHASE)
    omega = 0.3 * 2 * np.pi * np.cos(2 * np.pi * PHASE) / t
    p = jk.joint_power(1.5 * np.ones(101), omega)
    pos, neg = jk.stride_work(p, t)
    # theta rises by 0.6 rad over the first and last quarters and falls by 0.6 in between.
    assert pos == pytest.approx(1.5 * 0.6, rel=2e-3)
    assert neg == pytest.approx(-1.5 * 0.6, rel=2e-3)
    assert theta.max() == pytest.approx(0.3)


def test_coordinate_basis_and_reduction() -> None:
    """The basis is d(slide)/d(knee) = c1 + 2 c2 q, and reduces forces by virtual work."""
    m = mujoco.MjModel.from_xml_string(COUPLED_XML)
    c = JointCouplings.from_model(m)
    q = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    g = jk.coordinate_basis(c, q, 0, m.nv)
    np.testing.assert_allclose(g[:, 0], 1.0)
    np.testing.assert_allclose(g[:, 1], 0.02 - 0.06 * q[:, 0])
    with pytest.raises(ValueError):
        jk.coordinate_basis(c, q, 1, m.nv)
    tau = np.array([[2.0, 10.0]] * 3)
    np.testing.assert_allclose((tau * g).sum(1), 2.0 + 10.0 * (0.02 - 0.06 * q[:, 0]))


def test_equality_force_drops_out_of_the_reduced_moment() -> None:
    """On the coupled model at rest under a knee torque, the constraint force has no reduced part."""
    m = mujoco.MjModel.from_xml_string(COUPLED_XML)
    d = mujoco.MjData(m)
    d.qpos[0] = 0.4
    d.qpos[1] = 0.02 * 0.4 - 0.03 * 0.16
    d.qfrc_applied[0] = 3.0
    mujoco.mj_forward(m, d)
    from myosuite.biomechanics.rollout_record import constraint_qfrc  # noqa: PLC0415

    eq = constraint_qfrc(m, d)["equality"]
    assert np.abs(eq).max() > 1e-3
    g = jk.coordinate_basis(JointCouplings.from_model(m), d.qpos[None], 0, m.nv)[0]
    assert abs(float(eq @ g)) < 1e-3 * np.abs(eq).max()


def _simulate_pendulum(force: np.ndarray, steps: int = 2000, every: int = 20):
    """Pendulum under a known joint torque and a known world force on ``foot``."""
    m = mujoco.MjModel.from_xml_string(PENDULUM_XML)
    d = mujoco.MjData(m)
    foot = m.body("foot").id
    qs, vs, taus, ws = [], [], [], []
    for k in range(steps):
        tt = k * m.opt.timestep
        tau = 2.0 * np.sin(2 * np.pi * 1.5 * tt)
        d.qfrc_applied[0] = tau
        d.xfrc_applied[foot, :3] = force
        mujoco.mj_step(m, d)
        if k % every == 0:
            qs.append(d.qpos.copy())
            vs.append(d.qvel.copy())
            tt1 = (k + 1) * m.opt.timestep
            taus.append(2.0 * np.sin(2 * np.pi * 1.5 * tt1))
            p = d.xipos[foot]
            ws.append(np.concatenate([force, np.cross(p, force)]))
    return (
        m,
        np.array(qs),
        np.array(vs),
        np.array(taus),
        np.array(ws),
        every * m.opt.timestep,
    )


def test_kinematic_inverse_dynamics_recovers_the_joint_torque() -> None:
    """Differentiated kinematics plus the known external wrench give back the applied torque."""
    f = np.array([0.0, 0.0, 15.0])
    m, q, v, tau, w, dt = _simulate_pendulum(f)
    est = jk.kinematic_inverse_dynamics(m, q, v, dt, {"foot": w})[:, 0]
    inner = slice(2, -2)
    err = est[inner] - tau[inner]
    assert np.sqrt(np.mean(err**2)) < 0.05 * np.sqrt(np.mean(tau**2))
    wrong = jk.kinematic_inverse_dynamics(m, q, v, dt, {"foot": -w})[:, 0]
    assert np.sqrt(np.mean((wrong[inner] - tau[inner]) ** 2)) > 0.5


def test_proximal_moment_about_the_hinge_is_the_joint_torque() -> None:
    """The subtree's Newton-Euler moment about the hinge, along its axis, is the applied torque."""
    f = np.array([0.0, 0.0, 15.0])
    m, q, v, tau, w, dt = _simulate_pendulum(f)
    anchor = np.tile([0.0, 0.0, 1.0], (len(q), 1))
    arm = m.dof_armature[0] * np.gradient(v[:, 0], dt)
    inner = slice(2, -2)
    for wr, ok in ((w, True), (-w, False)):
        est = jk.proximal_moment(m, q, dt, "link", anchor, {"foot": wr})[:, 1]
        err = np.sqrt(np.mean((est[inner] + arm[inner] - tau[inner]) ** 2))
        assert (err < 0.05 * np.sqrt(np.mean(tau**2))) == ok
    # about a point off the axis the moment changes by the lever of the joint force
    off = anchor + [0.1, 0.0, 0.0]
    a = jk.proximal_moment(m, q, dt, "link", anchor, {"foot": w})
    b = jk.proximal_moment(m, q, dt, "link", off, {"foot": w})
    assert np.abs(b - a)[inner].max() > 0.1


def _fake_rollout(t: np.ndarray) -> dict:
    """Two hinge dofs after a 6-dof root; three muscles, one an antagonist on dof a."""
    n = len(t)
    nv = 8
    dofs = ["root_vx", "root_vy", "root_vz", "root_wx", "root_wy", "root_wz", "a", "b"]
    qn = [
        "root_px",
        "root_py",
        "root_pz",
        "root_qw",
        "root_qx",
        "root_qy",
        "root_qz",
        "a",
        "b",
    ]
    force = np.stack([10 + 5 * np.sin(t), 4 * np.ones(n), 3 * np.ones(n)], 1)
    pairs = np.array([[0, 6], [1, 6], [2, 7]])
    arms = np.stack([0.05 * np.ones(n), -0.02 * np.ones(n), 0.01 * np.ones(n)], 1)
    qm = np.zeros((n, nv))
    for p, (i, j) in enumerate(pairs):
        qm[:, j] += arms[:, p] * force[:, i]
    z = np.zeros((n, nv))
    passive = z.copy()
    passive[:, 6] = -0.1
    return {"time": t, "dof_names": np.array(dofs), "qpos_names": np.array(qn),
            "qpos": np.zeros((n, 9)), "qvel": np.zeros((n, nv)), "moment_arm_index": pairs,
            "moment_arm": arms, "tendon_force": force, "qfrc_muscle": qm,
            "qfrc_passive": passive, "qfrc_limit": z, "qfrc_friction": z, "qfrc_equality": z,
            "joint_torque_internal": qm + passive, "joint_torque_net": qm + passive}  # fmt: skip


def test_coordinate_series_muscle_split() -> None:
    t = np.linspace(0, 2, 50)
    r = _fake_rollout(t)
    s = jk.coordinate_series(r, "a", None)
    np.testing.assert_allclose(s.moments["muscle"], s.muscle_torque.sum(1))
    np.testing.assert_allclose(s.moments["muscle_pos"], 0.05 * (10 + 5 * np.sin(t)))
    np.testing.assert_allclose(s.moments["muscle_neg"], -0.08)
    np.testing.assert_allclose(s.moments["net"], s.moments["muscle"] - 0.1)
    np.testing.assert_allclose(s.muscle_torque[:, 2], 0.0)
    cc = jk.cocontraction_summary(np.full(10, 2.0), np.full(10, -1.0), np.ones(10))
    assert cc["mean_total"] == pytest.approx(3.0) and cc[
        "mean_cancelled"
    ] == pytest.approx(2.0)
    assert cc["cci"] == pytest.approx(2 / 3) and cc[
        "total_over_needed"
    ] == pytest.approx(3.0)
    assert jk.share_explained(
        0.8 * s.moments["net"], s.moments["net"]
    ) == pytest.approx(0.8)


def test_score_kinetic_curve_known_shift() -> None:
    x = np.linspace(0, 100, 101)
    ref = -1.5 * np.exp(-0.5 * ((x - 50) / 8) ** 2)
    subjects = np.stack([ref * s for s in (0.9, 1.0, 1.1, 0.95, 1.05)])
    b = ec.band(subjects)
    f = (jk.Feature("pf", (20, 65), "min"),)
    same = jk.score_kinetic_curve(ref, b, f, 1.0)
    assert (
        same["r"] == pytest.approx(1.0)
        and same["rmse"] < 1e-12
        and same["in_band"] == 1.0
    )
    late = jk.score_kinetic_curve(np.roll(ref, 5), b, f, 1.0)
    assert late["lag_pct"] == pytest.approx(5.0)
    assert late["features"]["pf"]["d_pct"] == pytest.approx(5.0)
    assert late["features"]["pf"]["d_ms"] == pytest.approx(50.0)
    weak = jk.score_kinetic_curve(0.5 * ref, b, f)
    assert weak["features"]["pf"]["d_value"] == pytest.approx(0.75)
    assert weak["rmse_frac_peak"] == pytest.approx(
        np.sqrt(np.mean((0.5 * ref[:-1]) ** 2)) / 1.5
    )
    loo = jk.leave_one_out_kinetics(subjects, f)
    assert len(loo) == 5 and all(s["r"] == pytest.approx(1.0) for s in loo)
    assert set(jk.ceiling_summary(loo)["features"]) == {"pf"}


def test_subject_means_skip_nan_cycles_and_lowpass() -> None:
    mom = np.ones((4, 101, 1))
    mom[1] = 3.0
    mom[2, 10] = np.nan
    kc = jk.KineticCycles("x", np.array(["s1", "s1", "s2", "s2"]), ("ankle_angle",), mom,
                          mom, mom, np.ones(4), np.ones(4))  # fmt: skip
    means, subs = kc.subject_means("moment", "ankle_angle")
    assert list(subs) == ["s1", "s2"]
    np.testing.assert_allclose(means[:, 0], [2.0, 1.0])
    t = np.arange(0, 10, 0.02)
    slow, fast = np.sin(2 * np.pi * 1.0 * t), np.sin(2 * np.pi * 20.0 * t)
    y = jk.lowpass(slow + fast, 50.0, 6.0)
    assert np.abs(y - slow)[50:-50].max() < 0.05


# --------------------------------------------------------------------------- real data


def _refs():
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415

    return biomech_refs_root()


@pytest.mark.biomech_refs(
    "gait/camargo2021/AB06/treadmill/treadmill_08_01_speed125/id_data.csv"
)
def test_camargo_conventions() -> None:
    """AB06 at 1.25 m/s: plantarflexor moment negative (about -1.9 N m/kg late in stance),
    push-off power positive (2-5 W/kg), knee flexion positive after the sign change with a
    knee flexor (positive) moment and power absorption in terminal swing. (AB06's knee
    moment stays flexor through most of stance, unlike the population data.)"""
    from myosuite.integrations import camargo2021  # noqa: PLC0415

    root = camargo2021.dataset_root(_refs())
    mass = camargo2021.subject_mass(root, "AB06")
    assert mass == pytest.approx(74.84)
    kc = camargo2021.read_kinetic_cycles(
        root / "AB06/treadmill/treadmill_08_01_speed125", "AB06", mass, 1.25)  # fmt: skip
    assert len(kc.subject) >= 20 and 0.9 < kc.stride_s.mean() < 1.3
    ank = kc.channel("moment", "ankle_angle").mean(0)
    v, pct = jk.feature_value(ank, jk.MOMENT_FEATURES["ankle_angle"][0])
    assert -2.2 < v < -1.2 and 40 <= pct <= 60
    p, ppct = jk.feature_value(kc.channel("power", "ankle_angle").mean(0),
                               jk.POWER_FEATURES["ankle_angle"][0])  # fmt: skip
    assert 2.0 < p < 5.0 and 45 <= ppct <= 65
    knee = kc.channel("angle", "knee_angle").mean(0)
    assert knee.max() > 50 and knee.argmax() > 60
    assert kc.channel("moment", "knee_angle").mean(0)[88:].min() > 0.2
    k4, _ = jk.feature_value(
        kc.channel("power", "knee_angle").mean(0), jk.POWER_FEATURES["knee_angle"][1]
    )
    assert k4 < -0.5
    assert np.isfinite(kc.channel("moment", "lumbar_extension")).all()


@pytest.mark.biomech_refs(
    "gait/scherpereel2023/data/AB01/normal_walk_1_1-2/AB01_normal_walk_1_1-2_moment_filt.csv"
)
def test_scherpereel_conventions() -> None:
    """Treadmill 1.2 m/s, left leg: N m/kg moments (plantarflexor peak -1.2 to -2.0), powers
    in W/kg with a positive push-off peak, knee flexion positive; hip rotation is NaN."""
    from myosuite.integrations import scherpereel2023  # noqa: PLC0415

    root = scherpereel2023.dataset_root(_refs())
    kc = scherpereel2023.read_subject(root, "AB01", "normal_walk_1_1-2")
    assert kc is not None and len(kc.subject) >= 10
    assert scherpereel2023.task_speed("normal_walk_1_1-2") == pytest.approx(1.2)
    v, pct = jk.feature_value(kc.channel("moment", "ankle_angle").mean(0),
                              jk.MOMENT_FEATURES["ankle_angle"][0])  # fmt: skip
    assert -2.0 < v < -1.2 and 40 <= pct <= 62
    p, _ = jk.feature_value(
        kc.channel("power", "ankle_angle").mean(0), jk.POWER_FEATURES["ankle_angle"][0]
    )
    assert 1.5 < p < 5.0
    assert kc.channel("angle", "knee_angle").mean(0).max() > 50
    assert np.isnan(kc.channel("moment", "hip_rotation")).all()


@pytest.mark.biomech_refs("gait/vanderzee2022/five_strides/p1_5StridesData.mat")
def test_vanderzee_conventions() -> None:
    """Each power column is moment x d(angle)/dt (so each moment shares its angle's sign);
    the reader returns plantarflexor-negative ankle moments, knee flexion positive and a
    negative (abductor) hip frontal moment in stance."""
    from myosuite.integrations import vanderzee2022 as vz  # noqa: PLC0415

    root = vz.dataset_root(_refs())
    assert vz.preferred_trials(root, 1.25) == [20, 21, 22]
    assert vz.preferred_trials(root, 1.03) == [8]
    data = vz.load_subject(root, 1)
    lm = data[19].Link_Model_Based
    for stem, col in (("hip", 0), ("kne", 0), ("ank", 0), ("hip", 1)):
        ang = np.radians(np.asarray(getattr(lm, f"r_{stem}_angle"), float)[:, col])
        mom = np.asarray(getattr(lm, f"r_{stem}_moment"), float)[:, col]
        pw = np.asarray(getattr(lm, f"r_{stem}_power"), float)[:, col]
        assert np.corrcoef(mom * np.gradient(ang, 1 / vz.MARKER_HZ), pw)[0, 1] > 0.9, (
            stem
        )
    kc = vz.read_trials(root, [20, 21, 22], subjects=[1, 2])
    assert set(kc.subject.tolist()) == {"p1", "p2"} and len(kc.subject) >= 8
    v, pct = jk.feature_value(kc.channel("moment", "ankle_angle").mean(0),
                              jk.MOMENT_FEATURES["ankle_angle"][0])  # fmt: skip
    assert -2.1 < v < -1.2 and 40 <= pct <= 62
    assert kc.channel("angle", "knee_angle").mean(0).max() > 50
    assert kc.channel("moment", "hip_adduction").mean(0)[5:50].mean() < -0.2
    p, _ = jk.feature_value(
        kc.channel("power", "ankle_angle").mean(0), jk.POWER_FEATURES["ankle_angle"][0]
    )
    assert 2.0 < p < 5.5
