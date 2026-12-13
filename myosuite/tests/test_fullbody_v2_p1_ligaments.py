"""P1.5 ligament pass: pull-only strands, passive moments, stability.

The passive joint-parameter pass is tested in ``test_fullbody_v2_p1_passive.py``.
"""

from __future__ import annotations

import csv
import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import ligaments as lg
from myosuite.core.fullbody_v2.data import ligament_params as lp
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root
from myosuite.core.fullbody_v2.symmetry import check_symmetry

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")

pytestmark = pytest.mark.tier2

BOTH = FullbodyV2SpecConfig.rigid(
    enable_v4_wraps=True, enable_ligaments=True, segment_passive_params=True
)
"""Both P1.5 passes on, on the build with the P1.4 wrapping pass (Rajagopal knee
centre), which the knee strands are transferred onto; the rigid body, whose
toe range and fascia the measurements here were taken on."""
BASE = dataclasses.replace(BOTH, enable_ligaments=False, segment_passive_params=False)
LIGS = dataclasses.replace(BASE, enable_ligaments=True)

ALL_SLACK = {"knee_angle_r": 2.09, "knee_angle_l": 2.09}
"""A pose with every enabled strand slack (the ACL_am is -0.9% at 120 deg)."""

ENABLED = {
    "knee": {"MCL_d", "MCL_s", "LCL", "ACL_am"},
    "hip": {"IFL_sup", "IFL_inf", "ISFL", "PFL"},
    "ankle": {"ATFL", "CFL", "PTFL", "TCL"},
    "foot": {"PF"},
    "shoulder": {"SGHL", "MGHL", "IGHL", "CHL"},
    "lumbar": set(),
}
"""Base names of the strands enabled per group (see each strand's disposition)."""

TAUT_AT_NEUTRAL = {"MCL_d", "MCL_s", "LCL"}
"""Strands whose source pre-strains them at full extension (Lenhart et al. 2015)."""

MAX_STRAIN = 0.20
"""Largest strain an enabled strand may reach inside the joint range (single-joint
sweeps). Ligament failure strains are about 0.2-0.3 or more (e.g. Butler et al. 1986
for the knee; Bigliani et al. 1992 for the IGHL)."""

SILDER_REL = "passive/silder2007_digitized_passive_moments_uhlrich2022.csv"
SILDER = biomech_refs_root() / SILDER_REL


def _base(name: str) -> str:
    return name[:-2] if name.endswith(("_r", "_l")) else name


@pytest.fixture(scope="module")
def models() -> dict[str, mujoco.MjModel]:
    return {
        "base": build_fullbody_v2_spec(BASE).compile(),
        "ligs": build_fullbody_v2_spec(LIGS).compile(),
        "default": build_fullbody_v2_spec(BOTH).compile(),
    }


# ------------------------------------------------------------------- dispositions


def test_every_strand_has_a_disposition() -> None:
    for s in lp.LIGAMENTS:
        assert len(s.disposition) > 40, s.name
        assert _base(s.name) in ENABLED[s.group] if s.enabled else True, s.name
    enabled = {(s.group, _base(s.name)) for s in lg.enabled_strands()}
    assert enabled == {(g, n) for g, names in ENABLED.items() for n in names}


def test_pass_adds_exactly_the_enabled_strands(models) -> None:
    m = models["ligs"]
    names = {m.tendon(t).name for t in range(m.ntendon)}
    for s in lp.LIGAMENTS:
        t = lg.tendon_name(s)
        if not s.enabled:
            assert s.tendon or t not in names, s.name
            continue
        tid = m.tendon(t).id
        np.testing.assert_allclose(
            m.tendon_lengthspring[tid], [0.0, s.slack_length.value]
        )
        a, b, c = lg.toe_polynomial(s)
        assert m.tendon_stiffness[tid] == pytest.approx(a)
        np.testing.assert_allclose(m.tendon_stiffnesspoly[tid], [b, c])
    base = models["base"]
    assert m.ntendon == base.ntendon + sum(not s.tendon for s in lg.enabled_strands())
    np.testing.assert_array_equal(m.jnt_range, base.jnt_range)
    np.testing.assert_array_equal(m.jnt_solref, base.jnt_solref)
    np.testing.assert_array_equal(m.jnt_solimp, base.jnt_solimp)
    np.testing.assert_array_equal(m.jnt_stiffness, 0.0)


def test_pass_is_idempotent() -> None:
    once = build_fullbody_v2_spec(LIGS)
    twice = lg.apply(build_fullbody_v2_spec(LIGS), LIGS)
    assert scaling.model_digest(once.compile()) == scaling.model_digest(twice.compile())


def test_pass_raises_on_missing_targets() -> None:
    spec = build_fullbody_v2_spec(BASE)
    spec.delete(spec.tendon("coracohum_ligament_l"))
    with pytest.raises(ValueError, match="coracohum_ligament_l"):
        lg.apply(spec, LIGS)


def test_symmetry_guard_passes(models) -> None:
    check_symmetry(models["default"])


# --------------------------------------------------------------------- toe region


def test_toe_polynomial_tracks_blankevoort() -> None:
    toe = [s for s in lg.enabled_strands() if s.toe is not None]
    assert {_base(s.name) for s in toe} == ENABLED["knee"]
    for s in toe:
        a, b, c = lg.toe_polynomial(s)
        assert min(a, b, c) >= 0.0, s.name
        slack, e_t = s.slack_length.value, s.toe.value
        k = s.stiffness.value * slack
        e = np.linspace(0.0, 2 * e_t, 101)
        x = e * slack
        fit = a * x + b * x**2 + c * x**3
        ref = lg.blankevoort_force(e, k, e_t)
        tol = 0.2 * ref + 0.02 * lg.blankevoort_force(np.array(e_t), k, e_t)
        assert np.all(np.abs(fit - ref) <= tol), s.name
        assert np.all(np.diff(fit) >= 0), s.name


# ---------------------------------------------------------------------- pull-only


def _ligament_qfrc(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    """Pull-only ligament generalized force from tendon lengths, computed here."""
    out = np.zeros(m.nv)
    for t in lg.ligament_tendon_ids(m):
        x = d.ten_length[t] - m.tendon_lengthspring[t, 1]
        if x <= 0:
            continue
        coef = np.r_[m.tendon_stiffness[t], m.tendon_stiffnesspoly[t]]
        adr, nnz = m.ten_J_rowadr[t], m.ten_J_rownnz[t]
        out[m.ten_J_colind[adr : adr + nnz]] -= (coef @ x ** np.arange(1, 4)) * (
            d.ten_J[adr : adr + nnz]
        )
    return out


def _sweep_poses(m: mujoco.MjModel, n: int = 9) -> list[dict[str, float]]:
    poses: list[dict[str, float]] = [{}]
    for s in lp.LIGAMENTS:
        for sw in s.sweeps:
            lo, hi = m.jnt_range[m.joint(sw.joint).id]
            poses += [{sw.joint: q} for q in np.linspace(lo, hi, n)]
    rng = np.random.default_rng(0)
    joints = sorted({sw.joint for s in lg.enabled_strands() for sw in s.sweeps})
    for _ in range(40):
        pose = {}
        for j in joints:
            lo, hi = m.jnt_range[m.joint(j).id]
            pose[j] = float(rng.uniform(lo, hi))
        poses.append(pose)
    return poses


def test_zero_force_below_slack_at_every_swept_pose(models) -> None:
    """MuJoCo's spring force equals the pull-only sum over taut strands only.

    The model has no joint springs and no other stiff tendons, so ``qfrc_spring``
    is the ligament force; any compressive force from a slack strand would make
    the two differ.
    """
    m = models["ligs"]
    d = mujoco.MjData(m)
    ids = lg.ligament_tendon_ids(m)
    others = [t for t in range(m.ntendon) if t not in ids]
    assert np.all(m.tendon_stiffness[others] == 0)
    n_slack_all = 0
    for pose in _sweep_poses(m):
        d.qpos[:] = lp.coupled_qpos(m, pose)
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(
            d.qfrc_spring, _ligament_qfrc(m, d), atol=1e-8, err_msg=str(pose)
        )
        slack = d.ten_length[ids] <= m.tendon_lengthspring[ids, 1]
        n_slack_all += bool(slack.all())
    # Under the slack length the strands carry no force at all.
    d.qpos[:] = lp.coupled_qpos(m, ALL_SLACK)
    mujoco.mj_forward(m, d)
    assert np.all(d.ten_length[ids] <= m.tendon_lengthspring[ids, 1]), (
        "every enabled strand should be slack with the knees fully flexed"
    )
    np.testing.assert_array_equal(d.qfrc_spring, 0.0)


# --------------------------------------------------------------------- mechanics


@pytest.fixture(scope="module")
def sanity(models) -> dict[tuple[str, str], lp.SweepResult]:
    return {
        (r.strand, r.joint): r
        for r in lp.ligament_geometry_sanity(models["ligs"], lg.enabled_strands(), n=31)
    }


def test_enabled_strands_slack_in_neutral(sanity) -> None:
    for (name, _), r in sanity.items():
        if _base(name) not in TAUT_AT_NEUTRAL:
            assert r.neutral_strain <= 1e-6, name


def test_enabled_strands_stay_below_failure_strain(sanity) -> None:
    for (name, joint), r in sanity.items():
        assert max(r.end_strain) < MAX_STRAIN, (name, joint, r.end_strain)
        assert (r.lengths / r.slack_length - 1).max() < MAX_STRAIN, (name, joint)


def test_enabled_strands_engage_in_an_anatomical_direction(models, sanity) -> None:
    """Each enabled strand restrains at least one anatomical range end."""
    for s in lg.enabled_strands():
        if _base(s.name) in ("MCL_d", "IGHL", "ACL_am"):
            continue
        ok = [
            sanity[(s.name, sw.joint)].taut_in_expected_direction
            for sw in s.sweeps
            if sw.tightens
        ]
        assert any(ok), s.name
    # The IGHL restrains external rotation in abduction, not at the side
    # (O'Connell et al. 1990).
    m = models["ligs"]
    d = mujoco.MjData(m)
    # The ACL anteromedial bundle is slack in extension and taut in flexion
    # (Girgis et al. 1975; Amis & Dawkins 1991).
    for side in ("r", "l"):
        acl = next(s for s in lg.enabled_strands() if s.name == f"ACL_am_{side}")
        knee = f"knee_angle_{side}"
        assert lp.strand_length_at(m, d, acl, {knee: 0.0}) < acl.slack_length.value
        assert (
            lp.strand_length_at(m, d, acl, {knee: np.pi / 3}) > acl.slack_length.value
        )
    for side in ("r", "l"):
        ighl = next(s for s in lg.enabled_strands() if s.name == f"IGHL_{side}")
        er = float(m.jnt_range[m.joint(f"shoulder_rot_{side}").id, 0])
        pose = {f"shoulder_rot_{side}": er}
        at_side = lp.strand_length_at(m, d, ighl, pose)
        abducted = lp.strand_length_at(
            m, d, ighl, {**pose, f"shoulder_elv_{side}": np.pi / 2}
        )
        assert at_side < ighl.slack_length.value < abducted


# ------------------------------------------------- joint parameters (P1.5 passive)


def test_ligament_pass_leaves_joint_parameters(models) -> None:
    """The passive joint parameters are their own pass (``test_fullbody_v2_p1_passive``)."""
    for field in ("dof_damping", "dof_armature"):
        np.testing.assert_array_equal(
            getattr(models["ligs"], field), getattr(models["base"], field)
        )


# ------------------------------------------------------------- passive moments


def _silder_rows() -> list[dict[str, str]]:
    with SILDER.open() as f:
        return list(csv.DictReader(f))


@pytest.mark.biomech_refs(SILDER_REL)
def test_passive_moment_against_silder(models) -> None:
    """Report-level comparison with the Silder et al. (2007) mean curves.

    The digitisation (Uhlrich et al. 2022) is unverified, so this gates only
    what the ligaments change: they add no moment inside Silder's mid-range and
    do not worsen the knee or ankle fit by more than 0.5 N m RMSE.
    """
    joint = {"hip": "hip_flexion_r", "knee": "knee_angle_r", "ankle": "ankle_angle_r"}
    rmse = {}
    for tag in ("base", "ligs"):
        m = models[tag]
        d = mujoco.MjData(m)
        err: dict[str, list[float]] = {k: [] for k in joint}
        for r in _silder_rows()[::4]:
            pose = {
                "hip_flexion_r": np.deg2rad(float(r["angle_col1_hip_flexion_deg"])),
                "knee_angle_r": np.deg2rad(float(r["angle_col3_knee_angle_deg"])),
                "ankle_angle_r": np.deg2rad(float(r["angle_col4_ankle_angle_deg"])),
            }
            mom = lg.passive_moment(m, d, joint[r["moment_joint"]], pose)
            err[r["moment_joint"]].append(mom["total"] - float(r["passive_moment_Nm"]))
        rmse[tag] = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in err.items()}
    for k in ("knee", "ankle"):
        assert rmse["ligs"][k] < rmse["base"][k] + 0.5, (k, rmse)
    assert rmse["ligs"]["hip"] == pytest.approx(rmse["base"]["hip"], abs=0.5), rmse
    m = models["ligs"]
    d = mujoco.MjData(m)
    # No knee angle has every knee strand slack (collaterals to ~55 deg, ACL_am
    # from ~30 deg), so the knee is not in this check.
    for jn, deg in (("hip_flexion_r", 10.0), ("ankle_angle_r", 0.0)):
        mid = lg.passive_moment(m, d, jn, {jn: np.deg2rad(deg)})
        assert mid["ligament"] == pytest.approx(0.0, abs=1e-9), jn


# ----------------------------------------------------------------- stability


@pytest.mark.slow
@pytest.mark.parametrize(
    ("integrator", "no_eulerdamp"),
    [("euler", False), ("euler", True), ("implicitfast", False), ("discrete", False)],
)
@pytest.mark.parametrize("excitation", ["none", "random"])
def test_stable_at_2ms(integrator: str, no_eulerdamp: bool, excitation: str) -> None:
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    spec = build_fullbody_v2_spec(BOTH)
    model = fp.solver_model(spec, integrator, 0.002, 8, 12, no_eulerdamp)
    stats = fp.rollout_stats(model, duration=5.0, excitation=excitation)
    assert stats["stable"], stats
    # The unmodified model reaches 0.24 rad (implicitfast, random excitation).
    assert stats["eq_resid_max_rad"] < 0.15, stats
