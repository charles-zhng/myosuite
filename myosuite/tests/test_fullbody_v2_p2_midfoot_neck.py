"""P2.10 midfoot and neck passes: structure, mass, symmetry, arch mechanics, neck parity."""

from __future__ import annotations

import csv
import dataclasses
from collections import defaultdict

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import anatomy_midfoot_neck as amn
from myosuite.core.fullbody_v2.builder import enabled_passes
from myosuite.core.fullbody_v2.contacts import mirror_asymmetries
from myosuite.core.fullbody_v2.data import ligament_params as lp
from myosuite.core.fullbody_v2.data import neck_params as npar
from myosuite.core.fullbody_v2.data.midfoot_params import load_midfoot_params
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root, data_file
from myosuite.core.fullbody_v2.symmetry import check_symmetry

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BASE = FullbodyV2SpecConfig()
MIDFOOT = BASE
RIGID_FOOT = FullbodyV2SpecConfig(enable_midfoot=False)
NECK = FullbodyV2SpecConfig(enable_neck=True)
NECK_SOURCE_CLAVICLE = FullbodyV2SpecConfig(enable_neck=True, fix_clavicle_length=False)
"""The source neck model's clavicle: with ``fix_clavicle_length`` the clavicular and
scapular origins move with the lengthened bone (moment arms up to 6.6 mm off)."""


@pytest.fixture(scope="module")
def base() -> mujoco.MjModel:
    return build_fullbody_v2_spec(BASE).compile()


@pytest.fixture(scope="module")
def midfoot(base: mujoco.MjModel) -> mujoco.MjModel:
    return base


@pytest.fixture(scope="module")
def rigid_foot() -> mujoco.MjModel:
    return build_fullbody_v2_spec(RIGID_FOOT).compile()


@pytest.fixture(scope="module")
def neck() -> mujoco.MjModel:
    return build_fullbody_v2_spec(NECK).compile()


@pytest.fixture(scope="module")
def neck_source_clavicle() -> mujoco.MjModel:
    return build_fullbody_v2_spec(NECK_SOURCE_CLAVICLE).compile()


def _bodies(m: mujoco.MjModel) -> set[str]:
    return {m.body(i).name for i in range(m.nbody)}


# --------------------------------------------------------------------- config


def test_midfoot_is_on_by_default_and_the_neck_off(base: mujoco.MjModel) -> None:
    """The default has the midfoot joint and no neck; the rigid body skips the pass."""
    assert BASE.enable_midfoot and not BASE.enable_neck
    assert BASE.fix_toe_range and BASE.fix_windlass_pulley
    rigid = FullbodyV2SpecConfig.rigid()
    assert not rigid.enable_midfoot
    assert "anatomy_midfoot_neck" not in {e.module for e, _ in enabled_passes(rigid)}
    names = _bodies(base)
    assert "forefoot_r" in names and "cerv7" not in names and "neck" in names


def test_params_are_cited() -> None:
    p = load_midfoot_params()
    for c in (
        *p.joint_pos,
        *p.axis,
        *p.range,
        *p.rise_stiffness,
        p.rise_engage,
        p.plantar_stiffness,
        p.damping,
    ):
        assert c.citation and c.status in lp.STATUSES
    for c in npar.load_neck_data().records.values():
        assert c.citation and c.status in lp.STATUSES


@pytest.mark.parametrize("cfg", [MIDFOOT, NECK], ids=["midfoot", "neck"])
def test_pass_is_idempotent(cfg: FullbodyV2SpecConfig) -> None:
    spec = build_fullbody_v2_spec(cfg)
    before = spec.compile()
    after = amn.apply(spec, cfg).compile()
    assert (before.nbody, before.njnt, before.nu, before.neq, before.ngeom) == (
        after.nbody,
        after.njnt,
        after.nu,
        after.neq,
        after.ngeom,
    )


# -------------------------------------------------------------------- midfoot


def test_midfoot_structure(rigid_foot: mujoco.MjModel, midfoot: mujoco.MjModel) -> None:
    base = rigid_foot
    assert midfoot.nv == base.nv + 2 and midfoot.nu == base.nu
    assert midfoot.body_mass.sum() == pytest.approx(base.body_mass.sum(), abs=1e-9)
    for s in amn.SIDES:
        assert midfoot.body(
            midfoot.body_parentid[midfoot.body(f"toes_{s}").id]
        ).name == (amn.forefoot_body(s))
        mtp_b, mtp_m = base.joint(f"mtp_angle_{s}"), midfoot.joint(f"mtp_angle_{s}")
        np.testing.assert_array_equal(mtp_b.axis, mtp_m.axis)
        np.testing.assert_array_equal(mtp_b.range, mtp_m.range)
    check_symmetry(midfoot)
    assert mirror_asymmetries(build_fullbody_v2_spec(MIDFOOT)) == []


def test_midfoot_neutral_geometry_is_unchanged(
    rigid_foot: mujoco.MjModel, midfoot: mujoco.MjModel
) -> None:
    """At midfoot angle 0 every tendon (muscles, fascia) has the rigid foot's length and
    every site its world position: the split only moves where things attach."""
    base = rigid_foot
    db, dm = mujoco.MjData(base), mujoco.MjData(midfoot)
    mujoco.mj_forward(base, db)
    mujoco.mj_forward(midfoot, dm)
    for i in range(base.ntendon):
        t = midfoot.tendon(base.tendon(i).name).id
        assert dm.ten_length[t] == pytest.approx(db.ten_length[i], abs=1e-12)
    for i in range(base.nsite):
        j = midfoot.site(base.site(i).name).id
        np.testing.assert_allclose(dm.site_xpos[j], db.site_xpos[i], atol=1e-12)


def test_extrinsic_muscles_cross_the_midfoot(midfoot: mujoco.MjModel) -> None:
    """Muscles inserting distal to Chopart get a midfoot moment arm with the
    anatomical sign: tibialis anterior/posterior and peroneus longus raise the
    arch (positive), the toe extensors lower it."""
    d = mujoco.MjData(midfoot)
    mujoco.mj_forward(midfoot, d)
    dof = midfoot.jnt_dofadr[midfoot.joint(amn.midfoot_joint("r")).id]

    def arm(muscle: str) -> float:
        t = midfoot.actuator_trnid[midfoot.actuator(muscle).id, 0]
        return -float(amn.tendon_jacobian(midfoot, d, t)[dof])

    for m in ("tibpost_r", "perlong_r", "fhl_r", "fdl_r"):
        assert arm(m) > 0, m
    for m in ("edl_r", "ehl_r"):
        assert arm(m) < 0, m
    for m in ("soleus_r", "gasmed_r"):
        assert arm(m) == pytest.approx(0.0, abs=1e-12), m


def test_arch_springs_are_one_sided() -> None:
    """The hinge has no spring of its own: the dorsal element (non-negative polynomial)
    resists only arch rise past its engagement angle and the plantar ligament only
    flattening; the arch's measured response is in ``test_fullbody_v2_midfoot_arch.py``."""
    m = build_fullbody_v2_spec(MIDFOOT).compile()
    p = load_midfoot_params()
    a, b, c = (float(x.value) for x in p.rise_stiffness)
    kp, engage = float(p.plantar_stiffness.value), float(p.rise_engage.value)
    assert min(a, b, c, engage) >= 0.0
    d = mujoco.MjData(m)
    for s in amn.SIDES:
        j = m.joint(amn.midfoot_joint(s))
        rise = m.tendon(amn.rise_ligament(s)).id
        lig = m.tendon(amn.plantar_ligament(s)).id
        assert m.jnt_stiffness[j.id] == 0.0
        saved = (
            m.tendon_stiffness[[rise, lig]].copy(),
            m.tendon_stiffnesspoly[rise].copy(),
        )
        for theta in (-0.1, -0.02, 0.02, 0.1, 0.25):
            qfrc = []
            for on in (True, False):
                m.tendon_stiffness[[rise, lig]] = saved[0] if on else 0.0
                m.tendon_stiffnesspoly[rise] = saved[1] if on else 0.0
                d.qpos[:] = m.qpos0
                d.qpos[j.qposadr[0]] = theta
                mujoco.mj_fwdPosition(m, d)
                mujoco.mj_fwdVelocity(m, d)
                qfrc.append(float(d.qfrc_passive[j.dofadr[0]]))
            assert d.ten_length[rise] == pytest.approx(theta)
            assert d.ten_length[lig] == pytest.approx(-theta)
            x = max(theta - engage, 0.0)
            expected = kp * max(-theta, 0.0) - (a * x + b * x**2 + c * x**3)
            assert qfrc[0] - qfrc[1] == pytest.approx(expected, abs=1e-9)


def test_windlass_raises_the_arch(midfoot: mujoco.MjModel) -> None:
    heights = [
        amn.arch_state(midfoot, 0.0, mtp=-np.radians(a)).navicular_height
        for a in (0, 10, 20, 30)
    ]
    assert np.all(np.diff(heights) > 0)


def test_mutation_without_fascia_no_windlass_and_softer_arch() -> None:
    """Direct mechanical demonstration: zeroing the fascia strand removes the
    windlass rise and lowers the arch stiffness."""
    m = build_fullbody_v2_spec(MIDFOOT).compile()
    bw = m.body_mass.sum() * 9.81
    with_fascia = amn.arch_state(m, bw).navicular_height
    m.tendon_stiffness[m.tendon("lig_PF_r").id] = 0.0
    assert amn.arch_state(m, bw).navicular_height < with_fascia
    rise = (
        amn.arch_state(m, 0.0, mtp=-0.5).navicular_height
        - amn.arch_state(m, 0.0).navicular_height
    )
    assert abs(rise) < 1e-9


def test_midfoot_with_plantar_sensors_builds() -> None:
    cfg = dataclasses.replace(MIDFOOT, enable_jrf_sensors=True)
    m = build_fullbody_v2_spec(cfg).compile()
    assert m.sensor("plantar_met_medial_r").id >= 0


# ----------------------------------------------------------------------- neck


@pytest.mark.biomech_refs(npar.OSIM, npar.DERIVED)
def test_neck_data_regenerates_identically(tmp_path) -> None:
    npar.regenerate_neck_tables(out=tmp_path)
    for f in (npar.SKELETON_FILE, npar.MUSCLES_FILE, npar.POINTS_FILE):
        assert (tmp_path / f).read_text() == data_file(f).read_text()


def test_neck_shares_sum_to_one() -> None:
    d = npar.load_neck_data()
    for _coord, (axis, levels) in npar.COORDINATES.items():
        assert sum(d.share(lv, axis) for lv in levels) == pytest.approx(1.0, abs=3e-3)


def test_neck_structure(base: mujoco.MjModel, neck: mujoco.MjModel) -> None:
    assert neck.nv == base.nv + 24 and neck.nu == base.nu + 72
    assert neck.neq == base.neq + 18
    assert neck.body_mass.sum() == pytest.approx(base.body_mass.sum(), abs=1e-9)
    assert "neck" not in _bodies(neck)
    check_symmetry(neck)


def test_neck_coordinate_round_trip(neck: mujoco.MjModel) -> None:
    q = neck.qpos0.copy()
    coords = {"pitch2": 0.3, "roll2": -0.2, "yaw2": 0.1, "pitch1": 0.15}
    for j, v in amn.neck_pose(coords).items():
        q[neck.jnt_qposadr[neck.joint(j).id]] = v
    for c, v in coords.items():
        assert amn.neck_coordinate(neck, q, c) == pytest.approx(v, abs=1e-12)


@pytest.mark.biomech_refs(npar.DERIVED)
def test_neck_curves_match_the_source_defaults() -> None:
    """Every neck muscle uses the curve parameters the MuJoCo fit assumes."""
    with (biomech_refs_root() / npar.DERIVED / "muscle_params.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        assert float(r["ActiveForceLengthCurve.minimum_value"]) == 0.0
        assert float(r["ActiveForceLengthCurve.min_norm_active_fiber_length"]) == 0.4441
        assert float(r["FiberForceLengthCurve.strain_at_one_norm_force"]) == 0.7
    c = amn.fit_mujoco_curves()
    assert c.active_rmse < 0.06 and c.passive_rmse < 0.04


def _moment_arm_rows() -> dict:
    rows = defaultdict(list)
    with (biomech_refs_root() / npar.DERIVED / "moment_arms.csv").open() as f:
        for r in csv.DictReader(f):
            rows[(r["coordinate"], float(r["angle_rad"]))].append(r)
    return rows


def _act(src: str) -> str:
    return (
        amn.neck_muscle_name(src[:-2], "l")
        if src.endswith("_L")
        else amn.neck_muscle_name(src, "r")
    )


@pytest.mark.biomech_refs(npar.DERIVED)
def test_neck_moment_arms_match_opensim(neck_source_clavicle: mujoco.MjModel) -> None:
    """Every muscle about every coordinate, at five angles: the left side is the
    exact mirror of the right, which the source is only to 1.2 mm."""
    neck = neck_source_clavicle
    rows = _moment_arm_rows()
    d = mujoco.MjData(neck)
    errs = []
    for coord in npar.COORDINATES:
        angles = sorted(a for c, a in rows if c == coord)
        for angle in angles[:: len(angles) // 4]:
            d.qpos[:] = neck.qpos0
            for j, v in amn.neck_pose({coord: angle}).items():
                d.qpos[neck.jnt_qposadr[neck.joint(j).id]] = v
            mujoco.mj_forward(neck, d)
            v = amn.neck_coupling_vector(neck, coord)
            for r in rows[(coord, angle)]:
                t = neck.actuator_trnid[neck.actuator(_act(r["muscle"])).id, 0]
                ma = -float(amn.tendon_jacobian(neck, d, t) @ v)
                errs.append(abs(ma - float(r["moment_arm_fd_m"])))
    errs = np.array(errs)
    print("neck moment arms: median", np.median(errs), "max", errs.max())
    assert np.median(errs) < 1e-5 and errs.max() < 1.0e-3


def test_neck_holds_head_with_little_activation(neck: mujoco.MjModel) -> None:
    """Gravity about the neck at neutral needs only a few % activation: the
    least-squares activations that cancel it stay below 10%."""
    from scipy.optimize import lsq_linear  # noqa: PLC0415

    mus = amn.neck_muscles(neck)
    tid = neck.actuator_trnid[mus, 0]
    d = mujoco.MjData(neck)

    def forces(a: float) -> np.ndarray:
        d.act[:] = 0.0
        d.act[neck.actuator_actadr[mus]] = a
        mujoco.mj_forward(neck, d)
        return -d.actuator_force[mus].copy()

    f1, f0 = forces(1.0), forces(0.0)
    rows, rhs = [], []
    for coord in npar.COORDINATES:
        v = amn.neck_coupling_vector(neck, coord)
        r = np.array([-(amn.tendon_jacobian(neck, d, t) @ v) for t in tid])
        rows.append(r * (f1 - f0))
        rhs.append(float(d.qfrc_bias @ v) - float(d.qfrc_spring @ v) - r @ f0)
    a = np.array(rows)
    sol = lsq_linear(
        np.vstack([1e3 * a, np.eye(len(mus))]),
        np.r_[1e3 * np.array(rhs), np.zeros(len(mus))],
        bounds=(0, 1),
    )
    assert np.abs(a @ sol.x - rhs).max() < 1e-3
    assert sol.x.max() < 0.1
