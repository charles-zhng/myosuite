"""P3.14 scapula_glide pass (research prototype): structure, rhythm equivalence, stability.

The module-level ``*_spec`` callables build the variants for
``scripts/verify_fullbody_biomech.py --model myosuite.tests.test_fullbody_v2_p3_scapula:<name>``.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import passive_params as pp
from myosuite.core.fullbody_v2 import scapula_glide as sg
from myosuite.core.fullbody_v2.data.ligament_params import STATUSES
from myosuite.core.fullbody_v2.data.scapula_params import load_scapula_params
from myosuite.core.fullbody_v2.symmetry import check_symmetry
from myosuite.tests.support.fullbody_v2_fixes import ANATOMY_FIXES, OLD_CALIBRATION

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")
coupling = pytest.importorskip("myo_sim.physics.joint_coupling")

pytestmark = pytest.mark.tier2

DEFAULT = FullbodyV2SpecConfig()
assert not DEFAULT.enable_scapula_glide
assert DEFAULT.scapula_glide_mode == "spring"
assert DEFAULT.scapula_thorax_constraint == "contact"
assert DEFAULT.segment_passive_params and DEFAULT.enable_ligaments
GLIDE = dataclasses.replace(DEFAULT, enable_scapula_glide=True)


def variant(mode: str, kind: str = "contact", **kw) -> FullbodyV2SpecConfig:
    """The default config with scapula_glide on in *mode* / *kind*."""
    return dataclasses.replace(
        GLIDE, scapula_glide_mode=mode, scapula_thorax_constraint=kind, **kw
    )


def coupled_spec() -> mujoco.MjSpec:
    """Rhythm-following configuration (verify CLI callable)."""
    return build_fullbody_v2_spec(variant("coupled"))


def spring_contact_spec() -> mujoco.MjSpec:
    """Freed girdle, rhythm springs, scapulothoracic contact (verify CLI callable)."""
    return build_fullbody_v2_spec(variant("spring", "contact"))


def free_tendon_spec() -> mujoco.MjSpec:
    """Freed girdle on the bilateral tendon spheres (verify CLI callable)."""
    return build_fullbody_v2_spec(variant("free", "tendon"))


@pytest.fixture(scope="module")
def default_model() -> mujoco.MjModel:
    return build_fullbody_v2_spec(DEFAULT).compile()


@pytest.fixture(scope="module")
def coupled_model() -> mujoco.MjModel:
    return coupled_spec().compile()


@pytest.fixture(scope="module")
def spring_model() -> mujoco.MjModel:
    return spring_contact_spec().compile()


def random_coupled_poses(model: mujoco.MjModel, n: int, seed: int = 0) -> np.ndarray:
    """*n* poses with the independent hinges uniform in range, couplings projected."""
    from myosuite.biomechanics.fullbody_parity import independent_joints  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    c = coupling.JointCouplings.from_model(model)
    q = np.tile(model.qpos0, (n, 1))
    for j in independent_joints(model, c):
        if model.jnt_limited[j]:
            lo, hi = model.jnt_range[j]
            q[:, model.jnt_qposadr[j]] = rng.uniform(lo, hi, n)
    coupling.project_joint_couplings(c, q)
    return q


def girdle_rhythm_pose(
    model: mujoco.MjModel, q: np.ndarray, coef: dict[str, dict[str, float]]
) -> np.ndarray:
    """*q* with every freed girdle joint (and its phantom) on the MoBL rhythm."""
    q = q.copy()
    for side in sg.SIDES:
        elv = q[model.joint(f"{sg.MASTER}_{side}").qposadr[0]]
        for g, u in sg.GIRDLE:
            q[model.joint(f"{g}_{side}").qposadr[0]] = coef[side][g] * elv
            q[model.joint(f"{u}_{side}").qposadr[0]] = -coef[side][g] * elv
    return q


def test_params_are_cited() -> None:
    p = load_scapula_params()
    records = [
        *p.landmarks.values(),
        p.ellipsoid_center,
        p.ellipsoid_radii,
        p.free_range_margin,
        p.rhythm_stiffness,
    ]
    for r in records:
        assert r.status in STATUSES and r.citation and r.note
    assert set(p.contact_landmarks) <= set(p.landmarks)


def test_landmarks_follow_their_mesh_rule(default_model: mujoco.MjModel) -> None:
    m, g = default_model, default_model.geom("scapula_r").id
    mesh = int(m.geom_dataid[g])
    v = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, m.geom_quat[g])
    v = v @ rot.reshape(3, 3).T + m.geom_pos[g]
    p = load_scapula_params()
    band = v[(v[:, 1] > -0.03) & (v[:, 1] < -0.01)]
    acr = v[(v[:, 2] > -0.03) & (v[:, 1] > -0.03)]
    expected = {
        "AI": v[np.argmin(v[:, 1])],
        "TS": band[np.argmin(band[:, 2])],
        "AA": acr[np.argmin(acr[:, 0] - 0.5 * acr[:, 2])],
    }
    for name, point in expected.items():
        np.testing.assert_allclose(p.landmark(name), point, atol=1e-6)


def test_coupled_mode_retargets_only_the_phantom_equalities(
    default_model: mujoco.MjModel, coupled_model: mujoco.MjModel
) -> None:
    a, b = default_model, coupled_model
    assert (a.nq, a.nv, a.neq, a.ntendon, a.ngeom) == (
        b.nq,
        b.nv,
        b.neq,
        b.ntendon,
        b.ngeom,
    )
    changed = set()
    for e in range(a.neq):
        if (a.eq_obj2id[e], *a.eq_data[e]) != (b.eq_obj2id[e], *b.eq_data[e]):
            changed.add(a.joint(int(a.eq_obj1id[e])).name)
    assert changed == {f"{u}_{s}" for _, u in sg.GIRDLE for s in sg.SIDES}
    for s in sg.SIDES:
        for g, u in sg.GIRDLE:
            e = next(
                i for i in range(b.neq) if b.eq_obj1id[i] == b.joint(f"{u}_{s}").id
            )
            assert b.eq_obj2id[e] == b.joint(f"{g}_{s}").id
            np.testing.assert_array_equal(b.eq_data[e, :5], [0, -1, 0, 0, 0])


def test_coupled_mode_is_kinematically_the_default(
    default_model: mujoco.MjModel, coupled_model: mujoco.MjModel
) -> None:
    qa = random_coupled_poses(default_model, 64)
    qb = random_coupled_poses(coupled_model, 64)
    np.testing.assert_allclose(qa, qb, atol=1e-12)
    da, db = mujoco.MjData(default_model), mujoco.MjData(coupled_model)
    for q in qa:
        for m, d in ((default_model, da), (coupled_model, db)):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_tendon(m, d)
        np.testing.assert_allclose(da.site_xpos, db.site_xpos, atol=1e-12)
        np.testing.assert_allclose(da.ten_length, db.ten_length, atol=1e-12)


@pytest.mark.parametrize("kind", ["contact", "tendon", "none"])
def test_freed_girdle_on_the_rhythm_reproduces_the_default(
    default_model: mujoco.MjModel, kind: str
) -> None:
    m = build_fullbody_v2_spec(variant("free", kind)).compile()
    assert (m.nq, m.nv, m.nu) == (default_model.nq, default_model.nv, default_model.nu)
    spec0 = build_fullbody_v2_spec(DEFAULT)
    coef = {s: sg.rhythm_coefficients(spec0, s) for s in sg.SIDES}
    da, db = mujoco.MjData(default_model), mujoco.MjData(m)
    ten = [default_model.tendon(t).name for t in range(default_model.ntendon)]
    tb = np.array([m.tendon(n).id for n in ten])
    for q in random_coupled_poses(default_model, 32, seed=1):
        da.qpos[:] = q
        db.qpos[:] = girdle_rhythm_pose(m, q, coef)
        for mm, d in ((default_model, da), (m, db)):
            mujoco.mj_kinematics(mm, d)
            mujoco.mj_comPos(mm, d)
            mujoco.mj_tendon(mm, d)
        np.testing.assert_allclose(db.ten_length[tb], da.ten_length, atol=1e-12)


def test_freed_girdle_structure(spring_model: mujoco.MjModel) -> None:
    m = spring_model
    dep = pp.dependent_joints(m)
    p = load_scapula_params()
    spec0 = build_fullbody_v2_spec(DEFAULT)
    for s in sg.SIDES:
        coef = sg.rhythm_coefficients(spec0, s)
        for g, u in sg.GIRDLE:
            gj, uj = m.joint(f"{g}_{s}"), m.joint(f"{u}_{s}")
            assert gj.id not in dep and uj.id in dep
            lo, hi = sorted(coef[g] * np.array(sg.MASTER_RANGE))
            margin = p.free_range_margin.value
            np.testing.assert_allclose(gj.range, [lo - margin, hi + margin])
            np.testing.assert_allclose(uj.range, [-hi - margin, -lo + margin])
            # passive_params now treats the girdle joint as independent
            assert m.dof_damping[gj.dofadr[0]] > 0 and m.dof_damping[uj.dofadr[0]] == 0
            assert gj.name in pp.limit_joints(m)
            t = m.tendon(sg.PREFIX + gj.name)
            assert m.tendon_stiffness[t.id] == p.rhythm_stiffness.value
            adr = m.tendon_adr[t.id]
            np.testing.assert_allclose(m.wrap_prm[adr : adr + 2], [1.0, -coef[g]])


def test_contact_spheres_touch_the_ellipsoid_at_rest(
    spring_model: mujoco.MjModel,
) -> None:
    m = spring_model
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    p = load_scapula_params()
    for s in sg.SIDES:
        gaps = sg.thorax_gaps(m, d, s)
        for lm in p.contact_landmarks:
            radius = m.geom_size[m.geom(sg.PREFIX + f"{lm}_{s}").id, 0]
            assert gaps[lm] == pytest.approx(radius, abs=1e-9)
        assert m.pair(sg.PREFIX + f"TS_{s}").dim == 1


def test_tendon_constraint_holds_rest_distance() -> None:
    m = free_tendon_spec().compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rows = d.efc_type[: d.nefc] == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    ids = {
        m.equality(sg.PREFIX + f"{lm}_{s}").id for lm in ("TS", "AI") for s in sg.SIDES
    }
    mine = np.isin(d.efc_id[: d.nefc], list(ids)) & rows
    assert mine.sum() == 4
    np.testing.assert_allclose(d.efc_pos[: d.nefc][mine], 0.0, atol=1e-12)


@pytest.mark.parametrize("mode,kind", [("spring", "contact"), ("free", "tendon")])
def test_symmetric(mode: str, kind: str) -> None:
    check_symmetry(build_fullbody_v2_spec(variant(mode, kind)).compile())


def test_idempotent() -> None:
    cfg = variant("spring", "contact")
    once = build_fullbody_v2_spec(cfg)
    twice = sg.apply(once.copy(), cfg)
    assert scaling.model_digest(once.compile()) == scaling.model_digest(twice.compile())


def test_unknown_mode_raises() -> None:
    spec = build_fullbody_v2_spec(DEFAULT)
    with pytest.raises(ValueError, match="scapula_glide_mode"):
        sg.apply(spec, dataclasses.replace(GLIDE, scapula_glide_mode="bogus"))


def test_isb_angles_of_the_rhythm(coupled_model: mujoco.MjModel) -> None:
    """MoBL rhythm in ISB angles (Y-X'-Z''), pinned: upward rotation grows ~1/3 deg per deg."""
    m, d = coupled_model, mujoco.MjData(coupled_model)
    c = coupling.JointCouplings.from_model(m)
    out = []
    for elv in np.radians([0.0, 90.0]):
        q = m.qpos0.copy()
        q[m.joint("shoulder_elv_r").qposadr[0]] = elv
        coupling.project_joint_couplings(c, q)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        out.append(sg.isb_scapula_angles(sg.landmarks_in_torso(m, d, "r")))
    np.testing.assert_allclose(out[0], [22.14, 12.09, -15.08], atol=0.01)
    np.testing.assert_allclose(out[1], [24.21, 41.50, 9.25], atol=0.01)


LUDEWIG_ELEVATIONS = np.array([30.0, 60.0, 90.0, 120.0])
"""Humerothoracic elevations [deg] at which the rhythm is scored."""

RHYTHM_RMSE = (12.0, 3.5, 6.4)
"""Measured RMSE [deg] of the MoBL-ARMS rhythm (our ISB landmarks, scapular
plane) against the Ludewig 2009 plane-mean ranges: internal rotation, upward
rotation, posterior tilt. Pinned as measured, not a target (the plan's < 5 deg
holds for upward rotation only; most of the IR error is a constant offset)."""


def test_rhythm_against_ludewig(coupled_model: mujoco.MjModel) -> None:
    ref = load_scapula_params().reference["ludewig2009_range"]["value"]
    target = np.stack(
        [np.interp(LUDEWIG_ELEVATIONS, [15.0, 120.0], r) for r in ref], axis=1
    )
    m, d = coupled_model, mujoco.MjData(coupled_model)
    c = coupling.JointCouplings.from_model(m)
    plane = 0.62  # elv_angle of the scapular plane (40 deg anterior to coronal)
    got = []
    for elv in np.radians(LUDEWIG_ELEVATIONS):
        q = m.qpos0.copy()
        q[m.joint("shoulder_elv_r").qposadr[0]] = elv
        q[m.joint("elv_angle_r").qposadr[0]] = plane
        coupling.project_joint_couplings(c, q)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        got.append(sg.isb_scapula_angles(sg.landmarks_in_torso(m, d, "r")))
    rmse = np.sqrt(((np.array(got) - target) ** 2).mean(axis=0))
    np.testing.assert_allclose(rmse, RHYTHM_RMSE, atol=0.15)


def test_ellipsoid_gap() -> None:
    c, r = np.zeros(3), np.array([0.1, 0.2, 0.3])
    assert sg.ellipsoid_gap(np.array([0.15, 0, 0]), c, r) == pytest.approx(0.05)
    assert sg.ellipsoid_gap(np.array([0, 0, 0.5]), c, r) == pytest.approx(0.2)
    assert sg.ellipsoid_gap(np.array([0.05, 0, 0]), c, r) == pytest.approx(-0.05)
    p = np.array([0.2, 0.3, 0.1])
    gap = sg.ellipsoid_gap(p, c, r)
    # brute force over the surface
    u, v = np.meshgrid(np.linspace(0, np.pi, 801), np.linspace(0, 2 * np.pi, 1601))
    s = np.stack([np.sin(u) * np.cos(v), np.sin(u) * np.sin(v), np.cos(u)], -1) * r
    assert gap == pytest.approx(np.linalg.norm(s - p, axis=-1).min(), abs=2e-4)


DEFAULT_LOOP_RESIDUAL = pytest.mark.xfail(
    strict=True,
    reason="on the default body the girdle loop residual under discrete is 1.990e-5 "
    "(spring/contact) and 1.342e-5 (free/tendon) against 1e-5 (solver precision) in "
    "the 1 s drop; before 2026-12-16 9.14e-6 and 1.264e-5. Measured without "
    "fix_trunk_mass 1.16e-5 and 1.40e-5, without fix_toe_axis 1.22e-5 and 1.10e-5 "
    "(peak joint speed 35.5 rad/s, 32.6 before)",
)


def _drop_cases() -> list:
    cases = []
    for anatomy in (False, True):
        for mode, kind in (("spring", "contact"), ("free", "tendon")):
            for integrator in ("discrete", "euler", "implicitfast"):
                body = "default" if anatomy else "without_fixes"
                bad = anatomy and integrator == "discrete"
                cases.append(
                    pytest.param(
                        anatomy,
                        mode,
                        kind,
                        integrator,
                        marks=DEFAULT_LOOP_RESIDUAL if bad else (),
                        id=f"{body}-{mode}-{kind}-{integrator}",
                    )  # fmt: skip
                )
    return cases


@pytest.mark.parametrize(("anatomy", "mode", "kind", "integrator"), _drop_cases())
def test_passive_drop_is_stable(
    anatomy: bool, mode: str, kind: str, integrator: str
) -> None:
    """1 s passive drop from 5 cm; the 5 s, random-excitation runs are in the report.

    The loop residual ``girdle + undo`` is bounded by how the integrator treats
    the freed girdle joints' damping. ``discrete`` puts it inside the constraint
    solve, so the residual stays at solver precision. ``euler`` and
    ``implicitfast`` apply it implicitly after the solve. Each step, that changes
    the loop velocity by ``delta = h ((M + h D)^-1 M - I) qacc`` (the undo joints
    have no damping). The equality pulls the residual back as a critically damped
    system with time constant ``tau = 2 h`` (``refsafe``). Its impulse response
    ``t exp(-t / tau)`` integrates to ``tau^2``, so ``|loop| <= 4 h max|delta|``.
    The margin of 1.25 covers the discrete-time response. A recursion of that
    model reproduces the measured residual to 1 % (report).
    """
    cfg = variant(mode, kind, integrator=integrator)
    if not anatomy:
        off = dict.fromkeys(ANATOMY_FIXES, False)
        cfg = dataclasses.replace(cfg, **off, strength_calibration=OLD_CALIBRATION)
    m = build_fullbody_v2_spec(cfg).compile()
    d = mujoco.MjData(m)
    q = m.qpos0.copy()
    q[2] += 0.05
    coupling.project_joint_couplings(coupling.JointCouplings.from_model(m), q)
    d.qpos[:] = q
    h = m.opt.timestep
    peak = loop = defect = 0.0
    joints = [
        (m.joint(f"{a}_{s}"), m.joint(f"{b}_{s}"))
        for a, b in sg.GIRDLE
        for s in sg.SIDES
    ]
    g = [ja.qposadr[0] for ja, _ in joints]
    u = [jb.qposadr[0] for _, jb in joints]
    gv = [ja.dofadr[0] for ja, _ in joints]
    uv = [jb.dofadr[0] for _, jb in joints]
    full = np.zeros((m.nv, m.nv))
    hd = h * np.diag(m.dof_damping)
    for _ in range(int(1.0 / h)):
        mujoco.mj_step(m, d)
        peak = max(peak, float(np.abs(d.qvel).max()))
        loop = max(loop, float(np.abs(d.qpos[g] + d.qpos[u]).max()))
        if integrator != "discrete":
            # M and qacc of the step just taken
            mujoco.mj_fullM(m, d, full)
            dacc = np.linalg.solve(full + hd, full @ d.qacc) - d.qacc
            defect = max(defect, float(np.abs(h * (dacc[gv] + dacc[uv])).max()))
    assert np.isfinite(d.qpos).all() and peak < 50.0
    if integrator == "discrete":
        assert loop < 1e-5
    else:
        assert loop < 1.25 * 4.0 * h * defect
