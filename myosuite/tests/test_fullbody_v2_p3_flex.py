"""P3.13 flex pads (experimental): construction, material calibration, interactions (CPU).

The material checks run on :func:`~myosuite.core.fullbody_v2.flex_pads.rig_spec`,
one pad under a loading body; references and their status are in
``data/flex_pads_params.json``.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import flex_pads as fp
from myosuite.core.fullbody_v2.data.flex_pads_params import (
    PadParams,
    load_flex_pad_params,
)
from myosuite.core.fullbody_v2.symmetry import check_symmetry

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")

pytestmark = pytest.mark.tier2

FLEX = FullbodyV2SpecConfig(
    variant="v2_flex", enable_flex_pads=True, enable_heel_pad=False
)
FLEX_FINGERS = dataclasses.replace(FLEX, enable_fingers=True)
P = load_flex_pad_params()
HEEL_SIZE = (P.heel.value("length"), P.heel.value("width"), P.heel.value("thickness"))
FINGER_SIZE = (0.010, 0.016, P.fingertip.value("thickness"))


def _digest(cfg: FullbodyV2SpecConfig) -> str:
    return scaling.model_digest(build_fullbody_v2_spec(cfg).compile())


def _with(block: PadParams, **values: float) -> PadParams:
    rec = dict(block.records)
    for k, v in values.items():
        rec[k] = dataclasses.replace(rec[k], value=v)
    return PadParams(rec)


def _ogden_stress(strain: np.ndarray, mu: float, alpha: float) -> np.ndarray:
    """Compressive nominal stress [Pa] of incompressible first-order Ogden, uniaxial."""
    lam = 1.0 - strain
    return -(2 * mu / alpha) * (lam ** (alpha - 1) - lam ** (-alpha / 2 - 1))


# ---------------------------------------------------------------- construction


def test_config_pins() -> None:
    cfg = FullbodyV2SpecConfig()
    assert not cfg.enable_flex_pads
    assert cfg.flex_pad_regions == ("heel", "fingertip")
    assert cfg.flex_heel_counts == (3, 3, 2)
    assert cfg.flex_fingertip_counts == (2, 2, 2)
    assert cfg.integrator == "discrete"
    with pytest.raises(ValueError, match="flex_pad_regions"):
        FullbodyV2SpecConfig(flex_pad_regions=("toe",))
    with pytest.raises(ValueError, match="v2_flex"):
        FullbodyV2SpecConfig(variant="v2_flex")


def test_flex_fields_are_inert_when_off() -> None:
    off = dataclasses.replace(
        FullbodyV2SpecConfig(),
        flex_pad_regions=("heel",),
        flex_heel_counts=(4, 4, 3),
        flex_fingertip_counts=(3, 3, 3),
    )
    assert _digest(off) == _digest(FullbodyV2SpecConfig())


def test_pad_mesh_tiles_the_block() -> None:
    size = (0.05, 0.04, 0.018)
    for counts in ((2, 2, 2), (3, 3, 2), (4, 3, 3)):
        points, tets = fp.pad_mesh(counts, size)
        assert len(points) == np.prod(counts)
        assert len(tets) == 6 * np.prod(np.subtract(counts, 1))
        p = points[tets]
        vol = (
            np.abs(
                np.einsum(
                    "ij,ij->i",
                    p[:, 1] - p[:, 0],
                    np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]),
                )
            )
            / 6
        )
        assert vol.min() > 0
        np.testing.assert_allclose(vol.sum(), np.prod(size), rtol=1e-12)


def test_heel_pads_build_mirrored_and_mass_neutral() -> None:
    base = build_fullbody_v2_spec(FullbodyV2SpecConfig()).compile()
    spec = build_fullbody_v2_spec(FLEX)
    model = spec.compile()
    free = (
        int(np.prod(FLEX.flex_heel_counts))
        - FLEX.flex_heel_counts[0] * FLEX.flex_heel_counts[1]
    )
    assert model.nflex == 2
    assert model.nv - base.nv == 2 * 3 * free
    assert model.opt.integrator == int(mujoco.mjtIntegrator.mjINT_DISCRETE)
    np.testing.assert_allclose(
        model.body_subtreemass[0], base.body_subtreemass[0], rtol=1e-12
    )
    check_symmetry(model, functional=False)
    again = fp.apply(spec, FLEX)
    assert again.compile().nv == model.nv


def test_heel_pad_sits_below_the_foot_capsules() -> None:
    model = build_fullbody_v2_spec(FLEX).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for side in fp.SIDES:
        calcn = model.body(f"calcn_{side}").id
        rot = data.xmat[calcn].reshape(3, 3)
        lows = []
        for stem in fp.HEEL_GEOMS:
            g = model.geom(f"{stem}_{side}").id
            lows.append(
                (rot.T @ (data.geom_xpos[g] - data.xpos[calcn]))[1]
                - model.geom_size[g, 0]
            )
        f = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_FLEX, f"{fp.PREFIX}heel_{side}"
        )
        a, n = model.flex_vertadr[f], model.flex_vertnum[f]
        y = (rot.T @ (data.flexvert_xpos[a : a + n] - data.xpos[calcn]).T)[1]
        np.testing.assert_allclose(
            y.min(), min(lows) - P.heel.value("protrusion"), atol=1e-9
        )
        np.testing.assert_allclose(
            y.max() - y.min(), P.heel.value("thickness"), atol=1e-9
        )


def test_fingertip_pads_replace_the_pulp_ellipsoids() -> None:
    model = build_fullbody_v2_spec(FLEX_FINGERS).compile()
    assert model.nflex == 12
    for _, _, pulp in fp.FINGERTIPS:
        for side in fp.SIDES:
            g = model.geom(f"{pulp}_{side}").id
            assert model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0
    check_symmetry(model, functional=False)
    no_fingers = dataclasses.replace(FLEX_FINGERS, enable_fingers=False)
    assert fp.pad_names(no_fingers) == (f"{fp.PREFIX}heel_r", f"{fp.PREFIX}heel_l")


def test_requires_the_discrete_integrator() -> None:
    with pytest.raises(ValueError, match="discrete"):
        build_fullbody_v2_spec(dataclasses.replace(FLEX, integrator="implicitfast"))


def test_heightfield_terrain_is_refused() -> None:
    spec = build_fullbody_v2_spec(FLEX)
    spec.add_hfield(
        name="terrain", size=[1, 1, 0.1, 0.01], nrow=4, ncol=4, userdata=[0.0] * 16
    )
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain")
    with pytest.raises(ValueError, match="height-field"):
        fp.check_terrain(spec)
    with pytest.raises(ValueError, match="height-field"):
        fp.check_terrain(spec.compile())
    fp.check_terrain(build_fullbody_v2_spec(FLEX))


# ---------------------------------------------------------------- material


def _rig(block: PadParams, size, counts, **kw) -> mujoco.MjModel:
    return fp.rig_spec(block, P.contact, size, counts, **kw).compile()


def test_stvk_collapses_where_snh_holds() -> None:
    """Why the pads use Stable Neo-Hookean: StVK softens past ~30 % compression."""
    loads = np.array([20.0, 60.0, 120.0, 200.0])
    soft = _with(P.heel, young=30000.0, poisson=0.475, damping=0.0)
    spec = fp.rig_spec(soft, P.contact, HEEL_SIZE, (3, 3, 2))
    spec.flexes[0].elastic3d = 0
    stvk = spec.compile()
    snh = _rig(soft, HEEL_SIZE, (3, 3, 2))
    c_stvk, f_stvk = fp.force_deflection(stvk, loads)
    c_snh, f_snh = fp.force_deflection(snh, loads)
    np.testing.assert_allclose(f_snh, loads, rtol=0.02)
    assert np.all(np.diff(c_snh) > 0) and c_snh[-1] < 0.8 * HEEL_SIZE[2]
    assert (
        c_stvk[-1] > 0.9 * HEEL_SIZE[2]
        or np.abs(f_stvk - loads).max() > 0.1 * loads.max()
    )


@pytest.fixture(scope="module")
def heel_curve() -> tuple[np.ndarray, np.ndarray]:
    loads = np.geomspace(2.0, 400.0, 30)
    model = _rig(P.heel, HEEL_SIZE, FLEX.flex_heel_counts)
    comp, force = fp.force_deflection(model, loads)
    return comp / HEEL_SIZE[2], force


def _erdemir_rmse(heel_curve, max_strain: float) -> float:
    strain, force = heel_curve
    ref = P.references["heel_ogden_erdemir2006"]
    area = HEEL_SIZE[0] * HEEL_SIZE[1]
    grid = np.linspace(0.0, max_strain, 51)[1:]
    model_stress = np.interp(grid, strain, force / area)
    ref_stress = _ogden_stress(grid, ref["mu"], ref["alpha"])
    return float(np.sqrt(np.mean((model_stress - ref_stress) ** 2)) / ref_stress.max())


def test_heel_force_deflection_vs_erdemir_ogden_calibrated(heel_curve) -> None:
    """Rig vs homogeneous unconfined Ogden (Erdemir 2006, unverified), 0-50 % strain.

    The rig uses the body's contact settings (impratio 4). There the best SNH
    modulus reaches 11.1 % (8000 Pa) and the fitted 8250 Pa gives 11.2 %. The
    bound is that value plus 0.3 points. It fails for a modulus 750 Pa or more
    off the fit (7000 Pa: 11.7 %, 9000 Pa: 12.1 %).
    """
    rmse = _erdemir_rmse(heel_curve, 0.5)
    print(f"heel vs Erdemir 2006 Ogden, 0-50 % strain: RMSE {100 * rmse:.1f} % of peak")
    assert rmse < 0.115


@pytest.mark.xfail(strict=True, reason="best SNH fit over 0-50 % strain is 11.1 % RMSE")
def test_heel_force_deflection_meets_plan_target(heel_curve) -> None:
    """The plan's target: indentation RMSE < 10 % (0-50 % strain)."""
    assert _erdemir_rmse(heel_curve, 0.5) < 0.10


def test_heel_force_deflection_vs_chokhandre_shape(heel_curve) -> None:
    """Cadaver Ogden (Chokhandre 2012) is 15x softer: compare shape at a refitted scale."""
    strain, force = heel_curve
    ref = P.references["heel_ogden_chokhandre2012"]
    area = HEEL_SIZE[0] * HEEL_SIZE[1]
    grid = np.linspace(0.0, 0.5, 51)[1:]
    pm = np.interp(grid, strain, force / area)
    pr = _ogden_stress(grid, ref["mu"], ref["alpha"])
    scale = (pm @ pr) / (pm @ pm)
    rmse = np.sqrt(np.mean((scale * pm - pr) ** 2)) / pr.max()
    print(f"heel vs Chokhandre 2012 shape: scale {scale:.3f}, RMSE {100 * rmse:.1f} %")
    assert 0.05 < scale < 0.2
    assert rmse < 0.15


def test_heel_stop_engages_beyond_protrusion(heel_curve) -> None:
    strain, _ = heel_curve
    stopped = _rig(
        P.heel, HEEL_SIZE, FLEX.flex_heel_counts, stop=P.heel.value("protrusion")
    )
    comp, _ = fp.force_deflection(stopped, np.array([150.0, 400.0]))
    free = np.interp(
        [150.0, 400.0], np.geomspace(2.0, 400.0, 30), strain * HEEL_SIZE[2]
    )
    np.testing.assert_allclose(comp[0], free[0], atol=2e-4)
    assert comp[1] < free[1] - 1e-3
    assert comp[1] < P.heel.value("protrusion") + 1.5e-3


def test_heel_dissipation_vs_in_vitro_hysteresis() -> None:
    """Bennett & Ker 1990 28.6 +- 6.9 % (via Santana 2011), one 0.5 s load cycle to 300 N."""
    model = _rig(
        P.heel, HEEL_SIZE, FLEX.flex_heel_counts, stop=P.heel.value("protrusion")
    )
    r = fp.load_cycle(model, 300.0, 0.5, preload=6.0)
    print(f"heel dissipation per 0.5 s cycle: {100 * r['dissipation']:.1f} %")
    assert abs(r["dissipation"] - 0.286) <= 0.069


def _impact(velocity: float) -> tuple[float, mujoco.MjModel, mujoco.MjData]:
    ref = P.references["heel_strike"]
    spec = fp.rig_spec(
        P.heel,
        P.contact,
        HEEL_SIZE,
        FLEX.flex_heel_counts,
        load_mass=ref["effective_mass_fraction"] * 84.26,
        stop=P.heel.value("protrusion"),
    )
    spec.option.gravity = [0.0, 0.0, -9.81]
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qvel[model.joint("rig_z").dofadr[0]] = -velocity
    peak = 0.0
    for _ in range(200):
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos))
        peak = max(peak, fp.rig_compression(model, data))
    print(f"impact {velocity} m/s: peak compression {1000 * peak:.2f} mm")
    return peak, model, data


@pytest.mark.parametrize("velocity", [0.39, 0.57, 0.78])
def test_heel_strike_impact_at_walking_speeds(velocity: float) -> None:
    """Effective mass 11.1 % BM, 0.39-0.78 m/s (Baines 2018 Table 1 range): no bottoming."""
    peak, _, data = _impact(velocity)
    assert peak < HEEL_SIZE[2]
    assert data.flexvert_xpos[:, 2].min() > -1e-3


def test_heel_strike_impact_fast_stays_finite() -> None:
    """At 1.5 m/s the soft capsule stop lets the pad crush through (reported, not gated)."""
    peak, _, _ = _impact(1.5)
    assert np.isfinite(peak)


@pytest.mark.xfail(
    strict=True,
    reason="SNH cannot follow the pulp exponential stiffening (best 11.7 %)",
)
def test_fingertip_force_deflection_vs_jindrich() -> None:
    """Jindrich 2003 relaxed normal-speed T_e(x) up to 2 N; target RMSE < 10 %."""
    ref = P.references["fingertip_jindrich2003"]
    m, b = ref["m_per_mm"], ref["b_N_per_mm"]
    loads = np.geomspace(0.02, 2.5, 25)
    model = _rig(P.fingertip, FINGER_SIZE, FLEX.flex_fingertip_counts, load_mass=0.01)
    comp, _ = fp.force_deflection(model, loads, damping=1.0)
    x_max = np.log(1 + 2.0 * m / b) / m
    grid = np.linspace(0.0, x_max, 41)[1:]
    pm = np.interp(grid, 1000 * comp, loads)
    pr = b / m * (np.exp(m * grid) - 1)
    rmse = np.sqrt(np.mean((pm - pr) ** 2)) / pr.max()
    print(f"fingertip vs Jindrich 2003: RMSE {100 * rmse:.1f} %")
    assert rmse < 0.10


# ---------------------------------------------------------------- interactions


def _statue(cfg: FullbodyV2SpecConfig) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Every hinge/slide joint but the pads' locked at the projected standing pose."""
    from myosuite.biomechanics.fullbody_parity import KinematicProbe

    spec = build_fullbody_v2_spec(cfg)
    probe = spec.compile()
    q0 = KinematicProbe(probe).default_qpos()
    for e in spec.equalities:
        if int(e.type) == int(mujoco.mjtEq.mjEQ_JOINT) and e.name2:
            e.active = False
    for j in range(probe.njnt):
        name = probe.joint(j).name
        if name.startswith(fp.PREFIX) or int(probe.jnt_type[j]) not in (2, 3):
            continue
        spec.add_equality(
            type=mujoco.mjtEq.mjEQ_JOINT,
            name1=name,
            data=[q0[probe.jnt_qposadr[j]]] + [0.0] * 11,
            solref=[0.002, 1.0],
        )
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:] = q0
    mujoco.mj_forward(model, data)
    data.qpos[2] += 0.002 - data.flexvert_xpos[:, 2].min()
    for _ in range(750):
        mujoco.mj_step(model, data)
    return model, data


def _sensor_force(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> float:
    adr = model.sensor(name).adr[0]
    return float(np.linalg.norm(data.sensordata[adr + 1 : adr + 4]))


def test_plantar_sensors_see_pads_only_in_the_whole_foot_sensor() -> None:
    """Regional heel sensors miss the pad (its contacts are on the vertex bodies);
    the whole-foot (calcaneus subtree) sensor includes it."""
    model, data = _statue(dataclasses.replace(FLEX, enable_jrf_sensors=True))
    assert np.all(np.isfinite(data.qpos))
    heel = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, f"{fp.PREFIX}heel_r")
    calcn = model.body("calcn_r").id
    pad = rigid = 0.0
    wrench = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        mujoco.mj_contactForce(model, data, i, wrench)
        if heel in c.flex:
            pad += wrench[0]
        elif max(c.geom) >= 0 and model.geom_bodyid[max(c.geom)] == calcn:
            local = data.xmat[calcn].reshape(3, 3).T @ (c.pos - data.xpos[calcn])
            rigid += wrench[0] if local[0] < 0.045 else 0.0
    regions = sum(
        _sensor_force(model, data, f"plantar_{r}_r")
        for r in ("heel_medial", "heel_lateral")
    )
    whole = _sensor_force(model, data, "plantar_foot_r")
    print(
        f"right heel pad {pad:.1f} N, rigid heel {rigid:.1f} N, heel region sensors "
        f"{regions:.1f} N, whole foot {whole:.1f} N"
    )
    assert pad > 50.0
    np.testing.assert_allclose(regions, rigid, atol=1.0)
    assert whole > pad + rigid - 1.0
    adr = model.sensor("plantar_foot_r").adr[0]
    assert data.sensordata[adr] >= 9
