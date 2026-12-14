"""Joint-moment readers and evaluators, muscle mechanics fields and wide strength variants."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections import defaultdict

import mujoco
import numpy as np
import pytest
import torch

from myosuite.biomechanics import cmaes_calibration as cc
from myosuite.biomechanics import joint_moment_curves as jc
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import strength_variants as sv
from myosuite.core.muscle_strength import adjust_muscle_mechanics_spec
from myosuite.physics import elastic_muscle as em

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

CHEN = "joint_strength/chen2025_moments/chen2025_joint_moments_long.csv"
HUSSAIN = "joint_strength/hussain2016/hussain2016_ankle_peak_torque_long.csv"
SILDER = "passive/silder2007_digitized_passive_moments_uhlrich2022.csv"
WIDE = ("ref_male_wide_rigid", "ref_male_wide_elastic")
KNEE_EXT = jc.Condition.make("knee_extension", "knee_angle", {"hip_flexion": 90.0})


@functools.cache
def _model(elastic: bool) -> mujoco.MjModel:
    cfg = FullbodyV2SpecConfig.rigid(enable_elastic_muscles=elastic)
    return em.compile_spec(build_fullbody_v2_spec(cfg))


# ------------------------------------------------------------------ readers


@pytest.mark.biomech_refs(CHEN)
def test_chen_signs_follow_the_model_coordinates() -> None:
    from myosuite.biomechanics import joint_moment_refs as jr  # noqa: PLC0415

    pts = [p for p in jr.chen2025_points() if p.kind != "passive"]
    agree = np.mean([p.torque_nm * p.effort_sign > 0 for p in pts])
    assert agree > 0.99
    pf = [p.torque_nm for p in pts if p.action == "ankle_plantarflexion"]
    assert np.mean(np.asarray(pf) < 0) > 0.99


@pytest.mark.biomech_refs(CHEN)
def test_chen_positive_speed_is_concentric() -> None:
    """Eccentric moments exceed concentric ones at the same speed (Chen's +v is
    concentric, whatever the file header says)."""
    from myosuite.biomechanics import joint_moment_refs as jr  # noqa: PLC0415

    peak: dict[tuple[str, float], float] = defaultdict(float)
    for p in jr.chen2025_points():
        if p.kind == "isokinetic" and p.velocity_deg_s != 0:
            key = (p.dataset, p.velocity_deg_s)
            peak[key] = max(peak[key], p.torque_nm * p.effort_sign)
    pairs = [
        (peak[(d, v)], peak[(d, -v)]) for d, v in peak if v > 0 and (d, -v) in peak
    ]
    assert len(pairs) > 20
    assert np.mean([ecc > con for con, ecc in pairs]) > 0.9


@pytest.mark.biomech_refs(HUSSAIN)
def test_hussain_angles_are_negated_to_dorsiflexion_positive() -> None:
    from myosuite.biomechanics import joint_moment_refs as jr  # noqa: PLC0415

    """Plantarflexion moment grows toward dorsiflexion (positive model angle), as
    it does in every other source; it would shrink if the angles kept Hussain's
    plantarflexion-positive sign."""
    by: dict[str, list] = defaultdict(list)
    for p in jr.hussain2016_points():
        if p.action == "ankle_plantarflexion" and p.angle_deg is not None:
            by[p.curve].append(p)
    rising = []
    for pts in by.values():
        if len({p.angle_deg for p in pts}) >= 3:
            hi = max(pts, key=lambda p: p.angle_deg)
            lo = min(pts, key=lambda p: p.angle_deg)
            rising.append(abs(hi.torque_nm) > abs(lo.torque_nm))
    assert len(rising) >= 3
    assert np.mean(rising) > 0.8


@pytest.mark.biomech_refs(SILDER)
def test_silder_passive_ankle_resists_dorsiflexion() -> None:
    from myosuite.biomechanics import joint_moment_refs as jr  # noqa: PLC0415

    by: dict[str, list] = defaultdict(list)
    for p in jr.silder2007_points():
        if p.joint == "ankle_angle":
            by[p.curve].append(p)
    assert by
    for pts in by.values():
        hi = max(pts, key=lambda p: p.angle_deg)
        lo = min(pts, key=lambda p: p.angle_deg)
        assert hi.torque_nm < lo.torque_nm


@pytest.mark.biomech_refs(CHEN)
def test_normalisation_is_mass_times_height() -> None:
    from myosuite.biomechanics import joint_moment_refs as jr  # noqa: PLC0415

    p = jr.chen2025_points()[0]
    want = (
        p.torque_nm
        * jr.REFERENCE_MASS
        * jr.REFERENCE_HEIGHT
        / (p.group.mass * p.group.height)
    )
    assert p.scaled() == pytest.approx(want)


# ------------------------------------------------------------------ evaluator


def test_rigid_static_torque_matches_mj_forward() -> None:
    model = _model(False)
    g = jc.geometry(model, KNEE_EXT, [20.0, 60.0, 90.0])
    ones = np.ones(g.n_muscles)
    oracle = cc.torque_numpy(g, ones, ones)
    np.testing.assert_allclose(oracle, cc.torque_mj_forward(model, g), atol=1e-6)
    assert np.all(jc.static_torque(g) > 50)


def test_rigid_sweep_is_pointwise() -> None:
    model = _model(False)
    cond = dataclasses.replace(KNEE_EXT, velocity_deg_s=120.0)
    a, t = jc.isokinetic_sweep(model, cond, step_deg=5.0)
    np.testing.assert_allclose(
        t, jc.static_torque(jc.geometry(model, cond, a)), rtol=1e-12
    )
    slow = jc.static_torque(jc.geometry(model, KNEE_EXT, a))
    assert np.all(t < slow)


def test_elastic_slow_sweep_approaches_static_equilibrium() -> None:
    model = _model(True)
    cond = dataclasses.replace(KNEE_EXT, velocity_deg_s=2.0)
    a, t = jc.isokinetic_sweep(model, cond, step_deg=1.0)
    static = jc.static_torque(jc.geometry(model, KNEE_EXT, a))
    inner = slice(len(a) // 5, None)
    np.testing.assert_allclose(t[inner], static[inner], rtol=0.03)


def test_passive_condition_has_no_activation() -> None:
    cond = jc.Condition.make(
        "passive", "knee_angle", {"hip_flexion": 0.0}, 60.0, "total"
    )
    assert cond.measure == "passive" and cond.velocity_deg_s == 0.0
    g = jc.geometry(_model(False), cond, [10.0, 80.0])
    assert not g.activation.any()


# ------------------------------------------------------------------ mechanics fields


def _muscles(model: mujoco.MjModel, elastic: bool) -> np.ndarray:
    mask = em.elastic_actuator_mask(model)
    return mask if elastic else cc.muscle_mask(model) & ~mask


@pytest.mark.parametrize("elastic", [False, True])
def test_neutral_mechanics_change_nothing(elastic: bool) -> None:
    cfg = FullbodyV2SpecConfig.rigid(enable_elastic_muscles=elastic)
    nu = _model(elastic).nu
    neutral = dataclasses.replace(
        cfg,
        tendon_slack_shifts=(0.0,) * nu,
        max_velocity_factors=(1.0,) * nu,
        passive_strain_shifts=(0.0,) * nu if elastic else None,
    )
    a, b = _model(elastic), em.compile_spec(build_fullbody_v2_spec(neutral))
    for f in ("actuator_gainprm", "actuator_biasprm", "actuator_lengthrange"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))


def test_native_mechanics_fields() -> None:
    base = _model(False)
    m = _muscles(base, False)
    s = np.where(m, 0.1, 0.0)
    k = np.where(m, 0.5, 1.0)
    spec = adjust_muscle_mechanics_spec(
        build_fullbody_v2_spec(FullbodyV2SpecConfig.rigid()),
        slack_shifts=s,
        velocity_factors=k,
    )
    out = em.compile_spec(spec)
    lr, rng = base.actuator_lengthrange[m], base.actuator_gainprm[m, :2]
    l0 = (lr[:, 1] - lr[:, 0]) / (rng[:, 1] - rng[:, 0])
    np.testing.assert_allclose(
        out.actuator_lengthrange[m], lr + 0.1 * l0[:, None], rtol=1e-12
    )
    np.testing.assert_allclose(
        out.actuator_gainprm[m, 6], 0.5 * base.actuator_gainprm[m, 6]
    )
    with pytest.raises(ValueError, match="elastic muscles only"):
        adjust_muscle_mechanics_spec(
            build_fullbody_v2_spec(FullbodyV2SpecConfig.rigid()),
            passive_strain_shifts=np.where(m, 0.1, 0.0),
        )
    with pytest.raises(ValueError, match="finite entries"):
        adjust_muscle_mechanics_spec(
            build_fullbody_v2_spec(FullbodyV2SpecConfig.rigid()),
            slack_shifts=np.zeros(base.nu - 1),
        )
    with pytest.raises(ValueError, match="positive"):
        adjust_muscle_mechanics_spec(
            build_fullbody_v2_spec(FullbodyV2SpecConfig.rigid()),
            velocity_factors=np.where(m, -1.0, 1.0),
        )


def test_elastic_mechanics_fields_and_torch_evaluator() -> None:
    """Builder edits of l_ts, v_max and the passive strains; the calibration's torch
    equilibrium with slack and passive shifts matches the shifted parameters."""
    base = _model(True)
    m = _muscles(base, True)
    s, d = np.where(m, 0.15, 0.0), np.where(m, 0.1, 0.0)
    spec = adjust_muscle_mechanics_spec(
        build_fullbody_v2_spec(FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True)),
        slack_shifts=s,
        velocity_factors=np.where(m, 0.6, 1.0),
        passive_strain_shifts=d,
    )
    out = em.compile_spec(spec)
    p0 = em.ElasticMuscleParams.from_model(base, np.flatnonzero(m))
    p1 = em.ElasticMuscleParams.from_model(out, np.flatnonzero(m))
    np.testing.assert_allclose(p1.l_ts, p0.l_ts + 0.15 * p0.l_opt)
    np.testing.assert_allclose(p1.v_max, 0.6 * p0.v_max)
    np.testing.assert_allclose(p1.passive_fiber_strain, p0.passive_fiber_strain + 0.1)
    np.testing.assert_allclose(
        p1.passive_fiber_strain_at_zero, p0.passive_fiber_strain_at_zero + 0.1
    )

    g = jc.geometry(base, KNEE_EXT, [30.0, 70.0, 100.0])
    keep = g.elastic
    lmt = g.length[:, keep]
    p = em.ElasticMuscleParams.from_prm(
        g.dynprm[keep], g.gainprm[keep], g.biasprm[keep]
    )
    n = int(keep.sum())
    t = lambda x: torch.as_tensor(np.asarray(x, dtype=float))  # noqa: E731
    with torch.no_grad():
        got = cc.elastic_tension(
            t(lmt)[None],
            t(np.ones_like(lmt))[None],
            p,
            torch.ones(1, 1, n, dtype=torch.float64),
            torch.ones(1, 1, n, dtype=torch.float64),
            slack_shift=torch.full((1, 1, n), 0.15, dtype=torch.float64),
            passive_shift=torch.full((1, 1, n), 0.1, dtype=torch.float64),
        )[0].numpy()
    shifted = p.replace(
        l_ts=p.l_ts + 0.15 * p.l_opt,
        passive_fiber_strain=p.passive_fiber_strain + 0.1,
        passive_fiber_strain_at_zero=p.passive_fiber_strain_at_zero + 0.1,
    )
    want = np.stack([em.isometric_state(shifted, row, 1.0).tension for row in lmt])
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=1e-3 * p.f_max.max())


# ------------------------------------------------------------------ variants


def test_shipped_variants_carry_no_mechanics() -> None:
    for name in sv.strength_variant_names():
        if name in WIDE or "_calf_" in name:
            continue
        cfg = sv.strength_variant(name)
        assert cfg.tendon_slack_shifts is None
        assert cfg.max_velocity_factors is None
        assert cfg.passive_strain_shifts is None


@pytest.mark.parametrize("name", WIDE)
def test_wide_variant_expands_mechanics(name: str) -> None:
    if name not in sv.strength_variant_names():
        pytest.skip(f"{name} not in the variants file")
    rec = sv.load_strength_variants()["variants"][name]
    cfg = sv.strength_variant(name)
    model = em.compile_spec(build_fullbody_v2_spec(cfg))
    names = [model.actuator(i).name for i in range(model.nu)]
    elastic = em.elastic_actuator_mask(model)
    for key, field, neutral in sv.MECHANICS_FIELDS:
        vals = getattr(cfg, field)
        if key not in rec:
            assert vals is None
            continue
        assert len(vals) == len(names)
        for i, (n, v) in enumerate(zip(names, vals, strict=True)):
            region, group = sv.strength_group(n)
            want = rec[key].get(group, neutral) if region != "other" else neutral
            if field == "passive_strain_shifts" and not elastic[i]:
                want = neutral
            assert v == pytest.approx(want), (n, field)
    with pytest.raises(ValueError, match="already"):
        sv.strength_variant(name, dataclasses.replace(cfg, strength_factors=None))


@pytest.mark.parametrize("name", WIDE)
def test_wide_variant_runs_the_registered_task_on_cpu(
    name: str, tmp_path_factory: pytest.TempPathFactory
) -> None:
    from myosuite import make_env  # noqa: PLC0415
    from myosuite.core.config import EnvConfig  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking import MIMIC_V2_ENV_ID  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        compiled_body,
        resolve_model,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.motion import (  # noqa: PLC0415
        write_synthetic_clip,
    )

    if name not in sv.strength_variant_names():
        pytest.skip(f"{name} not in the variants file")
    body = sv.strength_variant(name)
    model = resolve_model(V2_MODEL, body)
    clip = tmp_path_factory.mktemp("clips") / "v2.npz"
    write_synthetic_clip(clip, compiled_body(model), 1.5, 1.0, 0.3, 0, model_name=model)
    env = make_env(
        EnvConfig(
            MIMIC_V2_ENV_ID,
            task_kwargs={"overrides": {"motion.clips": str(clip)}, "body": body},
        )
    )
    u = env.unwrapped
    obs, _ = env.reset(seed=0)
    assert np.isfinite(obs).all()
    for _ in range(5):
        out = env.step(np.full(u.action_space.shape, 0.2, np.float32))
        assert len(out) == 5 and np.isfinite(out[0]).all()
    env.close()


def test_wide_bounds_are_physiological() -> None:
    for name in WIDE:
        if name not in sv.strength_variant_names():
            continue
        rec = sv.load_strength_variants()["variants"][name]
        for g, s in rec.get("slack_shifts", {}).items():
            assert abs(s) <= 0.3 + 1e-9, g
        for g, d in rec.get("passive_strain_shifts", {}).items():
            assert abs(d) <= 0.2 + 1e-9, g
        for g, k in rec.get("velocity_factors", {}).items():
            assert 0.4 - 1e-9 <= k <= 1.5 + 1e-9, g
        assert math.isfinite(rec["wide_fit"]["objective"])
