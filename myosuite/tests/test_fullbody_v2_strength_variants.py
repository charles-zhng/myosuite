"""Strength-calibrated ``myofullbody_v2`` variants: loader, expansion, fit reproduction, task."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import strength_variants as sv
from myosuite.physics import elastic_muscle as em
from myosuite.tests.support.fullbody_v2_fixes import ANATOMY_FIXES, without_fixes

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

REPO = Path(__file__).resolve().parents[2]
needs_refs = pytest.mark.biomech_refs("joint_strength", "manifest.json")
RIGID, ELASTIC = "ref_male_rigid", "ref_male_elastic"
NATIVE = "ref_male_native_rigid"


def _script():
    path = REPO / "scripts" / "fullbody_v2" / "make_strength_variants.py"
    spec = importlib.util.spec_from_file_location("make_strength_variants", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_variants_file_is_complete() -> None:
    data = sv.load_strength_variants()
    names = sv.strength_variant_names()
    for person in ("ref_male", "AB06", "AB07"):
        for tendon in ("rigid", "elastic"):
            assert f"{person}_{tendon}" in names
    assert NATIVE in names
    for name, rec in data["variants"].items():
        if sv.is_pcsa_record(rec):
            sigma = rec["pcsa_specific_tension"]
            assert all(math.isfinite(v) and v > 0 for v in sigma.values()), name
            continue
        assert rec["base_config"]["enable_elastic_muscles"] == name.endswith("elastic")
        assert rec["base_config"]["passes"] == (
            "native" if "_native_" in name else "v2"
        )
        k = np.array(list(rec["group_multipliers"].values()))
        assert np.all(np.isfinite(k)) and np.all(k > 0), name
        for ref in rec["references"]:
            assert len(ref["sha256"]) == 64
    assert data["tool_commit"]


def test_defaults_unchanged() -> None:
    cfg = FullbodyV2SpecConfig()
    assert cfg.strength_factors is None and cfg.optimal_length_factors is None


def test_strength_groups() -> None:
    assert sv.strength_group("rect_abd_r") == ("trunk", "Trunk-Flexor")
    assert sv.strength_group("IL_L1_l") == ("trunk", "Trunk-Extensor")
    assert sv.strength_group("DELT1_l") == ("arm", "Shoulder-Abductor")
    assert sv.strength_group("ECRL") == ("arm", "Wrist-Extensor-Radial")
    assert sv.strength_group("soleus_r") == ("leg", "Ankle-Plantarflexor")
    assert sv.strength_group("splen_cap_sklc6_r") == ("neck", "Neck")
    assert sv.strength_group("LU_RB2") == ("arm", "Hand-Lumbricals")


def _factors(cfg: FullbodyV2SpecConfig) -> tuple[list[str], np.ndarray]:
    spec = build_fullbody_v2_spec(dataclasses.replace(cfg, strength_factors=None))
    return [a.name for a in spec.actuators], np.asarray(cfg.strength_factors)


def test_default_variant_expands_groups() -> None:
    rec = sv.load_strength_variants()["variants"][RIGID]
    cfg = sv.strength_variant(RIGID)
    names, f = _factors(cfg)
    assert len(f) == 354
    for n, k in zip(names, f, strict=True):
        region, group = sv.strength_group(n)
        # a group no fit sample loads (e.g. the supinator) takes its region scale
        want = rec["group_multipliers"].get(group, rec["region_scales"][region])
        assert k == pytest.approx(want), n
    assert cfg.enable_elastic_muscles is False and cfg.scales is None


@pytest.mark.parametrize(
    "toggles",
    [
        {"enable_fingers": True},
        {"enable_midfoot": True, "enable_neck": True, "enable_flexible_spine": True},
    ],
)
def test_variant_on_other_toggles(toggles: dict) -> None:
    """Fingers, midfoot, neck and spine builds get one factor per actuator; muscles
    of groups the calibration model lacked take their region's scale (neck: the
    source's own scaling, ``NECK_SOURCE_SCALE``)."""
    rec = sv.load_strength_variants()["variants"][RIGID]
    cfg = sv.strength_variant(RIGID, FullbodyV2SpecConfig.rigid(**toggles))
    names, f = _factors(cfg)
    regions = rec["region_scales"]
    for n, k in zip(names, f, strict=True):
        region, group = sv.strength_group(n)
        want = rec["group_multipliers"].get(
            group,
            sv.NECK_SOURCE_SCALE if region == "neck" else regions.get(region),
        )
        assert k == pytest.approx(want), n
    model = em.compile_spec(build_fullbody_v2_spec(cfg))
    assert model.nu == len(f)


def test_variant_scales_peak_force() -> None:
    """The built model's peak forces are the base model's times the factors."""
    cfg = sv.strength_variant(RIGID)
    base = build_fullbody_v2_spec(FullbodyV2SpecConfig.rigid()).compile()
    model = build_fullbody_v2_spec(cfg).compile()
    f = np.asarray(cfg.strength_factors)
    np.testing.assert_allclose(
        model.actuator_gainprm[:, 2], base.actuator_gainprm[:, 2] * f, rtol=1e-9
    )
    np.testing.assert_allclose(
        model.actuator_biasprm[:, 2], base.actuator_biasprm[:, 2] * f, rtol=1e-9
    )


def test_native_variant_is_built_on_the_unmodified_body() -> None:
    """The native variant's default body is every pass off, with that body's peak
    forces times the variant's group multipliers and v2's actuators and joints."""
    cfg = sv.strength_variant(NATIVE)
    assert dataclasses.replace(cfg, strength_factors=None) == (
        FullbodyV2SpecConfig.all_passes_off()
    )
    rec = sv.load_strength_variants()["variants"][NATIVE]
    base = build_fullbody_v2_spec(FullbodyV2SpecConfig.all_passes_off()).compile()
    model = build_fullbody_v2_spec(cfg).compile()
    for name in ("soleus_r", "vaslat_l", "glmax1_r", "DELT1", "IL_L1_r"):
        i = model.actuator(name).id
        k = rec["group_multipliers"][sv.strength_group(name)[1]]
        assert model.actuator_gainprm[i, 2] == pytest.approx(
            base.actuator_gainprm[i, 2] * k, rel=1e-9
        ), name
    v2 = build_fullbody_v2_spec(sv.strength_variant(RIGID)).compile()
    assert model.nu == v2.nu and model.nq == v2.nq


def test_variant_rejects_mismatched_configs() -> None:
    with pytest.raises(ValueError, match="enable_elastic_muscles"):
        sv.strength_variant(ELASTIC, FullbodyV2SpecConfig.rigid())
    with pytest.raises(ValueError, match="enable_muscle_params"):
        sv.strength_variant(NATIVE, FullbodyV2SpecConfig.rigid())
    with pytest.raises(ValueError, match="strength_calibration"):
        sv.strength_variant(RIGID, FullbodyV2SpecConfig())
    with pytest.raises(ValueError, match="enable_muscle_params"):
        sv.strength_variant(RIGID, FullbodyV2SpecConfig.all_passes_off())
    with pytest.raises(ValueError, match="already"):
        sv.strength_variant(RIGID, sv.strength_variant(RIGID))
    with pytest.raises(ValueError, match="stature"):
        sv.strength_variant(
            "AB06_rigid",
            FullbodyV2SpecConfig.rigid(
                scales=sv.stature_scales(FullbodyV2SpecConfig.rigid(), 1.2)
            ),
        )
    with pytest.raises(KeyError):
        sv.strength_variant("nobody")


def test_body_json_round_trips() -> None:
    fields = json.loads(sv.body_json(RIGID))
    # relative to the default: the calibrated elastic body with the anatomy fixes
    rigid = {"enable_elastic_muscles", "strength_calibration", "fix_toe_range"}
    assert set(fields) == {
        "strength_factors",
        "fix_windlass_pulley",
        *rigid,
        *ANATOMY_FIXES,
    }
    assert len(fields["strength_factors"]) == 354


@needs_refs
@pytest.mark.parametrize("name", [RIGID, ELASTIC, NATIVE])
def test_loader_reproduces_fit(name: str) -> None:
    """The loader's build reproduces the recorded per-action fit errors (median and
    worst relative to the curve peak) with MuJoCo's own muscle curves."""
    ms = _script()
    rec = sv.load_strength_variants()["variants"][name]
    report = ms.check_variant(name, rec, sv.VARIANTS_JSON)
    got = report["per_action_after_from_loader"]
    want = rec["fit"]["per_action_after"]
    assert set(got) == {k.split("@")[0] for k in want}
    for k, v in want.items():
        a = got[k.split("@")[0]]
        assert a["median_rel_err"] == pytest.approx(v["median_rel_err"], abs=1e-6), k
        assert a["worst_rel_err"] == pytest.approx(v["worst_rel_err"], abs=1e-6), k
    if name != ELASTIC:
        assert report["oracle_vs_mj_forward_max_abs_nm"] < 1e-6


@pytest.mark.parametrize(
    ("name", "base"),
    [(ELASTIC, "myofullbody_v2_rigid"), (NATIVE, "myofullbody_v2_native")],
)
def test_variant_keeps_its_base_kinematics(name: str, base: str | None) -> None:
    """Strength and tendons leave the skeleton alone: a variant body has its base
    body's kinematic fingerprint, so the base's clips fit it."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        kinematic_fingerprint,
        resolve_model,
    )

    body = resolve_model(V2_MODEL, sv.strength_variant(name))
    assert kinematic_fingerprint(body) == kinematic_fingerprint(
        resolve_model(base or V2_MODEL)
    )


@pytest.mark.biomech_refs("clips")
@pytest.mark.parametrize("name", [ELASTIC, NATIVE])
def test_staged_clips_fit_the_variant_body(name: str) -> None:
    """The staged reference clips include clips fitted to each variant body."""
    from myosuite.biomechanics.retarget import clip_fits  # noqa: PLC0415
    from myosuite.core.fullbody_v2.reference_data import (  # noqa: PLC0415
        biomech_refs_root,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        kinematic_fingerprint,
        model_cfg,
        resolve_model,
    )

    body = resolve_model(V2_MODEL, sv.strength_variant(name))
    family, fingerprint = model_cfg(body).clip_family, kinematic_fingerprint(body)
    clips = (biomech_refs_root() / "clips").rglob("*.npz")
    assert any(clip_fits(p, family, fingerprint) for p in clips)


@pytest.mark.parametrize("name", [RIGID, ELASTIC, NATIVE])
def test_variant_runs_the_registered_task_on_cpu(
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

    body = sv.strength_variant(name)
    model = resolve_model(V2_MODEL, body)
    clip = tmp_path_factory.mktemp("clips") / "v2.npz"
    write_synthetic_clip(clip, compiled_body(model), 1.5, 1.0, 0.3, 0, model_name=model)
    tk = {"overrides": {"motion.clips": str(clip)}, "body": body}
    env = make_env(EnvConfig(MIMIC_V2_ENV_ID, task_kwargs=tk))
    u = env.unwrapped
    f = np.asarray(body.strength_factors)
    base = em.compile_spec(
        build_fullbody_v2_spec(dataclasses.replace(body, strength_factors=None))
    )
    if not body.enable_elastic_muscles:
        np.testing.assert_allclose(
            u.model.actuator_gainprm[:, 2], base.actuator_gainprm[:, 2] * f, rtol=1e-9
        )
    obs, _ = env.reset(seed=0)
    assert np.isfinite(obs).all()
    for _ in range(5):
        out = env.step(np.full(u.action_space.shape, 0.2, np.float32))
        assert len(out) == 5 and np.isfinite(out[0]).all()
    env.close()


@needs_refs
def test_fit_targets_scale_with_mass_times_height() -> None:
    ms = _script()
    a = {
        (
            i.source,
            i.row,
            i.target.angle_deg,
            i.target.velocity_deg_s,
        ): i.target.torque_nm
        for i in ms.items_for(ms.PERSONS["ref_male"])
    }
    b = {
        (
            i.source,
            i.row,
            i.target.angle_deg,
            i.target.velocity_deg_s,
        ): i.target.torque_nm
        for i in ms.items_for(ms.PERSONS["AB07"])
    }
    p, q = ms.PERSONS["ref_male"], ms.PERSONS["AB07"]
    ratio = (q.mass * q.height) / (p.mass * p.height)
    for k, v in a.items():
        assert b[k] == pytest.approx(v * ratio, rel=1e-9), k


@pytest.mark.parametrize(
    ("anatomy", "expected"),
    [
        # myo_sim's spine: L5/S1 plus the coupled lumbar levels
        (False, 1.0 + 0.185 + 0.204 + 0.231 + 0.255),
        # fix_lumbar_range drives the spine from the L5/S1 segmental angle, and the
        # thoracic levels follow it (measured)
        (True, 8.0),
    ],
    ids=["without_anatomy_fixes", "default"],
)
def test_trunk_transmission_is_coupled_rotation(anatomy: bool, expected: float) -> None:
    """Trunk targets are converted with the coupled pelvis-torso rotation per unit of
    ``flex_extension``."""
    from myosuite.biomechanics import cmaes_calibration_refs as refs  # noqa: PLC0415

    cfg = FullbodyV2SpecConfig() if anatomy else without_fixes()
    model = em.compile_spec(build_fullbody_v2_spec(cfg))
    s = refs.target_sample(refs.StrengthTarget("trunk_flexion", 0.0, 100.0))
    ratio = refs.segment_transmission(model, s, "pelvis", "torso")
    assert ratio == pytest.approx(expected, rel=0.02)
    assert s.direction == 1 * -1 and s.torque == pytest.approx(-100.0)
    assert math.isclose(s.angle, 0.0)


def test_subject_variant_scales_the_body_to_stature() -> None:
    """AB06 (1.80 m) is the model scaled by 1.80 / 1.70; mass follows the volume."""
    rec = sv.load_strength_variants()["variants"]["AB06_rigid"]
    s = rec["base_config"]["height_scale"]
    assert s == pytest.approx(1.80 / 1.70)
    cfg = sv.strength_variant("AB06_rigid")
    base = em.compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig()))
    model = em.compile_spec(build_fullbody_v2_spec(cfg))
    assert model.body_subtreemass[0] == pytest.approx(
        base.body_subtreemass[0] * s**3, rel=1e-3
    )
    assert rec["model_mass_kg"] == pytest.approx(model.body_subtreemass[0], rel=1e-6)
