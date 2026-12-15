"""Builder scaffold of ``myofullbody_v2``: base identity, pass registry, scaling wiring."""

from __future__ import annotations

import dataclasses
import importlib.util

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import (
    PASSES,
    FullbodyV2SpecConfig,
    PassNotImplementedError,
    build_fullbody_v2_spec,
)
from myosuite.core.fullbody_v2.builder import enabled_passes
from myosuite.core.fullbody_v2.config import pass_toggles

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")

pytestmark = pytest.mark.tier2

# Every DoF-free edit off and fingers kept: the builder must add nothing but options.
PLAIN = FullbodyV2SpecConfig.all_passes_off(enable_fingers=True)
_EULERDAMP = int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)


def _digest(spec: mujoco.MjSpec) -> str:
    return scaling.model_digest(spec.compile())


def _base_spec() -> mujoco.MjSpec:
    return myo_sim.load_spec("myofullbody")


def test_default_config_builds_and_compiles() -> None:
    cfg = FullbodyV2SpecConfig()
    model = build_fullbody_v2_spec(cfg).compile()
    assert model.opt.integrator == int(mujoco.mjtIntegrator.mjINT_DISCRETE)
    assert model.opt.timestep == cfg.sim_dt
    assert (model.opt.iterations, model.opt.ls_iterations) == (8, 12)
    assert not model.opt.disableflags & _EULERDAMP
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos))


def test_base_options_reproduce_plain_base_exactly() -> None:
    base = _base_spec()
    cfg = dataclasses.replace(
        PLAIN,
        integrator="euler",
        sim_dt=base.option.timestep,
        iterations=base.option.iterations,
        ls_iterations=base.option.ls_iterations,
        njmax=base.njmax,
        nconmax=base.nconmax,
    )
    assert _digest(build_fullbody_v2_spec(cfg)) == _digest(base)


def test_legacy_solver_differs_from_base_only_in_options() -> None:
    expected = _base_spec()
    opt = expected.option
    opt.integrator = int(mujoco.mjtIntegrator.mjINT_EULER)
    opt.timestep, opt.iterations, opt.ls_iterations = 0.002, 4, 8
    opt.disableflags |= _EULERDAMP
    built = build_fullbody_v2_spec(PLAIN.with_legacy_solver())
    assert _digest(built) == _digest(expected)
    model = built.compile()
    assert model.opt.disableflags & _EULERDAMP
    assert (model.opt.iterations, model.opt.ls_iterations) == (4, 8)


def test_fingers_off_matches_mimic_finger_removal() -> None:
    from ml_collections import config_dict

    from myosuite.integrations.musclemimic.fullbody_model import (
        build_native_mimic_fullbody_spec,
    )

    mimic = build_native_mimic_fullbody_spec(
        config_dict.create(disable_fingers=True, model_name="myofullbody")
    )
    v2 = build_fullbody_v2_spec(dataclasses.replace(PLAIN, enable_fingers=False))
    for kind in ("joints", "actuators", "tendons", "equalities"):
        assert [e.name for e in getattr(v2, kind)] == [
            e.name for e in getattr(mimic, kind)
        ], kind
    full = build_fullbody_v2_spec(PLAIN).compile()
    model = v2.compile()
    assert (model.nq, model.nu) == (full.nq - 40, full.nu - 62)


_UNIMPLEMENTED = [
    t
    for entry in PASSES
    if importlib.util.find_spec(f"myosuite.core.fullbody_v2.{entry.module}") is None
    for t in entry.toggles
]


@pytest.mark.parametrize("toggle", _UNIMPLEMENTED)
def test_unimplemented_toggle_raises(toggle: str) -> None:
    cfg = dataclasses.replace(FullbodyV2SpecConfig(), **{toggle: True})
    with pytest.raises(PassNotImplementedError, match=toggle):
        build_fullbody_v2_spec(cfg)


def test_registry_lists_every_toggle_once() -> None:
    toggles = [t for entry in PASSES for t in entry.toggles]
    fields = {
        f.name
        for f in dataclasses.fields(FullbodyV2SpecConfig)
        if f.name.startswith(("enable_", "fix_"))
    }
    assert len(toggles) == len(set(toggles))
    assert set(toggles) == fields - {"enable_fingers"} | {"segment_passive_params"}
    assert "enable_flex_pads" not in _UNIMPLEMENTED


def test_all_passes_off_covers_every_registered_toggle() -> None:
    off = FullbodyV2SpecConfig.all_passes_off()
    for entry in PASSES:
        for toggle in entry.toggles:
            assert getattr(off, toggle) is False, (entry.module, toggle)
    assert enabled_passes(off) == []
    default = FullbodyV2SpecConfig()
    changed = {
        f.name
        for f in dataclasses.fields(FullbodyV2SpecConfig)
        if getattr(off, f.name) != getattr(default, f.name)
    }
    assert changed <= {*pass_toggles(), "strength_calibration"}
    assert off.strength_calibration is None
    assert off.enable_fingers is default.enable_fingers


def test_builds_are_private_copies() -> None:
    a = build_fullbody_v2_spec(PLAIN)
    b = build_fullbody_v2_spec(PLAIN)
    assert a is not b
    a.body("humerus_r").mass = 10.0
    assert b.body("humerus_r").mass != 10.0


def test_strength_factors_scale_peak_force() -> None:
    cfg = FullbodyV2SpecConfig.rigid()
    nominal = build_fullbody_v2_spec(cfg).compile()
    factors = np.linspace(0.5, 2.0, nominal.nu)
    scaled = build_fullbody_v2_spec(
        dataclasses.replace(cfg, strength_factors=tuple(factors))
    ).compile()
    muscle = nominal.actuator_dyntype == int(mujoco.mjtDyn.mjDYN_MUSCLE)
    assert muscle.all()
    np.testing.assert_allclose(
        scaled.actuator_gainprm[:, 2], factors * nominal.actuator_gainprm[:, 2]
    )
    with pytest.raises(ValueError, match="actuators"):
        build_fullbody_v2_spec(dataclasses.replace(cfg, strength_factors=(1.0,)))


def test_scales_delegate_to_myo_sim() -> None:
    # leg inertia rescales the trunk bodies, phantoms included, after the phantom fix
    cfg = FullbodyV2SpecConfig(enable_leg_inertia=False)
    assert _digest(build_fullbody_v2_spec(dataclasses.replace(cfg, scales={}))) == (
        _digest(build_fullbody_v2_spec(cfg))
    )
    nominal = build_fullbody_v2_spec(cfg).compile()
    scaled = build_fullbody_v2_spec(
        dataclasses.replace(cfg, scales={"humerus_r": 1.1})
    ).compile()
    ulna = nominal.body("ulna_r").id
    np.testing.assert_allclose(
        scaled.body_pos[ulna], 1.1 * nominal.body_pos[ulna], rtol=1e-12
    )
    # The phantom fix runs before scaling, so scaling sees a corrected arm.
    np.testing.assert_array_equal(
        scaled.body_inertia[scaled.body("humphant_r").id], [1e-4] * 3
    )


@pytest.mark.parametrize(
    "kwargs",
    [{"integrator": "rk4"}, {"sim_dt": 0.0}, {"iterations": 0}, {"variant": "v2_flex"}],
)
def test_config_rejects_invalid_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        FullbodyV2SpecConfig(**kwargs)
