# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Calf strength variants: soleus and gastrocnemius refitted to plantarflexion strength across knee angle."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from myosuite.core.fullbody_v2 import build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import strength_variants as sv
from myosuite.physics import elastic_muscle as em

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "fullbody_v2"
CALF = {
    "ref_male_calf_rigid": "ref_male_wide_rigid",
    "ref_male_calf_elastic": "ref_male_wide_elastic",
}
TRICEPS = ("soleus", "gasmed", "gaslat")
FLOOR_SHORTFALL = pytest.mark.xfail(
    strict=True,
    reason="fitted under the fibre-length floor: the slack shifts that keep the fibres "
    "long enough lose the measured strength at the two knee angles",
)
SLACK_CLAMP = pytest.mark.xfail(
    strict=True,
    reason="the gastrocnemius tendons go slack with the knee flexed and the ankle "
    "plantarflexed, leaving the fibres at the model's 0.25 clamp; tendons short "
    "enough to prevent it wreck strength, passive moments and walking fascicles",
)
CALF_PARAMS = {
    "ref_male_calf_rigid": pytest.param("ref_male_calf_rigid", marks=FLOOR_SHORTFALL),
    "ref_male_calf_elastic": pytest.param("ref_male_calf_elastic"),
}


def _fit_script():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "calf_strength_fit", SCRIPTS / "calf_strength_fit.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _names(cfg) -> list[str]:
    return [a.name for a in build_fullbody_v2_spec(cfg).actuators]


@pytest.mark.parametrize(("name", "parent"), list(CALF.items()))
def test_calf_variant_differs_from_its_parent_only_in_the_triceps_surae(
    name: str, parent: str
) -> None:
    ours, base = sv.strength_variant(name), sv.strength_variant(parent)
    names = _names(ours)
    calf = np.array([n[:-2] in TRICEPS for n in names])
    assert calf.sum() == 6
    for field in (
        "strength_factors",
        "tendon_slack_shifts",
        "max_velocity_factors",
        "passive_strain_shifts",
    ):
        a, b = getattr(ours, field), getattr(base, field)
        if b is None:
            assert a is None, field
            continue
        a, b = np.asarray(a), np.asarray(b)
        np.testing.assert_array_equal(a[~calf], b[~calf], err_msg=field)
    k = np.asarray(ours.strength_factors)
    rec = sv.load_strength_variants()["variants"][name]
    for i in np.flatnonzero(calf):
        base_name = names[i][:-2]
        assert k[i] == pytest.approx(rec["muscle_multipliers"][base_name])
        assert ours.tendon_slack_shifts[i] == pytest.approx(
            rec["muscle_slack_shifts"][base_name]
        )
    assert dict(ours.elastic_tendon_strain) == dict(base.elastic_tendon_strain)


@pytest.mark.parametrize("name", list(CALF))
def test_calf_record_is_within_its_fit_bounds(name: str) -> None:
    fit = _fit_script()
    rec = sv.load_strength_variants()["variants"][name]
    lo, hi = fit.K_BOUNDS
    for k in rec["calf_fit"]["k_relative_to_parent"].values():
        assert lo < k < hi
    s_lo, s_hi = fit.SLACK_GRID[:2]
    for s in rec["calf_fit"]["slack_shift_relative_to_parent"].values():
        assert s_lo - 1e-9 <= s <= s_hi + 1e-9
    assert rec["calf_fit"]["parent"] == CALF[name]


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("ref_male_calf_rigid"),
        pytest.param("ref_male_calf_elastic", marks=SLACK_CLAMP),
    ],
)
def test_calf_fibres_stay_physically_long_over_the_ankle_and_knee_range(
    name: str,
) -> None:
    """No soleus or gastrocnemius fibre goes below the measured-fascicle floor anywhere in the ankle, knee and
    subtalar range (relaxed or fully active)."""
    fit = _fit_script()
    model = em.compile_spec(build_fullbody_v2_spec(sv.strength_variant(name)))
    shortest = fit.shortest_fibres(model)
    print(name, {k: round(v, 3) for k, v in shortest.items()})
    for muscle, length in shortest.items():
        assert length >= fit.FIBRE_FLOOR - 1e-6, muscle


def test_mechanics_value_prefers_the_muscle_entry() -> None:
    rec = {
        "slack_shifts": {"Ankle-Plantarflexor": 0.1},
        "muscle_slack_shifts": {"soleus": 0.3},
    }
    assert sv.mechanics_value(rec, "slack_shifts", "soleus_l", 0.0) == 0.3
    assert sv.mechanics_value(rec, "slack_shifts", "fhl_r", 0.0) == 0.1
    assert sv.mechanics_value(rec, "slack_shifts", "vaslat_r", 0.0) == 0.0
    assert sv.mechanics_value(rec, "velocity_factors", "soleus_r", 1.0) == 1.0


def _medians(name: str) -> dict:
    fit = _fit_script()
    model = em.compile_spec(build_fullbody_v2_spec(sv.strength_variant(name)))
    curves = fit.prepare(model, fit.measured_curves())
    parts = [fit.contributions(c, {}) for c in curves]
    return fit.summary(curves, parts, (1.0, 1.0))


@pytest.mark.biomech_refs("joint_strength")
@pytest.mark.parametrize("name", list(CALF))
def test_calf_body_reproduces_its_fit(name: str) -> None:
    got = _medians(name)
    rec = sv.load_strength_variants()["variants"][name]["calf_fit"]
    for cls, want in rec["model_over_measured"].items():
        assert got[cls]["ratio_median"] == pytest.approx(want["ratio_median"], abs=1e-3)


@pytest.mark.biomech_refs("joint_strength")
@pytest.mark.parametrize("name", list(CALF_PARAMS.values()))
def test_calf_body_has_the_measured_plantarflexion_strength_at_both_knee_angles(
    name: str,
) -> None:
    """The built body's median model / measured plantarflexion peak is 1 for knee-extended and knee-flexed
    curves of young men."""
    got = _medians(name)
    print(name, {k: round(v["ratio_median"], 3) for k, v in got.items()})
    for cls in ("extended", "flexed"):
        assert got[cls]["ratio_median"] == pytest.approx(1.0, abs=0.02), cls


@pytest.mark.biomech_refs("joint_strength")
@pytest.mark.parametrize("name", list(CALF_PARAMS.values()))
def test_calf_body_loses_strength_with_knee_flexion_as_measured_within_studies(
    name: str,
) -> None:
    """Within each study that tested the same subjects at several knee angles, the peak at a flexed knee over
    the peak with the knee extended matches the measured ratio within 0.06 (the fit only sees medians across
    studies)."""
    fit = _fit_script()
    model = em.compile_spec(build_fullbody_v2_spec(sv.strength_variant(name)))
    curves = fit.prepare(model, fit.measured_curves())
    by: dict[str, dict[float, tuple[float, float]]] = {}
    for c in curves:
        m = fit.model_curve(fit.contributions(c, {}), (1.0, 1.0))
        by.setdefault(c.study, {})[c.knee] = (m.max(), c.torque.max())
    checked = 0
    for study, peaks in by.items():
        if 0.0 not in peaks or max(peaks) < fit.KNEE_FLEXED:
            continue
        m0, d0 = peaks[0.0]
        for knee, (m, d) in peaks.items():
            if knee >= fit.KNEE_FLEXED:
                print(
                    f"{study} knee {knee:g}: model {m / m0:.2f}, measured {d / d0:.2f}"
                )
                assert m / m0 == pytest.approx(d / d0, abs=0.06), (study, knee)
                checked += 1
    assert checked >= 3
