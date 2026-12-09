# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``myosuite.biomechanics.fascicle_gait`` on synthetic cases with known answers, and the
ultrasound readers of ``myosuite.integrations.fascicle_ultrasound`` on the real data
(``biomech_refs``)."""

from __future__ import annotations

import numpy as np
import pytest

from myosuite.biomechanics import fascicle_gait as fg
from myosuite.physics import elastic_muscle as em

pytestmark = pytest.mark.tier1


def params(**kw: float) -> em.ElasticMuscleParams:
    """One gastrocnemius-like muscle."""
    base = {"f_max": 1000.0, "l_opt": 0.05, "l_ts": 0.4, "alpha_0": 0.3}
    base.update(kw)
    return em.ElasticMuscleParams.create(**base)


def test_excursion_known_curve() -> None:
    c = np.array([50.0, 52.0, 55.0, 53.0, 45.0, 40.0, 44.0, 50.0])
    e = fg.excursion(c)
    assert e["lengthening"] == pytest.approx(5.0)
    assert e["shortening"] == pytest.approx(15.0)
    assert (e["i_max"], e["i_min"]) == (2, 5)


def test_tendon_share_limits_and_mix() -> None:
    t = np.linspace(0, 1, 50)
    lmt = 0.45 + 0.01 * np.sin(2 * np.pi * t)
    assert fg.tendon_share(lmt, np.full_like(t, 0.05)) == pytest.approx(1.0)
    assert fg.tendon_share(lmt, lmt - 0.4) == pytest.approx(0.0)
    # Fibre takes a quarter of every change: share 0.75.
    assert fg.tendon_share(lmt, 0.05 + 0.25 * (lmt - 0.45)) == pytest.approx(0.75)
    mask = t < 0.5
    assert fg.tendon_share(lmt, 0.05 + 0.25 * (lmt - 0.45), mask) == pytest.approx(0.75)


def test_strain_at_force_inverts_tendon_curve() -> None:
    p = params(tendon_strain=0.049)
    assert fg.strain_at_force(p, p.f_max)[0] == pytest.approx(0.049, abs=1e-8)
    for f in (50.0, 300.0, 700.0):
        e = fg.strain_at_force(p, f)[0]
        assert p.f_max[0] * em.tendon_force_length(1.0 + e, p)[0] == pytest.approx(
            f, rel=1e-6
        )
    soft = params(tendon_strain=0.1)
    assert fg.strain_at_force(soft, 500.0)[0] > fg.strain_at_force(p, 500.0)[0]


def test_series_from_state_geometry() -> None:
    p = params()
    lf = np.array([[0.05], [0.045]])
    lmt = np.array([[0.46], [0.455]])
    s = fg.series_from_state(p, lf, lmt, np.full((2, 1), 0.2), np.zeros((2, 1)))
    sin = np.sin(0.3) * 0.05 / lf
    np.testing.assert_allclose(np.sin(s.pennation), sin, rtol=1e-12)
    np.testing.assert_allclose(
        s.tendon_length, lmt - lf * np.cos(s.pennation), rtol=1e-12
    )
    np.testing.assert_allclose(s.tendon_strain, s.tendon_length / 0.4 - 1.0, rtol=1e-12)
    np.testing.assert_allclose(
        s.tendon_force, 1000.0 * em.tendon_force_length(s.tendon_length / 0.4, p)
    )
    np.testing.assert_allclose(s.force_velocity, 1.0, atol=1e-12)
    np.testing.assert_allclose(s.active_force_length[0], 1.0, atol=1e-9)


@pytest.mark.parametrize("act", [0.0, 0.5])
def test_simulate_constant_length_reaches_equilibrium(act: float) -> None:
    p = params()
    lmt = np.full((400, 1), 0.452)
    s = fg.simulate_mtu(
        p, lmt, np.full((400, 1), act), 0.002, activation0=np.array([act])
    )
    iso = em.isometric_state(p, lmt[0], act)
    assert s.fiber_length[-1, 0] == pytest.approx(iso.fiber_length[0] * 0.05, rel=1e-6)
    assert s.tendon_force[-1, 0] == pytest.approx(iso.tension[0], rel=1e-5)
    assert abs(s.fiber_velocity[-1, 0]) < 1e-8


def test_simulate_stiff_tendon_follows_mtu_and_soft_tendon_absorbs() -> None:
    """A ramp of the MTU: a nearly rigid tendon passes it to the fibre; a soft one under
    load takes most of it."""
    t = np.arange(0, 1.0, 0.002)
    lmt = (0.455 + 0.01 * t)[:, None]
    u = np.full_like(lmt, 0.5)
    stiff = fg.simulate_mtu(params(tendon_strain=0.002), lmt, u, 0.002)
    soft = fg.simulate_mtu(params(tendon_strain=0.2), lmt, u, 0.002)
    for s, lo, hi in ((stiff, 0.0, 0.15), (soft, 0.6, 1.0)):
        along = s.fiber_length[:, 0] * np.cos(s.pennation[:, 0])
        share = fg.tendon_share(lmt[100:, 0], along[100:])
        assert lo <= share <= hi, share
    # The ramp lengthens the stiff muscle's fibre at its rate along the line of action.
    v = np.median(stiff.fiber_velocity[100:, 0] * np.cos(stiff.pennation[100:, 0]))
    assert v == pytest.approx(0.01, rel=0.1)


def test_operating_point_constant_series() -> None:
    p = params()
    n = 10
    lf = np.full((n, 1), 0.05)
    s = fg.series_from_state(
        p, lf, np.full((n, 1), 0.46), np.full((n, 1), 0.3), np.full((n, 1), -0.05)
    )
    op = fg.operating_point(s, p, np.ones(n, bool))
    assert op["lm_mean"][0] == pytest.approx(1.0)
    assert op["v_mean"][0] == pytest.approx(-0.05 / (0.05 * 10.0))
    assert op["fv_mean"][0] == pytest.approx(s.force_velocity[0, 0])
    assert op["fl_wmean"][0] == pytest.approx(s.active_force_length[0, 0])


@pytest.mark.biomech_refs("ultrasound/hamard2021/data/JEB_2021/Data.mat")
def test_hamard2021_conventions() -> None:
    """Real data: 15 participants, cycle from heel strike; MG fascicle about 45-60 mm at
    heel strike that shortens by roughly 10-20 mm to a minimum near push-off; pennation
    in degrees; EMG a fraction of MVC peaking in late stance."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import fascicle_ultrasound as fu  # noqa: PLC0415

    h = fu.read_hamard2021(
        biomech_refs_root() / "ultrasound/hamard2021/data/JEB_2021/Data.mat"
    )
    mg = h[("MG", "level")]
    assert len(mg.subjects) == 15 and mg.length_mm.shape == (15, 101)
    np.testing.assert_allclose(mg.length_mm[:, -1], mg.length_mm[:, 0])
    assert 40 < mg.length_mm[:, 0].mean() < 65
    np.testing.assert_allclose(mg.length_rel[:, 0], 1.0, atol=0.05)
    mean = mg.length_mm.mean(0)
    e = fg.excursion(mean)
    assert 8 < e["shortening"] < 25 and 45 <= e["i_min"] <= 75
    assert 15 < mg.pennation_deg.mean() < 40
    # Velocity is the derivative of length (mm/s) over a ~1.1 s stride.
    d = np.gradient(mean[:-1]) * 100 / 1.1
    assert np.corrcoef(d, mg.velocity_mm_s.mean(0)[:-1])[0, 1] > 0.8
    emg = mg.emg_mvc.mean(0)
    assert 0.05 < emg.max() < 1.0 and 25 <= int(np.argmax(emg)) <= 55
    assert h[("LG", "level")].emg_mvc.mean(0).max() < emg.max()


@pytest.mark.biomech_refs("ultrasound/bohm2023_soleus_running/data_Soleusrunning.mat")
def test_bohm2023_conventions() -> None:
    """Real data: 14 runners at 3 m/s, stance curves of 101 points, soleus fascicle
    below its optimal length and shortening through stance (velocity negative)."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import fascicle_ultrasound as fu  # noqa: PLC0415

    b = fu.read_bohm2023(
        biomech_refs_root()
        / "ultrasound/bohm2023_soleus_running/data_Soleusrunning.mat"
    )
    r3 = b["run3"]
    assert r3["fascicleLengthNorm"].shape == (14, 101)
    lm = r3["fascicleLengthNorm"].mean(0)
    assert 0.5 < lm.min() and lm.max() < 1.1 and lm[0] > lm[-1]
    assert (r3["fascicleVelocityNorm"].mean(1) < 0).all()
    assert 0.0 <= r3["FLpotential"].min() and r3["FLpotential"].max() <= 1.0 + 1e-9
    assert 0.02 < np.ptp(r3["mtuLengthNorm"].mean(0)) < 2.0


@pytest.mark.biomech_refs("ultrasound/ankleimage_sbiad1482/ScientificData/Task 3")
def test_ankleimage_ta_conventions() -> None:
    """Real data: tibialis anterior pennation in degrees, dorsiflexion angle in degrees,
    and a tracked fascicle length far below a whole tibialis anterior fascicle (60-90
    mm): a segment of the fascicle in the image, so only its relative change is usable.
    Its sign against the ankle angle differs between trials, so it does not constrain
    the model."""
    from myosuite.core.fullbody_v2.reference_data import biomech_refs_root  # noqa: PLC0415
    from myosuite.integrations import fascicle_ultrasound as fu  # noqa: PLC0415

    trials = fu.read_ankleimage_ta(
        biomech_refs_root() / "ultrasound/ankleimage_sbiad1482"
    )
    assert len(trials) >= 30 and len({t.subject for t in trials}) >= 8
    pa = np.concatenate([t.pa_deg for t in trials])
    assert 3 < np.median(pa) < 30
    assert np.median([np.ptp(t.angle_deg) for t in trials]) > 20
    fl = np.concatenate([t.fl_mm for t in trials if np.isfinite(t.fl_mm).all()])
    assert len(fl) and 2 < fl.min() and fl.max() < 45
