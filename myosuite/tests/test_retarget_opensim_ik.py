"""The contact fit of ``scripts/mimic/retarget_opensim_ik.py`` (OpenSim IK to clips).

The unit tests need no data. The Camargo tests refit treadmill trials of one subject
and check the clip against its source: the stance feet must not slide, and the
walking speed must keep the same ratio to the belt at neighbouring belt speeds (the
ratio is the model's leg length against the subject's, the same in every trial).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import mujoco
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "mimic" / "retarget_opensim_ik.py"
CAMARGO = "gait/camargo2021/AB06/treadmill"
TRIALS = {
    1.20: "treadmill_07_01_speed120",
    1.25: "treadmill_08_01_speed125",
    1.30: "treadmill_01_01_speed130",
}


@pytest.fixture(scope="module")
def rt() -> ModuleType:
    spec = importlib.util.spec_from_file_location("retarget_opensim_ik", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.tier1
def test_clean_runs_drops_blips_and_fills_gaps(rt: ModuleType) -> None:
    x = np.zeros((40, 1), bool)
    x[0:12] = True  # edge stance run, kept
    x[15:17] = True  # 2-frame force spike in swing
    x[20:38] = True
    x[28:30] = False  # 2-frame dropout in stance
    out = rt._clean_runs(x, 5)[:, 0]
    assert out[0:12].all()
    assert not out[12:20].any()
    assert out[20:38].all()
    assert not out[38:].any()


@pytest.mark.tier1
def test_support_share(rt: ModuleType) -> None:
    stance = np.array([[True, True], [True, False], [False, False]])
    load = np.array([[300.0, 100.0], [500.0, 60.0], [0.0, 0.0]])
    np.testing.assert_allclose(
        rt._support_share(stance, load), [[0.75, 0.25], [1.0, 0.0], [0.0, 0.0]]
    )
    np.testing.assert_allclose(
        rt._support_share(stance, None), [[0.5, 0.5], [1.0, 0.0], [0.0, 0.0]]
    )


@pytest.mark.tier1
@pytest.mark.parametrize("geom", ["sphere", "capsule", "box", "ellipsoid", "cylinder"])
def test_lowest_point_matches_geom_bottom(rt: ModuleType, geom: str) -> None:
    from myosuite.core.retargeting import _geom_bottom

    size = {"sphere": "0.03", "capsule": "0.02 0.05", "box": "0.05 0.02 0.01",
            "ellipsoid": "0.05 0.02 0.03", "cylinder": "0.02 0.05"}[geom]  # fmt: skip
    m = mujoco.MjModel.from_xml_string(
        f"""<mujoco><worldbody><body pos="0 0 0.5" euler="20 35 -10">
        <freejoint/><geom type="{geom}" size="{size}"/></body></worldbody></mujoco>"""
    )
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    p = d.geom_xpos[0] + d.geom_xmat[0].reshape(3, 3) @ rt._lowest_point(m, d, 0)
    assert p[2] == pytest.approx(_geom_bottom(m, d, 0), abs=1e-9)


@pytest.mark.tier1
def test_smooth_path_follows_consistent_steps(rt: ModuleType) -> None:
    """Steps of a constant-speed path are met exactly (no acceleration to trade
    against); a 0.7 m/s^2 sway is followed to within :data:`SLIP_SD`."""
    n, dt = 200, 0.01
    t = dt * np.arange(n)
    steps = np.arange(n - 1)
    w = np.full(n - 1, 1.0 / (rt.SLIP_SD * dt))
    walk = 1.2 * t
    got = rt._smooth_path([(w, steps + 1, steps, np.diff(walk))], n, dt, True)
    np.testing.assert_allclose(got, walk, atol=1e-6)
    sway = 0.3 * np.sin(1.5 * t)
    got = rt._smooth_path([(w, steps + 1, steps, np.diff(sway))], n, dt, True)
    assert np.abs(np.diff(got - sway)).max() / dt < rt.SLIP_SD


@pytest.fixture(scope="module")
def refits(rt: ModuleType) -> dict[float, dict]:
    """Per belt speed: the refit's contact kinematics against the trial's stance (from
    the belts' force) and its speed over the IK's (belt included)."""
    from myosuite.core.fullbody_v2 import reference_data as rd

    out = {}
    for v, name in TRIALS.items():
        trial = rd.biomech_refs_path(CAMARGO, name)
        m, qpos, meta = rt.retarget_trial(trial, "myofullbody_v2", v)
        t = meta["header_time_frame0_s"] + np.arange(len(qpos)) / meta["frequency"]
        stance = rt.trial_stance(trial, t)["stance"]
        r = meta["residuals"]
        out[v] = {
            **rt._contact_kinematics(m, qpos, stance, 1.0 / meta["frequency"]),
            "speed_ratio": r["root_speed_mps_fitted"] / r["root_speed_mps_ik"],
            "touchdown_pct": touchdown_pct(rt._foot_contacts(m, qpos)[0], stance),
        }
    return out


def touchdown_pct(height: np.ndarray, stance: np.ndarray) -> float:
    """Mean time (% of a gait cycle, negative: before) from each heel strike (stance
    onset) to the first frame from 15 % of a cycle before it at which the striking
    foot's lowest point is within 5 mm of the floor (0 if none is)."""
    lags = []
    for s in range(2):
        hs = np.flatnonzero(np.diff(stance[:, s].astype(int)) == 1) + 1
        cycle = np.median(np.diff(hs))
        for a in hs[hs >= 0.15 * cycle]:
            lo = a - int(0.15 * cycle)
            low = np.flatnonzero(height[lo : a + 1, s] < 0.005)
            lags.append(100.0 * (lo + low[0] - a) / cycle if len(low) else 0.0)
    return float(np.mean(lags))


@pytest.mark.tier2
@pytest.mark.biomech_refs(*(f"{CAMARGO}/{t}" for t in TRIALS.values()))
def test_camargo_refit_keeps_the_stance_feet_still(rt: ModuleType, refits: dict) -> None:
    """A person on a treadmill does not slide on the belt: in the clip (belt motion
    added) the lowest point of a stance foot moves at under 3 cm/s (median), under
    2 cm/s in mid-stance, with no mean drift along the walk over 2 cm/s. It rests on
    the floor in mid-stance (median height under 3 mm) and the heel lands within
    15 mm of it (the model's 30 deg MTP range leaves the push-off toes of the other
    foot about 1 cm low; with the IK's locked MTP the landing heel floats 28 mm)."""
    for speed, k in refits.items():
        assert k["stance_slip_mps_median"] < 0.03, (speed, k)
        assert k["midstance_slip_mps_median"] < 0.02, (speed, k)
        assert abs(k["stance_slip_fwd_mps_mean"]) < 0.02, (speed, k)
        assert k["midstance_float_mm_median"] < 3.0, (speed, k)
        assert k["early_stance_float_mm_median"] < 15.0, (speed, k)
        assert k["penetration_mm"] < rt.PENETRATION_MM + 0.5, (speed, k)


@pytest.mark.tier2
@pytest.mark.biomech_refs(*(f"{CAMARGO}/{t}" for t in TRIALS.values()))
def test_camargo_refit_swing_foot_does_not_skim_the_floor(refits: dict) -> None:
    """The subject's heel marker comes within 5 mm of its height at the belt-force heel
    strike about 4 % of a cycle before it; the clip's striking foot may come within
    5 mm of the floor at most 6 % before (without the landing term, 8-9 %)."""
    for speed, k in refits.items():
        assert k["touchdown_pct"] > -6.0, (speed, k["touchdown_pct"])


@pytest.mark.tier2
@pytest.mark.biomech_refs(f"{CAMARGO}/{TRIALS[1.25]}")
def test_camargo_treadmill_gait_events_per_foot(rt: ModuleType) -> None:
    """Treadmill events come from each belt: left toe-offs are the left foot's (the
    trial's gcLeft ToeOff column repeats the right foot's), at 55-65 % of the left
    cycle, and heel strikes agree with gcLeft/gcRight within 10 ms."""
    from myosuite.core.fullbody_v2 import reference_data as rd

    trial = rd.biomech_refs_path(CAMARGO, TRIALS[1.25])
    ev, _ = rt.gait_events(trial)
    for side, name in (("left", "gcLeft"), ("right", "gcRight")):
        head, gc = rt._read_csv(trial / f"{name}_data.csv")
        ref = rt._events(gc[:, 0], gc[:, head.index("HeelStrike")])
        hs = ev[f"{side}_heel_strike"]
        lag = np.array([np.abs(hs - x).min() for x in ref[1:-1]])
        assert np.median(lag) < 0.01, (side, np.median(lag))
        to = ev[f"{side}_toe_off"]
        phase = [(x - hs[hs < x][-1]) / np.median(np.diff(hs)) for x in to if (hs < x).any()]
        assert 0.55 < np.median(phase) < 0.65, (side, np.median(phase))
    assert not np.allclose(ev["left_toe_off"][:5], ev["right_toe_off"][:5], atol=0.05)


@pytest.mark.tier2
@pytest.mark.biomech_refs(*(f"{CAMARGO}/{t}" for t in TRIALS.values()))
def test_camargo_refit_speed_follows_the_belt(refits: dict) -> None:
    """The fitted speed over the IK's (belt) speed is set by the model's leg length
    against the subject's, the same in every trial: it may differ by at most 0.03
    between 1.20, 1.25 and 1.30 m/s, and lies between 0.85 and 1.05 (AB06's hip is
    8 % higher than the model's on the subject's scaled OpenSim model)."""
    ratio = {v: k["speed_ratio"] for v, k in refits.items()}
    assert max(ratio.values()) - min(ratio.values()) < 0.03, ratio
    assert all(0.85 < r < 1.05 for r in ratio.values()), ratio
