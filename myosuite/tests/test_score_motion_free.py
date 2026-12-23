# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""The pass rules and gait measures of ``scripts/score_motion_free.py`` on synthetic data."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.tier2

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "score_motion_free.py"


@pytest.fixture(scope="module")
def smf():
    spec = importlib.util.spec_from_file_location("score_motion_free", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _subjects(n: int = 30, noise: float = 0.1, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = np.linspace(0, 2 * np.pi, 101)
    amp, shift = 1 + noise * rng.normal(size=n), noise * rng.normal(size=n)
    return amp[:, None] * np.sin(p + shift[:, None])


def test_curve_rule_limits(smf) -> None:
    """The cohort's mean passes; a late, a flat or an oversized curve fails."""
    x = _subjects()
    mean = x.mean(0)
    assert smf.curve_rule(mean, x)["pass"]
    late, large = smf.curve_rule(np.roll(mean, 20), x), smf.curve_rule(2 * mean, x)
    assert not late["pass"] and late["r"] < late["r_min"]
    assert not large["pass"] and large["r"] > large["r_min"]  # only the RMSE fails
    held_out = [smf.curve_rule(x[i], np.delete(x, i, 0))["pass"] for i in range(len(x))]
    assert 0.8 <= np.mean(held_out) < 1.0


def test_scalar_rule_edges(smf) -> None:
    assert smf.scalar_rule(1.9, 1.0, 0.5, 9)["pass"]
    assert not smf.scalar_rule(2.1, 1.0, 0.5, 9)["pass"]


def test_grade_needs_two_sets_that_agree(smf) -> None:
    a, b = _subjects(seed=0), _subjects(seed=1)
    mean = a.mean(0)
    both = smf.measure(mean, {"a": a, "b": b})
    assert both["grade"] == "gating" and both["pass"]
    assert smf.measure(mean, {"a": a})["grade"] == "informational"
    split = smf.measure(mean, {"a": a, "b": np.roll(b, 30, axis=1)})
    assert split["grade"] == "informational" and not split["pass"]
    few = smf.measure(1.0, {"a": np.array([1.0, 1.1, np.nan]), "b": np.arange(6.0)})
    assert set(few["vs"]) == {"b"}


def test_force_measures_of_a_known_step(smf) -> None:
    """Stance 0.6 s of a 1 s cycle with peaks 1.2 and 1.1 BW and a 0.1 s linear loading."""
    t = np.arange(0, 3.001, 0.005)
    phase = t % 1.0
    fz = np.interp(phase, [0, 0.1, 0.3, 0.5, 0.6, 1.0], [0, 1.2, 0.8, 1.1, 0, 0])
    cyc, off = smf.cycles_and_stance(np.arange(4.0), np.arange(4.0) + 0.6, 0.0, 3.0)
    assert cyc.tolist() == [[0, 1], [1, 2], [2, 3]]
    m = smf.force_measures(np.stack([fz, 0.1 * fz], 1), t, cyc, off)
    assert m["stance fraction"] == pytest.approx(0.6)
    assert m["first vertical force peak"] == pytest.approx(1.2)
    assert m["second vertical force peak"] == pytest.approx(1.1)
    assert m["loading rate"] == pytest.approx(12.0, rel=1e-6)
    assert m["vertical ground force"][10] == pytest.approx(1.2, abs=1e-6)


def test_quick_strides_are_scored(smf) -> None:
    """Strides of 0.5 s count: a policy without a reference clip may step faster than the
    recorded walks behind the other scripts' 0.6 s minimum."""
    hs = np.arange(2.0, 9.9, 0.5)
    r = {
        "heel_strike_r": hs, "toe_off_r": hs + 0.3, "time": np.arange(1, 501) * 0.02,
        "gait_cycles_r": np.zeros((0, 2)),
    }  # fmt: skip
    cycles = smf.gait_cycles(r, "r", 2.0)
    np.testing.assert_allclose(np.diff(cycles, axis=1), 0.5)
    assert len(cycles) == len(hs) - 1
    assert len(smf.cycles_and_stance(hs, hs + 0.3, 2.0, 10.0)[0]) == len(hs) - 1


def test_records_an_episode_without_a_clip(smf, tmp_path) -> None:
    """The recorder writes the rollout layout without ``ref_*`` fields; on the midfoot body
    the foot force it takes the gait events from includes the forefoot."""
    import record_motion_free as rmf  # noqa: PLC0415  (scripts/ is on sys.path)

    from myosuite.biomechanics.rollout_record import load_rollout  # noqa: PLC0415

    body = {"enable_midfoot": True, "enable_heel_pad": True}
    kw = {
        "preset": "fullbody_v2_motion_free",
        "body": body,
        "overrides": {"episode_length_s": 0.3},
    }
    meta = {
        "env_id": "myoFullBodyDirectionalV2-v0", "step_dt": 0.02,
        "task_kwargs": json.dumps(kw),
    }  # fmt: skip
    env = rmf.build_env(meta)
    try:
        u = env.unwrapped
        assert not u.task.motor_noise.enabled
        nu = u.model.nu
        paths = rmf.record(
            env, lambda obs: np.full(nu, 0.1), "constant", range(2), tmp_path / "ep"
        )
        rep = rmf.ev.replay(env, rmf.play(env, lambda obs: np.full(nu, 0.1), 0))
    finally:
        env.close()
    r = load_rollout(paths[0])
    assert len(paths) == 2 and r["qpos"].shape == (15, u.model.nq)
    assert "ref_qpos" not in r and any("ref_*" in str(x) for x in r["absent"])
    np.testing.assert_allclose(r["forward_axis"], [1.0, 0.0, 0.0])
    for s in "rl":
        np.testing.assert_allclose(
            np.abs(rep.grf[s][:, 2]), r[f"grf_{s}"][:, 2], atol=1e-3 * 827
        )


def test_limit_and_spine_report(smf) -> None:
    """The thoracic stop's torque enters as a moment on the region's total angle, with the
    share of time on each side; flexion is positive."""
    from myosuite.core.fullbody_v2 import thoracic_spine  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        compiled_body,
        resolve_model,
    )

    m = compiled_body(resolve_model(V2_MODEL))
    names = [m.joint(int(j)).name for j in m.dof_jntid]
    f = np.zeros((10, m.nv))
    f[:6, names.index("T7_T8_FE")] = 100.0
    f[8:, names.index("knee_angle_r")] = -5.0
    rep = smf.limit_report(m, names, f)
    q = m.qpos0.copy()
    q = thoracic_spine.rhythm_qpos(m, "FE", -np.radians(20.0), q)
    share = q[m.joint("T7_T8_FE").qposadr[0]] / -np.radians(20.0)
    t8 = rep["joint limits"]["T7_T8_FE"]
    assert t8["peak"] == pytest.approx(100.0 * share, rel=1e-3) and share < 0.2
    assert (t8["time_on_lower"], t8["time_on_upper"]) == (0.6, 0.0)
    knee = rep["joint limits"]["knee_angle_r"]
    assert knee["mean"] == pytest.approx(1.0) and knee["time_on_upper"] == 0.2
    assert smf.spine_flexion(m, q[None])["thoracic"]["mean"] == pytest.approx(20.0)


def test_no_verdict_without_walking(smf) -> None:
    """Falls or the wrong speed withhold the verdict, whatever the measures say."""
    t = np.arange(1, 51) * 0.02
    fall = {
        "time": t, "terminated": True, "forward_axis": np.array([1.0, 0, 0]),
        "qpos": np.stack([0.2 * t, 0 * t, 0 * t + 0.9], 1),
    }  # fmt: skip
    rep = smf.score([fall], Path("."), 2.0, 10.0)
    assert not rep["walks"] and rep["conditions"] == {"falls": False, "speed": False}
    assert rep["measures"] == {} and "no complete episode" in rep["verdict"]
    assert "0 of 1 episodes" in smf.markdown(rep)
