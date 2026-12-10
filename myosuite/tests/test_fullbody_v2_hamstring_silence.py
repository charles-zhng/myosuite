"""Reproduction: the hamstrings of myofullbody_v2 stay silent in terminal swing.

People activate semitendinosus and biceps femoris in terminal swing to brake the
shank before heel strike (Gait120, Boo et al. 2025: right-leg surface EMG of 120 men,
as a fraction of each subject's maximal contraction). Two levels:

* No training: a static optimisation of the right-leg muscles over one measured
  walking cycle (Camargo et al. 2021, AB06 at 1.25 m/s: angles and inverse-dynamics
  moments) with the trainer's effort cost (``fullbody_v2`` preset: squared activation
  plus wasted torque), by ``scripts/fullbody_v2/hamstring_effort_analysis.py``.
  A control runs the same optimisation with the squared-activation term alone; it
  reaches the floor, which isolates the wasted-torque term as the cause.
* Trained policies: recorded CPU rollouts (``scripts/eval_fullbody_v2_biomech.py
  --save-rollout``) listed by ``$MYOSUITE_HAMSTRING_ROLLOUTS`` (a glob); skipped without.
  The median over the rollouts is scored, so one seed does not decide the result.

The target is the 5th percentile over subjects of the subject-mean EMG in terminal
swing (87-100 % of the cycle, Perry 1992), so a model below it is quieter than 95 %
of the measured men. Both channels must reach it. The realism assertions are strict
expected failures: a fix that brings the hamstrings into the measured range turns
them into unexpected passes.
"""

from __future__ import annotations

import glob
import importlib.util
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from myosuite.core.fullbody_v2.reference_data import biomech_refs_root

pytest.importorskip("myo_sim")
pytest.importorskip("scipy")

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.biomech_refs(
        "gait/gait120/derived_emg/gait120_emg_interp_LevelWalking.csv",
        "gait/camargo2021/AB06/treadmill/treadmill_08_01_speed125/id_data.csv",
    ),
]

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "fullbody_v2"
    / "hamstring_effort_analysis.py"
)
TERMINAL_SWING = (87.0, 100.0)
"""Terminal swing, % of the gait cycle from heel strike (Perry 1992)."""
CHANNELS = {"ST": "semiten_r", "BF": "bflh_r"}
"""Gait120 channel -> model muscle (``scripts/score_emg_gait120.py``)."""
ROLLOUTS_ENV = "MYOSUITE_HAMSTRING_ROLLOUTS"


def _analysis() -> ModuleType:
    spec = importlib.util.spec_from_file_location("hamstring_effort_analysis", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _window(phase_pct: np.ndarray) -> np.ndarray:
    return (phase_pct >= TERMINAL_SWING[0]) & (phase_pct <= TERMINAL_SWING[1])


@pytest.fixture(scope="module")
def emg_floor() -> dict[str, float]:
    """5th percentile over Gait120 subjects of the terminal-swing EMG (fraction of MVC)."""
    from myosuite.integrations import gait120  # noqa: PLC0415

    st = gait120.read_emg_steps(gait120.dataset_root(biomech_refs_root()))
    win = _window(np.arange(101.0))
    out = {}
    for ch in CHANNELS:
        k = st.muscles.index(ch)
        per_subject = [
            st.emg[st.subject == s][:, win, k].mean() for s in np.unique(st.subject)
        ]
        out[ch] = float(np.percentile(per_subject, 5))
    return out


@pytest.fixture(scope="module")
def static_optimization() -> dict[str, Any]:
    """Static optimisation of the default and calibrated rigid bodies, trainer cost and activation only."""
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant,
    )

    hse = _analysis()
    gait = hse.gait_cycle(biomech_refs_root(), 2.0, 5.0)
    out: dict[str, Any] = {"phase_pct": gait["phase_pct"]}
    for name, cfg in (
        ("myofullbody_v2", FullbodyV2SpecConfig()),
        ("myofullbody_v2_calibrated", strength_variant(hse.CALIBRATION)),
    ):
        model = build_fullbody_v2_spec(cfg).compile()
        w = (
            hse.EFFORT["wasted_torque"]
            / hse.EFFORT["activation"]
            * model.nu
            / model.body_subtreemass[0]
        )
        out[name] = hse.static_optimization(model, gait, wasted_weight=w)
        out[f"{name}/activation_only"] = hse.static_optimization(model, gait)
    return out


BODIES = ("myofullbody_v2", "myofullbody_v2_calibrated")


@pytest.mark.parametrize("body", BODIES)
def test_static_optimization_meets_the_measured_moments(
    static_optimization: dict[str, Any], body: str
) -> None:
    """Setup guard: the muscles produce the measured hip and knee moments (1 N m reserves stay small)."""
    so = static_optimization[body]
    rms = dict(zip(so["dofs"], so["reserve_rms_Nm"], strict=True))
    assert rms["hip_flexion"] < 2.0
    assert rms["knee_angle"] < 2.0


@pytest.mark.xfail(
    strict=True,
    reason="g39: under the trainer's effort cost the hamstrings stay below the measured terminal-swing EMG",
)
@pytest.mark.parametrize("body", BODIES)
def test_static_optimization_hamstrings_reach_measured_terminal_swing_emg(
    static_optimization: dict[str, Any], emg_floor: dict[str, float], body: str
) -> None:
    so = static_optimization[body]
    win = _window(static_optimization["phase_pct"])
    act = dict(zip(so["muscles"], np.array(so["activation"]), strict=True))
    for ch, muscle in CHANNELS.items():
        mean = float(act[muscle][win].mean())
        assert mean >= emg_floor[ch], (ch, muscle, mean, emg_floor[ch])


@pytest.mark.parametrize("body", BODIES)
def test_activation_only_optimization_reaches_measured_terminal_swing_emg(
    static_optimization: dict[str, Any], emg_floor: dict[str, float], body: str
) -> None:
    """Control: without the wasted-torque term the same optimisation recruits both hamstrings."""
    so = static_optimization[f"{body}/activation_only"]
    win = _window(static_optimization["phase_pct"])
    act = dict(zip(so["muscles"], np.array(so["activation"]), strict=True))
    for ch, muscle in CHANNELS.items():
        assert act[muscle][win].mean() >= emg_floor[ch], (ch, muscle)


def _terminal_swing_activation(path: str) -> dict[str, float]:
    from myosuite.biomechanics import emg_cohort as ec  # noqa: PLC0415
    from myosuite.biomechanics.rollout_record import load_rollout  # noqa: PLC0415

    r = load_rollout(path)
    cyc = np.asarray(r["gait_cycles_r"], dtype=float).reshape(-1, 2)
    cyc = cyc[cyc[:, 0] >= 1.0]
    assert len(cyc), f"no right gait cycle after 1 s in {path}"
    names = [str(n) for n in r["muscle_names"]]
    win = _window(np.linspace(0.0, 100.0, 101))
    out = {}
    for ch, muscle in CHANNELS.items():
        curve = ec.cycle_curves(
            np.asarray(r["activation"])[:, names.index(muscle)],
            np.asarray(r["time"]),
            cyc,
            101,
        )[:, :, 0].mean(0)
        out[ch] = float(curve[win].mean())
    return out


@pytest.mark.xfail(
    strict=True,
    reason="g39: trained policies leave the hamstrings silent in terminal swing",
)
def test_policy_hamstrings_reach_measured_terminal_swing_emg(
    emg_floor: dict[str, float],
) -> None:
    pattern = os.environ.get(ROLLOUTS_ENV, "")
    paths = sorted(glob.glob(pattern)) if pattern else []
    if not paths:
        pytest.skip(f"set {ROLLOUTS_ENV} to a glob of recorded *_cpu.npz rollouts")
    per = [_terminal_swing_activation(p) for p in paths]
    for ch, muscle in CHANNELS.items():
        median = float(np.median([x[ch] for x in per]))
        assert median >= emg_floor[ch], (ch, muscle, median, emg_floor[ch])
