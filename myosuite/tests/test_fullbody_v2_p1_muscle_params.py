"""Native arm, hand and torso muscle force parameters (``muscle_params`` pass), CPU."""

from __future__ import annotations

import dataclasses
import functools
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import fullbody_parity as fp
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import muscle_params as mp
from myosuite.core.fullbody_v2.symmetry import check_symmetry

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

ON = FullbodyV2SpecConfig(
    enable_v4_wraps=True, enable_muscle_params=True, enable_fingers=False
)
OFF = dataclasses.replace(ON, enable_muscle_params=False)
FINGERS = dataclasses.replace(ON, enable_fingers=True)
SPINE = dataclasses.replace(
    FINGERS, enable_flexible_spine=True, spine_compliant_axes=()
)
COMPLIANT = dataclasses.replace(ON, enable_flexible_spine=True)

REFS = Path(
    os.environ.get(
        "MYOSUITE_BIOMECH_REFS",
        "$MYOSUITE_BIOMECH_REFS",
    )
)
DERIVED = REFS / "opensim_models" / "derived"


@functools.cache
def model(cfg: FullbodyV2SpecConfig) -> mujoco.MjModel:
    return build_fullbody_v2_spec(cfg).compile()


def owned_ids(m: mujoco.MjModel) -> list[int]:
    names = [m.actuator(a).name for a in range(m.nu)]
    return [names.index(n) for n in mp.owned_muscles(names)]


def needs_refs() -> None:
    if not (REFS / "manifest.json").is_file():
        pytest.skip("biomech_refs not available")


# ------------------------------------------------------------------ structure


@pytest.mark.parametrize("cfg", [ON, FINGERS], ids=["no_fingers", "fingers"])
def test_every_owned_muscle_gets_its_row(cfg: FullbodyV2SpecConfig) -> None:
    m = model(cfg)
    _, rows = mp.load_table()
    for a in owned_ids(m):
        row = rows[m.actuator(a).name]
        np.testing.assert_allclose(m.actuator_gainprm[a, :9], row.prm())
        np.testing.assert_allclose(m.actuator_biasprm[a, :9], row.prm(passive=True))
        np.testing.assert_allclose(m.actuator_lengthrange[a], [row.lr_min, row.lr_max])


def test_owned_muscle_counts() -> None:
    """Fingers off: 64 MoBL-ARMS + 210 Christophy; on: + 36 forearm/hand + 26 rule (c)."""
    assert len(owned_ids(model(ON))) == 64 + 210
    assert len(owned_ids(model(FINGERS))) == 100 + 210 + 26
    _, rows = mp.load_table()
    assert len(rows) == 100 + 210 + 26


def test_leg_muscles_and_everything_else_are_untouched() -> None:
    a, b = model(ON), model(OFF)
    owned = np.zeros(a.nu, bool)
    owned[owned_ids(a)] = True
    for f in ("actuator_gainprm", "actuator_biasprm", "actuator_lengthrange"):
        np.testing.assert_array_equal(getattr(a, f)[~owned], getattr(b, f)[~owned])
    for f in ("actuator_dynprm", "actuator_gear", "tendon_lengthspring", "jnt_range"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))


def test_neck_muscles_are_left_alone() -> None:
    """The neck pass's Mortensen muscles keep their own parameters."""
    neck = dataclasses.replace(ON, enable_neck=True)
    a = model(neck)
    b = model(dataclasses.replace(neck, enable_muscle_params=False))
    base = {model(ON).actuator(i).name for i in range(model(ON).nu)}
    added = [a.actuator(i).name for i in range(a.nu) if a.actuator(i).name not in base]
    assert added
    assert not set(added) & set(mp.owned_muscles(added))
    ids = [a.actuator(n).id for n in added]
    for f in ("actuator_gainprm", "actuator_biasprm", "actuator_lengthrange"):
        np.testing.assert_array_equal(getattr(a, f)[ids], getattr(b, f)[ids])


def test_default_build_runs_the_pass() -> None:
    assert FullbodyV2SpecConfig().enable_muscle_params


def test_left_mirrors_right_exactly() -> None:
    _, rows = mp.load_table()
    for name, row in rows.items():
        if name.endswith("_l"):
            right = rows.get(name[:-2]) or rows[name[:-2] + "_r"]
            assert dataclasses.replace(row, muscle=right.muscle) == right


def test_pass_is_idempotent() -> None:
    cfg = ON
    spec = build_fullbody_v2_spec(cfg)
    before = spec.compile()
    after = mp.apply(spec, cfg).compile()
    for f in ("actuator_gainprm", "actuator_biasprm", "actuator_lengthrange"):
        np.testing.assert_array_equal(getattr(before, f), getattr(after, f))


def test_requires_the_wrapping_pass() -> None:
    with pytest.raises(ValueError, match="enable_v4_wraps"):
        build_fullbody_v2_spec(dataclasses.replace(ON, enable_v4_wraps=False))


def test_mutation_non_muscle_actuator_raises() -> None:
    spec = build_fullbody_v2_spec(OFF)
    spec.actuator("DELT2").set_to_motor()
    with pytest.raises(ValueError, match="DELT2"):
        mp.apply(spec, ON)


def test_moment_arms_and_lengths_are_unchanged() -> None:
    """The pass edits force parameters only: paths, moment arms and gears are equal."""
    a, b = (
        model(FINGERS),
        model(dataclasses.replace(FINGERS, enable_muscle_params=False)),
    )
    pa, pb = fp.KinematicProbe(a), fp.KinematicProbe(b)
    rng = np.random.default_rng(0)
    joints = fp.independent_joints(a, pa.couplings)
    for _ in range(50):
        q = pa.default_qpos()
        for j in joints:
            q[a.jnt_qposadr[j]] = rng.uniform(*fp.joint_sweep_range(a, j))
        pa.set(q)
        pb.set(q)
        np.testing.assert_array_equal(pa.data.ten_length, pb.data.ten_length)
        np.testing.assert_array_equal(pa.moment(), pb.moment())


@pytest.mark.parametrize("cfg", [ON, SPINE], ids=["default", "reconciled_spine"])
def test_symmetry(cfg: FullbodyV2SpecConfig) -> None:
    check_symmetry(model(cfg))


# ------------------------------------------------------------------ parameters


@pytest.mark.parametrize("cfg", [FINGERS, SPINE], ids=["default", "reconciled_spine"])
def test_lengthrange_brackets_the_paths(cfg: FullbodyV2SpecConfig) -> None:
    """A fresh sweep (other seed) stays inside every stored ``lengthrange``."""
    m = model(cfg)
    ids = owned_ids(m)
    lo, hi = mp.path_length_ranges(m, ids, n_random=300, seed=1)
    lr = m.actuator_lengthrange[ids]
    bad = [
        (m.actuator(a).name, lr[k].tolist(), lo[k], hi[k])
        for k, a in enumerate(ids)
        if not (lr[k, 0] <= lo[k] and hi[k] <= lr[k, 1])
    ]
    assert not bad, bad[:10]


def test_passive_force_at_neutral_is_small() -> None:
    """Upright, arms hanging, zero activation: every owned muscle below
    :data:`PASSIVE_AT_NEUTRAL` of its peak force (DELT2 was 62 %)."""
    m = model(FINGERS)
    probe = fp.KinematicProbe(m)
    probe.set(probe.default_qpos())
    ids = owned_ids(m)
    frac = probe.muscle_force(ids, 0.0) / m.actuator_gainprm[ids, 2]
    worst = int(np.argmax(frac))
    assert frac[worst] <= mp.PASSIVE_AT_NEUTRAL + 1e-6, m.actuator(ids[worst]).name


def test_sourced_force_and_optimal_length_match_opensim() -> None:
    """``F = F_max cos(alpha_0)`` and ``L0 = l_opt`` for every rule (a) muscle."""
    from myosuite.core.fullbody_v2.data.opensim_params import (
        compare_with_mujoco,
        load_muscle_params,
    )

    m = model(FINGERS)
    _, rows = mp.load_table()
    diffs = compare_with_mujoco(m, load_muscle_params(m))
    sourced = [
        d for d in diffs if rows.get(d.name) and rows[d.name].rule.startswith("a")
    ]
    assert len(sourced) == 100 + 210
    for d in sourced:
        assert d.f_max_ratio == pytest.approx(1.0, rel=1e-6), d.name
        assert d.l_opt_ratio == pytest.approx(1.0, rel=1e-6), d.name


def test_rule_c_muscles_operate_on_the_plateau() -> None:
    """Placeholder-sourced and unsourced hand muscles: the swept range maps onto
    :data:`RULE_C_RANGE`, padded by the ``lengthrange`` margin."""
    _, rows = mp.load_table()
    rule_c = [r for r in rows.values() if r.rule == "c"]
    assert len(rule_c) == 26
    lo, hi = mp.RULE_C_RANGE
    for r in rule_c:
        pad = max(mp.RANGE_MARGIN * (hi - lo), mp.MIN_PAD / r.l_opt)
        r0, r1 = r.operating_range
        assert r0 == pytest.approx(lo - pad, abs=1e-6), r.muscle
        assert r1 == pytest.approx(hi + pad, abs=1e-6), r.muscle


def test_curve_helpers_match_mujoco() -> None:
    lm = np.linspace(0.0, 2.6, 261)
    prm = np.array([0.5, 1.5, 100.0, 1.0, 0.14, 1.63, 10.0, 1.35, 1.4])
    for k, x in enumerate(lm):
        L = 0.1 + (x - 0.5) * 0.1  # lengthrange 0.1-0.2 maps to 0.5-1.5
        g = mujoco.mju_muscleGain(L, 0.0, np.array([0.1, 0.2]), 1.0, prm)
        b = mujoco.mju_muscleBias(L, np.array([0.1, 0.2]), 1.0, prm)
        assert g == pytest.approx(-100.0 * mp.mujoco_active_fl(x, 0.14, 1.63), abs=1e-9)
        assert b == pytest.approx(
            -100.0 * mp.mujoco_passive_fl(x, 1.63, 1.35), abs=1e-9
        )


# ------------------------------------------------------------ against OpenSim


@functools.cache
def _ref_lengths(source: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return mp.reference_lengths(model(OFF), DERIVED, source)


@pytest.mark.parametrize("source", ["mobl_arms", "christophy2012_lumbar_c210"])
def test_tendon_lengths_still_reproduce_opensim_fibre_lengths(source: str) -> None:
    """Re-deriving ``LT`` on the current paths gives the table's (staleness check:
    a path edit since the table was generated fails here)."""
    needs_refs()
    _, rows = mp.load_table()
    from myosuite.core.fullbody_v2.data.opensim_params import load_source_table

    _, params = load_source_table(source)
    for name, (l_os, l_mj) in _ref_lengths(source).items():
        if name.endswith("_l"):
            continue  # mirrored from the right side
        row = rows[name]
        p = params[row.source.split(":", 1)[1]]
        lnorm = mp.rigid_fiber_length(l_os, p.l_opt, p.l_ts, p.alpha_0)
        lt = float(np.median(l_mj - p.l_opt * lnorm))
        shift = float(row.diagnostics["guard_shift_m"] or 0.0)
        assert row.l_tendon == pytest.approx(lt + shift, abs=1e-6), name


def test_curve_fit_reproduces_the_shipped_shapes() -> None:
    needs_refs()
    import csv
    import json

    shipped = json.loads(mp.CURVES_FILE.read_text())["families"]
    for fam, fit in shipped.items():
        with (DERIVED / fam / "muscle_params.csv").open() as fh:
            f_max = {
                r["muscle"]: float(r["max_isometric_force_n"])
                for r in csv.DictReader(fh)
            }
        new = mp.fit_curve_shape(mp.curve_samples(DERIVED / fam, f_max))
        for k in ("lmin", "lmax", "passive_lmax", "fpmax"):
            assert new[k] == fit[k], (fam, k)


@pytest.mark.slow
def test_regenerate_reproduces_the_table(tmp_path: Path) -> None:
    needs_refs()
    table, curves = mp.regenerate_tables(REFS, tmp_path)
    assert table.read_text() == mp.TABLE_FILE.read_text()
    assert curves.read_text() == mp.CURVES_FILE.read_text()


# ------------------------------------------------------------------ dynamics


@pytest.mark.parametrize("integrator", ["discrete", "euler", "implicitfast"])
@pytest.mark.parametrize("excitation", ["none", "random"])
def test_five_second_rollouts_are_stable(integrator: str, excitation: str) -> None:
    m = model(dataclasses.replace(ON, integrator=integrator))
    s = fp.rollout_stats(m, duration=5.0, excitation=excitation)
    assert s["stable"], s


def test_compliant_spine_rollout_is_stable() -> None:
    s = fp.rollout_stats(model(COMPLIANT), duration=5.0, excitation="random")
    assert s["stable"], s
