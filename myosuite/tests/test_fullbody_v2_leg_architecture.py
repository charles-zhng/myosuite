"""Opt-in Rajagopal leg architecture (``enable_opensim_leg_architecture``)."""

from __future__ import annotations

import csv
import dataclasses
import json

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import strength_variants as sv
from myosuite.core.fullbody_v2.data.opensim_params import load_source_table
from myosuite.core.fullbody_v2.leg_architecture import group_force_sums
from myosuite.core.fullbody_v2.muscle_params import rigid_fiber_length
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

ARCH = FullbodyV2SpecConfig.rigid(enable_opensim_leg_architecture=True)
"""The pass on the rigid body: it does nothing to the default's elastic legs."""
DERIVED = "opensim_models/derived/rajagopal2016"


def _muscles(model: mujoco.MjModel) -> dict[str, dict[str, float]]:
    out = {}
    for i in range(model.nu):
        if model.actuator_gaintype[i] != mujoco.mjtGain.mjGAIN_MUSCLE:
            continue
        lr, g = model.actuator_lengthrange[i], model.actuator_gainprm[i]
        l0 = (lr[1] - lr[0]) / (g[1] - g[0])
        out[model.actuator(i).name] = dict(
            f=g[2], l0=l0, lt=lr[0] - g[0] * l0, prm=g[:10].copy()
        )
    return out


@pytest.fixture(scope="module")
def models() -> tuple[dict, dict]:
    base = _muscles(build_fullbody_v2_spec(FullbodyV2SpecConfig.rigid()).compile())
    arch = _muscles(build_fullbody_v2_spec(ARCH).compile())
    return base, arch


def test_off_by_default() -> None:
    assert FullbodyV2SpecConfig().enable_opensim_leg_architecture is False
    assert (
        FullbodyV2SpecConfig.all_passes_off().enable_opensim_leg_architecture is False
    )


def test_lengths_are_rajagopal(models: tuple[dict, dict]) -> None:
    _, arch = models
    rows = load_source_table("rajagopal2016")[1]
    leg = [n for n in arch if n in rows]
    assert len(leg) == 80
    for n in leg:
        r = rows[n]
        assert arch[n]["l0"] == pytest.approx(r.l_opt, rel=1e-9), n
        want = r.l_ts + r.l_opt * (np.cos(r.alpha_0) - 1.0)
        assert arch[n]["lt"] == pytest.approx(want, abs=1e-9), n


def test_group_sums_kept_and_shares_rajagopal(models: tuple[dict, dict]) -> None:
    base, arch = models
    names = list(base)
    before = group_force_sums(names, [base[n]["f"] for n in names])
    after = group_force_sums(names, [arch[n]["f"] for n in names])
    assert before.keys() == after.keys()
    for k in before:
        assert after[k] == pytest.approx(before[k], rel=1e-9), k
    rows = load_source_table("rajagopal2016")[1]
    # inside a group the force ratio is Rajagopal's F_max cos(alpha) ratio
    for a, b in (
        ("vaslat_r", "vasint_r"),
        ("soleus_r", "gasmed_r"),
        ("glmax1_r", "glmax2_r"),
    ):
        ra, rb = rows[a], rows[b]
        want = ra.f_max * np.cos(ra.alpha_0) / (rb.f_max * np.cos(rb.alpha_0))
        assert arch[a]["f"] / arch[b]["f"] == pytest.approx(want, rel=1e-9)


def test_other_muscles_and_curves_untouched(models: tuple[dict, dict]) -> None:
    base, arch = models
    rows = load_source_table("rajagopal2016")[1]
    for n in base:
        if n in rows:
            np.testing.assert_array_equal(
                arch[n]["prm"][3:], base[n]["prm"][3:], err_msg=n
            )
        else:
            np.testing.assert_array_equal(arch[n]["prm"], base[n]["prm"], err_msg=n)


def test_idempotent() -> None:
    from myosuite.core.fullbody_v2 import leg_architecture  # noqa: PLC0415

    once = build_fullbody_v2_spec(ARCH)
    twice = leg_architecture.apply(build_fullbody_v2_spec(ARCH), ARCH)
    a, b = _muscles(once.compile()), _muscles(twice.compile())
    for n in a:
        np.testing.assert_allclose(b[n]["prm"], a[n]["prm"], rtol=1e-12, err_msg=n)


def test_composes_with_strength_variant() -> None:
    rigid = sv.strength_variant("ref_male_rigid")
    arch = sv.strength_variant("ref_male_rigid", ARCH)
    assert arch.strength_factors == rigid.strength_factors
    base = _muscles(build_fullbody_v2_spec(rigid).compile())
    cal = _muscles(build_fullbody_v2_spec(arch).compile())
    names = list(base)
    before = group_force_sums(names, [base[n]["f"] for n in names])
    after = group_force_sums(names, [cal[n]["f"] for n in names])
    for k in before:
        assert after[k] == pytest.approx(before[k], rel=1e-9), k


def test_needs_wrapping_pass() -> None:
    cfg = dataclasses.replace(ARCH, enable_v4_wraps=False, enable_muscle_params=False)
    with pytest.raises(ValueError, match="enable_v4_wraps"):
        build_fullbody_v2_spec(cfg)


def _opensim_samples(model: mujoco.MjModel) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """OpenSim and MuJoCo path lengths of the right leg at Rajagopal's staged poses."""
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        RAJAGOPAL_COORDINATE_MAP,
        KinematicProbe,
    )

    root = biomech_refs_root() / DERIVED
    poses = json.loads((root / "poses.json").read_text())
    probe = KinematicProbe(model)
    q0 = probe.default_qpos()
    joints = {model.joint(k).name for k in range(model.njnt)}
    adr = {
        c: int(model.jnt_qposadr[model.joint(j).id])
        for c, (j, _) in RAJAGOPAL_COORDINATE_MAP.items()
        if j in joints
    }
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    with (root / "moment_arms.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["muscle"].endswith("_r"):
                groups.setdefault(
                    (r["pose_id"], r["coordinate"], r["angle_rad"]), []
                ).append(r)
    out: dict[str, tuple[list[float], list[float]]] = {}
    for (pose, coord, angle), rows in groups.items():
        q = q0.copy()
        q[list(adr.values())] = 0.0
        for c, v in {**poses[pose], coord: float(angle)}.items():
            if c in adr:
                q[adr[c]] = float(v)
        probe.set(q, project=True)
        for r in rows:
            rec = out.setdefault(r["muscle"], ([], []))
            rec[0].append(float(r["mtu_length_m"]))
            rec[1].append(
                float(probe.data.actuator_length[model.actuator(r["muscle"]).id])
            )
    return {k: (np.array(a), np.array(b)) for k, (a, b) in out.items()}


@pytest.mark.biomech_refs(DERIVED)
def test_fibre_lengths_follow_opensim() -> None:
    """The pass's premise (v2 leg paths have OpenSim's lengths) and its result
    (fibre lengths within 0.12 L0 of OpenSim's over the active range, 90th percentile)."""
    model = build_fullbody_v2_spec(ARCH).compile()
    rows = load_source_table("rajagopal2016")[1]
    arch = _muscles(model)
    samples = _opensim_samples(model)
    assert len(samples) == 40
    for n, (l_os, l_mj) in samples.items():
        assert abs(float(np.median(l_mj - l_os))) < 1e-3, n
        r = rows[n]
        ln_os = rigid_fiber_length(l_os, r.l_opt, r.l_ts, r.alpha_0)
        ln_mj = (l_mj - arch[n]["lt"]) / arch[n]["l0"]
        active = (ln_os > 0.5) & (ln_os < 1.6)
        assert np.percentile(np.abs(ln_mj - ln_os)[active], 90) < 0.12, n
