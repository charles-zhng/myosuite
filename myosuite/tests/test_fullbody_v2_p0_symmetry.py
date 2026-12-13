"""P0.2 symmetry pass: the LTpT_T12 path fix, its exact edit, and the L/R guard."""

from __future__ import annotations

import dataclasses
import itertools

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import fullbody_parity as fp
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import symmetry

myo_sim = pytest.importorskip("myo_sim")
scaling = pytest.importorskip("myo_sim.scaling")

pytestmark = pytest.mark.tier2

FIXED = FullbodyV2SpecConfig.rigid()
DEFECT = dataclasses.replace(FIXED, fix_symmetry=False)
MYO_SIM_PARAMS = dataclasses.replace(FIXED, enable_muscle_params=False)
"""The before/after audits pin myo_sim's muscle parameters (``LTpT_T12``'s stored
``lengthrange``, the defect's force values); the default build is checked by
:func:`test_default_build_is_symmetric_with_the_muscle_params_pass`."""
FINGERS = dataclasses.replace(FIXED, enable_fingers=True)

# Audit of the unmodified base (Job 0 scorecard): |left - mirror(right)| = 2|z| [m].
SITE_DEV = (0.05586, 0.05048, 0.0477948, 0.0451086, 0.03636)
LUMBAR = ("flex_extension", "lat_bending", "axial_rotation")


@pytest.fixture(scope="module")
def models() -> tuple[mujoco.MjModel, mujoco.MjModel]:
    return build_fullbody_v2_spec(
        dataclasses.replace(DEFECT, enable_muscle_params=False)
    ).compile(), build_fullbody_v2_spec(MYO_SIM_PARAMS).compile()


@pytest.fixture(scope="module")
def audits(models) -> dict[str, tuple]:
    before, after = models
    return {
        "before": symmetry.symmetry_violations(before),
        "after": symmetry.symmetry_violations(after),
    }


def _row(func, right: str) -> dict:
    return next(r for r in func.details["pairs"] if r["right"] == right)


def test_default_enables_the_pass() -> None:
    assert FIXED.fix_symmetry


def test_midline_bodies_mirror_across_local_z(models) -> None:
    _, after = models
    _, frames = fp.symmetry_maps(after)
    for body in symmetry.MIDLINE_BODIES:
        b = after.body(body).id
        m, snap = frames.local(b, b)
        np.testing.assert_array_equal(m, symmetry.MIRROR)
        assert snap < 1e-9
        assert abs(frames.midline_offset(b)) < 1e-9


def test_audit_reports_the_defect_before(audits) -> None:
    violations, static, func = audits["before"]
    devs = {
        r["left"]: r["value"]
        for r in static.details["deviations"]["positions"]
        if r["category"] == "site_pos"
    }
    assert set(devs) == {left for _, left in symmetry.SITE_PAIRS}
    for (_, left), expected in zip(symmetry.SITE_PAIRS, SITE_DEV):
        assert devs[left] == pytest.approx(expected, abs=1e-9)
    row = _row(func, "LTpT_T12_r")
    assert row["at_joint"] == "lat_bending"
    assert row["max_abs_dma_m"] == pytest.approx(0.0939, abs=1e-4)
    assert row["max_abs_dF_n"] == pytest.approx(5.74, abs=1e-2)
    assert func.details["pairs_over_target"] == ["LTpT_T12_r / LTpT_T12_l"]
    # 5 sites, the tendon path, and the muscle: nothing else.
    assert len(violations) == 7
    assert all("LTpT_T12" in v for v in violations)


def test_audit_is_clean_after(audits) -> None:
    violations, static, func = audits["after"]
    assert violations == []
    assert static.metrics["max_pos_dev_m"] < 2e-6
    row = _row(func, "LTpT_T12_r")
    assert row["max_abs_dma_m"] < 1e-12
    assert row["max_abs_dF_n"] < 1e-9
    # Worst pair is now IL_R10 at 1.9 um / 0.12 mN, below the 0.1 mm / 1 mN targets.
    assert func.metrics["max_abs_dma_m"] < 2e-6
    assert func.metrics["max_abs_dF_n"] < 2e-4
    assert func.metrics["n_pairs_dma_over_target"] == 0
    assert func.metrics["n_pairs_dF_over_target"] == 0


def test_pass_edits_only_the_left_sites(models) -> None:
    before, after = models
    changed = set()
    for name in dir(before):
        a = getattr(before, name)
        if name.startswith("_") or not isinstance(a, np.ndarray):
            continue
        b = getattr(after, name)
        same = np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
        if not same:
            changed.add(name)
    # acc0 and invweight0 are compiled from the mass matrix at qpos0 along the path.
    assert changed == {"site_pos", "actuator_acc0", "tendon_invweight0"}
    lefts = [before.site(left).id for _, left in symmetry.SITE_PAIRS]
    rows = np.flatnonzero(np.any(before.site_pos != after.site_pos, axis=1))
    assert sorted(rows) == sorted(lefts)
    for (right, left), dev in zip(symmetry.SITE_PAIRS, SITE_DEV):
        p_r = before.site_pos[before.site(right).id]
        np.testing.assert_array_equal(before.site_pos[before.site(left).id], p_r)
        np.testing.assert_array_equal(
            after.site_pos[after.site(left).id], symmetry.MIRROR @ p_r
        )
        assert 2 * abs(p_r[2]) == pytest.approx(dev, abs=1e-12)
    act = [before.actuator("LTpT_T12_l").id]
    ten = [before.tendon("LTpT_T12_l_tendon").id]
    for field, idx in (("actuator_acc0", act), ("tendon_invweight0", ten)):
        diff = np.flatnonzero(getattr(before, field) != getattr(after, field))
        assert diff.tolist() == idx, field


def _rel(vals: np.ndarray, pairs: list[tuple[int, int]]) -> float:
    """Largest relative L/R difference of *vals* over index pairs with nonzero values."""
    return max(abs(vals[r] - vals[le]) / abs(vals[r]) for r, le in pairs if vals[r])


def test_derived_fields_match_the_other_pairs(models) -> None:
    """Explicit and qpos0-derived fields of LTpT_T12_l equal the right's.

    ``lengthrange`` is stored explicitly in myo_sim (``useexisting``), so the
    compiler keeps the right's value; ``length0`` and ``lengthspring`` mirror
    exactly. ``acc0`` / ``invweight0`` come from the mass matrix at ``qpos0``,
    which is not exactly mirror-symmetric: every mirrored torso pair differs
    there by up to ~6e-4, and LTpT_T12 now lies within that spread.
    """
    _, after = models
    r, left = after.actuator("LTpT_T12_r").id, after.actuator("LTpT_T12_l").id
    tr = after.tendon("LTpT_T12_r_tendon").id
    tl = after.tendon("LTpT_T12_l_tendon").id
    lr = after.actuator_lengthrange
    np.testing.assert_array_equal(lr[left], [0.161793, 0.295079])
    np.testing.assert_array_equal(lr[left], lr[r])
    assert after.actuator_length0[left] == pytest.approx(
        after.actuator_length0[r], abs=1e-15
    )
    np.testing.assert_allclose(
        after.tendon_lengthspring[tl], after.tendon_lengthspring[tr], atol=1e-15
    )
    maps, _ = fp.symmetry_maps(after)
    muscles = set(fp.muscle_actuators(after))
    pairs = [
        (after.actuator(rn).id, after.actuator(ln).id)
        for rn, ln in maps.actuators.pairs
    ]
    others = [(a, b) for a, b in pairs if a in muscles and a != r]
    trn = after.actuator_trnid[:, 0]
    acc0, invw = after.actuator_acc0, after.tendon_invweight0
    assert _rel(acc0, [(r, left)]) < 1e-3
    assert _rel(acc0, [(r, left)]) <= _rel(acc0, others)
    assert _rel(invw, [(tr, tl)]) < 1e-3
    assert _rel(invw, [(tr, tl)]) <= _rel(invw, [(trn[a], trn[b]) for a, b in others])
    # F0 is explicit for every muscle, so acc0 never sets a muscle's force.
    assert all(after.actuator_gainprm[a, 2] > 0 for a in muscles)


def test_mirrored_path_sweeps_the_same_lengths(models) -> None:
    """Over a lumbar grid, L(mirrored pose) == R(pose), so one lengthrange fits both."""
    before, after = models
    for model, mirrored in ((before, False), (after, True)):
        maps, _ = fp.symmetry_maps(model)
        probe = fp.KinematicProbe(model)
        q0 = probe.default_qpos()
        joints = [model.joint(n).id for n in LUMBAR]
        r, left = model.actuator("LTpT_T12_r").id, model.actuator("LTpT_T12_l").id
        worst = 0.0
        for vals in itertools.product(
            *(np.linspace(*model.jnt_range[j], 5) for j in joints)
        ):
            q, qm = q0.copy(), q0.copy()
            for j, v in zip(joints, vals):
                q[model.jnt_qposadr[j]] = v
                qm[model.jnt_qposadr[j]] = maps.joint_sign[j] * v
            probe.set(q)
            length_r = float(probe.data.actuator_length[r])
            probe.set(qm)
            worst = max(worst, abs(float(probe.data.actuator_length[left]) - length_r))
        if mirrored:
            assert worst < 1e-12
        else:
            assert worst > 0.03


def test_pass_is_idempotent() -> None:
    once = symmetry.apply(myo_sim.load_spec("myofullbody"), FIXED)
    twice = symmetry.apply(
        symmetry.apply(myo_sim.load_spec("myofullbody"), FIXED), FIXED
    )
    assert scaling.model_digest(once.compile()) == scaling.model_digest(twice.compile())


def test_pass_raises_without_the_defect() -> None:
    spec = myo_sim.load_spec("myofullbody")
    site = spec.site("LTpT_T12_LTpT_t12_R-P3_l")
    site.pos = np.asarray(site.pos) + [0.0, 0.0, 0.001]
    with pytest.raises(ValueError, match="R-P3_l"):
        symmetry.apply(spec, FIXED)
    spec = myo_sim.load_spec("myofullbody")
    spec.site("LTpT_T12_LTpT_t12_R-P2_l").pos = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="R-P2_l"):
        symmetry.apply(spec, FIXED)
    spec = myo_sim.load_spec("myofullbody")
    spec.site("LTpT_T12_LTpT_t12_R-P1_l").name = "renamed"
    with pytest.raises(ValueError, match="LTpT_T12_l_tendon"):
        symmetry.apply(spec, FIXED)


MIRROR_F_TARGET = fp.TARGETS["mirror_f"].target
"""Phase 1 gate |dF_iso| < 1 mN (``fullbody_parity.TARGETS["mirror_f"]``)."""


def test_default_build_is_symmetric_with_the_muscle_params_pass() -> None:
    """Left rows of the muscle_params table are exact copies of the right ones,
    so the parameters are bitwise equal; the residual |dF| is IL_R10's
    0.8 um L/R path-length difference over the lumbar sweeps (present without
    the pass: 0.12 mN), amplified by OpenSim's shorter optimal length (131 vs
    212 mm) to 0.38 mN."""
    m = build_fullbody_v2_spec(FIXED).compile()
    assert FIXED.enable_muscle_params
    violations, static, func = symmetry.symmetry_violations(m)
    assert violations == []
    maps, _ = fp.symmetry_maps(m)
    for rn, ln in maps.actuators.pairs:
        r, le = m.actuator(rn).id, m.actuator(ln).id
        np.testing.assert_array_equal(m.actuator_gainprm[r], m.actuator_gainprm[le])
        np.testing.assert_array_equal(m.actuator_biasprm[r], m.actuator_biasprm[le])
        np.testing.assert_array_equal(
            m.actuator_lengthrange[r], m.actuator_lengthrange[le]
        )
    assert func.metrics["max_abs_dma_m"] < 2e-6
    assert func.metrics["max_abs_dF_n"] < MIRROR_F_TARGET
    assert func.metrics["n_pairs_dF_over_target"] == 0


@pytest.mark.parametrize(
    "cfg", [FullbodyV2SpecConfig(), FIXED, FINGERS], ids=["default", "rigid", "fingers"]
)
def test_builds_pass_the_guard(cfg: FullbodyV2SpecConfig) -> None:
    symmetry.check_symmetry(build_fullbody_v2_spec(cfg).compile())


def test_guard_raises_on_the_defect(models) -> None:
    before, _ = models
    with pytest.raises(ValueError, match="LTpT_T12_LTpT_t12_R-P1_l"):
        symmetry.check_symmetry(before, functional=False)


@pytest.mark.parametrize(
    ("site", "axis"),
    [("LTpT_T11_LTpT_t11_R-P1_l", 2), ("glmax1-P2_l", 0)],
)
def test_guard_catches_a_1mm_site_mutation(site: str, axis: int) -> None:
    spec = build_fullbody_v2_spec(FIXED)
    pos = np.array(spec.site(site).pos, dtype=float)
    pos[axis] += 0.001
    spec.site(site).pos = pos
    violations, _, func = symmetry.symmetry_violations(spec.compile())
    assert any(site in v and "site_pos" in v for v in violations)
    assert any("tendon_path_max_site_dev" in v for v in violations)
    assert func.metrics["n_pairs_dma_over_target"] >= 1
