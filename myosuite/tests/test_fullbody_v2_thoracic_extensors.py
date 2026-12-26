"""Thoracic transversospinalis and the quiet-standing L4-L5 load of the current default.

Gating references (sources, samples and spreads in
:mod:`myosuite.biomechanics.thoracic_extensor_refs` and
:mod:`myosuite.biomechanics.trunk_neck_refs`):

* transversospinalis (TS) area per side at T7-T11 (Anderson 2012, QCT, 100 adults;
  Pai 2021 agrees at T8 and T9) and its centroid distance behind the vertebral
  body, averaged over the two vertebrae of a disc for the moment arm;
* erector spinae with TS at T8 and T9 in young adults (Marras 2001 and Pai 2021);
* standing L4-L5 compression (445-1000 N) and the flexed/standing ratio (>= 2).

The model area of a slice through a vertebra is the mean, over its two discs, of the
summed PCSA (peak force over the record's trunk specific tension) of the right
fascicles crossing the disc.
``default`` is the default body (with joint-load sensors), which has
``enable_thoracic_extensors`` since 2026-12-16; ``without`` turns it off.
"""

from __future__ import annotations

import re
from functools import cache

import mujoco
import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("without", "default")

STANDING_LOAD = pytest.mark.xfail(
    strict=True,
    reason="g128: the default without enable_thoracic_extensors (ref_male_pcsa) has "
    "standing L4-L5 compression 1736.2 N (1585.5 N on the default before 2026-12-16) "
    "against 445-1000 N (Wilke's converted 594 N - 25 % to Sato's 800 N + 25 %): gravity "
    "needs 5.7-12.2 N m of extension at T1/T2-T11/T12, the only muscles crossing T1-T5 "
    "are the longissimus slips LTpT_T1-T5 (peak 0.8-11.4 N m per level), whose paths "
    "run on into the lumbar spine, where the psoas and obliques cancel their extension",
)
FLEXED_RATIO = pytest.mark.xfail(
    strict=True,
    reason="g128: without enable_thoracic_extensors flexed/standing L4-L5 load is "
    "1640.0/1736.2 = 0.94 against "
    ">= 2 (Wilke, Rohlmann, Nachemson): the standing load is inflated (STANDING_LOAD)",
)
NO_TS = pytest.mark.xfail(
    strict=True,
    reason="g126: without enable_thoracic_extensors there is no thoracic "
    "transversospinalis (Christophy's "
    "multifidus starts at L1): 0 cm2 per side at T7-T11 against Anderson 2012's "
    "2.4-2.9 cm2 (SEE 0.5-0.6; Pai 2021 2.3 and 2.6 at T8, T9)",
)
FLEXED_RATIO_EXT = pytest.mark.xfail(
    strict=True,
    reason="g128: the default (enable_thoracic_extensors) has flexed/standing L4-L5 "
    "load 1028.9/887.9 = 1.16 against >= 2 (Wilke, Rohlmann, Nachemson): the standing "
    "load is in band, but the flexed load stays low (1028.9 N); unexplained",
)
PARASPINAL_EXT = pytest.mark.xfail(
    strict=True,
    reason="g126: the default (enable_thoracic_extensors) erector and TS fascicles through T8 "
    "and T9 have 5.34 and 6.23 cm2 per side against 12.96 +/- 2.1 and 13.91 +/- 2.5 "
    "cm2 (Marras 2001; Pai 2021 13.3, 14.7): iliocostalis thoracis and spinalis are "
    "still absent and the longissimus thoracic bellies small",
)
PARASPINAL = pytest.mark.xfail(
    strict=True,
    reason="g126: without enable_thoracic_extensors the erector fascicles through T8 "
    "and T9 have 2.69 and 3.58 cm2 per side (peak force / 97.38 N/cm2) against 12.96 +/- 2.1 and 13.91 +/- 2.5 cm2 "
    "of erector spinae with transversospinalis in young men (Marras 2001; Pai 2021 13.3, "
    "14.7): the longissimus slips are small at their thoracic bellies and iliocostalis "
    "thoracis and spinalis are absent",
)

LUMBAR_SITES = pytest.mark.xfail(
    strict=True,
    reason="g155: thoracic_extensors.apply writes torso-frame positions into the frames "
    "of lumbar1 and lumbar2, so the TS sites on L1 and L2 sit 8.9 and 6.1 cm from the "
    "measured centroid and TS_T10_L1 and TS_T11_L2 have an extension arm of -4.73 cm "
    "at T12/L1 (4.75 cm at T11/T12)",
)


def _config(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    return {
        "without": FullbodyV2SpecConfig(
            enable_jrf_sensors=True, enable_thoracic_extensors=False
        ),
        "default": FullbodyV2SpecConfig(enable_jrf_sensors=True),
    }[body]


@cache
def _spec(body: str) -> mujoco.MjSpec:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body))


@cache
def _model(body: str) -> mujoco.MjModel:
    return _spec(body).copy().compile()


@cache
def _trunk_model(body: str) -> mujoco.MjModel:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    return tn.trunk_spec(_spec(body), tn.is_trunk_body).compile()


@cache
def _load(body: str, case: str) -> float:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    cases = {
        "standing": tn.LoadCase("standing"),
        # about 40 deg trunk inclination: 26 deg lumbar flexion, 14 deg pelvic tilt
        "flexed": tn.LoadCase("flexed", 26.0, 14.0),
    }
    return tn.lumbar_load(_trunk_model(body), cases[case])["compression_n"]


def _sigma() -> float:
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415

    rec = sv.load_strength_variants()["variants"]["ref_male_pcsa"]
    return float(rec["pcsa_specific_tension"]["trunk"])


def _disc_cm2(body: str, level: str, pattern: str) -> float:
    """Summed PCSA [cm2] of the right actuators matching *pattern* that cross *level*."""
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        peak_isometric_force,
    )
    from myosuite.biomechanics.trunk_muscle_refs import (  # noqa: PLC0415
        thoracic_level_moment_arms,
    )

    m = _model(body)
    arms = thoracic_level_moment_arms(m)[level]["FE"]
    rx = re.compile(pattern)
    f = [
        peak_isometric_force(m, a)
        for a in range(m.nu)
        if abs(arms[a]) > 1e-6 and rx.match(m.actuator(a).name)
    ]
    return float(np.sum(f)) / _sigma()


def _slice_cm2(body: str, k: int, pattern: str) -> float:
    """Area of the slice through thoracic vertebra *k* (2-11): the mean of the summed
    PCSA crossing its upper and its lower disc (a fascicle ending on the vertebra
    counts by half)."""
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    up, down = ts.LEVELS[k - 2], ts.LEVELS[k - 1]
    return 0.5 * (_disc_cm2(body, up, pattern) + _disc_cm2(body, down, pattern))


def _marked(body: str, mark: pytest.MarkDecorator | None) -> object:
    return pytest.param(body, marks=mark or (), id=body)


# ------------------------------------------------------------- in vivo data


@pytest.mark.parametrize(
    "body", [_marked("without", STANDING_LOAD), _marked("default", None)]
)
def test_standing_l4_l5_compression_within_measured(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    lo, hi = tn.STANDING_LOAD_BAND_N
    f = _load(body, "standing")
    assert lo <= f <= hi, (body, round(f, 1))


@pytest.mark.parametrize(
    "body", [_marked("without", FLEXED_RATIO), _marked("default", FLEXED_RATIO_EXT)]
)
def test_flexed_over_standing_l4_l5_load(body: str) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    ratio = _load(body, "flexed") / _load(body, "standing")
    assert ratio >= tn.FLEXED_RATIO_MIN, (body, round(ratio, 2))


TS_GATED = (7, 8, 9, 10, 11)
"""Vertebrae with a gating TS area (Anderson 2012's measured thoracic levels)."""


@pytest.mark.parametrize("k", TS_GATED)
@pytest.mark.parametrize("body", [_marked("without", NO_TS), _marked("default", None)])
def test_transversospinalis_area_within_measured(body: str, k: int) -> None:
    from myosuite.biomechanics.thoracic_extensor_refs import TS_REFS  # noqa: PLC0415

    cm2 = _slice_cm2(body, k, r"^TS_.*_r$")
    for ref in TS_REFS["csa"][k]:
        if ref.grade == "gating":
            assert abs(cm2 - ref.mean) <= ref.sd, (k, round(cm2, 2), round(ref.mean, 2))


@pytest.mark.parametrize("k", (8, 9))
@pytest.mark.parametrize(
    "body", [_marked("without", PARASPINAL), _marked("default", PARASPINAL_EXT)]
)
def test_paraspinal_area_within_young_adults(body: str, k: int) -> None:
    from myosuite.biomechanics.thoracic_extensor_refs import (  # noqa: PLC0415
        PARASPINAL_CSA_CM2,
    )

    cm2 = _slice_cm2(body, k, r"^(IL_|LTp|TS_).*_r$")
    for ref in PARASPINAL_CSA_CM2[k]:
        assert abs(cm2 - ref.mean) <= ref.sd, (k, round(cm2, 2), round(ref.mean, 2))


# ------------------------------------------------------------------ contract


def test_needs_enable_thoracic_spine() -> None:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    with pytest.raises(ValueError, match="enable_thoracic_extensors"):
        FullbodyV2SpecConfig(
            enable_thoracic_spine=False,
            fix_thoracic_erector_paths=False,
            fix_trunk_mass=False,
            fix_trunk_com=False,
            enable_thoracic_extensors=True,
        )


def test_option_adds_22_fascicles() -> None:
    off, on = _model("without"), _model("default")
    assert not any(off.actuator(a).name.startswith("TS_") for a in range(off.nu))
    added = [
        on.actuator(a).name
        for a in range(on.nu)
        if on.actuator(a).name.startswith("TS_")
    ]
    assert len(added) == 22
    assert on.nu == off.nu + 22


def test_other_actuators_unchanged() -> None:
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        peak_isometric_force,
    )

    off, on = _model("without"), _model("default")
    for a in range(off.nu):
        name = off.actuator(a).name
        b = on.actuator(name).id
        assert peak_isometric_force(on, b) == pytest.approx(
            peak_isometric_force(off, a), rel=1e-9
        ), name
        np.testing.assert_allclose(
            on.actuator_lengthrange[b], off.actuator_lengthrange[a], atol=1e-12
        )


def test_peak_force_is_trunk_tension_times_measured_area() -> None:
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        peak_isometric_force,
    )
    from myosuite.core.fullbody_v2 import thoracic_extensors as te  # noqa: PLC0415

    m = _model("default")
    for side in te.SIDES:
        for j, o in te.fascicles():
            a = m.actuator(te.muscle_name(j, o, side)).id
            assert peak_isometric_force(m, a) == pytest.approx(
                _sigma() * te.fascicle_pcsa_cm2(), rel=1e-6
            )


def test_symmetry() -> None:
    from myosuite.core.fullbody_v2 import symmetry  # noqa: PLC0415

    violations, _, func = symmetry.symmetry_violations(_model("default"))
    assert violations == []
    _, _, ref = symmetry.symmetry_violations(_model("without"))
    for key in ("max_abs_dma_m", "max_abs_dF_n"):
        assert func.metrics[key] <= ref.metrics[key] + 1e-9, key


def test_pass_is_idempotent() -> None:
    from myosuite.core.fullbody_v2 import thoracic_extensors as te  # noqa: PLC0415

    spec = _spec("default").copy()
    once = spec.copy().compile()
    twice = te.apply(spec, _config("default")).copy().compile()
    assert twice.nu == once.nu
    np.testing.assert_array_equal(once.site_pos, twice.site_pos)


def _limit_pose(m: mujoco.MjModel, direction: int) -> np.ndarray:
    """Lumbar and thoracic masters at their limit in *direction* (couplings projected)."""
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import anatomy_spine as asp  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415
    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    q = m.qpos0.copy()
    for master, joints in (
        (asp.MASTER_JOINTS["FE"], None),
        (ts.master_joint("FE"), ts.level_joints("FE")),
    ):
        r = tn.kinematic_range(m, "FE", direction, master=master, joints=joints)
        q[m.jnt_qposadr[m.joint(master).id]] = np.radians(r["master_deg"])
    project_joint_couplings(JointCouplings.from_model(m), q)
    return q


@pytest.mark.parametrize("direction", [-1, 1], ids=["flexion", "extension"])
def test_fibre_length_within_operating_range_at_spine_limits(direction: int) -> None:
    m = _model("default")
    d = mujoco.MjData(m)
    d.qpos[:] = _limit_pose(m, direction)
    mujoco.mj_fwdPosition(m, d)
    lr = m.actuator_lengthrange
    for a in range(m.nu):
        if not m.actuator(a).name.startswith("TS_"):
            continue
        r0, r1, _, _, lmin, lmax = m.actuator_gainprm[a, 0:6]
        l_opt = (lr[a, 1] - lr[a, 0]) / (r1 - r0)
        lnorm = (d.actuator_length[a] - (lr[a, 0] - r0 * l_opt)) / l_opt
        assert lmin <= lnorm <= lmax, (m.actuator(a).name, round(float(lnorm), 3))


def test_passive_drop_is_stable() -> None:
    """5 s passive drop from 5 cm: stable, couplings held."""
    from myosuite.biomechanics.fullbody_parity import rollout_stats  # noqa: PLC0415

    s = rollout_stats(_model("default"), duration=5.0, excitation="none")
    assert s["stable"], s
    assert s["eq_resid_max_m"] < 1e-4


TS_ARM_GATED = ("T7_T8", "T8_T9", "T9_T10", "T10_T11")
"""Discs between two vertebrae with a gating TS centroid distance."""


@pytest.mark.parametrize("level", TS_ARM_GATED)
def test_transversospinalis_arm_within_measured(level: str) -> None:
    """Force-weighted extension arm of the right fascicles crossing the disc against
    the mean measured TS centroid distance of its two vertebrae."""
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415
    from myosuite.biomechanics.thoracic_extensor_refs import TS_REFS  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    m = _model("default")
    a = tr.thoracic_level_moment_arms(m)[level]
    cm = 100.0 * tr.group_arm(m, a["FE"], r"^TS_.*_r$", tr.crossing_mask(a))
    k = ts.LEVELS.index(level) + 1
    refs = [[r for r in TS_REFS["ap"][v] if r.grade == "gating"] for v in (k, k + 1)]
    mean = 0.5 * (refs[0][0].mean + refs[1][0].mean)
    sd = max(refs[0][0].sd, refs[1][0].sd)
    assert abs(cm - mean) <= sd, (level, round(cm, 2), round(mean, 2))


@LUMBAR_SITES
def test_path_sites_at_the_measured_centroid() -> None:
    from myosuite.core.fullbody_v2 import thoracic_extensors as te  # noqa: PLC0415

    m = _model("default")
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    torso = d.body("torso")
    rot = torso.xmat.reshape(3, 3)
    off = {
        te.vertebra_name(k): float(
            np.linalg.norm(rot.T @ (d.site(te.site_name(k, "r")).xpos - torso.xpos) - p)
        )
        for k, p in te.site_positions(m).items()
    }
    assert max(off.values()) < 1e-3, {k: round(v, 4) for k, v in off.items()}


@LUMBAR_SITES
def test_every_fascicle_extends_every_disc_it_crosses() -> None:
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    m = _model("default")
    ids = [a for a in range(m.nu) if m.actuator(a).name.startswith("TS_")]
    for level, arms in tr.thoracic_level_moment_arms(m).items():
        for a in ids:
            arm = arms["FE"][a]
            assert arm > -1e-6, (level, m.actuator(a).name, round(float(arm), 4))
