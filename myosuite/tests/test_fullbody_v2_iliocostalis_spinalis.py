"""Iliocostalis thoracis and spinalis thoracis of ``myofullbody_v2``.

Christophy 2012's torso has neither. Bayoglu et al. 2017 dissected both in one small
old man (79 yr, 154 cm, 51 kg); the reference man (25 yr, 170 cm, 84.3 kg) should
have at least that man's cross-section at every thoracic disc.

``default`` is the default body, ``option`` has ``enable_iliocostalis_spinalis``.
"""

from __future__ import annotations

import re
from functools import cache

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics import thoracic_extensor_refs as refs

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

PATTERNS = {
    "iliocostalis_thoracis": r"^ICT_.*_r$",
    "spinalis_thoracis": r"^SPT_.*_r$",
}
ABSENT = pytest.mark.xfail(
    strict=True,
    reason="g155: the default body has no iliocostalis or spinalis thoracis: 0 cm2 per "
    "side at every thoracic disc against up to 0.57 and 0.71 cm2 in a 51 kg man of "
    "79 yr (Bayoglu 2017)",
)


def _config(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    return {
        "default": FullbodyV2SpecConfig(enable_jrf_sensors=True),
        "option": FullbodyV2SpecConfig(
            enable_jrf_sensors=True, enable_iliocostalis_spinalis=True
        ),
    }[body]


@cache
def _spec(body: str) -> mujoco.MjSpec:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body))


@cache
def _model(body: str) -> mujoco.MjModel:
    return _spec(body).copy().compile()


def _sigma() -> float:
    from myosuite.core.fullbody_v2 import strength_variants as sv  # noqa: PLC0415

    rec = sv.load_strength_variants()["variants"]["ref_male_pcsa"]
    return float(rec["pcsa_specific_tension"]["trunk"])


def _disc_cm2(body: str, pattern: str) -> np.ndarray:
    """Summed PCSA [cm2] of the right actuators matching *pattern* at each thoracic disc."""
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        peak_isometric_force,
    )
    from myosuite.biomechanics.trunk_muscle_refs import (  # noqa: PLC0415
        thoracic_level_moment_arms,
    )
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415

    m = _model(body)
    arms = thoracic_level_moment_arms(m)
    rx = re.compile(pattern)
    ids = [a for a in range(m.nu) if rx.match(m.actuator(a).name)]
    return np.array(
        [
            sum(
                peak_isometric_force(m, a) for a in ids if abs(arms[lv]["FE"][a]) > 1e-6
            )
            for lv in ts.LEVELS
        ]
    ) / float(_sigma())


@pytest.mark.parametrize("muscle", PATTERNS)
@pytest.mark.parametrize("body", [pytest.param("default", marks=ABSENT), "option"])
def test_area_at_least_the_dissected_mans(body: str, muscle: str) -> None:
    model = _disc_cm2(body, PATTERNS[muscle])
    cadaver = np.array(refs.dissected_disc_cm2(muscle))
    assert (model >= cadaver).all(), dict(model=model.round(2), cadaver=cadaver)


def test_area_is_the_dissected_one_times_the_living_transversospinalis() -> None:
    from myosuite.core.fullbody_v2 import iliocostalis_spinalis as ic  # noqa: PLC0415

    scale = ic.area_scale()
    assert scale == pytest.approx(1.74, abs=0.01)
    for muscle, pattern in PATTERNS.items():
        # the elements to T6 and T7 (0.03 cm2) reach T5 in the model
        np.testing.assert_allclose(
            _disc_cm2("option", pattern),
            scale * np.array(refs.dissected_disc_cm2(muscle)),
            atol=scale * 0.03 + 1e-6,
        )


def _new(model: mujoco.MjModel) -> list[int]:
    return [
        a
        for a in range(model.nu)
        if model.actuator(a).name.startswith(("ICT_", "SPT_"))
    ]


def test_extension_arms_between_the_bones_and_the_erector_centroid() -> None:
    """Every fascicle extends each disc it crosses, no further behind it than the
    measured centroid of the whole erector mass (muscles that lie on the bones)."""
    from myosuite.biomechanics import trunk_muscle_refs as tr  # noqa: PLC0415

    m = _model("option")
    arms = tr.thoracic_level_moment_arms(m)
    for a in _new(m):
        name = m.actuator(a).name
        crossed = [lv for lv in arms if abs(arms[lv]["FE"][a]) > 1e-6]
        assert crossed
        for lv in crossed:
            arm = 100.0 * arms[lv]["FE"][a]
            assert arm > 2.0, (name, lv, arm)
            if lv in tr.THORACIC_ROUTED_LEVELS:
                assert arm <= tr.thoracic_level_target_cm(lv) + 0.4, (name, lv, arm)


def test_paths_are_sites_only() -> None:
    m = _model("option")
    for a in _new(m):
        t = int(m.actuator_trnid[a, 0])
        kinds = m.wrap_type[m.tendon_adr[t] : m.tendon_adr[t] + m.tendon_num[t]]
        assert (kinds == mujoco.mjtWrap.mjWRAP_SITE).all()


def test_adds_12_actuators_and_changes_no_other() -> None:
    from myosuite.biomechanics.fullbody_parity import (  # noqa: PLC0415
        peak_isometric_force,
    )

    off, on = _model("default"), _model("option")
    assert len(_new(on)) == 12 and not _new(off)
    assert on.nu == off.nu + 12
    for a in range(off.nu):
        b = on.actuator(off.actuator(a).name).id
        assert peak_isometric_force(on, b) == pytest.approx(
            peak_isometric_force(off, a), rel=1e-9
        )
        np.testing.assert_allclose(
            on.actuator_lengthrange[b], off.actuator_lengthrange[a], atol=1e-12
        )


def test_needs_enable_thoracic_spine() -> None:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    assert not FullbodyV2SpecConfig().enable_iliocostalis_spinalis
    with pytest.raises(ValueError, match="enable_iliocostalis_spinalis"):
        FullbodyV2SpecConfig.rigid(enable_iliocostalis_spinalis=True)


def test_symmetry() -> None:
    from myosuite.core.fullbody_v2 import symmetry  # noqa: PLC0415

    violations, _, func = symmetry.symmetry_violations(_model("option"))
    assert violations == []
    _, _, ref = symmetry.symmetry_violations(_model("default"))
    for key in ("max_abs_dma_m", "max_abs_dF_n"):
        assert func.metrics[key] <= ref.metrics[key] + 1e-9, key


def test_pass_is_idempotent() -> None:
    from myosuite.core.fullbody_v2 import iliocostalis_spinalis as ic  # noqa: PLC0415

    twice = ic.apply(_spec("option").copy(), _config("option")).compile()
    assert twice.nu == _model("option").nu
    np.testing.assert_array_equal(twice.site_pos, _model("option").site_pos)


@pytest.mark.parametrize("direction", [-1, 1], ids=["flexion", "extension"])
def test_fibre_length_within_operating_range_at_spine_limits(direction: int) -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import anatomy_spine as asp  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import thoracic_spine as ts  # noqa: PLC0415
    from myosuite.physics.joint_coupling import (  # noqa: PLC0415
        JointCouplings,
        project_joint_couplings,
    )

    m = _model("option")
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    for master, joints in (
        (asp.MASTER_JOINTS["FE"], None),
        (ts.master_joint("FE"), ts.level_joints("FE")),
    ):
        r = tn.kinematic_range(m, "FE", direction, master=master, joints=joints)
        d.qpos[m.jnt_qposadr[m.joint(master).id]] = np.radians(r["master_deg"])
    project_joint_couplings(JointCouplings.from_model(m), d.qpos)
    mujoco.mj_fwdPosition(m, d)
    for a in _new(m):
        lo, hi = m.actuator_lengthrange[a]
        r0, r1, _, _, lmin, lmax = m.actuator_gainprm[a, 0:6]
        l_opt = (hi - lo) / (r1 - r0)
        lnorm = (d.actuator_length[a] - (lo - r0 * l_opt)) / l_opt
        assert lmin <= lnorm <= lmax, (m.actuator(a).name, round(float(lnorm), 3))


@pytest.mark.xfail(
    strict=True,
    reason="g155: with the option the paraspinal area through T8 and T9 is 7.6 and 8.3 "
    "cm2 per side (5.3 and 6.2 without) against 12.96 +/- 2.1 and 13.91 +/- 2.5 cm2 "
    "(Marras 2001; Pai 2021 13.3 and 14.7): the longissimus and iliocostalis lumborum "
    "bellies are still small",
)
@pytest.mark.parametrize("k", (8, 9))
def test_paraspinal_area_within_young_adults(k: int) -> None:
    disc = _disc_cm2("option", r"^(IL_|LTp|TS_|ICT_|SPT_).*_r$")
    cm2 = 0.5 * (disc[k - 2] + disc[k - 1])
    for ref in refs.PARASPINAL_CSA_CM2[k]:
        assert abs(cm2 - ref.mean) <= ref.sd, (k, round(cm2, 2), round(ref.mean, 2))


@cache
def _load(case: str) -> dict[str, float]:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    trunk = tn.trunk_spec(_spec("option"), tn.is_trunk_body).compile()
    cases = {"standing": (0.0, 0.0), "flexed": (26.0, 14.0)}
    return tn.lumbar_load(trunk, tn.LoadCase(case, *cases[case]))


@pytest.mark.xfail(
    strict=True,
    reason="g155: with the option flexed/standing L4-L5 load is 1.41 (1.16 without) "
    "against >= 2 (Wilke, Rohlmann, Nachemson); no plausible size of the two muscles "
    "reaches it",
)
def test_flexed_over_standing_l4_l5_load() -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    ratio = _load("flexed")["compression_n"] / _load("standing")["compression_n"]
    assert ratio >= tn.FLEXED_RATIO_MIN, round(ratio, 2)


def test_standing_l4_l5_compression_within_measured() -> None:
    from myosuite.biomechanics import trunk_neck_refs as tn  # noqa: PLC0415

    load = _load("standing")
    lo, hi = tn.STANDING_LOAD_BAND_N
    assert lo <= load["compression_n"] <= hi, round(load["compression_n"], 1)
    assert load["max_activation"] < 1.0


def test_passive_drop_is_stable() -> None:
    """5 s passive drop from 5 cm: stable, couplings held."""
    from myosuite.biomechanics.fullbody_parity import rollout_stats  # noqa: PLC0415

    s = rollout_stats(_model("option"), duration=5.0, excitation="none")
    assert s["stable"], s
    assert s["eq_resid_max_m"] < 1e-4
