"""Shoulder optimal fibre lengths against measured architecture (gating references only).

The references are :data:`~myosuite.biomechanics.upper_limb_refs.SHOULDER_FIBRE_REFS`:
a muscle gates when two independent means agree (their mean +/- 2 SE intervals
overlap); the model, a mean person, passes when its ``L0`` lies within 2 SE of the
mean of at least one of them. ``fix_shoulder_fibre_lengths``
(:mod:`~myosuite.core.fullbody_v2.shoulder_fibres`, on in the default since
2026-12-16) sets the two that fail without it; the body without it keeps them as strict
xfails.
"""

from __future__ import annotations

import dataclasses
from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("without", "default")

WITHOUT_FAILS = {
    "SUBSC": "g113: subscapularis L0 87.3 mm (MoBL-ARMS) against 63.6 +/- 7.3 mm "
    "(2 SE; Vila-Dieguez 2026, 12 donors, 2.7 um) and 61.8 +/- 3.9 mm (2 SE; Zhang 2024, "
    "20 adults in vivo); fixed by fix_shoulder_fibre_lengths",
    "SUPSP": "g113: supraspinatus L0 68.2 mm (MoBL-ARMS) against 56.5 +/- 5.6 mm "
    "(2 SE; Vila-Dieguez 2026) and 59.8 +/- 3.2 mm (2 SE; Zhang 2024); fixed by "
    "fix_shoulder_fibre_lengths",
}


def _config(body: str, **changes: object):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    return FullbodyV2SpecConfig(fix_shoulder_fibre_lengths=body != "without", **changes)


@cache
def _model(body: str, calibrated: bool = True):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    cal = {} if calibrated else {"strength_calibration": None}
    return em.compile_spec(build_fullbody_v2_spec(_config(body, **cal)))


def _l0_mm(model, name: str) -> float:  # noqa: ANN001
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    return 1e3 * ul.muscle_architecture(model, (name,))[name]["l_opt_m"]


def _l0_lt(model, name: str) -> tuple[float, float]:  # noqa: ANN001
    a = model.actuator(name).id
    lr, rng = model.actuator_lengthrange[a], model.actuator_gainprm[a, :2]
    l0 = (lr[1] - lr[0]) / (rng[1] - rng[0])
    return float(l0), float(lr[0] - rng[0] * l0)


TARGETS = tuple(f"{m}{s}" for m in ("SUBSC", "SUPSP") for s in ("", "_l"))


def test_gating_muscles_are_the_agreeing_ones() -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    assert ul.gating_shoulder_fibres() == ("SUBSC", "SUPSP", "INFSP")


def _fibre_cases() -> list:
    cases = []
    for body in BODIES:
        for muscle in ("SUBSC", "SUPSP", "INFSP"):
            for side in ("", "_l"):
                fails = body == "without" and muscle in WITHOUT_FAILS
                marks = (
                    pytest.mark.xfail(strict=True, reason=WITHOUT_FAILS[muscle])
                    if fails
                    else ()
                )
                cases.append(pytest.param(body, muscle, side, marks=marks))
    return cases


@pytest.mark.parametrize(("body", "muscle", "side"), _fibre_cases())
def test_optimal_fibre_length_within_measured_mean(
    body: str, muscle: str, side: str
) -> None:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    refs = ul.SHOULDER_FIBRE_REFS[muscle]
    l0 = _l0_mm(_model(body), muscle + side)
    bands = [r.mean_band() for r in refs]
    assert any(lo <= l0 <= hi for lo, hi in bands), (
        body,
        muscle + side,
        round(l0, 1),
        [tuple(round(x, 1) for x in b) for b in bands],
    )


def test_option_on_by_default_and_off_in_rigid() -> None:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    assert FullbodyV2SpecConfig().fix_shoulder_fibre_lengths
    assert not FullbodyV2SpecConfig.rigid().fix_shoulder_fibre_lengths


def test_tendon_slack_absorbs_the_fibre_change_at_the_neutral_pose() -> None:
    """Paths, length ranges and peak forces are unchanged; the neutral fibre length is
    kept, so ``LT`` grows by ``(L0_old - L0_new)`` times it; no other muscle moves."""
    from myosuite.core.fullbody_v2 import shoulder_fibres as sf  # noqa: PLC0415

    off, on = _model("without", False), _model("default", False)
    np.testing.assert_array_equal(off.actuator_lengthrange, on.actuator_lengthrange)
    np.testing.assert_array_equal(off.actuator_gainprm[:, 2], on.actuator_gainprm[:, 2])
    n_off = sf.neutral_fibre_lengths(off, list(TARGETS))
    n_on = sf.neutral_fibre_lengths(on, list(TARGETS))
    np.testing.assert_allclose(n_on, n_off, atol=1e-9)
    for name, n0 in zip(TARGETS, n_off, strict=True):
        l0_off, lt_off = _l0_lt(off, name)
        l0_on, lt_on = _l0_lt(on, name)
        assert l0_on == pytest.approx(
            sf.OPTIMAL_FIBRE_LENGTH_M[name.removesuffix("_l")]
        )
        assert lt_on - lt_off == pytest.approx((l0_off - l0_on) * n0, abs=1e-9)
    ids = [on.actuator(n).id for n in TARGETS]
    rest = np.setdiff1d(np.arange(on.nu), ids)
    for f in ("actuator_gainprm", "actuator_biasprm", "actuator_gear"):
        np.testing.assert_array_equal(getattr(off, f)[rest], getattr(on, f)[rest], f)


def test_pass_is_idempotent() -> None:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import shoulder_fibres as sf  # noqa: PLC0415

    cfg = _config("default", strength_calibration=None)
    spec = build_fullbody_v2_spec(
        dataclasses.replace(
            cfg, enable_elastic_muscles=False, fix_hip_extensor_passive=False
        )
    )
    once = spec.copy().compile()
    twice = sf.apply(spec, cfg).compile()
    for f in ("actuator_lengthrange", "actuator_gainprm", "actuator_biasprm"):
        np.testing.assert_allclose(getattr(twice, f), getattr(once, f), atol=1e-12)


def test_left_and_right_get_identical_parameters() -> None:
    """The pass writes one solution to both sides, so the mirror is bit-exact."""
    from myosuite.core.fullbody_v2 import shoulder_fibres as sf  # noqa: PLC0415

    on = _model("default", False)
    for m in sf.OPTIMAL_FIBRE_LENGTH_M:
        r, left = on.actuator(m).id, on.actuator(m + "_l").id
        for f in ("actuator_lengthrange", "actuator_gainprm", "actuator_biasprm"):
            np.testing.assert_array_equal(
                getattr(on, f)[left], getattr(on, f)[r], f"{m} {f}"
            )


def test_shorter_fibres_stay_on_the_active_force_length_curve() -> None:
    """Over the swept joint ranges the re-solved fibres stay inside the active curve
    (``lmin`` < l < ``lmax``) and are shorter than before."""
    from myosuite.core.fullbody_v2.muscle_params import (  # noqa: PLC0415
        path_length_ranges,
    )

    off, on = _model("without", False), _model("default", False)
    ids = [on.actuator(n).id for n in TARGETS]
    lo, hi = path_length_ranges(on, ids)
    for name, a, lo_a, hi_a in zip(TARGETS, ids, lo, hi, strict=True):
        l0, lt = _l0_lt(on, name)
        l0_off, _ = _l0_lt(off, name)
        lmin, lmax = on.actuator_gainprm[a, 4:6]
        nfl = ((lo_a - lt) / l0, (hi_a - lt) / l0)
        assert lmin < nfl[0] < nfl[1] < lmax, (name, nfl)
        assert l0 < l0_off
