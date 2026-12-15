"""Wrist flexion-extension moment arms over the measured range, and the
``fix_wrist_wraps`` pass (proximal carpal row, ECU floor) that keeps them there.

Gating reference: :data:`~myosuite.biomechanics.upper_limb_refs.WRIST_FE_ARM_MM`
(Garland et al. 2018, 10 cadaver wrists, which agree with Brand & Hollister, Horii et
al. 1993 and Loren et al. 1996) and the neutral cadaver values. The range is the
goniometric norms' (:data:`~myosuite.biomechanics.upper_limb_refs.WRIST_ROM_NORMS`).
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

MUSCLES = ("FCR", "FCU", "ECRL", "ECRB", "ECU")
ANGLES = np.arange(-73.0, 76.0, 1.0)
"""Flexion angles [deg]: extension 73 to flexion 75, the means of both norms."""
POSTURE = {"pro_sup": 0.0, "elbow_flexion": 90.0}
"""Garland et al.'s test posture: forearm mid-prone; elbow at 90 deg."""
BODIES = ("elastic", "default")
WRAPPED = tuple(f"{b}+wraps" for b in BODIES)

UNWRAPPED_FAILS = {
    "FCR": "FCR -11.2 mm at 75 deg flexion against [8.0, 20.7]; outside from 51 deg",
    "FCU": "FCU -8.6 mm at 75 deg flexion against [7.1, 21.5]; outside from 65 deg",
    "ECRL": "ECRL +3.0 mm at 73 deg extension against [-13.8, -0.6]; outside from 67 deg",
    "ECRB": "ECRB -4.5 mm at 73 deg extension, -5.1 mm at 75 deg flexion, against [-19.3, -5.2]",
    "ECU": "ECU -0.1 mm at 75 deg flexion against [-10.1, -2.2]; outside from 57 deg",
}
"""Moment arms without ``fix_wrist_wraps`` outside the band (both bodies, both sides)."""


def _body(name: str):  # noqa: ANN202
    """The round's two bodies, ``+wraps`` with ``fix_wrist_wraps``: the uncalibrated
    elastic body and the default without ``fix_wrist_range``, which runs the wraps too
    (``calf``: with ``ref_male_calf_elastic``)."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    base, _, wraps = name.partition("+")
    if base in ("default", "calf"):
        cal = (
            {"strength_calibration": "ref_male_calf_elastic"} if base == "calf" else {}
        )
        return FullbodyV2SpecConfig(
            fix_wrist_wraps=bool(wraps), fix_wrist_range=False, **cal
        )
    return FullbodyV2SpecConfig.rigid(
        fix_wrist_wraps=bool(wraps), enable_elastic_muscles=True
    )


@cache
def _model(name: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_body(name)).compile()


@cache
def _arms(name: str, side: str) -> np.ndarray:
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    acts = [m if side == "r" else f"{m}_l" for m in MUSCLES]
    pose = {f"{k}_{side}": v for k, v in POSTURE.items()}
    return ul.moment_arms(_model(name), acts, f"flexion_{side}", ANGLES, pose)


def _range_cases() -> list:
    cases = []
    for body in (*BODIES, *WRAPPED):
        for m in MUSCLES:
            why = None if body in WRAPPED else UNWRAPPED_FAILS[m]
            marks = pytest.mark.xfail(strict=True, reason=f"g82: {why}") if why else ()
            cases.append(pytest.param(body, m, marks=marks, id=f"{body}-{m}"))
    return cases


@pytest.mark.parametrize(("body", "muscle"), _range_cases())
@pytest.mark.parametrize("side", ("r", "l"))
def test_wrist_fe_arm_within_cadaver_over_range(
    body: str, muscle: str, side: str
) -> None:
    """Flexion-extension moment arm within the gating band at every angle from 73 deg
    extension to 75 deg flexion."""
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    r = _arms(body, side)[:, MUSCLES.index(muscle)]
    lo, hi = ul.wrist_fe_arm_band(muscle)
    bad = (r < lo) | (r > hi)
    assert not bad.any(), (
        muscle,
        (round(lo, 1), round(hi, 1)),
        ANGLES[bad].tolist(),
        np.round(r[bad], 1).tolist(),
    )


def test_wrist_fe_references_agree() -> None:
    """Garland's band overlaps every neutral cadaver value's, so the union is one band."""
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    tol = ul.WRIST_ARM_TOLERANCE_MM
    for m in MUSCLES:
        lo, hi = ul.WRIST_FE_ARM_MM[m].band()
        for ref in ul.WRIST_ARM_NEUTRAL_MM[m].values():
            assert ref["flex"] - tol <= hi and lo <= ref["flex"] + tol, m


@pytest.mark.parametrize("body", WRAPPED)
def test_wrist_wraps_mirror_left_and_right(body: str) -> None:
    np.testing.assert_allclose(_arms(body, "l"), _arms(body, "r"), atol=0.1)


def test_wrist_wraps_on_by_default_and_off_in_rigid() -> None:
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    assert FullbodyV2SpecConfig().fix_wrist_wraps
    assert not FullbodyV2SpecConfig.rigid().fix_wrist_wraps


PCSA_PEAK_ROUNDING = pytest.mark.xfail(
    strict=True,
    reason="g94: ref_male_pcsa sets peak force from PCSA = volume / l_opt, so the "
    "wraps' l_opt rounding (within the 1e-9 checked above) moves 2 of 368 peak forces "
    "(actuators 235, 267: 318.16983563799647 -> 318.1698356379966 N, 3.6e-16 rel); "
    "exact with ref_male_calf_elastic",
)


@pytest.mark.parametrize(
    "body",
    ["elastic", pytest.param("default", marks=PCSA_PEAK_ROUNDING), "calf"],
)
def test_wrist_wraps_keep_neutral_lengths_and_fibre_lengths(body: str) -> None:
    """Every muscle keeps its length at the default pose, its optimal fibre and tendon
    slack lengths and its peak force."""
    import mujoco  # noqa: PLC0415

    a, b = _model(body), _model(f"{body}+wraps")
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    mujoco.mj_forward(a, da)
    mujoco.mj_forward(b, db)
    np.testing.assert_allclose(db.actuator_length, da.actuator_length, atol=1e-6)

    def l0_lt(m):  # noqa: ANN001, ANN202
        lr, g = m.actuator_lengthrange, m.actuator_gainprm
        l0 = (lr[:, 1] - lr[:, 0]) / (g[:, 1] - g[:, 0])
        return np.stack([l0, lr[:, 0] - g[:, 0] * l0], 1)

    muscle = a.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
    np.testing.assert_allclose(l0_lt(b)[muscle], l0_lt(a)[muscle], rtol=1e-9)
    np.testing.assert_array_equal(a.actuator_gainprm[:, 2], b.actuator_gainprm[:, 2])


def test_wrist_wraps_pass_is_idempotent() -> None:
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import wrist_wraps as ww  # noqa: PLC0415

    cfg = _body("elastic+wraps")
    twice = ww.apply(build_fullbody_v2_spec(cfg), cfg).compile()
    once = _model("elastic+wraps")
    assert (twice.njnt, twice.nsite, twice.ngeom) == (once.njnt, once.nsite, once.ngeom)
    for f in ("body_mass", "jnt_range", "actuator_lengthrange", "actuator_gainprm"):
        np.testing.assert_allclose(getattr(twice, f), getattr(once, f), err_msg=f)


@pytest.mark.parametrize("body", WRAPPED)
def test_proximal_row_follows_half_the_flexion(body: str) -> None:
    """1 s of passive dynamics from 60 deg wrist flexion: finite, and the row turns
    with :data:`~myosuite.core.fullbody_v2.wrist_wraps.ROW_SHARE` of the flexion (its
    hinge, on the lunate, at ``ROW_SHARE - 1`` times it)."""
    import math  # noqa: PLC0415

    import mujoco  # noqa: PLC0415

    from myosuite.core.fullbody_v2 import wrist_wraps as ww  # noqa: PLC0415

    m = _model(body)
    d = mujoco.MjData(m)
    rel = ww.ROW_SHARE - 1.0
    adr = {
        s: (
            m.jnt_qposadr[m.joint(f"flexion_{s}").id],
            m.jnt_qposadr[m.joint(ww.row_joint(s)).id],
        )
        for s in ww.SIDES
    }
    for f, r in adr.values():
        d.qpos[f], d.qpos[r] = math.radians(60), rel * math.radians(60)
    err = 0.0
    for _ in range(int(round(1.0 / m.opt.timestep))):
        mujoco.mj_step(m, d)
        err = max(err, *(abs(d.qpos[r] - rel * d.qpos[f]) for f, r in adr.values()))
    assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
    assert math.degrees(err) < 1.0, math.degrees(err)
