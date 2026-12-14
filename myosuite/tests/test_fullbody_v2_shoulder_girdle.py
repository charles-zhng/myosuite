"""Shoulder-girdle bone geometry of the v2 bodies at the arms-hanging posture.

Against upright CT (Matsumura et al. 2020, 200 shoulders), bone pins (Ludewig et al.
2009) and clavicle morphometry (Yang et al. 2017; McGraw et al. 2009); see
:mod:`~myosuite.biomechanics.shoulder_girdle_refs`. Known failures are strict xfails
with the measured and reference numbers.
"""

from __future__ import annotations

from functools import cache

import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

BODIES = ("elastic", "default", "elastic+clavicle", "default+clavicle")
"""The two reference bodies without and with ``fix_clavicle_length``."""

SHORT_CLAVICLE = {
    "clavicle_length_mm": (
        "clavicle 131.2 mm end to end against 156.0 +/- 9.0 (Yang 2017, CT, 50 men) "
        "and 161.3 +/- 10.8 (McGraw 2009, radiographs)"
    ),
    "scapula_lateral_mm": (
        "scapula centroid 102.8 mm lateral of the sternal notch against 138.5 +/- 11.0 "
        "(Matsumura 2020, upright CT, 200 shoulders): the short clavicle holds the "
        "shoulder girdle medial"
    ),
}
"""Failures of the bodies without ``fix_clavicle_length`` (both sides)."""


def _config(body: str):  # noqa: ANN202
    """The uncalibrated elastic body or the default, from explicit options."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    on = body.endswith("+clavicle")
    if body.startswith("elastic"):
        return FullbodyV2SpecConfig.rigid(
            enable_elastic_muscles=True, fix_clavicle_length=on
        )
    return FullbodyV2SpecConfig(fix_clavicle_length=on)


@cache
def _model(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics.elastic_muscle import compile_spec  # noqa: PLC0415

    return compile_spec(build_fullbody_v2_spec(_config(body)))


@cache
def _geometry(body: str, side: str) -> dict[str, float]:
    from myosuite.biomechanics import shoulder_girdle_refs as sg  # noqa: PLC0415

    return sg.girdle_geometry(_model(body), side)


def _cases(keys: tuple[str, ...]) -> list:
    cases = []
    for body in BODIES:
        for side in ("r", "l"):
            for key in keys:
                why = None if body.endswith("+clavicle") else SHORT_CLAVICLE.get(key)
                marks = pytest.mark.xfail(strict=True, reason=why) if why else ()
                cases.append(
                    pytest.param(
                        body, side, key, marks=marks, id=f"{body}-{side}-{key}"
                    )
                )
    return cases


def test_references_agree() -> None:
    from myosuite.biomechanics import shoulder_girdle_refs as sg  # noqa: PLC0415
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    for refs in (
        sg.CLAVICLE_LENGTH_MM,
        sg.CLAVICLE_RETRACTION_DEG,
        sg.CLAVICLE_ELEVATION_DEG,
    ):
        assert ul.agree(refs), refs[0].source


@pytest.mark.parametrize("body,side,key", _cases(("clavicle_length_mm",)))
def test_clavicle_length(body: str, side: str, key: str) -> None:
    from myosuite.biomechanics import shoulder_girdle_refs as sg  # noqa: PLC0415
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    v = _geometry(body, side)[key]
    assert ul.within_any(v, sg.CLAVICLE_LENGTH_MM), round(v, 1)


@pytest.mark.parametrize(
    "body,side,key",
    _cases(("clavicle_retraction_deg", "clavicle_elevation_deg")),
)
def test_clavicle_orientation(body: str, side: str, key: str) -> None:
    from myosuite.biomechanics import shoulder_girdle_refs as sg  # noqa: PLC0415
    from myosuite.biomechanics import upper_limb_refs as ul  # noqa: PLC0415

    refs = {
        "clavicle_retraction_deg": sg.CLAVICLE_RETRACTION_DEG,
        "clavicle_elevation_deg": sg.CLAVICLE_ELEVATION_DEG,
    }[key]
    v = _geometry(body, side)[key]
    assert ul.within_any(v, refs), round(v, 1)


_POSITION_KEYS = (
    "clavicle_anterior_mm",
    "clavicle_superior_mm",
    "clavicle_lateral_mm",
    "scapula_anterior_mm",
    "scapula_superior_mm",
    "scapula_lateral_mm",
)


@pytest.mark.parametrize("body,side,key", _cases(_POSITION_KEYS))
def test_girdle_position(body: str, side: str, key: str) -> None:
    from myosuite.biomechanics import shoulder_girdle_refs as sg  # noqa: PLC0415

    bone, axis, _ = key.split("_")
    refs = sg.CLAVICLE_CENTRE_MM if bone == "clavicle" else sg.SCAPULA_CENTRE_MM
    v = _geometry(body, side)[key]
    if axis == "anterior":
        ref, v = refs["posterior"], -v
    elif axis == "superior" and "inferior" in refs:
        ref, v = refs["inferior"], -v
    else:
        ref = refs[axis]
    lo, hi = ref.band()
    assert lo <= v <= hi, (key, round(v, 1), ref.mean, ref.sd)


@pytest.mark.parametrize("body", BODIES)
def test_left_mirrors_right(body: str) -> None:
    """The girdle is mirrored; the thorax landmarks (rib-cage mesh) are not quite."""
    r, le = _geometry(body, "r"), _geometry(body, "l")
    assert le["clavicle_length_mm"] == pytest.approx(r["clavicle_length_mm"], abs=1e-3)
    for k, v in r.items():
        assert le[k] == pytest.approx(v, abs=0.5), k


def _native_neutral_lengths(on: bool):  # noqa: ANN202
    """Normalised fibre lengths at the neutral pose of the rigid-tendon body."""
    import mujoco  # noqa: PLC0415

    from myosuite.biomechanics.fullbody_parity import KinematicProbe  # noqa: PLC0415
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
    )

    m = build_fullbody_v2_spec(
        FullbodyV2SpecConfig.rigid(fix_clavicle_length=on)
    ).compile()
    probe = KinematicProbe(m)
    probe.set(probe.default_qpos())
    lr, rng = m.actuator_lengthrange, m.actuator_gainprm[:, :2]
    norm = rng[:, 0] + (probe.data.actuator_length - lr[:, 0]) * (
        (rng[:, 1] - rng[:, 0]) / (lr[:, 1] - lr[:, 0])
    )
    muscles = m.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE
    return norm[muscles], probe.data.actuator_length[muscles]


def test_neutral_fibre_lengths_kept() -> None:
    import numpy as np  # noqa: PLC0415

    off, len_off = _native_neutral_lengths(False)
    on, len_on = _native_neutral_lengths(True)
    assert np.abs(len_on - len_off).max() > 1e-3  # some paths do change
    np.testing.assert_allclose(on, off, atol=1e-6)


def test_pass_is_idempotent() -> None:
    from myosuite.core.fullbody_v2 import (  # noqa: PLC0415
        FullbodyV2SpecConfig,
        build_fullbody_v2_spec,
        clavicle_length,
    )

    cfg = FullbodyV2SpecConfig.rigid(fix_clavicle_length=True)
    spec = build_fullbody_v2_spec(cfg)
    assert clavicle_length.apply(spec, cfg) is spec
