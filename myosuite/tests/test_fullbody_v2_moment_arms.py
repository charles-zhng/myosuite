"""Leg moment arms of myofullbody_v2 against measured curves (Chen and Franklin 2025).

The mapping and envelope tests run without data; the comparisons need the
compilation under ``$MYOSUITE_BIOMECH_REFS`` and are skipped without it.
Thresholds are this model's measured values rounded, not literature targets.
"""

from __future__ import annotations

import numpy as np
import pytest

from myosuite.biomechanics import moment_arm_refs as mar
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

needs_chen = pytest.mark.biomech_refs(str(mar.CHEN2025_CSV))


@pytest.fixture(scope="module")
def probe() -> mar.MomentArmProbe:
    return mar.MomentArmProbe(build_fullbody_v2_spec(FullbodyV2SpecConfig()).compile())


@pytest.fixture(scope="module")
def curves() -> list[mar.MeasuredCurve]:
    return mar.load_measured_curves(biomech_refs_root() / mar.CHEN2025_CSV)


def test_every_mapped_muscle_exists(probe: mar.MomentArmProbe) -> None:
    for match in mar.MUSCLE_MAP.values():
        probe.actuators(match.muscles)
    for dof in mar.DOF_MAP:
        probe.joint(dof)


@pytest.mark.parametrize(
    ("muscle", "dof", "sign"),
    [
        ("tibant", "Ankle plantar(-)/dorsi(+)flexion", 1),
        ("soleus", "Ankle plantar(-)/dorsi(+)flexion", -1),
        ("tibpost", "Ankle eversion(-)/inversion(+)", 1),
        ("perlong", "Ankle eversion(-)/inversion(+)", -1),
        ("addlong", "Hip abduction(-)/adduction(+)", 1),
        ("piri", "Hip external(-)/internal(+) rotation", -1),
        ("semiten", "Knee extension(-)/flexion(+)", 1),
        ("vaslat", "Knee extension(-)/flexion(+)", -1),
        ("glmax2", "Hip extension(-)/flexion(+)", -1),
    ],
)
def test_sign_convention(
    probe: mar.MomentArmProbe, muscle: str, dof: str, sign: int
) -> None:
    """The compilation's signs: positive moves the joint in the DoF's positive direction."""
    r = probe.moment_arms((muscle,), dof, np.array([10.0 if "Knee" in dof else 0.0]))[
        0, 0
    ]
    assert np.sign(r) == sign and abs(r) > 5.0


def test_envelope_and_outside_distance() -> None:
    def curve(x: list[float], y: list[float]) -> mar.MeasuredCurve:
        n = len(x)
        return mar.MeasuredCurve(
            1,
            1,
            "t",
            "m",
            "TE",
            "YM",
            "Knee extension(-)/flexion(+)",
            "",
            np.array(x),
            np.full(n, np.nan),
            np.array(y),
        )

    env = mar.envelope(
        [curve([0, 10, 20], [10, 20, 30]), curve([10, 20, 30], [5, 5, 5])], step_deg=10
    )
    np.testing.assert_allclose(env.grid_deg, [0, 10, 20, 30])
    np.testing.assert_allclose(env.lo, [10, 5, 5, 5])
    np.testing.assert_allclose(env.hi, [10, 20, 30, 5])
    np.testing.assert_allclose(env.count, [1, 2, 2, 1])
    d = mar.outside_distance(env, np.array([12.0, 4.0, 31.0, 5.0]))
    np.testing.assert_allclose(d, [2.0, -1.0, 1.0, 0.0])
    res = mar.compare(env, np.array([12.0, 4.0, 31.0, 5.0]))
    assert res["max_outside_mm"] == pytest.approx(-1.0)


@needs_chen
def test_compilation_units_and_signs(curves: list[mar.MeasuredCurve]) -> None:
    """Achilles tendon about -50 mm at the ankle, patellar tendon about -45 mm at the knee."""

    def median(muscle: str, dof: str) -> float:
        return float(
            np.median(
                np.concatenate(
                    [
                        c.value_mm
                        for c in curves
                        if c.muscle == muscle and c.primary_dof == dof
                    ]
                )
            )
        )

    assert -60 < median("Achilles tendon", "Ankle plantar(-)/dorsi(+)flexion") < -40
    assert -50 < median("Patellar tendon", "Knee extension(-)/flexion(+)") < -35
    assert median("Tibialis anterior", "Ankle plantar(-)/dorsi(+)flexion") > 25


@needs_chen
def test_mapping_covers_the_compilation(curves: list[mar.MeasuredCurve]) -> None:
    unmapped = {
        c.muscle for c in curves if mar.mapping_status(c) == "no entry in MUSCLE_MAP"
    }
    assert not unmapped
    assert sum(mar.mapping_status(c) is None for c in curves) >= 250


@needs_chen
@pytest.mark.parametrize(
    ("muscle", "dof", "max_out_mm"),
    [
        ("Gluteus maximus", "Hip extension(-)/flexion(+)", 3.0),
        ("Tibialis posterior", "Ankle eversion(-)/inversion(+)", 3.0),
        ("Semitendinosus", "Knee extension(-)/flexion(+)", 10.0),
        ("Biceps femoris (long)", "Knee extension(-)/flexion(+)", 12.0),
    ],
)
def test_v2_within_measured_spread(
    probe: mar.MomentArmProbe,
    curves: list[mar.MeasuredCurve],
    muscle: str,
    dof: str,
    max_out_mm: float,
) -> None:
    cs = [
        c
        for c in curves
        if c.muscle == muscle
        and c.primary_dof == dof
        and c.swept == "primary"
        and mar.mapping_status(c) is None
    ]
    cs = [t for t in (mar.trim_to_range(probe, c)[0] for c in cs) if t is not None]
    env = mar.envelope(cs)
    model, _ = mar.model_on_grid(probe, mar.MUSCLE_MAP[muscle], cs, env.grid_deg)
    res = mar.compare(env, model)
    assert res["sign_agreement"] == 1.0
    assert abs(res["max_outside_mm"]) <= max_out_mm
