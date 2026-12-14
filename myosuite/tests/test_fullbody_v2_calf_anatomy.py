"""Triceps surae architecture and moment arms of the v2 bodies against published measurements.

Sources:

* Ward, Eng, Smallwood & Lieber 2009, Clin Orthop Relat Res 467:1074, Table 3 (21 cadavers; fibre
  length normalised to 2.7 um sarcomeres): optimal fibre length and pennation, mean and SD.
* Crouzier, Lacourpaille, Nordez, Tucker & Hug 2018, J Exp Biol 221:jeb187260, Table 2 (MRI and
  ultrasound, 20 young adults): soleus share of the triceps surae functional PCSA, 60.4 +/- 5.2 %,
  range 50.6-68.5 %. Ward 2009 gives 62.7 % (derived from its PCSA means).
* Achilles moment arm (ankle dorsiflexion positive), the quadratic fits of Holzer, Paternoster, Hahn,
  Siebert & Seiberl 2020 (Sci Rep 10:19559, Table 2) evaluated at 20 deg plantarflexion, 0 and 10 deg
  dorsiflexion: Manal, Cowder & Buchanan 2013 (Physiol Rep 1:e00139; ultrasound, rest), Fath et al. 2010
  (J Appl Physiol 109:1644; tendon excursion and MRI centre of rotation, rest), Maganaris, Baltzopoulos &
  Sargeant 1998 (J Physiol 510:977; MRI, rest) and Rugg et al. 1990 (J Biomech; MRI). The bounds are the
  smallest and largest of these; tendon-excursion and centre-of-rotation methods differ by about 30 %.
* Gastrocnemius knee-flexion moment arm: Buford et al. 1997 (IEEE Trans Rehabil Eng 5:367; cadaver
  tendon excursion) 16-35 mm, Visser et al. 1990 (Eur J Appl Physiol 61:453; tendon excursion) 12-18 mm,
  Wretenberg et al. 1996 (in vivo MRI) 39-42 mm, as tabulated by Cleather, Southgate & Bull 2015
  (J Theor Biol 365:217, Table 2). The check is at full knee extension, against the smallest and largest.

Model values count as measured when they lie within two SDs of Ward's mean, or within the bounds above.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

TRICEPS = ("soleus", "gasmed", "gaslat")
WARD2009_FIBRE_CM = {
    "soleus": (4.40, 0.99),
    "gasmed": (5.10, 0.98),
    "gaslat": (5.88, 0.95),
}
"""Ward et al. 2009, Table 3: optimal fibre length, mean and SD [cm]."""
WARD2009_PENNATION_DEG = {
    "soleus": (28.3, 10.1),
    "gasmed": (9.9, 4.4),
    "gaslat": (12.0, 3.1),
}
"""Ward et al. 2009, Table 3: pennation angle, mean and SD [deg]."""
SOLEUS_PCSA_SHARE = (0.506, 0.685)
"""Crouzier et al. 2018: range over 20 subjects of the soleus share of triceps surae functional PCSA."""
ACHILLES_ARM_MM = {-20.0: (35.9, 56.4), 0.0: (35.3, 52.6), 10.0: (34.8, 49.2)}
"""Ankle angle [deg, dorsiflexion +] -> smallest and largest Achilles moment arm of the sources [mm]."""
GASTROC_KNEE_ARM_MM = (12.0, 42.0)
"""Smallest and largest gastrocnemius knee-flexion moment arm of Buford, Visser and Wretenberg [mm]."""

BODIES = ("rigid", "calibrated", "elastic", "calf_elastic", "default")
RIGID = ("rigid", "calibrated")

RIGID_GASMED_FIBRE = pytest.mark.xfail(
    strict=True,
    reason="g51: rigid-body medial gastrocnemius fibre 74.6 mm against Ward 2009's 51 +/- 9.8 mm "
    "(+2.4 SD); the elastic legs and enable_opensim_leg_architecture use Ward's value",
)
GASMED_KNEE_ARM = pytest.mark.xfail(
    strict=True,
    reason="g51: medial gastrocnemius knee-flexion moment arm 10.3 mm at full extension, below every "
    "published value (12-42 mm); the lateral head has 21.4 mm",
)


def _config(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415
    from myosuite.core.fullbody_v2.strength_variants import (  # noqa: PLC0415
        strength_variant,
    )

    return {
        "rigid": FullbodyV2SpecConfig.rigid,
        "default": FullbodyV2SpecConfig,
        "calibrated": lambda: strength_variant("ref_male_rigid"),
        "elastic": lambda: FullbodyV2SpecConfig.rigid(enable_elastic_muscles=True),
        "calf_elastic": lambda: strength_variant("ref_male_calf_elastic"),
        # rigid control: the opt-in OpenSim leg architecture
        "rigid_opensim_leg_architecture": lambda: FullbodyV2SpecConfig.rigid(
            enable_opensim_leg_architecture=True
        ),
    }[body]()


@cache
def _model(body: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415

    return build_fullbody_v2_spec(_config(body)).compile()


@cache
def _architecture(body: str) -> dict[str, tuple[float, float, float]]:
    """Per triceps muscle: peak isometric force [N], optimal fibre length [m], pennation [deg]."""
    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    model = _model(body)
    elastic = em.elastic_actuator_mask(model)
    out = {}
    for name in TRICEPS:
        a = model.actuator(f"{name}_r").id
        if elastic[a]:
            p = em.ElasticMuscleParams.from_model(model, [a])
            out[name] = (
                float(p.f_max[0]),
                float(p.l_opt[0]),
                float(np.degrees(p.alpha_0[0])),
            )
        else:
            lo, hi = model.actuator_lengthrange[a]
            r0, r1 = model.actuator_gainprm[a, 0:2]
            out[name] = (
                fp.peak_isometric_force(model, a),
                float((hi - lo) / (r1 - r0)),
                0.0,
            )
    return out


@cache
def _probe(body: str):  # noqa: ANN202
    from myosuite.biomechanics import moment_arm_refs as mar  # noqa: PLC0415

    return mar.MomentArmProbe(_model(body))


def _fibre_cases() -> list:
    cases = []
    for body in (*BODIES, "rigid_opensim_leg_architecture"):
        for muscle in TRICEPS:
            marks = RIGID_GASMED_FIBRE if (muscle == "gasmed" and body in RIGID) else ()
            cases.append(pytest.param(body, muscle, marks=marks, id=f"{body}-{muscle}"))
    return cases


@pytest.mark.parametrize(("body", "muscle"), _fibre_cases())
def test_triceps_optimal_fibre_length_within_ward2009(body: str, muscle: str) -> None:
    mean, sd = WARD2009_FIBRE_CM[muscle]
    cm = 100.0 * _architecture(body)[muscle][1]
    assert abs(cm - mean) <= 2.0 * sd, (body, muscle, round(cm, 2))


@pytest.mark.parametrize("body", [b for b in BODIES if b not in RIGID])
@pytest.mark.parametrize("muscle", TRICEPS)
def test_triceps_pennation_within_ward2009(body: str, muscle: str) -> None:
    """Rigid MuJoCo muscles have no pennation, so only the elastic bodies are checked."""
    mean, sd = WARD2009_PENNATION_DEG[muscle]
    deg = _architecture(body)[muscle][2]
    assert abs(deg - mean) <= 2.0 * sd, (body, muscle, round(deg, 1))


@pytest.mark.parametrize("body", BODIES)
def test_soleus_share_of_triceps_strength_within_measured_pcsa_share(body: str) -> None:
    f = {m: v[0] for m, v in _architecture(body).items()}
    share = f["soleus"] / sum(f.values())
    lo, hi = SOLEUS_PCSA_SHARE
    assert lo <= share <= hi, (body, round(share, 3))


@pytest.mark.parametrize("body", ("rigid", "calf_elastic", "default"))
@pytest.mark.parametrize("muscle", TRICEPS)
@pytest.mark.parametrize("ankle_deg", sorted(ACHILLES_ARM_MM))
def test_plantarflexion_arm_within_measured_achilles_arm(
    body: str, muscle: str, ankle_deg: float
) -> None:
    r = -float(
        _probe(body).moment_arms(
            (muscle,), "Ankle plantar(-)/dorsi(+)flexion", np.array([ankle_deg])
        )[0, 0]
    )
    lo, hi = ACHILLES_ARM_MM[ankle_deg]
    assert lo <= r <= hi, (body, muscle, ankle_deg, round(r, 1))


@pytest.mark.parametrize(
    ("body", "muscle"),
    [
        # the default wraps both heads over the condyles (fix_gastrocnemius_condyles)
        pytest.param(
            body, muscle, marks=GASMED_KNEE_ARM if fails else (), id=f"{muscle}-{body}"
        )
        for body in ("rigid", "calf_elastic", "default")
        for muscle in ("gasmed", "gaslat")
        for fails in [muscle == "gasmed" and body != "default"]
    ],
)
def test_gastrocnemius_knee_arm_at_extension_within_published_range(
    body: str, muscle: str
) -> None:
    r = float(
        _probe(body).moment_arms(
            (muscle,), "Knee extension(-)/flexion(+)", np.array([0.0])
        )[0, 0]
    )
    lo, hi = GASTROC_KNEE_ARM_MM
    assert lo <= r <= hi, (body, muscle, round(r, 1))
