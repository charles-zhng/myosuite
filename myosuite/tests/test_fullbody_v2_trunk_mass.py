"""Trunk mass distribution of myofullbody_v2 against measured segment masses.

myo_sim's full body holds the pelvis twice: the ``myolegs`` pelvis and the
``myotorso`` sacrum, which carries the pelvis mass of the torso-only lumbar model
(Christophy et al. 2012) at the frame origin, the midpoint of the anterior superior
iliac spines. The gating references (two independent measurements that agree):

* trunk below L5 (pelvis): 10.7 % of body mass (Pearsall et al. 1996, CT, 2 men and
  2 women, abstract) and 11.17 % (de Leva 1996, Table 4, males, as reprinted in
  Karatsidis et al. 2017, Sensors 17:75, Table 1);
* T1 and L5 level masses: 1.1 % and 2.6 % of body mass in Pearsall et al. 1996
  (abstract) and in Keenan et al. 2014 (CT, 20 adolescents; text and Table 2);
* limb segment masses: de Leva 1996 and Chandler et al. 1975 (6 male cadavers,
  AMRL-TR-74-137, Tables 5, 7, 10, 13 and 17; per-subject fractions computed here).
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec

myo_sim = pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

PELVIS_FRACTIONS = (0.107, 0.1117)
"""Trunk below L5 over body mass: Pearsall et al. 1996, de Leva 1996 (males)."""
PELVIS_TOL = 0.20
"""Relative widening of the pelvis span (about 2.4 x the 8.3 % coefficient of
variation of trunk mass, Pearsall et al. 1994: 42.2 +/- 3.5 %)."""
LEVEL_FRACTIONS = {"torso": 0.011, "lumbar5": 0.026}
"""T1 and L5 level mass over body mass (Pearsall et al. 1996; Keenan et al. 2014)."""
LEVEL_TOL = 0.25
"""Relative tolerance on a level's mass (Keenan's level volumes vary 26-31 % SD)."""
LIMB_FRACTIONS = {
    "upper_arm": (0.0271, 0.0287, 0.0027),
    "forearm": (0.0162, 0.0170, 0.0008),
    "hand": (0.0061, 0.0056, 0.0003),
    "shank": (0.0433, 0.0414, 0.0040),
}
"""(de Leva 1996, Chandler 1975 mean, Chandler SD) mass over body mass."""
PELVIS_BODIES = ("pelvis", "sacrum", "myolegs_root")
"""Bodies welded to the root below L5."""
ORIGIN_TOL = 5e-3
"""A body's centre of mass within this distance [m] counts as at the pelvis origin."""
MIN_MASS = 0.01
"""Bodies lighter than this [kg] (phantom frames) are not checked."""

DEFAULT = FullbodyV2SpecConfig()


@pytest.fixture(scope="module")
def models() -> dict[str, mujoco.MjModel]:
    return {"default": build_fullbody_v2_spec(DEFAULT).compile()}


def _data(model: mujoco.MjModel) -> mujoco.MjData:
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    return d


def _fraction(model: mujoco.MjModel, names: tuple[str, ...]) -> float:
    return sum(float(model.body(n).mass[0]) for n in names) / float(
        model.body_subtreemass[0]
    )


def _check_no_com_at_pelvis_origin(model: mujoco.MjModel) -> None:
    d = _data(model)
    origin = d.xpos[model.body("pelvis").id]
    at = [
        (model.body(i).name, round(float(model.body_mass[i]), 3))
        for i in range(1, model.nbody)
        if model.body_mass[i] >= MIN_MASS
        and np.linalg.norm(d.xipos[i] - origin) < ORIGIN_TOL
    ]
    assert not at, f"bodies with their centre of mass at the pelvis origin: {at}"


def _check_pelvis_mass(model: mujoco.MjModel) -> None:
    frac = _fraction(model, PELVIS_BODIES)
    lo = min(PELVIS_FRACTIONS) * (1 - PELVIS_TOL)
    hi = max(PELVIS_FRACTIONS) * (1 + PELVIS_TOL)
    assert lo <= frac <= hi, (
        f"pelvis segment {frac:.4f} of body mass vs measured {PELVIS_FRACTIONS}"
    )


def _check_level_masses(model: mujoco.MjModel) -> None:
    for name, ref in LEVEL_FRACTIONS.items():
        frac = _fraction(model, (name,))
        assert abs(frac / ref - 1) <= LEVEL_TOL, (
            f"{name} {frac:.4f} of body mass vs measured {ref}"
        )


def _check_limb_masses(model: mujoco.MjModel) -> None:
    from myosuite.biomechanics.fullbody_parity import body_segments  # noqa: PLC0415

    segs = body_segments(model)
    for seg, (leva, chandler, sd) in LIMB_FRACTIONS.items():
        for side in "rl":
            frac = _fraction(model, tuple(segs[f"{seg}_{side}"]))
            lo, hi = min(leva, chandler) - 2 * sd, max(leva, chandler) + 2 * sd
            assert lo <= frac <= hi, (
                f"{seg}_{side} {frac:.4f} of body mass vs de Leva {leva}, "
                f"Chandler {chandler} +/- {sd}"
            )


def test_default_no_body_com_at_pelvis_origin(models) -> None:
    _check_no_com_at_pelvis_origin(models["default"])


def test_default_pelvis_segment_mass(models) -> None:
    _check_pelvis_mass(models["default"])


def test_default_t1_l5_level_masses(models) -> None:
    _check_level_masses(models["default"])


def test_default_limb_masses(models) -> None:
    _check_limb_masses(models["default"])
