"""Left/right symmetry of the arm and forearm muscles with the wrist and arm options on.

The tolerances are the P0.2 guard's (:func:`myosuite.core.fullbody_v2.symmetry.symmetry_violations`):
positions 10 um, parameters 1e-6 relative, moment arms 0.1 mm and forces 1 mN over
mirrored sweeps of every paired joint.
"""

from __future__ import annotations

from functools import cache

import pytest

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2

OPTIONS = {
    "clavicle_length+elastic": {
        "fix_clavicle_length": True,
        "enable_elastic_muscles": True,
    },
    "default+clavicle_length+arm_inertia+wrist_range": {
        "fix_clavicle_length": True,
        "enable_arm_inertia": True,
        "fix_wrist_range": True,
    },
    "arm_inertia+wrist_range": {"enable_arm_inertia": True, "fix_wrist_range": True},
    "default-shoulder_fibres": {"fix_shoulder_fibre_lengths": False},
    "wrist_range": {"fix_wrist_range": True},
    "wrist_wraps": {"fix_wrist_wraps": True},
    "arm_inertia+wrist_range+elastic": {
        "enable_arm_inertia": True,
        "fix_wrist_range": True,
        "enable_elastic_muscles": True,
    },
    "fingers+arm_inertia+wrist_range": {
        "enable_fingers": True,
        "enable_arm_inertia": True,
        "fix_wrist_range": True,
    },
    "default+arm_inertia+wrist_range+wrist_wraps": {
        "enable_arm_inertia": True,
        "fix_wrist_range": True,
        "fix_wrist_wraps": True,
    },
}
WRIST_MUSCLES = ("FCR", "FCU", "ECRL", "ECRB", "ECU", "PL")


def _config(name: str):  # noqa: ANN202
    """The options of *name* on the default body (names starting ``default``) or the rigid one."""
    from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig  # noqa: PLC0415

    if name.startswith("default"):
        return FullbodyV2SpecConfig(**OPTIONS[name])
    return FullbodyV2SpecConfig.rigid(**OPTIONS[name])


@cache
def _model(name: str):  # noqa: ANN202
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics.elastic_muscle import compile_spec  # noqa: PLC0415

    return compile_spec(build_fullbody_v2_spec(_config(name)))


def _arm_muscle_pairs(model) -> list[tuple[str, str]]:  # noqa: ANN001
    """Muscle pairs whose right path has a point on the right humerus or distal to it."""
    import mujoco  # noqa: PLC0415

    from myosuite.biomechanics import fullbody_parity as fp  # noqa: PLC0415

    arm = {model.body("humerus_r").id}
    for b in range(model.nbody):
        if model.body_parentid[b] in arm:
            arm.add(b)
    owner = {
        int(mujoco.mjtWrap.mjWRAP_SITE): model.site_bodyid,
        int(mujoco.mjtWrap.mjWRAP_SPHERE): model.geom_bodyid,
        int(mujoco.mjtWrap.mjWRAP_CYLINDER): model.geom_bodyid,
    }
    muscles = set(fp.muscle_actuators(model))
    maps, _ = fp.symmetry_maps(model)
    out = []
    for rn, ln in maps.actuators.pairs:
        a = model.actuator(rn).id
        if a not in muscles:
            continue
        t = model.actuator_trnid[a, 0]
        wraps = range(model.tendon_adr[t], model.tendon_adr[t] + model.tendon_num[t])
        if any(
            owner[int(model.wrap_type[w])][model.wrap_objid[w]] in arm
            for w in wraps
            if int(model.wrap_type[w]) in owner
        ):
            out.append((rn, ln))
    return out


def test_arm_pairs_cover_the_wrist_muscles() -> None:
    pairs = _arm_muscle_pairs(_model("arm_inertia+wrist_range"))
    assert {(m, f"{m}_l") for m in WRIST_MUSCLES} <= set(pairs)
    assert len(pairs) > 30


@pytest.mark.parametrize("name", list(OPTIONS))
def test_arm_and_forearm_muscles_mirror(name: str) -> None:
    """No arm or forearm muscle pair deviates beyond the P0.2 guard's tolerances, in
    geometry, parameters (``gainprm``, ``biasprm``, ``lengthrange``) or function."""
    from myosuite.core.fullbody_v2 import symmetry  # noqa: PLC0415

    model = _model(name)
    names = {n for pair in _arm_muscle_pairs(model) for n in pair}
    violations, _, _ = symmetry.symmetry_violations(model)
    arm = [v for v in violations if any(f" {n} " in f" {v} " for n in names)]
    assert arm == [], "\n".join(arm)
    assert violations == [], "\n".join(violations)
