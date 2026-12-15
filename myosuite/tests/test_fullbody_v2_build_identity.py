"""The ``myofullbody_v2`` builder's output is pinned bit for bit and its cost bounded.

The build shares the spec before subject scaling with its reference bodies (the
uncalibrated body of a strength calibration, the unscaled body of the elastic pass).
These tests pin the compiled bodies, check that the passes before scaling read no
field the sharing resets, and bound the compiles of a cold build.
"""

from __future__ import annotations

import dataclasses
import hashlib
import platform
import sys
from collections.abc import Callable

import mujoco
import numpy as np
import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, builder
from myosuite.core.model_builder import clear_spec_caches
from myosuite.physics.elastic_muscle import compile_spec
from myosuite.tests.support.fullbody_v2_fixes import OLD_CALIBRATION

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2


def _subject() -> FullbodyV2SpecConfig:
    from myosuite.core.fullbody_v2.subject_bodies import (  # noqa: PLC0415
        SubjectData,
        subject_body,
    )

    body = subject_body(SubjectData(subject="X01", height=1.6, mass=65.0), check=False)
    return dataclasses.replace(body.config(), length_refit=("soleus_r", "soleus_l"))


BODIES: dict[str, Callable[[], FullbodyV2SpecConfig]] = {
    "default": FullbodyV2SpecConfig,
    "rigid": FullbodyV2SpecConfig.rigid,
    "calf": lambda: FullbodyV2SpecConfig(strength_calibration=OLD_CALIBRATION),
    "subject": _subject,
}

PINNED_PLATFORM = ("4.1.0", "Linux", "x86_64")
"""``(mujoco version, system, machine)`` the digests were recorded on."""

DIGESTS: dict[str, str] = {
    "default": "02b923a5a7d16fe360125cf15a7feedd91569c30142a155d4e94ebb820d4529e",
    "rigid": "efb96ad64eb6ca5a21fd543a26f3d66e2b9cc5a2a653b1c0e489b1739fa167e4",
    "calf": "586db2352741ae0085cb661830645ec2a0b04db200d9063f6a347132d55edef6",
    "subject": "58d6ad84ba18637b378f1eae0f2db2d51ffd892c0a5922b9ba14e106bb3f0ff5",
}
"""SHA-256 of each body's compiled model (``mj_saveModel``), built with empty spec
caches and one BLAS thread (the last bits of the build follow the BLAS thread
count). A change that alters a body on purpose updates these."""

DEFAULT_FINGERPRINT = "cc8a1affec8310d4"

MAX_COMPILES = 43
"""Compiles of one cold build of the default body (84 before the build shared its
spec before scaling with its reference bodies)."""


def model_digest(model: mujoco.MjModel) -> str:
    """SHA-256 of every field of *model*: its MJB serialisation."""
    buf = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buf)
    return hashlib.sha256(buf.tobytes()).hexdigest()


@pytest.mark.parametrize("body", sorted(BODIES))
def test_body_is_pinned(body: str) -> None:
    here = (mujoco.__version__, platform.system(), platform.machine())
    if here != PINNED_PLATFORM:
        pytest.skip(f"digests recorded on {PINNED_PLATFORM}, running on {here}")
    threadpoolctl = pytest.importorskip("threadpoolctl")
    clear_spec_caches()
    with threadpoolctl.threadpool_limits(limits=1, user_api="blas"):
        model = compile_spec(builder.build_fullbody_v2_spec(BODIES[body]()))
    assert model_digest(model) == DIGESTS[body]


def test_default_fingerprint() -> None:
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        V2_MODEL,
        kinematic_fingerprint,
    )

    assert kinematic_fingerprint(V2_MODEL) == DEFAULT_FINGERPRINT


@pytest.mark.slow
@pytest.mark.parametrize("body", ["default", "subject"])
def test_shared_build_matches_unshared(
    body: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sharing the spec before scaling changes no value of the built body."""
    cfg = BODIES[body]()
    clear_spec_caches()
    shared = model_digest(compile_spec(builder.build_fullbody_v2_spec(cfg)))
    monkeypatch.setenv("MYOSUITE_SPEC_CACHE", "0")
    assert model_digest(compile_spec(builder.build_fullbody_v2_spec(cfg))) == shared


def _reads_before_scaling(
    cfg: FullbodyV2SpecConfig, monkeypatch: pytest.MonkeyPatch
) -> dict[str, set[str]]:
    reads: dict[str, set[str]] = {}
    current: list[str] = []
    getattribute = FullbodyV2SpecConfig.__getattribute__

    def tracked(self: FullbodyV2SpecConfig, name: str) -> object:
        caller = sys._getframe(1).f_code.co_name
        if current and caller not in ("__hash__", "__eq__", "__repr__"):
            reads.setdefault(current[-1], set()).add(name)
        return getattribute(self, name)

    enabled = builder.enabled_passes

    def wrapped(c: FullbodyV2SpecConfig) -> list:
        def run(entry: builder.PassEntry, fn: builder.PassFn) -> builder.PassFn:
            def pass_fn(spec: mujoco.MjSpec, c: FullbodyV2SpecConfig) -> mujoco.MjSpec:
                current.append(entry.module)
                try:
                    return fn(spec, c)
                finally:
                    current.pop()

            return pass_fn

        return [(e, run(e, fn)) for e, fn in enabled(c)]

    monkeypatch.setenv("MYOSUITE_SPEC_CACHE", "0")
    monkeypatch.setattr(builder, "enabled_passes", wrapped)
    monkeypatch.setattr(FullbodyV2SpecConfig, "__getattribute__", tracked)
    passes = [e for e, _ in enabled(cfg) if not e.after_scaling]
    builder._pre_scaling_spec(cfg, len(passes))
    return reads


@pytest.mark.parametrize(
    "cfg",
    [
        FullbodyV2SpecConfig(),
        FullbodyV2SpecConfig.rigid(
            enable_opensim_leg_architecture=True,
            enable_jrf_sensors=True,
            enable_midfoot=True,
            enable_neck=True,
        ),
    ],
    ids=["default", "options"],
)
def test_passes_before_scaling_read_no_shared_field(
    cfg: FullbodyV2SpecConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No pass before scaling reads a strength field, and only the marked ones read a
    muscle-model field, so the shared spec is the one each body would build."""
    reads = _reads_before_scaling(cfg, monkeypatch)
    marked = {e.module for e in builder.PASSES if e.reads_muscle_model}
    assert reads
    for module, names in reads.items():
        assert not names & set(builder.STRENGTH_FIELDS), module
        if module not in marked:
            assert not names & set(builder.MUSCLE_MODEL_FIELDS), module


def test_compiles_per_build_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cold build of the default body compiles at most :data:`MAX_COMPILES` times
    (a count, so the bound does not depend on the machine)."""
    from myosuite.core.fullbody_v2 import strength_variants  # noqa: PLC0415

    count = [0]
    compile_ = mujoco.MjSpec.compile

    def counted(self: mujoco.MjSpec) -> mujoco.MjModel:
        count[0] += 1
        return compile_(self)

    clear_spec_caches()
    strength_variants._reference_muscles.cache_clear()
    monkeypatch.setattr(mujoco.MjSpec, "compile", counted)
    builder.build_fullbody_v2_spec(FullbodyV2SpecConfig())
    assert count[0] <= MAX_COMPILES
