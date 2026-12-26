# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``scripts/fullbody_v2/release_checks.py``: the table names real tests, the body swap
builds the body under test, and the gates follow the release rules."""

from __future__ import annotations

import ast
import fnmatch
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.tier2

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "fullbody_v2"
    / "release_checks.py"
)


@pytest.fixture(scope="module")
def rc() -> ModuleType:
    spec = importlib.util.spec_from_file_location("release_checks", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _row(status: str, gate: str = "", grade: str = "gating", region: str = "leg"):  # noqa: ANN202
    return {"status": status, "gate": gate, "grade": grade, "region": region, "basis": "own"}  # fmt: skip


def _rows(knee: str = "pass", hip: str = "pass", bend: str = "pass") -> dict:
    return {
        "knee": _row(knee, "A1a"),
        "hip": _row(hip),
        "bend": _row(bend, "B1", region="trunk and neck"),
        "effort": _row("pass", "B2", region="trunk and neck"),
        "stand": _row("pass", "B3", region="trunk and neck"),
        "reported": _row("fail", grade="informational"),
    }


def _state(rc: ModuleType, body: dict, original: dict, **kw: dict) -> dict[str, str]:
    return {gate: state for gate, state, _ in rc.verdicts(body, original, **kw)}


def test_every_line_names_a_test(rc: ModuleType) -> None:
    for c in rc.load_checks():
        path = Path(__file__).with_name(f"test_fullbody_v2_{c.file}.py")
        names = {n.name for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)}  # fmt: skip
        assert fnmatch.filter(names, c.test), (c.file, c.test)
        assert c.region in rc.REGIONS and c.needs in ("", *rc.TISSUES), c
        assert c.grade in ("gating", "informational"), c
        assert c.basis in ("own", "independent"), c


def test_norms_without_a_stated_angle_do_not_gate(rc: ModuleType) -> None:
    """Harbo 2012 does not state its test angles: listed as reported, judges nothing."""
    from myosuite.biomechanics.upper_limb_refs import STRENGTH_GATES  # noqa: PLC0415

    def grades(file: str, test: str, case: str) -> list[str]:
        return [c.grade for c in rc.load_checks() if c.matches(file, test, case)]

    for action in ("ankle_dorsiflexion", "hip_flexion", "knee_extension", "shoulder_abduction", "elbow_flexion", "wrist_flexion"):  # fmt: skip
        found = grades("pcsa_strength", "test_norms_without_a_stated_angle_are_reported", action)  # fmt: skip
        assert found == ["informational"], action
    for action in ("shoulder_abduction", "elbow_flexion", "wrist_flexion"):
        found = grades("upper_limb", "test_strength_without_a_stated_angle_is_reported", f"default+arm-{action}/harbo")  # fmt: skip
        assert found == ["informational"], action
    assert not [k for keys in STRENGTH_GATES.values() for k in keys if "harbo" in k]


def test_body_under_test_replaces_every_build(rc: ModuleType) -> None:
    pytest.importorskip("myo_sim")
    from myosuite.core import fullbody_v2 as package  # noqa: PLC0415

    build = package.build_fullbody_v2_spec
    with rc.body_under_test(rc.body_config(rc.ORIGINAL)):
        got = package.build_fullbody_v2_spec(package.FullbodyV2SpecConfig()).compile()
    assert package.build_fullbody_v2_spec is build
    present = {k: has(got) for k, has in rc.TISSUES.items()}
    assert present == dict.fromkeys(rc.TISSUES, False)
    default = build(package.FullbodyV2SpecConfig()).compile()
    assert all(has(default) for has in rc.TISSUES.values())


def test_gates_of_a_body_that_passes_everything(rc: ModuleType) -> None:
    gates = rc.verdicts(_rows(), _rows())
    states = {g: s for g, s, _ in gates}
    assert {states[g] for g in ("A1", "A1a", "A2", "A3", "B1", "B2", "B3")} == {"pass"}  # fmt: skip
    assert {states[g] for g in rc.WITHOUT_CHECK} == {"not computed"}
    assert rc.overall(gates) == "not computed"


def test_regression_against_the_original_fails_a3(rc: ModuleType) -> None:
    body, original = _rows(hip="error"), _rows(bend="fail")
    assert rc.regressions(body, original) == ["hip"]
    states = _state(rc, body, original)
    assert (states["A1"], states["A2"], states["A3"]) == ("fail", "fail", "fail")
    states = _state(rc, body, original, accepted={"hip": "cause"})
    assert (states["A1"], states["A3"]) == ("pass", "pass")
    assert _state(rc, _rows(hip="fail"), _rows(hip="absent"))["A3"] == "pass"


def test_skipped_checks_leave_the_gate_open(rc: ModuleType) -> None:
    assert _state(rc, _rows(hip="skipped"), _rows())["A1"] == "not computed"


@pytest.mark.parametrize("key", ["knee", "bend", "stand", "reported", "unknown"])
def test_what_cannot_be_accepted(rc: ModuleType, key: str) -> None:
    """Knee extension and bending never; nor a passing, informational or unknown check."""
    with pytest.raises(ValueError, match=key):
        rc.verdicts(_rows("fail", bend="fail"), _rows(), accepted={key: "cause"})
