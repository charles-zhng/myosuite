"""No myofullbody_v2 module or test reaches into another module's private names."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.tier1

ROOT = Path(__file__).resolve().parents[2]
V2_FILES = (
    "myosuite/core/fullbody_v2/**/*.py",
    "myosuite/physics/elastic_muscle.py",
    "myosuite/biomechanics/calibration.py",
    "myosuite/biomechanics/cmaes*.py",
    "myosuite/biomechanics/fullbody_parity.py",
    "myosuite/biomechanics/hand_strength.py",
    "myosuite/biomechanics/joint_loads.py",
    "myosuite/biomechanics/metabolics.py",
    "myosuite/biomechanics/parity_contracts.py",
    "myosuite/biomechanics/plantar.py",
    "myosuite/envs/myo/backends/mjlab/elastic_muscle_warp.py",
    "myosuite/envs/myo/backends/mjlab/tasks/mdp/elastic_muscles.py",
    "myosuite/envs/myo/backends/mjlab/tasks/mdp/joint_loads.py",
    "myosuite/envs/myo/backends/mjlab/tasks/mdp/rewards.py",
    "myosuite/envs/myo/backends/mjlab/tasks/mimic_directional/*.py",
    "myosuite/envs/myo/tasks/mimic/directional/*.py",
    "scripts/fullbody_v2/*.py",
    "myosuite/tests/test_fullbody_v2_*.py",
    "myosuite/tests/test_elastic_muscle_*.py",
    "myosuite/tests/test_cmaes_calibration*.py",
    "myosuite/tests/test_metabolics.py",
    "myosuite/tests/test_joint_loads.py",
    "myosuite/tests/test_no_cluster_paths.py",
)


def _private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def private_uses(source: str) -> list[str]:
    """``from m import _x`` and ``alias._x`` on imported names in *source*."""
    tree = ast.parse(source)
    aliases: set[str] = set()
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                aliases.add(a.asname or a.name)
                if _private(a.name):
                    found.append(f"{node.lineno}: from {node.module} import {a.name}")
        elif isinstance(node, ast.Import):
            aliases.update(a.asname or a.name.split(".")[0] for a in node.names)
    found += [
        f"{node.lineno}: {node.value.id}.{node.attr}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in aliases
        and _private(node.attr)
    ]
    return found


def test_files_are_found() -> None:
    for pattern in V2_FILES:
        assert list(ROOT.glob(pattern)), pattern


def test_detector_flags_both_forms() -> None:
    src = "from a.b import _c, d\nimport e.f as g\nfrom h import i\ng._j\ni._k\nd.__l\n"
    assert private_uses(src) == ["1: from a.b import _c", "4: g._j", "5: i._k"]


def test_v2_modules_use_no_private_names_of_other_modules() -> None:
    bad = {
        str(path.relative_to(ROOT)): hits
        for pattern in V2_FILES
        for path in sorted(ROOT.glob(pattern))
        if (hits := private_uses(path.read_text()))
    }
    assert not bad, bad
