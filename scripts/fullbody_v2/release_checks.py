#!/usr/bin/env python
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Release checks of a ``myofullbody_v2`` body against human measurements.

Runs the comparisons with human data of ``myosuite/tests/test_fullbody_v2_*.py`` on one
body and on the original body (``myofullbody_v2_native``), and prints and writes
``release_checks.md`` and ``release_checks.json`` to ``--out``: pass, fail and absent per
region, the checks independent of the data the body was built from, what the original
passes and the body fails, and a verdict per release gate::

    python scripts/fullbody_v2/release_checks.py --out OUT
    python scripts/fullbody_v2/release_checks.py --out OUT --set fix_hip_capsule=true

``release_checks.csv`` lists the checks: region, grade, basis (``own``: the body takes
the value from the source or was fitted to it), the test and the glob on its case ids,
the tissue it needs, and the release gate it decides. It holds no number: the tests
decide with their own references and limits, on the right side of the body.

Each body runs in its own process, in which :func:`body_under_test` makes every body the
tests build the one under test. The tests' expected-failure marks are ignored. A check
whose tissue the body lacks is ``absent`` (the measured forward bends need thoracic
joints, which the original body does not have); a test that cannot be evaluated although the
tissue exists is ``error`` and counts as failed; missing reference data give ``skipped``.
An informational test that records a value without judging it is ``reported``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import fnmatch
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import pytest

REPO = Path(__file__).resolve().parents[2]
TABLE = Path(__file__).with_suffix(".csv")
ORIGINAL = "myofullbody_v2_native"
REGIONS = ("leg", "trunk and neck", "arm and hand")

ACCEPTED: dict[str, str] = {}
"""Errors the user accepted: check id -> cause and the uses it affects."""
NEVER_ACCEPTED = ("A1a", "B1", "B4")
"""Gates whose checks cannot be accepted (knee extension, bending, walking energy)."""
WITHOUT_CHECK = {
    "B4": "metabolic power of the least-effort walk",
    "B5": "push-off of the least-effort walk",
    "B6": "hip contact force of the least-effort walk",
    "C": "policies trained on both bodies",
    "D": "tests on both backends, speed, licences, model card, subject recipe",
}
"""Release gates no check covers yet."""


def _named(kind: str, name: str) -> Callable[[mujoco.MjModel], bool]:
    return lambda m: mujoco.mj_name2id(m, getattr(mujoco.mjtObj, kind), name) >= 0


def _elastic(model: mujoco.MjModel) -> bool:
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    return em.has_elastic_muscles(model)


def _ligaments(model: mujoco.MjModel) -> bool:
    from myosuite.core.fullbody_v2.ligaments import PREFIX  # noqa: PLC0415

    return any(
        model.tendon(t).name.startswith(PREFIX) and model.tendon_stiffness[t] > 0
        for t in range(model.ntendon)
    )


TISSUES: dict[str, Callable[[mujoco.MjModel], bool]] = {
    "elastic tendons": _elastic,
    "ligaments": _ligaments,
    "plantar fascia": _named("mjOBJ_TENDON", "lig_PF_r"),
    "midfoot joint": _named("mjOBJ_JOINT", "midfoot_angle_r"),
    "foot muscles": _named("mjOBJ_ACTUATOR", "abdhal_r"),
    "obturators": _named("mjOBJ_ACTUATOR", "obtint_r"),
    "passive spine": lambda m: bool(m.jnt_stiffness[m.joint("L4_L5_FE").id] > 0),
    "thoracic joints": _named("mjOBJ_JOINT", "T7_T8_FE"),
    "thoracic short extensors": lambda m: any(
        m.actuator(a).name.startswith("TS_") for a in range(m.nu)
    ),
}
"""What a check may need -> whether a compiled body has it."""


@dataclasses.dataclass(frozen=True)
class Check:
    """One line of ``release_checks.csv``."""

    region: str
    grade: str
    basis: str
    file: str
    test: str
    cases: tuple[str, ...]
    needs: str
    gate: str

    def matches(self, file: str, test: str, case: str) -> bool:
        """Whether the check covers *case* of *test* in the test file *file*."""
        return (
            file == self.file
            and fnmatch.fnmatchcase(test, self.test)
            and any(fnmatch.fnmatchcase(case, c) for c in self.cases)
        )


def load_checks(path: Path = TABLE) -> list[Check]:
    """The table of checks."""
    with path.open(newline="") as f:
        return [Check(**{**r, "cases": tuple(r["cases"].split())}) for r in csv.DictReader(f)]  # fmt: skip


def body_config(name: str, options: Sequence[str] = ()) -> Any:
    """The builder config of model *name* with ``FIELD=JSON`` *options* applied."""
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        model_cfg,
        resolve_model,
    )

    cfg = model_cfg(resolve_model(name)).body_cfg
    if cfg is None:
        raise ValueError(f"{name!r} is not a myofullbody_v2 body")
    changes = {k: json.loads(v) for k, v in (o.split("=", 1) for o in options)}
    return dataclasses.replace(cfg, **changes)


@contextlib.contextmanager
def body_under_test(cfg: Any) -> Iterator[None]:
    """Every body built through the package or the tracking models is *cfg*'s.

    Only the joint-load sensors a caller asks for are kept. Import the test modules
    inside the context: they bind the builder on import.
    """
    from myosuite.core import fullbody_v2 as package  # noqa: PLC0415
    from myosuite.envs.myo.tasks.mimic.tracking import models  # noqa: PLC0415

    build, register = package.build_fullbody_v2_spec, models.fullbody_v2_model

    def tested(asked: Any) -> Any:
        if asked is None or not asked.enable_jrf_sensors:
            return cfg
        return dataclasses.replace(
            cfg, enable_jrf_sensors=True, jrf_sensor_groups=asked.jrf_sensor_groups
        )

    package.build_fullbody_v2_spec = lambda asked=None: build(tested(asked))
    models.fullbody_v2_model = lambda body=None: register(tested(body))
    try:
        yield
    finally:
        package.build_fullbody_v2_spec = build
        models.fullbody_v2_model = register


class _Column:
    """Pytest plugin: keeps the cases of the table and records their raw outcomes."""

    def __init__(self, checks: Sequence[Check], present: Mapping[str, bool]) -> None:
        self.checks, self.present = checks, present
        self.rows: dict[str, dict[str, str]] = {}
        self.unmatched: list[Check] = []

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        keep = []
        for item in items:
            file = item.path.stem.removeprefix("test_fullbody_v2_")
            test = getattr(item, "originalname", item.name)
            case = item.callspec.id if hasattr(item, "callspec") else ""
            found = [c for c in self.checks if c.matches(file, test, case)]
            if len(found) > 1:
                raise ValueError(f"{item.nodeid} is in the table twice")
            if found:
                key = f"{file}::{test}" + (f"[{case}]" if case else "")
                item.stash[_KEY] = key
                row = dataclasses.asdict(found[0]) | {"status": "", "message": ""}
                row = {k: row[k] for k in ("region", "grade", "basis", "needs", "gate", "status", "message")}  # fmt: skip
                self.rows[key] = row
                if found[0].needs and not self.present[found[0].needs]:
                    row["status"] = "absent"
                    row["message"] = f"no {found[0].needs}"
                else:
                    keep.append(item)
        items[:] = keep
        cases = [_split(k) for k in self.rows]
        self.unmatched = [
            c for c in self.checks if not any(c.matches(*k) for k in cases)
        ]

    @pytest.hookimpl(hookwrapper=True)
    def pytest_pyfunc_call(self, pyfuncitem: pytest.Function) -> Iterator[None]:
        outcome = yield
        row = self.rows[pyfuncitem.stash[_KEY]]
        if outcome.excinfo is None:
            row["status"] = "pass"
            if row["grade"] == "informational" and pyfuncitem.user_properties:
                row["status"] = "reported"
                row["message"] = ", ".join(f"{k} {v:.2f}" for k, v in pyfuncitem.user_properties)  # fmt: skip
            return
        err = outcome.excinfo[1]
        text = " ".join(str(err).split())
        if not isinstance(err, AssertionError):
            text = f"{type(err).__name__}: {text}"
        row["message"] = text[:300]
        row["status"] = (
            "fail"
            if isinstance(err, AssertionError)
            else "skipped"
            if isinstance(err, pytest.skip.Exception)
            else "error"
        )

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item) -> Iterator[None]:
        report = (yield).get_result()
        if report.when == "setup" and not report.passed:
            row = self.rows[item.stash[_KEY]]
            row["status"] = "skipped" if report.skipped else "error"
            text = report.longrepr
            row["message"] = str(text[2] if isinstance(text, tuple) else text)[-300:]


_KEY = pytest.StashKey[str]()


def _split(key: str) -> tuple[str, str, str]:
    file, _, rest = key.partition("::")
    test, _, case = rest.partition("[")
    return file, test, case.removesuffix("]")


def run_column(cfg: Any) -> dict[str, dict[str, str]]:
    """Outcome of every check on the body of *cfg*, by check id.

    Raises:
        RuntimeError: If a line of the table covers no test, or a check has no outcome.
    """
    from myosuite.core.fullbody_v2 import build_fullbody_v2_spec  # noqa: PLC0415
    from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

    model = em.compile_spec(build_fullbody_v2_spec(cfg))
    checks = load_checks()
    column = _Column(checks, {k: has(model) for k, has in TISSUES.items()})
    tests = REPO / "myosuite" / "tests"
    files = [str(tests / f"test_fullbody_v2_{f}.py") for f in sorted({c.file for c in checks})]  # fmt: skip
    with body_under_test(cfg):
        pytest.main(
            [*files, "-q", "--tb=no", "--no-header", "-rN", "-p", "no:cacheprovider"],
            plugins=[column],
        )
    open_ = [k for k, r in column.rows.items() if not r["status"]]
    if column.unmatched or open_:
        raise RuntimeError(f"no test for {column.unmatched}; no outcome for {open_}")
    return column.rows


def failed(row: Mapping[str, str]) -> bool:
    """Whether a check counts as failed."""
    return row["status"] in ("fail", "error")


def regressions(
    body: Mapping[str, Mapping[str, str]], original: Mapping[str, Mapping[str, str]]
) -> list[str]:
    """Gating checks the original passes and the body fails."""
    return [k for k, r in body.items() if r["grade"] == "gating" and failed(r) and original[k]["status"] == "pass"]  # fmt: skip


def verdicts(
    body: Mapping[str, Mapping[str, str]],
    original: Mapping[str, Mapping[str, str]],
    accepted: Mapping[str, str] | None = None,
) -> list[tuple[str, str, str]]:
    """``(gate, "pass" | "fail" | "not computed", reason)`` per release gate.

    Args:
        body: Rows of the body under test.
        original: Rows of the original body.
        accepted: Accepted errors (``None``: :data:`ACCEPTED`).

    Raises:
        ValueError: If an accepted error is not a failing gating check or belongs to
            :data:`NEVER_ACCEPTED`.
    """
    accepted = ACCEPTED if accepted is None else accepted
    gating = {k: r for k, r in body.items() if r["grade"] == "gating"}
    for key in accepted:
        if key not in gating or not failed(gating[key]):
            raise ValueError(f"accepted error {key!r} is not a failing gating check")
        if gating[key]["gate"] in NEVER_ACCEPTED:
            raise ValueError(f"{key!r} decides {gating[key]['gate']}: not acceptable")

    def judge(gate: str, keys: Sequence[str], what: str) -> tuple[str, str, str]:
        bad = [k for k in keys if failed(body[k]) and k not in accepted]
        skipped = [k for k in keys if body[k]["status"] in ("skipped", "absent")]
        waiting = [k for k in skipped if body[k]["status"] == "skipped" or gate != "A1"]
        state = "fail" if bad else "not computed" if waiting or not keys else "pass"
        why = f"{len(bad)} of {len(keys)} {what} fail"
        return gate, state, why + (f", {len(waiting)} not computed" if waiting else "")

    tagged = {g: [k for k, r in gating.items() if r["gate"] == g] for g in ("A1a", "B1", "B2", "B3")}  # fmt: skip
    count = {
        region: tuple(
            sum(r["grade"] == "gating" and r["region"] == region and failed(r) for r in c.values())
            for c in (body, original)
        )
        for region in REGIONS
    }  # fmt: skip
    worse = [k for k in regressions(body, original) if k not in accepted]
    out = [
        judge("A1", list(gating), "gating checks"),
        judge("A1a", tagged["A1a"], "knee extension ranges"),
        (
            "A2",
            "fail" if any(a > b for a, b in count.values()) else "pass",
            "failing checks, body against original: "
            + ", ".join(f"{k} {a}/{b}" for k, (a, b) in count.items()),
        ),
        (
            "A3",
            "fail" if worse else "pass",
            f"{len(worse)} checks pass on the original only",
        ),
        judge("B1", tagged["B1"], "bending load checks (leans of 30 and 40 deg)"),
        judge("B2", tagged["B2"], "back-muscle effort checks"),
        judge("B3", tagged["B3"], "standing load checks"),
    ]
    out += [
        (g, "not computed", f"no check yet: {what}")
        for g, what in WITHOUT_CHECK.items()
    ]
    return sorted(out)


def overall(gates: Sequence[tuple[str, str, str]]) -> str:
    """``fail`` with a failing gate, else ``not computed`` with an open one, else ``pass``."""
    states = {state for _, state, _ in gates}
    return next(s for s in ("fail", "not computed", "pass") if s in states)


def _cell(
    rows: Mapping[str, Mapping[str, str]], region: str | None, basis: str | None
) -> str:
    n = Counter(
        "fail" if failed(r) else r["status"]
        for r in rows.values()
        if r["grade"] == "gating"
        and region in (None, r["region"])
        and basis in (None, r["basis"])
    )
    skipped = f" / {n['skipped']} skipped" if n["skipped"] else ""
    return f"{n['pass']} / {n['fail']} / {n['absent']}{skipped}"


def _reported(row: Mapping[str, str]) -> str:
    return row["message"] if row["status"] == "reported" else row["status"]


def summary(result: Mapping[str, Any]) -> str:
    """The markdown report of :func:`main`'s result."""
    body, original = result["checks"][result["body"]], result["checks"][ORIGINAL]
    gating = sum(r["grade"] == "gating" for r in body.values())
    lines = [
        f"# Release checks of `{result['body']}`",
        "",
        f"Overall: **{result['overall']}**, commit `{result['commit']}`. {gating} gating checks; cells are pass / fail / absent.",
        "",
        "| Region | Checks | Body | Original |",
        "|---|---|---|---|",
    ]
    for region in (*REGIONS, None):
        for basis, label in ((None, "all"), ("independent", "independent of the body's data")):  # fmt: skip
            lines.append(f"| {region or 'all'} | {label} | {_cell(body, region, basis)} | {_cell(original, region, basis)} |")  # fmt: skip
    lines += ["", "| Gate | Verdict | Reason |", "|---|---|---|"]
    lines += [f"| {g} | {state} | {why} |" for g, state, why in result["gates"]]
    lines += ["", f"Accepted errors: {len(result['accepted'])}."]
    lines += ["", "## Passed by the original, failed by the body (A3)", ""]
    lines += [f"- `{k}`: {body[k]['message']}" for k in result["regressions"]] or ["None."]  # fmt: skip
    lines += ["", "## Failing gating checks", "", "| Check | Basis | Original | Body |", "|---|---|---|---|"]  # fmt: skip
    for k, r in body.items():
        if r["grade"] == "gating" and failed(r):
            text = r["message"].replace("|", "\\|")
            lines.append(f"| `{k}` | {r['basis']} | {original[k]['status']} | {text} |")  # fmt: skip
    lines += ["", "## Informational checks", ""]
    lines += [f"- `{k}`: {_reported(r)} (original {_reported(original[k])})" for k, r in body.items() if r["grade"] != "gating"]  # fmt: skip
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--body", default="myofullbody_v2", help="registered v2 body")
    p.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="FIELD=JSON",
        help="builder options changed on the body, e.g. fix_hip_capsule=true",
    )
    p.add_argument("--out", type=Path, required=True, help="output folder")
    p.add_argument("--column", type=Path, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run both bodies and write the report; 0 when every gate passes, else 1."""
    args = parse_args(argv)
    if args.column:
        rows = run_column(body_config(args.body, args.set))
        args.column.write_text(json.dumps(rows))
        return 0
    sys.path.insert(0, str(REPO / "scripts"))
    from verify_fullbody_biomech import git_sha  # noqa: PLC0415

    args.out.mkdir(parents=True, exist_ok=True)
    label = " ".join([args.body, *args.set])
    jobs = {}
    for name, body, options in (
        (label, args.body, args.set),
        (ORIGINAL, ORIGINAL, []),
    ):
        path = args.out / f"column_{len(jobs)}.json"
        path.unlink(missing_ok=True)
        cmd = [sys.executable, __file__, "--body", body, "--out", str(args.out)]
        cmd += ["--column", str(path), *(["--set", *options] if options else [])]
        with path.with_suffix(".log").open("w") as log:
            jobs[name] = (path, subprocess.Popen(cmd, stdout=log, stderr=log))  # noqa: S603
        if label == ORIGINAL:
            break
    checks = {}
    for name, (path, job) in jobs.items():
        if job.wait():
            raise SystemExit(f"{name} failed, see {path.with_suffix('.log')}")
        checks[name] = json.loads(path.read_text())
        path.unlink()
    gates = verdicts(checks[label], checks[ORIGINAL])
    result = {
        "body": label,
        "commit": git_sha(REPO),
        "overall": overall(gates),
        "gates": gates,
        "accepted": ACCEPTED,
        "regressions": regressions(checks[label], checks[ORIGINAL]),
        "checks": checks,
    }
    (args.out / "release_checks.json").write_text(json.dumps(result, indent=1))
    text = summary(result)
    (args.out / "release_checks.md").write_text(text)
    print(text)
    return int(result["overall"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
