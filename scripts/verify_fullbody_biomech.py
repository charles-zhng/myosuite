#!/usr/bin/env python
"""Model-only validation scorecard of a full-body muscle model.

Examples::

    # CPU checks of myo_sim's myofullbody
    python scripts/verify_fullbody_biomech.py --model native \
        --checks static,functional,energy,integrators,wraps,opensim --out native_cpu.json
    # GPU checks (CPU vs MuJoCo Warp parity, throughput curve)
    python scripts/verify_fullbody_biomech.py --model v1 --checks warp --device cuda --out v1_gpu.json
    # Combine the two scorecards of one model
    python scripts/verify_fullbody_biomech.py --merge native_cpu.json native_gpu.json --out native.json

``--model`` takes ``native``, ``v1``, ``v2`` or ``package.module:callable`` returning an
``MjSpec``. Results are measurements (``measured``) unless ``--gate`` is given.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import mujoco

from myosuite.biomechanics import fullbody_parity as fp
from myosuite.biomechanics.parity_contracts import CheckResult, ParityScorecard
from myosuite.core.fullbody_v2.reference_data import biomech_refs_root

DEFAULT_OPENSIM_ROOT = biomech_refs_root() / "opensim_models" / "derived"
PACKAGES = (
    "mujoco",
    "mujoco-warp",
    "warp-lang",
    "torch",
    "numpy",
    "myo-sim",
    "musclemimic_models",
    "mjlab",
    "myosuite",
)


def git_sha(path: Path) -> str:
    """Commit of the repository holding *path*, ``-dirty`` with uncommitted changes."""

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    sha = run("rev-parse", "HEAD") or "unknown"
    return sha + (
        "-dirty" if run("status", "--porcelain", "--untracked-files=no") else ""
    )


def package_versions() -> dict[str, str]:
    """Installed versions of the stack, with the myo_sim and mjlab commits when available."""
    out = {}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    for mod in ("myo_sim", "mjlab"):
        try:
            module = __import__(mod)
        except ImportError:
            continue
        sha = git_sha(Path(module.__file__).resolve().parent)
        if sha != "unknown":
            out[f"{mod}_git"] = sha
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--model",
        default="native",
        help="native | v1 | v2 | package.module:callable returning an MjSpec",
    )
    p.add_argument(
        "--checks",
        default="static,functional,energy,integrators,wraps,opensim",
        help=f"comma list of {','.join(fp.CHECK_GROUPS)} or 'all'",
    )
    p.add_argument("--out", type=Path, required=True, help="scorecard JSON path")
    p.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="device of the warp checks (cpu: warp checks not run)",
    )
    p.add_argument(
        "--gate",
        action="store_true",
        help="mark checks pass/fail against the targets instead of 'measured'",
    )
    p.add_argument(
        "--opensim-root",
        type=Path,
        default=DEFAULT_OPENSIM_ROOT,
        help="directory holding one folder of OpenSim reference tables per model id",
    )
    p.add_argument(
        "--opensim-refs",
        default=",".join(fp.DEFAULT_OPENSIM_REFS),
        help="comma list of reference model ids under --opensim-root",
    )
    p.add_argument(
        "--solver-iters",
        default="4:8:1,100:50:0",
        help="integrator benchmark budgets iterations:ls_iterations:euler_no_eulerdamp, e.g. 4:8:1,100:50:0",
    )
    p.add_argument(
        "--solver",
        choices=("auto", *SOLVERS),
        default="auto",
        help="solver of the warp checks: auto (native/v1: their Mimic training "
        "solver; others: the model's own), own, native (Euler 100/50) or mimic (Euler 4/8)",
    )
    p.add_argument(
        "--num-envs",
        default="1,4,16,64,256,1024,2048,4096",
        help="warp throughput world counts",
    )
    p.add_argument(
        "--merge",
        nargs="+",
        type=Path,
        help="merge these scorecards of one model into --out instead of running checks",
    )
    return p.parse_args(argv)


SOLVERS = {"native": fp.NATIVE_SOLVER, "mimic": fp.MIMIC_SOLVER, "own": None}


def warp_solver(args: argparse.Namespace) -> dict | None:
    """Solver of the warp checks: ``--solver``, or for ``auto`` the Mimic training one.

    ``auto`` keeps a ``v2`` or ``package.module:callable`` model's own options.
    """
    if args.solver == "auto":
        return fp.training_solver(args.model)
    return SOLVERS[args.solver]


def warp_checks(args: argparse.Namespace, spec: mujoco.MjSpec) -> list[CheckResult]:
    """CPU vs Warp parity and the throughput curve (model as given and without fingers)."""
    names = fp.CHECK_GROUPS["warp"]
    if args.device != "cuda":
        return [fp.not_run(n, "needs --device cuda") for n in names]
    results = []
    solver = warp_solver(args)
    model = spec.compile()
    if solver is not None:
        model = fp.apply_solver(model, solver)
    try:
        print("[check] warp.parity ...", flush=True)
        results.append(fp.warp_parity(model, device="cuda:0", gate=args.gate))
    except Exception as err:  # noqa: BLE001 - recorded in the scorecard
        results.append(
            CheckResult(
                name="warp.parity",
                status="error",
                reason=f"{type(err).__name__}: {err}",
            )
        )
    try:
        print("[check] warp.throughput ...", flush=True)
        variants = {"as_given": model}
        if args.model in ("native", "v1"):
            nofinger, _ = fp.load_named_spec(args.model, disable_fingers=True)
            variants["no_fingers"] = nofinger.compile()
            if solver is not None:
                fp.apply_solver(variants["no_fingers"], solver)
        envs = tuple(int(x) for x in args.num_envs.split(","))
        results.append(fp.warp_throughput(variants, num_envs=envs, device="cuda:0"))
    except Exception as err:  # noqa: BLE001 - recorded in the scorecard
        results.append(
            CheckResult(
                name="warp.throughput",
                status="error",
                reason=f"{type(err).__name__}: {err}",
            )
        )
    for r in results:
        print(f"[check] {r.name}: {r.status} ({r.runtime_s:.1f}s)", flush=True)
    return results


def print_table(card: ParityScorecard) -> None:
    """Short summary: one line per check with its key metrics."""
    print(
        f"\n{card.model_id}  digest {card.model_digest[:12]}  git {card.git_sha[:12]}"
    )
    print(f"{'check':26s} {'status':9s} metrics")
    for c in card.checks:
        if c.status in ("not_run", "error"):
            print(f"{c.name:26s} {c.status:9s} {c.reason}")
            continue
        keys = [t.metric for t in c.thresholds][:6] or list(c.metrics)[:6]
        shown = ", ".join(f"{k}={_fmt(c.metrics.get(k))}" for k in keys)
        print(f"{c.name:26s} {c.status:9s} {shown}")


def _fmt(v: object) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def main(argv: list[str] | None = None) -> int:
    """Run the selected checks and write the scorecard."""
    args = parse_args(argv)
    if args.merge:
        cards = [ParityScorecard.load(p) for p in args.merge]
        card = cards[0]
        for other in cards[1:]:
            card = card.merged(other)
        card.save(args.out)
        print_table(card)
        print(f"[scorecard] {args.out}")
        return 0
    groups = (
        list(fp.CHECK_GROUPS)
        if args.checks == "all"
        else [g.strip() for g in args.checks.split(",") if g.strip()]
    )
    unknown = set(groups) - set(fp.CHECK_GROUPS)
    if unknown:
        raise SystemExit(
            f"unknown checks {sorted(unknown)}; choose from {list(fp.CHECK_GROUPS)}"
        )
    spec, model_id = fp.load_named_spec(args.model)
    model = spec.compile()
    print(f"[model] {model_id}: {fp.model_summary(model)}", flush=True)
    iters = tuple(
        (int(a), int(b), bool(int(c)))
        for a, b, c in (x.split(":") for x in args.solver_iters.split(","))
    )
    cpu_groups = [g for g in groups if g != "warp"]
    results = fp.run_cpu_checks(
        spec,
        cpu_groups,
        reference_sets=fp.opensim_reference_sets(
            args.opensim_root,
            [m.strip() for m in args.opensim_refs.split(",") if m.strip()],
        ),
        gate=args.gate,
        integrator_kwargs={"solver_iterations": iters},
        log=lambda s: print(s, flush=True),
    )
    if "warp" in groups:
        results += warp_checks(args, spec)
    repo = Path(fp.__file__).resolve().parents[2]
    card = ParityScorecard(
        model_id=model_id,
        model_source=args.model,
        model_digest=fp.model_digest(model),
        model_summary=fp.model_summary(model),
        git_sha=git_sha(repo),
        package_versions=package_versions(),
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        host=f"{socket.gethostname()} job={os.environ.get('SLURM_JOB_ID', '-')}",
        device=args.device,
        gated=args.gate,
        checks=tuple(results),
    )
    card.save(args.out)
    print_table(card)
    print(f"[scorecard] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
