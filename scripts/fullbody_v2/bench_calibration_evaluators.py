#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Tensor vs MuJoCo Warp calibration evaluators on the ref_male strength-preset fits.

Agreement (Warp float32 and CPU ``mj_forward`` against the float64 tensor path),
candidate evaluations per second, and full refits of ``ref_male_elastic`` with each
evaluator compared with the shipped preset. Writes JSON to ``--out-dir``; does not
touch the shipped variants file. Needs CUDA.

Example::

    python scripts/fullbody_v2/bench_calibration_evaluators.py \
        --out-dir /n/SCRATCH/.../myofullbody_v2/g8_cmaes_elastic_warp
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from myosuite.biomechanics import cmaes_calibration as cc
from myosuite.biomechanics import cmaes_calibration_refs as refs
from myosuite.biomechanics.cmaes_calibration_warp import WarpTorqueEvaluator
from myosuite.biomechanics.parity_contracts import jsonable

HERE = Path(__file__).resolve().parent
EPS = 5e-5
"""Float32 force error per muscle as a fraction of its peak force (see
``test_cmaes_calibration_warp.FLOAT32_FORCE_EPS``)."""


def load_script(name: str, path: Path) -> Any:
    """Import a script by path."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def preset_setup(ms: Any, elastic: bool) -> tuple[Any, cc.ProtocolGeometry, Any]:
    """Model, fit geometry and regional parameterisation of a ref_male preset."""
    person = ms.PERSONS["ref_male"]
    model = ms.compile_cfg(ms.base_config(person, elastic))
    fit = [i.target for i in ms.items_for(person) if i.role == "fit"]
    protocol, _ = refs.normative_protocol(model, fit)
    geom = cc.probe_protocol(model, protocol)
    return (
        model,
        geom,
        cc.regional_parameterisation(list(geom.names), ms.sv.strength_group),
    )


def bound_thetas(p: cc.Parameterisation, n_random: int, seed: int) -> np.ndarray:
    """θ = 0, the lower and upper bounds, two alternating bound patterns, uniform draws."""
    alt = np.arange(p.size) % 2 == 0
    rng = np.random.default_rng(seed)
    return np.vstack(
        [
            np.zeros(p.size),
            p.lower,
            p.upper,
            np.where(alt, p.lower, p.upper),
            np.where(alt, p.upper, p.lower),
            rng.uniform(p.lower, p.upper, (n_random, p.size)),
        ]
    )


def tensor_torque(
    g: cc.ProtocolGeometry, p: cc.Parameterisation, th: np.ndarray
) -> np.ndarray:
    """Float64 CPU tensor-path torques ``(B, S)``."""
    with torch.no_grad():
        return cc.TorqueEvaluator(g, p).torque(torch.as_tensor(th)).numpy()


def agreement(
    model: Any,
    g: cc.ProtocolGeometry,
    p: cc.Parameterisation,
    n_random: int,
    n_cpu: int,
) -> dict[str, Any]:
    """Warp and CPU mj_forward against the tensor path over bound and random θ."""
    th = bound_thetas(p, n_random, seed=0)
    kf, kl = p.multipliers(th)
    t_w = WarpTorqueEvaluator(model, g, nworld=8192).torque_from_multipliers(kf, kl)
    t_t = tensor_torque(g, p, th)
    err = np.abs(t_w - t_t)
    peak = np.where(g.elastic, g.gainprm[:, 0], g.gainprm[:, 2])
    passes = 2.0 if g.active_only else 1.0
    bound = passes * EPS * (np.abs(g.arm)[None] * (kf * peak)[:, None]).sum(-1)
    scale = np.abs(t_t).max(axis=1, keepdims=True)
    big = np.abs(t_t) > 1.0
    out: dict[str, Any] = {
        "n_candidates": int(th.shape[0]),
        "n_samples": g.n_samples,
        "n_muscles": g.n_muscles,
        "n_elastic": int(g.elastic.sum()),
        "k_force_range": [float(kf.min()), float(kf.max())],
        "k_length_range": [float(kl.min()), float(kl.max())],
        "warp_vs_tensor": {
            "max_abs_nm": float(err.max()),
            "median_abs_nm": float(np.median(err)),
            "max_rel_to_candidate_peak": float((err / scale).max()),
            "max_rel_per_sample_above_1nm": float((err[big] / np.abs(t_t[big])).max()),
            "max_err_over_float32_bound": float((err / bound).max()),
            "per_candidate_max_abs_nm": err.max(axis=1).tolist(),
            "worst_sample": g.curves[int(np.unravel_index(err.argmax(), err.shape)[1])],
        },
    }
    cpu = []
    for b in range(min(n_cpu, th.shape[0])):
        m = cc.apply_multipliers(model, g.names, kf[b], kl[b])
        t_c = cc.torque_mj_forward(m, g)
        cpu.append(
            {
                "candidate": b,
                "cpu_vs_tensor_max_abs_nm": float(np.abs(t_c - t_t[b]).max()),
                "cpu_vs_warp_max_abs_nm": float(np.abs(t_c - t_w[b]).max()),
                "peak_abs_nm": float(np.abs(t_t[b]).max()),
            }
        )
    out["cpu_mj_forward"] = cpu
    return out


def speed(
    model: Any, g: cc.ProtocolGeometry, p: cc.Parameterisation, B: int, repeats: int
) -> dict[str, Any]:
    """Candidate evaluations per second at ``B`` candidates per call."""
    th = np.random.default_rng(1).uniform(p.lower, p.upper, (B, p.size))
    kf, kl = p.multipliers(th)
    out: dict[str, Any] = {"candidates_per_call": B, "n_samples": g.n_samples}
    wev = WarpTorqueEvaluator(model, g, nworld=B * g.n_samples)
    wev.torque_from_multipliers(kf, kl)
    runs = []
    for _ in range(repeats):
        n, kern, t0 = 0, 0.0, time.perf_counter()
        while time.perf_counter() - t0 < 3.0:
            wev.torque_from_multipliers(kf, kl)
            kern += wev.last_kernel_s
            n += 1
        dt = time.perf_counter() - t0
        runs.append({"evals_per_s": n * B / dt, "kernel_share": kern / dt})
    out["warp_float32"] = runs
    for dtype in (torch.float64, torch.float32):
        ev = cc.TorqueEvaluator(g, p, device="cuda", dtype=dtype)
        x = torch.as_tensor(th, dtype=dtype, device="cuda")
        ev.objective(x, 0.05)
        torch.cuda.synchronize()
        runs = []
        for _ in range(repeats):
            n, t0 = 0, time.perf_counter()
            while time.perf_counter() - t0 < 3.0:
                ev.objective(x, 0.05)
                n += 1
            torch.cuda.synchronize()
            runs.append({"evals_per_s": n * B / (time.perf_counter() - t0)})
        out[f"tensor_cuda_{str(dtype).split('.')[-1]}"] = runs
    return out


def refit_summary(record: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """What a refit is compared on."""
    return {
        "group_multipliers": record["group_multipliers"],
        "region_scales": record["region_scales"],
        "floored_groups": record["floored_groups"],
        "pinned_parameters": record["pinned_parameters"],
        "objective": record["fit"]["objective"],
        "objective_initial": record["fit"]["objective_initial"],
        "evals": record["fit"]["evals"],
        "per_action_after": record["fit"]["per_action_after"],
        "cmaes_wall_s": report["calibration"]["wall_time_s"],
        "variant_wall_s": report["wall_s"],
    }


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Differences of refit *a* from *b* (log multipliers, objective, per-action error)."""
    lg = {
        k: math.log(a["group_multipliers"][k] / b["group_multipliers"][k])
        for k in b["group_multipliers"]
    }
    lr = {
        k: math.log(a["region_scales"][k] / b["region_scales"][k])
        for k in b["region_scales"]
    }
    med = {
        k: a["per_action_after"][k]["median_rel_err"] - v["median_rel_err"]
        for k, v in b["per_action_after"].items()
    }
    worst_group = max(lg, key=lambda k: abs(lg[k]))
    return {
        "max_abs_log_group_multiplier": abs(lg[worst_group]),
        "worst_group": worst_group,
        "max_abs_log_region_scale": max(abs(v) for v in lr.values()),
        "objective_diff": a["objective"] - b["objective"],
        "max_abs_median_rel_err_diff": max(abs(v) for v in med.values()),
        "log_group_multipliers": lg,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the agreement, speed and refit measurements."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--n-random", type=int, default=32)
    ap.add_argument("--n-cpu", type=int, default=6)
    ap.add_argument("--max-evals", type=int, default=60_000)
    ap.add_argument("--popsize", type=int, default=64)
    ap.add_argument(
        "--skip", nargs="*", default=[], choices=("agree", "speed", "refit")
    )
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ms = load_script("make_strength_variants", HERE / "make_strength_variants.py")
    out: dict[str, Any] = {"argv": sys.argv}

    def dump() -> None:
        (args.out_dir / "summary.json").write_text(json.dumps(jsonable(out), indent=1))

    if "agree" not in args.skip or "speed" not in args.skip:
        for tendon in ("elastic", "rigid"):
            model, g, p = preset_setup(ms, tendon == "elastic")
            if "agree" not in args.skip:
                t0 = time.perf_counter()
                out[f"agreement_{tendon}_force"] = agreement(
                    model, g, p, args.n_random, args.n_cpu
                )
                gl = cc.group_parameterisation(list(g.names))
                out[f"agreement_{tendon}_force_length"] = agreement(
                    model, g, gl, args.n_random, args.n_cpu
                )
                print(tendon, "agreement", time.perf_counter() - t0, "s", flush=True)
                print(json.dumps(jsonable(out[f"agreement_{tendon}_force"]))[:1500])
                dump()
            if "speed" not in args.skip:
                out[f"speed_{tendon}"] = speed(model, g, p, args.popsize, args.repeats)
                print(tendon, "speed", json.dumps(out[f"speed_{tendon}"]), flush=True)
                dump()
    if "refit" not in args.skip:
        shipped = ms.sv.load_strength_variants()["variants"]["ref_male_elastic"]
        ship = {
            "group_multipliers": shipped["group_multipliers"],
            "region_scales": shipped["region_scales"],
            "objective": shipped["fit"]["objective"],
            "per_action_after": shipped["fit"]["per_action_after"],
        }
        person = ms.PERSONS["ref_male"]
        runs: dict[str, list[dict[str, Any]]] = {"tensor": [], "warp": []}
        plan = [(e, 0) for _ in range(args.repeats) for e in ("tensor", "warp")]
        plan += [("warp", s) for s in args.seeds] + [("tensor", s) for s in args.seeds]
        for evaluator, seed in plan:
            record, report = ms.fit_variant(
                "ref_male_elastic",
                person,
                True,
                device="cuda",
                max_evals=args.max_evals,
                popsize=args.popsize,
                seed=seed,
                evaluator=evaluator,
            )
            k = len([r for r in runs[evaluator] if r["seed"] == seed])
            (
                args.out_dir / f"ref_male_elastic_{evaluator}_seed{seed}_run{k}.json"
            ).write_text(json.dumps(jsonable(report), indent=1))
            s = {"seed": seed, **refit_summary(record, report)}
            s["vs_shipped"] = compare(s, ship)
            runs[evaluator].append(s)
            print(
                evaluator,
                seed,
                f"cmaes {s['cmaes_wall_s']:.1f} s, objective {s['objective']:.4f}",
                json.dumps(
                    jsonable(
                        {
                            k: v
                            for k, v in s["vs_shipped"].items()
                            if k != "log_group_multipliers"
                        }
                    )
                ),
                flush=True,
            )
            out["refits"] = runs
            dump()
        spread = {}
        for evaluator, rs in runs.items():
            same = [r for r in rs if r["seed"] == 0]
            spread[evaluator] = {
                "seed0_repeats_max_abs_log_group_vs_first": max(
                    compare(r, same[0])["max_abs_log_group_multiplier"] for r in same
                ),
                "seed0_cmaes_wall_s": [r["cmaes_wall_s"] for r in same],
                "seeds_max_abs_log_group_vs_seed0": {
                    r["seed"]: compare(r, same[0])["max_abs_log_group_multiplier"]
                    for r in rs
                    if r["seed"] != 0
                },
            }
        w0 = next(r for r in runs["warp"] if r["seed"] == 0)
        t0_ = next(r for r in runs["tensor"] if r["seed"] == 0)
        spread["warp_seed0_vs_tensor_seed0"] = compare(w0, t0_)
        out["refit_spread"] = spread
        dump()
    print("wrote", args.out_dir / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
