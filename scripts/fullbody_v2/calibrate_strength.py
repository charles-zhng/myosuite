#!/usr/bin/env python3
# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Calibrate myofullbody_v2 muscle strength to dynamometer torque curves with CMA-ES.

Targets: a protocol JSON file (``Protocol.from_json``), the Rajagopal 2016 OpenSim
isometric tables (``--target opensim``), the Grand Challenge subject DM's Biodex
isometric knee trials (``--target biodex``) or Anderson et al. (2007) normative
surfaces (``--target anderson``). ``--synthetic`` replaces the targets by those of
the model with known random group multipliers (built through the builder's
``strength_factors``/``optimal_length_factors`` and evaluated with ``mj_forward``)
and reports recovered against true multipliers. ``--benchmark`` times the evaluator.

Example::

    python scripts/fullbody_v2/calibrate_strength.py --target opensim --device cuda \
        --out /n/SCRATCH/.../calibration/opensim_fmg.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from myosuite.biomechanics import cmaes_calibration as cc
from myosuite.biomechanics import cmaes_calibration_refs as refs
from myosuite.biomechanics.cmaes import CMAESConfig
from myosuite.biomechanics.parity_contracts import jsonable
from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.physics import elastic_muscle as em

KNEE_GROUPS = {
    **dict.fromkeys(("vasint", "vaslat", "vasmed", "recfem"), "Knee-Extensor"),
    **dict.fromkeys(
        ("bflh", "bfsh", "semimem", "semiten", "gaslat", "gasmed", "grac", "sart"),
        "Knee-Flexor",
    ),
}
"""Knee extensors and flexors (every muscle with a knee flexion moment arm in Rajagopal)."""


def build_config(args: argparse.Namespace) -> FullbodyV2SpecConfig:
    """The builder config of the model to calibrate."""
    cfg = FullbodyV2SpecConfig(enable_elastic_muscles=args.elastic)
    if args.height_scale != 1.0:
        from myosuite.core.body_scaling import inherited_scales  # noqa: PLC0415

        base = build_fullbody_v2_spec(cfg)
        root = next(b.name for b in base.worldbody.bodies if b.joints)
        cfg = dataclasses.replace(
            cfg, scales=inherited_scales(base, {root: args.height_scale})
        )
    return cfg


def compile_model(cfg: FullbodyV2SpecConfig) -> mujoco.MjModel:
    """Compile *cfg* (callbacks suspended, as elastic muscles require)."""
    return em.compile_spec(build_fullbody_v2_spec(cfg))


def load_protocol(args: argparse.Namespace) -> cc.Protocol:
    """The target protocol of the command line."""
    if args.protocol:
        return cc.Protocol.from_json(args.protocol)
    if args.target == "opensim":
        coords = (
            refs.LEG_COORDINATES
            if args.sides == "both"
            else tuple(c for c in refs.LEG_COORDINATES if c.endswith(f"_{args.sides}"))
        )
        return refs.opensim_isometric_protocol(
            coordinates=coords, tendon_model=args.tendon_model, stride=args.stride
        )
    if args.target == "biodex":
        return refs.biodex_isometric_protocol()
    if args.target == "anderson":
        return refs.anderson2007_protocol(age_group=args.age_group, sex=args.sex)
    raise SystemExit("give --protocol or --target")


def parameterisation(args: argparse.Namespace, names: list[str]) -> cc.Parameterisation:
    """The parameterisation of the command line."""
    grouping: Any = args.grouping
    if grouping == "knee":
        grouping = KNEE_GROUPS
    calibrate = args.calibrate
    if calibrate is None and args.grouping == "knee":
        calibrate = sorted(n for n in names if cc.base_name(n) in KNEE_GROUPS)
    return cc.group_parameterisation(
        names,
        calibrate=calibrate,
        grouping=grouping,
        bilateral=not args.per_side,
        fit_length=not args.no_length,
        force_bounds=(args.force_min, args.force_max),
        length_bounds=(args.length_min, args.length_max),
        force_prior=args.force_prior,
        length_prior=args.length_prior,
    )


def synthetic_targets(
    args: argparse.Namespace,
    cfg: FullbodyV2SpecConfig,
    model: mujoco.MjModel,
    protocol: cc.Protocol,
    param: cc.Parameterisation,
) -> tuple[cc.Protocol, dict[str, Any]]:
    """Targets of the model with known random multipliers, through the builder."""
    rng = np.random.default_rng(args.synthetic)
    theta = np.zeros(param.size)
    for i, n in enumerate(param.names):
        span = math.log(1.4) if n.startswith("F:") else math.log(1.2)
        theta[i] = rng.uniform(-span, span)
    geom = cc.probe_protocol(model, protocol)
    kf, kl = param.multipliers(theta)
    fk, lk = cc.full_factors(model, geom.names, kf, kl)
    true_cfg = dataclasses.replace(
        cfg,
        strength_factors=tuple(fk.tolist()),
        optimal_length_factors=tuple(lk.tolist()),
    )
    perturbed = compile_model(true_cfg)
    pgeom = cc.probe_protocol(perturbed, protocol)
    torque = cc.torque_mj_forward(perturbed, pgeom)
    return protocol.with_torques(torque.tolist()), {
        "seed": args.synthetic,
        "true_multipliers": dict(zip(param.names, np.exp(theta).tolist(), strict=True)),
        "target_source": "mj_forward on the builder model with strength_factors and optimal_length_factors",
    }


def benchmark(
    model: mujoco.MjModel,
    geom: cc.ProtocolGeometry,
    param: cc.Parameterisation,
    devices: list[str],
) -> dict[str, Any]:
    """Candidate evaluations per second of the tensor and MuJoCo Warp evaluators."""
    out: dict[str, Any] = {"n_samples": geom.n_samples, "n_muscles": geom.n_muscles}
    if "cuda" in devices and not geom.elastic.any():
        from myosuite.biomechanics.cmaes_calibration_warp import (  # noqa: PLC0415
            WarpTorqueEvaluator,
        )

        B = max(1, 16384 // geom.n_samples)
        wev = WarpTorqueEvaluator(model, geom, nworld=B * geom.n_samples)
        ones = np.ones((B, geom.n_muscles))
        wev.torque_from_multipliers(ones, ones)
        t0 = time.perf_counter()
        wev.torque_from_multipliers(ones, ones)
        total = time.perf_counter() - t0
        out["warp"] = {
            "nworld": B * geom.n_samples,
            "candidates": B,
            "s_per_batch_total": total,
            "s_per_batch_kernels": wev.last_kernel_s,
            "candidates_per_s_kernels": B / wev.last_kernel_s,
            "candidates_per_s_total": B / total,
            "sample_evals_per_s_kernels": B * geom.n_samples / wev.last_kernel_s,
        }
    for dev in devices:
        for dtype in (torch.float32, torch.float64):
            ev = cc.TorqueEvaluator(geom, param, device=dev, dtype=dtype)
            for B in (1, 16, 64, 256, 1024):
                th = torch.zeros(B, param.size, dtype=dtype, device=dev)
                ev.objective(th, 0.05)
                if dev.startswith("cuda"):
                    torch.cuda.synchronize()
                reps = 0
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 1.0:
                    ev.objective(th, 0.05)
                    reps += 1
                if dev.startswith("cuda"):
                    torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / reps
                out[f"{dev}:{str(dtype).split('.')[-1]}:B{B}"] = {
                    "s_per_batch": dt,
                    "candidates_per_s": B / dt,
                    "sample_evals_per_s": B * geom.n_samples / dt,
                }
    return out


def main(argv: list[str] | None = None) -> int:
    """Run the calibration and write the result JSON."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--protocol", type=Path, help="protocol JSON file")
    ap.add_argument("--target", choices=("opensim", "biodex", "anderson"))
    ap.add_argument("--tendon-model", default="rigid", choices=("rigid", "model"))
    ap.add_argument("--sides", default="both", choices=("both", "r", "l"))
    ap.add_argument("--stride", type=int, default=1, help="OpenSim angle stride")
    ap.add_argument("--age-group", default="18-25")
    ap.add_argument("--sex", default="M")
    ap.add_argument("--elastic", action="store_true", help="elastic leg muscles")
    ap.add_argument("--height-scale", type=float, default=1.0)
    ap.add_argument("--grouping", default="fmg", choices=("fmg", "muscle", "knee"))
    ap.add_argument("--calibrate", default=None, help="regex of calibrated muscles")
    ap.add_argument("--per-side", action="store_true")
    ap.add_argument("--no-length", action="store_true", help="fit k_F only")
    ap.add_argument("--force-min", type=float, default=0.25)
    ap.add_argument("--force-max", type=float, default=4.0)
    ap.add_argument("--length-min", type=float, default=0.5)
    ap.add_argument("--length-max", type=float, default=2.0)
    ap.add_argument("--force-prior", type=float, default=0.5)
    ap.add_argument("--length-prior", type=float, default=0.25)
    ap.add_argument("--torque-noise", type=float, default=0.05)
    ap.add_argument("--popsize", type=int, default=None)
    ap.add_argument("--sigma0", type=float, default=0.2)
    ap.add_argument("--max-evals", type=int, default=50_000)
    ap.add_argument("--restarts", type=int, default=0)
    ap.add_argument("--separable", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float64", choices=("float32", "float64"))
    ap.add_argument(
        "--synthetic", type=int, default=None, help="seed of known multipliers"
    )
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    cfg = build_config(args)
    model = compile_model(cfg)
    protocol = load_protocol(args)
    geom = cc.probe_protocol(model, protocol)
    param = parameterisation(args, list(geom.names))
    extra: dict[str, Any] = {}
    if args.synthetic is not None:
        protocol, extra["synthetic"] = synthetic_targets(
            args, cfg, model, protocol, param
        )
        geom = cc.probe_protocol(model, protocol)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    config = cc.CalibrationConfig(
        cmaes=CMAESConfig(
            popsize=args.popsize,
            sigma0=args.sigma0,
            max_evals=args.max_evals,
            restarts=args.restarts,
            separable=args.separable,
            seed=args.seed,
            tol_fun=1e-9,
        ),
        torque_noise=args.torque_noise,
        device=args.device,
        dtype=dtype,
    )
    setup_s = time.perf_counter() - t0
    result = cc.calibrate(model, protocol, param, config, geometry=geom)
    out = result.to_dict()
    fk, lk = result.factors(model)
    out["model"] = {
        "builder_config": {
            k: v
            for k, v in dataclasses.asdict(cfg).items()
            if k not in ("scales", "strength_factors", "optimal_length_factors")
        },
        "height_scale": args.height_scale,
        "actuators": [model.actuator(i).name for i in range(model.nu)],
        "strength_factors": fk.tolist(),
        "optimal_length_factors": lk.tolist(),
    }
    out["protocol"] = protocol.to_dict()
    out["setup_s"] = setup_s
    out["argv"] = sys.argv
    try:
        out["git"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        out["git"] = None
    out.update(extra)
    if args.synthetic is not None:
        rec = out["parameters"]
        true = extra["synthetic"]["true_multipliers"]
        ident = result.identifiability.get("parameters", {})
        out["recovery"] = {
            n: {
                "true": true[n],
                "recovered": rec[n],
                "log_error": math.log(rec[n] / true[n]),
                "posterior_sd_log": ident.get(n, {}).get("posterior_sd_log"),
                "shrinkage": ident.get(n, {}).get("shrinkage"),
            }
            for n in param.names
        }
    if args.benchmark:
        devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        out["benchmark"] = benchmark(model, geom, param, devs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(jsonable(out), indent=1))
    j = out["joints"]
    print(
        f"wrote {args.out}: {result.evals} evals in {result.wall_time_s:.1f} s, objective {result.objective_initial:.4g} -> {result.objective:.4g}"
    )
    for k in j["after"]:
        print(
            f"  {k:22s} median rel err {j['before'][k]['median_rel_err']:.3f} -> {j['after'][k]['median_rel_err']:.3f}  max {j['before'][k]['max_rel_err']:.3f} -> {j['after'][k]['max_rel_err']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
