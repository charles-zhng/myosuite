#!/usr/bin/env python
"""Raw MuJoCo Warp throughput of ``myofullbody_v2`` per optional body part.

For each variant (default, default without the anatomy fixes, rigid foot, + neck, + flexible spine, + joint-load
sensors, + fingers without / with the P2.9 hand pass, + elastic leg muscles,
everything) and world count, one CUDA graph of ``mujoco_warp.step`` is launched
``--steps`` times after ``--warmup`` untimed launches (the body falls from its
default pose onto the floor under ``ctrl ~ U(0, 1)``). Buffers are the config's
``nconmax`` / ``njmax``; elastic muscles run through
:mod:`~myosuite.envs.myo.backends.mjlab.elastic_muscle_warp`'s callbacks.

``run`` measures one variant in this process and appends one JSON line per
point to ``<out>/points.jsonl``; ``all`` runs every (variant, world count)
``--repeats`` times, each in a fresh subprocess, so repeats are independent and
the memory figures belong to one point (compiled models are cached as
``<out>/models/<variant>.mjb``); ``table`` prints mean and spread (min-max).

Examples::

    python scripts/fullbody_v2/body_part_throughput.py all --out $OUT --repeats 3
    python scripts/fullbody_v2/body_part_throughput.py table --out $OUT
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec

FINGERS = {"enable_fingers": True}
FLEXIBLE_SPINE = {
    "enable_flexible_spine": True,
    "fix_lumbar_range": False,
    "enable_thoracic_spine": False,
    "fix_thoracic_erector_paths": False,
    "fix_trunk_mass": False,
    "fix_trunk_com": False,
    "enable_thoracic_extensors": False,
}
"""The flexible lumbar spine replaces the default's coupled lumbar and thoracic spine."""
ANATOMY_FIXES_OFF = {
    **{
        f: False
        for f in (
            "enable_knee_capsule", "enable_hip_capsule", "enable_deep_hip_rotators",
            "fix_forefoot_contacts", "enable_foot_intrinsics", "fix_gastrocnemius_condyles",
            "fix_lumbar_range", "enable_thoracic_spine", "enable_leg_inertia",
            "enable_arm_inertia", "fix_wrist_range", "fix_wrist_wraps",
            "fix_trunk_muscle_paths", "fix_thoracic_erector_paths", "fix_clavicle_length",
            "fix_trunk_mass", "fix_spine_passive", "enable_thoracic_extensors", "fix_toe_axis",
            "fix_shoulder_fibre_lengths", "enable_midfoot", "enable_heel_pad",
            "fix_hip_extensor_passive", "fix_trunk_com",
        )
    },
    "strength_calibration": "ref_male_calf_elastic",
}  # fmt: skip
"""The default before 2026-12-14: none of the anatomy fixes, the calf calibration."""
ALL_PARTS = {
    "enable_neck": True,
    **FLEXIBLE_SPINE,
    "enable_jrf_sensors": True,
    "jrf_sensor_groups": ("joint_loads",),
    "enable_fingers": True,
    "enable_elastic_muscles": True,
}
VARIANTS: dict[str, dict[str, Any]] = {
    "default": {},
    "no_anatomy_fixes": ANATOMY_FIXES_OFF,
    "rigid_foot": {"enable_midfoot": False},
    "neck": {"enable_neck": True},
    "flexible_spine": FLEXIBLE_SPINE,
    "joint_load_sensors": {
        "enable_jrf_sensors": True,
        "jrf_sensor_groups": ("joint_loads",),
    },
    "fingers_before_p29": {**FINGERS, "fix_hands": False},
    "fingers": FINGERS,
    "elastic_legs": {"enable_elastic_muscles": True},
    "everything": ALL_PARTS,
}
NUM_ENVS = (1024, 2048, 4096)


def build(
    variant: str, cache: Path | None = None
) -> tuple[mujoco.MjModel, FullbodyV2SpecConfig]:
    """Compiled model and config of *variant* (keyframes dropped), cached as ``.mjb``."""
    cfg = FullbodyV2SpecConfig(**VARIANTS[variant])
    path = cache / f"{variant}.mjb" if cache else None
    if path is not None and path.is_file():
        return mujoco.MjModel.from_binary_path(str(path)), cfg
    model, cfg = _compile(cfg)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        mujoco.mj_saveModel(model, str(path), None)
    return model, cfg


def _compile(cfg: FullbodyV2SpecConfig) -> tuple[mujoco.MjModel, FullbodyV2SpecConfig]:
    spec = build_fullbody_v2_spec(cfg)
    for key in list(spec.keys):
        spec.delete(key)
    if cfg.enable_elastic_muscles:
        from myosuite.physics import elastic_muscle as em  # noqa: PLC0415

        return em.compile_spec(spec), cfg
    return spec.compile(), cfg


def measure(
    variant: str,
    num_envs: tuple[int, ...],
    steps: int,
    warmup: int,
    seed: int,
    cache: Path | None = None,
) -> list[dict[str, Any]]:
    """Throughput and memory of *variant* at each world count."""
    import gc  # noqa: PLC0415
    import os  # noqa: PLC0415

    import mujoco_warp as mjwarp  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    t0 = time.perf_counter()
    model, cfg = build(variant, cache)
    build_s = time.perf_counter() - t0
    elastic = cfg.enable_elastic_muscles
    if elastic:
        from myosuite.envs.myo.backends.mjlab import (  # noqa: PLC0415
            elastic_muscle_warp as emw,
        )
        from myosuite.physics import elastic_muscle as em  # noqa: PLC0415
    rows = []
    dev = wp.get_device("cuda:0")
    for n in num_envs:
        row: dict[str, Any] = {
            "variant": variant,
            "num_envs": n,
            "nv": model.nv,
            "nu": model.nu,
            "nsensordata": model.nsensordata,
            "nconmax": cfg.nconmax,
            "njmax": cfg.njmax,
            "build_s": build_s,
            "job": os.environ.get("SLURM_JOB_ID"),
            "gpu": dev.name,
        }
        try:
            wp.synchronize()
            gc.collect()
            free0 = dev.free_memory
            data = mujoco.MjData(model)
            if elastic:
                with em.install_cpu_callbacks():
                    mujoco.mj_forward(model, data)
                    em.initialize_fiber_lengths(model, data)
                    mujoco.mj_forward(model, data)
            else:
                mujoco.mj_forward(model, data)
            wm = mjwarp.put_model(model)
            wm.opt.warn_overflow = 0
            if elastic:
                cb = emw.make_callbacks(wm, emw.elastic_actuator_ids(model))
                wm.callback.act_dyn, wm.callback.act_gain = cb.act_dyn, cb.act_gain
            wd = mjwarp.put_data(
                model, data, nworld=n, nconmax=cfg.nconmax, njmax=cfg.njmax
            )
            ctrl = np.random.default_rng(seed).uniform(0.0, 1.0, (n, model.nu))
            wd.ctrl.assign(ctrl.astype(np.float32))
            mjwarp.step(wm, wd)
            with wp.ScopedCapture() as capture:
                mjwarp.step(wm, wd)
            for _ in range(warmup):
                wp.capture_launch(capture.graph)
            wp.synchronize()
            tic = time.perf_counter()
            for _ in range(steps):
                wp.capture_launch(capture.graph)
            wp.synchronize()
            wall = time.perf_counter() - tic
            bits = int(np.bitwise_or.reduce(wd.overflow.numpy()))
            row.update(
                env_steps_per_s=n * steps / wall,
                step_ms=1e3 * wall / steps,
                device_used_gb=(dev.total_memory - dev.free_memory) / 2**30,
                alloc_delta_gb=(free0 - dev.free_memory) / 2**30,
                mempool_high_gb=wp.get_mempool_used_mem_high(dev) / 2**30
                if wp.is_mempool_enabled(dev)
                else None,
                overflow_bits=bits,
                max_nacon_per_world=int(
                    np.bincount(
                        wd.contact.worldid.numpy()[
                            : min(int(wd.nacon.numpy()[0]), int(wd.naconmax))
                        ],
                        minlength=1,
                    ).max()
                ),
                max_nefc=int(wd.nefc.numpy().max()),
                finite=bool(np.isfinite(wd.qpos.numpy()).all()),
            )
            del wd, wm, capture
        except Exception as err:  # noqa: BLE001 - recorded in the result
            row["error"] = f"{type(err).__name__}: {err}"
        rows.append(row)
    return rows


SOLVER_LIMIT_BITS = (1 << 9) | (1 << 10)
"""mujoco-warp ``OverflowType.ITERATIONS | LS_ITERATIONS``: solver limits hit, not buffers."""


def table(out: Path) -> str:
    """Mean and spread (min-max) of env-steps/s and memory per variant and world count.

    "buffer overflows" counts runs with any overflow bit other than the solver
    (line-search) iteration limits, which are counted apart.
    """
    pts = [json.loads(x) for x in (out / "points.jsonl").read_text().splitlines()]
    lines = [
        "| variant | worlds | env-steps/s mean | min-max | n | GPU used GB mean | min-max "
        "| mempool high GB max | contacts/world max | rows max | buffer overflows "
        "| solver-limit runs |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in VARIANTS:
        for n in NUM_ENVS:
            rs = [p for p in pts if p["variant"] == v and p["num_envs"] == n]
            ok = [p for p in rs if "env_steps_per_s" in p]
            if not ok:
                err = "; ".join(sorted({p.get("error", "") for p in rs}))[:80]
                lines.append(
                    f"| {v} | {n} | - | - | 0 | - | - | - | - | - | - | {err} |"
                )
                continue
            s = np.array([p["env_steps_per_s"] for p in ok])
            m = np.array([p["device_used_gb"] for p in ok])
            hi = [
                p["mempool_high_gb"] for p in ok if p.get("mempool_high_gb") is not None
            ]
            pool = f"{max(hi):.2f}" if hi else "-"
            lines.append(
                f"| {v} | {n} | {s.mean():,.0f} | {s.min():,.0f}-{s.max():,.0f} "
                f"| {len(ok)} | {m.mean():.2f} | {m.min():.2f}-{m.max():.2f} "
                f"| {pool} | {max(p['max_nacon_per_world'] for p in ok)} "
                f"| {max(p['max_nefc'] for p in ok)} "
                f"| {sum(p['overflow_bits'] & ~SOLVER_LIMIT_BITS != 0 for p in ok)} "
                f"| {sum(p['overflow_bits'] & SOLVER_LIMIT_BITS != 0 for p in ok)} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("mode", choices=("run", "all", "table"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variant", choices=list(VARIANTS))
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=250)
    ap.add_argument("--num-envs", type=int, nargs="*", default=list(NUM_ENVS))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "table":
        text = table(a.out)
        (a.out / "table.md").write_text(text + "\n")
        print(text)
        return 0
    if a.mode == "run":
        rows = measure(
            a.variant,
            tuple(a.num_envs),
            a.steps,
            a.warmup,
            seed=a.repeat,
            cache=a.out / "models",
        )
        with (a.out / "points.jsonl").open("a") as fh:
            for r in rows:
                fh.write(json.dumps({**r, "repeat": a.repeat}) + "\n")
                print(json.dumps({**r, "repeat": a.repeat}), flush=True)
        return 0
    rc = 0
    for rep in range(a.repeats):
        for v in a.variants:
            for n in a.num_envs:
                cmd = [
                    sys.executable, __file__, "run", "--out", str(a.out),
                    "--variant", v, "--repeat", str(rep), "--steps", str(a.steps),
                    "--warmup", str(a.warmup), "--num-envs", str(n),
                ]  # fmt: skip
                print("::", " ".join(cmd), flush=True)
                rc |= subprocess.call(cmd)
    print(table(a.out))
    return rc


if __name__ == "__main__":
    sys.exit(main())
