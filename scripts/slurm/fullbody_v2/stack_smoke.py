"""Go/no-go smoke test of the myofullbody_v2 stack (MuJoCo / mujoco-warp 4.1, patched mjlab).

Run on a GPU node: versions, raw mujoco_warp stepping of both full bodies, the
``myoMimicFullbody-v0`` mjlab twin under implicitfast and discrete, and a
``passive`` callback replayed inside the captured step graph.
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp


def print_versions() -> None:
    """Print the resolved package versions and the mjlab checkout SHA."""
    import mjlab

    mjlab_dir = Path(mjlab.__file__).resolve().parents[2]
    sha = subprocess.run(
        ["git", "-C", str(mjlab_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    for pkg in (
        "mujoco",
        "mujoco-core",
        "mujoco-warp",
        "warp-lang",
        "torch",
        "mjlab",
        "myo-sim",
        "musclemimic_models",
        "myosuite",
    ):
        print(f"[version] {pkg}: {metadata.version(pkg)}")
    print(f"[version] mujoco.__version__={mujoco.__version__}")
    print(f"[version] mujoco_warp.__version__={getattr(mjwarp, '__version__', '?')}")
    print(f"[version] warp.__version__={wp.__version__}")
    print(
        f"[version] torch cuda={torch.version.cuda} available={torch.cuda.is_available()}"
    )
    if torch.cuda.is_available():
        print(f"[version] gpu={torch.cuda.get_device_name(0)}")
    print(f"[version] warp cuda driver={wp.get_cuda_driver_version()}")
    print(f"[version] mjlab sha={sha} ({mjlab_dir})")


def full_body_models() -> dict[str, mujoco.MjModel]:
    """Compile myo_sim's ``myofullbody`` and the musclemimic_models full body on CPU."""
    import myo_sim
    from musclemimic_models import get_xml_path

    models = {
        "myo_sim:myofullbody": myo_sim.load_spec("myofullbody").compile(),
        "musclemimic_models:myofullbody": mujoco.MjModel.from_xml_path(
            str(get_xml_path("myofullbody"))
        ),
    }
    for name, m in models.items():
        print(
            f"[model] {name}: nq={m.nq} nv={m.nv} nu={m.nu} na={m.na} "
            f"ntendon={m.ntendon} neq={m.neq} nbody={m.nbody} ngeom={m.ngeom} "
            f"integrator={mujoco.mjtIntegrator(m.opt.integrator).name} dt={m.opt.timestep}"
        )
    return models


def warp_step(name: str, m: mujoco.MjModel, nworld: int, nstep: int) -> None:
    """``put_model`` a model, step it with random ctrl and check for NaNs."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    wm = mjwarp.put_model(m)
    wd = mjwarp.put_data(m, d, nworld=nworld)
    rng = np.random.default_rng(0)
    ctrl = rng.uniform(0.0, 1.0, (nworld, m.nu)).astype(np.float32)
    wd.ctrl.assign(ctrl)
    mjwarp.step(wm, wd)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(nstep):
        mjwarp.step(wm, wd)
    wp.synchronize()
    dt = time.perf_counter() - t0
    qpos = wd.qpos.numpy()
    ok = bool(np.isfinite(qpos).all())
    print(
        f"[warp] {name}: nworld={nworld} steps={nstep} finite={ok} "
        f"uncaptured {nworld * nstep / dt:.0f} physics-steps/s"
    )
    if not ok:
        raise RuntimeError(f"NaN in raw mujoco_warp rollout of {name}")


def mimic_env_cfg(env_id: str, num_envs: int, integrator: str | None) -> Any:
    """The random-posture-target mjlab train cfg of *env_id* with a small ``num_envs``.

    Without a clip, ``import myosuite.envs.myo.backends.mjlab`` skips the mimic tasks, so
    capture the cfgs the way ``test_mimic_cpu_mjlab_twin.py`` does.
    """
    from myosuite.envs.myo.backends.mjlab import mimic_mjlab_env as mimic

    cfgs: dict[str, Any] = {}

    def _capture(**task: Any) -> None:
        cfgs[task["task_id"]] = task["env_cfg"]

    mimic.register_mimic_mjlab_tasks(
        register_mjlab_task=_capture,
        rl_cfg_fn=mimic.default_mimic_clip_on_policy_runner_cfg,
    )
    cfg = copy.deepcopy(cfgs[env_id])
    cfg.scene.num_envs = num_envs
    if integrator is not None:
        cfg.sim.mujoco.integrator = integrator
    return cfg


def run_mimic(env_id: str, num_envs: int, nstep: int, integrator: str | None) -> Any:
    """Build the mjlab twin, step it with random actions and check for NaNs."""
    from mjlab.envs import ManagerBasedRlEnv

    cfg = mimic_env_cfg(env_id, num_envs, integrator)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    m = env.sim.mj_model
    print(
        f"[mimic] {env_id} integrator={mujoco.mjtIntegrator(m.opt.integrator).name} "
        f"dt={m.opt.timestep} decimation={cfg.decimation} num_envs={num_envs} "
        f"nq={m.nq} nv={m.nv} nu={m.nu} ntendon={m.ntendon} neq={m.neq} "
        f"cuda_graph={env.sim.use_cuda_graph}"
    )
    obs, _ = env.reset()
    act_dim = env.action_manager.total_action_dim
    gen = torch.Generator(device="cuda:0").manual_seed(0)
    nonfinite = 0
    resets = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(nstep):
        action = torch.rand((num_envs, act_dim), device="cuda:0", generator=gen) * 2 - 1
        obs, rew, term, trunc, _ = env.step(action)
        nonfinite += int((~torch.isfinite(obs["actor"])).any(dim=-1).sum())
        nonfinite += int((~torch.isfinite(rew)).sum())
        resets += int((term | trunc).sum())
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    qpos_ok = bool(torch.isfinite(env.sim.data.qpos).all())
    print(
        f"[mimic] {env_id} steps={nstep} nonfinite_obs_or_rew={nonfinite} "
        f"qpos_finite={qpos_ok} resets={resets} "
        f"{num_envs * nstep / dt:.0f} env-steps/s ({num_envs * nstep * cfg.decimation / dt:.0f} physics-steps/s)"
    )
    if nonfinite or not qpos_ok:
        raise RuntimeError(f"Non-finite values in {env_id} ({integrator})")
    return env


@wp.kernel
def _count_calls(counter: wp.array(dtype=wp.int32)):
    wp.atomic_add(counter, 0, 1)


def run_callback(env: Any, nstep: int) -> None:
    """Install a no-op ``passive`` callback and show it replays in the step graph."""
    counter = wp.zeros(1, dtype=wp.int32, device="cuda:0")

    def passive(m: mjwarp.Model, d: mjwarp.Data) -> None:
        wp.launch(_count_calls, dim=1, inputs=[counter])

    py_calls = {"n": 0}

    def counting_passive(m: mjwarp.Model, d: mjwarp.Data) -> None:
        py_calls["n"] += 1
        passive(m, d)

    env.sim.set_callbacks(passive=counting_passive)
    calls_at_capture = py_calls["n"]
    counter.zero_()
    for _ in range(nstep):
        env.sim.step()
    wp.synchronize()
    kernel_calls = int(counter.numpy()[0])
    print(
        f"[callback] graph={env.sim.step_graph is not None} python_calls_during_capture={calls_at_capture} "
        f"python_calls_after={py_calls['n'] - calls_at_capture} kernel_launches_in_{nstep}_steps={kernel_calls}"
    )
    if env.sim.use_cuda_graph:
        if py_calls["n"] != calls_at_capture or kernel_calls != nstep:
            raise RuntimeError(
                "passive callback did not replay inside the captured graph"
            )
    elif kernel_calls != nstep:
        raise RuntimeError("passive callback did not run")
    env.sim.set_callbacks(passive=None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="myoMimicFullbody-v0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    print_versions()
    for name, m in full_body_models().items():
        warp_step(name, m, nworld=args.num_envs, nstep=20)
    env = run_mimic(args.env_id, args.num_envs, args.steps, integrator=None)
    run_callback(env, nstep=50)
    env.close()
    env = run_mimic(args.env_id, args.num_envs, args.steps, integrator="discrete")
    env.close()
    print("[smoke] ALL OK")


if __name__ == "__main__":
    main()
