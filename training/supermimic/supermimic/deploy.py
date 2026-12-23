# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""A checkpoint's deployed policy outside the runner, for evaluation code that builds its own env.

:func:`biomech_policy` is the policy loader of MyoSuite's ``scripts/eval_fullbody_v2_biomech.py``
(``--policy-loader supermimic.deploy:biomech_policy``): it returns the task options the policy was trained with
(preset, observation layout, control step), the checkpoint's body, and the deterministic policy on a flat
``[policy, goal]`` observation, the layout both the CPU env and the mjlab twin produce.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from supermimic.env import settings_cfg, task_overrides, task_preset
from supermimic.networks import ActionMap, Policy


def load_deployed(path: str, device: str = "cpu") -> tuple[Policy, dict[str, Any]]:
    """The deployed (averaged) policy of a checkpoint, in eval mode, and the checkpoint.

    Args:
        path: A ``model_*.pt`` of the runner.
        device: Torch device of the policy.
    """
    ck = torch.load(path, map_location="cpu", weights_only=True)
    env, cfg = ck["env"], ck["cfg"]
    nm = len(ck["contract"]["actuators"])
    pi = Policy(env["obs_dim"], env["goal_dim"], nm, cfg["enc_hidden"], cfg["dec_hidden"], cfg["latent_dim"],
                cfg["init_excitation"], action_map=ActionMap.from_spec(ck.get("action_map"), nm))  # fmt: skip
    pi.load_state_dict(ck["pi"])
    return pi.to(device).eval(), ck


def biomech_policy(path: str, device: str = "cpu") -> dict[str, Any]:
    """The policy loader of ``scripts/eval_fullbody_v2_biomech.py``.

    Args:
        path: A ``model_*.pt`` of the runner.
        device: Torch device of the policy.

    Returns:
        ``preset`` and ``overrides`` (the observation options and the metabolic model's muscle masses) of the task, ``ctrl_dt``, ``model`` (the task model
        name the env must have), ``body`` (its :data:`~supermimic.env.BODIES` name) and ``policy(obs, env) ->
        excitations`` on a flat ``[policy, goal]`` observation.
    """
    pi, ck = load_deployed(path, device)
    settings = ck["env"]
    task = settings_cfg(settings, motion_file="")
    scored = ("obs.", "effort.metabolic_model.")
    overrides = {k: v for k, v in task_overrides(task).items() if k.startswith(scored)}
    split = int(settings["obs_dim"])
    width = split + int(settings["goal_dim"])

    @torch.no_grad()
    def policy(obs: np.ndarray, _env: Any) -> np.ndarray:
        o = torch.as_tensor(np.asarray(obs, np.float32), device=device)[None]
        if o.shape[-1] != width:
            raise ValueError(
                f"observation of width {o.shape[-1]}, the policy reads {width}"
            )
        return pi(o[:, :split], o[:, split:])[0].double().cpu().numpy()

    return {"preset": task_preset(task), "overrides": overrides, "ctrl_dt": task.ctrl_dt,
            "model": ck["contract"]["model"], "body": ck["contract"].get("body", ""), "policy": policy}  # fmt: skip
