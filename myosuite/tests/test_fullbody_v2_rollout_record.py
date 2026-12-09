# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""``--save-rollout`` of ``scripts/eval_fullbody_v2_biomech.py``: the recording leaves the
report unchanged, and the saved fields have the documented shapes and identities."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from myosuite.biomechanics.rollout_record import gait_events, load_rollout

pytestmark = pytest.mark.tier2

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_fullbody_v2_biomech.py"


@pytest.fixture(scope="module")
def ev() -> Any:
    spec = importlib.util.spec_from_file_location("eval_fullbody_v2_biomech", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_gait_events_synthetic() -> None:
    t = np.arange(0, 3, 0.01)
    fz = np.where((t % 1.0) < 0.6, 500.0, 0.0)
    fz[(t > 1.3) & (t < 1.32)] = 500.0  # a 20 ms blip in swing is not an event
    hs, to = gait_events(fz, t, 30.0)
    np.testing.assert_allclose(hs, [1.0, 2.0])
    np.testing.assert_allclose(to, [0.6, 1.6, 2.6])


@pytest.mark.slow
def test_save_rollout_changes_no_report_number(ev: Any, tmp_path: Path) -> None:
    from myosuite.envs.myo.tasks.mimic.tracking.models import (  # noqa: PLC0415
        compiled_body,
        resolve_model,
    )
    from myosuite.envs.myo.tasks.mimic.tracking.motion import (  # noqa: PLC0415
        write_synthetic_clip,
    )

    name = resolve_model(
        *ev.body_config("myofullbody_v2", {"enable_jrf_sensors": True})
    )
    clip = tmp_path / "synthetic.npz"
    write_synthetic_clip(clip, compiled_body(name), 2.2, 1.0, 0.15, 0, model_name=name)
    base = ["--baseline", "reference-pd", "--measure-sensors", "--clip", str(clip),
            "--backend", "cpu", "--seconds", "2.0", "--no-termination", "--device", "cpu"]  # fmt: skip
    plain = ev.evaluate(ev.parse_args([*base, "--out", str(tmp_path / "a.json")]))
    stem = tmp_path / "ro.npz"
    saved = ev.evaluate(
        ev.parse_args(
            [*base, "--out", str(tmp_path / "b.json"), "--save-rollout", str(stem)]
        )
    )
    assert json.dumps(plain, sort_keys=True) == json.dumps(saved, sort_keys=True)

    r = load_rollout(tmp_path / "ro_cpu.npz")
    T = plain["backends"]["cpu"]["tracking"]["steps"]
    env = ev.make_cpu_env(ev.task_kwargs(str(clip), *ev.body_config(
        "myofullbody_v2", {"enable_jrf_sensors": True}), False))  # fmt: skip
    m = env.unwrapped.model
    M, P = m.nu, len(r["moment_arm_index"])
    shapes = {
        "time": (T,), "ref_frame": (T,), "qpos": (T, m.nq), "qvel": (T, m.nv),
        "qacc": (T, m.nv), "ref_qpos": (T, m.nq), "ref_qvel": (T, m.nv),
        "qpos_names": (m.nq,), "dof_names": (m.nv,), "muscle_names": (M,),
        "excitation": (T, M), "activation": (T, M), "mtu_length": (T, M),
        "fiber_length": (T, M), "fiber_velocity": (T, M), "tendon_force": (T, M),
        "active_fiber_force": (T, M), "passive_fiber_force": (T, M),
        "max_isometric_force": (M,), "tendon_slack_length": (M,),
        "moment_arm": (T, P), "qfrc_muscle": (T, m.nv), "joint_torque_net": (T, m.nv),
        "grf_r": (T, 3), "cop_l": (T, 3), "free_moment_r": (T,),
        "jrf_knee_r_force": (T, 3),
    }  # fmt: skip
    for k, s in shapes.items():
        assert r[k].shape == s, k
    docs = json.loads(r["field_docs"])
    documented = {n.strip() for key in docs for n in key.split(",")}
    undocumented = {k for k in r if k not in documented and not k.startswith("jrf_")}
    assert not undocumented
    assert r["format_version"] == 1 and r["backend"] == "cpu" and len(r["absent"]) == 0
    np.testing.assert_allclose(r["time"], (np.arange(T) + 1) * r["ctrl_dt"])
    assert 0.7 < r["leg_length_m"] < 1.1

    torque = np.zeros((T, m.nv))
    for (i, j), arm in zip(r["moment_arm_index"], r["moment_arm"].T):
        torque[:, j] += arm * r["tendon_force"][:, i]
    np.testing.assert_allclose(torque, r["qfrc_muscle"], rtol=1e-9, atol=1e-8)
    assert r["rigid_tendon"].all()
    np.testing.assert_allclose(
        r["active_fiber_force"] + r["passive_fiber_force"], r["tendon_force"],
        rtol=1e-9, atol=1e-8,
    )  # fmt: skip
    np.testing.assert_allclose(
        r["fiber_length"], r["mtu_length"] - r["tendon_slack_length"], atol=1e-12
    )
    np.testing.assert_allclose(r["fiber_velocity"], r["mtu_velocity"])
    assert ((r["activation"] >= 0) & (r["activation"] <= 1)).all()
    internal = sum(
        r[f"qfrc_{k}"] for k in ("muscle", "passive", "limit", "equality", "friction")
    )
    np.testing.assert_allclose(r["joint_torque_internal"], internal)
    assert np.abs(internal[:, :6]).max() < 1e-6 * np.abs(internal).max()

    # Inverse dynamics: M qacc + bias - contact, recomputed from the saved state.
    d = mujoco.MjData(m)
    net = []
    for k in range(T):
        d.qpos[:], d.qvel[:] = r["qpos"][k], r["qvel"][k]
        mujoco.mj_fwdPosition(m, d)
        Mq = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, Mq, r["qacc"][k])
        net.append(Mq + r["qfrc_bias"][k] - r["qfrc_contact"][k])
    net = np.array(net)
    scale = np.abs(net[:, 6:]).max()
    np.testing.assert_allclose(r["joint_torque_net"], net, rtol=1e-9, atol=1e-9 * scale)
    gap = np.abs(net - internal)
    worst = np.unravel_index(np.argmax(gap), gap.shape)
    print("net - internal: max", gap.max(), "at dof", r["dof_names"][worst[1]],
          "| p99", np.percentile(gap, 99), "| scale", scale,
          "| root residual max", np.abs(net[:, :6]).max())  # fmt: skip
    assert gap.max() < 0.05 * scale

    # Contact-derived vertical GRF equals the foot contact sensors; the heel strikes are
    # those of the report's own detector on the same signal.
    bw = r["body_mass_kg"] * ev.G
    for s in "rl":
        assert np.nanmin(r["grf_" + s][:, 2]) > -1e-9
    hs, _ = gait_events(r["grf_r"][:, 2], r["time"], 0.05 * bw)
    np.testing.assert_allclose(hs, r["heel_strike_r"])
    loaded = r["grf_r"][:, 2] > 50.0
    if loaded.any():
        cop = r["cop_r"][loaded]
        assert np.isfinite(cop).all() and np.allclose(cop[:, 2], 0.0)
    env.close()
