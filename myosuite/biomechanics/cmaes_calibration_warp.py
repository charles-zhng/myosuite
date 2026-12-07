# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""MuJoCo Warp evaluator of dynamometer torques with per-world muscle parameters.

Each world is one (candidate, sample) pair: the sample's posture and joint velocity,
its activation pattern, and the candidate's ``actuator_gainprm`` / ``actuator_biasprm``
/ ``actuator_lengthrange``, which MuJoCo Warp 4.1 accepts with a leading world
dimension (``put_model(..., batch_sizes=...)``; kernels index ``worldid % shape[0]``).
``fwd_position``, ``fwd_velocity`` and ``fwd_actuation`` then give ``qfrc_actuator``,
and the torque is its projection on the sample's coupled joint direction. Contacts and
constraints are disabled: they do not enter the actuator force at a fixed state.

Multipliers act as in the tensor path. Native muscles: ``k_F`` on ``gainprm[2]`` and
``biasprm[2]``, ``k_L`` through
:func:`~myosuite.core.muscle_strength.scaled_lengthrange`. Elastic muscles
(:mod:`myosuite.physics.elastic_muscle`): ``f_max = k_F gainprm[0]``,
``l_opt = k_L gainprm[1]``, ``l_ts = gainprm[2] + (1 - k_L) l_opt cos(alpha_0)``.
After the MTU lengths are known, every elastic fiber is put at static equilibrium with
its tendon, per world and with that world's parameters
(:func:`~myosuite.envs.myo.backends.mjlab.elastic_muscle_warp.initialize_fiber_lengths`,
float32 bisection), and the elastic force kernel (installed as the ``act_gain``
callback) returns the tendon force. The curves are normalised by ``f_max``, so ``k_F``
alone scales the force at an unchanged normalised equilibrium; ``k_L`` moves it.
Elastic models are evaluated isometrically only, as by the tensor path.

Each launch holds whole candidates (world ``w`` evaluates sample ``w % S``), so
postures and activations are uploaded once; per-candidate parameter rows are written
in place through torch views of the batched model arrays.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import mujoco
import numpy as np
import torch

from myosuite.biomechanics.cmaes_calibration import ProtocolGeometry
from myosuite.core.muscle_strength import scaled_lengthrange
from myosuite.physics import elastic_muscle as em

_BATCHED = ("actuator_gainprm", "actuator_biasprm", "actuator_lengthrange")


class WarpTorqueEvaluator:
    """Batched maximal joint torque on MuJoCo Warp (native and elastic muscles).

    Args:
        model: Compiled model the geometry was probed on.
        geometry: :func:`~myosuite.biomechanics.cmaes_calibration.probe_protocol` output.
        nworld: Worlds per launch, rounded down to whole candidates (at least one).
        device: Warp device (``None``: Warp's default).

    Raises:
        ValueError: For a model with elastic muscles and a sample with nonzero velocity.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        geometry: ProtocolGeometry,
        *,
        nworld: int = 4096,
        device: str | None = None,
    ) -> None:
        import mujoco_warp as mjw  # noqa: PLC0415
        import warp as wp  # noqa: PLC0415

        g = geometry
        elastic_ids = em.elastic_actuator_ids(model)
        if elastic_ids.size and np.any(g.velocities != 0):
            raise ValueError("elastic muscles are evaluated isometrically only")
        self._mjw, self._wp = mjw, wp
        mjm = copy.deepcopy(model)
        mjm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(
            mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        )
        mjm.actuator_actearly[:] = 0
        S = g.n_samples
        self.candidates_per_launch = max(1, nworld // S)
        self.nworld = self.candidates_per_launch * S
        self.model, self.geometry, self.device = mjm, g, device
        self.include_passive = bool(np.any(g.fixed != 0))
        self._sample = np.tile(np.arange(S), self.candidates_per_launch)
        s = self._sample
        ids = g.muscles
        act_adr = mjm.actuator_actadr[ids] + mjm.actuator_actnum[ids] - 1
        self._emw: Any = None
        with wp.ScopedDevice(device):
            self.wm = mjw.put_model(
                mjm, batch_sizes=dict.fromkeys(_BATCHED, self.nworld)
            )
            self.wm.opt.warn_overflow = 0
            self.wd = mjw.make_data(mjm, nworld=self.nworld, nconmax=1, njmax=1)
            if elastic_ids.size:
                from myosuite.envs.myo.backends.mjlab import (  # noqa: PLC0415
                    elastic_muscle_warp as emw,
                )

                self._emw = emw
                cbs = emw.make_callbacks(self.wm, elastic_ids)
                self.wm.callback.act_gain = cbs.act_gain
                self._elastic_ids = wp.array(elastic_ids.astype(np.int32), dtype=int)
                self._worlds = wp.array(
                    np.arange(self.nworld, dtype=np.int32), dtype=int
                )
            self.wd.qpos.assign(g.qpos[s].astype(np.float32))
            self.wd.qvel.assign((g.velocities[s, None] * g.qdir[s]).astype(np.float32))
            self._inputs = {}
            for key, pattern in (
                ("full", g.activation),
                ("zero", np.zeros_like(g.activation)),
            ):
                act = np.zeros((self.nworld, mjm.na))
                act[:, act_adr] = pattern[s]
                ctrl = np.zeros((self.nworld, mjm.nu))
                ctrl[:, ids] = pattern[s]
                self._inputs[key] = (
                    wp.array(act.astype(np.float32), dtype=float),
                    wp.array(ctrl.astype(np.float32), dtype=float),
                )
            dev = wp.get_device()
            wp.synchronize()
        self._tdev = torch.device(wp.device_to_torch(dev))
        self._gain = wp.to_torch(self.wm.actuator_gainprm)
        self._bias = wp.to_torch(self.wm.actuator_biasprm)
        self._lr = wp.to_torch(self.wm.actuator_lengthrange)
        nat, ela = np.flatnonzero(~g.elastic), np.flatnonzero(g.elastic)

        def t(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(x, dtype=torch.long, device=self._tdev)

        self._nat, self._nat_uid = t(nat), t(ids[nat])
        self._ela, self._ela_uid = t(ela), t(ids[ela])
        self.last_kernel_s = 0.0

    def torque_from_multipliers(
        self, k_force: np.ndarray, k_length: np.ndarray
    ) -> np.ndarray:
        """Joint torque ``(B, S)`` [N m] for per-muscle multipliers ``(B, M)``."""
        self.last_kernel_s = 0.0
        rows = self.parameter_rows(k_force, k_length)
        if not self.geometry.active_only:
            return self._torque("full", rows)
        return self._torque("full", rows) - self._torque("zero", rows)

    def parameter_rows(self, k_force: np.ndarray, k_length: np.ndarray) -> np.ndarray:
        """Scaled parameters ``(B, M, 4)`` of the geometry's muscles (float64).

        Native: ``gainprm[2]``, ``biasprm[2]``, ``lengthrange``; elastic: ``f_max``,
        ``l_opt``, ``l_ts`` and an unused zero.
        """
        g = self.geometry
        kf = np.atleast_2d(np.asarray(k_force, dtype=float))
        kl = np.atleast_2d(np.asarray(k_length, dtype=float))
        B = kf.shape[0]
        out = np.zeros((B, g.n_muscles, 4))
        nat, ela = ~g.elastic, g.elastic
        n_nat = int(nat.sum())
        out[:, nat, 0] = g.gainprm[nat, 2] * kf[:, nat]
        out[:, nat, 1] = g.biasprm[nat, 2] * kf[:, nat]
        out[:, nat, 2:] = scaled_lengthrange(
            np.repeat(g.lengthrange[nat][None], B, axis=0).reshape(-1, 2),
            np.repeat(g.gainprm[nat, :2][None], B, axis=0).reshape(-1, 2),
            kl[:, nat].reshape(-1),
        ).reshape(B, n_nat, 2)
        gp = g.gainprm[ela]
        out[:, ela, 0] = gp[:, 0] * kf[:, ela]
        out[:, ela, 1] = gp[:, 1] * kl[:, ela]
        out[:, ela, 2] = gp[:, 2] + (1.0 - kl[:, ela]) * gp[:, 1] * np.cos(gp[:, 3])
        return out

    def _write_rows(self, rows: np.ndarray) -> None:
        v = torch.as_tensor(rows, device=self._tdev).repeat_interleave(
            self.geometry.n_samples, dim=0
        )
        self._gain[:, self._nat_uid, 2] = v[:, self._nat, 0]
        self._bias[:, self._nat_uid, 2] = v[:, self._nat, 1]
        self._lr[:, self._nat_uid] = v[:, self._nat, 2:]
        self._gain[:, self._ela_uid, 0:3] = v[:, self._ela, 0:3]
        if self._tdev.type == "cuda":
            torch.cuda.synchronize(self._tdev)

    def solve_fibers(self) -> None:
        """Solve the static fiber equilibrium of every elastic muscle in every world.

        Runs on the current Warp model and data; a no-op without elastic muscles.
        """
        if self._emw is not None:
            self._emw.initialize_fiber_lengths(
                self.wm, self.wd, self._elastic_ids, self._worlds
            )

    def _torque(self, pattern: str, rows: np.ndarray) -> np.ndarray:
        g, wp, mjw = self.geometry, self._wp, self._mjw
        S, C = g.n_samples, self.candidates_per_launch
        rows = rows.astype(np.float32)
        B = rows.shape[0]
        out = np.zeros((B, S))
        act, ctrl = self._inputs[pattern]
        for b0 in range(0, B, C):
            nb = min(C, B - b0)
            chunk = rows[b0 : b0 + nb]
            if nb < C:
                chunk = np.concatenate([chunk, np.repeat(chunk[-1:], C - nb, axis=0)])
            self._write_rows(chunk)
            with wp.ScopedDevice(self.device):
                wp.copy(self.wd.act, act)
                wp.copy(self.wd.ctrl, ctrl)
                wp.synchronize()
                t0 = time.perf_counter()
                mjw.fwd_position(self.wm, self.wd)
                mjw.fwd_velocity(self.wm, self.wd)
                self.solve_fibers()
                mjw.fwd_actuation(self.wm, self.wd)
                wp.synchronize()
                self.last_kernel_s += time.perf_counter() - t0
                n = nb * S
                qfrc = self.wd.qfrc_actuator.numpy()[:n].astype(float)
                if self.include_passive:
                    qfrc = qfrc + self.wd.qfrc_passive.numpy()[:n].astype(float)
            out[b0 : b0 + nb] = np.einsum(
                "wv,wv->w", qfrc, g.qdir[self._sample[:n]]
            ).reshape(nb, S)
        return out


__all__ = ["WarpTorqueEvaluator"]
