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

This recomputes kinematics, tendon wrapping and transmission in every world, so it is
the physics check of :class:`~myosuite.biomechanics.cmaes_calibration.TorqueEvaluator`
(which precomputes the pose-only quantities once), not the fast path. Native muscles
only; elastic muscles need their fiber state and are evaluated by the tensor path.
"""

from __future__ import annotations

import copy
import dataclasses
import time

import mujoco
import numpy as np

from myosuite.biomechanics.cmaes_calibration import ProtocolGeometry
from myosuite.core.muscle_strength import scaled_lengthrange
from myosuite.physics import elastic_muscle as em

_BATCHED = ("actuator_gainprm", "actuator_biasprm", "actuator_lengthrange")


class WarpTorqueEvaluator:
    """Batched maximal joint torque on MuJoCo Warp.

    Args:
        model: Compiled model the geometry was probed on (native muscles only).
        geometry: :func:`~myosuite.biomechanics.cmaes_calibration.probe_protocol` output.
        nworld: Worlds per launch (candidates × samples are processed in chunks).
        device: Warp device (``None``: Warp's default).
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

        if em.elastic_actuator_mask(model).any():
            raise ValueError("the Warp evaluator supports native muscles only")
        self._mjw, self._wp = mjw, wp
        mjm = copy.deepcopy(model)
        mjm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(
            mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        )
        mjm.actuator_actearly[:] = 0
        self.model, self.geometry, self.nworld, self.device = (
            mjm,
            geometry,
            nworld,
            device,
        )
        self.include_passive = bool(np.any(geometry.fixed != 0))
        with wp.ScopedDevice(device):
            self.wm = mjw.put_model(mjm, batch_sizes=dict.fromkeys(_BATCHED, nworld))
            self.wm.opt.warn_overflow = 0
            self.wd = mjw.make_data(mjm, nworld=nworld, nconmax=1, njmax=1)
        ids = geometry.muscles
        self._act_adr = mjm.actuator_actadr[ids] + mjm.actuator_actnum[ids] - 1
        self.last_kernel_s = 0.0

    def torque_from_multipliers(
        self, k_force: np.ndarray, k_length: np.ndarray
    ) -> np.ndarray:
        """Joint torque ``(B, S)`` [N m] for per-muscle multipliers ``(B, M)``."""
        g = self.geometry
        self.last_kernel_s = 0.0
        if not g.active_only:
            return self._torque(g, k_force, k_length)
        full = dataclasses.replace(g, active_only=False)
        zero = dataclasses.replace(full, activation=np.zeros_like(g.activation))
        return self._torque(full, k_force, k_length) - self._torque(
            zero, k_force, k_length
        )

    def _torque(
        self, g: ProtocolGeometry, k_force: np.ndarray, k_length: np.ndarray
    ) -> np.ndarray:
        m, wp, mjw = self.model, self._wp, self._mjw
        kf = np.atleast_2d(np.asarray(k_force, dtype=float))
        kl = np.atleast_2d(np.asarray(k_length, dtype=float))
        B, S = kf.shape[0], g.n_samples
        ids = g.muscles
        out = np.zeros(B * S)
        for start in range(0, B * S, self.nworld):
            w = np.arange(start, min(start + self.nworld, B * S))
            n = w.size
            b, s = w // S, w % S
            pad = self.nworld - n

            def full(x: np.ndarray) -> np.ndarray:
                return np.concatenate([x, np.repeat(x[-1:], pad, axis=0)]) if pad else x

            qpos = full(g.qpos[s])
            qvel = full(g.velocities[s, None] * g.qdir[s])
            act = np.zeros((n, m.na))
            act[:, self._act_adr] = g.activation[s]
            ctrl = np.zeros((n, m.nu))
            ctrl[:, ids] = g.activation[s]
            gain = np.repeat(m.actuator_gainprm[None], n, axis=0)
            bias = np.repeat(m.actuator_biasprm[None], n, axis=0)
            lr = np.repeat(m.actuator_lengthrange[None], n, axis=0)
            gain[:, ids, 2] *= kf[b]
            bias[:, ids, 2] *= kf[b]
            lr[:, ids] = scaled_lengthrange(
                np.repeat(g.lengthrange[None], n, axis=0).reshape(-1, 2),
                np.repeat(g.gainprm[None, :, :2], n, axis=0).reshape(-1, 2),
                kl[b].reshape(-1),
            ).reshape(n, -1, 2)
            with wp.ScopedDevice(self.device):
                self.wd.qpos.assign(qpos.astype(np.float32))
                self.wd.qvel.assign(qvel.astype(np.float32))
                self.wd.act.assign(full(act).astype(np.float32))
                self.wd.ctrl.assign(full(ctrl).astype(np.float32))
                self.wm.actuator_gainprm.assign(full(gain).astype(np.float32))
                self.wm.actuator_biasprm.assign(full(bias).astype(np.float32))
                self.wm.actuator_lengthrange.assign(full(lr).astype(np.float32))
                wp.synchronize()
                t0 = time.perf_counter()
                mjw.fwd_position(self.wm, self.wd)
                mjw.fwd_velocity(self.wm, self.wd)
                mjw.fwd_actuation(self.wm, self.wd)
                wp.synchronize()
                self.last_kernel_s += time.perf_counter() - t0
                qfrc = self.wd.qfrc_actuator.numpy()[:n].astype(float)
                if self.include_passive:
                    qfrc = qfrc + self.wd.qfrc_passive.numpy()[:n].astype(float)
            out[w] = np.einsum("wv,wv->w", qfrc, g.qdir[s])
        return out.reshape(B, S)


__all__ = ["WarpTorqueEvaluator"]
