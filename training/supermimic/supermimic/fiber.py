# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Fiber lengths of elastic-tendon muscles over one control step, in torch.

A muscle of :mod:`myosuite.physics.elastic_muscle` with a compliant tendon carries its normalized fiber length as
state. Its dynamics are known exactly given the muscle-tendon length and the activation, so, like the activation,
this method integrates them instead of learning them: the backward-Euler fiber step of the simulator (the residual
``cos(alpha) (a f_L f_V + f_P + beta v) - f_T``, Newton's method, the same bounds), on the cubic Hermite path of the
muscle-tendon length between the two body states of the step (their lengths and velocities from
:class:`~.muscle_geometry.MuscleGeometry`) and the activations at the physics substeps (:class:`~.activation
.MuscleActivation`). The simulator runs ``substeps`` backward-Euler steps per physics step; ``substeps`` here may be
smaller. Each step's Newton iterations run without gradients; one more Newton step from the converged point carries
the gradient (the implicit-function derivative). The curves are the simulator's CPU tables
(:class:`~myosuite.physics.elastic_muscle.CurveTables`).

Elastic muscles on the rigid-tendon branch have no state: their force follows the muscle-tendon length and velocity.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from myosuite.physics import elastic_muscle as em

from .muscle_geometry import MuscleGeometry


class FiberDynamics:
    """The elastic muscles of a model: fiber state, its step over a control step, tendon and actuator forces.

    Args:
        m: The compiled body (actuators in action order).
        decimation: Physics steps per control step.
        dt: Physics time step.
        device: Torch device.
        substeps: Backward-Euler steps per physics step.
        newton: Newton iterations per backward-Euler step before the differentiable one.
    """

    def __init__(self, m: mujoco.MjModel, decimation: int, dt: float, device: str, substeps: int = 1,
                 newton: int = 3) -> None:  # fmt: skip
        ids = em.elastic_actuator_ids(m)
        p = em.ElasticMuscleParams.from_model(m, ids)
        self.elastic_cols = ids
        """Actuator (action) indices of every elastic muscle."""
        self.cols = ids[~p.rigid]
        """Actuator indices of the compliant muscles, whose fiber length is state (``nf`` of them)."""
        self.num = len(self.cols)
        self.names = [m.actuator(int(i)).name for i in self.cols]
        self.decimation, self.dt, self.substeps, self.newton = decimation, dt, substeps, newton
        t = lambda x, **kw: torch.as_tensor(np.asarray(x), device=device, **kw)  # noqa: E731
        f32 = torch.float32
        tab = p.curves
        self._coef = t(tab.coef, dtype=f32)
        self._x_lo, self._inv_h = t(tab.x_lo, dtype=f32), t(tab.inv_h, dtype=f32)
        self._base, self._cells = t(tab.base, dtype=torch.long), tab.cells
        n = len(p)
        comp = np.flatnonzero(~p.rigid)
        rig = np.flatnonzero(p.rigid)
        # curve rows (curve-major) of the compliant muscles: f_L, f_P, f_V, f_T
        self._rows = t(np.concatenate([c * n + comp for c in range(4)]))
        self._rows_rigid = t(np.concatenate([c * n + rig for c in range(3)]))
        self._rows_tendon = t(3 * n + comp)

        def prm(x: np.ndarray, idx: np.ndarray) -> torch.Tensor:
            return t(x[idx], dtype=f32)

        self.f_max, self.l_opt, self.l_ts = (prm(x, comp) for x in (p.f_max, p.l_opt, p.l_ts))
        self.s0 = prm(p.sin_alpha_0, comp)
        self.v_max, self.beta = prm(p.v_max, comp), prm(p.fiber_damping, comp)
        self.lm_min = prm(p.min_fiber_length, comp)
        self.rigid = t(p.rigid)
        self._rig = {k: prm(getattr(p, k), rig) for k in ("f_max", "l_opt", "l_ts", "v_max", "fiber_damping")}
        self._rig["s0"], self._rig["lm_min"] = prm(p.sin_alpha_0, rig), prm(p.min_fiber_length, rig)
        self._comp_idx, self._rig_idx = t(comp), t(rig)
        self.index = t(self.cols, dtype=torch.long)
        """:attr:`cols` as a tensor (selects the fiber muscles' entries of an activation vector)."""
        self.geo = MuscleGeometry(m, device, actuators=self.cols)
        """Lengths and velocities of the compliant muscles' tendons."""

    # ------------------------------------------------------------------ curves
    def _curves(self, x: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Values and slopes of table rows ``rows`` at ``x`` (last axis), as ``CurveTables.evaluate_rows``."""
        inv_h = self._inv_h[rows]
        u = (x - self._x_lo[rows]) * inv_h
        f = torch.floor(u)
        j = self._base[rows] + (f + 1.0).clamp(0.0, float(self._cells)).long()
        s = u - f.clamp(0.0, self._cells - 1.0)
        a0, a1, a2, a3, a3x3, a2x2 = self._coef[:, j]
        return ((a3 * s + a2) * s + a1) * s + a0, ((a3x3 * s + a2x2) * s + a1) * inv_h

    def _cos(self, lm: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        s = s0 / lm
        return (1.0 - s * s).clamp(min=0.0).sqrt()

    def tendon(self, fib: torch.Tensor, lmt: torch.Tensor) -> torch.Tensor:
        """Normalized tendon force ``f_T`` of the compliant muscles (tension over ``F_max``) at fiber lengths ``fib``
        and muscle-tendon lengths ``lmt`` (m)."""
        lm = torch.maximum(fib, self.lm_min)
        lt = (lmt - lm * self._cos(lm, self.s0) * self.l_opt) / self.l_ts
        return self._curves(lt, self._rows_tendon)[0]

    def features(self, fib: torch.Tensor, lmt: torch.Tensor) -> torch.Tensor:
        """The world model's fiber input: fiber lengths and normalized tendon forces, ``(..., 2 nf)``."""
        return torch.cat((fib, self.tendon(fib, lmt)), -1)

    def length_velocity(self, q: torch.Tensor, qd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Muscle-tendon lengths and velocities of the compliant muscles from the independent joints."""
        return self.geo.length_velocity(q, qd)

    def force(self, L: torch.Tensor, Ld: torch.Tensor, act: torch.Tensor, fib: torch.Tensor) -> torch.Tensor:
        """Actuator forces (negative = pulling) of every elastic muscle, ``(..., len(elastic_cols))``, from their
        muscle-tendon lengths and velocities, activations and the compliant muscles' fiber lengths, as the
        simulator's force kernel computes them."""
        ci, ri = self._comp_idx, self._rig_idx
        out = L.new_zeros(L.shape)
        out = out.index_copy(-1, ci, -self.f_max * self.tendon(fib, L[..., ci]))
        if len(ri):
            g = self._rig
            Lr, Ldr, a = L[..., ri], Ld[..., ri], act[..., ri]
            along = (Lr - g["l_ts"]) / g["l_opt"]
            lm = torch.maximum((along * along + g["s0"] ** 2).sqrt(), g["lm_min"])
            cos = self._cos(lm, g["s0"])
            v = Ldr * cos / (g["l_opt"] * g["v_max"])
            y, _ = self._curves(torch.cat((lm, lm, v), -1), self._rows_rigid)
            fl, fp, fv = y.split(len(ri), -1)
            fiber = a * fl * fv + fp + g["fiber_damping"] * v
            out = out.index_copy(-1, ri, -g["f_max"] * (cos * fiber).clamp(min=0.0))
        return out

    # ------------------------------------------------------------------ dynamics
    def _residual(self, lm: torch.Tensor, lm_old: torch.Tensor, lmt: torch.Tensor, act: torch.Tensor,
                  vscale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """Backward-Euler residual ``cos F_fiber - f_T`` and its slope in ``lm`` (``em._fiber_residual``)."""
        v = (lm - lm_old) * vscale
        cos = (1.0 - self.s0 * self.s0 / (lm * lm)).clamp(min=0.0).sqrt()
        cos_safe = cos.clamp(min=1e-6)
        lt = (lmt - lm * cos * self.l_opt) / self.l_ts
        y, dy = self._curves(torch.cat((lm, lm, v, lt), -1), self._rows)
        fl, fp, fv, ft = y.split(self.num, -1)
        dfl, dfp, dfv, dft = dy.split(self.num, -1)
        afl = act * fl
        fiber = afl * fv + fp + self.beta * v
        d_fiber = act * dfl * fv + afl * dfv * vscale + dfp + self.beta * vscale
        d_cos = self.s0 * self.s0 / (lm**3 * cos_safe)
        return cos * fiber - ft, d_cos * fiber + cos * d_fiber + dft * (self.l_opt / self.l_ts) / cos_safe

    def step(self, fib: torch.Tensor, L0: torch.Tensor, Ld0: torch.Tensor, L1: torch.Tensor, Ld1: torch.Tensor,
             acts: list[torch.Tensor]) -> torch.Tensor:  # fmt: skip
        """Fiber lengths after one control step.

        Args:
            fib: Fiber lengths at the start, ``(..., nf)``.
            L0: Muscle-tendon lengths at the start (m).
            Ld0: Their velocities (m/s).
            L1: Muscle-tendon lengths at the end.
            Ld1: Their velocities.
            acts: The compliant muscles' activations at the ``decimation + 1`` physics-step boundaries.

        Returns:
            The fiber lengths at the end of the step.
        """
        n, dt = self.decimation, self.dt
        T = n * dt
        h = dt / self.substeps
        vscale = 1.0 / (h * self.v_max)
        lm = torch.maximum(fib, self.lm_min)
        for j in range(n):
            s = j / n  # cubic Hermite path of the muscle-tendon length through both states
            s2, s3 = s * s, s * s * s
            lmt_j = (2 * s3 - 3 * s2 + 1) * L0 + (s3 - 2 * s2 + s) * T * Ld0 + (3 * s2 - 2 * s3) * L1 + (s3 - s2) * T * Ld1
            vmt_j = (6 * s2 - 6 * s) / T * (L0 - L1) + (3 * s2 - 4 * s + 1) * Ld0 + (3 * s2 - 2 * s) * Ld1
            a_j, a_dot = acts[j], (acts[j + 1] - acts[j]) / dt
            for k in range(self.substeps):
                tk = (k + 1) * h
                lmt, act = lmt_j + tk * vmt_j, a_j + tk * a_dot
                along = lmt.clamp(min=0.0) / self.l_opt
                hi = torch.maximum((along * along + self.s0 * self.s0).sqrt(), self.lm_min)
                with torch.no_grad():
                    guess, old, lmt_d, act_d = lm.detach(), lm.detach(), lmt.detach(), act.detach()
                    for _ in range(self.newton):
                        r, dr = self._residual(guess, old, lmt_d, act_d, vscale)
                        guess = torch.minimum(torch.maximum(guess - r / _nonzero(dr), self.lm_min), hi.detach())
                r, dr = self._residual(guess, lm, lmt, act, vscale)
                lm = torch.minimum(torch.maximum(guess - r / _nonzero(dr.detach()), self.lm_min), hi)
        return lm

    def mirror_perm(self, muscle_perm: torch.Tensor) -> torch.Tensor:
        """The left-right permutation of the fiber state from the muscles' (actuator order).

        Raises:
            ValueError: If the compliant muscles do not pair up left and right.
        """
        cols = torch.as_tensor(self.cols, device=muscle_perm.device)
        pos = torch.full((len(muscle_perm),), -1, dtype=torch.long, device=muscle_perm.device)
        pos[cols] = torch.arange(self.num, device=muscle_perm.device)
        perm = pos[muscle_perm[cols]]
        if (perm < 0).any():
            raise ValueError("mirror: the compliant elastic muscles do not pair up left and right")
        return perm


def _nonzero(x: torch.Tensor) -> torch.Tensor:
    """``x`` with magnitudes below 1e-12 replaced by 1e-12 (the simulator's Newton guard)."""
    return torch.where(x.abs() > 1e-12, x, torch.full_like(x, 1e-12))
