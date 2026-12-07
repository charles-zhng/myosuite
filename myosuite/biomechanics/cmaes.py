# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Batched (μ/μ_w, λ)-CMA-ES and sep-CMA-ES in PyTorch.

The update equations and default strategy parameters are those of Hansen N. (2016)
"The CMA Evolution Strategy: A Tutorial", arXiv:1604.00772 (Table 1 and Eqs. 39-47 of
the v2 text), with positive recombination weights only (no active update). The
separable variant restricts the covariance to its diagonal and multiplies the
learning rates ``c_1`` and ``c_μ`` by ``(n + 2) / 3``, as in Ros R., Hansen N. (2008)
"A simple modification in CMA-ES achieving linear time and space complexity",
PPSN X, LNCS 5199:296-305.

The whole population is evaluated in one call of the objective, so a GPU objective
sees a ``(λ, n)`` batch. Box bounds are handled by evaluating the objective at the
sample mirrored into the box while the strategy keeps the unbounded sample (a
genotype/phenotype split, like pycma's ``BoundTransform``). Restarts double the
population (IPOP-CMA-ES, Auger A., Hansen N. (2005) CEC 2005:1769-1776).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

Objective = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class CMAESConfig:
    """Strategy settings; ``None`` takes the tutorial default.

    Attributes:
        popsize: Population size λ (default ``4 + floor(3 ln n)``).
        sigma0: Initial step size, in units of the parameters.
        max_evals: Evaluation budget over all restarts.
        max_iters: Iteration budget per run (``None``: unlimited).
        ftarget: Stop when the best value is at or below this.
        tol_fun: Stop when the best values of the last ``10 + 30 n / λ``
            iterations and the current population span less than this.
        tol_x: Stop when ``σ · max(sqrt(diag C), |p_c|)`` falls below this.
        max_condition: Stop when the covariance condition number exceeds this.
        separable: Use sep-CMA-ES (diagonal covariance).
        restarts: IPOP restarts after a run stops on a tolerance, each with twice
            the previous population.
        lower: Lower bounds (scalar or ``(n,)``); ``None`` for unbounded.
        upper: Upper bounds (scalar or ``(n,)``); ``None`` for unbounded.
        seed: Seed of the sampling generator.
        dtype: Floating-point type of the strategy state.
        device: Torch device of the strategy state and the samples.
    """

    popsize: int | None = None
    sigma0: float = 0.3
    max_evals: int = 100_000
    max_iters: int | None = None
    ftarget: float = -math.inf
    tol_fun: float = 1e-12
    tol_x: float = 1e-12
    max_condition: float = 1e14
    separable: bool = False
    restarts: int = 0
    lower: float | tuple[float, ...] | None = None
    upper: float | tuple[float, ...] | None = None
    seed: int = 0
    dtype: torch.dtype = torch.float64
    device: str | torch.device = "cpu"


@dataclass
class CMAESTrace:
    """Per-iteration log of a run (lists of equal length).

    Attributes:
        evals: Cumulative evaluations after the iteration.
        best: Best objective value so far.
        median: Median objective value of the population.
        sigma: Step size after the update.
        axis_ratio: ``sqrt(max eig C / min eig C)`` after the update.
        restart: Index of the run the iteration belongs to.
    """

    evals: list[int] = field(default_factory=list)
    best: list[float] = field(default_factory=list)
    median: list[float] = field(default_factory=list)
    sigma: list[float] = field(default_factory=list)
    axis_ratio: list[float] = field(default_factory=list)
    restart: list[int] = field(default_factory=list)


@dataclass
class CMAESResult:
    """Outcome of :func:`minimize`.

    Attributes:
        x: Best point found (inside the bounds), ``(n,)``.
        f: Its objective value.
        evals: Evaluations used.
        iterations: Iterations over all runs.
        stop: Reason the last run stopped.
        mean: Final distribution mean (mirrored into the bounds), ``(n,)``.
        sigma: Final step size.
        cov: Final covariance ``C`` (``(n, n)``; diagonal matrix for sep-CMA-ES).
        trace: Per-iteration log.
    """

    x: torch.Tensor
    f: float
    evals: int
    iterations: int
    stop: str
    mean: torch.Tensor
    sigma: float
    cov: torch.Tensor
    trace: CMAESTrace


def default_popsize(n: int) -> int:
    """Tutorial default population size ``4 + floor(3 ln n)``."""
    return 4 + int(math.floor(3.0 * math.log(n)))


def mirror(x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """Reflect *x* into ``[lower, upper]`` (periodic mirroring at both bounds)."""
    width = upper - lower
    y = torch.remainder(x - lower, 2.0 * width)
    return lower + torch.where(y > width, 2.0 * width - y, y)


class CMAES:
    """One (μ/μ_w, λ)-CMA-ES run with the tutorial's default parameters.

    Use :meth:`ask` and :meth:`tell`, or :func:`minimize` for the whole loop.
    """

    def __init__(
        self,
        x0: torch.Tensor,
        sigma0: float,
        *,
        popsize: int | None = None,
        separable: bool = False,
        generator: torch.Generator | None = None,
    ) -> None:
        """Initialise the strategy at mean *x0* with step size *sigma0*.

        Args:
            x0: Initial mean ``(n,)``; its dtype and device set the state's.
            sigma0: Initial step size (> 0).
            popsize: λ; ``None`` takes :func:`default_popsize`.
            separable: Diagonal covariance (sep-CMA-ES).
            generator: Random generator on ``x0.device``.
        """
        if x0.ndim != 1 or x0.numel() < 1:
            raise ValueError("x0 must be a non-empty 1-D tensor")
        if not sigma0 > 0:
            raise ValueError("sigma0 must be positive")
        n = x0.numel()
        dt, dev = x0.dtype, x0.device
        self.n, self.separable, self.generator = n, separable, generator
        lam = default_popsize(n) if popsize is None else int(popsize)
        if lam < 2:
            raise ValueError("popsize must be at least 2")
        mu = lam // 2
        w = math.log((lam + 1) / 2) - torch.log(
            torch.arange(1, mu + 1, dtype=dt, device=dev)
        )
        w = w / w.sum()
        mueff = float(1.0 / (w**2).sum())
        self.lam, self.mu, self.weights, self.mueff = lam, mu, w, mueff
        # Tutorial Table 1 (positive weights; alpha_cov = 2, c_m = 1).
        self.cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        self.cs = (mueff + 2) / (n + mueff + 5)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
        self.cmu = min(
            1 - self.c1, 2.0 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff)
        )
        if separable:
            boost = (n + 2) / 3.0
            self.c1 = min(1.0, self.c1 * boost)
            self.cmu = min(1.0 - self.c1, self.cmu * boost)
        self.damps = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + self.cs
        self.chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.mean = x0.clone()
        self.sigma = float(sigma0)
        self.pc = torch.zeros(n, dtype=dt, device=dev)
        self.ps = torch.zeros(n, dtype=dt, device=dev)
        if separable:
            self.diag = torch.ones(n, dtype=dt, device=dev)
        else:
            self.C = torch.eye(n, dtype=dt, device=dev)
            self.B = torch.eye(n, dtype=dt, device=dev)
            self.D = torch.ones(n, dtype=dt, device=dev)
        self.generation = 0
        self._z: torch.Tensor | None = None

    def ask(self) -> torch.Tensor:
        """Sample λ candidates ``m + σ B D z`` as a ``(λ, n)`` tensor."""
        z = torch.randn(
            self.lam,
            self.n,
            dtype=self.mean.dtype,
            device=self.mean.device,
            generator=self.generator,
        )
        self._z = z
        return self.mean + self.sigma * self._bd(z)

    def _bd(self, z: torch.Tensor) -> torch.Tensor:
        if self.separable:
            return z * self.diag.sqrt()
        return (z * self.D) @ self.B.T

    def _inv_sqrt_c(self, y: torch.Tensor) -> torch.Tensor:
        if self.separable:
            return y / self.diag.sqrt()
        return self.B @ ((self.B.T @ y) / self.D)

    def tell(self, x: torch.Tensor, f: torch.Tensor) -> None:
        """Update the distribution from the candidates *x* and their values *f*.

        Args:
            x: ``(λ, n)`` candidates as returned by :meth:`ask`.
            f: ``(λ,)`` objective values (lower is better; NaN counts as +inf).
        """
        f = torch.nan_to_num(f.to(self.mean), nan=math.inf)
        order = torch.argsort(f)[: self.mu]
        y = (x[order] - self.mean) / self.sigma
        yw = self.weights @ y
        self.mean = self.mean + self.sigma * yw
        g = self.generation + 1
        self.ps = (1 - self.cs) * self.ps + math.sqrt(
            self.cs * (2 - self.cs) * self.mueff
        ) * self._inv_sqrt_c(yw)
        ps_norm = float(self.ps.norm())
        hsig = (
            ps_norm / math.sqrt(1 - (1 - self.cs) ** (2 * g))
            < (1.4 + 2 / (self.n + 1)) * self.chi_n
        )
        self.pc = (1 - self.cc) * self.pc + float(hsig) * math.sqrt(
            self.cc * (2 - self.cc) * self.mueff
        ) * yw
        dh = (1 - float(hsig)) * self.cc * (2 - self.cc)
        decay = 1 + self.c1 * dh - self.c1 - self.cmu
        if self.separable:
            self.diag = (
                decay * self.diag
                + self.c1 * self.pc**2
                + self.cmu * (self.weights @ y**2)
            )
        else:
            rank_mu = (y.T * self.weights) @ y
            C = (
                decay * self.C
                + self.c1 * torch.outer(self.pc, self.pc)
                + self.cmu * rank_mu
            )
            self.C = 0.5 * (C + C.T)
            evals, self.B = torch.linalg.eigh(self.C)
            self.D = evals.clamp_min(1e-300).sqrt()
        self.sigma *= math.exp(
            min(1.0, (self.cs / self.damps) * (ps_norm / self.chi_n - 1))
        )
        self.generation = g

    @property
    def cov(self) -> torch.Tensor:
        """The covariance matrix ``C`` (without ``σ²``)."""
        return torch.diag(self.diag) if self.separable else self.C

    @property
    def axis_ratio(self) -> float:
        """``sqrt(max eig C / min eig C)``."""
        ev = self.diag if self.separable else self.D**2
        return float((ev.max() / ev.min()).sqrt())

    def tol_x_value(self) -> float:
        """``σ · max(sqrt(diag C), |p_c|)``, the tutorial's TolX quantity."""
        d = self.diag if self.separable else torch.diagonal(self.C)
        return self.sigma * float(torch.maximum(d.sqrt(), self.pc.abs()).max())


def _bounds(
    value: float | tuple[float, ...] | None, n: int, fill: float, like: torch.Tensor
) -> torch.Tensor:
    if value is None:
        return torch.full((n,), fill, dtype=like.dtype, device=like.device)
    t = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    return t.expand(n).clone()


def minimize(
    fn: Objective, x0: torch.Tensor | list[float], config: CMAESConfig | None = None
) -> CMAESResult:
    """Minimise *fn* with CMA-ES (optionally sep-CMA-ES, bounds and IPOP restarts).

    Args:
        fn: Batched objective mapping ``(λ, n)`` candidates to ``(λ,)`` values.
        x0: Initial mean ``(n,)``; restarts start from it again.
        config: Strategy settings.

    Returns:
        The best point and the run log.
    """
    cfg = CMAESConfig() if config is None else config
    x0 = torch.as_tensor(x0, dtype=cfg.dtype, device=cfg.device).flatten()
    n = x0.numel()
    lo = _bounds(cfg.lower, n, -math.inf, x0)
    hi = _bounds(cfg.upper, n, math.inf, x0)
    if torch.any(lo >= hi):
        raise ValueError("lower bounds must be below upper bounds")
    bounded = bool(torch.isfinite(lo).all() and torch.isfinite(hi).all())
    if not bounded and (torch.isfinite(lo).any() or torch.isfinite(hi).any()):
        raise ValueError("give both finite lower and upper bounds, or neither")

    def phenotype(x: torch.Tensor) -> torch.Tensor:
        return mirror(x, lo, hi) if bounded else x

    gen = torch.Generator(device=x0.device)
    gen.manual_seed(cfg.seed)
    trace = CMAESTrace()
    best_x, best_f = phenotype(x0).clone(), math.inf
    evals = iterations = 0
    popsize = cfg.popsize
    stop = "max_evals"
    es: CMAES | None = None
    for run in range(cfg.restarts + 1):
        es = CMAES(
            x0, cfg.sigma0, popsize=popsize, separable=cfg.separable, generator=gen
        )
        hist_len = 10 + int(math.ceil(30 * n / es.lam))
        history: list[float] = []
        run_iters = 0
        stop = ""
        while not stop:
            x = es.ask()
            px = phenotype(x)
            f = torch.as_tensor(fn(px)).to(dtype=cfg.dtype, device=x0.device).flatten()
            if f.numel() != es.lam:
                raise ValueError(
                    f"objective returned {f.numel()} values for {es.lam} candidates"
                )
            evals += es.lam
            iterations += 1
            run_iters += 1
            k = int(torch.argmin(torch.nan_to_num(f, nan=math.inf)))
            if float(f[k]) < best_f:
                best_f, best_x = float(f[k]), px[k].clone()
            es.tell(x, f)
            history.append(float(f.min()))
            trace.evals.append(evals)
            trace.best.append(best_f)
            trace.median.append(float(torch.nanmedian(f)))
            trace.sigma.append(es.sigma)
            trace.axis_ratio.append(es.axis_ratio)
            trace.restart.append(run)
            recent = history[-hist_len:]
            if best_f <= cfg.ftarget:
                stop = "ftarget"
            elif evals >= cfg.max_evals:
                stop = "max_evals"
            elif cfg.max_iters is not None and run_iters >= cfg.max_iters:
                stop = "max_iters"
            elif (
                len(history) >= hist_len
                and max(max(recent), float(f.max())) - min(min(recent), float(f.min()))
                < cfg.tol_fun
            ):
                stop = "tol_fun"
            elif es.tol_x_value() < cfg.tol_x:
                stop = "tol_x"
            elif es.axis_ratio**2 > cfg.max_condition:
                stop = "condition"
            elif not math.isfinite(es.sigma) or es.sigma <= 0:
                stop = "sigma"
        if stop in ("ftarget", "max_evals", "max_iters"):
            break
        popsize = 2 * es.lam
    assert es is not None
    return CMAESResult(
        x=best_x,
        f=best_f,
        evals=evals,
        iterations=iterations,
        stop=stop,
        mean=phenotype(es.mean),
        sigma=es.sigma,
        cov=es.cov.clone(),
        trace=trace,
    )


__all__ = [
    "CMAES",
    "CMAESConfig",
    "CMAESResult",
    "CMAESTrace",
    "default_popsize",
    "minimize",
    "mirror",
]
