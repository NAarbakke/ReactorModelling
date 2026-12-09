"""Flow split between parallel channels that share an inlet and an exit plenum.

Every channel i starts at the same inlet-plenum total pressure and ends at the same exit-plenum
static pressure P (plan issue 4). Given its mass flux G_i, a channel reaches the exit plenum at
p_i(G_i), and p_i depends on G_i only. The unknowns are G (one per channel) and P:

    r_i = p_i(G_i) − P = 0           for every channel
    Σ w_i G_i = ṁ                    mass balance, w_i = channel count × channel flow area

A channel with w_i = 0 (the hot channel) takes the common pressure drop but is left out of the mass
balance.

Newton's method with the exact diagonal Jacobian d_i = ∂p_i/∂G_i (forward difference) gives a
bordered linear system with the closed-form solution

    δP   = (S + Σ w_i r_i / d_i) / Σ (w_i / d_i),     S = ṁ − Σ w_i G_i
    δG_i = (δP − r_i) / d_i

The base and perturbed evaluations go to the channel model in one batch. When a trial point chokes
a channel (p_i is NaN) or makes a flux non-positive, the step is halved.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

__all__ = ["FlowSplitSolution", "FlowSplitSolver"]

FloatArray = npt.NDArray[np.float64]

#: Maps mass fluxes G (shape (..., n)) to exit-plenum pressures [Pa] of the same shape (NaN
#: where a channel chokes).
ExitPressureFunction = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True)
class FlowSplitSolution:
    """Result of the flow split.

    Attributes
    ----------
    G : ndarray
        Mass flux per channel [kg/(m²·s)].
    p_plenum : float
        Common exit-plenum static pressure [Pa].
    converged : bool
    choked : bool
        True if the starting point already choked a channel (the split cannot be solved).
    iterations : int
    n_backtracks : int
        Number of step halvings.
    residual_history : list of float
        max |r_i| / p_scale after each iteration.
    """

    G: FloatArray
    p_plenum: float
    converged: bool
    choked: bool
    iterations: int
    n_backtracks: int = 0
    residual_history: list[float] = field(default_factory=list)


class FlowSplitSolver:
    """Bordered Newton solve for the channel mass fluxes and the exit-plenum pressure.

    Parameters
    ----------
    weights : array_like
        w_i = number of channels × flow area of one channel [m²]. Zero for a channel outside the
        mass balance.
    mdot : float
        Total mass flow through the channels with w_i > 0 [kg/s].
    p_scale : float
        Pressure scale for the convergence test [Pa] (the inlet total pressure).
    tol : float
        Convergence on max |p_i − P| / p_scale.
    max_iter : int
    rel_step : float
        Relative forward-difference step for ∂p_i/∂G_i.
    """

    MAX_HALVINGS = 30

    def __init__(
        self,
        weights: npt.ArrayLike,
        mdot: float,
        p_scale: float,
        tol: float = 1e-10,
        max_iter: int = 50,
        rel_step: float = 1e-6,
    ) -> None:
        self.w = np.asarray(weights, dtype=np.float64)
        self.mdot = mdot
        self.p_scale = p_scale
        self.tol = tol
        self.max_iter = max_iter
        self.rel_step = rel_step

    def initial_guess(self) -> FloatArray:
        """Uniform mass flux in every channel."""
        return np.full(self.w.shape, self.mdot / float(np.sum(self.w)))

    def solve(
        self, exit_pressure: ExitPressureFunction, G0: npt.ArrayLike | None = None
    ) -> FlowSplitSolution:
        """Solve the split. ``G0`` (e.g. a previous solution) is used as given if supplied."""
        G = self.initial_guess() if G0 is None else np.asarray(G0, dtype=np.float64).copy()
        p, dpdG = self._evaluate(exit_pressure, G)
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(dpdG))):
            return FlowSplitSolution(G, float("nan"), converged=False, choked=True, iterations=0)
        P = float(np.sum(self.w * p) / np.sum(self.w))  # flow-area-weighted start value
        history: list[float] = []
        n_backtracks = 0
        for iteration in range(1, self.max_iter + 1):
            r = p - P
            S = self.mdot - float(np.sum(self.w * G))
            dP = (S + float(np.sum(self.w * r / dpdG))) / float(np.sum(self.w / dpdG))
            dG = (dP - r) / dpdG
            step = 1.0
            for _ in range(self.MAX_HALVINGS):
                G_try = G + step * dG
                if np.all(G_try > 0):
                    p_try, dpdG_try = self._evaluate(exit_pressure, G_try)
                    if np.all(np.isfinite(p_try)) and np.all(np.isfinite(dpdG_try)):
                        break
                step *= 0.5
                n_backtracks += 1
            else:
                return FlowSplitSolution(G, P, False, False, iteration, n_backtracks, history)
            G, p, dpdG = G_try, p_try, dpdG_try
            P += step * dP
            history.append(float(np.max(np.abs(p - P))) / self.p_scale)
            if history[-1] < self.tol and step == 1.0:
                return FlowSplitSolution(G, P, True, False, iteration, n_backtracks, history)
        return FlowSplitSolution(G, P, False, False, self.max_iter, n_backtracks, history)

    def _evaluate(
        self, exit_pressure: ExitPressureFunction, G: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """p(G) and the diagonal derivative ∂p/∂G, in one batched call."""
        dG = self.rel_step * G
        both = exit_pressure(np.stack([G, G + dG]))
        p, p_pert = both[0], both[1]
        return p, (p_pert - p) / dG
