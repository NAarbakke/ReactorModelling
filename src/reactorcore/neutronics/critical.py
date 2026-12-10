"""Critical search on the common drum angle, and reactivity bookkeeping.

k(θ) increases with θ (absorber turned away from the core). The search:

1. Solve at θ = 180° (absorber out): k_max. If k_max < k_target the core cannot be made critical:
   outcome ``"insufficient_reactivity"``.
2. Solve at θ = 0° (absorber in): k_min. If k_min > k_target the drums cannot hold the core
   subcritical: outcome ``"cannot_shut_down"``. The critical angle is then not defined.
3. Otherwise Brent's method on k(θ) − k_target, each solve warm-started from the nearest previous
   flux, to ``xtol_deg``.

Reported (pcm = 1e-5):

* hot excess reactivity ρ(180°) = (k_max − 1)/k_max,
* shutdown margin −ρ(0°) = (1 − k_min)/k_min (positive when subcritical),
* drum worth ρ(180°) − ρ(0°).

Physical outcomes are returned, never raised (spec).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import brentq

from reactorcore.errors import ModelWarning
from reactorcore.neutronics.model import CoreNeutronics, NeutronicsSolution, Temperatures

__all__ = ["CriticalSearch", "CriticalSearchResult"]

Outcome = Literal["critical", "insufficient_reactivity", "cannot_shut_down"]


@dataclass(frozen=True)
class CriticalSearchResult:
    """Outcome of a drum critical search.

    Attributes
    ----------
    outcome : {"critical", "insufficient_reactivity", "cannot_shut_down"}
    theta_deg : float or None
        Critical angle; None unless ``outcome == "critical"``.
    solution : NeutronicsSolution
        At the critical angle, or at the limiting angle (180° or 0°) otherwise.
    k_min, k_max : float
        k at θ = 0° and 180°.
    evaluations : int
        Number of eigenvalue solves.
    """

    outcome: Outcome
    theta_deg: float | None
    solution: NeutronicsSolution
    k_min: float
    k_max: float
    evaluations: int
    warnings: list[ModelWarning] = field(default_factory=list)

    @property
    def is_critical(self) -> bool:
        return self.outcome == "critical"

    @property
    def excess_reactivity(self) -> float:
        """Hot excess reactivity, absorber facing out [Δk/k]."""
        return (self.k_max - 1.0) / self.k_max

    @property
    def shutdown_margin(self) -> float:
        """Shutdown margin, absorber facing the core [Δk/k]; positive when subcritical."""
        return (1.0 - self.k_min) / self.k_min

    @property
    def drum_worth(self) -> float:
        """ρ(180°) − ρ(0°) [Δk/k]."""
        return (self.k_max - 1.0) / self.k_max - (self.k_min - 1.0) / self.k_min

    @property
    def reason(self) -> str:
        if self.outcome == "insufficient_reactivity":
            return f"not enough reactivity: k = {self.k_max:.5f} < 1 with the absorber facing out"
        if self.outcome == "cannot_shut_down":
            return (
                f"not enough shutdown margin: k = {self.k_min:.5f} > 1 "
                "with the absorber facing the core"
            )
        return f"critical at θ = {self.theta_deg:.3f}°"


class CriticalSearch:
    """Brent search on the drum angle for k = ``k_target``.

    Parameters
    ----------
    model : CoreNeutronics
    xtol_deg : float
        Angle tolerance [deg].
    """

    def __init__(self, model: CoreNeutronics, xtol_deg: float = 1e-4) -> None:
        if model.design.drums is None:
            raise ValueError("critical search needs control drums in the design")
        self.model = model
        self.xtol_deg = xtol_deg

    def solve(
        self,
        temperatures: Temperatures,
        density_factors: Mapping[str, float | np.ndarray] | None = None,
        k_target: float = 1.0,
        warm_start: NeutronicsSolution | None = None,
    ) -> CriticalSearchResult:
        cache: dict[float, NeutronicsSolution] = {}

        def run(theta: float) -> NeutronicsSolution:
            if theta in cache:
                return cache[theta]
            nearest = (
                min(cache.values(), key=lambda s: abs(s.theta_deg - theta)) if cache else warm_start
            )
            sol = self.model.solve(
                theta, temperatures, density_factors, warm_start=nearest, tol_k=1e-8
            )
            cache[theta] = sol
            return sol

        hi = run(180.0)
        lo = run(0.0)
        warnings = list(hi.warnings)
        if hi.k < k_target:
            return CriticalSearchResult(
                "insufficient_reactivity", None, hi, lo.k, hi.k, len(cache), warnings
            )
        if lo.k > k_target:
            return CriticalSearchResult(
                "cannot_shut_down", None, lo, lo.k, hi.k, len(cache), warnings
            )
        theta = float(brentq(lambda t: run(t).k - k_target, 0.0, 180.0, xtol=self.xtol_deg))
        sol = run(theta)
        return CriticalSearchResult(
            "critical", theta, sol, lo.k, hi.k, len(cache), warnings + sol.warnings
        )
