"""Calibrate the smeared drums' blend weight w(θ) against a reference worth curve (OpenMC).

The diffusion layout blends each drum's absorber between an inner and an outer half-ring with a
weight w (:func:`~reactorcore.neutronics.layout.drum_weight`). The reactivity depends on θ only
through w, so the reference worth curve can be matched exactly at the reference angles:

1. **Reference worth fractions.** F(θ) = (ρ(θ) − ρ(0°)) / (ρ(180°) − ρ(0°)) from the reference
   k(θ), e.g. full OpenMC with explicit drums at a few angles.
2. **Inversion.** For each angle, find the cosine-blend angle θ' at which the diffusion model's own
   fraction G(θ') equals F(θ) (Brent's method), and set w(θ) = (1 − cos θ')/2.

The result reproduces the *shape* of the reference curve. The end points are unchanged, so the
total worth (ρ(180°) − ρ(0°)) keeps its diffusion value: that error is reported, not tuned.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from scipy.optimize import brentq

from reactorcore.model.design import DrumWeightCurve
from reactorcore.neutronics.layout import drum_weight
from reactorcore.neutronics.model import CoreNeutronics, Temperatures

__all__ = ["DrumCurveCalibration"]


def _rho(k: float) -> float:
    return (k - 1.0) / k


class DrumCurveCalibration:
    """Fits a :class:`DrumWeightCurve` for one design and one temperature state.

    Parameters
    ----------
    model : CoreNeutronics
        The diffusion model of the design, **with the cosine blend** (no weight curve).
    temperatures : dict
        Material temperatures, the same as the reference run's [K].
    """

    def __init__(self, model: CoreNeutronics, temperatures: Temperatures) -> None:
        if model.layout.drum_curve is not None:
            raise ValueError("calibrate on the cosine blend: remove drums.weight_curve first")
        self.model = model
        self.temperatures = temperatures
        self._cache: dict[float, float] = {}

    @staticmethod
    def worth_fractions(k: Mapping[float, float]) -> dict[float, float]:
        """F(θ) from k at angles that include 0° and 180°."""
        if 0.0 not in k or 180.0 not in k:
            raise ValueError("worth fractions need k at 0° and 180°")
        r0, r180 = _rho(k[0.0]), _rho(k[180.0])
        return {t: (_rho(v) - r0) / (r180 - r0) for t, v in sorted(k.items())}

    def _diffusion_fraction(self, theta_deg: float) -> float:
        if theta_deg not in self._cache:
            self._cache[theta_deg] = _rho(self.model.solve(theta_deg, self.temperatures).k)
        r0 = self._cache.get(0.0)
        r180 = self._cache.get(180.0)
        assert r0 is not None and r180 is not None
        return (self._cache[theta_deg] - r0) / (r180 - r0)

    def fit(self, k_reference: Mapping[float, float], source: str) -> DrumWeightCurve:
        """Weight curve at the reference angles that reproduces their worth fractions."""
        target = self.worth_fractions(k_reference)
        for end in (0.0, 180.0):
            self._cache[end] = _rho(self.model.solve(end, self.temperatures).k)
        weights = []
        for theta, F in target.items():
            if theta in (0.0, 180.0):
                weights.append(drum_weight(theta))
                continue
            F = min(max(F, 0.0), 1.0)
            theta_eq = brentq(lambda t, F=F: self._diffusion_fraction(t) - F, 0.0, 180.0, xtol=1e-6)
            weights.append(0.5 * (1.0 - math.cos(math.radians(theta_eq))))
        w = np.maximum.accumulate(np.clip(weights, 0.0, 1.0))  # monotone despite MC noise
        w[0], w[-1] = 0.0, 1.0
        return DrumWeightCurve(tuple(target), tuple(float(x) for x in w), source)
