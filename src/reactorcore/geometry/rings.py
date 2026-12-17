"""Radial partition of the channelled region into thermal-hydraulic rings.

The ring count is fixed within a run, which keeps results smooth for the outer solvers.
Non-round cores use the equivalent-area radius, with a warning raised by the caller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = ["RingPartition"]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class RingPartition:
    """Concentric rings with edges ``r_edges`` [m], innermost first.

    Attributes
    ----------
    r_edges : ndarray, shape (n_rings + 1,)
        Ring boundary radii [m], from 0 (or the shaft radius) to R.
    """

    r_edges: FloatArray

    @classmethod
    def equal_area(cls, R: float, n_rings: int, R_inner: float = 0.0) -> RingPartition:
        """Rings of equal area over a disc of radius ``R`` [m], or over R_inner < r < R."""
        x0 = (R_inner / R) ** 2
        return cls(R * np.sqrt(np.linspace(x0, 1.0, n_rings + 1)))

    @property
    def n_rings(self) -> int:
        return len(self.r_edges) - 1

    @property
    def R(self) -> float:
        """Outer radius of the partition [m]."""
        return float(self.r_edges[-1])

    @property
    def areas(self) -> FloatArray:
        """Ring areas [m²]."""
        return np.asarray(math.pi * np.diff(self.r_edges**2), dtype=np.float64)

    @property
    def r_centroid(self) -> FloatArray:
        """Area-weighted mean radius of each ring [m]: (2/3)(r2³ − r1³)/(r2² − r1²)."""
        r1, r2 = self.r_edges[:-1], self.r_edges[1:]
        return np.asarray(2.0 / 3.0 * (r2**3 - r1**3) / (r2**2 - r1**2), dtype=np.float64)
