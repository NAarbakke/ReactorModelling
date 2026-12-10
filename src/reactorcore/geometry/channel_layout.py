"""Explicit channel positions: every channel centre of the lattice that fits in the core.

The smeared models only need the unit cell; the explicit positions are used by the schematic and
by the OpenMC model built for cross-section generation and verification.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from reactorcore.model.shapes import Rectangular, Round, Square

FloatArray = npt.NDArray[np.float64]


class HexChannelLayout:
    """Channel centres on a square or hexagonal lattice, clipped to the channelled region.

    Parameters
    ----------
    pitch : float
        Centre-to-centre distance [m].
    lattice : {"hex", "square"}
    """

    def __init__(self, pitch: float, lattice: str = "hex") -> None:
        self.pitch = pitch
        self.lattice = lattice

    def _grid(self, half_width: float, half_height: float) -> FloatArray:
        p = self.pitch
        dy = p * math.sqrt(3.0) / 2.0 if self.lattice == "hex" else p
        n_rows = int(half_height / dy) + 1
        n_cols = int(half_width / p) + 2
        points = []
        for j in range(-n_rows, n_rows + 1):
            shift = 0.5 * p if (self.lattice == "hex" and j % 2) else 0.0
            x = np.arange(-n_cols, n_cols + 1) * p + shift
            points.append(np.column_stack([x, np.full(x.size, j * dy)]))
        return np.vstack(points)

    def points_in(
        self, shape: Round | Square | Rectangular, border: float, d_channel: float
    ) -> FloatArray:
        """Centres [m] of every channel that fits wholly inside the shape minus its border."""
        r = d_channel / 2.0
        if isinstance(shape, Round):
            R = shape.D / 2.0 - border
            xy = self._grid(R, R)
            return xy[np.hypot(xy[:, 0], xy[:, 1]) + r <= R + 1e-12]
        W, H = (shape.side, shape.side) if isinstance(shape, Square) else (shape.W, shape.H)
        hw, hh = W / 2.0 - border, H / 2.0 - border
        xy = self._grid(hw, hh)
        return xy[(np.abs(xy[:, 0]) + r <= hw + 1e-12) & (np.abs(xy[:, 1]) + r <= hh + 1e-12)]
