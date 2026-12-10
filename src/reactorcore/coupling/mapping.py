"""Mapping between the neutronics R-Z mesh and the thermal-hydraulic rings and axial nodes.

The two discretisations differ: the neutronics has ~40 radial cells over the core plus the
reflectors, the thermal-hydraulics a few equal-area rings over the channelled radius R_ch and its
own axial nodes. Both cover the fuel, 0 < r < R_ch and 0 < z < L, so the overlaps are exact:

* **power (neutronics → rings), conservative.** q''' is piecewise constant on the neutronics
  cells. A ring's power in a neutronics row is Σ_j A(ring ∩ cell j) Δz q'''_j, with the annulus
  overlap areas A computed exactly. The per-channel linear power is interpolated from the row
  centres to the thermal-hydraulic nodes, then rescaled per ring so that
  n_channels · ∫ q' dz (by the channel solver's trapezoid rule) equals the ring's exact power.
  Every ring, and so the total, is conserved to round-off.
* **temperatures (rings → neutronics), volume average.** A fuel cell's temperature is the average
  of the ring temperatures over its volume: overlap-area weights in r, and the exact mean of the
  piecewise-linear nodal profile over the cell's height in z.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy.integrate import trapezoid

from reactorcore.geometry.rings import RingPartition
from reactorcore.neutronics.layout import CoreNeutronicsLayout
from reactorcore.th.power_shape import RingPowerMap

__all__ = ["NeutronicsPowerShape", "RingTemperatureMap", "overlap_areas"]

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


def overlap_areas(a_edges: npt.ArrayLike, b_edges: npt.ArrayLike) -> FloatArray:
    """Area of the intersection of every annulus of ``a`` with every annulus of ``b`` [m²].

    Shape (len(a) − 1, len(b) − 1).
    """
    a = np.asarray(a_edges, dtype=np.float64)
    b = np.asarray(b_edges, dtype=np.float64)
    lo = np.maximum(a[:-1, None], b[None, :-1])
    hi = np.minimum(a[1:, None], b[None, 1:])
    return np.asarray(math.pi * np.maximum(hi**2 - lo**2, 0.0) * (hi > lo), dtype=np.float64)


def _row_means(z_nodes: FloatArray, values: FloatArray, z0: float, z1: float) -> FloatArray:
    """Exact mean of piecewise-linear nodal profiles (rows of ``values``) over [z0, z1]."""
    inside = z_nodes[(z_nodes > z0) & (z_nodes < z1)]
    zs = np.concatenate(([z0], inside, [z1]))
    samples = np.array([np.interp(zs, z_nodes, row) for row in values])
    return np.asarray(trapezoid(samples, zs, axis=1) / (z1 - z0), dtype=np.float64)


class NeutronicsPowerShape:
    """A fission power shape on the neutronics mesh, usable wherever the thermal-hydraulics takes
    a :class:`~reactorcore.th.power_shape.PowerDistribution`.

    Parameters
    ----------
    r_edges, z_edges : ndarray
        Neutronics mesh edges [m]; z from the start of the active length.
    q : ndarray, shape (nz, nr)
        Fission power density shape (any normalisation); zero outside the fuel.
    """

    def __init__(self, r_edges: FloatArray, z_edges: FloatArray, q: FloatArray) -> None:
        self.r_edges = np.asarray(r_edges, dtype=np.float64)
        self.z_edges = np.asarray(z_edges, dtype=np.float64)
        self.q = np.asarray(q, dtype=np.float64)
        self.dz = np.diff(self.z_edges)
        self.area = math.pi * np.diff(self.r_edges**2)
        self.volume = np.outer(self.dz, self.area)
        self.rows = np.nonzero(np.any(self.q > 0, axis=1))[0]
        self.cols = np.nonzero(np.any(self.q > 0, axis=0))[0]
        if self.rows.size == 0:
            raise ValueError("power shape has no fission power")

    @classmethod
    def from_cells(
        cls, r_edges: FloatArray, z_edges: FloatArray, q: FloatArray, fuel: BoolArray
    ) -> NeutronicsPowerShape:
        return cls(r_edges, z_edges, np.where(fuel, q, 0.0))

    def _scale(self, P_fuel: float) -> float:
        """Factor turning the shape into W/m³ for a fuel power ``P_fuel`` [W]."""
        return P_fuel / float(np.sum(self.q * self.volume))

    @property
    def peaking_radial(self) -> float:
        """Peak / average of the axially integrated power per unit area over the fuel radius."""
        per_area = np.sum(self.q * self.dz[:, None], axis=0)[self.cols]
        avg = float(np.sum(per_area * self.area[self.cols]) / np.sum(self.area[self.cols]))
        return float(np.max(per_area) / avg)

    @property
    def peaking_axial(self) -> float:
        """Peak / average of the radially integrated power per unit length over the fuel length."""
        per_length = np.sum(self.q * self.area[None, :], axis=1)[self.rows]
        avg = float(np.sum(per_length * self.dz[self.rows]) / np.sum(self.dz[self.rows]))
        return float(np.max(per_length) / avg)

    @property
    def peaking_total(self) -> float:
        """Peak cell / fuel-average power density."""
        fuel = self.q > 0
        return float(np.max(self.q) * np.sum(self.volume[fuel]) / np.sum(self.q * self.volume))

    def map_to_rings(
        self, rings: RingPartition, cell_area: float, z: FloatArray, P_fuel: float
    ) -> RingPowerMap:
        """Per-channel linear powers [W/m] that conserve every ring's power exactly."""
        s = self._scale(P_fuel)
        W = overlap_areas(rings.r_edges, self.r_edges)  # (n_rings, nr)
        rows = self.rows
        zc = 0.5 * (self.z_edges[rows] + self.z_edges[rows + 1])
        ring_P = s * (self.q @ W.T) * self.dz[:, None]  # (nz, n_rings), W
        n_channels = rings.areas / cell_area
        # per-channel linear power in each row: cell area × ring-mean q'''
        lin_rows = cell_area * s * (self.q[rows] @ W.T) / rings.areas[None, :]
        q_lin = np.empty((rings.n_rings, z.size))
        correction = np.ones(rings.n_rings)
        for i in range(rings.n_rings):
            raw = np.interp(z, zc, lin_rows[:, i])
            integral = n_channels[i] * float(trapezoid(raw, z))
            target = float(np.sum(ring_P[:, i]))
            correction[i] = target / integral if integral > 0 else 0.0
            q_lin[i] = raw * correction[i]

        j = int(np.unravel_index(int(np.argmax(self.q)), self.q.shape)[1])
        r_hot = 0.5 * (self.r_edges[j] + self.r_edges[j + 1])
        ring = int(min(np.searchsorted(rings.r_edges, r_hot, side="right") - 1, rings.n_rings - 1))
        hot = cell_area * s * np.interp(z, zc, self.q[rows, j]) * correction[ring]
        return RingPowerMap(z=z, q_lin_rings=q_lin, q_lin_hot=hot, r_hot=float(r_hot))

    def density(self, r: FloatArray, z: FloatArray, P_fuel: float) -> FloatArray:
        """q''' [W/m³] at points (cell values), shape (n_r, n_z)."""
        ir = np.clip(np.searchsorted(self.r_edges, r, side="right") - 1, 0, self.q.shape[1] - 1)
        iz = np.clip(np.searchsorted(self.z_edges, z, side="right") - 1, 0, self.q.shape[0] - 1)
        return np.asarray(self._scale(P_fuel) * self.q[np.ix_(iz, ir)].T, dtype=np.float64)


class RingTemperatureMap:
    """Volume averages of ring temperature profiles over the neutronics fuel cells."""

    def __init__(self, layout: CoreNeutronicsLayout, rings: RingPartition) -> None:
        self.layout = layout
        self.rings = rings
        W = overlap_areas(rings.r_edges, layout.mesh.r_edges)  # (n_rings, nr)
        total = W.sum(axis=0)
        self.weights = np.divide(W, total, out=np.zeros_like(W), where=total > 0)
        self.fuel = layout.fuel_cells

    def row_means(self, z: FloatArray, T_rings: FloatArray) -> FloatArray:
        """Mean of each ring profile over the height of every fuelled mesh row, (nz, n_rings).

        NaN in rows outside the active length.
        """
        ze = self.layout.mesh.z_edges
        out = np.full((self.layout.mesh.nz, T_rings.shape[0]), np.nan)
        for iz in np.nonzero(self.fuel.any(axis=1))[0].tolist():
            out[iz] = _row_means(z, T_rings, float(ze[iz]), float(ze[iz + 1]))
        return out

    def to_cells(self, z: FloatArray, T_rings: FloatArray) -> FloatArray:
        """Ring profiles ``T_rings`` (n_rings, n_z) at nodes ``z`` → (nz, nr); NaN off the fuel."""
        cells = self.row_means(z, T_rings) @ self.weights
        return np.where(self.fuel, cells, np.nan)
