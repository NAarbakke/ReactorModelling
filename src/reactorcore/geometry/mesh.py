"""Structured finite-volume meshes for the diffusion solver.

A :class:`StructuredMesh` is a tensor product of cell edges in two directions, called ``r`` (first
index, radial or x) and ``z`` (second, axial or y). The coordinate system sets the cell volumes and
face areas:

* ``"cylindrical"``: R-Z. Volumes π(r₁² − r₀²)Δz, radial faces 2πrΔz, axial faces π(r₁² − r₀²).
* ``"cartesian"``: X-Y per unit depth. Volumes ΔxΔy, faces Δy and Δx.
* ``"spherical"``: 1-D in r only (one z cell, reflected). Volumes 4/3 π(r₁³ − r₀³), faces 4πr².

A 1-D problem is a mesh with one z cell whose z boundaries are reflective. Arrays over cells are
shaped ``(nz, nr)``: z rows, r columns, like an image of the R-Z plane.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from reactorcore.errors import InputError

__all__ = ["Coordinates", "StructuredMesh", "edges_for_zones"]

FloatArray = npt.NDArray[np.float64]
Coordinates = Literal["cylindrical", "cartesian", "spherical"]


def edges_for_zones(breaks: list[float], h_target: float, min_cells: int = 1) -> FloatArray:
    """Edges that include every break point, with cells no wider than ``h_target`` [m].

    Each zone between consecutive breaks is split into ``max(min_cells, ceil(width / h))`` equal
    cells. Zero-width zones are skipped.
    """
    if h_target <= 0:
        raise InputError("mesh: target cell size must be positive")
    edges = [breaks[0]]
    for a, b in itertools.pairwise(breaks):
        width = b - a
        if width < -1e-12:
            raise InputError(f"mesh: breaks must be non-decreasing, got {a} then {b}")
        if width <= 1e-12:
            continue
        n = max(min_cells, math.ceil(width / h_target - 1e-9))
        edges.extend(np.linspace(a, b, n + 1)[1:].tolist())
    return np.asarray(edges, dtype=np.float64)


@dataclass(frozen=True)
class StructuredMesh:
    """Tensor-product mesh.

    Attributes
    ----------
    r_edges, z_edges : ndarray
        Cell edges [m], strictly increasing. ``r_edges[0]`` must be 0 for cylindrical and spherical
        meshes (the axis or centre).
    coordinates : {"cylindrical", "cartesian", "spherical"}
    """

    r_edges: FloatArray
    z_edges: FloatArray
    coordinates: Coordinates = "cylindrical"

    def __post_init__(self) -> None:
        for name in ("r_edges", "z_edges"):
            e = np.asarray(getattr(self, name), dtype=np.float64)
            if e.ndim != 1 or e.size < 2 or np.any(np.diff(e) <= 0):
                raise InputError(f"mesh.{name} must be strictly increasing with >= 2 entries")
            object.__setattr__(self, name, e)
        if self.coordinates in ("cylindrical", "spherical") and self.r_edges[0] != 0.0:
            raise InputError(f"{self.coordinates} mesh must start at r = 0")
        if self.coordinates == "spherical" and self.nz != 1:
            raise InputError("spherical mesh is 1-D: give exactly one z cell")

    @classmethod
    def uniform(
        cls,
        length_r: float,
        n_r: int,
        length_z: float = 1.0,
        n_z: int = 1,
        coordinates: Coordinates = "cylindrical",
    ) -> StructuredMesh:
        """Uniform mesh on [0, length_r] × [0, length_z]."""
        return cls(
            np.linspace(0.0, length_r, n_r + 1), np.linspace(0.0, length_z, n_z + 1), coordinates
        )

    # --- sizes ------------------------------------------------------------------------------
    @property
    def nr(self) -> int:
        return self.r_edges.size - 1

    @property
    def nz(self) -> int:
        return self.z_edges.size - 1

    @property
    def shape(self) -> tuple[int, int]:
        """(nz, nr): the shape of every per-cell array."""
        return (self.nz, self.nr)

    @property
    def n_cells(self) -> int:
        return self.nr * self.nz

    @property
    def r_centres(self) -> FloatArray:
        return 0.5 * (self.r_edges[1:] + self.r_edges[:-1])

    @property
    def z_centres(self) -> FloatArray:
        return 0.5 * (self.z_edges[1:] + self.z_edges[:-1])

    @property
    def dr(self) -> FloatArray:
        return np.diff(self.r_edges)

    @property
    def dz(self) -> FloatArray:
        return np.diff(self.z_edges)

    # --- metrics ----------------------------------------------------------------------------
    def _r_measure(self) -> FloatArray:
        """Cross-section measure of each r cell: π(r₁²−r₀²), Δx or 4/3 π(r₁³−r₀³)."""
        r = self.r_edges
        if self.coordinates == "cylindrical":
            return np.pi * (r[1:] ** 2 - r[:-1] ** 2)
        if self.coordinates == "spherical":
            return 4.0 / 3.0 * np.pi * (r[1:] ** 3 - r[:-1] ** 3)
        return np.diff(r)

    def _r_face_measure(self) -> FloatArray:
        """Measure of each r face (nr + 1): 2πr, 1 or 4πr²."""
        r = self.r_edges
        if self.coordinates == "cylindrical":
            return 2.0 * np.pi * r
        if self.coordinates == "spherical":
            return 4.0 * np.pi * r**2
        return np.ones_like(r)

    @property
    def volumes(self) -> FloatArray:
        """Cell volumes, shape (nz, nr) [m³ (per metre depth for Cartesian)]."""
        dz = self.dz if self.coordinates != "spherical" else np.ones(1)
        return np.outer(dz, self._r_measure())

    @property
    def r_face_areas(self) -> FloatArray:
        """Areas of the faces normal to r, shape (nz, nr + 1)."""
        dz = self.dz if self.coordinates != "spherical" else np.ones(1)
        return np.outer(dz, self._r_face_measure())

    @property
    def z_face_areas(self) -> FloatArray:
        """Areas of the faces normal to z, shape (nz + 1, nr). Zero for spherical meshes."""
        if self.coordinates == "spherical":
            return np.zeros((self.nz + 1, self.nr))
        return np.tile(self._r_measure(), (self.nz + 1, 1))

    def cell_index(self, r: float, z: float) -> tuple[int, int]:
        """(iz, ir) of the cell containing (r, z)."""
        ir = int(np.clip(np.searchsorted(self.r_edges, r, side="right") - 1, 0, self.nr - 1))
        iz = int(np.clip(np.searchsorted(self.z_edges, z, side="right") - 1, 0, self.nz - 1))
        return iz, ir
