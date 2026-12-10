"""Finite-volume multigroup diffusion operator on a :class:`StructuredMesh`.

For each group g the cell balance is

    Σ_faces J·A + Σ_r,g φ_g V = (χ_g/k) Σ_g' νΣ_f,g' φ_g' V + Σ_{g'≠g} Σ_s,g'→g φ_g' V

with face current J = −D ∂φ/∂n. Between two cells the current uses the harmonic combination of
the half-cell resistances, J = (φ_a − φ_b) / (h_a/(2D_a) + h_b/(2D_b)), which keeps J continuous
across material interfaces. Boundary faces:

* ``"vacuum"``: Marshak, zero incoming partial current φ/4 + (D/2) ∂φ/∂n = 0, i.e. J = φ_s/2. With
  the half-cell resistance this gives J = φ_c / (h/(2D) + 2).
* ``"zero_flux"``: φ = 0 on the face, J = φ_c / (h/(2D)). Used for analytic tests at extrapolated
  boundaries.
* ``"reflective"``: J = 0 (symmetry). The axis of a cylinder or sphere has zero area anyway.

Diffusion may be anisotropic: ``D_r`` and ``D_z`` can differ per cell (axial streaming correction).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from reactorcore.errors import InputError
from reactorcore.geometry.mesh import StructuredMesh

__all__ = ["BoundaryConditions", "BoundaryKind", "DiffusionOperator"]

FloatArray = npt.NDArray[np.float64]
BoundaryKind = Literal["vacuum", "zero_flux", "reflective"]


@dataclass(frozen=True)
class BoundaryConditions:
    """Condition on each side of the mesh."""

    r_min: BoundaryKind = "reflective"
    r_max: BoundaryKind = "vacuum"
    z_min: BoundaryKind = "vacuum"
    z_max: BoundaryKind = "vacuum"

    @classmethod
    def one_dimensional(
        cls, outer: BoundaryKind = "vacuum", inner: BoundaryKind = "reflective"
    ) -> BoundaryConditions:
        """1-D in r: z sides reflective."""
        return cls(r_min=inner, r_max=outer, z_min="reflective", z_max="reflective")


def _boundary_conductance(kind: BoundaryKind, h_half: FloatArray, D: FloatArray) -> FloatArray:
    """Conductance (D / distance, per unit face area) from a cell centre through a boundary face."""
    if kind == "reflective":
        return np.zeros_like(D)
    resistance = h_half / D
    if kind == "vacuum":
        resistance = resistance + 2.0
    return np.asarray(1.0 / resistance, dtype=np.float64)


@dataclass
class DiffusionOperator:
    """Assembles the per-group loss matrices L_g = leakage + Σ_r V.

    Parameters
    ----------
    mesh : StructuredMesh
    bc : BoundaryConditions
    """

    mesh: StructuredMesh
    bc: BoundaryConditions = field(default_factory=BoundaryConditions)

    def __post_init__(self) -> None:
        m = self.mesh
        self._vol = m.volumes.ravel()
        self._Ar = m.r_face_areas  # (nz, nr+1)
        self._Az = m.z_face_areas  # (nz+1, nr)

    def _index(self) -> npt.NDArray[np.intp]:
        return np.arange(self.mesh.n_cells).reshape(self.mesh.shape)

    def loss_matrix(
        self, D_r: FloatArray, D_z: FloatArray, sigma_removal: FloatArray
    ) -> sp.csc_matrix:
        """Sparse matrix of one group. All inputs have shape (nz, nr)."""
        m = self.mesh
        if np.any(~np.isfinite(D_r)) or np.any(~np.isfinite(D_z)):
            raise InputError(
                "diffusion: a cell has no transport cross section (pure void); mix in material"
            )
        idx = self._index()
        rows: list[npt.NDArray[np.intp]] = []
        cols: list[npt.NDArray[np.intp]] = []
        vals: list[FloatArray] = []
        diag = sigma_removal.ravel() * self._vol

        # radial interior faces
        h_half_r = 0.5 * m.dr[None, :]
        res_r = h_half_r / D_r  # (nz, nr)
        if m.nr > 1:
            g = self._Ar[:, 1:-1] / (res_r[:, :-1] + res_r[:, 1:])
            a, b = idx[:, :-1].ravel(), idx[:, 1:].ravel()
            gv = g.ravel()
            rows += [a, b]
            cols += [b, a]
            vals += [-gv, -gv]
            np.add.at(diag, a, gv)
            np.add.at(diag, b, gv)
        # axial interior faces
        dz = m.dz if m.coordinates != "spherical" else np.ones(1)
        h_half_z = 0.5 * dz[:, None]
        res_z = h_half_z / D_z
        if m.nz > 1:
            g = self._Az[1:-1, :] / (res_z[:-1, :] + res_z[1:, :])
            a, b = idx[:-1, :].ravel(), idx[1:, :].ravel()
            gv = g.ravel()
            rows += [a, b]
            cols += [b, a]
            vals += [-gv, -gv]
            np.add.at(diag, a, gv)
            np.add.at(diag, b, gv)
        # boundaries
        diag[idx[:, 0]] += self._Ar[:, 0] * _boundary_conductance(
            self.bc.r_min, h_half_r[:, 0], D_r[:, 0]
        )
        diag[idx[:, -1]] += self._Ar[:, -1] * _boundary_conductance(
            self.bc.r_max, h_half_r[:, -1], D_r[:, -1]
        )
        if m.coordinates != "spherical":
            diag[idx[0, :]] += self._Az[0, :] * _boundary_conductance(
                self.bc.z_min, h_half_z[0, :], D_z[0, :]
            )
            diag[idx[-1, :]] += self._Az[-1, :] * _boundary_conductance(
                self.bc.z_max, h_half_z[-1, :], D_z[-1, :]
            )

        n = m.n_cells
        all_rows = np.concatenate([*rows, np.arange(n)])
        all_cols = np.concatenate([*cols, np.arange(n)])
        all_vals = np.concatenate([*vals, diag])
        return sp.csc_matrix((all_vals, (all_rows, all_cols)), shape=(n, n))

    def boundary_leakage(self, phi: FloatArray, D_r: FloatArray, D_z: FloatArray) -> float:
        """Net outflow through the outer boundary for one group's flux (nz, nr) [n/s]."""
        m = self.mesh
        h_half_r = 0.5 * m.dr[None, :]
        out = float(
            np.sum(
                self._Ar[:, -1]
                * _boundary_conductance(self.bc.r_max, h_half_r[:, -1], D_r[:, -1])
                * phi[:, -1]
            )
        )
        out += float(
            np.sum(
                self._Ar[:, 0]
                * _boundary_conductance(self.bc.r_min, h_half_r[:, 0], D_r[:, 0])
                * phi[:, 0]
            )
        )
        if m.coordinates != "spherical":
            h_half_z = 0.5 * m.dz[:, None]
            out += float(
                np.sum(
                    self._Az[0, :]
                    * _boundary_conductance(self.bc.z_min, h_half_z[0, :], D_z[0, :])
                    * phi[0, :]
                )
            )
            out += float(
                np.sum(
                    self._Az[-1, :]
                    * _boundary_conductance(self.bc.z_max, h_half_z[-1, :], D_z[-1, :])
                    * phi[-1, :]
                )
            )
        return out
