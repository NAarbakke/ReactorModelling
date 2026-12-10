"""k-eigenvalue solution of the multigroup diffusion equations by power iteration.

Each outer (power) iteration sweeps the groups from fast to thermal. Every group's loss matrix is
factorised once with ``splu`` and reused. Downscatter uses the fluxes already updated in the sweep
(Gauss–Seidel). If the cross sections have upscatter, extra sweeps over the upscattering groups are
done inside each outer iteration until their fluxes stop changing.

Convergence (spec): |Δk| < ``tol_k`` (1e-6) and the fission source shape changes by less than
``tol_source`` (1e-5, max-norm relative to the peak).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.sparse.linalg import splu

from reactorcore.geometry.mesh import StructuredMesh
from reactorcore.neutronics.diffusion import BoundaryConditions, DiffusionOperator
from reactorcore.neutronics.xs import GroupXS

__all__ = ["EigenSolution", "EigenSolver"]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class EigenSolution:
    """Result of an eigenvalue solve.

    Attributes
    ----------
    k : float
        Effective multiplication factor.
    flux : ndarray, shape (G, nz, nr)
        Group scalar fluxes, normalised so the fission neutron production Σ νΣ_f φ V is 1.
    converged : bool
    iterations : int
        Outer (power) iterations.
    k_history : ndarray
    source_change : float
        Final relative change of the fission source shape.
    """

    k: float
    flux: FloatArray
    converged: bool
    iterations: int
    k_history: FloatArray
    source_change: float


class EigenSolver:
    """Power iteration for one mesh and one set of per-cell cross sections.

    Parameters
    ----------
    mesh : StructuredMesh
    xs : GroupXS
        Per-cell cross sections, leading shape (nz, nr).
    bc : BoundaryConditions
    D_factor_r, D_factor_z : ndarray, optional
        Multipliers on D per cell (nz, nr), e.g. an axial streaming correction. Default 1.
    """

    def __init__(
        self,
        mesh: StructuredMesh,
        xs: GroupXS,
        bc: BoundaryConditions | None = None,
        D_factor_r: FloatArray | None = None,
        D_factor_z: FloatArray | None = None,
    ) -> None:
        self.mesh = mesh
        self.xs = xs
        self.operator = DiffusionOperator(mesh, bc or BoundaryConditions())
        G = xs.n_groups
        D = np.moveaxis(xs.D, -1, 0)  # (G, nz, nr)
        fr = np.ones(mesh.shape) if D_factor_r is None else D_factor_r
        fz = np.ones(mesh.shape) if D_factor_z is None else D_factor_z
        self.D_r = D * fr
        self.D_z = D * fz
        removal = np.moveaxis(xs.sigma_removal, -1, 0)
        # The loss matrices are symmetric positive definite: a minimum-degree ordering on A + Aᵀ
        # with symmetric mode gives ~40 % less fill and time than SuperLU's default (COLAMD).
        self._lu = [
            splu(
                self.operator.loss_matrix(self.D_r[g], self.D_z[g], removal[g]),
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
            for g in range(G)
        ]
        vol = mesh.volumes.ravel()
        self._vol = vol
        n = mesh.n_cells
        self._nsf = np.moveaxis(xs.nu_sigma_f, -1, 0).reshape(G, n) * vol  # (G, n)
        self._chi = np.moveaxis(xs.chi, -1, 0).reshape(G, n)
        ss = xs.sigma_s.reshape(n, G, G)
        self._scatter = np.transpose(ss, (2, 1, 0)) * vol  # [to, from, cell]
        for g in range(G):
            self._scatter[g, g, :] = 0.0
        self._upscatter = xs.has_upscatter
        # groups that receive upscatter: any from-group below them feeds them
        self._up_groups = [g for g in range(G) if np.any(self._scatter[g, g + 1 :, :] > 0.0)]

    @property
    def n_groups(self) -> int:
        return self.xs.n_groups

    def _sweep(
        self, phi: FloatArray, fission: FloatArray, k: float, groups: range | list[int]
    ) -> None:
        for g in groups:
            src = self._chi[g] * fission / k + np.einsum("fc,fc->c", self._scatter[g], phi)
            phi[g] = self._lu[g].solve(src)

    def solve(
        self,
        k0: float = 1.0,
        flux0: FloatArray | None = None,
        tol_k: float = 1e-6,
        tol_source: float = 1e-5,
        max_iter: int = 2000,
        max_inner: int = 50,
        tol_inner: float = 1e-7,
    ) -> EigenSolution:
        G, n = self.n_groups, self.mesh.n_cells
        phi = np.ones((G, n)) if flux0 is None else np.array(flux0, dtype=np.float64).reshape(G, n)
        phi = np.maximum(phi, 0.0)
        fission = np.sum(self._nsf * phi, axis=0)
        total = fission.sum()
        if total <= 0.0:
            phi = np.ones((G, n))
            fission = np.sum(self._nsf * phi, axis=0)
            total = fission.sum()
        fission /= total
        phi /= total
        k = k0
        history = []
        converged = False
        change = np.inf
        it = 0
        for it in range(1, max_iter + 1):  # noqa: B007 - used after the loop
            self._sweep(phi, fission, k, range(G))
            if self._upscatter:
                for _ in range(max_inner):
                    old = phi[self._up_groups].copy()
                    self._sweep(phi, fission, k, self._up_groups)
                    scale = np.max(np.abs(phi[self._up_groups])) or 1.0
                    if np.max(np.abs(phi[self._up_groups] - old)) <= tol_inner * scale:
                        break
            new_fission = np.sum(self._nsf * phi, axis=0)
            new_total = new_fission.sum()
            k_new = k * new_total  # old source was normalised to 1
            new_fission /= new_total
            phi /= new_total
            change = float(np.max(np.abs(new_fission - fission)) / np.max(np.abs(new_fission)))
            dk = abs(k_new - k)
            k, fission = k_new, new_fission
            history.append(k)
            if dk < tol_k and change < tol_source:
                converged = True
                break
        return EigenSolution(
            k=float(k),
            flux=phi.reshape(G, *self.mesh.shape),
            converged=converged,
            iterations=it,
            k_history=np.asarray(history),
            source_change=change,
        )
