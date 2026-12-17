"""Core neutronics: cross sections per cell, eigenvalue solve and power density.

``CoreNeutronics(design, library)`` builds the R-Z layout once. ``solve(theta, temperatures)``
mixes the library's constants by volume fraction in every cell, each material with the constants
of its cross-section region there (:mod:`.regions`; plain material constants if the library has
none for the region) (Σ_tr mixed, then
D = 1/(3Σ_tr)), solves the k-eigenvalue problem and returns the flux and the normalised power
density

    q'''(r, z) = P_fuel · κΣ_f φ / ∫ κΣ_f φ dV,

with P_fuel = (1 − f_outside) · P, the share of the power deposited in the fuel (the rest goes to
the reflector and structure; plan issue 14).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from reactorcore.errors import ModelWarning, Severity, WarningCode
from reactorcore.model.design import CoreDesign
from reactorcore.model.flooding import Flooding
from reactorcore.model.settings import SolverSettings
from reactorcore.neutronics.diffusion import BoundaryConditions
from reactorcore.neutronics.eigen import EigenSolution, EigenSolver
from reactorcore.neutronics.layout import CoreNeutronicsLayout
from reactorcore.neutronics.regions import XSRegions
from reactorcore.neutronics.xs import GroupXS
from reactorcore.neutronics.xslib import XSLibrary

__all__ = ["CoreNeutronics", "NeutronicsSolution"]

FloatArray = npt.NDArray[np.float64]
Temperatures = Mapping[str, float | FloatArray]


@dataclass(frozen=True)
class XSPerturbation:
    """Extra macroscopic absorption and ν-fission per cell, shape (nz, nr, G) [1/m]."""

    d_absorption: FloatArray
    d_nu_fission: FloatArray


@dataclass(frozen=True)
class NeutronicsSolution:
    """Result of one neutronics solve at a fixed drum angle.

    Attributes
    ----------
    k : float
    theta_deg : float
    flux : ndarray, shape (G, nz, nr)
        Normalised so the fission neutron production is 1 n/s (shape only).
    fission_power_shape : ndarray, shape (nz, nr)
        κΣ_f φ normalised so ∫ shape dV = 1 [1/m³].
    eigen : EigenSolution
    warnings : list of ModelWarning
    """

    k: float
    theta_deg: float
    flux: FloatArray
    fission_power_shape: FloatArray
    eigen: EigenSolution
    layout: CoreNeutronicsLayout
    warnings: list[ModelWarning] = field(default_factory=list)

    @property
    def rho(self) -> float:
        """Reactivity (k − 1)/k [-]."""
        return (self.k - 1.0) / self.k

    def power_density(self, P_fuel: float) -> FloatArray:
        """q''' [W/m³] on the neutronics mesh, integrating to ``P_fuel`` [W]."""
        return P_fuel * self.fission_power_shape

    @property
    def peaking_factor(self) -> float:
        """Peak / average fission power density over the fuelled cells [-]."""
        fuel = self.layout.fuel_cells
        vol = self.layout.mesh.volumes
        avg = float(np.sum(self.fission_power_shape * vol) / np.sum(vol[fuel]))
        return float(np.max(self.fission_power_shape[fuel]) / avg)


class _TableCache:
    """Interpolated material constants, kept for the temperature fields seen most recently.

    The key is the material, the region and the temperature *values* (a scalar, or the bytes of
    a per-cell array), so an array changed in place is a new key. Moving the drums at fixed
    temperatures (critical search, worth curve) then reuses every table.
    """

    MAX_ENTRIES = 256

    def __init__(self) -> None:
        self._entries: dict[tuple[object, ...], tuple[GroupXS, list[ModelWarning]]] = {}

    @staticmethod
    def _key(material: str, region: str | None, T: float | FloatArray) -> tuple[object, ...]:
        a = np.asarray(T, dtype=np.float64)
        return (material, region, a.shape, a.tobytes())

    def get(
        self,
        material: str,
        region: str | None,
        T: float | FloatArray,
        compute: Callable[
            [str, str | None, float | FloatArray], tuple[GroupXS, list[ModelWarning]]
        ],
    ) -> tuple[GroupXS, list[ModelWarning]]:
        key = self._key(material, region, T)
        if key not in self._entries:
            if len(self._entries) >= self.MAX_ENTRIES:
                self._entries.pop(next(iter(self._entries)))  # oldest first
            self._entries[key] = compute(material, region, T)
        xs, warnings = self._entries[key]
        return xs, list(warnings)


class CoreNeutronics:
    """R-Z multigroup diffusion model of one design with one cross-section library.

    Parameters
    ----------
    design : CoreDesign
    library : XSLibrary
    settings : SolverSettings, optional
    axial_D_factor : float
        Multiplier on the axial diffusion coefficient in channelled cells (an axial streaming
        correction). Default 1 = isotropic.
    flooding : Flooding, optional
        Water in and around the core. Default: none.
    rod_diameter : float, optional
        Self-shield the smeared rod absorber as solid rods of this diameter [m]
        (:meth:`GroupXS.self_shielded`). Default: none, the rods' absorption is fully smeared.
    """

    def __init__(
        self,
        design: CoreDesign,
        library: XSLibrary,
        settings: SolverSettings | None = None,
        axial_D_factor: float = 1.0,
        flooding: Flooding | None = None,
        rod_diameter: float | None = None,
    ) -> None:
        self.design = design
        self.library = library
        self.settings = settings or SolverSettings()
        self.layout = CoreNeutronicsLayout.from_design(design, self.settings, flooding)
        self.rod_diameter = rod_diameter
        self.axial_D_factor = axial_D_factor
        self.bc = BoundaryConditions(
            r_min="reflective", r_max="vacuum", z_min="vacuum", z_max="vacuum"
        )
        for m in self.layout.materials:
            library.table_for(m, None)  # raises XSLibraryError naming the generate_xs command
        self._xs_cache = _TableCache()

    # --- cross sections ---------------------------------------------------------------------
    def reference_temperatures(self, T: float) -> dict[str, float]:
        """Every material at one temperature [K]."""
        return dict.fromkeys(self.layout.materials, T)

    def cross_sections(
        self,
        theta_deg: float,
        temperatures: Temperatures,
        density_factors: Mapping[str, float | FloatArray] | None = None,
    ) -> tuple[GroupXS, list[ModelWarning]]:
        """Per-cell mixed constants at drum angle θ, with material temperatures [K].

        ``temperatures`` maps material id to a scalar or a per-cell (nz, nr) array. Materials not
        listed use the first given temperature. ``density_factors`` (ρ/ρ_ref) scale each material.
        """
        fractions = self.layout.fractions(theta_deg)
        default_T = next(iter(temperatures.values())) if temperatures else 293.6
        warnings: list[ModelWarning] = []
        parts: list[tuple[GroupXS, FloatArray]] = []
        for m, frac in fractions.items():
            if not np.any(frac > 0):
                continue
            T = temperatures.get(m, default_T)
            weight = (
                frac
                if density_factors is None or m not in density_factors
                else frac * np.asarray(density_factors[m])
            )
            for region, mask in self.layout.region_masks(m).items():
                if not np.any(mask & (frac > 0)):
                    continue
                xs_m, w = self._xs_cache.get(m, region, T, self._table_at)
                warnings += [x for x in w if x not in warnings]
                if xs_m.sigma_t.ndim == 1:
                    xs_m = xs_m.broadcast_to(self.layout.mesh.shape)
                parts.append((xs_m, np.where(mask, weight, 0.0)))
        return GroupXS.mix(parts), warnings

    def _table_at(
        self, material: str, region: str | None, T: float | FloatArray
    ) -> tuple[GroupXS, list[ModelWarning]]:
        table = self.library.table_for(material, region)
        enrichment = self.layout.fuel_enrichment if table.enrichments is not None else None
        xs, warnings = table.at(T, enrichment)
        if region == XSRegions.RODS and self.rod_diameter is not None:
            xs = xs.self_shielded(self.rod_diameter)
        return xs, warnings

    def _D_factors(self) -> tuple[FloatArray, FloatArray]:
        shape = self.layout.mesh.shape
        fz = np.where(self.layout.channelled, self.axial_D_factor, 1.0)
        return np.ones(shape), np.asarray(fz, dtype=np.float64)

    # --- solve ------------------------------------------------------------------------------
    def solve(
        self,
        theta_deg: float,
        temperatures: Temperatures,
        density_factors: Mapping[str, float | FloatArray] | None = None,
        warm_start: NeutronicsSolution | None = None,
        tol_k: float = 1e-6,
        tol_source: float = 1e-5,
        perturbation: XSPerturbation | None = None,
    ) -> NeutronicsSolution:
        xs, warnings = self.cross_sections(theta_deg, temperatures, density_factors)
        if perturbation is not None:
            xs = xs.perturbed(perturbation.d_absorption, perturbation.d_nu_fission)
        fr, fz = self._D_factors()
        solver = EigenSolver(self.layout.mesh, xs, self.bc, fr, fz)
        k0, flux0 = (warm_start.k, warm_start.flux) if warm_start is not None else (1.0, None)
        eig = solver.solve(k0=k0, flux0=flux0, tol_k=tol_k, tol_source=tol_source)
        if not eig.converged:
            warnings.append(
                ModelWarning(
                    WarningCode.CONVERGENCE,
                    f"neutronics power iteration not converged after {eig.iterations} iterations "
                    f"(source change {eig.source_change:.1e})",
                    severity=Severity.SEVERE,
                )
            )
        vol = self.layout.mesh.volumes
        kappa = np.moveaxis(xs.kappa_sigma_f, -1, 0)
        fission_power = np.sum(kappa * eig.flux, axis=0)
        total = float(np.sum(fission_power * vol))
        shape = fission_power / total if total > 0 else np.zeros_like(fission_power)
        return NeutronicsSolution(
            k=eig.k,
            theta_deg=theta_deg,
            flux=eig.flux,
            fission_power_shape=shape,
            eigen=eig,
            layout=self.layout,
            warnings=warnings,
        )

    def power_fraction_in_fuel(self) -> float:
        """1 − the fraction of P deposited outside the fuel (from the design's bypass block)."""
        bp = self.design.bypass
        return 1.0 - (bp.power_fraction_outside_fuel if bp is not None else 0.0)
