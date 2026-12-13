"""Neutronics outputs of a coupled state (spec "Outputs: Neutronics").

From a converged :class:`~reactorcore.coupling.picard.CoupledSolution`, with extra eigenvalue
solves on frozen temperatures (no thermal re-solve):

=========================  =====================================================================
output                     definition
=========================  =====================================================================
hot excess reactivity      ρ at θ = 180° (drums out) with the hot operating temperatures
cold operating k           k at the critical angle, every material at the inlet temperature
temperature defect         ρ_cold − ρ_hot at the critical angle
cold shutdown margin       −ρ at θ = 0° (drums in), every material at the inlet temperature
α_T, α_fuel                dρ/dT by central difference (±ΔT on every material / the fuel only)
peaking                    radial, axial and total, of the coupled power shape
fuel, fissile mass         fuel volume fraction × cell volume × card density; × heavy-metal mass
                           fraction × U-235 mass fraction
leakage per group          net current out of the outer boundary [n/s], flux scaled to the power
=========================  =====================================================================

ρ = (k − 1)/k, reported in pcm. "Cold" is the inlet temperature, not room temperature: the
cross-section library starts at 600 K, and the inlet air sets the coldest state at power.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from reactorcore.coupling.feedback import TemperatureField
from reactorcore.coupling.picard import CoupledSolution, CoupledSolver
from reactorcore.model.operating_point import CoreInlet
from reactorcore.neutronics.diffusion import DiffusionOperator

if TYPE_CHECKING:
    from reactorcore.depletion.mission import BurnupResult

__all__ = [
    "BurnupAllowance",
    "FuelInventory",
    "NeutronicsReport",
    "ReactivityAnalysis",
    "WorthCurve",
]

FloatArray = npt.NDArray[np.float64]

#: Atomic masses [g/mol] (IUPAC 2021 standard atomic weights; U isotopes from AME2020).
ATOMIC_MASS = {
    "N": 14.0067,
    "O": 15.9994,
    "C": 12.011,
    "Si": 28.085,
    "U235": 235.0439,
    "U238": 238.0508,
}


def _rho_pcm(k: float) -> float:
    return (k - 1.0) / k * 1e5


class BurnupAllowance:
    """Reactivity lost to burnup over a mission, Δρ = α_BU · E / M_fissile. PLACEHOLDER, used only
    when no microscopic constants match the library; otherwise the depletion estimate
    (:mod:`reactorcore.depletion.mission`) sets the allowance.

    α_BU = s · g: g ≈ 1.2 g of U-235 consumed per MW·day (≈ 1.05 g fissioned, plus capture), and
    s = 0.5, the assumed fractional change of k per fractional loss of fissile inventory in a
    small fast core (illustrative, unsourced). E in MW·day, M_fissile in kg.
    """

    G_PER_MWD = 1.2e-3  # kg U-235 per MW·day
    SENSITIVITY = 0.5

    @classmethod
    def reactivity(cls, energy_MWd: float, fissile_mass_kg: float) -> float:
        """Δρ [Δk/k] to hold in reserve for ``energy_MWd``."""
        if fissile_mass_kg <= 0.0:
            return float("inf") if energy_MWd > 0.0 else 0.0
        return cls.SENSITIVITY * cls.G_PER_MWD * energy_MWd / fissile_mass_kg


class FuelInventory:
    """Heavy-metal and fissile content of a uranium compound such as ``"UN"`` or ``"UO2"``."""

    @staticmethod
    def uranium_mass(enrichment: float) -> float:
        """Molar mass of uranium at a U-235 atom fraction [g/mol]."""
        return enrichment * ATOMIC_MASS["U235"] + (1.0 - enrichment) * ATOMIC_MASS["U238"]

    @classmethod
    def heavy_metal_fraction(cls, composition: str, enrichment: float) -> float:
        """Uranium mass fraction of the compound."""
        m_u = cls.uranium_mass(enrichment)
        total = 0.0
        n_u = 0.0
        for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", composition):
            n = float(count) if count else 1.0
            if element == "U":
                n_u += n
                total += n * m_u
            else:
                total += n * ATOMIC_MASS[element]
        if n_u == 0.0:
            raise ValueError(f"composition '{composition}' contains no uranium")
        return n_u * m_u / total

    @classmethod
    def fissile_fraction(cls, composition: str, enrichment: float) -> float:
        """U-235 mass fraction of the compound."""
        w235 = enrichment * ATOMIC_MASS["U235"] / cls.uranium_mass(enrichment)
        return cls.heavy_metal_fraction(composition, enrichment) * w235


@dataclass(frozen=True)
class NeutronicsReport:
    """Neutronics outputs of one coupled state. Reactivities in pcm, coefficients in pcm/K."""

    theta_critical_deg: float
    k_hot: float
    k_hot_drums_out: float
    excess_reactivity_pcm: float
    k_cold_operating: float
    temperature_defect_pcm: float
    k_cold_shutdown: float
    shutdown_margin_pcm: float
    alpha_T_pcm_per_K: float
    alpha_fuel_pcm_per_K: float
    peaking_radial: float
    peaking_axial: float
    peaking_total: float
    fuel_mass_kg: float
    fissile_mass_kg: float
    group_edges_eV: FloatArray
    leakage_per_group: FloatArray
    production_rate: float
    leakage_fraction: float
    burnup: BurnupResult | None = None


@dataclass(frozen=True)
class WorthCurve:
    """k against drum angle for one coupled state.

    Attributes
    ----------
    theta_deg : tuple of float
    k_hot : ndarray
        At the state's (hot, operating) temperatures and densities.
    k_cold : ndarray
        Every material at the inlet temperature (the shutdown condition).
    theta_critical_deg : float
        The state's critical angle (or its fixed angle).
    """

    theta_deg: tuple[float, ...]
    k_hot: FloatArray
    k_cold: FloatArray
    theta_critical_deg: float


class ReactivityAnalysis:
    """Computes the :class:`NeutronicsReport` of a coupled state.

    Parameters
    ----------
    solver : CoupledSolver
        The solver that produced the state (its neutronics model and materials are reused).
    dT : float
        Temperature step of the central-difference coefficients [K].
    """

    def __init__(self, solver: CoupledSolver, dT: float = 20.0) -> None:
        self.solver = solver
        self.neutronics = solver.neutronics
        self.layout = solver.layout
        self.dT = dT

    def _k(self, theta: float, T: TemperatureField, warm: CoupledSolution) -> float:
        dens = self.solver.density_feedback.factors(T, self.layout)
        temps = T.for_materials(self.layout)
        sol = self.neutronics.solve(theta, temps, dens, warm_start=warm.neutronics, tol_k=1e-8)
        return sol.k

    def _coefficient(self, state: CoupledSolution, fuel_only: bool) -> float:
        T, theta = state.temperatures, state.theta_deg
        k_up = self._k(theta, T.shifted(self.dT, fuel_only), state)
        k_dn = self._k(theta, T.shifted(-self.dT, fuel_only), state)
        return (_rho_pcm(k_up) - _rho_pcm(k_dn)) / (2.0 * self.dT)

    def inventory(self) -> tuple[float, float]:
        """(fuel mass, fissile mass) [kg]."""
        lay = self.layout
        card = self.solver.density_feedback.cards[lay.fuel_material]
        frac = lay.fractions(90.0)[lay.fuel_material]
        mass = float(np.sum(frac * lay.mesh.volumes) * card.get("density")(293.15))
        fissile = mass * FuelInventory.fissile_fraction(card.composition, lay.fuel_enrichment)
        return mass, fissile

    def leakage(self, state: CoupledSolution) -> tuple[FloatArray, float]:
        """Leakage per group [n/s] and the neutron production rate [n/s] at the state's power."""
        temps = state.temperatures.for_materials(self.layout)
        xs, _ = self.neutronics.cross_sections(state.theta_deg, temps, state.density_factors)
        flux = state.neutronics.flux  # (G, nz, nr)
        vol = self.layout.mesh.volumes
        kappa = np.moveaxis(xs.kappa_sigma_f, -1, 0)
        scale = state.th.P_fuel / float(np.sum(kappa * flux * vol))
        phi = flux * scale
        nu_f = np.moveaxis(xs.nu_sigma_f, -1, 0)
        production = float(np.sum(nu_f * phi * vol))
        D = np.moveaxis(xs.D, -1, 0)
        fr, fz = self.neutronics._D_factors()
        op = DiffusionOperator(self.layout.mesh, self.neutronics.bc)
        leak = np.array([op.boundary_leakage(phi[g], D[g] * fr, D[g] * fz) for g in range(len(D))])
        return leak, production

    def worth_curve(
        self, state: CoupledSolution, inlet: CoreInlet, thetas: Sequence[float]
    ) -> WorthCurve:
        """k(θ) hot (at the state) and cold (at the inlet temperature), for the drum worth view."""
        cold = TemperatureField.isothermal(self.layout, inlet.T0)
        theta = tuple(float(t) for t in thetas)
        return WorthCurve(
            theta_deg=theta,
            k_hot=np.array([self._k(t, state.temperatures, state) for t in theta]),
            k_cold=np.array([self._k(t, cold, state) for t in theta]),
            theta_critical_deg=state.theta_deg,
        )

    def analyse(self, state: CoupledSolution, inlet: CoreInlet) -> NeutronicsReport:
        cold = TemperatureField.isothermal(self.layout, inlet.T0)
        hot = state.temperatures
        k_out = self._k(180.0, hot, state)
        k_cold_op = self._k(state.theta_deg, cold, state)
        k_cold_sd = self._k(0.0, cold, state)
        mass, fissile = self.inventory()
        leak, production = self.leakage(state)
        return NeutronicsReport(
            theta_critical_deg=state.theta_deg,
            k_hot=state.k,
            k_hot_drums_out=k_out,
            excess_reactivity_pcm=_rho_pcm(k_out),
            k_cold_operating=k_cold_op,
            temperature_defect_pcm=_rho_pcm(k_cold_op) - _rho_pcm(state.k),
            k_cold_shutdown=k_cold_sd,
            shutdown_margin_pcm=-_rho_pcm(k_cold_sd),
            alpha_T_pcm_per_K=self._coefficient(state, fuel_only=False),
            alpha_fuel_pcm_per_K=self._coefficient(state, fuel_only=True),
            peaking_radial=state.power.peaking_radial,
            peaking_axial=state.power.peaking_axial,
            peaking_total=state.power.peaking_total,
            fuel_mass_kg=mass,
            fissile_mass_kg=fissile,
            group_edges_eV=self.neutronics.library.group_edges_eV,
            leakage_per_group=leak,
            production_rate=production,
            leakage_fraction=float(np.sum(leak)) / production,
        )
