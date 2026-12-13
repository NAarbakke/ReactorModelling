"""Reactivity lost over a mission of up to about 48 h, from a per-cell depletion of the short chain.

Method:

1. **Start.** Begin from the coupled state: its group flux, scaled to the mission power, and the
   fuel number densities per cell (card density × volume fraction × density factor).
2. **One-group rates per cell.** For each tracked nuclide, collapse its microscopic cross
   sections (:class:`~reactorcore.depletion.micro.MicroXS`, the cell's fuel region) with the
   cell's flux.
3. **Number densities over time.** Solve the Bateman equations
   (:class:`~reactorcore.depletion.bateman.CellDepletion`) at constant rates.
4. **Reactivity.** At each time, re-solve k at the state's drum angle and temperatures, with the
   change of composition added to the mixed constants as ΔΣ_a = Σ ΔN_i σ_a,i and
   Δ(νΣ_f) = Σ ΔN_i νσ_f,i. Δρ(t) = ρ(t) − ρ(0).
5. **Breakdown.** At the end of the mission, split Δρ by groups of nuclides by re-solving with
   one group at a time.

Approximations (see docs/phases/phase6_notes.md):

* The flux is held constant over the mission. Over 48 h the fissile inventory changes by well
  under 0.1 %.
* Scattering and κΣ_f do not change.
* The microscopic constants come from one spectrum (reference design, 900 K, drums at the
  library's angle).
* Fission products outside the chain are left out. The OpenMC depletion check sizes that
  omission.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from reactorcore.coupling.picard import CoupledSolution, CoupledSolver
from reactorcore.coupling.reactivity import ATOMIC_MASS, FuelInventory
from reactorcore.depletion.bateman import CellDepletion
from reactorcore.depletion.chain import ShortChain
from reactorcore.depletion.micro import MicroXS
from reactorcore.neutronics.model import CoreNeutronics, NeutronicsSolution, XSPerturbation

FloatArray = npt.NDArray[np.float64]
AVOGADRO = 6.02214076e23  # 1/mol

_RATES = ("absorption", "fission", "capture")

#: Nuclides behind each part of the reactivity loss.
GROUPS: dict[str, tuple[str, ...]] = {
    "uranium-235": ("U235",),
    "U-238 to Pu-239": ("U238", "U239", "Np239", "Pu239"),
    "xenon": ("I135", "Xe135"),
    "samarium": ("Nd149", "Pm149", "Sm149"),
}


@dataclass(frozen=True)
class BurnupResult:
    """Reactivity over a mission at constant power.

    Attributes
    ----------
    times_s : ndarray
        From 0 to the mission duration.
    delta_rho_pcm : ndarray
        ρ(t) − ρ(0) at the state's drum angle and temperatures [pcm] (negative = lost).
    allowance_pcm : float
        Largest loss over the mission, −min Δρ (≥ 0) [pcm].
    breakdown_pcm : dict
        Δρ at the end of the mission from each group of nuclides alone [pcm].
    u235_consumed_kg : float
    inventory_kg : dict
        Core totals of the tracked nuclides at the end of the mission [kg].
    power_W, duration_s : float
    """

    times_s: FloatArray
    delta_rho_pcm: FloatArray
    allowance_pcm: float
    breakdown_pcm: dict[str, float]
    u235_consumed_kg: float
    inventory_kg: dict[str, float]
    power_W: float
    duration_s: float
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class NeutronicsState:
    """What the depletion needs of a state: drum angle, material temperatures and density
    factors, and the neutronics solution there (its flux shape)."""

    theta_deg: float
    temperatures: Mapping[str, float | FloatArray]
    density_factors: Mapping[str, float | FloatArray]
    solution: NeutronicsSolution

    @classmethod
    def of(cls, state: CoupledSolution) -> NeutronicsState:
        layout = state.neutronics.layout
        return cls(
            float(state.theta_deg),
            state.temperatures.for_materials(layout),
            state.density_factors,
            state.neutronics,
        )


class MissionBurnup:
    """Depletes the short chain in every fuel cell of a neutronics state.

    Parameters
    ----------
    neutronics : CoreNeutronics
    fuel_composition : str
        Chemical formula of the fuel compound (material card), e.g. ``"UN"``.
    micro : MicroXS
    chain : ShortChain
    """

    def __init__(
        self,
        neutronics: CoreNeutronics,
        fuel_composition: str,
        micro: MicroXS,
        chain: ShortChain,
    ) -> None:
        self.neutronics = neutronics
        self.layout = neutronics.layout
        self.composition = fuel_composition
        self.micro = micro
        self.chain = chain
        self.depletion = CellDepletion(chain)
        G = self.neutronics.library.n_groups
        if micro.n_groups != G:
            raise ValueError(f"microscopic constants have {micro.n_groups} groups, the library {G}")

    @classmethod
    def for_solver(cls, solver: CoupledSolver, micro: MicroXS, chain: ShortChain) -> MissionBurnup:
        card = solver.density_feedback.cards[solver.layout.fuel_material]
        return cls(solver.neutronics, card.composition, micro, chain)

    # --- set-up -------------------------------------------------------------------------------
    def _cells(self, theta: float) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        frac = self.layout.fractions(theta)[self.layout.fuel_material]
        iz, ir = np.nonzero(frac > 0.0)
        return iz, ir

    def _initial(
        self, theta: float, density_factors: Mapping[str, float | FloatArray]
    ) -> FloatArray:
        """Cell-averaged number densities [1/m³], (cells, nuclides): U-235 and U-238 only."""
        lay = self.layout
        fuel = lay.fuel_material
        frac = lay.fractions(theta)[fuel]
        factor = np.broadcast_to(np.asarray(density_factors.get(fuel, 1.0)), frac.shape)
        table = self.neutronics.library.table_for(fuel, None)
        e = lay.fuel_enrichment
        hm = FuelInventory.heavy_metal_fraction(self.composition, e)
        m_u = FuelInventory.uranium_mass(e) * 1e-3  # kg/mol
        n_u = table.density_ref * frac * factor * hm / m_u * AVOGADRO
        iz, ir = self._cells(theta)
        N0 = np.zeros((iz.size, len(self.chain.nuclides)))
        N0[:, self.chain.index("U235")] = e * n_u[iz, ir]
        N0[:, self.chain.index("U238")] = (1.0 - e) * n_u[iz, ir]
        return N0

    def _micro_by_cell(self, theta: float) -> dict[str, FloatArray]:
        """σ per cell: reaction -> (cells, nuclides, G) [m²]."""
        iz, ir = self._cells(theta)
        region_of = np.full(self.layout.mesh.shape, "", dtype=object)
        for region, mask in self.layout.region_masks(self.layout.fuel_material).items():
            region_of[mask] = region
        G = self.micro.n_groups
        out = {
            rx: np.zeros((iz.size, len(self.chain.nuclides), G))
            for rx in ("absorption", "fission", "nu_fission", "capture")
        }
        regions = region_of[iz, ir]
        for region in set(regions):
            sel = regions == region
            for j, nuc in enumerate(self.chain.nuclides):
                for rx in out:
                    out[rx][sel, j] = self.micro.get(region or None, nuc, rx)
        return out

    def _flux(self, state: NeutronicsState, P: float) -> FloatArray:
        """Absolute group flux in the fuel cells, (cells, G) [1/(m² s)]."""
        xs, _ = self.neutronics.cross_sections(
            state.theta_deg, state.temperatures, state.density_factors
        )
        flux = state.solution.flux
        kappa = np.moveaxis(xs.kappa_sigma_f, -1, 0)
        total = float(np.sum(kappa * flux * self.layout.mesh.volumes))
        scale = P / total if total > 0 else 0.0
        iz, ir = self._cells(state.theta_deg)
        return np.asarray((flux * scale)[:, iz, ir].T, dtype=np.float64)

    # --- reactivity ---------------------------------------------------------------------------
    def _perturbation(
        self, theta: float, dN: FloatArray, sigma: Mapping[str, FloatArray], only: Sequence[int]
    ) -> XSPerturbation:
        shape = (*self.layout.mesh.shape, self.micro.n_groups)
        da, dnf = np.zeros(shape), np.zeros(shape)
        iz, ir = self._cells(theta)
        mask = np.zeros(dN.shape[1], dtype=bool)
        mask[list(only)] = True
        d = np.where(mask[None, :], dN, 0.0)
        da[iz, ir] = np.einsum("cn,cng->cg", d, sigma["absorption"])
        dnf[iz, ir] = np.einsum("cn,cng->cg", d, sigma["nu_fission"])
        return XSPerturbation(da, dnf)

    def _k(self, state: NeutronicsState, perturbation: XSPerturbation | None) -> float:
        sol = self.neutronics.solve(
            state.theta_deg,
            state.temperatures,
            state.density_factors,
            warm_start=state.solution,
            tol_k=1e-7,  # 0.01 pcm
            perturbation=perturbation,
        )
        return float(sol.k)

    # --- run ----------------------------------------------------------------------------------
    def run(
        self,
        state: CoupledSolution | NeutronicsState,
        P: float,
        duration_s: float,
        n_steps: int = 4,
        times_s: Sequence[float] | None = None,
    ) -> BurnupResult:
        """Deplete at constant power ``P`` [W] for ``duration_s`` and track the reactivity, at
        ``n_steps`` equal steps or at the given ``times_s`` (from 0 to ``duration_s``)."""
        if not isinstance(state, NeutronicsState):
            state = NeutronicsState.of(state)
        theta = state.theta_deg
        N0 = self._initial(theta, state.density_factors)
        sigma = self._micro_by_cell(theta)
        phi = self._flux(state, P)  # (cells, G)
        rates = np.stack(
            [
                np.einsum("cng,cg->cn", sigma[rx], phi)
                for rx in ("absorption", "fission", "capture")
            ],
            axis=-1,
        )
        times = (
            np.linspace(0.0, duration_s, n_steps + 1)
            if times_s is None
            else np.asarray(times_s, dtype=np.float64)
        )
        N = self.depletion.solve(N0, rates, times)

        every = range(len(self.chain.nuclides))
        rho0 = 1e5 * (1.0 - 1.0 / self._k(state, None))
        drho = np.zeros(times.size)
        for k in range(1, times.size):
            pert = self._perturbation(theta, N[k] - N0, sigma, every)
            drho[k] = 1e5 * (1.0 - 1.0 / self._k(state, pert)) - rho0
        breakdown = {}
        for name, nucs in GROUPS.items():
            pert = self._perturbation(theta, N[-1] - N0, sigma, [self.chain.index(n) for n in nucs])
            breakdown[name] = 1e5 * (1.0 - 1.0 / self._k(state, pert)) - rho0

        iz, ir = self._cells(theta)
        vol = self.layout.mesh.volumes[iz, ir]
        atoms_end = (N[-1] * vol[:, None]).sum(axis=0)
        inventory = {
            n: float(atoms_end[j] / AVOGADRO * ATOMIC_MASS.get(n, _mass_number(n)) * 1e-3)
            for j, n in enumerate(self.chain.nuclides)
        }
        j235 = self.chain.index("U235")
        consumed = float(((N0[:, j235] - N[-1, :, j235]) * vol).sum())
        return BurnupResult(
            times_s=times,
            delta_rho_pcm=drho,
            allowance_pcm=float(max(0.0, -float(np.min(drho)))),
            breakdown_pcm=breakdown,
            u235_consumed_kg=consumed / AVOGADRO * ATOMIC_MASS["U235"] * 1e-3,
            inventory_kg=inventory,
            power_W=P,
            duration_s=duration_s,
        )


def _mass_number(nuclide: str) -> float:
    """Molar mass ≈ mass number [g/mol], for nuclides without a tabulated mass."""
    return float("".join(c for c in nuclide if c.isdigit()))
