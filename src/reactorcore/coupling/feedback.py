"""Feedback fields: the thermal solution's temperatures and densities on the neutronics mesh.

Two temperature fields cover every material (each material's cross sections are interpolated in
√T cell by cell):

* **fuel** (Doppler): in fuel cells, the volume average of the unit-cell fuel temperature
  (``T_fuel_avg``, not the peak), mapped from the rings by :class:`RingTemperatureMap`.
* **structure** (everything else), from the coolant it touches:

  ================================  ========================================================
  cells                             temperature
  ================================  ========================================================
  fuel zone (coating, void)         channel wall temperature of the rings
  central shaft                     wall temperature of the inner ring at that height
  border (R_ch < r < R_core)        wall temperature of the outer ring at that height
  inlet axial reflector             inlet total temperature
  outlet axial reflector            mass-averaged exit total temperature of the rings
  radial reflector and drums        bypass peak surface temperature (flagged approximation)
  ================================  ========================================================

Density feedback scales each material by ρ_card(T)/ρ_card(T_ref). Dimensional growth (the core
swelling as it heats) is not modelled; with constant-density cards every factor is 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from reactorcore.coupling.mapping import RingTemperatureMap
from reactorcore.geometry.rings import RingPartition
from reactorcore.materials.material_set import MaterialSet
from reactorcore.neutronics.layout import CoreNeutronicsLayout
from reactorcore.th.solution import ThermalHydraulicSolution

__all__ = ["DensityFeedback", "TemperatureFeedback", "TemperatureField"]

FloatArray = npt.NDArray[np.float64]

#: Reference temperature of the material densities used in the cross-section library [K].
T_REF_DENSITY = 293.15


@dataclass(frozen=True)
class TemperatureField:
    """Temperatures on the neutronics mesh [K], shape (nz, nr) each.

    Attributes
    ----------
    fuel : ndarray
        Fuel temperature for Doppler; equal to ``structure`` in cells without fuel.
    structure : ndarray
        Temperature of every other material.
    """

    fuel: FloatArray
    structure: FloatArray

    @classmethod
    def isothermal(cls, layout: CoreNeutronicsLayout, T: float) -> TemperatureField:
        field = np.full(layout.mesh.shape, float(T))
        return cls(field, field.copy())

    def for_materials(self, layout: CoreNeutronicsLayout) -> dict[str, FloatArray]:
        """Material id → per-cell temperature, as :meth:`CoreNeutronics.solve` takes them."""
        return {
            m: self.fuel if m == layout.fuel_material else self.structure for m in layout.materials
        }

    def shifted(self, dT: float, fuel_only: bool = False) -> TemperatureField:
        """Every temperature (or only the fuel's) raised by ``dT`` [K]."""
        return TemperatureField(
            self.fuel + dT, self.structure if fuel_only else self.structure + dT
        )

    def max_change(self, other: TemperatureField) -> float:
        """Largest absolute difference from ``other`` [K]."""
        return float(
            max(
                np.max(np.abs(self.fuel - other.fuel)),
                np.max(np.abs(self.structure - other.structure)),
            )
        )


class TemperatureFeedback:
    """Builds the :class:`TemperatureField` of a thermal-hydraulic solution."""

    def __init__(self, layout: CoreNeutronicsLayout, rings: RingPartition) -> None:
        self.layout = layout
        self.map = RingTemperatureMap(layout, rings)
        rc = layout.mesh.r_centres[None, :]
        zc = layout.mesh.z_centres[:, None]
        shape = layout.mesh.shape
        inside_core = rc < layout.R_core
        self.inlet = np.broadcast_to((zc < 0.0) & inside_core, shape)
        self.outlet = np.broadcast_to((zc > layout.L_active) & inside_core, shape)
        self.border = np.broadcast_to(
            (zc > 0.0) & (zc < layout.L_active) & (rc > layout.R_channelled) & inside_core, shape
        )
        self.shaft = np.broadcast_to(
            (zc > 0.0) & (zc < layout.L_active) & (rc < layout.regions.R_inner), shape
        )
        self.radial = np.broadcast_to(~inside_core, shape)

    def from_th(self, th: ThermalHydraulicSolution) -> TemperatureField:
        prof = th.profiles
        n = prof.T_wall.shape[0] - 1  # last row is the hot channel
        z = prof.z[prof.active]
        T_fuel_rings = prof.T_fuel_avg[:n][:, prof.active]
        T_wall_rings = prof.T_wall[:n][:, prof.active]
        T_out = float(np.average(th.exit.T0_rings, weights=th.exit.mdot_rings))

        wall_rows = self.map.row_means(z, T_wall_rings)  # (nz, n_rings)
        structure = np.full(self.layout.mesh.shape, np.nan)
        structure[self.inlet] = th.inlet_T0
        structure[self.outlet] = T_out
        structure[self.radial] = th.bypass.T_surface_max
        border = np.broadcast_to(wall_rows[:, -1:], structure.shape)
        structure[self.border] = border[self.border]
        inner = np.broadcast_to(wall_rows[:, :1], structure.shape)
        structure[self.shaft] = inner[self.shaft]
        fuel_cells = self.map.fuel
        structure[fuel_cells] = (wall_rows @ self.map.weights)[fuel_cells]

        fuel = np.where(fuel_cells, self.map.to_cells(z, T_fuel_rings), structure)
        return TemperatureField(fuel, structure)


class DensityFeedback:
    """Density factors ρ(T)/ρ(T_ref) of every material, from its card."""

    def __init__(self, materials: MaterialSet, T_ref: float = T_REF_DENSITY) -> None:
        self.cards = {c.id: c for c in materials.cards()}
        self.T_ref = T_ref

    def factors(
        self, field: TemperatureField, layout: CoreNeutronicsLayout
    ) -> dict[str, FloatArray]:
        out: dict[str, FloatArray] = {}
        for m, T in field.for_materials(layout).items():
            card = self.cards.get(m)
            if card is None or not card.has("density"):
                out[m] = np.ones_like(T)
                continue
            rho = card.get("density")
            out[m] = np.asarray(rho(T) / rho(self.T_ref), dtype=np.float64)
        return out
