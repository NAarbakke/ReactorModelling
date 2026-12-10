"""Fuel temperatures and thermal stress for the rings and the hot channel."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from reactorcore.geometry.unit_cell import UnitCell
from reactorcore.materials.material_set import MaterialSet
from reactorcore.th.conduction import ThermoelasticStress, UnitCellConduction

__all__ = ["FuelAnalysis", "FuelResult"]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class FuelResult:
    """Fuel temperatures [K] and peak tensile stress [Pa] at the active nodes.

    All arrays have shape (n_rows, n_active).

    ``fracture_strength`` [Pa] is evaluated at the local mean fuel temperature.
    """

    T_fuel_max: FloatArray
    T_fuel_avg: FloatArray
    T_coating_max: FloatArray
    peak_stress: FloatArray
    fracture_strength: FloatArray


class FuelAnalysis:
    """Unit-cell conduction and thermoelastic stress, for a set of channels that share a unit cell.

    Parameters
    ----------
    cell : UnitCell
        Unit-cell geometry of these channels.
    materials : MaterialSet
    k_fuel_divisor : float
        Fuel conductivity is divided by this (the hot-channel factor; 1 for the rings).
    stress_model : {"generalised_plane_strain", "plane_strain"}
    """

    def __init__(
        self,
        cell: UnitCell,
        materials: MaterialSet,
        k_fuel_divisor: float = 1.0,
        stress_model: str = "generalised_plane_strain",
    ) -> None:
        self.fuel = materials.fuel
        k_fuel: Callable[[npt.ArrayLike], FloatArray] = materials.fuel.k
        if k_fuel_divisor != 1.0:
            base_k = k_fuel

            def k_fuel(T: npt.ArrayLike) -> FloatArray:
                return np.asarray(base_k(T) / k_fuel_divisor, dtype=np.float64)

        k_coating = materials.coating.k if materials.coating is not None else None
        self.has_coating = materials.coating is not None and cell.coating_area > 0
        self.conduction = UnitCellConduction(cell, k_fuel, k_coating)
        self.stress = ThermoelasticStress(stress_model)  # type: ignore[arg-type]

    def solve(self, T_wall: FloatArray, q_lin: FloatArray) -> FuelResult:
        """Temperatures and stresses for wall temperatures [K] and linear powers [W/m]."""
        temps = self.conduction.solve(T_wall, q_lin)
        r, T_r = self.conduction.radial_profile(T_wall, q_lin)
        T_mean = temps.T_fuel_avg
        card = self.fuel
        field = self.stress.stresses(
            r,
            T_r,
            card.get("youngs_modulus")(T_mean),
            card.get("poisson_ratio")(T_mean),
            card.get("thermal_expansion")(T_mean),
        )
        T_coat = temps.T_coating_max if self.has_coating else np.full_like(T_mean, np.nan)
        return FuelResult(
            T_fuel_max=temps.T_fuel_max,
            T_fuel_avg=T_mean,
            T_coating_max=T_coat,
            peak_stress=field.peak_tensile,
            fracture_strength=card.get("fracture_strength")(T_mean),
        )
