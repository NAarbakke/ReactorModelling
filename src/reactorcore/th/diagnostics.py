"""Warnings raised by the thermal-hydraulic solution (spec "Diagnostics")."""

from __future__ import annotations

import numpy as np

from reactorcore.errors import ModelWarning, Severity, WarningCode
from reactorcore.gas.base import GasModel
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.shapes import Round
from reactorcore.th.correlations import GnielinskiHeatTransfer, LaminarisationIndicators
from reactorcore.th.solution import ChannelProfiles

__all__ = ["ThermalHydraulicDiagnostics"]


class ThermalHydraulicDiagnostics:
    """Collects the warnings for one solution. Each check is a small method."""

    def __init__(self, profiles: ChannelProfiles) -> None:
        self.prof = profiles

    @staticmethod
    def _max(values: np.ndarray) -> float:
        """Largest finite value, or −inf if there is none (a core choked at the entrance)."""
        finite = values[np.isfinite(values)]
        return float(finite.max()) if finite.size else -np.inf

    @staticmethod
    def _min(values: np.ndarray) -> float:
        """Smallest finite value, or +inf if there is none."""
        finite = values[np.isfinite(values)]
        return float(finite.min()) if finite.size else np.inf

    def _where(self, values: np.ndarray) -> str:
        """Label of the channel and z of the largest finite value in a (rows, n_z) array."""
        row, col = np.unravel_index(int(np.nanargmax(values)), values.shape)
        return f"{self.prof.labels[row]}, z={self.prof.z[col]:.3f} m"

    def laminarisation(self) -> list[ModelWarning]:
        K_v, q_plus = self.prof.K_v, self.prof.q_plus
        out = []
        if self._max(K_v) > LaminarisationIndicators.K_V_THRESHOLD:
            out.append(
                ModelWarning(
                    WarningCode.LAMINARISATION,
                    f"acceleration parameter K_v = {self._max(K_v):.2e} exceeds "
                    f"{LaminarisationIndicators.K_V_THRESHOLD:.0e}: turbulent Nu may be optimistic",
                    self._where(K_v),
                )
            )
        if self._max(q_plus) > LaminarisationIndicators.Q_PLUS_THRESHOLD:
            out.append(
                ModelWarning(
                    WarningCode.LAMINARISATION,
                    f"heating parameter q+ = {self._max(q_plus):.2e} exceeds "
                    f"{LaminarisationIndicators.Q_PLUS_THRESHOLD:.0e}: "
                    "turbulent Nu may be optimistic",
                    self._where(q_plus),
                )
            )
        return out

    def correlation_range(self) -> list[ModelWarning]:
        Re = self.prof.Re
        out = []
        if self._max(Re) > GnielinskiHeatTransfer.RE_MAX:
            out.append(
                ModelWarning(
                    WarningCode.CORRELATION_RANGE,
                    f"Re = {self._max(Re):.3g} above Gnielinski's range "
                    f"({GnielinskiHeatTransfer.RE_MAX:.0e})",
                    self._where(Re),
                )
            )
        if self._min(Re) < 1e4:
            out.append(
                ModelWarning(
                    WarningCode.CORRELATION_RANGE,
                    f"Re down to {self._min(Re):.0f}: transitional or laminar flow, where Nu and f "
                    "come from the blend (larger uncertainty)",
                    self._where(-Re),
                    Severity.INFO,
                )
            )
        return out

    def gas_range(self, gas: GasModel) -> list[ModelWarning]:
        T_min, T_max = self._min(self.prof.T), self._max(self.prof.T0)
        if not np.isfinite(T_max):
            return []
        return gas.range_warnings(T_min, T_max, "coolant")

    def material_range(self, materials: MaterialSet) -> list[ModelWarning]:
        T_lo, T_fuel = self._min(self.prof.T_wall), self._max(self.prof.T_fuel_max)
        if not np.isfinite(T_fuel):
            return []
        out = list(materials.fuel.range_warnings(T_lo, T_fuel, "fuel"))
        T_coat = self._max(self.prof.T_coating_max)
        if materials.coating is not None and np.isfinite(T_coat):
            out.extend(materials.coating.range_warnings(T_lo, T_coat, "coating"))
        return out

    @staticmethod
    def equivalent_cylinder(shape: object) -> list[ModelWarning]:
        if isinstance(shape, Round):
            return []
        return [
            ModelWarning(
                WarningCode.EQUIVALENT_CYLINDER,
                "non-round core treated as an equal-area cylinder for the ring layout and the "
                "power shape",
                "core",
            )
        ]

    @staticmethod
    def approximations(has_bypass: bool, prescribed_shape: bool) -> list[ModelWarning]:
        out = []
        if prescribed_shape:
            out.append(
                ModelWarning(
                    WarningCode.APPROXIMATION,
                    "prescribed J0 x cos power shape (no neutronics yet)",
                    "power shape",
                    Severity.INFO,
                )
            )
        if has_bypass:
            out.append(
                ModelWarning(
                    WarningCode.APPROXIMATION,
                    "reflector and drum temperatures from a lumped bypass estimate (plan issue 14)",
                    "bypass",
                )
            )
        return out
