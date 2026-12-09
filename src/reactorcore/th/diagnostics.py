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

    def _where(self, values: np.ndarray) -> str:
        """Label of the channel and z of the largest finite value in a (rows, n_z) array."""
        row, col = np.unravel_index(int(np.nanargmax(values)), values.shape)
        return f"{self.prof.labels[row]}, z={self.prof.z[col]:.3f} m"

    def laminarisation(self) -> list[ModelWarning]:
        K_v, q_plus = self.prof.K_v, self.prof.q_plus
        out = []
        if np.nanmax(K_v) > LaminarisationIndicators.K_V_THRESHOLD:
            out.append(
                ModelWarning(
                    WarningCode.LAMINARISATION,
                    f"acceleration parameter K_v = {np.nanmax(K_v):.2e} exceeds "
                    f"{LaminarisationIndicators.K_V_THRESHOLD:.0e}: turbulent Nu may be optimistic",
                    self._where(K_v),
                )
            )
        if np.nanmax(q_plus) > LaminarisationIndicators.Q_PLUS_THRESHOLD:
            out.append(
                ModelWarning(
                    WarningCode.LAMINARISATION,
                    f"heating parameter q+ = {np.nanmax(q_plus):.2e} exceeds "
                    f"{LaminarisationIndicators.Q_PLUS_THRESHOLD:.0e}: "
                    "turbulent Nu may be optimistic",
                    self._where(q_plus),
                )
            )
        return out

    def correlation_range(self) -> list[ModelWarning]:
        Re = self.prof.Re
        out = []
        if np.nanmax(Re) > GnielinskiHeatTransfer.RE_MAX:
            out.append(
                ModelWarning(
                    WarningCode.CORRELATION_RANGE,
                    f"Re = {np.nanmax(Re):.3g} above Gnielinski's range "
                    f"({GnielinskiHeatTransfer.RE_MAX:.0e})",
                    self._where(Re),
                )
            )
        if np.nanmin(Re) < 1e4:
            out.append(
                ModelWarning(
                    WarningCode.CORRELATION_RANGE,
                    f"Re down to {np.nanmin(Re):.0f}: transitional or laminar flow, where Nu and f "
                    "come from the blend (larger uncertainty)",
                    self._where(-Re),
                    Severity.INFO,
                )
            )
        return out

    def gas_range(self, gas: GasModel) -> list[ModelWarning]:
        T_min = float(np.nanmin(self.prof.T))
        T_max = float(np.nanmax(self.prof.T0))
        return gas.range_warnings(T_min, T_max, "coolant")

    def material_range(self, materials: MaterialSet) -> list[ModelWarning]:
        T_lo = float(np.nanmin(self.prof.T_wall))
        out = list(
            materials.fuel.range_warnings(T_lo, float(np.nanmax(self.prof.T_fuel_max)), "fuel")
        )
        if materials.coating is not None and np.any(np.isfinite(self.prof.T_coating_max)):
            T_hi = float(np.nanmax(self.prof.T_coating_max))
            out.extend(materials.coating.range_warnings(T_lo, T_hi, "coating"))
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
