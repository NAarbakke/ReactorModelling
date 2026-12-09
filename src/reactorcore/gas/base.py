"""The interface every gas model provides to the thermal-hydraulics.

All quantities are per unit **mass**, in SI: J/(kg·K), J/kg, Pa·s, W/(m·K). Every method is
vectorised over ``T``. A scalar input gives a 0-d array, so use ``float(...)`` to unwrap it.

The property methods do no range checking, which keeps them fast inside ODE right-hand sides.
Callers check the final profiles once with :meth:`GasModel.range_warnings`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from reactorcore.errors import ModelWarning

__all__ = ["P_REF", "FloatArray", "GasModel"]

FloatArray = npt.NDArray[np.float64]

#: Standard-state pressure for entropy [Pa] (1 bar, the NASA/Burcat convention).
P_REF = 1.0e5


@runtime_checkable
class GasModel(Protocol):
    """Thermodynamic and transport properties of the coolant gas."""

    @property
    def R(self) -> float:
        """Specific gas constant [J/(kg·K)]."""
        ...

    def cp(self, T: npt.ArrayLike) -> FloatArray:
        """Isobaric specific heat c_p(T) [J/(kg·K)]."""
        ...

    def h(self, T: npt.ArrayLike) -> FloatArray:
        """Specific enthalpy h(T) [J/kg]. Only differences are meaningful."""
        ...

    def s(self, T: npt.ArrayLike, p: npt.ArrayLike) -> FloatArray:
        """Specific entropy s(T, p) [J/(kg·K)]. Only differences are meaningful."""
        ...

    def gamma(self, T: npt.ArrayLike) -> FloatArray:
        """Ratio of specific heats c_p/c_v [-]."""
        ...

    def mu(self, T: npt.ArrayLike) -> FloatArray:
        """Dynamic viscosity [Pa·s]."""
        ...

    def k(self, T: npt.ArrayLike) -> FloatArray:
        """Thermal conductivity [W/(m·K)]."""
        ...

    def T_from_h(self, h: npt.ArrayLike) -> FloatArray:
        """Temperature [K] for a given specific enthalpy (the inverse of :meth:`h`)."""
        ...

    def range_warnings(self, T_min: float, T_max: float, where: str = "") -> list[ModelWarning]:
        """Warnings for temperatures in [T_min, T_max] [K] that lie outside the fits' validity."""
        ...
