"""Coolant gas properties.

* :class:`ThermallyPerfectMixture` (``air()``) is the default, with real c_p(T).
* :class:`CaloricallyPerfectGas` has constant γ and is for the analytic tests only.
* :class:`GasModel` is the interface both provide.
"""

from reactorcore.gas.air import ThermallyPerfectMixture, air
from reactorcore.gas.base import P_REF, GasModel
from reactorcore.gas.composition import DRY_AIR, GasComposition
from reactorcore.gas.perfect import CaloricallyPerfectGas

__all__ = [
    "DRY_AIR",
    "P_REF",
    "CaloricallyPerfectGas",
    "GasComposition",
    "GasModel",
    "ThermallyPerfectMixture",
    "air",
]
