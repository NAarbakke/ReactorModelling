"""The operating point: air state at the core inlet, and the thermal demand."""

from __future__ import annotations

from dataclasses import dataclass

from reactorcore.errors import InputError
from reactorcore.gas.composition import DRY_AIR, GasComposition
from reactorcore.model.checks import Check

__all__ = ["CoreInlet", "Demand"]


@dataclass(frozen=True, slots=True)
class CoreInlet:
    """Air state in the core inlet plenum (the boundary condition of the model).

    Attributes
    ----------
    p0 : float
        Total pressure [Pa].
    T0 : float
        Total temperature [K].
    mdot : float
        Total mass flow into the core, including the reflector bypass [kg/s]. Zero is allowed: the
        solvers report it as infeasible instead of raising.
    composition : GasComposition
        Mole fractions. Default: dry air.
    """

    p0: float
    T0: float
    mdot: float
    composition: GasComposition = DRY_AIR

    def __post_init__(self) -> None:
        Check.positive("inlet.p0", self.p0)
        Check.positive("inlet.T0", self.T0)
        Check.non_negative("inlet.mdot", self.mdot)


@dataclass(frozen=True, slots=True)
class Demand:
    """Thermal demand: **exactly one** of ``P`` or ``T0_out``.

    Attributes
    ----------
    P : float, optional
        Total thermal power [W], >= 0. P = 0 gives an isothermal result.
    T0_out : float, optional
        Target mixed-out exit total temperature [K]. Then P = ṁ·∫c_p(T)dT, with the real c_p(T).
    """

    P: float | None = None
    T0_out: float | None = None

    def __post_init__(self) -> None:
        if (self.P is None) == (self.T0_out is None):
            raise InputError("demand: give exactly one of P or T0_out")
        if self.P is not None:
            Check.non_negative("demand.P", self.P)
        if self.T0_out is not None:
            Check.positive("demand.T0_out", self.T0_out)
