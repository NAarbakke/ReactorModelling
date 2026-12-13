"""What the design must achieve: limits, hot-channel factors and the mission."""

from __future__ import annotations

from dataclasses import dataclass

from reactorcore.errors import InputError
from reactorcore.model.checks import Check

__all__ = ["HotChannelFactors", "Limits", "Mission"]


@dataclass(frozen=True, slots=True)
class HotChannelFactors:
    """Engineering hot-channel factors, applied to the hot channel only. A value >= 1 is adverse.

    Attributes
    ----------
    power : float
        Local q''' is multiplied by this.
    flow : float
        The hot channel's flow is divided by this.
    k_fuel : float
        Fuel conductivity is divided by this.
    diameter : float
        Channel diameter is divided by this (a smaller channel is adverse).
    """

    power: float = 1.0
    flow: float = 1.0
    k_fuel: float = 1.0
    diameter: float = 1.0

    def __post_init__(self) -> None:
        for name in ("power", "flow", "k_fuel", "diameter"):
            Check.positive(f"hot_channel_factors.{name}", getattr(self, name))


@dataclass(frozen=True, slots=True)
class Mission:
    """Energy delivered over the mission [MW·day], at full power (so it lasts E / P). Sets the
    burnup reactivity allowance (:mod:`reactorcore.depletion.mission`; the short chain is built for
    missions of up to 48 h)."""

    energy_MWd: float

    def __post_init__(self) -> None:
        Check.non_negative("mission.energy_MWd", self.energy_MWd)


@dataclass(frozen=True, slots=True)
class Limits:
    """Design limits. ``None`` means: take it from the material card (for temperatures), or leave
    it unchecked, which produces a warning.

    Reactivities are dimensionless Δk/k (0.01 = 1000 pcm).

    Attributes
    ----------
    T_fuel_max, T_coating_max, T_reflector_max, T_drum_max : float, optional
        Maximum temperatures [K]. Default: ``T_max`` from the material card.
    stress_fraction_max : float, optional
        Maximum peak thermal stress, as a fraction of fracture strength [-].
    mach_max : float, optional
        Maximum local Mach number [-].
    dp0_over_p0_max : float, optional
        Maximum core total-pressure loss Δp0/p0_in [-].
    excess_reactivity_min : float, optional
        Minimum hot excess reactivity with the drums out [Δk/k].
    shutdown_margin_min : float, optional
        Minimum cold shutdown margin with the drums in [Δk/k], positive = subcritical.
    shutdown_one_drum_stuck : bool
        Evaluate the shutdown margin with the most valuable drum stuck out (approximate in R-Z).
    """

    T_fuel_max: float | None = None
    T_coating_max: float | None = None
    T_reflector_max: float | None = None
    T_drum_max: float | None = None
    stress_fraction_max: float | None = None
    mach_max: float | None = None
    dp0_over_p0_max: float | None = None
    excess_reactivity_min: float | None = None
    shutdown_margin_min: float | None = None
    shutdown_one_drum_stuck: bool = False

    def __post_init__(self) -> None:
        for name in (
            "T_fuel_max",
            "T_coating_max",
            "T_reflector_max",
            "T_drum_max",
            "stress_fraction_max",
            "mach_max",
            "dp0_over_p0_max",
        ):
            value = getattr(self, name)
            if value is not None:
                Check.positive(f"limits.{name}", value)
        if self.mach_max is not None and self.mach_max >= 1.0:
            raise InputError("limits.mach_max must be < 1 (subsonic channels)")
        if self.dp0_over_p0_max is not None and self.dp0_over_p0_max >= 1.0:
            raise InputError("limits.dp0_over_p0_max must be < 1")
