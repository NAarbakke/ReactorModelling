"""Margins to every limit that applies, from a thermal-hydraulic solution.

A temperature limit left as ``None`` in :class:`~reactorcore.model.requirements.Limits` falls back
to ``T_max`` on the relevant material card. Other limits left as ``None`` are not checked.
"""

from __future__ import annotations

import numpy as np

from reactorcore.coupling.reactivity import BurnupAllowance, NeutronicsReport
from reactorcore.materials.card import MaterialCard
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.requirements import Limits, Mission
from reactorcore.results import Margin
from reactorcore.th.solution import ThermalHydraulicSolution

__all__ = ["ReactivityMargins", "ThermalHydraulicMargins"]


class ThermalHydraulicMargins:
    """Builds the Phase 2 margins: temperatures, stress, Mach and total-pressure loss."""

    def __init__(self, limits: Limits, materials: MaterialSet) -> None:
        self.limits = limits
        self.materials = materials

    @staticmethod
    def _card_limit(override: float | None, card: MaterialCard | None) -> float | None:
        if override is not None:
            return override
        if card is not None and card.has("T_max"):
            return float(card.get("T_max")(300.0))
        return None

    @staticmethod
    def _peak(values: np.ndarray, labels: list[str], z: np.ndarray) -> tuple[float, str]:
        """Largest finite value of a (rows, n_z) array and where it is."""
        if not np.any(np.isfinite(values)):
            return float("nan"), ""
        row, col = np.unravel_index(int(np.nanargmax(values)), values.shape)
        return float(values[row, col]), f"{labels[row]}, z={z[col]:.3f} m"

    def build(self, th: ThermalHydraulicSolution) -> list[Margin]:
        lim, mats = self.limits, self.materials
        prof = th.profiles
        out: list[Margin] = []

        def add(name: str, value: float, limit: float | None, units: str, location: str) -> None:
            if limit is not None:
                out.append(Margin(name, value, limit, "max", units, location))

        value, where = self._peak(prof.T_fuel_max, prof.labels, prof.z)
        add("T_fuel_max", value, self._card_limit(lim.T_fuel_max, mats.fuel), "K", where)
        if mats.coating is not None:
            value, where = self._peak(prof.T_coating_max, prof.labels, prof.z)
            add(
                "T_coating_max",
                value,
                self._card_limit(lim.T_coating_max, mats.coating),
                "K",
                where,
            )
        if th.bypass.mdot > 0.0:
            T_surface = th.bypass.T_surface_max
            add(
                "T_reflector_max",
                T_surface,
                self._card_limit(lim.T_reflector_max, mats.radial_reflector),
                "K",
                "reflector (lumped bypass estimate)",
            )
            if mats.drum_absorber is not None:
                add(
                    "T_drum_max",
                    T_surface,
                    self._card_limit(lim.T_drum_max, mats.drum_absorber),
                    "K",
                    "drums (lumped bypass estimate)",
                )
        s = th.structure
        add("stress_fraction", s.stress_fraction, lim.stress_fraction_max, "-", s.location)
        value, where = self._peak(prof.M, prof.labels, prof.z)
        add("mach_max", value, lim.mach_max, "-", where)
        add("dp0_over_p0", th.exit.dp0_over_p0, lim.dp0_over_p0_max, "-", "core (mixed out)")
        return out


class ReactivityMargins:
    """Hot excess reactivity and cold shutdown margin against their minimum limits [Δk/k].

    The excess limit is raised by the burnup allowance of the mission, when one is given.
    Limits left as ``None`` are not checked.
    """

    def __init__(self, limits: Limits, mission: Mission | None = None) -> None:
        self.limits = limits
        self.mission = mission

    def burnup_allowance(self, report: NeutronicsReport) -> float:
        """Reactivity to hold for the mission [Δk/k]: the depletion estimate when the report has
        one, else the placeholder correlation."""
        if self.mission is None:
            return 0.0
        if report.burnup is not None:
            return report.burnup.allowance_pcm * 1e-5
        return BurnupAllowance.reactivity(self.mission.energy_MWd, report.fissile_mass_kg)

    def build(self, report: NeutronicsReport) -> list[Margin]:
        lim = self.limits
        out: list[Margin] = []
        if lim.excess_reactivity_min is not None:
            allowance = self.burnup_allowance(report)
            where = "drums out, hot" + (f" (incl. burnup {allowance:.4f})" if allowance else "")
            out.append(
                Margin(
                    "excess_reactivity",
                    report.excess_reactivity_pcm * 1e-5,
                    lim.excess_reactivity_min + allowance,
                    "min",
                    "dk/k",
                    where,
                )
            )
        if lim.shutdown_margin_min is not None:
            out.append(
                Margin(
                    "shutdown_margin",
                    report.shutdown_margin_pcm * 1e-5,
                    lim.shutdown_margin_min,
                    "min",
                    "dk/k",
                    "drums in, cold (inlet temperature)",
                )
            )
        return out
