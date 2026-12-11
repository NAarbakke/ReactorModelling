"""The evaluate mode: solve one design at one operating point and check it against the limits.

By default the neutronics and thermal-hydraulics are coupled (:mod:`reactorcore.coupling`): the
drums are set for criticality at the hot state, and the reactivity margins are checked with the
thermal ones. ``settings.power_shape = "prescribed"`` keeps the Phase 2 shape (no neutronics).
"""

from __future__ import annotations

import math

from reactorcore.coupling.picard import CoupledSolution, CoupledSolver
from reactorcore.coupling.reactivity import BurnupAllowance, NeutronicsReport, ReactivityAnalysis
from reactorcore.errors import InputError, ModelWarning, Severity, WarningCode, log_warnings
from reactorcore.gas import ThermallyPerfectMixture
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.design import CoreDesign
from reactorcore.model.operating_point import CoreInlet, Demand
from reactorcore.model.requirements import HotChannelFactors, Limits, Mission
from reactorcore.model.scenario import Scenario
from reactorcore.model.settings import SolverSettings
from reactorcore.modes.margins import ReactivityMargins, ThermalHydraulicMargins
from reactorcore.neutronics.uncertainty import CrossCheckRecord
from reactorcore.neutronics.xslib import XSLibrary
from reactorcore.results import CoreResult, Provenance, code_version, find_binding
from reactorcore.th.core_th import CoreThermalHydraulics
from reactorcore.th.solution import ThermalHydraulicSolution

__all__ = ["CoreModel", "evaluate"]

#: Cross-section library id recorded in provenance with the prescribed power shape.
NO_XS_LIBRARY = "none (prescribed power shape)"


class CoreModel:
    """A scenario, ready to evaluate. Materials (and the library) are loaded once.

    Parameters
    ----------
    scenario : Scenario
    materials : MaterialSet, optional
        Default: the bundled cards named by the design.
    library : XSLibrary, optional
        Default: the bundled library ``settings.xs_library``, loaded when first needed.
    """

    def __init__(
        self,
        scenario: Scenario,
        materials: MaterialSet | None = None,
        library: XSLibrary | None = None,
    ) -> None:
        self.scenario = scenario
        self.materials = materials or MaterialSet.for_design(scenario.design)
        self._library = library

    @property
    def coupled(self) -> bool:
        return self.scenario.settings.power_shape == "coupled"

    @property
    def library(self) -> XSLibrary:
        if self._library is None:
            self._library = XSLibrary.bundled(self.scenario.settings.xs_library)
        return self._library

    def power(self) -> float:
        """Total thermal power [W] for the demand: given, or ṁ (h(T0_out) − h(T0_in))."""
        demand, inlet = self.scenario.demand, self.scenario.inlet
        if demand.P is not None:
            return demand.P
        assert demand.T0_out is not None
        if demand.T0_out < inlet.T0:
            raise InputError("demand.T0_out is below the inlet total temperature")
        gas = ThermallyPerfectMixture(inlet.composition)
        return inlet.mdot * float(gas.h(demand.T0_out) - gas.h(inlet.T0))

    def provenance(self) -> Provenance:
        return Provenance(
            code_version=code_version(),
            xs_library=self.library.id if self.coupled else NO_XS_LIBRARY,
            material_versions=self.materials.versions(),
            scenario=self.scenario.to_dict(),
        )

    def evaluate(self) -> CoreResult:
        """Solve and check the scenario. Physical outcomes (choking, zero flow, violated limits,
        a core that cannot be made critical) are reported in the result, not raised."""
        scn = self.scenario
        P = self.power()
        if scn.inlet.mdot <= 0.0:
            return self._infeasible(P, "no coolant flow (inlet.mdot = 0)")
        if not self.coupled:
            th = CoreThermalHydraulics(
                scn.design, scn.settings, scn.hot_channel_factors, self.materials
            ).solve(scn.inlet, P)
            split = th.flow_split
            return self._result(
                P, th, split.converged, split.iterations, split.residual_history, []
            )

        solver = CoupledSolver(
            scn.design, scn.settings, scn.hot_channel_factors, self.materials, self.library
        )
        warm = scn.settings.warm_start
        coupled = solver.solve(
            scn.inlet, P, warm_start=getattr(warm, "coupled", None) if warm is not None else None
        )
        report = (
            None
            if coupled.outcome == "choked"
            else ReactivityAnalysis(solver).analyse(coupled, scn.inlet)
        )
        return self._result(
            P,
            coupled.th,
            coupled.converged and coupled.th.flow_split.converged,
            coupled.iterations,
            [h["q"] for h in coupled.residual_history],
            self._reactivity_reasons(coupled),
            coupled,
            report,
        )

    @staticmethod
    def _reactivity_reasons(coupled: CoupledSolution) -> list[str]:
        if coupled.outcome == "insufficient_reactivity":
            return [f"insufficient reactivity: k = {coupled.k:.4f} with the drums out"]
        if coupled.outcome == "cannot_shut_down":
            return [f"cannot be made critical: k = {coupled.k:.4f} with the drums in"]
        if coupled.outcome == "fixed" and coupled.k < 1.0:
            return [f"insufficient reactivity: k = {coupled.k:.4f} at the fixed drum angle"]
        if coupled.outcome == "choked":
            return []  # the thermal-hydraulic result already says where it choked
        if not coupled.converged:
            return ["coupled iteration did not converge"]
        return []

    def _burnup_warning(self) -> list[ModelWarning]:
        if self.scenario.mission is None:
            return []
        return [
            ModelWarning(
                WarningCode.PLACEHOLDER_DATA,
                "burnup reactivity allowance is a placeholder: "
                f"{BurnupAllowance.SENSITIVITY} x {BurnupAllowance.G_PER_MWD * 1e3:.1f} g/MWd "
                "x E / M_fissile (Phase 6 replaces it)",
                severity=Severity.WARNING,
            )
        ]

    def _result(
        self,
        P: float,
        th: ThermalHydraulicSolution,
        converged: bool,
        iterations: int,
        history: list[float],
        reasons: list[str],
        coupled: CoupledSolution | None = None,
        report: NeutronicsReport | None = None,
    ) -> CoreResult:
        scn = self.scenario
        margins = ThermalHydraulicMargins(scn.limits, self.materials).build(th)
        warnings = list(coupled.warnings if coupled is not None else th.warnings)
        if coupled is not None:
            warnings += CrossCheckRecord.reference().warnings()
        if report is not None:
            margins += ReactivityMargins(scn.limits, scn.mission).build(report)
            warnings += self._burnup_warning()
        margins, binding = find_binding(margins)

        reasons = list(reasons)
        if th.choked:
            reasons.append(f"choked at {th.choke_location}")
        if not th.flow_split.converged:
            reasons.append("flow split did not converge")
        reasons.extend(f"{m.name} limit not met" for m in margins if not m.satisfied)
        log_warnings(warnings, "reactorcore.evaluate")
        return CoreResult(
            P=P,
            feasible=not reasons,
            infeasible_reason="; ".join(reasons),
            margins={m.name: m for m in margins},
            binding=binding,
            choked=th.choked,
            choke_location=th.choke_location,
            converged=converged,
            iterations=iterations,
            residual_history=history,
            warnings=warnings,
            provenance=self.provenance(),
            th=th,
            coupled=coupled,
            neutronics=report,
        )

    def _infeasible(self, P: float, reason: str) -> CoreResult:
        return CoreResult(
            P=P if math.isfinite(P) else math.nan,
            feasible=False,
            infeasible_reason=reason,
            margins={},
            binding=None,
            choked=False,
            choke_location="",
            converged=False,
            iterations=0,
            residual_history=[],
            warnings=self.materials.warnings(),
            provenance=self.provenance(),
        )


def evaluate(
    inlet: CoreInlet,
    demand: Demand,
    design: CoreDesign,
    limits: Limits,
    settings: SolverSettings | None = None,
    hot_channel_factors: HotChannelFactors | None = None,
    mission: Mission | None = None,
) -> CoreResult:
    """Check one design at one operating point (spec mode ``evaluate``).

    Equivalent to ``CoreModel(Scenario(...)).evaluate()``.
    """
    scenario = Scenario(
        name="evaluate",
        inlet=inlet,
        demand=demand,
        design=design,
        limits=limits,
        settings=settings or SolverSettings(),
        hot_channel_factors=hot_channel_factors or HotChannelFactors(),
        mission=mission,
    )
    return CoreModel(scenario).evaluate()
