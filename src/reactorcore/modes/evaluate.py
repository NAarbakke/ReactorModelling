"""The evaluate mode: solve one design at one operating point and check it against the limits.

Phase 2 uses the prescribed power shape. From Phase 4 the same entry point runs the coupled
neutronics and thermal-hydraulics.
"""

from __future__ import annotations

import math

from reactorcore.errors import InputError, log_warnings
from reactorcore.gas import ThermallyPerfectMixture
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.design import CoreDesign
from reactorcore.model.operating_point import CoreInlet, Demand
from reactorcore.model.requirements import HotChannelFactors, Limits, Mission
from reactorcore.model.scenario import Scenario
from reactorcore.model.settings import SolverSettings
from reactorcore.modes.margins import ThermalHydraulicMargins
from reactorcore.results import CoreResult, Provenance, code_version, find_binding
from reactorcore.th.core_th import CoreThermalHydraulics

__all__ = ["CoreModel", "evaluate"]

#: Cross-section library id recorded in provenance until the neutronics exists (Phase 3).
NO_XS_LIBRARY = "none (prescribed power shape)"


class CoreModel:
    """A scenario, ready to evaluate. Materials are loaded once, on construction.

    Parameters
    ----------
    scenario : Scenario
    materials : MaterialSet, optional
        Default: the bundled cards named by the design.
    """

    def __init__(self, scenario: Scenario, materials: MaterialSet | None = None) -> None:
        self.scenario = scenario
        self.materials = materials or MaterialSet.for_design(scenario.design)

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
            xs_library=NO_XS_LIBRARY,
            material_versions=self.materials.versions(),
            scenario=self.scenario.to_dict(),
        )

    def evaluate(self) -> CoreResult:
        """Solve and check the scenario. Physical outcomes (choking, zero flow, violated limits) are
        reported in the result, not raised."""
        scn = self.scenario
        P = self.power()
        if scn.inlet.mdot <= 0.0:
            return self._infeasible(P, "no coolant flow (inlet.mdot = 0)")

        th = CoreThermalHydraulics(
            scn.design, scn.settings, scn.hot_channel_factors, self.materials
        )
        solution = th.solve(scn.inlet, P)
        margins, binding = find_binding(
            ThermalHydraulicMargins(scn.limits, self.materials).build(solution)
        )

        reasons = []
        if solution.choked:
            reasons.append(f"choked at {solution.choke_location}")
        if not solution.flow_split.converged:
            reasons.append("flow split did not converge")
        reasons.extend(f"{m.name} limit not met" for m in margins if not m.satisfied)
        log_warnings(solution.warnings, "reactorcore.evaluate")
        return CoreResult(
            P=P,
            feasible=not reasons,
            infeasible_reason="; ".join(reasons),
            margins={m.name: m for m in margins},
            binding=binding,
            choked=solution.choked,
            choke_location=solution.choke_location,
            converged=solution.flow_split.converged,
            iterations=solution.flow_split.iterations,
            residual_history=solution.flow_split.residual_history,
            warnings=solution.warnings,
            provenance=self.provenance(),
            th=solution,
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
