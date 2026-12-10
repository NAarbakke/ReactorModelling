"""The capability mode: the largest total power P_max a design can take within every limit.

Search (spec: "bracket P, then bisect"):

1. Score each power by g(P) = the binding margin fraction when the only failures are margins,
   and −1 when the result is infeasible for another reason (choking, no critical drum angle,
   non-convergence). g ≥ 0 exactly when the result is feasible.
2. Bracket: from a first guess, double P until g < 0, or halve it until g ≥ 0.
3. Brent's method on g between the bracket ends. It needs no continuity: where g jumps (choking)
   it converges to the jump like bisection; where g is smooth it converges much faster.

P_max is the largest feasible power evaluated, so the reported result is always feasible. Each
evaluation warm-starts from the nearest one already solved.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from scipy.optimize import brentq

from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.design import CoreDesign
from reactorcore.model.operating_point import CoreInlet, Demand
from reactorcore.model.requirements import HotChannelFactors, Limits, Mission
from reactorcore.model.scenario import Scenario
from reactorcore.model.settings import SolverSettings
from reactorcore.modes.evaluate import CoreModel
from reactorcore.neutronics.xslib import XSLibrary
from reactorcore.results import CoreResult

__all__ = ["CapabilityResult", "CapabilitySearch", "capability", "feasibility_score"]


@dataclass(frozen=True)
class CapabilityResult:
    """Outcome of the capability search.

    Attributes
    ----------
    P_max : float
        Largest feasible total power found [W]; 0 if no power is feasible.
    binding : str or None
        The limit that stops P from rising (the binding margin at P_max), or None.
    result : CoreResult
        The evaluation at P_max (at the lowest power tried when nothing is feasible).
    evaluations : int
    history : list of (float, bool)
        Every power evaluated and whether it was feasible, in order.
    """

    P_max: float
    binding: str | None
    result: CoreResult
    evaluations: int
    history: list[tuple[float, bool]] = field(default_factory=list)


def feasibility_score(result: CoreResult) -> float:
    """g: the binding margin fraction when only margins fail (≥ 0 exactly when feasible), and −1
    when the result is infeasible for another reason (choked, no critical drum angle, not
    converged, ...)."""
    reasons = [x for x in result.infeasible_reason.split("; ") if x]
    if any(not x.endswith(" limit not met") for x in reasons):
        return -1.0
    if not result.margins:
        return 1.0
    return min(m.margin_fraction for m in result.margins.values())


class CapabilitySearch:
    """Bracket-and-Brent search for P_max on one design.

    Parameters
    ----------
    scenario : Scenario
        Inlet, design, limits and settings; its demand is replaced at every evaluation.
    library : XSLibrary, optional
        For the coupled power shape (default: the bundled ``settings.xs_library``).
    rtol : float
        Relative tolerance on P_max.
    """

    #: Factor by which the bracket grows or shrinks.
    STEP = 2.0
    #: Give up shrinking below this fraction of the first guess.
    P_MIN_FRACTION = 1e-4
    #: Give up growing beyond this multiple of the first guess.
    P_MAX_FACTOR = 1e4

    def __init__(
        self, scenario: Scenario, library: XSLibrary | None = None, rtol: float = 1e-3
    ) -> None:
        self.scenario = scenario
        self.materials = MaterialSet.for_design(scenario.design)
        self.library = library
        self.rtol = rtol
        self.results: dict[float, CoreResult] = {}
        self.history: list[tuple[float, bool]] = []

    def first_guess(self) -> float:
        """P that heats the inlet flow by 300 K at c_p ≈ 1100 J/(kg·K) [W]."""
        return self.scenario.inlet.mdot * 1100.0 * 300.0

    def evaluate(self, P: float) -> CoreResult:
        if P in self.results:
            return self.results[P]
        scn = self.scenario
        settings = scn.settings
        if self.results:
            nearest = min(self.results, key=lambda p: abs(p - P))
            settings = replace(settings, warm_start=self.results[nearest])
        model = CoreModel(
            replace(scn, demand=Demand(P=P), settings=settings), self.materials, self.library
        )
        if self.library is None and model.coupled:
            self.library = model.library  # load once, reuse for every evaluation
        result = model.evaluate()
        self.results[P] = result
        self.history.append((P, result.feasible))
        return result

    def score(self, P: float) -> float:
        return feasibility_score(self.evaluate(P))

    def run(self) -> CapabilityResult:
        P = self.first_guess()
        if self.score(P) >= 0.0:
            lo = P
            hi = P * self.STEP
            while self.score(hi) >= 0.0:
                if hi > self.P_MAX_FACTOR * P:
                    raise RuntimeError("capability: no limit binds; set limits to bound P")
                lo, hi = hi, hi * self.STEP
        else:
            hi = P
            lo = P / self.STEP
            while self.score(lo) < 0.0:
                if lo < self.P_MIN_FRACTION * P:
                    return self._result(None, lo)
                hi, lo = lo, lo / self.STEP
        brentq(self.score, lo, hi, xtol=self.rtol * lo, rtol=self.rtol)
        feasible = [p for p, ok in self.history if ok]
        return self._result(max(feasible), lo)

    def _result(self, P_max: float | None, P_low: float) -> CapabilityResult:
        if P_max is None:
            result = self.results[P_low]
            return CapabilityResult(0.0, result.binding, result, len(self.results), self.history)
        result = self.results[P_max]
        return CapabilityResult(P_max, result.binding, result, len(self.results), self.history)


def capability(
    inlet: CoreInlet,
    design: CoreDesign,
    limits: Limits,
    settings: SolverSettings | None = None,
    hot_channel_factors: HotChannelFactors | None = None,
    mission: Mission | None = None,
    library: XSLibrary | None = None,
) -> CapabilityResult:
    """Largest power the design takes at this inlet state within every limit (spec mode
    ``capability``)."""
    scenario = Scenario(
        name="capability",
        inlet=inlet,
        demand=Demand(P=0.0),
        design=design,
        limits=limits,
        settings=settings or SolverSettings(),
        hot_channel_factors=hot_channel_factors or HotChannelFactors(),
        mission=mission,
    )
    return CapabilitySearch(scenario, library).run()
