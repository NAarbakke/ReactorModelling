"""The size mode: the lightest design, within bounds, that is feasible at every envelope point.

Variables are design fields named by dotted path below ``CoreDesign`` (``"channels.pitch"``,
``"fuel.enrichment"``, ``"radial_reflector.thickness"``, ...), each with bounds. Objectives:
``"min_mass"`` (fuel, coating, structure, reflectors and absorbers) or ``"min_fissile_mass"``.

Search:

1. **Coarse grid.** A Latin-hypercube sample (fixed seed, so runs are reproducible) of the
   bounded box. Each sample is evaluated at every envelope point. Its constraint value is
   c = min over the envelope of the feasibility score g (the binding margin fraction, or −1 for
   choking, no critical drum angle, or a design that cannot be built, e.g. drums that do not
   fit).
2. **Refinement.** SLSQP from the lightest feasible sample (or the least infeasible one), in
   variables scaled to [0, 1], minimising the (cheap, smooth) objective subject to one
   inequality per envelope point, g_j ≥ 0, with finite-difference gradients.

**Discontinuities.** Choking and unbuildable designs make g jump to −1. SLSQP's line search
treats the jump as a steep constraint and backs off, so it stops at or near the edge of the
feasible region. The answer is always the lightest *evaluated* feasible point (grid or
optimiser iterate), so a step across a jump can never be returned. A jump inside the box can
hide a lighter region from the optimiser; the coarse grid is what guards against that, so give
it more points for more variables.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from reactorcore.coupling.reactivity import FuelInventory
from reactorcore.errors import InputError
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.design import CoreDesign
from reactorcore.model.operating_point import CoreInlet, Demand
from reactorcore.model.requirements import HotChannelFactors, Limits, Mission
from reactorcore.model.scenario import Scenario
from reactorcore.model.settings import SolverSettings
from reactorcore.modes.capability import feasibility_score
from reactorcore.modes.evaluate import CoreModel
from reactorcore.modes.sweep import ScenarioPatch
from reactorcore.neutronics.layout import CoreNeutronicsLayout
from reactorcore.neutronics.xslib import XSLibrary
from reactorcore.results import CoreResult

__all__ = ["CoreMass", "Sizer", "SizingResult", "SizingSample", "size"]

#: Reference temperature of the card densities used for masses [K].
T_MASS = 293.15


class CoreMass:
    """Masses of a design from its neutronics layout (every material, every zone) [kg]."""

    def __init__(self, materials: MaterialSet) -> None:
        self.cards = {c.id: c for c in materials.cards()}

    def of(self, design: CoreDesign) -> float:
        """Total mass: fuel, coating, structure, reflectors and absorbers."""
        lay = CoreNeutronicsLayout.from_design(design)
        vol = lay.mesh.volumes
        return float(
            sum(
                np.sum(frac * vol) * self.cards[m].get("density")(T_MASS)
                for m, frac in lay.fractions(90.0).items()
            )
        )

    def fissile(self, design: CoreDesign) -> float:
        """U-235 mass."""
        lay = CoreNeutronicsLayout.from_design(design)
        card = self.cards[lay.fuel_material]
        fuel = float(np.sum(lay.fractions(90.0)[lay.fuel_material] * lay.mesh.volumes))
        mass = fuel * float(card.get("density")(T_MASS))
        return mass * FuelInventory.fissile_fraction(card.composition, lay.fuel_enrichment)


@dataclass(frozen=True)
class SizingSample:
    """One evaluated design: variables, objective [kg], constraint c and whether feasible."""

    variables: dict[str, float]
    objective: float
    constraint: float
    feasible: bool
    reason: str = ""


@dataclass(frozen=True)
class SizingResult:
    """Outcome of :func:`size`.

    Attributes
    ----------
    feasible : bool
    design : CoreDesign
        The lightest feasible design (the least infeasible one if none is feasible).
    variables : dict
    objective : float
    results : list of CoreResult
        The evaluation at each envelope point for ``design``.
    samples : list of SizingSample
        Every design evaluated (grid, then optimiser).
    reason : str
        Why the best design is infeasible (empty when feasible).
    """

    feasible: bool
    design: CoreDesign
    variables: dict[str, float]
    objective: float
    results: list[CoreResult]
    samples: list[SizingSample] = field(default_factory=list)
    reason: str = ""


class Sizer:
    """Evaluates candidate designs over the envelope, with memoisation, and runs the search."""

    def __init__(
        self,
        envelope: Sequence[tuple[CoreInlet, Demand]],
        design: CoreDesign,
        bounds: Mapping[str, tuple[float, float]],
        limits: Limits,
        settings: SolverSettings,
        hot_channel_factors: HotChannelFactors,
        mission: Mission | None = None,
        objective: str = "min_mass",
        library: XSLibrary | None = None,
    ) -> None:
        if not envelope:
            raise InputError("size: the envelope needs at least one operating point")
        if not bounds:
            raise InputError("size: give at least one design variable with bounds")
        if objective not in ("min_mass", "min_fissile_mass"):
            raise InputError(f"size: unknown objective '{objective}'")
        for path, (lo, hi) in bounds.items():
            if not lo < hi:
                raise InputError(f"size: bounds of '{path}' must have lo < hi")
        self.envelope = list(envelope)
        self.base = design
        self.names = list(bounds)
        self.lo = np.array([bounds[n][0] for n in self.names])
        self.hi = np.array([bounds[n][1] for n in self.names])
        self.limits, self.settings, self.hcf, self.mission = (
            limits,
            settings,
            hot_channel_factors,
            mission,
        )
        self.objective_name = objective
        self.library = library
        self.samples: list[SizingSample] = []
        self._memo: dict[
            tuple[float, ...], tuple[SizingSample, list[CoreResult], CoreDesign | None]
        ] = {}

    # --- one design -------------------------------------------------------------------------
    def variables(self, u: np.ndarray) -> dict[str, float]:
        x = self.lo + np.clip(u, 0.0, 1.0) * (self.hi - self.lo)
        return {n: float(v) for n, v in zip(self.names, x, strict=True)}

    def design(self, variables: Mapping[str, float]) -> CoreDesign:
        out = self.base
        for path, value in variables.items():
            out = ScenarioPatch.apply(out, path, value)
        return out

    def assess(self, u: np.ndarray) -> tuple[SizingSample, list[CoreResult], CoreDesign | None]:
        key = tuple(np.round(np.clip(u, 0.0, 1.0), 12))
        if key in self._memo:
            return self._memo[key]
        variables = self.variables(np.asarray(key))
        try:
            design = self.design(variables)
            materials = MaterialSet.for_design(design)
        except InputError as exc:
            sample = SizingSample(variables, math.inf, -1.0, False, str(exc))
            self.samples.append(sample)
            self._memo[key] = (sample, [], None)
            return self._memo[key]
        mass = CoreMass(materials)
        objective = mass.of(design) if self.objective_name == "min_mass" else mass.fissile(design)
        results = []
        for inlet, demand in self.envelope:
            scn = Scenario(
                name="size",
                inlet=inlet,
                demand=demand,
                design=design,
                limits=self.limits,
                settings=self.settings,
                hot_channel_factors=self.hcf,
                mission=self.mission,
            )
            model = CoreModel(scn, materials, self.library)
            if self.library is None and model.coupled:
                self.library = model.library
            results.append(model.evaluate())
        scores = [feasibility_score(r) for r in results]
        worst = int(np.argmin(scores))
        sample = SizingSample(
            variables,
            objective,
            float(scores[worst]),
            all(r.feasible for r in results),
            results[worst].infeasible_reason,
        )
        self.samples.append(sample)
        self._memo[key] = (sample, results, design)
        return self._memo[key]

    # --- search -----------------------------------------------------------------------------
    def run(self, n_initial: int, max_iter: int, seed: int = 0) -> SizingResult:
        dim = len(self.names)
        grid = qmc.LatinHypercube(d=dim, seed=seed).random(n_initial)
        for u in grid:
            self.assess(u)
        start = self._best_u()
        scale = self._objective_scale()

        def objective(u: np.ndarray) -> float:
            return self.assess(u)[0].objective / scale

        def constraints(u: np.ndarray) -> np.ndarray:
            _, results, _ = self.assess(u)
            if not results:
                return np.full(len(self.envelope), -1.0)
            return np.array([feasibility_score(r) for r in results])

        finite = [s for s in self.samples if math.isfinite(s.objective)]
        if finite:
            minimize(
                objective,
                start,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * dim,
                constraints=[{"type": "ineq", "fun": constraints}],
                options={"maxiter": max_iter, "eps": 1e-3},
            )
        return self._result()

    def _objective_scale(self) -> float:
        finite = [s.objective for s in self.samples if math.isfinite(s.objective)]
        return max(finite) if finite else 1.0

    def _best_u(self) -> np.ndarray:
        best = self._best_sample()
        x = np.array([best.variables[n] for n in self.names], dtype=np.float64)
        return np.asarray((x - self.lo) / (self.hi - self.lo), dtype=np.float64)

    def _best_sample(self) -> SizingSample:
        feasible = [s for s in self.samples if s.feasible]
        if feasible:
            return min(feasible, key=lambda s: s.objective)
        return max(self.samples, key=lambda s: (s.constraint, -s.objective))

    def _result(self) -> SizingResult:
        best = self._best_sample()
        _, results, design = self.assess(self._best_u())
        return SizingResult(
            feasible=best.feasible,
            design=design if design is not None else self.base,
            variables=best.variables,
            objective=best.objective,
            results=results,
            samples=list(self.samples),
            reason="" if best.feasible else best.reason,
        )


def size(
    envelope: Sequence[tuple[CoreInlet, Demand]],
    design: CoreDesign,
    design_bounds: Mapping[str, tuple[float, float]],
    limits: Limits,
    settings: SolverSettings | None = None,
    hot_channel_factors: HotChannelFactors | None = None,
    objective: str = "min_mass",
    mission: Mission | None = None,
    library: XSLibrary | None = None,
    n_initial: int | None = None,
    max_iter: int = 30,
) -> SizingResult:
    """Lightest design within ``design_bounds`` (dotted paths below ``design``) feasible at every
    (inlet, demand) of ``envelope`` (spec mode ``size``).

    ``n_initial`` grid points (default 4 per variable, at least 6) seed the optimiser.
    """
    sizer = Sizer(
        envelope,
        design,
        design_bounds,
        limits,
        settings or SolverSettings(),
        hot_channel_factors or HotChannelFactors(),
        mission,
        objective,
        library,
    )
    n = n_initial if n_initial is not None else max(6, 4 * len(design_bounds))
    return sizer.run(n, max_iter)
