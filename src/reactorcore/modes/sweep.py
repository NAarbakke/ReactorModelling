"""The sweep mode: evaluate a two-variable grid of scenarios, for the design-space map.

Each axis names a scenario field by its dotted path (``"design.channels.pitch"``,
``"design.fuel.enrichment"``, ``"inlet.mdot"``, ``"demand.P"``, ...). Results are cached by the full
scenario, so a cache shared between sweeps never solves the same point twice (e.g. when a map is
redrawn with a different output). Neighbouring points along x warm-start each other.

The sweep itself runs in the caller's thread and reports progress through a callback; the
interactive front end (Phase 5) runs it in the background so it never blocks the UI.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from reactorcore.errors import InputError
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.scenario import Scenario
from reactorcore.modes.evaluate import CoreModel
from reactorcore.neutronics.xslib import XSLibrary
from reactorcore.results import CoreResult

__all__ = ["DEFAULT_OUTPUTS", "ScenarioPatch", "Sweep", "SweepAxis", "SweepResult"]

FloatArray = npt.NDArray[np.float64]
Output = Callable[[CoreResult], float]
T = TypeVar("T")


def _margin_value(name: str) -> Output:
    def get(r: CoreResult) -> float:
        m = r.margins.get(name)
        return m.value if m is not None else math.nan

    return get


def _binding_margin(r: CoreResult) -> float:
    return min((m.margin_fraction for m in r.margins.values()), default=math.nan)


def _theta(r: CoreResult) -> float:
    return r.coupled.theta_deg if r.coupled is not None else math.nan


def _excess(r: CoreResult) -> float:
    return r.neutronics.excess_reactivity_pcm if r.neutronics is not None else math.nan


#: Outputs recorded on every grid point unless others are given.
DEFAULT_OUTPUTS: dict[str, Output] = {
    "binding_margin": _binding_margin,
    "T_fuel_max": _margin_value("T_fuel_max"),
    "dp0_over_p0": lambda r: r.th.exit.dp0_over_p0 if r.th is not None else math.nan,
    "T0_out": lambda r: r.th.exit.mixed.T0 if r.th is not None else math.nan,
    "theta_critical_deg": _theta,
    "excess_reactivity_pcm": _excess,
}


class ScenarioPatch:
    """Replace one (nested) field of a scenario, named by its dotted path."""

    @staticmethod
    def apply(obj: T, path: str, value: Any) -> T:
        head, _, rest = path.partition(".")
        if not dataclasses.is_dataclass(obj) or head not in {
            f.name for f in dataclasses.fields(obj)
        }:
            raise InputError(
                f"sweep: '{head}' is not a field of {type(obj).__name__} (in '{path}')"
            )
        new = value if not rest else ScenarioPatch.apply(getattr(obj, head), rest, value)
        return dataclasses.replace(obj, **{head: new})  # type: ignore[type-var]


@dataclass(frozen=True)
class SweepAxis:
    """One swept variable: a dotted scenario path and its values."""

    path: str
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.values:
            raise InputError(f"sweep axis '{self.path}' has no values")


@dataclass(frozen=True)
class SweepResult:
    """Grids of shape (len(y.values), len(x.values)).

    Attributes
    ----------
    x, y : SweepAxis
    feasible : ndarray of bool
    binding : ndarray of object
        Name of the binding limit (or None) at each point.
    outputs : dict of str to ndarray
    results : dict of (int, int) to CoreResult
        Keyed by (iy, ix).
    evaluations : int
        Points solved in this run (the rest came from the cache).
    errors : dict of (int, int) to str
        Points whose inputs are invalid (e.g. a web below the minimum): infeasible, binding
        ``"invalid input"``, outputs NaN.
    """

    x: SweepAxis
    y: SweepAxis
    feasible: npt.NDArray[np.bool_]
    binding: npt.NDArray[np.object_]
    outputs: dict[str, FloatArray]
    results: dict[tuple[int, int], CoreResult] = field(default_factory=dict)
    evaluations: int = 0
    errors: dict[tuple[int, int], str] = field(default_factory=dict)


class Sweep:
    """A two-variable sweep of one base scenario.

    Parameters
    ----------
    scenario : Scenario
        The base scenario.
    x, y : SweepAxis
    outputs : dict of str to callable, optional
        ``CoreResult → float`` per output grid. Default :data:`DEFAULT_OUTPUTS`.
    cache : mutable mapping, optional
        Scenario key → CoreResult; share it between sweeps to reuse points.
    library : XSLibrary, optional
        Cross sections for the coupled shape (default: the bundled ``settings.xs_library``).
    """

    def __init__(
        self,
        scenario: Scenario,
        x: SweepAxis,
        y: SweepAxis,
        outputs: Mapping[str, Output] | None = None,
        cache: MutableMapping[str, Any] | None = None,
        library: XSLibrary | None = None,
    ) -> None:
        self.scenario = scenario
        self.x, self.y = x, y
        self.outputs = dict(outputs or DEFAULT_OUTPUTS)
        self.cache: MutableMapping[str, Any] = cache if cache is not None else {}
        self.library = library

    def point(self, xv: float, yv: float) -> Scenario:
        return ScenarioPatch.apply(
            ScenarioPatch.apply(self.scenario, self.x.path, xv), self.y.path, yv
        )

    @staticmethod
    def key(scenario: Scenario) -> str:
        return repr(scenario.to_dict())

    def _solve(self, scenario: Scenario, warm: CoreResult | None) -> CoreResult:
        if warm is not None:
            scenario = dataclasses.replace(
                scenario, settings=dataclasses.replace(scenario.settings, warm_start=warm)
            )
        model = CoreModel(scenario, MaterialSet.for_design(scenario.design), self.library)
        if self.library is None and model.coupled:
            self.library = model.library
        return model.evaluate()

    def run(self, progress: Callable[[int, int], None] | None = None) -> SweepResult:
        nx, ny = len(self.x.values), len(self.y.values)
        feasible = np.zeros((ny, nx), dtype=bool)
        binding = np.full((ny, nx), None, dtype=object)
        grids = {name: np.full((ny, nx), math.nan) for name in self.outputs}
        results: dict[tuple[int, int], CoreResult] = {}
        errors: dict[tuple[int, int], str] = {}
        solved = 0
        for iy, yv in enumerate(self.y.values):
            warm: CoreResult | None = None
            for ix, xv in enumerate(self.x.values):
                try:
                    scn = self.point(xv, yv)
                except InputError as exc:  # an invalid design: shade it, solve the rest
                    errors[(iy, ix)] = str(exc)
                    binding[iy, ix] = "invalid input"
                    if progress is not None:
                        progress(iy * nx + ix + 1, nx * ny)
                    continue
                key = self.key(scn)
                if key not in self.cache:
                    self.cache[key] = self._solve(scn, warm)
                    solved += 1
                r: CoreResult = self.cache[key]
                warm = r
                results[(iy, ix)] = r
                feasible[iy, ix] = r.feasible
                binding[iy, ix] = r.binding
                for name, fn in self.outputs.items():
                    grids[name][iy, ix] = fn(r)
                if progress is not None:
                    progress(iy * nx + ix + 1, nx * ny)
        return SweepResult(self.x, self.y, feasible, binding, grids, results, solved, errors)
