"""Server-side state of the local site: libraries, a result cache, and background jobs.

There is one user (the site runs locally), so one :class:`Session` serves every request. Results
are cached by the full scenario (the same key as :class:`~reactorcore.modes.sweep.Sweep`), and the
cache is shared with sweeps: a point clicked on the design-space map loads instantly, and editing
back to an earlier input returns the identical result. A new coupled solve warm-starts from the
most recent coupled result, which converges in fewer iterations.
"""

from __future__ import annotations

import dataclasses
import io
import threading
import zipfile
from collections import OrderedDict
from collections.abc import Iterator, MutableMapping
from typing import Any

import numpy as np

from reactorcore.api.jobs import JobManager, Progress
from reactorcore.api.jsonable import to_json
from reactorcore.api.schema import InputSchema
from reactorcore.api.views import FloodView, SweepView, WorthCurveView
from reactorcore.coupling.picard import CoupledSolver
from reactorcore.coupling.reactivity import ReactivityAnalysis
from reactorcore.errors import InputError
from reactorcore.io.results_io import ResultWriter
from reactorcore.materials.loader import MaterialLibrary
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.scenario import Scenario
from reactorcore.modes.evaluate import CoreModel
from reactorcore.modes.flood import FloodAnalysis
from reactorcore.modes.sweep import Sweep, SweepAxis
from reactorcore.neutronics.xslib import XSLibrary
from reactorcore.results import CoreResult

__all__ = ["ResultCache", "Session"]


class ResultCache(MutableMapping[str, Any]):
    """A thread-safe LRU mapping (scenario key → result)."""

    def __init__(self, max_entries: int = 400) -> None:
        self.max_entries = max_entries
        self._data: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def __getitem__(self, key: str) -> Any:
        with self._lock:
            self._data.move_to_end(key)
            return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def __delitem__(self, key: str) -> None:
        with self._lock:
            del self._data[key]

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            return iter(list(self._data))

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data


class Session:
    """Everything the API routes need.

    Parameters
    ----------
    library_override : XSLibrary, optional
        Use this cross-section library for every scenario (tests); by default each scenario's
        ``settings.xs_library`` is loaded from the bundled data.
    """

    def __init__(self, library_override: XSLibrary | None = None) -> None:
        self.library_override = library_override
        self._libraries: dict[str, XSLibrary] = {}
        self.results = ResultCache()
        self._worth: ResultCache = ResultCache(100)
        self._last_coupled: CoreResult | None = None
        self.jobs = JobManager()
        self.materials = MaterialLibrary()

    # --- inputs -----------------------------------------------------------------------------
    @staticmethod
    def parse(data: dict[str, Any]) -> Scenario:
        """Scenario from the front end's dict (raises InputError with the key path)."""
        return Scenario.from_dict(dict(data))

    def library(self, scenario: Scenario) -> XSLibrary:
        if self.library_override is not None:
            return self.library_override
        name = scenario.settings.xs_library
        if name not in self._libraries:
            self._libraries[name] = XSLibrary.bundled(name)
        return self._libraries[name]

    def schema(self) -> InputSchema:
        ids = self.materials.available()
        categories = {m: self.materials.get(m).category for m in ids}
        lib = self.library_override or XSLibrary.bundled("endfb80_8g")
        xs_ids = sorted({t.split("@")[0] for t in lib.tables})
        return InputSchema.build(ids, xs_ids, categories)

    # --- solving ----------------------------------------------------------------------------
    def evaluate(self, scenario: Scenario) -> CoreResult:
        key = Sweep.key(scenario)
        if key in self.results:
            result: CoreResult = self.results[key]
            return result
        scn = scenario
        coupled = scenario.settings.power_shape == "coupled"
        if coupled and self._last_coupled is not None:
            scn = dataclasses.replace(
                scenario,
                settings=dataclasses.replace(scenario.settings, warm_start=self._last_coupled),
            )
        library = self.library(scenario) if coupled else None
        result = CoreModel(scn, MaterialSet.for_design(scn.design), library).evaluate()
        self.results[key] = result
        if result.coupled is not None and result.coupled.outcome == "critical":
            self._last_coupled = result
        return result

    def worth_curve(self, scenario: Scenario, n_points: int = 19) -> dict[str, Any]:
        """k(θ) hot and cold at the scenario's coupled state."""
        if scenario.design.drums is None:
            raise InputError("the design has no drums")
        if scenario.settings.power_shape != "coupled":
            raise InputError("the drum worth curve needs settings.power_shape = 'coupled'")
        key = f"{Sweep.key(scenario)}|{n_points}"
        if key not in self._worth:
            result = self.evaluate(scenario)
            if result.coupled is None or result.neutronics is None:
                raise InputError(f"no coupled state to scan: {result.infeasible_reason}")
            solver = CoupledSolver(
                scenario.design,
                scenario.settings,
                scenario.hot_channel_factors,
                MaterialSet.for_design(scenario.design),
                self.library(scenario),
            )
            thetas = np.linspace(0.0, 180.0, n_points).tolist()
            curve = ReactivityAnalysis(solver).worth_curve(result.coupled, scenario.inlet, thetas)
            self._worth[key] = to_json(WorthCurveView(curve, result).to_dict())
        out: dict[str, Any] = self._worth[key]
        return out

    def flood(self, scenario: Scenario) -> dict[str, Any]:
        """The flooding analysis (cached; no operating point is solved)."""
        key = f"{Sweep.key(scenario)}|flood"
        if key not in self._worth:
            report = FloodAnalysis(scenario, self.library(scenario)).run()
            self._worth[key] = to_json(FloodView(report).to_dict())
        out: dict[str, Any] = self._worth[key]
        return out

    def start_sweep(self, scenario: Scenario, x: SweepAxis, y: SweepAxis) -> str:
        """Run a sweep in the background; returns the job id. Its result is the SweepView."""
        Sweep(scenario, x, y).point(x.values[0], y.values[0])  # bad paths fail now, not later
        library = self.library(scenario) if scenario.settings.power_shape == "coupled" else None

        def work(progress: Progress) -> dict[str, Any]:
            sweep = Sweep(scenario, x, y, cache=self.results, library=library)
            return to_json(SweepView(sweep.run(progress)).to_dict())  # type: ignore[no-any-return]

        return self.jobs.submit("sweep", work)

    # --- files ------------------------------------------------------------------------------
    def export_zip(self, scenario: Scenario) -> bytes:
        """The result files of :class:`ResultWriter`, zipped in memory."""
        result = self.evaluate(scenario)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, data in ResultWriter().contents(result, scenario).items():
                zf.writestr(name, data)
        return buf.getvalue()
