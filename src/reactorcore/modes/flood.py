"""The flooding analysis: can the shut-down core be held subcritical with water in it?

Water slows the fission neutrons down, and slow neutrons fission U-235 far more readily, so a fast
core that is safely subcritical dry can become critical when its channels fill with water. The
analysis compares k dry and flooded, cold and without power, for every combination of the two
controls:

=====================  ==========  ====================
state                  drums       rods
=====================  ==========  ====================
drums and rods out     θ = 180°    withdrawn
drums in               θ = 0°      withdrawn
rods in                θ = 180°    inserted, full length
drums and rods in      θ = 0°      inserted, full length
=====================  ==========  ====================

and gives k against the drum angle, the rod depth and the amount of water. A part-filled core can
be more reactive than a full one, so a state only counts as held if it is subcritical, with the
required margin, at every water fraction up to the scenario's.

Every material is at room temperature. The library's coldest point is used where it stops higher
(600 K for the bundled one). The rod absorber is self-shielded (:meth:`GroupXS.self_shielded`):
without that, smeared rods look several times stronger in a flooded core than they are.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.interpolate import PchipInterpolator

from reactorcore.errors import ModelWarning, Severity, WarningCode
from reactorcore.model.design import CoreDesign
from reactorcore.model.flooding import Flooding
from reactorcore.model.scenario import Scenario
from reactorcore.neutronics.model import CoreNeutronics, NeutronicsSolution
from reactorcore.neutronics.xslib import XSLibrary

__all__ = ["FloodAnalysis", "FloodReport", "HoldState"]

FloatArray = npt.NDArray[np.float64]

#: Room temperature, and the temperature of the water [K].
T_COLD = 293.6
#: Finest mesh used over the core: k moves by ~300 pcm or less against the default mesh, far
#: below the error of the constants, and a solve is several times faster.
MAX_NR, MAX_NZ = 25, 20
#: Required shutdown margin when the scenario sets none [Δk/k].
DEFAULT_MARGIN = 0.01


def _rho_pcm(k: float) -> float:
    return (k - 1.0) / k * 1e5


@dataclass(frozen=True)
class HoldState:
    """One setting of the controls.

    Attributes
    ----------
    name : str
    theta_deg : float or None
        Drum angle; None without drums.
    rods_in : bool
    k_dry, k_flooded : float
        ``k_flooded`` is at the scenario's water fraction.
    k_worst, worst_fraction : float
        Highest k over the water fractions up to the scenario's, and where it is.
    verdict : {"held", "thin margin", "critical"}
        ``held``: subcritical by at least the required margin at every water fraction;
        ``thin margin``: subcritical, but by less; ``critical``: k ≥ 1 somewhere.
    """

    name: str
    theta_deg: float | None
    rods_in: bool
    k_dry: float
    k_flooded: float
    k_worst: float
    worst_fraction: float
    verdict: str

    @property
    def water_worth_pcm(self) -> float:
        """Reactivity the water adds [pcm]."""
        return _rho_pcm(self.k_flooded) - _rho_pcm(self.k_dry)

    @property
    def shutdown_margin_pcm(self) -> float:
        """−ρ at the worst water fraction [pcm]; negative when the core is supercritical."""
        return -_rho_pcm(self.k_worst)


@dataclass(frozen=True)
class FloodReport:
    """Result of the flooding analysis. Curves hold k; absent controls give empty curves."""

    flooding: Flooding
    required_margin_pcm: float
    states: list[HoldState]
    theta_deg: FloatArray
    k_drums_dry: FloatArray
    k_drums_flooded: FloatArray
    k_drums_flooded_rods_in: FloatArray
    theta_critical_dry_deg: float | None
    theta_critical_flooded_deg: float | None
    rod_depth: FloatArray
    k_rods_drums_in: FloatArray
    k_rods_drums_out: FloatArray
    water_fraction: FloatArray
    k_water: dict[str, FloatArray]
    warnings: list[ModelWarning] = field(default_factory=list)

    @property
    def can_be_held(self) -> bool:
        """True if some setting of the controls holds the flooded core with the full margin."""
        return any(s.verdict == "held" for s in self.states)

    def state(self, name: str) -> HoldState:
        return next(s for s in self.states if s.name == name)


class FloodAnalysis:
    """Runs the flooding analysis of a scenario.

    Parameters
    ----------
    scenario : Scenario
        ``scenario.flooding`` sets the water (default: fully flooded and submerged).
    library : XSLibrary, optional
        Default: the scenario's bundled library. It must contain ``water``.
    """

    ALL_OUT = "drums and rods out"
    DRUMS_IN = "drums in"
    RODS_IN = "rods in"
    BOTH_IN = "drums and rods in"

    def __init__(self, scenario: Scenario, library: XSLibrary | None = None) -> None:
        self.scenario = scenario
        self.design = scenario.design
        self.flooding = scenario.flooding or Flooding()
        self.library = library or XSLibrary.bundled(scenario.settings.xs_library)
        self.margin = scenario.limits.shutdown_margin_min or DEFAULT_MARGIN
        s = scenario.settings
        self.settings = dataclasses.replace(
            s,
            nr_neutronics=min(s.nr_neutronics, MAX_NR),
            nz_neutronics=min(s.nz_neutronics, MAX_NZ),
        )
        self._models: dict[tuple[float, bool, float | None], CoreNeutronics] = {}
        self._k: dict[tuple[float, bool, float | None, float], float] = {}
        self._last: dict[tuple[float, bool, float | None], NeutronicsSolution] = {}

    # --- one state ------------------------------------------------------------------------------
    def _design(self, depth: float | None) -> CoreDesign:
        rods = self.design.rods
        if rods is None or depth is None:
            return self.design
        return dataclasses.replace(
            self.design, rods=dataclasses.replace(rods, insertion_depth=depth)
        )

    def k(self, theta: float, depth: float | None, water: float) -> float:
        """k at a drum angle [deg], rod depth [m] and water fraction. 0 = dry, in air."""
        submerged = self.flooding.submerged and water > 0.0
        key = (water, submerged, depth)
        if (*key, theta) not in self._k:
            if key not in self._models:
                rods = self.design.rods
                self._models[key] = CoreNeutronics(
                    self._design(depth),
                    self.library,
                    self.settings,
                    flooding=Flooding(water, submerged) if water > 0.0 else None,
                    rod_diameter=2.0 * rods.radius if rods is not None else None,
                )
            model = self._models[key]
            sol = model.solve(
                theta,
                model.reference_temperatures(T_COLD),
                warm_start=self._last.get(key),
                tol_k=1e-5,
                tol_source=1e-4,
            )
            self._last[key] = sol
            self._k[(*key, theta)] = sol.k
        return self._k[(*key, theta)]

    # --- the analysis ---------------------------------------------------------------------------
    @staticmethod
    def _critical_angle(theta: FloatArray, k: FloatArray) -> float | None:
        """Drum angle where k = 1 [deg] on a solved curve, or None if the drums do not reach it."""
        if theta.size == 0 or not k[0] < 1.0 < k[-1]:
            return None
        roots = PchipInterpolator(theta, k - 1.0).roots(extrapolate=False)
        return float(roots[0])

    def _verdict(self, k_worst: float) -> str:
        if k_worst >= 1.0:
            return "critical"
        return "held" if -_rho_pcm(k_worst) * 1e-5 >= self.margin else "thin margin"

    def run(self, n_theta: int = 7, n_depth: int = 5, n_water: int = 5) -> FloodReport:
        d, wet = self.design, self.flooding.water_fraction
        has_drums, has_rods = d.drums is not None, d.rods is not None
        out = 0.0 if has_rods else None
        full = d.L_active if has_rods else None

        settings = [(self.ALL_OUT, 180.0, out)]
        if has_drums:
            settings.append((self.DRUMS_IN, 0.0, out))
        if has_rods:
            settings.append((self.RODS_IN, 180.0, full))
        if has_drums and has_rods:
            settings.append((self.BOTH_IN, 0.0, full))

        fractions = np.linspace(0.0, wet, n_water) if wet > 0.0 else np.zeros(1)
        states, k_water = [], {}
        for name, theta, depth in settings:
            ks = np.array([self.k(theta, depth, float(w)) for w in fractions])
            k_water[name] = ks
            i = int(np.argmax(ks))
            states.append(
                HoldState(
                    name,
                    theta if has_drums else None,
                    depth is not None and depth > 0.0,
                    float(ks[0]),
                    float(ks[-1]),
                    float(ks[i]),
                    float(fractions[i]),
                    self._verdict(float(ks[i])),
                )
            )

        thetas = np.linspace(0.0, 180.0, n_theta) if has_drums else np.empty(0)
        depths = np.linspace(0.0, d.L_active, n_depth) if has_rods else np.empty(0)

        def over_theta(depth: float | None, water: float) -> FloatArray:
            return np.array([self.k(float(t), depth, water) for t in thetas])

        def over_depth(theta: float) -> FloatArray:
            return np.array([self.k(theta, float(x), wet) for x in depths])

        k_dry, k_wet = over_theta(out, 0.0), over_theta(out, wet)
        return FloodReport(
            flooding=self.flooding,
            required_margin_pcm=self.margin * 1e5,
            states=states,
            theta_deg=thetas,
            k_drums_dry=k_dry,
            k_drums_flooded=k_wet,
            k_drums_flooded_rods_in=over_theta(full, wet) if has_rods else np.empty(0),
            theta_critical_dry_deg=self._critical_angle(thetas, k_dry),
            theta_critical_flooded_deg=self._critical_angle(thetas, k_wet),
            rod_depth=depths,
            k_rods_drums_in=over_depth(0.0) if has_drums else np.empty(0),
            k_rods_drums_out=over_depth(180.0),
            water_fraction=fractions,
            k_water=k_water,
            warnings=self.warnings(),
        )

    def warnings(self) -> list[ModelWarning]:
        return [
            ModelWarning(
                WarningCode.APPROXIMATION,
                "flooded k is an estimate, not a criticality-safety result: the fuel's group "
                "constants were generated in the dry core's fast spectrum, so k can be off by "
                "several thousand pcm. Treat small margins as not held",
                "flooding",
                severity=Severity.WARNING,
            )
        ]
