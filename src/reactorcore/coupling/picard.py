"""Coupled neutronics and thermal-hydraulics: Picard iteration with the drum search inside.

One iteration:

1. thermal-hydraulics with the current (under-relaxed) power shape;
2. temperature and density fields on the neutronics mesh (:mod:`.feedback`);
3. neutronics at the current drum angle θ with those cross sections → k and a new power shape;
4. a secant step on θ towards k = 1 (search mode only);
5. relax the power shape: q ← q + ω (q_new − q), with Aitken's adaptive factor ω.

Aitken relaxation (as in partitioned fluid-structure coupling) learns ω from the last two
residuals r = q_new − q: ω ← −ω (r_prev · (r − r_prev)) / ‖r − r_prev‖², kept in
[:attr:`CoupledSolver.RELAX_MIN`, 1]. It starts from ``settings.relax``. With weak shape feedback
ω grows towards 1 and the loop converges in a few iterations; with strong feedback it stays
damped. A fixed ω would cut the residual only by (1 − ω) per iteration.

Converged when ‖Δq'''‖/‖q'''‖ < ``picard_tol_q``, |Δk| < ``picard_tol_k_pcm``, and (search mode)
|k − 1| < ``picard_tol_k_pcm`` with |Δθ| < :attr:`CoupledSolver.THETA_TOL_DEG`.

**Why the critical search is inside the loop.** The critical angle and the temperatures depend
on each other (hot fuel needs the drums further out). A Brent search at every Picard iteration
would cost ~10 eigenvalue solves per iteration; one secant step per iteration costs none extra,
and θ converges together with the temperatures. A Brent search on the starting temperatures
(before the loop) gives a good first angle and the slope dk/dθ that seeds the secant. The secant
slope is the *coupled* slope (θ and temperatures move together), updated from consecutive
iterates when θ has moved enough to measure it, and kept within a factor of the seed otherwise.

If no angle makes the starting core critical, the loop runs at the bound angle (180° when
reactivity is short, 0° when the core cannot be shut down) and reports k.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

from reactorcore.coupling.feedback import DensityFeedback, TemperatureFeedback, TemperatureField
from reactorcore.coupling.mapping import NeutronicsPowerShape
from reactorcore.errors import ModelWarning, Severity, WarningCode
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.design import CoreDesign
from reactorcore.model.operating_point import CoreInlet
from reactorcore.model.requirements import HotChannelFactors
from reactorcore.model.settings import SolverSettings
from reactorcore.neutronics.critical import CriticalSearch
from reactorcore.neutronics.layout import CoreNeutronicsLayout
from reactorcore.neutronics.model import CoreNeutronics, NeutronicsSolution
from reactorcore.neutronics.xslib import XSLibrary
from reactorcore.th.core_th import CoreThermalHydraulics
from reactorcore.th.solution import ThermalHydraulicSolution

__all__ = ["CoupledSolution", "CoupledSolver", "Outcome"]

FloatArray = npt.NDArray[np.float64]
Outcome = Literal["critical", "insufficient_reactivity", "cannot_shut_down", "fixed", "choked"]


@dataclass(frozen=True)
class CoupledSolution:
    """A converged (or last) coupled state.

    Attributes
    ----------
    outcome : str
        ``critical`` (drum angle found), ``fixed`` (angle given), or the reason no angle is
        critical (``insufficient_reactivity`` at 180°, ``cannot_shut_down`` at 0°), or ``choked``
        (a thermal iterate choked; ``th`` is that choked solution, the neutronics and temperatures
        are from the iterate before).
    theta_deg, k : float
        Drum angle and k_eff of the final neutronics solve.
    P : float
        Total power [W].
    neutronics : NeutronicsSolution
    th : ThermalHydraulicSolution
        Solved with ``power``.
    power : NeutronicsPowerShape
        The power shape the thermal-hydraulics used.
    temperatures : TemperatureField
        Temperatures the final neutronics used.
    density_factors : dict
    dk_dtheta : float
        Coupled slope dk/dθ [1/deg] (NaN in fixed-angle mode).
    converged : bool
    iterations : int
    residual_history : list of dict
        Per iteration: ``q`` (relative shape change), ``k_pcm`` (|Δk|), ``theta_deg`` (|Δθ|).
    warnings : list of ModelWarning
    """

    outcome: Outcome
    theta_deg: float
    k: float
    P: float
    neutronics: NeutronicsSolution
    th: ThermalHydraulicSolution
    power: NeutronicsPowerShape
    temperatures: TemperatureField
    density_factors: dict[str, FloatArray]
    dk_dtheta: float
    converged: bool
    iterations: int
    residual_history: list[dict[str, float]]
    warnings: list[ModelWarning] = field(default_factory=list)

    @property
    def is_critical(self) -> bool:
        return self.outcome in ("critical", "fixed") and abs(self.k - 1.0) < 1e-3

    def power_density(self) -> FloatArray:
        """q''' [W/m³] on the neutronics mesh, normalised to the fuel power."""
        p = self.power
        return np.asarray(p.q * p._scale(self.th.P_fuel), dtype=np.float64)


class CoupledSolver:
    """Picard solver for one design.

    Parameters
    ----------
    design, settings, hot_channel_factors, materials
        As for :class:`~reactorcore.th.core_th.CoreThermalHydraulics`.
    library : XSLibrary
    """

    #: Convergence tolerance on the drum angle step [deg].
    THETA_TOL_DEG = 0.01
    #: Angle step used to seed dk/dθ when the critical search gives no bracket [deg].
    SLOPE_STEP_DEG = 2.0
    #: Lower bound on the Aitken relaxation factor.
    RELAX_MIN = 0.1

    def __init__(
        self,
        design: CoreDesign,
        settings: SolverSettings,
        hot_channel_factors: HotChannelFactors,
        materials: MaterialSet,
        library: XSLibrary,
    ) -> None:
        self.design = design
        self.settings = settings
        self.neutronics = CoreNeutronics(design, library, settings)
        self.th = CoreThermalHydraulics(design, settings, hot_channel_factors, materials)
        self.layout: CoreNeutronicsLayout = self.neutronics.layout
        self.temperature_feedback = TemperatureFeedback(self.layout, self.th.layout.rings)
        self.density_feedback = DensityFeedback(materials)

    # --- helpers ------------------------------------------------------------------------------
    def _compatible(self, warm: CoupledSolution) -> bool:
        """A warm start must be on the same mesh with the same number of groups."""
        return (
            warm.temperatures.fuel.shape == self.layout.mesh.shape
            and warm.neutronics.flux.shape[0] == self.neutronics.library.n_groups
        )

    def _shape(self, q: FloatArray) -> NeutronicsPowerShape:
        mesh = self.layout.mesh
        return NeutronicsPowerShape.from_cells(
            mesh.r_edges, mesh.z_edges, q, self.layout.fuel_cells
        )

    def _neutronics(
        self,
        theta: float,
        T: TemperatureField,
        warm: NeutronicsSolution | None,
    ) -> tuple[NeutronicsSolution, dict[str, FloatArray]]:
        dens = self.density_feedback.factors(T, self.layout)
        sol = self.neutronics.solve(
            theta, T.for_materials(self.layout), dens, warm_start=warm, tol_k=1e-8
        )
        return sol, dens

    def _start(
        self, T: TemperatureField, theta_deg: float | None
    ) -> tuple[Outcome, float, float, NeutronicsSolution]:
        """Outcome, starting angle, seed slope dk/dθ and neutronics on the starting temperatures."""
        if theta_deg is not None or self.design.drums is None:
            theta = theta_deg if theta_deg is not None else 0.0
            sol, _ = self._neutronics(theta, T, None)
            return "fixed", theta, float("nan"), sol
        dens = self.density_feedback.factors(T, self.layout)
        search = CriticalSearch(self.neutronics).solve(T.for_materials(self.layout), dens)
        sol = search.solution
        if search.outcome != "critical":
            theta = sol.theta_deg
            return search.outcome, theta, float("nan"), sol
        theta = float(search.theta_deg)  # type: ignore[arg-type]
        step = self.SLOPE_STEP_DEG if theta + self.SLOPE_STEP_DEG <= 180.0 else -self.SLOPE_STEP_DEG
        other, _ = self._neutronics(theta + step, T, sol)
        return "critical", theta, (other.k - sol.k) / step, sol

    # --- solve --------------------------------------------------------------------------------
    def solve(
        self,
        inlet: CoreInlet,
        P: float,
        theta_deg: float | None = None,
        warm_start: CoupledSolution | None = None,
    ) -> CoupledSolution:
        """Coupled state at total power ``P`` [W].

        ``theta_deg`` fixes the drum angle; by default it is searched for k = 1 (designs with
        drums). ``warm_start`` starts from a previous solution's temperatures, angle and slope.
        """
        s = self.settings
        if warm_start is not None and not self._compatible(warm_start):
            warm_start = None  # another mesh or library: start cold
        if warm_start is not None and warm_start.outcome == "critical" and theta_deg is None:
            T = warm_start.temperatures
            outcome: Outcome = "critical"
            theta, slope = warm_start.theta_deg, warm_start.dk_dtheta
            sol, dens = self._neutronics(theta, T, warm_start.neutronics)
        else:
            T = (
                warm_start.temperatures
                if warm_start is not None
                else (TemperatureField.isothermal(self.layout, inlet.T0))
            )
            outcome, theta, slope, sol = self._start(T, theta_deg)
            dens = self.density_feedback.factors(T, self.layout)
        searching = outcome == "critical"
        seed_slope = slope

        q = sol.fission_power_shape
        k_prev = sol.k
        history: list[dict[str, float]] = []
        converged = False
        th: ThermalHydraulicSolution | None = None
        shape = self._shape(q)
        pair: tuple[float, float] | None = None  # last (θ, k) for the secant slope
        omega, r_prev = s.relax, None
        for _ in range(s.max_iter):
            shape = self._shape(q)
            th = self.th.solve(inlet, P, shape)
            if th.choked:
                # no temperatures past the choke: stop, and report the state as choked
                outcome = "choked"
                break
            T = self.temperature_feedback.from_th(th)
            sol, dens = self._neutronics(theta, T, sol)
            q_new = sol.fission_power_shape
            dq = float(np.linalg.norm(q_new - q) / np.linalg.norm(q_new))
            dk = abs(sol.k - k_prev)
            k_prev = sol.k

            dtheta = 0.0
            if searching:
                new_theta = float(np.clip(theta - (sol.k - 1.0) / slope, 0.0, 180.0))
                dtheta = abs(new_theta - theta)
                theta = new_theta
            history.append({"q": dq, "k_pcm": dk * 1e5, "theta_deg": dtheta})

            ok = dq < s.picard_tol_q and dk * 1e5 < s.picard_tol_k_pcm
            if searching:
                ok = ok and abs(sol.k - 1.0) * 1e5 < s.picard_tol_k_pcm
                ok = ok and dtheta < self.THETA_TOL_DEG
            r = q_new - q
            if r_prev is not None:
                omega = self._aitken(omega, r_prev, r)
            r_prev = r
            q = q + omega * r
            if ok:
                converged = True
                break
            if searching:
                if pair is not None:
                    slope = self._secant(slope, seed_slope, pair, (sol.theta_deg, sol.k))
                pair = (sol.theta_deg, sol.k)

        assert th is not None
        warnings = list(sol.warnings)
        warnings += [w for w in th.warnings if w not in warnings]
        if not converged and outcome != "choked":
            warnings.append(
                ModelWarning(
                    WarningCode.CONVERGENCE,
                    f"coupled iteration not converged after {s.max_iter} iterations "
                    f"(last Δq {history[-1]['q']:.1e}, Δk {history[-1]['k_pcm']:.1f} pcm)",
                    severity=Severity.SEVERE,
                )
            )
        return CoupledSolution(
            outcome=outcome,
            theta_deg=sol.theta_deg,  # the angle the final k belongs to
            k=sol.k,
            P=P,
            neutronics=sol,
            th=th,
            power=shape,
            temperatures=T,
            density_factors=dens,
            dk_dtheta=slope,
            converged=converged,
            iterations=len(history),
            residual_history=history,
            warnings=warnings,
        )

    @classmethod
    def _aitken(cls, omega: float, r_prev: FloatArray, r: FloatArray) -> float:
        """Aitken's update of the relaxation factor from consecutive residuals."""
        dr = r - r_prev
        denom = float(np.sum(dr * dr))
        if denom == 0.0:
            return omega
        omega = -omega * float(np.sum(r_prev * dr)) / denom
        return float(np.clip(omega, cls.RELAX_MIN, 1.0))

    @staticmethod
    def _secant(slope: float, seed: float, a: tuple[float, float], b: tuple[float, float]) -> float:
        """Coupled secant slope dk/dθ through (θ, k) pairs ``a`` and ``b``.

        Kept unchanged when θ barely moved, or when the estimate leaves 1/3–3× the seed slope
        (early iterates change k mostly through the temperatures, not θ).
        """
        if abs(b[0] - a[0]) < 1e-3:
            return slope
        ratio = (b[1] - a[1]) / (b[0] - a[0]) / seed
        return slope if not 1.0 / 3.0 <= ratio <= 3.0 else ratio * seed
