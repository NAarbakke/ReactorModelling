"""Result containers shared by all modes.

:class:`Margin` and :class:`Provenance` are the building blocks. :class:`CoreResult` (Phase 2) holds
an evaluation; ``CapabilityResult`` and the others are added in the phases that fill them, so they
don't carry placeholder fields.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from reactorcore import __version__
from reactorcore.errors import ModelWarning
from reactorcore.th.solution import (
    BypassResult,
    ChannelProfiles,
    ExitState,
    StructureResult,
    ThermalHydraulicSolution,
)

if TYPE_CHECKING:  # a runtime import would be circular (modes -> coupling -> results)
    from reactorcore.coupling.picard import CoupledSolution
    from reactorcore.coupling.reactivity import NeutronicsReport

__all__ = ["CoreResult", "Margin", "Provenance", "code_version", "find_binding"]


@dataclass(frozen=True, slots=True)
class Margin:
    """Margin to one limit.

    Attributes
    ----------
    name : str
        Limit name (e.g. ``"T_fuel_max"``).
    value : float
        Achieved value, in the limit's units.
    limit : float
        Limit value.
    kind : {"max", "min"}
        Whether ``value`` must stay below (max) or above (min) ``limit``.
    units : str
        Units of value and limit.
    location : str
        Where the extreme value occurs (e.g. ``"hot channel, z=0.31 m"``).
    binding : bool
        True for the limit with the smallest normalised margin.
    """

    name: str
    value: float
    limit: float
    kind: Literal["max", "min"]
    units: str
    location: str = ""
    binding: bool = False

    @property
    def margin(self) -> float:
        """Signed margin in the limit's units: positive = satisfied."""
        return self.limit - self.value if self.kind == "max" else self.value - self.limit

    @property
    def margin_fraction(self) -> float:
        """Margin normalised by |limit|: dimensionless and comparable across limits."""
        scale = abs(self.limit) if self.limit != 0.0 else 1.0
        return self.margin / scale

    @property
    def satisfied(self) -> bool:
        return math.isfinite(self.value) and self.margin >= 0.0


def find_binding(margins: list[Margin]) -> tuple[list[Margin], str | None]:
    """Mark the limit with the smallest ``margin_fraction`` as binding.

    Returns
    -------
    margins : list of Margin
        Copies, with ``binding`` set on exactly one of them (or none if the list is empty).
    name : str or None
        Name of the binding limit.
    """
    if not margins:
        return [], None
    worst = min(range(len(margins)), key=lambda i: margins[i].margin_fraction)
    out = [
        Margin(m.name, m.value, m.limit, m.kind, m.units, m.location, binding=(i == worst))
        for i, m in enumerate(margins)
    ]
    return out, margins[worst].name


@cache
def code_version() -> str:
    """Package version plus git commit (with ``-dirty`` if the tree is modified), when available.

    Called once per process, never inside solver loops.
    """
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=here,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=here,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        return f"{__version__}+g{sha}{'-dirty' if dirty else ''}"
    except (OSError, subprocess.SubprocessError):
        return __version__


@dataclass(frozen=True, slots=True)
class Provenance:
    """Where a result came from.

    Attributes
    ----------
    code_version : str
        Package version plus git hash.
    xs_library : str
        Cross-section library id and version (``"none"`` before Phase 3).
    material_versions : dict[str, str]
        ``{material_id: card version}`` for every card used.
    scenario : dict
        The complete scenario inputs, as a plain dict (see ``Scenario.to_dict``).
    """

    code_version: str
    xs_library: str
    material_versions: dict[str, str] = field(default_factory=dict)
    scenario: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class CoreResult:
    """Result of evaluating one design at one operating point.

    ``converged``, ``iterations`` and ``residual_history`` describe the Picard iteration when the
    power shape is coupled (history: relative power-shape change per iteration), and the flow
    split otherwise.

    Attributes
    ----------
    P : float
        Total thermal power [W] (given, or derived from the T0_out demand).
    feasible : bool
        True if the core was solved, nothing choked, the solvers converged and every margin is
        satisfied.
    infeasible_reason : str
        Why it is infeasible (empty when feasible).
    margins : dict[str, Margin]
        One entry per limit that applies.
    binding : str or None
        Name of the limit with the smallest normalised margin.
    choked : bool
    choke_location : str
    converged : bool
        The flow split converged.
    iterations : int
    residual_history : list of float
    warnings : list of ModelWarning
    provenance : Provenance
    th : ThermalHydraulicSolution or None
        The full thermal-hydraulic solution (None if there was nothing to solve, e.g. zero flow).
    coupled : CoupledSolution or None
        The coupled state: power density, flux per group and temperature fields, drum angle and
        Picard history. None with the prescribed power shape.
    neutronics : NeutronicsReport or None
        Reactivity margins, coefficients, peaking, fuel inventory and leakage of the coupled state.
    """

    P: float
    feasible: bool
    infeasible_reason: str
    margins: dict[str, Margin]
    binding: str | None
    choked: bool
    choke_location: str
    converged: bool
    iterations: int
    residual_history: list[float]
    warnings: list[ModelWarning]
    provenance: Provenance
    th: ThermalHydraulicSolution | None = None
    coupled: CoupledSolution | None = None
    neutronics: NeutronicsReport | None = None

    def _solved(self) -> ThermalHydraulicSolution:
        if self.th is None:
            raise AttributeError(f"no thermal-hydraulic solution: {self.infeasible_reason}")
        return self.th

    @property
    def exit(self) -> ExitState:
        """Exit air per ring and mixed out."""
        return self._solved().exit

    @property
    def profiles(self) -> ChannelProfiles:
        """Axial profiles per ring and for the hot channel."""
        return self._solved().profiles

    @property
    def structure(self) -> StructureResult:
        """Peak thermal stress in the unit cell."""
        return self._solved().structure

    @property
    def bypass(self) -> BypassResult:
        """Reflector and drum cooling estimate."""
        return self._solved().bypass

    @property
    def tau_thermal(self) -> float:
        """Core thermal time constant [s]."""
        return self._solved().tau_thermal
