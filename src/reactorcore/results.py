"""Result containers shared by all modes.

Phase 1 defines the building blocks (:class:`Margin`, :class:`Provenance`). ``CoreResult``,
``CapabilityResult`` and the others are added in the phases that fill them, so they don't carry
placeholder fields.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Literal

from reactorcore import __version__

__all__ = ["Margin", "Provenance", "code_version", "find_binding"]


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
