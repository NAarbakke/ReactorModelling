"""Outer cross-section of the fuelled core: round, square or rectangular.

The three shapes share a small interface (``area``, ``min_dimension``, ``aspect_ratio``,
``equivalent_radius``), so geometry code can treat them alike. In a scenario file the shape is a
table with a ``kind`` key, e.g. ``{kind = "round", D = 0.5}``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from reactorcore.model.checks import Check

__all__ = ["OuterShape", "Rectangular", "Round", "Square"]


class _ShapeMixin:
    """Behaviour shared by every shape. Subclasses define ``area``."""

    __slots__ = ()

    @property
    def area(self) -> float:
        """Cross-section area [m²]."""
        raise NotImplementedError

    @property
    def equivalent_radius(self) -> float:
        """Radius of the circle with the same area [m]. Exact for a round core."""
        return math.sqrt(self.area / math.pi)


@dataclass(frozen=True, slots=True)
class Round(_ShapeMixin):
    """Round core. ``D`` = diameter [m]."""

    kind: ClassVar[str] = "round"
    D: float

    def __post_init__(self) -> None:
        Check.positive("shape.D", self.D)

    @property
    def area(self) -> float:
        """Cross-section area [m²]."""
        return math.pi * self.D**2 / 4

    @property
    def min_dimension(self) -> float:
        """Smallest transverse dimension [m]."""
        return self.D

    @property
    def aspect_ratio(self) -> float:
        """Long side / short side [-]."""
        return 1.0


@dataclass(frozen=True, slots=True)
class Square(_ShapeMixin):
    """Square core. ``side`` [m]."""

    kind: ClassVar[str] = "square"
    side: float

    def __post_init__(self) -> None:
        Check.positive("shape.side", self.side)

    @property
    def area(self) -> float:
        return self.side**2

    @property
    def min_dimension(self) -> float:
        return self.side

    @property
    def aspect_ratio(self) -> float:
        return 1.0


@dataclass(frozen=True, slots=True)
class Rectangular(_ShapeMixin):
    """Rectangular core, ``W`` × ``H`` [m]. An aspect ratio above about 1.5 makes the R-Z
    equivalent cylinder poor (spec: warn strongly)."""

    kind: ClassVar[str] = "rectangular"
    W: float
    H: float

    def __post_init__(self) -> None:
        Check.positive("shape.W", self.W)
        Check.positive("shape.H", self.H)

    @property
    def area(self) -> float:
        return self.W * self.H

    @property
    def min_dimension(self) -> float:
        return min(self.W, self.H)

    @property
    def aspect_ratio(self) -> float:
        return max(self.W, self.H) / min(self.W, self.H)


#: Any of the outer shapes.
OuterShape = Round | Square | Rectangular
