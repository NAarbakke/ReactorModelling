"""Water ingress: how much water is in the core, for the flooding analysis."""

from __future__ import annotations

from dataclasses import dataclass

from reactorcore.model.checks import Check

__all__ = ["Flooding"]


@dataclass(frozen=True, slots=True)
class Flooding:
    """Water in a shut-down core. Used only by the flooding analysis (``modes.flood``).

    Attributes
    ----------
    water_fraction : float
        Share of every open volume (coolant channels, empty rod holes) filled with liquid water,
        spread evenly [-]. 1 = fully flooded.
    submerged : bool
        True if the reactor also stands in water, which reflects neutrons back into it.
    """

    water_fraction: float = 1.0
    submerged: bool = True

    def __post_init__(self) -> None:
        Check.in_range("flooding.water_fraction", self.water_fraction, 0.0, 1.0)
