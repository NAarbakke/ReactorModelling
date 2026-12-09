"""Input checks shared by the data-model classes.

Each check raises InputError naming the field.
"""

from __future__ import annotations

import math

from reactorcore.errors import InputError

__all__ = ["Check"]

#: Geometric comparisons (e.g. the web thickness) allow this much floating-point slack [m].
LENGTH_TOLERANCE = 1e-12


class Check:
    """Validation helpers. Each takes the dotted field name, used in the error message."""

    @staticmethod
    def positive(name: str, value: float) -> None:
        """value > 0 and finite."""
        if not (math.isfinite(value) and value > 0.0):
            raise InputError(f"{name} must be > 0, got {value}")

    @staticmethod
    def non_negative(name: str, value: float) -> None:
        """value >= 0 and finite."""
        if not (math.isfinite(value) and value >= 0.0):
            raise InputError(f"{name} must be >= 0, got {value}")

    @staticmethod
    def fraction(name: str, value: float) -> None:
        """0 <= value < 1."""
        if not (math.isfinite(value) and 0.0 <= value < 1.0):
            raise InputError(f"{name} must be in [0, 1), got {value}")

    @staticmethod
    def in_range(name: str, value: float, lo: float, hi: float) -> None:
        """lo <= value <= hi."""
        if not (math.isfinite(value) and lo <= value <= hi):
            raise InputError(f"{name} must be in [{lo:g}, {hi:g}], got {value}")
