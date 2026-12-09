"""Gas composition (mole fractions) and the standard dry-air composition."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from reactorcore.errors import InputError
from reactorcore.gas.nasa7 import SPECIES

__all__ = ["DRY_AIR", "GasComposition"]


@dataclass(frozen=True, slots=True)
class GasComposition:
    """Gas composition as mole fractions.

    The fractions must sum to 1 within 1e-3. Small round-off is renormalised away. Fractions that
    already sum to 1 within 1e-12 are stored as given, so writing and re-reading a composition gives
    back an identical object.

    Attributes
    ----------
    species : tuple[str, ...]
        Species names. Each must be in :data:`reactorcore.gas.nasa7.SPECIES`.
    mole_fractions : tuple[float, ...]
        Mole fractions [-].
    """

    species: tuple[str, ...]
    mole_fractions: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.species) != len(self.mole_fractions) or not self.species:
            raise InputError(
                "composition: species and mole_fractions must be non-empty, same length"
            )
        unknown = [s for s in self.species if s not in SPECIES]
        if unknown:
            raise InputError(f"composition: unknown species {unknown}; available {sorted(SPECIES)}")
        if len(set(self.species)) != len(self.species):
            raise InputError("composition: duplicate species")
        if any(x < 0.0 for x in self.mole_fractions):
            raise InputError("composition: mole fractions must be >= 0")
        total = math.fsum(self.mole_fractions)
        if abs(total - 1.0) > 1e-3:
            raise InputError(f"composition: mole fractions sum to {total}, expected 1")
        if abs(total - 1.0) > 1e-12:
            object.__setattr__(
                self, "mole_fractions", tuple(x / total for x in self.mole_fractions)
            )

    @classmethod
    def from_mapping(cls, fractions: Mapping[str, float]) -> GasComposition:
        """Build from ``{"N2": 0.78, ...}``."""
        return cls(tuple(fractions), tuple(float(v) for v in fractions.values()))

    def as_dict(self) -> dict[str, float]:
        """Return ``{species: mole_fraction}``."""
        return dict(zip(self.species, self.mole_fractions, strict=True))

    @property
    def molar_mass(self) -> float:
        """Mixture molar mass [kg/mol]."""
        return math.fsum(
            x * SPECIES[s].molar_mass
            for s, x in zip(self.species, self.mole_fractions, strict=True)
        )


#: Dry air, from the U.S. Standard Atmosphere 1976 (NOAA/NASA/USAF), Table 3. Species below 1e-5
#: (Ne, He, Kr, ...) are dropped and the rest renormalised. M ≈ 28.9645 g/mol.
DRY_AIR = GasComposition(
    species=("N2", "O2", "Ar", "CO2"),
    mole_fractions=(0.78084, 0.209476, 0.00934, 0.000314),
)
