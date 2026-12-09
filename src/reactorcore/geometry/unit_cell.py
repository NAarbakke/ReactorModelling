"""The equivalent-annulus unit cell: one coolant channel plus its share of fuel (theory doc §4.2).

r_channel   = d/2                                  (air side)
r_fuel_inner = r_channel + coating thickness       (coating/fuel interface)
r_outer      from equal area with the lattice cell (insulated, by symmetry)

hex:    cell area = (√3/2) p²  →  r_outer ≈ 0.525 p,  ε = (π/(2√3)) (d/p)² ≈ 0.907 (d/p)²
square: cell area = p²         →  r_outer ≈ 0.564 p,  ε = (π/4) (d/p)²     ≈ 0.785 (d/p)²
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from reactorcore.model.design import ChannelLattice

__all__ = ["UnitCell"]


@dataclass(frozen=True, slots=True)
class UnitCell:
    """Equivalent-annulus unit cell. All lengths in m, areas in m².

    Attributes
    ----------
    r_channel : float
        Channel (air) radius.
    r_fuel_inner : float
        Inner radius of the fuel (outer radius of the coating).
    r_outer : float
        Outer, insulated radius (equal-area with the lattice cell).
    """

    r_channel: float
    r_fuel_inner: float
    r_outer: float

    @classmethod
    def from_lattice(cls, lattice: ChannelLattice, coating_thickness: float) -> UnitCell:
        """Build from the channel lattice and the coating thickness [m]."""
        p = lattice.pitch
        cell_area = math.sqrt(3.0) / 2.0 * p**2 if lattice.lattice == "hex" else p**2
        r_ch = lattice.d_channel / 2.0
        return cls(r_ch, r_ch + coating_thickness, math.sqrt(cell_area / math.pi))

    @property
    def area(self) -> float:
        """Lattice cell area = π r_outer²."""
        return math.pi * self.r_outer**2

    @property
    def flow_area(self) -> float:
        """Channel flow area π r_channel²."""
        return math.pi * self.r_channel**2

    @property
    def coating_area(self) -> float:
        return math.pi * (self.r_fuel_inner**2 - self.r_channel**2)

    @property
    def fuel_area(self) -> float:
        return math.pi * (self.r_outer**2 - self.r_fuel_inner**2)

    @property
    def void_fraction(self) -> float:
        """ε = flow area / cell area [-]."""
        return self.flow_area / self.area

    @property
    def wetted_perimeter(self) -> float:
        """Heated perimeter of one channel, 2π r_channel."""
        return 2.0 * math.pi * self.r_channel

    @property
    def d_channel(self) -> float:
        return 2.0 * self.r_channel
