"""Derived whole-core lattice quantities: channel count, flow area, wetted perimeter.

The channel count is taken as **channelled area / cell area**. It is a smooth real number, not a
rounded integer, so that results vary smoothly with pitch and diameter (spec "Robustness"). For a
core of thousands of channels, the difference from the integer count is far below other
uncertainties.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from reactorcore.geometry.unit_cell import UnitCell
from reactorcore.model.design import ChannelLattice, CoreDesign
from reactorcore.model.shapes import Rectangular, Round, Square

__all__ = ["CoreGeometry"]


@dataclass(frozen=True)
class CoreGeometry:
    """Geometry of the fuelled core derived from the design inputs.

    Parameters
    ----------
    shape : Round | Square | Rectangular
        Outer cross-section.
    lattice : ChannelLattice
        Channel diameter, pitch and lattice type.
    L_active : float
        Active length [m].
    coating_thickness : float
        Channel-wall coating thickness [m].
    border_width : float
        Unchannelled border inside the outer boundary [m].
    R_shaft : float
        Radius of the central shaft, which holds no channels [m]. 0 = no shaft.
    """

    shape: Round | Square | Rectangular
    lattice: ChannelLattice
    L_active: float
    coating_thickness: float
    border_width: float
    R_shaft: float = 0.0

    @classmethod
    def from_design(cls, design: CoreDesign) -> CoreGeometry:
        return cls(
            design.shape,
            design.channels,
            design.L_active,
            design.fuel.coating_thickness,
            design.channels.border_width,
            design.R_shaft,
        )

    @property
    def cell(self) -> UnitCell:
        """The equivalent-annulus unit cell."""
        return UnitCell.from_lattice(self.lattice, self.coating_thickness)

    @property
    def area_inside_border(self) -> float:
        """Cross-section area inside the border, shaft included [m²]."""
        b = self.border_width
        s = self.shape
        if isinstance(s, Round):
            return Round(D=s.D - 2 * b).area
        if isinstance(s, Square):
            return (s.side - 2 * b) ** 2
        return (s.W - 2 * b) * (s.H - 2 * b)

    @property
    def channelled_area(self) -> float:
        """Cross-section area where channels are placed: inside the border, off the shaft [m²]."""
        return self.area_inside_border - math.pi * self.R_shaft**2

    @property
    def R_channelled(self) -> float:
        """Outer equivalent-area radius of the channelled region [m]."""
        return math.sqrt(self.area_inside_border / math.pi)

    @property
    def n_channels(self) -> float:
        """Number of channels (smooth, non-integer) [-]."""
        return self.channelled_area / self.cell.area

    @property
    def flow_area(self) -> float:
        """Total channel flow area [m²]."""
        return self.n_channels * self.cell.flow_area

    @property
    def wetted_perimeter(self) -> float:
        """Total heated perimeter of all channels [m]."""
        return self.n_channels * self.cell.wetted_perimeter

    @property
    def hydraulic_diameter(self) -> float:
        """D_h = 4 A_flow / P_wetted [m] (equals d for round channels)."""
        return 4.0 * self.flow_area / self.wetted_perimeter

    @property
    def core_void_fraction(self) -> float:
        """Flow area / total core cross-section (including the border) [-]."""
        return self.flow_area / self.shape.area

    @property
    def fuel_volume(self) -> float:
        """Fuel volume in the active length [m³] (excludes coating and border)."""
        return self.n_channels * self.cell.fuel_area * self.L_active

    @property
    def coating_volume(self) -> float:
        """Coating volume in the active length [m³]."""
        return self.n_channels * self.cell.coating_area * self.L_active
