"""Where the channels are: the radial rings and the axial node layout along a channel.

A channel runs through the unfuelled inlet length (inside the inlet axial reflector), the active
length, and the unfuelled outlet length. Channel coordinate x starts at the channel entrance;
z = x − L_inlet is measured from the start of the fuel.

The heating nodes repeat the two fuel ends, because the power shape steps there
(see :class:`~reactorcore.th.channel.AxialHeating`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from reactorcore.geometry import CoreGeometry, RingPartition
from reactorcore.model.design import CoreDesign
from reactorcore.model.settings import SolverSettings

__all__ = ["CoreChannelLayout"]

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class CoreChannelLayout:
    """Ring partition and axial nodes for the thermal-hydraulics.

    Attributes
    ----------
    geometry : CoreGeometry
    rings : RingPartition
        Equal-area rings over the channelled region.
    L_inlet, L_active, L_outlet : float
        Unfuelled inlet, fuelled, and unfuelled outlet channel lengths [m].
    z_active : ndarray (n_axial,)
        Nodes over the fuelled length, from 0 to L_active [m].
    x_inlet, x_outlet : ndarray
        Nodes over the unfuelled lengths, in channel coordinate x [m]. Empty if the length is 0.
    """

    geometry: CoreGeometry
    rings: RingPartition
    L_inlet: float
    L_active: float
    L_outlet: float
    z_active: FloatArray
    x_inlet: FloatArray
    x_outlet: FloatArray

    @classmethod
    def from_design(cls, design: CoreDesign, settings: SolverSettings) -> CoreChannelLayout:
        geometry = CoreGeometry(
            shape=design.shape,
            lattice=design.channels,
            L_active=design.L_active,
            coating_thickness=design.fuel.coating_thickness,
            border_width=design.channels.border_width,
        )
        rings = RingPartition.equal_area(geometry.R_channelled, settings.n_rings)
        L = design.L_active
        L_in = design.axial_reflector.L_unfuelled_inlet
        L_out = design.axial_reflector.L_unfuelled_outlet
        n = settings.n_axial

        def unfuelled_nodes(length: float, start: float) -> FloatArray:
            if length <= 0.0:
                return np.empty(0)
            count = max(2, math.ceil(n * length / L) + 1)
            return start + np.linspace(0.0, length, count)

        return cls(
            geometry=geometry,
            rings=rings,
            L_inlet=L_in,
            L_active=L,
            L_outlet=L_out,
            z_active=np.linspace(0.0, L, n),
            x_inlet=unfuelled_nodes(L_in, 0.0),
            x_outlet=unfuelled_nodes(L_out, L_in + L),
        )

    # --- radial ---------------------------------------------------------------------------
    @property
    def n_rings(self) -> int:
        return self.rings.n_rings

    @property
    def channels_per_ring(self) -> FloatArray:
        """Number of channels in each ring (non-integer, so results vary smoothly) [-]."""
        return np.asarray(self.rings.areas / self.geometry.cell.area, dtype=np.float64)

    def ring_containing(self, r: float) -> int:
        """Index of the ring that contains radius r [m]."""
        return int(
            np.clip(np.searchsorted(self.rings.r_edges, r, side="right") - 1, 0, self.n_rings - 1)
        )

    # --- axial ----------------------------------------------------------------------------
    @property
    def length(self) -> float:
        """Total channel length [m]."""
        return self.L_inlet + self.L_active + self.L_outlet

    @property
    def x_heating(self) -> FloatArray:
        """Heating nodes in channel coordinate, with the fuel ends repeated [m]."""
        return np.concatenate([self.x_inlet, self.L_inlet + self.z_active, self.x_outlet])

    def heating_rows(self, q_active: FloatArray) -> FloatArray:
        """Linear power on the heating nodes: zero off the fuel. q_active is (k, n_axial) [W/m]."""
        k = q_active.shape[0]
        return np.hstack(
            [np.zeros((k, self.x_inlet.size)), q_active, np.zeros((k, self.x_outlet.size))]
        )

    @property
    def x_output(self) -> FloatArray:
        """Distinct output nodes in channel coordinate [m]."""
        return np.unique(self.x_heating)

    @property
    def z_output(self) -> FloatArray:
        """Output nodes measured from the start of the fuel [m]."""
        return self.x_output - self.L_inlet

    @property
    def active(self) -> BoolArray:
        """Output nodes on the fuelled length (both ends included)."""
        z = self.z_output
        return np.asarray((z >= 0.0) & (z <= self.L_active), dtype=np.bool_)
