"""Power distributions for the thermal-hydraulics, and their conservative mapping onto rings.

Phase 2 uses the prescribed bare-core shape (spec: "J₀(2.405 r/R̃)·cos(π z/H̃) using extrapolated
dimensions"):

    q'''(r, z) = C · J0(2.405 r / R̃) · cos(π (z − L/2) / H̃),   R̃ = R + δr,  H̃ = L + 2 δz

with z measured from the start of the active length. From Phase 4 the neutronics supplies the shape
through the same :class:`PowerDistribution` interface.

Conservation: the per-channel linear powers are scaled so that
Σ_rings n_channels · ∫ q' dz = P_fuel **exactly**, using the same trapezoid quadrature as the
channel solver's :class:`~reactorcore.th.channel.AxialHeating`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
from scipy.integrate import trapezoid
from scipy.special import j0, j1

from reactorcore.geometry.rings import RingPartition

__all__ = ["PowerDistribution", "PrescribedPowerShape", "RingPowerMap"]

FloatArray = npt.NDArray[np.float64]

J0_FIRST_ZERO = 2.404825557695773


@dataclass(frozen=True)
class RingPowerMap:
    """Linear power per channel along the active length.

    Attributes
    ----------
    z : ndarray (n_z,)
        Axial nodes from the start of the active length [m].
    q_lin_rings : ndarray (n_rings, n_z)
        Linear power of the average channel in each ring [W/m].
    q_lin_hot : ndarray (n_z,)
        Linear power of the channel at the peak location [W/m], before hot-channel factors.
    r_hot : float
        Radius of the peak location [m].
    """

    z: FloatArray
    q_lin_rings: FloatArray
    q_lin_hot: FloatArray
    r_hot: float


class PowerDistribution(Protocol):
    """A power shape that can be mapped onto the thermal-hydraulic rings."""

    @property
    def peaking_radial(self) -> float: ...

    @property
    def peaking_axial(self) -> float: ...

    def map_to_rings(
        self, rings: RingPartition, cell_area: float, z: FloatArray, P_fuel: float
    ) -> RingPowerMap: ...

    def density(self, r: FloatArray, z: FloatArray, P_fuel: float) -> FloatArray: ...


class PrescribedPowerShape:
    """Bare-cylinder fundamental mode with extrapolated dimensions.

    Parameters
    ----------
    R_channelled : float
        Radius of the fuelled (channelled) region [m].
    L_active : float
        Active length [m].
    delta_r, delta_z : float
        Radial and axial extrapolation distances [m]. With a reflector these stand in for the
        reflector savings. Illustrative until the neutronics replaces this shape (Phase 4).
    R_shaft : float
        Radius of a central shaft [m]. The shape is the bare cylinder's with the shaft cut out,
        so its peak moves to the shaft surface; the shaft's own effect on it is not modelled.
    """

    def __init__(
        self,
        R_channelled: float,
        L_active: float,
        delta_r: float,
        delta_z: float,
        R_shaft: float = 0.0,
    ) -> None:
        self.R = R_channelled
        self.R_shaft = R_shaft
        self.L = L_active
        self.R_ext = R_channelled + delta_r
        self.H_ext = L_active + 2.0 * delta_z
        self.a = J0_FIRST_ZERO / self.R_ext  # radial buckling root [1/m]
        self.b = math.pi / self.H_ext  # axial [1/m]

    def radial(self, r: npt.ArrayLike) -> FloatArray:
        return np.asarray(j0(self.a * np.asarray(r, dtype=np.float64)), dtype=np.float64)

    def axial(self, z: npt.ArrayLike) -> FloatArray:
        return np.asarray(
            np.cos(self.b * (np.asarray(z, dtype=np.float64) - self.L / 2)), dtype=np.float64
        )

    def _ring_mean_radial(self, rings: RingPartition) -> FloatArray:
        """Area average of J0(a r) over each ring: 2 [r J1(a r)]/(a (r2² − r1²))."""
        r1, r2 = rings.r_edges[:-1], rings.r_edges[1:]
        integral = (r2 * j1(self.a * r2) - r1 * j1(self.a * r1)) / self.a
        return np.asarray(2.0 * integral / (r2**2 - r1**2), dtype=np.float64)

    @property
    def peaking_radial(self) -> float:
        """Peak / average of the radial shape over the fuel; aR/(2 J1(aR)) without a shaft [-]."""
        mean = self._radial_integral / (math.pi * (self.R**2 - self.R_shaft**2))
        return float(self.radial(self.R_shaft) / mean)

    @property
    def _radial_integral(self) -> float:
        """∫ J0(a r) 2πr dr over the fuel [m²]."""
        r, r0 = self.R, self.R_shaft
        return float(2.0 * math.pi * (r * j1(self.a * r) - r0 * j1(self.a * r0)) / self.a)

    @property
    def peaking_axial(self) -> float:
        """Peak / active-length average of the axial shape [-]."""
        half = self.b * self.L / 2.0
        return float(half / math.sin(half))

    def map_to_rings(
        self, rings: RingPartition, cell_area: float, z: FloatArray, P_fuel: float
    ) -> RingPowerMap:
        """Per-channel linear powers that conserve ``P_fuel`` [W] exactly (see module docstring)."""
        axial = self.axial(z)
        unscaled = cell_area * np.outer(self._ring_mean_radial(rings), axial)
        n_channels = rings.areas / cell_area
        total = float(np.sum(n_channels * trapezoid(unscaled, z, axis=1)))
        scale = P_fuel / total if total > 0 else 0.0
        peak = float(self.radial(self.R_shaft))
        return RingPowerMap(
            z=z,
            q_lin_rings=unscaled * scale,
            q_lin_hot=cell_area * peak * axial * scale,
            r_hot=self.R_shaft,
        )

    def density(self, r: FloatArray, z: FloatArray, P_fuel: float) -> FloatArray:
        """Homogenised power density q'''(r, z) [W/m³] on a grid, shape (n_r, n_z)."""
        axial_int = 2.0 / self.b * math.sin(self.b * self.L / 2.0)
        C = P_fuel / (self._radial_integral * axial_int)
        return np.asarray(C * np.outer(self.radial(r), self.axial(z)), dtype=np.float64)
