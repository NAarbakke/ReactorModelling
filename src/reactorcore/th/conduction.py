"""Conduction and thermal stress in the equivalent-annulus unit cell (theory doc §4.2).

Temperatures
------------
The fuel annulus r_i ≤ r ≤ r_o has uniform q''' and an insulated outer boundary. With the Kirchhoff
transform θ(T) = ∫ k dT, the equation becomes linear in θ for any k(T):

    θ(r) = θ(T_i) + (q'''/4) [ r_i² − r² + 2 r_o² ln(r/r_i) ]
    θ(T_max) = θ(T_i) + (q''' r_o²/4) [ 2 ln(r_o/r_i) − 1 + (r_i/r_o)² ]       (peak at r_o)

For constant k this reduces to the theory doc's ΔT formula. The coating (r_ch ≤ r ≤ r_i) carries
the whole linear power q' with no source of its own:

    θ_c(T_i) = θ_c(T_wall) + q' ln(r_i/r_ch) / (2π)

Stress
------
Thermoelastic stresses in a long hollow cylinder with free inner and outer surfaces (Timoshenko &
Goodier, *Theory of Elasticity*, §150–151; Boley & Weiner, *Theory of Thermal Stresses*). With
I(r) = ∫_a^r T r dr:

    σ_r = αE/((1−ν) r²) [ (r²−a²)/(b²−a²) I(b) − I(r) ]
    σ_θ = αE/((1−ν) r²) [ (r²+a²)/(b²−a²) I(b) + I(r) − T r² ]
    σ_z = αE/(1−ν) [ 2 I(b)/(b²−a²) − T ]                    generalised plane strain (default)
    σ_z = ν(σ_r + σ_θ) − αE (T − T_mean)                      plane strain, about mean temperature

Taking the cell boundary as traction-free is an approximation for a monolithic block, where the true
condition is periodic. E, ν and α are taken at the cell's mean temperature.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.integrate import cumulative_trapezoid

from reactorcore.geometry.unit_cell import UnitCell

__all__ = [
    "KirchhoffTransform",
    "StressField",
    "ThermoelasticStress",
    "UnitCellConduction",
    "UnitCellTemperatures",
]

FloatArray = npt.NDArray[np.float64]
ConductivityFunction = Callable[[FloatArray], FloatArray]

# Gauss–Legendre nodes for the area average over the annulus.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)


class KirchhoffTransform:
    """θ(T) = ∫_{T_lo}^{T} k(T') dT' and its inverse, tabulated on a fine grid.

    Parameters
    ----------
    k : callable
        Conductivity k(T) [W/(m·K)], vectorised.
    T_lo, T_hi : float
        Table range [K]. Values outside it are extrapolated linearly with the end conductivity.
    dT : float
        Table spacing [K].
    """

    def __init__(
        self, k: ConductivityFunction, T_lo: float = 100.0, T_hi: float = 5000.0, dT: float = 0.5
    ) -> None:
        self.T_grid = np.arange(T_lo, T_hi + dT, dT)
        k_grid = np.asarray(k(self.T_grid), dtype=np.float64)
        if np.any(k_grid <= 0):
            raise ValueError("conductivity must be positive")
        self.theta_grid = cumulative_trapezoid(k_grid, self.T_grid, initial=0.0)
        self._k_lo, self._k_hi = float(k_grid[0]), float(k_grid[-1])

    def theta(self, T: npt.ArrayLike) -> FloatArray:
        """θ(T) [W/m]."""
        T_arr = np.asarray(T, dtype=np.float64)
        th = np.interp(T_arr, self.T_grid, self.theta_grid)
        th = np.where(T_arr < self.T_grid[0], (T_arr - self.T_grid[0]) * self._k_lo, th)
        th = np.where(
            T_arr > self.T_grid[-1],
            self.theta_grid[-1] + (T_arr - self.T_grid[-1]) * self._k_hi,
            th,
        )
        return np.asarray(th, dtype=np.float64)

    def T_of(self, theta: npt.ArrayLike) -> FloatArray:
        """Inverse: T(θ) [K]."""
        th = np.asarray(theta, dtype=np.float64)
        T = np.interp(th, self.theta_grid, self.T_grid)
        T = np.where(th < 0.0, self.T_grid[0] + th / self._k_lo, T)
        T = np.where(
            th > self.theta_grid[-1], self.T_grid[-1] + (th - self.theta_grid[-1]) / self._k_hi, T
        )
        return np.asarray(T, dtype=np.float64)


@dataclass(frozen=True)
class UnitCellTemperatures:
    """Unit-cell results at a set of axial nodes. Temperatures in K, fluxes in W/m² and W/m³.

    Attributes
    ----------
    T_wall : ndarray
        Channel surface (air side) temperature.
    T_coating_max : ndarray
        Coating/fuel interface temperature (the hottest point of the coating).
    T_fuel_max : ndarray
        Peak fuel temperature, at the cell boundary between channels.
    T_fuel_avg : ndarray
        Volume-averaged fuel temperature (the Doppler temperature).
    q_wall : ndarray
        Heat flux into the air at the channel wall.
    q_fuel : ndarray
        Volumetric heat generation in the fuel, q'''.
    """

    T_wall: FloatArray
    T_coating_max: FloatArray
    T_fuel_max: FloatArray
    T_fuel_avg: FloatArray
    q_wall: FloatArray
    q_fuel: FloatArray


class UnitCellConduction:
    """Steady radial conduction in one unit cell, vectorised over axial nodes.

    Parameters
    ----------
    cell : UnitCell
        Geometry.
    k_fuel : callable
        Fuel conductivity k(T) [W/(m·K)] (hot-channel and irradiation factors already applied).
    k_coating : callable, optional
        Coating conductivity. Required if the cell has a coating.
    """

    def __init__(
        self,
        cell: UnitCell,
        k_fuel: ConductivityFunction,
        k_coating: ConductivityFunction | None = None,
    ) -> None:
        self.cell = cell
        self.fuel = KirchhoffTransform(k_fuel)
        self.has_coating = cell.r_fuel_inner > cell.r_channel
        if self.has_coating and k_coating is None:
            raise ValueError("coated cell needs k_coating")
        self.coating = KirchhoffTransform(k_coating) if self.has_coating and k_coating else None
        ri, ro = cell.r_fuel_inner, cell.r_outer
        self._peak_geom = ro**2 / 4.0 * (2.0 * math.log(ro / ri) - 1.0 + (ri / ro) ** 2)
        # Gauss points for the area average over [ri, ro]
        self._r_gauss = 0.5 * (ro - ri) * _GL_X + 0.5 * (ro + ri)
        self._w_gauss = 0.5 * (ro - ri) * _GL_W * self._r_gauss / (0.5 * (ro**2 - ri**2))

    def _theta_offset(self, r: FloatArray) -> FloatArray:
        """(θ(r) − θ_i)/q''' for the fuel annulus [m²]."""
        ri, ro = self.cell.r_fuel_inner, self.cell.r_outer
        return np.asarray((ri**2 - r**2 + 2.0 * ro**2 * np.log(r / ri)) / 4.0, dtype=np.float64)

    def _interface_temperature(self, T_wall: FloatArray, q_lin: FloatArray) -> FloatArray:
        if self.coating is None:
            return T_wall
        dtheta = q_lin * math.log(self.cell.r_fuel_inner / self.cell.r_channel) / (2.0 * math.pi)
        return self.coating.T_of(self.coating.theta(T_wall) + dtheta)

    def solve(self, T_wall: npt.ArrayLike, q_lin: npt.ArrayLike) -> UnitCellTemperatures:
        """Temperatures for a channel-wall temperature [K] and linear power per channel [W/m]."""
        T_w = np.asarray(T_wall, dtype=np.float64)
        q_l = np.asarray(q_lin, dtype=np.float64)
        q3 = q_l / self.cell.fuel_area
        T_i = self._interface_temperature(T_w, q_l)
        theta_i = self.fuel.theta(T_i)
        T_max = self.fuel.T_of(theta_i + q3 * self._peak_geom)
        theta_g = theta_i[..., None] + q3[..., None] * self._theta_offset(self._r_gauss)
        T_avg = np.sum(self.fuel.T_of(theta_g) * self._w_gauss, axis=-1)
        return UnitCellTemperatures(
            T_wall=T_w,
            T_coating_max=T_i,
            T_fuel_max=T_max,
            T_fuel_avg=np.asarray(T_avg),
            q_wall=q_l / (2.0 * math.pi * self.cell.r_channel),
            q_fuel=q3,
        )

    def radial_profile(
        self, T_wall: npt.ArrayLike, q_lin: npt.ArrayLike, n_r: int = 65
    ) -> tuple[FloatArray, FloatArray]:
        """Fuel temperature T(r) on a uniform grid over [r_i, r_o].

        Returns
        -------
        r : ndarray, shape (n_r,)
        T : ndarray, shape (..., n_r)
        """
        T_w = np.asarray(T_wall, dtype=np.float64)
        q_l = np.asarray(q_lin, dtype=np.float64)
        r = np.linspace(self.cell.r_fuel_inner, self.cell.r_outer, n_r)
        theta_i = self.fuel.theta(self._interface_temperature(T_w, q_l))
        theta = theta_i[..., None] + (q_l / self.cell.fuel_area)[..., None] * self._theta_offset(r)
        return r, self.fuel.T_of(theta)


@dataclass(frozen=True)
class StressField:
    """Stress components [Pa] on the radial grid (shape (..., n_r)), and the peak tension."""

    sigma_r: FloatArray
    sigma_theta: FloatArray
    sigma_z: FloatArray

    @property
    def peak_tensile(self) -> FloatArray:
        """Largest tensile normal stress over r and all components [Pa] (≥ 0)."""
        peak = np.maximum(np.maximum(self.sigma_r, self.sigma_theta), self.sigma_z).max(axis=-1)
        return np.asarray(np.maximum(peak, 0.0), dtype=np.float64)


class ThermoelasticStress:
    """Thermal stresses in the fuel annulus (see the module docstring for the equations).

    Parameters
    ----------
    model : {"generalised_plane_strain", "plane_strain"}
        Axial condition. The default leaves the block free to grow axially, with zero net force.
    """

    def __init__(
        self,
        model: Literal["generalised_plane_strain", "plane_strain"] = "generalised_plane_strain",
    ) -> None:
        self.model = model

    def stresses(
        self,
        r: FloatArray,
        T: FloatArray,
        E: npt.ArrayLike,
        nu: npt.ArrayLike,
        alpha: npt.ArrayLike,
    ) -> StressField:
        """Stresses for the temperature profile ``T`` (..., n_r) [K] on radii ``r`` (n_r,) [m].

        ``E`` [Pa], ``nu`` [-] and ``alpha`` [1/K] are scalars, or broadcast against T[..., 0].
        """
        a, b = float(r[0]), float(r[-1])
        E_ = np.asarray(E, dtype=np.float64)[..., None]
        nu_ = np.asarray(nu, dtype=np.float64)[..., None]
        al_ = np.asarray(alpha, dtype=np.float64)[..., None]
        c = al_ * E_ / (1.0 - nu_)
        I_r = cumulative_trapezoid(T * r, r, axis=-1, initial=0.0)
        I_b = I_r[..., -1:]
        span = b**2 - a**2
        sigma_r = c / r**2 * ((r**2 - a**2) / span * I_b - I_r)
        sigma_t = c / r**2 * ((r**2 + a**2) / span * I_b + I_r - T * r**2)
        T_mean = 2.0 * I_b / span
        if self.model == "generalised_plane_strain":
            sigma_z = c * (T_mean - T)
        else:
            sigma_z = nu_ * (sigma_r + sigma_t) - al_ * E_ * (T - T_mean)
        return StressField(
            np.asarray(sigma_r, dtype=np.float64),
            np.asarray(sigma_t, dtype=np.float64),
            np.asarray(sigma_z, dtype=np.float64),
        )
