"""Convective heat transfer and wall friction in round channels (theory doc §4.3).

Friction-factor convention
--------------------------
Every friction factor here is the **Darcy** factor ``f_darcy``. Shapiro's equations are written with
the Fanning factor, f_fanning = f_darcy / 4, and Gnielinski uses f_darcy / 8. Conversions go only
through :class:`FrictionConvention`.

Laminar–turbulent transition
----------------------------
Gnielinski (2013, VDI Heat Atlas) blends linearly in Re between the laminar value at Re = 2300 and
the turbulent value at Re = 10⁴. ``smooth_transition=True`` uses a C¹ smoothstep weight instead
(plan issue 3), for the outer optimisers. Both agree at the end points.

Gas property-variation corrections (heating, T_wall > T_bulk)
-------------------------------------------------------------
* Nu × (T_b/T_w)^0.45 (Gnielinski, for gases being heated; theory doc §4.3).
* f × (T_w/T_b)^−0.1 (Petukhov's heated-gas correction, as given in Kays, Crawford & Weigand,
  *Convective Heat and Mass Transfer*; plan issue 17).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt

__all__ = [
    "ColebrookFriction",
    "ConstantFriction",
    "FrictionConvention",
    "FrictionModel",
    "GnielinskiHeatTransfer",
    "LaminarisationIndicators",
    "NoFriction",
    "SmoothTubeFriction",
    "TransitionBlend",
]

FloatArray = npt.NDArray[np.float64]

RE_LAMINAR = 2300.0
RE_TURBULENT = 1.0e4
NU_LAMINAR_UNIFORM_FLUX = 4.36


class FrictionConvention:
    """The single place where Darcy and Fanning friction factors are converted."""

    @staticmethod
    def darcy_to_fanning(f_darcy: npt.ArrayLike) -> FloatArray:
        return np.asarray(np.asarray(f_darcy, dtype=np.float64) / 4.0, dtype=np.float64)

    @staticmethod
    def fanning_to_darcy(f_fanning: npt.ArrayLike) -> FloatArray:
        return np.asarray(np.asarray(f_fanning, dtype=np.float64) * 4.0, dtype=np.float64)


class TransitionBlend:
    """Weight w(Re) of the turbulent value across 2300 < Re < 10⁴: 0 below, 1 above.

    Parameters
    ----------
    smooth : bool
        False: linear in Re (Gnielinski). True: C¹ smoothstep 3s² − 2s³.
    """

    def __init__(self, smooth: bool = False) -> None:
        self.smooth = smooth

    def weight(self, Re: FloatArray) -> FloatArray:
        s = np.clip((Re - RE_LAMINAR) / (RE_TURBULENT - RE_LAMINAR), 0.0, 1.0)
        if self.smooth:
            s = s * s * (3.0 - 2.0 * s)
        return np.asarray(s, dtype=np.float64)


def _filonenko(Re: FloatArray) -> FloatArray:
    """Filonenko smooth-tube Darcy factor, f = (0.790 ln Re − 1.64)^−2."""
    return np.asarray((0.790 * np.log(Re) - 1.64) ** -2, dtype=np.float64)


def _heated_gas_friction_factor(
    T_bulk: npt.ArrayLike | None, T_wall: npt.ArrayLike | None
) -> FloatArray | float:
    if T_bulk is None or T_wall is None:
        return 1.0
    return np.asarray(
        (np.asarray(T_wall, dtype=np.float64) / np.asarray(T_bulk, dtype=np.float64)) ** -0.1,
        dtype=np.float64,
    )


class FrictionModel(Protocol):
    """Anything that gives a Darcy friction factor."""

    def f_darcy(
        self,
        Re: npt.ArrayLike,
        T_bulk: npt.ArrayLike | None = None,
        T_wall: npt.ArrayLike | None = None,
    ) -> FloatArray: ...


class SmoothTubeFriction:
    """Smooth-tube Darcy factor: 64/Re (laminar), Filonenko (turbulent), blended between.

    Parameters
    ----------
    smooth_transition : bool
        Use the C¹ smoothstep blend instead of the linear one.
    """

    def __init__(self, smooth_transition: bool = False) -> None:
        self.blend = TransitionBlend(smooth_transition)

    def f_darcy(
        self,
        Re: npt.ArrayLike,
        T_bulk: npt.ArrayLike | None = None,
        T_wall: npt.ArrayLike | None = None,
    ) -> FloatArray:
        """Darcy friction factor [-], optionally with the heated-gas correction."""
        Re_arr = np.maximum(np.asarray(Re, dtype=np.float64), 1.0)
        f_lam = 64.0 / Re_arr
        f_turb = _filonenko(np.maximum(Re_arr, RE_TURBULENT))
        w = self.blend.weight(Re_arr)
        f_lam_edge = 64.0 / np.clip(Re_arr, None, RE_LAMINAR)
        f_turb_edge = _filonenko(np.full_like(Re_arr, RE_TURBULENT))
        f = np.where(
            Re_arr <= RE_LAMINAR,
            f_lam,
            np.where(Re_arr >= RE_TURBULENT, f_turb, (1 - w) * f_lam_edge + w * f_turb_edge),
        )
        return np.asarray(f * _heated_gas_friction_factor(T_bulk, T_wall), dtype=np.float64)


class ColebrookFriction:
    """Rough-tube Darcy factor from Colebrook–White in turbulent flow, with the same laminar
    branch and transition blend as :class:`SmoothTubeFriction`.

        1/√f = −2 log10( (ε/D)/3.7 + 2.51/(Re √f) )

    Parameters
    ----------
    relative_roughness : float
        ε/D [-].
    smooth_transition : bool
        C¹ blend.
    """

    def __init__(self, relative_roughness: float, smooth_transition: bool = False) -> None:
        self.relative_roughness = relative_roughness
        self.blend = TransitionBlend(smooth_transition)

    def _colebrook(self, Re: FloatArray) -> FloatArray:
        f = _filonenko(Re)  # starting guess
        x = 1.0 / np.sqrt(f)
        for _ in range(50):  # fixed point in x = 1/√f; contracts quickly
            x_new = -2.0 * np.log10(self.relative_roughness / 3.7 + 2.51 * x / Re)
            if np.all(np.abs(x_new - x) <= 1e-13 * np.abs(x)):
                x = x_new
                break
            x = x_new
        return np.asarray(1.0 / x**2, dtype=np.float64)

    def f_darcy(
        self,
        Re: npt.ArrayLike,
        T_bulk: npt.ArrayLike | None = None,
        T_wall: npt.ArrayLike | None = None,
    ) -> FloatArray:
        Re_arr = np.maximum(np.asarray(Re, dtype=np.float64), 1.0)
        f_turb = self._colebrook(np.maximum(Re_arr, RE_TURBULENT))
        f_turb_edge = self._colebrook(np.full_like(Re_arr, RE_TURBULENT))
        w = self.blend.weight(Re_arr)
        f_lam_edge = 64.0 / np.clip(Re_arr, None, RE_LAMINAR)
        f = np.where(
            Re_arr <= RE_LAMINAR,
            64.0 / Re_arr,
            np.where(Re_arr >= RE_TURBULENT, f_turb, (1 - w) * f_lam_edge + w * f_turb_edge),
        )
        return np.asarray(f * _heated_gas_friction_factor(T_bulk, T_wall), dtype=np.float64)


class NoFriction:
    """Frictionless walls (for the analytic Rayleigh-flow test)."""

    def f_darcy(
        self,
        Re: npt.ArrayLike,
        T_bulk: npt.ArrayLike | None = None,
        T_wall: npt.ArrayLike | None = None,
    ) -> FloatArray:
        return np.zeros(np.shape(Re), dtype=np.float64)


class ConstantFriction:
    """A fixed Darcy factor (for the analytic Fanno-flow test)."""

    def __init__(self, f_darcy: float) -> None:
        self.value = f_darcy

    def f_darcy(
        self,
        Re: npt.ArrayLike,
        T_bulk: npt.ArrayLike | None = None,
        T_wall: npt.ArrayLike | None = None,
    ) -> FloatArray:
        return np.full(np.shape(Re), self.value, dtype=np.float64)


class GnielinskiHeatTransfer:
    """Nusselt number for a round tube with uniform heat flux.

    * Re ≤ 2300: Nu = 4.36 (laminar, fully developed, uniform flux).
    * Re ≥ 10⁴: Gnielinski with Filonenko f,
      Nu = (f/8)(Re − 1000)Pr / (1 + 12.7 √(f/8) (Pr^(2/3) − 1)).
    * Between: blended (see module docstring).

    Validity of the turbulent branch: 3000 ≲ Re ≲ 5×10⁶ and 0.5 ≲ Pr ≲ 2000. Entrance effects
    are ignored, which is conservative (theory doc §4.3).

    Parameters
    ----------
    smooth_transition : bool
        C¹ blend instead of linear.
    """

    RE_MAX = 5.0e6
    PR_RANGE = (0.5, 2000.0)

    def __init__(self, smooth_transition: bool = False) -> None:
        self.blend = TransitionBlend(smooth_transition)

    @staticmethod
    def _turbulent(Re: FloatArray, Pr: FloatArray) -> FloatArray:
        f8 = _filonenko(Re) / 8.0
        return np.asarray(
            f8 * (Re - 1000.0) * Pr / (1.0 + 12.7 * np.sqrt(f8) * (Pr ** (2.0 / 3.0) - 1.0)),
            dtype=np.float64,
        )

    def nusselt(
        self,
        Re: npt.ArrayLike,
        Pr: npt.ArrayLike,
        T_bulk: npt.ArrayLike | None = None,
        T_wall: npt.ArrayLike | None = None,
    ) -> FloatArray:
        """Nu [-]. Give T_bulk and T_wall [K] to apply the heated-gas (T_b/T_w)^0.45 correction."""
        Re_arr = np.maximum(np.asarray(Re, dtype=np.float64), 1.0)
        Pr_arr = np.broadcast_to(np.asarray(Pr, dtype=np.float64), Re_arr.shape)
        nu_turb = self._turbulent(np.maximum(Re_arr, RE_TURBULENT), Pr_arr)
        nu_turb_edge = self._turbulent(np.full_like(Re_arr, RE_TURBULENT), Pr_arr)
        w = self.blend.weight(Re_arr)
        nu = np.where(
            Re_arr <= RE_LAMINAR,
            NU_LAMINAR_UNIFORM_FLUX,
            np.where(
                Re_arr >= RE_TURBULENT,
                nu_turb,
                (1 - w) * NU_LAMINAR_UNIFORM_FLUX + w * nu_turb_edge,
            ),
        )
        if T_bulk is not None and T_wall is not None:
            nu = (
                nu
                * (np.asarray(T_bulk, dtype=np.float64) / np.asarray(T_wall, dtype=np.float64))
                ** 0.45
            )
        return np.asarray(nu, dtype=np.float64)


class LaminarisationIndicators:
    """Flags for laminarisation of strongly heated gas flow (theory doc §4.3; McEligot et al.)."""

    #: Acceleration parameter above which laminarisation tends to occur.
    K_V_THRESHOLD = 3.0e-6
    #: Heating parameter of this order indicates a risk (literature thresholds: a few × 1e-3).
    Q_PLUS_THRESHOLD = 1.0e-3

    @staticmethod
    def acceleration_parameter(
        nu: npt.ArrayLike, U: npt.ArrayLike, dU_dx: npt.ArrayLike
    ) -> FloatArray:
        """K_v = (ν/U²) dU/dx [-]. ν kinematic viscosity [m²/s], U velocity [m/s], dU/dx [1/s]."""
        U_arr = np.asarray(U, dtype=np.float64)
        return np.asarray(np.asarray(nu) / U_arr**2 * np.asarray(dU_dx), dtype=np.float64)

    @staticmethod
    def heating_parameter(
        q_wall: npt.ArrayLike, G: npt.ArrayLike, cp: npt.ArrayLike, T_in: npt.ArrayLike
    ) -> FloatArray:
        """q⁺ = q''_w/(G c_p T_in) [-]. q''_w [W/m²], G [kg/(m²·s)], c_p [J/(kg·K)], T_in [K]."""
        return np.asarray(
            np.asarray(q_wall) / (np.asarray(G) * np.asarray(cp) * np.asarray(T_in)),
            dtype=np.float64,
        )
