"""The default coolant model: a thermally perfect N2/O2/Ar/CO2 mixture (real c_p(T))."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from reactorcore.errors import ModelWarning, Severity, WarningCode
from reactorcore.gas.base import P_REF, FloatArray
from reactorcore.gas.composition import DRY_AIR, GasComposition
from reactorcore.gas.nasa7 import R_UNIVERSAL, SPECIES, Nasa7Polynomial
from reactorcore.gas.transport import TransportLaw, air_transport_fits

__all__ = ["T_DISSOCIATION_WARN", "ThermallyPerfectMixture", "air"]

#: Above this temperature O2 dissociation matters, and it is not modelled [K] (theory doc §4.1).
T_DISSOCIATION_WARN = 2000.0


class ThermallyPerfectMixture:
    """Ideal-gas mixture of fixed composition, with c_p(T) from NASA-7 polynomials.

    All the bundled species share T_mid = 1000 K, so the mixture is itself one NASA-7 pair, with
    mole-fraction-weighted coefficients. Evaluating it costs the same as one species.

    Transport properties use Sutherland's law for **air**. A non-air composition produces a warning
    from :meth:`range_warnings`.

    Parameters
    ----------
    composition : GasComposition
        Mole fractions. Default: dry air.
    mu_law, k_law : TransportLaw, optional
        Viscosity and conductivity. Default: fits to Lemmon & Jacobsen (2004).
    """

    def __init__(
        self,
        composition: GasComposition = DRY_AIR,
        mu_law: TransportLaw | None = None,
        k_law: TransportLaw | None = None,
    ) -> None:
        self.composition = composition
        default_mu, default_k = air_transport_fits()
        self.mu_law: TransportLaw = mu_law if mu_law is not None else default_mu
        self.k_law: TransportLaw = k_law if k_law is not None else default_k
        species = [SPECIES[s] for s in composition.species]
        x = list(composition.mole_fractions)
        self._poly = Nasa7Polynomial.weighted_sum([sp.polynomial() for sp in species], x)
        self._R = R_UNIVERSAL / composition.molar_mass
        self.T_valid = (max(sp.T_min for sp in species), min(sp.T_max for sp in species))
        # Ideal entropy of mixing, -Σ x ln x (per R_u per mole).
        x_arr = np.array(x)
        x_pos = x_arr[x_arr > 0]
        self._s_mix_R = float(-np.sum(x_pos * np.log(x_pos)))

    def __repr__(self) -> str:
        return f"ThermallyPerfectMixture({self.composition.as_dict()})"

    # --- thermodynamics -------------------------------------------------------------------
    @property
    def R(self) -> float:
        """Specific gas constant [J/(kg·K)]."""
        return self._R

    @property
    def T_mid(self) -> float:
        """Polynomial switch temperature [K]."""
        return self._poly.T_mid

    def cp(self, T: npt.ArrayLike) -> FloatArray:
        """c_p(T) [J/(kg·K)]."""
        return self._R * self._poly.cp_R(T)

    def cv(self, T: npt.ArrayLike) -> FloatArray:
        """c_v(T) = c_p − R [J/(kg·K)]."""
        return self.cp(T) - self._R

    def gamma(self, T: npt.ArrayLike) -> FloatArray:
        """γ(T) = c_p/(c_p − R) [-]."""
        cp = self.cp(T)
        return np.asarray(cp / (cp - self._R), dtype=np.float64)

    def h(self, T: npt.ArrayLike) -> FloatArray:
        """h(T) [J/kg], including the formation enthalpy (zero for N2, O2 and Ar)."""
        T_arr = np.asarray(T, dtype=np.float64)
        return self._R * T_arr * self._poly.h_RT(T_arr)

    def s(self, T: npt.ArrayLike, p: npt.ArrayLike) -> FloatArray:
        """s(T, p) = Σx_i s_i°(T) − R Σx_i ln x_i − R ln(p/P_REF) [J/(kg·K)]."""
        p_arr = np.asarray(p, dtype=np.float64)
        return np.asarray(
            self._R * (self._poly.s_R(T) + self._s_mix_R - np.log(p_arr / P_REF)), dtype=np.float64
        )

    def speed_of_sound(self, T: npt.ArrayLike) -> FloatArray:
        """a = sqrt(γ R T) [m/s]."""
        T_arr = np.asarray(T, dtype=np.float64)
        return np.asarray(np.sqrt(self.gamma(T_arr) * self._R * T_arr), dtype=np.float64)

    def T_from_h(
        self, h: npt.ArrayLike, tol: float = 1e-12, atol: float = 1e-6, max_iter: int = 50
    ) -> FloatArray:
        """Invert h(T) by Newton's method. h is strictly increasing, so the root is unique.

        Parameters
        ----------
        h : array_like
            Specific enthalpy [J/kg].
        tol : float
            Relative convergence tolerance on T.
        atol : float
            Absolute tolerance on T [K]. The published low and high coefficient sets differ in h by
            about 4e-4 J/kg at T_mid, which makes Newton oscillate by about 1e-7 K there.
        max_iter : int
            Iteration cap. Newton normally converges in 3-5 iterations.

        Returns
        -------
        ndarray
            Temperature [K].
        """
        h_arr = np.asarray(h, dtype=np.float64)
        T = 298.15 + (h_arr - float(self.h(298.15))) / float(self.cp(1000.0))
        T = np.clip(T, 50.0, None)
        for _ in range(max_iter):
            dT = (self.h(T) - h_arr) / self.cp(T)
            T = np.clip(T - dT, 50.0, None)
            if np.all(np.abs(dT) <= tol * T + atol):
                break
        return np.asarray(T, dtype=np.float64)

    # --- transport ------------------------------------------------------------------------
    def mu(self, T: npt.ArrayLike) -> FloatArray:
        """Dynamic viscosity [Pa·s]."""
        return self.mu_law(T)

    def k(self, T: npt.ArrayLike) -> FloatArray:
        """Thermal conductivity [W/(m·K)]."""
        return self.k_law(T)

    def Pr(self, T: npt.ArrayLike) -> FloatArray:
        """Prandtl number μ c_p / k [-]."""
        return np.asarray(self.mu(T) * self.cp(T) / self.k(T), dtype=np.float64)

    # --- diagnostics ----------------------------------------------------------------------
    def range_warnings(self, T_min: float, T_max: float, where: str = "") -> list[ModelWarning]:
        """Warnings for temperatures outside the validity ranges of the fits.

        Parameters
        ----------
        T_min, T_max : float
            Extremes of the temperatures the caller encountered [K].
        where : str
            Location label to attach to the warnings.
        """
        out: list[ModelWarning] = []
        lo, hi = self.T_valid
        if T_min < lo or T_max > hi:
            out.append(
                ModelWarning(
                    WarningCode.PROPERTY_RANGE,
                    f"air thermodynamic fit valid {lo:.0f}-{hi:.0f} K; "
                    f"saw {T_min:.0f}-{T_max:.0f} K",
                    where,
                    Severity.SEVERE,
                )
            )
        if T_max > T_DISSOCIATION_WARN:
            out.append(
                ModelWarning(
                    WarningCode.AIR_ABOVE_2000K,
                    f"air reaches {T_max:.0f} K > 2000 K; O2 dissociation is not modelled",
                    where,
                )
            )
        for law, name in ((self.mu_law, "viscosity"), (self.k_law, "conductivity")):
            if T_min < law.T_min or T_max > law.T_max:
                out.append(
                    ModelWarning(
                        WarningCode.CORRELATION_RANGE,
                        f"Sutherland {name} quoted ±2% only for {law.T_min:.0f}-{law.T_max:.0f} K",
                        where,
                    )
                )
        if self.composition != DRY_AIR:
            out.append(
                ModelWarning(
                    WarningCode.COMPOSITION,
                    "non-standard composition: transport properties still use the air fits",
                    where,
                    Severity.INFO,
                )
            )
        return out


_DRY_AIR_MODEL = ThermallyPerfectMixture()


def air() -> ThermallyPerfectMixture:
    """The default dry-air model (one shared, immutable-by-convention instance)."""
    return _DRY_AIR_MODEL
