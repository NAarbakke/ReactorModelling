"""NASA 7-coefficient ideal-gas thermodynamic polynomials for the species in air.

For each species the polynomials give, with T in K and R_u the universal gas constant:

    c_p/R_u = a1 + a2 T + a3 T^2 + a4 T^3 + a5 T^4
    h/(R_u T) = a1 + a2 T/2 + a3 T^2/3 + a4 T^3/4 + a5 T^4/5 + a6/T
    s°/R_u = a1 ln T + a2 T + a3 T^2/2 + a4 T^3/3 + a5 T^4/4 + a7

There are two sets of coefficients: ``low`` for T < T_mid = 1000 K and ``high`` for T >= T_mid.
h includes the enthalpy of formation at 298.15 K, which is zero for N2, O2 and Ar.

Coefficient sources (copied digit for digit):

* N2 and Ar: A. Burcat & B. Ruscic, "Third Millennium Ideal Gas and Condensed Phase Thermochemical
  Database for Combustion", ANL-05/20 & TAE 960 (2005). Burcat entries "N2 REF ELEMENT" and
  "AR REF ELEMENT" (200-6000 K).
* O2 and CO2: GRI-Mech 3.0 thermodynamic data file ``thermo30.dat`` (Smith et al., 1999). Entries
  "O2 TPIS89" and "CO2 L 7/88" (200-3500 K). These derive from Gurvich et al. (TPIS, 1989) and
  McBride et al., NASA TM-4513 (1993).

All four sets are checked against NIST-JANAF tables in ``tests/gas/test_air_properties.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = ["R_UNIVERSAL", "SPECIES", "Nasa7Polynomial", "Nasa7Species"]

#: Universal gas constant [J/(mol*K)] (CODATA 2018, exact).
R_UNIVERSAL = 8.314462618

FloatArray = npt.NDArray[np.float64]


class Nasa7Polynomial:
    """Evaluates a NASA-7 polynomial pair (low and high range) in dimensionless form.

    Vectorised over ``T``. The species and the pre-mixed air mixture both use this class, so the
    polynomial maths exists in one place only.

    Parameters
    ----------
    low, high : array_like, shape (7,)
        Coefficients a1..a7 below and above ``T_mid``.
    T_mid : float
        Switch temperature [K].
    """

    def __init__(self, low: npt.ArrayLike, high: npt.ArrayLike, T_mid: float) -> None:
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self.T_mid = float(T_mid)
        if self.low.shape != (7,) or self.high.shape != (7,):
            raise ValueError("NASA-7 needs 7 coefficients per range")
        self._low_floats = tuple(float(v) for v in self.low)
        self._high_floats = tuple(float(v) for v in self.high)

    @classmethod
    def weighted_sum(cls, polys: list[Nasa7Polynomial], weights: list[float]) -> Nasa7Polynomial:
        """Mole-fraction-weighted mixture. All the polynomials must share ``T_mid``."""
        if len({p.T_mid for p in polys}) != 1:
            raise ValueError("cannot pre-mix NASA-7 polynomials with different T_mid")
        low = sum((w * p.low for p, w in zip(polys, weights, strict=True)), np.zeros(7))
        high = sum((w * p.high for p, w in zip(polys, weights, strict=True)), np.zeros(7))
        return cls(low, high, polys[0].T_mid)

    def _coeffs(self, T: FloatArray) -> FloatArray | tuple[float, ...]:
        """Coefficients for each temperature: shape (7, *T.shape), or one set of 7 floats when
        every T lies in the same range (the common case, and much cheaper to evaluate)."""
        if T.size and float(np.max(T)) < self.T_mid:
            return self._low_floats
        if T.size and float(np.min(T)) >= self.T_mid:
            return self._high_floats
        T_b = T[np.newaxis, ...]
        lo = self.low.reshape((7,) + (1,) * T.ndim)
        hi = self.high.reshape((7,) + (1,) * T.ndim)
        return np.where(T_b < self.T_mid, lo, hi)

    def cp_R(self, T: npt.ArrayLike) -> FloatArray:
        """c_p/R [-]."""
        T = np.asarray(T, dtype=np.float64)
        a = self._coeffs(T)
        return np.asarray(a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * a[4]))), dtype=np.float64)

    def h_RT(self, T: npt.ArrayLike) -> FloatArray:
        """h/(R T) [-], including the formation enthalpy through a6."""
        T = np.asarray(T, dtype=np.float64)
        a = self._coeffs(T)
        return np.asarray(
            a[0] + T * (a[1] / 2 + T * (a[2] / 3 + T * (a[3] / 4 + T * a[4] / 5))) + a[5] / T,
            dtype=np.float64,
        )

    def s_R(self, T: npt.ArrayLike) -> FloatArray:
        """s°/R [-] at the standard-state pressure."""
        T = np.asarray(T, dtype=np.float64)
        a = self._coeffs(T)
        return np.asarray(
            a[0] * np.log(T) + T * (a[1] + T * (a[2] / 2 + T * (a[3] / 3 + T * a[4] / 4))) + a[6],
            dtype=np.float64,
        )


@dataclass(frozen=True, slots=True)
class Nasa7Species:
    """One species' NASA-7 fit.

    Attributes
    ----------
    name : str
        Species name.
    molar_mass : float
        Molar mass [kg/mol].
    low, high : tuple[float, ...]
        Coefficients a1..a7 for T below / above ``T_mid``.
    T_min, T_mid, T_max : float
        Lower bound, switch and upper bound of the fit [K].
    source : str
        Citation for the coefficients.
    """

    name: str
    molar_mass: float
    low: tuple[float, float, float, float, float, float, float]
    high: tuple[float, float, float, float, float, float, float]
    T_min: float
    T_mid: float
    T_max: float
    source: str

    def polynomial(self) -> Nasa7Polynomial:
        """This species' fit as an evaluator."""
        return Nasa7Polynomial(self.low, self.high, self.T_mid)


_BURCAT = "Burcat & Ruscic, ANL-05/20 / TAE 960 (2005)"
_GRI = "GRI-Mech 3.0 thermo30.dat (Smith et al. 1999)"

SPECIES: dict[str, Nasa7Species] = {
    "N2": Nasa7Species(
        name="N2",
        molar_mass=28.0134e-3,
        low=(
            3.53100528e00,
            -1.23660988e-04,
            -5.02999433e-07,
            2.43530612e-09,
            -1.40881235e-12,
            -1.04697628e03,
            2.96747038e00,
        ),
        high=(
            2.95257637e00,
            1.39690040e-03,
            -4.92631603e-07,
            7.86010195e-11,
            -4.60755204e-15,
            -9.23948688e02,
            5.87188762e00,
        ),
        T_min=200.0,
        T_mid=1000.0,
        T_max=6000.0,
        source=_BURCAT + ', "N2 REF ELEMENT"',
    ),
    "O2": Nasa7Species(
        name="O2",
        molar_mass=31.9988e-3,
        low=(
            3.78245636e00,
            -2.99673416e-03,
            9.84730201e-06,
            -9.68129509e-09,
            3.24372837e-12,
            -1.06394356e03,
            3.65767573e00,
        ),
        high=(
            3.28253784e00,
            1.48308754e-03,
            -7.57966669e-07,
            2.09470555e-10,
            -2.16717794e-14,
            -1.08845772e03,
            5.45323129e00,
        ),
        T_min=200.0,
        T_mid=1000.0,
        T_max=3500.0,
        source=_GRI + ', "O2 TPIS89"',
    ),
    "Ar": Nasa7Species(
        name="Ar",
        molar_mass=39.948e-3,
        low=(2.5, 0.0, 0.0, 0.0, 0.0, -7.45375e02, 4.37967491e00),
        high=(2.5, 0.0, 0.0, 0.0, 0.0, -7.45375e02, 4.37967491e00),
        T_min=200.0,
        T_mid=1000.0,
        T_max=6000.0,
        source=_BURCAT + ', "AR REF ELEMENT"',
    ),
    "CO2": Nasa7Species(
        name="CO2",
        molar_mass=44.0095e-3,
        low=(
            2.35677352e00,
            8.98459677e-03,
            -7.12356269e-06,
            2.45919022e-09,
            -1.43699548e-13,
            -4.83719697e04,
            9.90105222e00,
        ),
        high=(
            3.85746029e00,
            4.41437026e-03,
            -2.21481404e-06,
            5.23490188e-10,
            -4.72084164e-14,
            -4.87591660e04,
            2.27163806e00,
        ),
        T_min=200.0,
        T_mid=1000.0,
        T_max=3500.0,
        source=_GRI + ', "CO2 L 7/88"',
    ),
}
