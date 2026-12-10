"""Published material-property correlations, transcribed with their sources.

These generate the bundled material cards (``tools/build_material_cards.py``); the runtime model
reads the cards, not these functions. Every function states its source equation, units and
validity range. Temperatures in K, results in SI.

Sources (all read from the documents themselves; page/equation numbers given per function):

* [UNH] Z.A. Miller et al., "Uranium Mononitride (UN) Handbook", LA-UR-24-29668, LANL (2024).
  OSTI 2440180, doi:10.2172/2440180.
* [MATLIB] K.J. Geelhood et al., "MatLib-1.2.1: Nuclear Material Properties Library",
  PNNL-35702 (2024).
* [MATPRO] D.L. Hagrman, G.A. Reymann (eds.), "MATPRO-Version 11: A Handbook of Materials
  Properties for Use in the Analysis of Light Water Reactor Fuel Rod Behavior", NUREG/CR-0497,
  TREE-1280 (1979). OSTI 6442256.
* [SNEAD] L.L. Snead et al., "Handbook of SiC properties for fuel performance modeling",
  J. Nucl. Mater. 371 (2007) 329-377; correlations as implemented and documented in the MOOSE
  solid_properties module (ThermalMonolithicSiCProperties), which cites it.
* [ORNL-SIC] T. Koyanagi et al., "Handbook of LWR SiC/SiC Cladding Properties - Revision 1",
  ORNL/TM-2018/912 (2018).
* [BEOH] J.J. Petrovic, C.L. Haertling, "Beryllium Oxide (BeO) Handbook", LA-UR-20-24561, LANL
  (2020); figures reproduced from its ref. 4 (Battelle, "Engineering Property Data on Selected
  Ceramics, Vol. III, Single Oxides").
* [JANAF] NIST-JANAF Thermochemical Tables, table C-010, Boron Carbide (B4C), June 1983.
* [WZ] C. Wood, A. Zoltan, "Thermal Conductivity Behavior of Boron Carbides", SAND-83-2362C
  (1983), Fig. 3.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
ArrayLike = npt.ArrayLike

R_GAS = 8.314462618  # J/(mol K)
K_BOLTZMANN = 1.38e-23  # J/K, the value [MATLIB] eq. 2-9 uses


def _T(T: ArrayLike) -> FloatArray:
    return np.asarray(T, dtype=np.float64)


# --- uranium mononitride ([UNH]) ---------------------------------------------------------------
class UN:
    """Uranium mononitride."""

    #: Theoretical density at ~300 K [kg/m³]: 14.317 g/cm³ ([UNH] §1, eq. 1, lattice 4.899 Å).
    THEORETICAL_DENSITY = 14317.0
    #: Molar mass of UN with natural uranium [kg/mol] (238.029 + 14.007 g/mol; standard atomic
    #: weights). Enrichment to 19.75 % lowers it by 0.2 %, which is neglected.
    MOLAR_MASS = 0.252036
    #: Melting point [K] with 0.25 MPa N2 over-pressure, 3120 ± 30 K ([UNH] §1).
    T_MELT = 3120.0

    @staticmethod
    def conductivity(T: ArrayLike, porosity: float) -> FloatArray:
        """k = 2.123 exp(−2.14 P) T^0.338 [W/(m K)]; P 0-0.20, 298-1923 K ([UNH] eq. 34)."""
        return np.asarray(2.123 * np.exp(-2.14 * porosity) * _T(T) ** 0.338)

    @classmethod
    def specific_heat(cls, T: ArrayLike) -> FloatArray:
        """c_p [J/(kg K)] from [UNH] eq. 38 (Hayes et al.), 298-2900 K, θ_E = 365.7 K.

        C_p = 51.14 (θ/T)² e^{θ/T}/(e^{θ/T} − 1)² + 9.941e-3 T  [J/(mol K)], / molar mass.
        """
        t = _T(T)
        x = 365.7 / t
        cp_mol = 51.14 * x**2 * np.exp(x) / np.expm1(x) ** 2 + 9.941e-3 * t
        return np.asarray(cp_mol / cls.MOLAR_MASS)

    @staticmethod
    def thermal_expansion(T: ArrayLike) -> FloatArray:
        """α = 2.089e-6 T^0.209 [1/K]; 298-2523 K, P 0-0.20 ([UNH] eq. 24)."""
        return np.asarray(2.089e-6 * _T(T) ** 0.209)

    @staticmethod
    def youngs_modulus(T: ArrayLike, percent_td: float) -> FloatArray:
        """E = 2.479e-4 D^3.013 (1.0728 − 2.4269e-4 T) GPa → Pa; 300-1800 K ([UNH] eq. 9)."""
        return np.asarray(2.479e-4 * percent_td**3.013 * (1.0728 - 2.4269e-4 * _T(T)) * 1e9)

    @staticmethod
    def poisson_ratio(T: ArrayLike, percent_td: float) -> FloatArray:
        """ν = 7.575e-4 D^1.286 (0.9949 + 5.3524e-6 T + 3.9272e-8 T²); 300-1800 K ([UNH] eq. 12)."""
        t = _T(T)
        return np.asarray(
            7.575e-4 * percent_td**1.286 * (0.9949 + 5.3524e-6 * t + 3.9272e-8 * t**2)
        )


# --- uranium dioxide ([MATLIB], [MATPRO]) ------------------------------------------------------
class UO2:
    """Uranium dioxide, fresh (burnup 0), stoichiometric, no gadolinia."""

    #: Theoretical density [kg/m³] ([MATLIB] §2.1.6).
    THEORETICAL_DENSITY = 10960.0
    #: Melting point at zero burnup [K] ([MATLIB] eq. 2-8).
    T_MELT = 3113.15

    @staticmethod
    def conductivity(T: ArrayLike, fraction_td: float = 0.95) -> FloatArray:
        """NFI model, burnup 0 ([MATLIB] eq. 2-1), density-adjusted by eq. 2-4 (Lucuta).

        k95 = 1/(A + B T) + C/T² exp(−D/T), A = 0.0452, B = 2.46e-4, C = 3.5e9, D = 16361;
        k_d = 1.0789 k95 d/(1 + 0.5(1 − d)).
        """
        t = _T(T)
        k95 = 1.0 / (0.0452 + 2.46e-4 * t) + 3.5e9 / t**2 * np.exp(-16361.0 / t)
        d = fraction_td
        return np.asarray(1.0789 * k95 * d / (1.0 + 0.5 * (1.0 - d)))

    @staticmethod
    def specific_heat(T: ArrayLike, om_ratio: float = 2.0) -> FloatArray:
        """c_p [J/(kg K)], [MATLIB] eq. 2-5 with Table 2-1 (Kerrisk & Clifton): 300 K-melting.

        K1 θ² e^{θ/T}/(T²(e^{θ/T} − 1)²) + K2 T + Y K3 E_D/(2 R T²) e^{−E_D/(R T)}.
        """
        t = _T(T)
        K1, K2, K3, theta, ED, R = 296.7, 2.43e-2, 8.745e7, 535.285, 1.577e5, 8.3143
        x = theta / t
        return np.asarray(
            K1 * x**2 * np.exp(x) / np.expm1(x) ** 2
            + K2 * t
            + om_ratio * K3 * ED / (2.0 * R * t**2) * np.exp(-ED / (R * t))
        )

    @staticmethod
    def thermal_strain(T: ArrayLike) -> FloatArray:
        """ΔL/L = K1 T − K2 + K3 exp(−E_D/(k T)), zero at 300 K ([MATLIB] eq. 2-9, Table 2-2)."""
        t = _T(T)
        return np.asarray(9.80e-6 * t - 2.61e-3 + 3.16e-1 * np.exp(-1.32e-19 / (K_BOLTZMANN * t)))

    @staticmethod
    def thermal_expansion(T: ArrayLike) -> FloatArray:
        """Instantaneous α = d(ΔL/L)/dT of [MATLIB] eq. 2-9 [1/K]."""
        t = _T(T)
        ED = 1.32e-19
        return np.asarray(
            9.80e-6 + 3.16e-1 * ED / (K_BOLTZMANN * t**2) * np.exp(-ED / (K_BOLTZMANN * t))
        )

    @staticmethod
    def youngs_modulus(T: ArrayLike, fraction_td: float = 0.95) -> FloatArray:
        """E = 2.334e11 [1 − 2.752(1 − D)] [1 − 1.0915e-4 T] Pa ([MATPRO] eq. A-5.1)."""
        return np.asarray(2.334e11 * (1 - 2.752 * (1 - fraction_td)) * (1 - 1.0915e-4 * _T(T)))

    #: Poisson's ratio of UO2 returned by FPOIR ([MATPRO] §5.2, from Wachtman et al.).
    POISSON_RATIO = 0.316

    @staticmethod
    def fracture_strength(T: ArrayLike, fraction_td: float = 0.95) -> FloatArray:
        """σ_F = 1.7e8 [1 − 2.62(1 − D)]^½ exp(−1590/(8.314 T)) Pa for T ≤ 1000 K, the 1000 K
        value above ([MATPRO] eqs. A-11.6a, A-11.6b)."""
        t = np.minimum(_T(T), 1000.0)
        return np.asarray(
            1.7e8 * np.sqrt(1 - 2.62 * (1 - fraction_td)) * np.exp(-1590.0 / (8.314 * t))
        )


# --- silicon carbide ([SNEAD], [ORNL-SIC]) -----------------------------------------------------
class SiC:
    """High-purity CVD beta-SiC, unirradiated."""

    #: Density [kg/m³]: the default of the MOOSE implementation of [SNEAD] (average over four
    #: crystal structures at room temperature).
    DENSITY = 3216.0

    @staticmethod
    def conductivity(T: ArrayLike) -> FloatArray:
        """k = 1/(−0.0003 + 1.05e-5 T) [W/(m K)], 300-1800 K ([SNEAD], unirradiated CVD SiC)."""
        return np.asarray(1.0 / (-0.0003 + 1.05e-5 * _T(T)))

    @staticmethod
    def specific_heat(T: ArrayLike) -> FloatArray:
        """c_p = 925.65 + 0.3772 T − 7.9259e-5 T² − 3.1946e7/T² [J/(kg K)], 200-2400 K ([SNEAD])."""
        t = _T(T)
        return np.asarray(925.65 + 0.3772 * t - 7.9259e-5 * t**2 - 3.1946e7 / t**2)

    @staticmethod
    def thermal_expansion(T: ArrayLike) -> FloatArray:
        """Instantaneous α = (−0.7765 + 1.4350e-2 T − 1.2209e-5 T² + 3.8289e-9 T³)e-6 [1/K],
        293-1273 K. [ORNL-SIC] eq. (1) for CVI SiC/SiC composite plates; the handbook notes the
        CTE is essentially that of the SiC itself (oxide phases have insignificant effect)."""
        t = _T(T)
        return np.asarray((-0.7765 + 1.4350e-2 * t - 1.2209e-5 * t**2 + 3.8289e-9 * t**3) * 1e-6)


# --- beryllium oxide ([BEOH]) ------------------------------------------------------------------
class BeO:
    """Dense polycrystalline beryllium oxide."""

    #: Theoretical density of hexagonal BeO [kg/m³] ([BEOH] §2.021).
    THEORETICAL_DENSITY = 3008.0
    #: Melting point 2570 °C ([BEOH] §2.011).
    T_MELT = 2570.0 + 273.15
    #: Materion Thermalox 995 data ([BEOH] §3.011): E = 50e6 psi, ν = 0.26, flexural strength
    #: 25,000 psi (20-40 µm grain size).
    YOUNGS_MODULUS = 50e6 * 6894.757
    POISSON_RATIO = 0.26
    FLEXURAL_STRENGTH = 25_000 * 6894.757

    #: Thermal conductivity of 100 % dense polycrystalline BeO, curve A of [BEOH] Fig. 2.013,
    #: digitised by eye from the right-hand (W/(m K)) axis; reading uncertainty about ±5 %.
    K_TABLE_T = (
        298.0,
        344.0,
        391.0,
        437.0,
        507.0,
        623.0,
        740.0,
        856.0,
        1088.0,
        1321.0,
        1553.0,
        1786.0,
        2019.0,
        2158.0,
    )
    K_TABLE = (
        248.0,
        213.0,
        176.0,
        143.0,
        110.0,
        81.0,
        61.0,
        47.0,
        31.0,
        22.0,
        17.0,
        14.0,
        12.4,
        11.7,
    )

    #: Specific heat, [BEOH] Fig. 2.015, digitised by eye from the J/(kg K) axis (±3 %).
    CP_TABLE_T = (307.0, 413.0, 518.0, 729.0, 940.0, 1151.0, 1362.0, 1573.0, 1784.0, 1995.0, 2248.0)
    CP_TABLE = (
        1028.0,
        1297.0,
        1487.0,
        1724.0,
        1898.0,
        2009.0,
        2104.0,
        2167.0,
        2231.0,
        2294.0,
        2357.0,
    )

    #: Linear expansion coefficients printed on [BEOH] Fig. 2.014, converted from 1e-6/°F:
    #: 4.10 (294-700 K), 5.71 (700-1477 K), 7.50 (1477-2366 K) → ×1.8 per K. These are averages
    #: over each band; they are tabulated at the band ends as a step-like instantaneous α.
    ALPHA_BANDS = (
        (294.0, 700.0, 4.10e-6 * 1.8),
        (700.0, 1477.0, 5.71e-6 * 1.8),
        (1477.0, 2366.0, 7.50e-6 * 1.8),
    )


# --- boron carbide ([JANAF], [WZ]) -------------------------------------------------------------
class B4C:
    """Hot-pressed boron carbide, natural boron."""

    #: Molar mass of B4C [kg/mol] from standard atomic weights (4 × 10.811 + 12.011 g/mol).
    MOLAR_MASS = 0.055255
    #: Melting (crystal ↔ liquid transition) [K] ([JANAF] C-010).
    T_MELT = 2743.0
    #: Density of the hot-pressed "B4C EP" specimens of [WZ] Table 1 (2.44 g/cm³, 97 % TD).
    DENSITY = 2440.0

    #: Heat capacity C_p [J/(mol K)] of B4C(cr) as tabulated in [JANAF] C-010.
    CP_TABLE_T = (298.15, 400.0, 500.0, 600.0, 800.0, 1000.0, 1200.0, 1500.0, 2000.0, 2500.0)
    CP_MOLAR = (
        53.764,
        76.358,
        89.789,
        98.366,
        107.654,
        114.299,
        120.190,
        128.089,
        140.256,
        151.955,
    )

    #: Thermal conductivity of hot-pressed B4C (EP, 97 % TD), [WZ] Fig. 3, digitised by eye
    #: (axis 1e-2 W/(cm K) = W/(m K)); reading uncertainty about ±0.3 W/(m K). 600-1700 K only.
    K_TABLE_T = (600.0, 807.0, 901.0, 995.0, 1108.0, 1202.0, 1371.0, 1559.0, 1700.0)
    K_TABLE = (15.6, 13.8, 12.7, 11.5, 10.3, 9.5, 8.5, 7.8, 7.4)
