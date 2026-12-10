"""Air-property verification against cited reference tables.

Reference data and tolerances:

* Species c_p, h°(298.15 K) and s°(298.15 K): NIST-JANAF Thermochemical Tables, 4th ed.
  (M. W. Chase, J. Phys. Chem. Ref. Data Monograph 9, 1998). c_p tolerance **0.3%**, the fit
  accuracy of 5-term NASA-7 polynomials. The worst case is N2 at 1500 K, at about 0.25%.
* Air c_p, μ and k at 1 atm: Incropera, DeWitt, Bergman & Lavine, *Fundamentals of Heat and Mass
  Transfer*, 6th ed., Table A.4. c_p tolerance **0.5%**; μ and k tolerance **3%**. Sutherland is
  quoted at ±2% (White), and Table A.4 itself carries about 1% uncertainty.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from reactorcore.errors import WarningCode
from reactorcore.gas import (
    DRY_AIR,
    CaloricallyPerfectGas,
    GasComposition,
    ThermallyPerfectMixture,
    air,
)
from reactorcore.gas.nasa7 import R_UNIVERSAL, SPECIES

# --- NIST-JANAF species data -------------------------------------------------------------------
JANAF_CP = {  # J/(mol K)
    "N2": {300: 29.125, 500: 29.580, 1000: 32.697, 1500: 34.852, 2000: 36.006},
    "O2": {300: 29.385, 500: 31.091, 1000: 34.870, 1500: 36.544, 2000: 37.788},
    "CO2": {300: 37.221, 500: 44.627, 1000: 54.308, 1500: 58.379, 2000: 60.350},
    "Ar": {300: 20.786, 1000: 20.786, 2000: 20.786},
}
JANAF_H298 = {"N2": 0.0, "O2": 0.0, "Ar": 0.0, "CO2": -393.522e3}  # J/mol
JANAF_S298 = {"N2": 191.609, "O2": 205.147, "Ar": 154.845, "CO2": 213.795}  # J/(mol K)

# --- Incropera Table A.4, air at 1 atm ---------------------------------------------------------
INCROPERA_A4 = [  # T [K], cp [kJ/(kg K)], mu [1e-7 Pa s], k [1e-3 W/(m K)]
    (250, 1.006, 159.6, 22.3),
    (300, 1.007, 184.6, 26.3),
    (400, 1.014, 230.1, 33.8),
    (500, 1.030, 270.1, 40.7),
    (600, 1.051, 305.8, 46.9),
    (800, 1.099, 369.8, 57.3),
    (1000, 1.141, 424.4, 66.7),
]


def _species_mixture(name: str) -> ThermallyPerfectMixture:
    return ThermallyPerfectMixture(GasComposition((name,), (1.0,)))


@pytest.mark.parametrize(
    ("species", "T", "cp_ref"),
    [(s, T, v) for s, tab in JANAF_CP.items() for T, v in tab.items()],
)
def test_species_cp_matches_janaf(species: str, T: float, cp_ref: float) -> None:
    gas = _species_mixture(species)
    cp_molar = float(gas.cp(T)) * SPECIES[species].molar_mass
    assert cp_molar == pytest.approx(cp_ref, rel=3e-3)


@pytest.mark.parametrize("species", sorted(SPECIES))
def test_species_formation_enthalpy_and_entropy_at_298(species: str) -> None:
    gas = _species_mixture(species)
    M = SPECIES[species].molar_mass
    assert float(gas.h(298.15)) * M == pytest.approx(JANAF_H298[species], abs=50.0)
    assert float(gas.s(298.15, 1e5)) * M == pytest.approx(JANAF_S298[species], abs=0.02)


@pytest.mark.parametrize(("T", "cp", "mu", "k"), INCROPERA_A4)
def test_air_matches_incropera_table(T: float, cp: float, mu: float, k: float) -> None:
    gas = air()
    assert float(gas.cp(T)) == pytest.approx(cp * 1e3, rel=5e-3)
    assert float(gas.mu(T)) == pytest.approx(mu * 1e-7, rel=3e-2)
    assert float(gas.k(T)) == pytest.approx(k * 1e-3, rel=3e-2)


def test_air_values_quoted_in_theory_doc() -> None:
    """Theory doc §4.1: c_p ≈ 1.00 → 1.21 kJ/(kg K) and γ ≈ 1.40 → 1.31 from 300 to 1500 K."""
    gas = air()
    assert float(gas.cp(1500.0)) == pytest.approx(1210.0, rel=5e-3)
    assert float(gas.gamma(300.0)) == pytest.approx(1.40, abs=2e-3)
    assert float(gas.gamma(1500.0)) == pytest.approx(1.31, abs=5e-3)


def test_air_molar_mass_matches_standard_atmosphere() -> None:
    # U.S. Standard Atmosphere 1976: M0 = 28.9644 kg/kmol.
    assert DRY_AIR.molar_mass * 1e3 == pytest.approx(28.9644, abs=2e-3)
    assert pytest.approx(R_UNIVERSAL / DRY_AIR.molar_mass) == air().R


@pytest.mark.parametrize(
    ("T1", "T2"), [(200, 800), (300, 1000), (900, 1100), (1000, 2000), (250, 3400)]
)
def test_enthalpy_is_integral_of_cp(T1: float, T2: float) -> None:
    gas = air()
    integral, _ = quad(lambda T: float(gas.cp(T)), T1, T2, points=[1000.0], epsabs=0, epsrel=1e-12)
    # abs=1e-3 J/kg: the published low/high coefficient sets differ in h by ~4e-4 J/kg at
    # T_mid = 1000 K (a ~1e-9 relative discontinuity in the source data itself).
    assert float(gas.h(T2) - gas.h(T1)) == pytest.approx(integral, rel=1e-9, abs=1e-3)


def test_entropy_consistent_with_cp_and_pressure() -> None:
    gas = air()
    T, p, dT = np.array([400.0, 1500.0]), 2e5, 1e-3
    ds_dT = (gas.s(T + dT, p) - gas.s(T - dT, p)) / (2 * dT)
    np.testing.assert_allclose(ds_dT, gas.cp(T) / T, rtol=1e-6)
    ds_p = gas.s(800.0, 4e5) - gas.s(800.0, 1e5)
    assert float(ds_p) == pytest.approx(-gas.R * math.log(4.0), rel=1e-12)


def test_cp_and_h_continuous_at_polynomial_switch() -> None:
    gas = air()
    eps = 1e-9
    assert float(gas.cp(1000.0 - eps)) == pytest.approx(float(gas.cp(1000.0)), rel=1e-7)
    assert float(gas.h(1000.0 - eps)) == pytest.approx(float(gas.h(1000.0)), abs=1e-2)  # J/kg


def test_T_from_h_inverts_h() -> None:
    gas = air()
    T = np.linspace(200.0, 3500.0, 331)
    np.testing.assert_allclose(gas.T_from_h(gas.h(T)), T, rtol=0, atol=1e-5)


def test_gamma_and_speed_of_sound_consistent() -> None:
    gas = air()
    T = np.array([300.0, 1200.0])
    np.testing.assert_allclose(gas.gamma(T), gas.cp(T) / gas.cv(T))
    np.testing.assert_allclose(gas.speed_of_sound(300.0), 347.2, rtol=2e-3)


def test_vectorised_shapes_preserved() -> None:
    gas = air()
    T = np.full((3, 4), 900.0)
    for f in (gas.cp, gas.h, gas.gamma, gas.mu, gas.k, gas.Pr):
        assert f(T).shape == (3, 4)
    assert gas.s(T, 1e5).shape == (3, 4)
    assert np.ndim(gas.cp(900.0)) == 0


def test_range_warnings() -> None:
    gas = air()
    assert gas.range_warnings(300.0, 1500.0) == []
    codes = {w.code for w in gas.range_warnings(300.0, 2100.0, "ring 1")}
    assert WarningCode.AIR_ABOVE_2000K in codes
    assert WarningCode.CORRELATION_RANGE in codes  # Sutherland μ only quoted to 1900 K
    codes = {w.code for w in gas.range_warnings(150.0, 3600.0)}
    assert WarningCode.PROPERTY_RANGE in codes


def test_non_air_composition_warns_about_transport() -> None:
    gas = ThermallyPerfectMixture(GasComposition.from_mapping({"N2": 0.79, "O2": 0.21}))
    assert any(w.code is WarningCode.COMPOSITION for w in gas.range_warnings(300.0, 400.0))


def test_composition_validation() -> None:
    from reactorcore.errors import InputError

    with pytest.raises(InputError):
        GasComposition.from_mapping({"N2": 0.5, "XE": 0.5})
    with pytest.raises(InputError):
        GasComposition.from_mapping({"N2": 0.5, "O2": 0.2})
    with pytest.raises(InputError):
        GasComposition.from_mapping({"N2": 1.1, "O2": -0.1})
    c = GasComposition.from_mapping({"N2": 0.7905, "O2": 0.2100})  # sums to 1.0005 -> normalised
    assert math.fsum(c.mole_fractions) == pytest.approx(1.0, abs=1e-15)


def test_calorically_perfect_gas() -> None:
    gas = CaloricallyPerfectGas(gamma_const=1.4, R_specific=287.0)
    assert gas.cp_const == pytest.approx(1004.5)
    np.testing.assert_allclose(gas.gamma(np.array([300.0, 2000.0])), 1.4)
    assert float(gas.T_from_h(gas.h(1234.0))) == pytest.approx(1234.0)
    assert float(gas.h(600.0) - gas.h(300.0)) == pytest.approx(1004.5 * 300.0)


def test_against_coolprop_if_available() -> None:
    """Optional cross-check (``ref`` extra). Skipped if CoolProp is not installed.

    μ and k come from a fit to Lemmon & Jacobsen (2004), the correlation CoolProp implements, so
    they must agree closely over the fitted range (dilute gas, 0.1 MPa).
    """
    CP = pytest.importorskip("CoolProp.CoolProp")
    gas = air()
    for T in (250.0, 300.0, 600.0, 1000.0, 1500.0, 1900.0, 2000.0):
        assert float(gas.cp(T)) == pytest.approx(
            CP.PropsSI("Cp0mass", "T", T, "P", 1e5, "Air"), rel=5e-3
        )
        assert float(gas.mu(T)) == pytest.approx(CP.PropsSI("V", "T", T, "P", 1e5, "Air"), rel=2e-3)
        assert float(gas.k(T)) == pytest.approx(CP.PropsSI("L", "T", T, "P", 1e5, "Air"), rel=2e-3)


def test_transport_fit_extrapolates_smoothly_beyond_its_range() -> None:
    """Outside 200-2000 K the fits continue as power laws: continuous in value and slope."""
    gas = air()
    for law in (gas.mu, gas.k):
        for T_edge in (200.0, 2000.0):
            h = 1e-3
            left, mid, right = (float(law(T_edge + d)) for d in (-h, 0.0, h))
            assert left < mid < right  # both increase with T
            slope_l, slope_r = (mid - left) / h, (right - mid) / h
            assert slope_l == pytest.approx(slope_r, rel=1e-4)
    assert float(gas.mu(3000.0)) > float(gas.mu(2000.0))
