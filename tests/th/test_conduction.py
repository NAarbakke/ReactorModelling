"""Unit-cell conduction (equivalent annulus) and thermoelastic stress."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp, trapezoid

from reactorcore.geometry import UnitCell
from reactorcore.th.conduction import KirchhoffTransform, ThermoelasticStress, UnitCellConduction

CELL = UnitCell(r_channel=1.5e-3, r_fuel_inner=1.5e-3, r_outer=2.36e-3)
CELL_COATED = UnitCell(r_channel=1.5e-3, r_fuel_inner=1.55e-3, r_outer=2.36e-3)


def k_const(T: np.ndarray) -> np.ndarray:
    return np.full(np.shape(T), 20.0)


def k_var(T: np.ndarray) -> np.ndarray:
    return 1.37 * np.asarray(T) ** 0.41  # UN-like shape


def test_kirchhoff_transform_round_trip() -> None:
    kt = KirchhoffTransform(k_var)
    T = np.array([400.0, 900.0, 1700.0])
    np.testing.assert_allclose(kt.T_of(kt.theta(T)), T, atol=1e-6)
    # θ(T2) − θ(T1) = ∫ k dT
    exact = 1.37 / 1.41 * (1700.0**1.41 - 400.0**1.41)
    assert float(kt.theta(1700.0) - kt.theta(400.0)) == pytest.approx(exact, rel=1e-6)


def test_constant_k_peak_matches_analytic_annulus() -> None:
    q_lin = 3000.0  # W/m per channel
    uc = UnitCellConduction(CELL, k_const)
    out = uc.solve(T_wall=np.array([900.0]), q_lin=np.array([q_lin]))
    ri, ro = CELL.r_fuel_inner, CELL.r_outer
    q3 = q_lin / CELL.fuel_area
    dT = q3 * ro**2 / (4 * 20.0) * (2 * math.log(ro / ri) - 1 + (ri / ro) ** 2)
    assert float(out.T_fuel_max[0]) == pytest.approx(900.0 + dT, rel=1e-9)
    assert float(out.q_wall[0]) == pytest.approx(q3 * (ro**2 - ri**2) / (2 * ri), rel=1e-12)
    assert float(out.q_fuel[0]) == pytest.approx(q3)


def test_constant_k_volume_average_matches_analytic() -> None:
    q_lin = 3000.0
    out = UnitCellConduction(CELL, k_const).solve(np.array([900.0]), np.array([q_lin]))
    ri, ro, q3 = CELL.r_fuel_inner, CELL.r_outer, q_lin / CELL.fuel_area
    r = np.linspace(ri, ro, 20001)
    T = 900.0 + q3 / (4 * 20.0) * (ri**2 - r**2 + 2 * ro**2 * np.log(r / ri))
    T_avg = trapezoid(T * r, r) / trapezoid(r, r)
    assert float(out.T_fuel_avg[0]) == pytest.approx(T_avg, rel=1e-6)


def test_variable_k_peak_matches_numerical_ode() -> None:
    q_lin, T_w = 4000.0, 1000.0
    out = UnitCellConduction(CELL, k_var).solve(np.array([T_w]), np.array([q_lin]))
    ri, ro, q3 = CELL.r_fuel_inner, CELL.r_outer, q_lin / CELL.fuel_area

    def rhs(r: float, T: np.ndarray) -> np.ndarray:  # k dT/dr = q''' (ro² − r²)/(2r)
        return q3 * (ro**2 - r**2) / (2 * r * k_var(T))

    sol = solve_ivp(rhs, (ri, ro), [T_w], rtol=1e-11, atol=1e-9)
    assert float(out.T_fuel_max[0]) == pytest.approx(float(sol.y[0, -1]), rel=1e-6)


def test_coating_series_resistance() -> None:
    q_lin, k_c = 3000.0, 30.0
    uc = UnitCellConduction(CELL_COATED, k_const, k_coating=lambda T: np.full(np.shape(T), k_c))
    out = uc.solve(np.array([900.0]), np.array([q_lin]))
    dT_c = q_lin * math.log(CELL_COATED.r_fuel_inner / CELL_COATED.r_channel) / (2 * math.pi * k_c)
    assert float(out.T_coating_max[0]) == pytest.approx(900.0 + dT_c, rel=1e-9)
    # the wall flux on the air side uses the channel radius
    assert float(out.q_wall[0]) == pytest.approx(q_lin / (2 * math.pi * CELL_COATED.r_channel))


def test_zero_power_is_isothermal() -> None:
    out = UnitCellConduction(CELL, k_var).solve(np.array([700.0, 800.0]), np.zeros(2))
    np.testing.assert_allclose(out.T_fuel_max, [700.0, 800.0])
    np.testing.assert_allclose(out.T_fuel_avg, [700.0, 800.0])


# --- stress ------------------------------------------------------------------------------------
E, NU, ALPHA = 2.6e11, 0.25, 8e-6


def _profile(n: int = 401) -> tuple[np.ndarray, np.ndarray]:
    a, b = CELL.r_fuel_inner, CELL.r_outer
    r = np.linspace(a, b, n)
    q3 = 5e8
    T = 1000.0 + q3 / 80.0 * (a**2 - r**2 + 2 * b**2 * np.log(r / a))
    return r, T


def test_uniform_temperature_gives_zero_stress() -> None:
    r = np.linspace(CELL.r_fuel_inner, CELL.r_outer, 101)
    s = ThermoelasticStress().stresses(r, np.full_like(r, 1200.0), E, NU, ALPHA)
    for comp in (s.sigma_r, s.sigma_theta, s.sigma_z):
        np.testing.assert_allclose(comp, 0.0, atol=1e-3)


def test_stress_satisfies_boundary_conditions_and_equilibrium() -> None:
    r, T = _profile()
    s = ThermoelasticStress().stresses(r, T, E, NU, ALPHA)
    scale = ALPHA * E * (T.max() - T.min())
    assert abs(s.sigma_r[0]) < 1e-9 * scale and abs(s.sigma_r[-1]) < 1e-6 * scale  # free surfaces
    # radial equilibrium dσr/dr + (σr − σθ)/r = 0 (interior, finite differences)
    dsr = np.gradient(s.sigma_r, r)
    resid = dsr + (s.sigma_r - s.sigma_theta) / r
    assert np.max(np.abs(resid[2:-2])) * (r[-1] - r[0]) < 1e-3 * scale
    # generalised plane strain: zero net axial force
    assert abs(trapezoid(s.sigma_z * r, r)) < 1e-6 * scale * trapezoid(r, r)


def test_hot_outside_puts_channel_wall_in_hoop_tension() -> None:
    r, T = _profile()
    s = ThermoelasticStress().stresses(r, T, E, NU, ALPHA)
    assert s.sigma_theta[0] > 0 and s.sigma_theta[-1] < 0
    assert s.peak_tensile == pytest.approx(
        max(np.max(s.sigma_theta), np.max(s.sigma_z), np.max(s.sigma_r))
    )


def test_plane_strain_option() -> None:
    r, T = _profile()
    s = ThermoelasticStress("plane_strain").stresses(r, T, E, NU, ALPHA)
    T_mean = trapezoid(T * r, r) / trapezoid(r, r)
    np.testing.assert_allclose(
        s.sigma_z, NU * (s.sigma_r + s.sigma_theta) - ALPHA * E * (T - T_mean), rtol=1e-9, atol=1.0
    )
