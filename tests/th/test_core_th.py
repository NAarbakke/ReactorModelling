"""Whole-core thermal-hydraulics with the prescribed power shape: rings, hot channel, bypass."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from reactorcore.errors import InputError
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.requirements import HotChannelFactors
from reactorcore.model.scenario import Scenario
from reactorcore.th.core_th import CoreThermalHydraulics, ThermalHydraulicSolution


def _solve(
    scn: Scenario, P: float | None = None, **design_changes: Any
) -> ThermalHydraulicSolution:
    design = dataclasses.replace(scn.design, **design_changes) if design_changes else scn.design
    th = CoreThermalHydraulics(
        design, scn.settings, scn.hot_channel_factors, MaterialSet.for_design(design)
    )
    power = scn.demand.P if P is None else P
    assert power is not None
    return th.solve(scn.inlet, power)


@pytest.fixture(scope="module")
def reference(reference_scenario: Scenario) -> ThermalHydraulicSolution:
    return _solve(reference_scenario)


def test_energy_closure(reference: ThermalHydraulicSolution, reference_scenario: Scenario) -> None:
    P = reference_scenario.demand.P
    assert P is not None
    assert reference.flow_split.converged
    assert abs(reference.energy_absorbed - P) / P < 1e-8


def test_flow_split_equalises_exit_plenum_pressure(reference: ThermalHydraulicSolution) -> None:
    p = reference.flow_split.p_plenum_rings
    assert np.ptp(p) / reference.inlet_p0 < 1e-8


def test_hotter_ring_gets_less_flow(reference: ThermalHydraulicSolution) -> None:
    G = reference.flow_split.G_rings
    assert np.all(np.diff(G) > 0)  # power falls outwards, so flow rises outwards


def test_ring_flows_add_up_to_channel_flow(
    reference: ThermalHydraulicSolution, reference_scenario: Scenario
) -> None:
    scn = reference_scenario
    mdot_channels = scn.inlet.mdot * (1 - scn.design.bypass.mdot_fraction)
    assert float(np.sum(reference.flow_split.mdot_rings)) == pytest.approx(mdot_channels, rel=1e-12)


def test_zero_power_is_isothermal_with_identical_ring_flows(reference_scenario: Scenario) -> None:
    sol = _solve(reference_scenario, P=0.0)
    T0_in = reference_scenario.inlet.T0
    np.testing.assert_allclose(sol.exit.T0_rings, T0_in, rtol=1e-12)
    assert pytest.approx(T0_in, rel=1e-12) == sol.exit.mixed.T0
    G = sol.flow_split.G_rings
    np.testing.assert_allclose(G, G[0], rtol=1e-8)
    assert sol.exit.dp0_over_p0 > 0  # friction still costs total pressure


def test_hot_channel_is_hotter_than_every_ring(reference: ThermalHydraulicSolution) -> None:
    T_fuel = reference.profiles.T_fuel_max
    assert np.nanmax(T_fuel[-1]) >= np.nanmax(T_fuel[:-1])
    assert reference.profiles.labels[-1] == "hot"


def test_hot_channel_factors_make_it_hotter(reference_scenario: Scenario) -> None:
    scn = reference_scenario
    base = _solve(scn)
    hot = dataclasses.replace(
        scn, hot_channel_factors=HotChannelFactors(power=1.2, flow=1.1, k_fuel=1.1)
    )
    worse = _solve(hot)
    assert np.nanmax(worse.profiles.T_fuel_max[-1]) > np.nanmax(base.profiles.T_fuel_max[-1]) + 10.0
    # The factors act on the hot channel only. The rings move only by integration accuracy: the
    # hot channel shares the integration grid.
    np.testing.assert_allclose(
        worse.profiles.T_fuel_max[:-1], base.profiles.T_fuel_max[:-1], rtol=1e-6
    )


def test_fuel_temperatures_only_on_the_active_length(reference: ThermalHydraulicSolution) -> None:
    prof = reference.profiles
    assert np.all(np.isnan(prof.T_fuel_max[:, ~prof.active]))
    assert np.all(np.isfinite(prof.T_fuel_max[:, prof.active]))
    assert prof.z[prof.active][0] == 0.0
    assert prof.z[prof.active][-1] == pytest.approx(0.5)


def test_mixed_out_exit_includes_the_bypass(
    reference: ThermalHydraulicSolution, reference_scenario: Scenario
) -> None:
    assert reference.exit.mixed.mdot == pytest.approx(reference_scenario.inlet.mdot, rel=1e-12)
    assert reference.bypass.T0_out > reference_scenario.inlet.T0


def test_orifice_count_must_match_ring_count(reference_scenario: Scenario) -> None:
    with pytest.raises(InputError, match="orifice_K"):
        _solve(reference_scenario, orifice_K=(1.0, 2.0))


def test_orificing_the_centre_moves_flow_outwards(reference_scenario: Scenario) -> None:
    n = reference_scenario.settings.n_rings
    base = _solve(reference_scenario)
    K = tuple([5.0] + [0.0] * (n - 1))
    orificed = _solve(reference_scenario, orifice_K=K)
    assert orificed.flow_split.G_rings[0] < base.flow_split.G_rings[0]
    assert orificed.flow_split.G_rings[-1] > base.flow_split.G_rings[-1]


def test_thermal_time_constant_is_positive_and_plausible(
    reference: ThermalHydraulicSolution,
) -> None:
    assert 0.1 < reference.tau_thermal < 100.0  # seconds, for a compact ceramic core


def test_peak_stress_is_reported_for_the_hot_channel(reference: ThermalHydraulicSolution) -> None:
    s = reference.structure
    assert s.peak_stress > 0
    assert s.stress_fraction == pytest.approx(s.peak_stress / s.fracture_strength)


def test_core_result_independent_of_ode_tolerance(reference_scenario: Scenario) -> None:
    tight = dataclasses.replace(reference_scenario.settings, ode_rtol=1e-10, ode_atol=1e-12)
    base = _solve(reference_scenario)
    fine = _solve(dataclasses.replace(reference_scenario, settings=tight))
    np.testing.assert_allclose(fine.flow_split.G_rings, base.flow_split.G_rings, rtol=1e-6)
    np.testing.assert_allclose(fine.exit.p0_rings, base.exit.p0_rings, rtol=1e-6)
    assert np.nanmax(fine.profiles.T_fuel_max) == pytest.approx(
        np.nanmax(base.profiles.T_fuel_max), rel=1e-6
    )
