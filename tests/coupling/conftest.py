"""Fixtures for the coupling tests: the synthetic two-group library and one thermal solution."""

from __future__ import annotations

import pytest

from reactorcore.coupling.picard import CoupledSolution, CoupledSolver
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.scenario import Scenario
from reactorcore.neutronics.xslib import XSLibrary
from reactorcore.th.core_th import CoreThermalHydraulics
from reactorcore.th.solution import ThermalHydraulicSolution


@pytest.fixture(scope="session")
def reference_materials(reference_scenario: Scenario) -> MaterialSet:
    return MaterialSet.for_design(reference_scenario.design)


@pytest.fixture(scope="session")
def reference_th(
    reference_scenario: Scenario, reference_materials: MaterialSet
) -> ThermalHydraulicSolution:
    """Thermal solution of the reference scenario with the prescribed power shape."""
    scn = reference_scenario
    th = CoreThermalHydraulics(
        scn.design, scn.settings, scn.hot_channel_factors, reference_materials
    )
    assert scn.demand.P is not None
    return th.solve(scn.inlet, scn.demand.P)


@pytest.fixture(scope="session")
def solver(
    reference_scenario: Scenario, reference_materials: MaterialSet, test_library: XSLibrary
) -> CoupledSolver:
    scn = reference_scenario
    return CoupledSolver(
        scn.design, scn.settings, scn.hot_channel_factors, reference_materials, test_library
    )


@pytest.fixture(scope="session")
def coupled(solver: CoupledSolver, reference_scenario: Scenario) -> CoupledSolution:
    """The coupled reference state with the synthetic library."""
    assert reference_scenario.demand.P is not None
    return solver.solve(reference_scenario.inlet, reference_scenario.demand.P)
