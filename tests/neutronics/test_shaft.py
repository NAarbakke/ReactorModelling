"""The central shaft: geometry, layout and the models that use them."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from reactorcore.errors import InputError
from reactorcore.geometry.core_geometry import CoreGeometry
from reactorcore.geometry.rings import RingPartition
from reactorcore.model import CoreDesign, Rods, Scenario, Shaft
from reactorcore.modes import CoreModel
from reactorcore.neutronics.layout import CoreNeutronicsLayout
from reactorcore.neutronics.model import CoreNeutronics
from reactorcore.neutronics.xslib import XSLibrary
from reactorcore.th.power_shape import PrescribedPowerShape


def with_shaft(design: CoreDesign, diameter: float, material: str = "sic") -> CoreDesign:
    return dataclasses.replace(design, shaft=Shaft(diameter, material))


def test_shaft_removes_its_area_from_the_channels(reference_scenario: Scenario) -> None:
    d = reference_scenario.design
    plain, geo = CoreGeometry.from_design(d), CoreGeometry.from_design(with_shaft(d, 0.1))
    assert geo.R_channelled == plain.R_channelled
    assert plain.channelled_area - geo.channelled_area == pytest.approx(math.pi * 0.05**2)
    rings = RingPartition.equal_area(geo.R_channelled, 6, geo.R_shaft)
    assert rings.r_edges[0] == pytest.approx(0.05)
    assert rings.areas == pytest.approx(np.full(6, geo.channelled_area / 6))


def test_layout_fuel_volume_matches_the_geometry(reference_scenario: Scenario) -> None:
    d = with_shaft(reference_scenario.design, 0.1)
    lay = CoreNeutronicsLayout.from_design(d)
    frac = lay.fractions(90.0)
    assert np.sum(frac["un"] * lay.mesh.volumes) == pytest.approx(
        CoreGeometry.from_design(d).fuel_volume
    )
    inside = lay.mesh.r_centres < 0.05
    assert np.all(frac["sic"][:, inside] == 1.0)
    assert not np.any(lay.fuel_cells[:, inside])


def test_vanishing_shaft_changes_nothing(
    reference_scenario: Scenario, reference_neutronics: CoreNeutronics, test_library: XSLibrary
) -> None:
    thin = CoreNeutronics(with_shaft(reference_scenario.design, 1e-3), test_library)
    T = {"un": 900.0}
    assert thin.solve(90.0, T).k == pytest.approx(reference_neutronics.solve(90.0, T).k, abs=5e-5)


def test_wider_shaft_lowers_k(reference_scenario: Scenario, test_library: XSLibrary) -> None:
    k = [
        CoreNeutronics(with_shaft(reference_scenario.design, D), test_library)
        .solve(90.0, {"un": 900.0})
        .k
        for D in (0.02, 0.06, 0.12)
    ]
    assert k[0] > k[1] > k[2]


def test_prescribed_shape_conserves_power_around_a_shaft() -> None:
    shape = PrescribedPowerShape(0.245, 0.5, 0.1, 0.1, R_shaft=0.05)
    rings = RingPartition.equal_area(0.245, 6, 0.05)
    z = np.linspace(0, 0.5, 61)
    m = shape.map_to_rings(rings, 1e-5, z, 1e6)
    total = np.sum(rings.areas / 1e-5 * np.trapezoid(m.q_lin_rings, z, axis=1))
    assert total == pytest.approx(1e6)
    assert m.r_hot == 0.05
    assert 1.0 < shape.peaking_radial < PrescribedPowerShape(0.245, 0.5, 0.1, 0.1).peaking_radial


def test_coupled_core_with_a_shaft(reference_scenario: Scenario, test_library: XSLibrary) -> None:
    scn = dataclasses.replace(
        reference_scenario, design=with_shaft(reference_scenario.design, 0.04)
    )
    result = CoreModel(scn, library=test_library).evaluate()
    assert result.converged
    assert result.th is not None and result.coupled is not None
    assert pytest.approx(877.0, abs=2.0) == result.th.exit.mixed.T0  # same power, same flow
    assert np.all(np.isfinite(result.coupled.temperatures.structure))
    assert any(w.location == "shaft" for w in result.warnings)


def test_shaft_input_checks(reference_scenario: Scenario) -> None:
    d = reference_scenario.design
    with pytest.raises(InputError, match="leaves no room"):
        with_shaft(d, 0.49)
    rods = Rods(6, 0.05, 0.01, 0.0, "b4c")
    with pytest.raises(InputError, match="run into the shaft"):
        dataclasses.replace(d, rods=rods, shaft=Shaft(0.09, "sic"))


def test_rods_next_to_the_shaft_keep_their_absorber(reference_scenario: Scenario) -> None:
    rods = Rods(6, 0.05, 0.015, 0.5, "b4c")
    d = dataclasses.replace(reference_scenario.design, drums=None, rods=rods)
    lay = CoreNeutronicsLayout.from_design(with_shaft(d, 0.06))
    active = lay.mesh.z_centres > 0.0
    volume = np.sum((lay.fractions(0.0)["b4c"] * lay.mesh.volumes)[active])
    height = 0.5 + d.axial_reflector.thickness_outlet
    assert volume == pytest.approx(6 * math.pi * 0.015**2 * height)
