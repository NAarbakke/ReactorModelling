"""Mesh mapping between the neutronics R-Z mesh and the thermal-hydraulic rings (Phase 4)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import trapezoid

from reactorcore.coupling.mapping import NeutronicsPowerShape, RingTemperatureMap, overlap_areas
from reactorcore.geometry.rings import RingPartition
from reactorcore.model.scenario import Scenario
from reactorcore.neutronics.layout import CoreNeutronicsLayout


def _shape(layout: CoreNeutronicsLayout, q: np.ndarray) -> NeutronicsPowerShape:
    return NeutronicsPowerShape.from_cells(
        layout.mesh.r_edges, layout.mesh.z_edges, q, layout.fuel_cells
    )


# --- overlaps ----------------------------------------------------------------------------------
def test_overlap_areas_tile_both_partitions() -> None:
    a = np.array([0.0, 0.1, 0.25, 0.3])
    b = np.array([0.0, 0.05, 0.12, 0.2, 0.3, 0.4])
    W = overlap_areas(a, b)
    assert W.shape == (3, 5)
    assert W.sum(axis=1) == pytest.approx(np.pi * np.diff(a**2))
    # the last b cell lies outside a
    assert W.sum(axis=0) == pytest.approx(np.pi * np.r_[np.diff(b[:-1] ** 2), 0.0])


# --- power: neutronics -> rings ----------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("n_rings", [1, 4, 7])
def test_power_mapping_conserves_power_exactly(
    reference_scenario: Scenario, seed: int, n_rings: int
) -> None:
    lay = CoreNeutronicsLayout.from_design(reference_scenario.design)
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.2, 2.0, lay.mesh.shape) * lay.fuel_cells
    rings = RingPartition.equal_area(lay.R_channelled, n_rings)
    z = np.linspace(0.0, lay.L_active, 37 + seed)
    cell_area = 2.0e-5
    P = 12.0e6
    m = _shape(lay, q).map_to_rings(rings, cell_area, z, P)
    n_channels = rings.areas / cell_area
    total = float(np.sum(n_channels * trapezoid(m.q_lin_rings, z, axis=1)))
    assert total == pytest.approx(P, rel=1e-12)


def test_each_ring_gets_the_power_of_its_volume(reference_scenario: Scenario) -> None:
    """With q''' depending on r only, ring powers are the exact overlap integrals."""
    lay = CoreNeutronicsLayout.from_design(reference_scenario.design)
    rc = lay.mesh.r_centres
    q = np.where(lay.fuel_cells, 1.0 + 3.0 * (rc[None, :] > 0.1), 0.0)
    rings = RingPartition.equal_area(lay.R_channelled, 5)
    z = np.linspace(0.0, lay.L_active, 41)
    cell_area, P = 2.0e-5, 1.0
    m = _shape(lay, q).map_to_rings(rings, cell_area, z, P)
    ring_P = rings.areas / cell_area * trapezoid(m.q_lin_rings, z, axis=1)
    W = overlap_areas(rings.r_edges, lay.mesh.r_edges)
    radial = q[lay.fuel_cells.any(axis=1)][0]
    expected = W @ radial
    assert ring_P == pytest.approx(P * expected / expected.sum(), rel=1e-12)


def test_uniform_power_has_unit_peaking_and_flat_rings(reference_scenario: Scenario) -> None:
    lay = CoreNeutronicsLayout.from_design(reference_scenario.design)
    shape = _shape(lay, lay.fuel_cells.astype(float))
    assert shape.peaking_radial == pytest.approx(1.0)
    assert shape.peaking_axial == pytest.approx(1.0)
    rings = RingPartition.equal_area(lay.R_channelled, 6)
    z = np.linspace(0.0, lay.L_active, 31)
    m = shape.map_to_rings(rings, 2.0e-5, z, 1.0)
    assert m.q_lin_rings == pytest.approx(m.q_lin_rings[0, 0] * np.ones_like(m.q_lin_rings))
    assert m.q_lin_hot == pytest.approx(m.q_lin_rings[0])


def test_hot_channel_sits_at_the_power_peak(reference_scenario: Scenario) -> None:
    lay = CoreNeutronicsLayout.from_design(reference_scenario.design)
    rc = lay.mesh.r_centres
    q = np.where(lay.fuel_cells, 1.0 + 2.0 * (rc[None, :] > lay.R_channelled - 0.01), 0.0)
    shape = _shape(lay, q)
    rings = RingPartition.equal_area(lay.R_channelled, 6)
    z = np.linspace(0.0, lay.L_active, 31)
    m = shape.map_to_rings(rings, 2.0e-5, z, 1.0)
    assert m.r_hot > lay.R_channelled - 0.01
    assert np.max(m.q_lin_hot) > np.max(m.q_lin_rings)
    # the density field reproduces the cell values
    dens = shape.density(np.array([0.05, m.r_hot]), np.array([0.25]), 1.0)
    assert dens[1, 0] == pytest.approx(3.0 * dens[0, 0])


# --- temperatures: rings -> neutronics ---------------------------------------------------------
def test_uniform_ring_temperature_maps_to_every_fuel_cell(reference_scenario: Scenario) -> None:
    lay = CoreNeutronicsLayout.from_design(reference_scenario.design)
    rings = RingPartition.equal_area(lay.R_channelled, 6)
    z = np.linspace(0.0, lay.L_active, 25)
    T = np.full((6, z.size), 1111.0)
    cells = RingTemperatureMap(lay, rings).to_cells(z, T)
    assert cells[lay.fuel_cells] == pytest.approx(1111.0)


def test_temperature_mapping_is_a_volume_average(reference_scenario: Scenario) -> None:
    lay = CoreNeutronicsLayout.from_design(reference_scenario.design)
    rings = RingPartition.equal_area(lay.R_channelled, 3)
    z = np.linspace(0.0, lay.L_active, 51)
    # ring i at 1000 + 100 i, rising linearly with z by 400 K over the core
    T = 1000.0 + 100.0 * np.arange(3)[:, None] + 400.0 * z[None, :] / lay.L_active
    tmap = RingTemperatureMap(lay, rings)
    cells = tmap.to_cells(z, T)
    W = overlap_areas(rings.r_edges, lay.mesh.r_edges)
    ze = lay.mesh.z_edges
    for iz in np.nonzero(lay.fuel_cells.any(axis=1))[0][[0, 7, -1]]:
        z_mean = 0.5 * (ze[iz] + ze[iz + 1])
        for ir in np.nonzero(lay.fuel_cells[iz])[0][[0, -1]]:
            w = W[:, ir] / W[:, ir].sum()
            expected = float(w @ (1000.0 + 100.0 * np.arange(3))) + 400.0 * z_mean / lay.L_active
            assert cells[iz, ir] == pytest.approx(expected, rel=1e-12)
