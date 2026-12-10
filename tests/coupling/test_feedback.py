"""Temperature and density feedback fields on the neutronics mesh (Phase 4)."""

from __future__ import annotations

import numpy as np
import pytest

from reactorcore.coupling.feedback import DensityFeedback, TemperatureFeedback, TemperatureField
from reactorcore.materials.card import Property
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.scenario import Scenario
from reactorcore.neutronics.layout import CoreNeutronicsLayout
from reactorcore.th.core_th import CoreThermalHydraulics
from reactorcore.th.solution import ThermalHydraulicSolution


@pytest.fixture(scope="module")
def layout(reference_scenario: Scenario) -> CoreNeutronicsLayout:
    return CoreNeutronicsLayout.from_design(reference_scenario.design, reference_scenario.settings)


@pytest.fixture(scope="module")
def field(
    reference_scenario: Scenario,
    reference_materials: MaterialSet,
    reference_th: ThermalHydraulicSolution,
    layout: CoreNeutronicsLayout,
) -> TemperatureField:
    scn = reference_scenario
    rings = CoreThermalHydraulics(
        scn.design, scn.settings, scn.hot_channel_factors, reference_materials
    ).layout.rings
    return TemperatureFeedback(layout, rings).from_th(reference_th)


def _cells(layout: CoreNeutronicsLayout) -> dict[str, np.ndarray]:
    rc = layout.mesh.r_centres[None, :]
    zc = layout.mesh.z_centres[:, None]
    inside = (zc > 0) & (zc < layout.L_active)
    return {
        "inlet": np.broadcast_to((zc < 0) & (rc < layout.R_core), layout.mesh.shape),
        "outlet": np.broadcast_to((zc > layout.L_active) & (rc < layout.R_core), layout.mesh.shape),
        "border": np.broadcast_to(
            inside & (rc > layout.R_channelled) & (rc < layout.R_core), layout.mesh.shape
        ),
        "radial": np.broadcast_to(rc > layout.R_core, layout.mesh.shape),
    }


def test_isothermal_field_gives_every_material_one_temperature(
    layout: CoreNeutronicsLayout,
) -> None:
    temps = TemperatureField.isothermal(layout, 750.0).for_materials(layout)
    assert set(temps) == set(layout.materials)
    for T in temps.values():
        assert T.shape == layout.mesh.shape
        assert np.all(T == 750.0)


def test_fuel_cells_take_the_volume_averaged_fuel_temperature(
    field: TemperatureField, layout: CoreNeutronicsLayout, reference_th: ThermalHydraulicSolution
) -> None:
    prof = reference_th.profiles
    T_avg = prof.T_fuel_avg[:-1][:, prof.active]  # rings only, not the hot channel
    fuel = layout.fuel_cells
    assert np.all(np.isfinite(field.fuel))
    assert field.fuel[fuel].min() >= T_avg.min() - 1e-9
    assert field.fuel[fuel].max() <= T_avg.max() + 1e-9
    # volume-weighted mean of the cells equals the ring-and-length average of the profiles
    vol = layout.mesh.volumes
    cell_mean = np.sum(field.fuel[fuel] * vol[fuel]) / np.sum(vol[fuel])
    assert cell_mean == pytest.approx(float(np.mean(T_avg)), rel=2e-3)
    # the fuel is hotter than the channel wall beside it
    assert np.all(field.fuel[fuel] > field.structure[fuel])


def test_non_fuel_temperatures_follow_the_coolant(
    field: TemperatureField, layout: CoreNeutronicsLayout, reference_th: ThermalHydraulicSolution
) -> None:
    cells = _cells(layout)
    exit_ = reference_th.exit
    T_out = float(np.average(exit_.T0_rings, weights=exit_.mdot_rings))
    assert np.all(field.structure[cells["inlet"]] == pytest.approx(reference_th.inlet_T0))
    assert np.all(field.structure[cells["outlet"]] == pytest.approx(T_out))
    assert np.all(field.structure[cells["radial"]] == reference_th.bypass.T_surface_max)
    border = field.structure[cells["border"]]
    assert border.min() > reference_th.inlet_T0
    assert border.max() < np.nanmax(reference_th.profiles.T_wall)
    # off the fuel, the fuel field is the structure field (a fuel table there has no fraction)
    off = ~layout.fuel_cells
    assert np.array_equal(field.fuel[off], field.structure[off])


def test_material_temperatures_split_fuel_from_structure(
    field: TemperatureField, layout: CoreNeutronicsLayout
) -> None:
    temps = field.for_materials(layout)
    assert temps[layout.fuel_material] is field.fuel
    for m in set(layout.materials) - {layout.fuel_material}:
        assert temps[m] is field.structure


def test_shifted_field_moves_every_temperature(field: TemperatureField) -> None:
    hotter = field.shifted(25.0)
    assert np.allclose(hotter.fuel - field.fuel, 25.0)
    assert np.allclose(hotter.structure - field.structure, 25.0)
    fuel_only = field.shifted(25.0, fuel_only=True)
    assert np.allclose(fuel_only.fuel - field.fuel, 25.0)
    assert np.array_equal(fuel_only.structure, field.structure)
    assert hotter.max_change(field) == pytest.approx(25.0)


def test_constant_density_cards_give_unit_density_factors(
    field: TemperatureField, layout: CoreNeutronicsLayout, reference_materials: MaterialSet
) -> None:
    factors = DensityFeedback(reference_materials).factors(field, layout)
    assert set(factors) == set(layout.materials)
    for f in factors.values():
        assert np.allclose(f, 1.0)


def test_density_factor_is_the_card_density_ratio(
    field: TemperatureField, layout: CoreNeutronicsLayout, reference_materials: MaterialSet
) -> None:
    """A card with ρ(T) falling 1 % per 100 K gives factors ρ(T)/ρ(T_ref) cell by cell."""
    beo = reference_materials.radial_reflector
    T = np.array([200.0, 3000.0])
    rho = 3000.0 * (1.0 - 1e-4 * (T - 293.15))
    prop = Property("density", "kg/m^3", "test", True, tuple(T), tuple(rho))
    hot_beo = beo.with_properties({**beo.properties, "density": prop})
    mats = MaterialSet(
        fuel=reference_materials.fuel,
        structure=reference_materials.structure,
        radial_reflector=hot_beo,
        axial_reflector=hot_beo,
        coating=reference_materials.coating,
        drum_absorber=reference_materials.drum_absorber,
    )
    f = DensityFeedback(mats).factors(field, layout)["beo"]
    assert np.allclose(f, 1.0 - 1e-4 * (field.structure - 293.15), rtol=1e-9)
