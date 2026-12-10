"""Region-wise group constants: region scheme, library fallback, layout labels, merging."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from reactorcore.model import Rods
from reactorcore.model.scenario import Scenario
from reactorcore.neutronics.layout import CoreNeutronicsLayout
from reactorcore.neutronics.model import CoreNeutronics
from reactorcore.neutronics.regions import XSRegions
from reactorcore.neutronics.xslib import MaterialXSTable, XSLibrary, merge_region_tables

from .conftest import build_test_library


# --- the region scheme -------------------------------------------------------------------------
def test_fuel_rings_split_off_the_edge() -> None:
    rings = XSRegions.for_radius(0.245).fuel_rings
    assert [name for name, _, _ in rings] == ["fuel_0", "fuel_1", "fuel_2"]
    assert rings[0][1] == 0.0 and rings[-1][2] == pytest.approx(0.245)
    assert rings[1][1] == pytest.approx(0.245 - 0.05)
    assert rings[2][1] == pytest.approx(0.245 - 0.015)


def test_rings_that_do_not_fit_are_dropped() -> None:
    rings = XSRegions.for_radius(0.03).fuel_rings
    assert [(r0, r1) for _, r0, r1 in rings] == [
        (0.0, pytest.approx(0.015)),
        (
            pytest.approx(0.015),
            pytest.approx(0.03),
        ),
    ]


def test_keys_round_trip() -> None:
    key = XSRegions.key("beo", "drums")
    assert key == "beo@drums"
    assert XSRegions.split(key) == ("beo", "drums")
    assert XSRegions.split("beo") == ("beo", None)


# --- library lookup ----------------------------------------------------------------------------
def _with_table(lib: XSLibrary, key: str, base: str, scale: float) -> XSLibrary:
    t = lib.table(base)
    data = {
        n: np.asarray(a) * (scale if n in ("nu_sigma_f", "kappa_sigma_f") else 1.0)
        for n, a in t.data.items()
    }
    new = MaterialXSTable(key, t.temperatures, t.enrichments, data, t.density_ref, "test")
    return dataclasses.replace(lib, tables={**lib.tables, key: new})


def test_region_table_preferred_with_fallback_to_the_material() -> None:
    lib = _with_table(build_test_library(), "un@fuel_2", "un", 1.1)
    assert lib.table_for("un", "fuel_2").material == "un@fuel_2"
    assert lib.table_for("un", "fuel_0").material == "un"
    assert lib.table_for("un", None).material == "un"
    with pytest.raises(Exception, match="xx"):
        lib.table_for("xx", "fuel_0")


# --- layout labels -----------------------------------------------------------------------------
def test_layout_labels_every_cell_with_a_region(reference_scenario: Scenario) -> None:
    lay = CoreNeutronicsLayout.from_design(reference_scenario.design)
    rc, zc = lay.mesh.r_centres, lay.mesh.z_centres
    mid = int(np.argmin(abs(zc - 0.25)))
    edge = int(np.argmin(abs(rc - (lay.R_channelled - 0.005))))
    assert lay.region_of(mid, 0, "un") == "fuel_0"
    assert lay.region_of(mid, edge, "un") == "fuel_2"
    assert lay.region_of(mid, edge, "sic") == "fuel_2"  # the coating follows its fuel ring
    top = int(np.argmin(abs(zc - 0.54)))
    assert lay.region_of(top, 0, "beo") == "axial"
    d = reference_scenario.design
    assert d.drums is not None
    drum = int(np.argmin(abs(rc - d.drum_center_radius)))
    assert lay.region_of(mid, drum, "b4c") == "drums"
    # the mesh has an edge on every ring boundary
    for _, _, r1 in lay.regions.fuel_rings:
        assert np.any(np.isclose(lay.mesh.r_edges, r1))


def test_rod_absorber_gets_its_own_region(reference_scenario: Scenario) -> None:
    rods = Rods(count=6, ring_radius=0.12, radius=0.01, insertion_depth=0.25, material="b4c")
    lay = CoreNeutronicsLayout.from_design(
        dataclasses.replace(reference_scenario.design, rods=rods)
    )
    iz = int(np.argmin(abs(lay.mesh.z_centres - 0.45)))
    ir = int(np.argmin(abs(lay.mesh.r_centres - 0.12)))
    assert lay.region_of(iz, ir, "b4c") == "rods"
    assert lay.region_of(iz, ir, "un") == "fuel_0"


# --- the solver uses region tables -------------------------------------------------------------
def test_edge_ring_constants_change_k_and_raise_edge_power(reference_scenario: Scenario) -> None:
    base = build_test_library()
    hot_edge = _with_table(base, "un@fuel_2", "un", 1.3)
    d = reference_scenario.design
    s0 = CoreNeutronics(d, base).solve(90.0, {"un": 900.0})
    s1 = CoreNeutronics(d, hot_edge).solve(90.0, {"un": 900.0})
    assert s1.k > s0.k
    lay = s0.layout
    iz = int(np.argmin(abs(lay.mesh.z_centres - 0.25)))
    ir = int(np.argmin(abs(lay.mesh.r_centres - (lay.R_channelled - 0.005))))
    ratio0 = s0.fission_power_shape[iz, ir] / s0.fission_power_shape[iz, 0]
    ratio1 = s1.fission_power_shape[iz, ir] / s1.fission_power_shape[iz, 0]
    assert ratio1 > 1.2 * ratio0


def test_library_without_region_tables_gives_the_same_answer(
    reference_scenario: Scenario,
) -> None:
    """A region table identical to the material's changes nothing (the split is exact)."""
    base = build_test_library()
    same = _with_table(base, "beo@drums", "beo", 1.0)
    d = reference_scenario.design
    k0 = CoreNeutronics(d, base).solve(90.0, {"un": 900.0}).k
    k1 = CoreNeutronics(d, same).solve(90.0, {"un": 900.0}).k
    assert k1 == pytest.approx(k0, rel=1e-10)


# --- merging region tables into a material table -----------------------------------------------
def test_merge_is_flux_weighted() -> None:
    lib = build_test_library()
    a = lib.table("beo")
    data_b = {n: np.asarray(v) * 3.0 for n, v in a.data.items()}
    b = MaterialXSTable("beo@outer", a.temperatures, None, data_b, a.density_ref, "t")
    shape = a.data["sigma_t"].shape  # (nE, nT, G)
    phi_a = np.ones(shape)
    phi_b = 3.0 * np.ones(shape)
    merged = merge_region_tables("beo", [a, b], [phi_a, phi_b])
    # Σ = (1·Σa + 3·3Σa)/4 = 2.5 Σa
    assert merged.material == "beo"
    assert merged.data["sigma_t"] == pytest.approx(2.5 * a.data["sigma_t"])
    assert merged.data["sigma_s"] == pytest.approx(2.5 * a.data["sigma_s"])


def test_merge_weights_chi_by_fission_production() -> None:
    lib = build_test_library()
    a = lib.table("un")
    data_b = dict(a.data)
    data_b["chi"] = np.zeros_like(a.data["chi"])
    data_b["chi"][..., 1] = 1.0
    b = MaterialXSTable("un@fuel_2", a.temperatures, a.enrichments, data_b, a.density_ref, "t")
    shape = a.data["sigma_t"].shape
    merged = merge_region_tables("un", [a, b], [np.ones(shape), np.ones(shape)])
    assert merged.enrichments is not None
    assert merged.data["chi"][..., 0] == pytest.approx(0.5 * np.ones(shape[:2]))
    assert np.sum(merged.data["chi"], axis=-1) == pytest.approx(np.ones(shape[:2]))
