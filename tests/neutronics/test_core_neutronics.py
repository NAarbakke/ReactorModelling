"""Phase 3a: layout, mixing, power, drums, rods and the critical search on a design."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from reactorcore.geometry import CoreGeometry
from reactorcore.io import XSLibraryWriter
from reactorcore.model import Rods, SolverSettings
from reactorcore.model.scenario import Scenario
from reactorcore.neutronics.critical import CriticalSearch
from reactorcore.neutronics.layout import CoreNeutronicsLayout, drum_weight
from reactorcore.neutronics.model import CoreNeutronics
from reactorcore.neutronics.xs import GroupXS
from reactorcore.neutronics.xslib import XSLibrary

T_REF = 900.0


# --- mixing ------------------------------------------------------------------------------------
def test_mixing_averages_sigma_tr_not_D() -> None:
    a = GroupXS.from_absorption([1.0], [[10.0]], [0.01])  # Σ_tr = 33.3
    b = GroupXS.from_absorption([0.0], [[0.0]], [0.10])  # Σ_tr = 3.33
    mixed = GroupXS.mix([(a, 0.5), (b, 0.5)])
    assert mixed.sigma_tr[0] == pytest.approx(0.5 * (100 / 3 + 10 / 3))
    assert mixed.D[0] == pytest.approx(1 / (3 * mixed.sigma_tr[0]))
    assert mixed.D[0] != pytest.approx(0.055)  # not the average of D
    assert mixed.sigma_a[0] == pytest.approx(0.5)


def test_chi_mixes_by_fission_production() -> None:
    f1 = GroupXS.from_absorption([1.0, 1.0], np.zeros((2, 2)), [0.01, 0.01], [1.0, 0.0], [1.0, 0.0])
    f2 = GroupXS.from_absorption([1.0, 1.0], np.zeros((2, 2)), [0.01, 0.01], [3.0, 0.0], [0.0, 1.0])
    mixed = GroupXS.mix([(f1, 0.5), (f2, 0.5)])
    assert mixed.chi == pytest.approx([0.25, 0.75])


# --- layout ------------------------------------------------------------------------------------
def test_layout_volumes_and_drum_absorber_conserved(reference_scenario: Scenario) -> None:
    d = reference_scenario.design
    lay = CoreNeutronicsLayout.from_design(d)
    vol = lay.mesh.volumes
    geo = CoreGeometry(
        d.shape, d.channels, d.L_active, d.fuel.coating_thickness, d.channels.border_width
    )
    for theta in (0.0, 37.0, 90.0, 180.0):
        f = lay.fractions(theta)
        # fuel volume equals the lattice's fuel volume (the smooth channel count)
        assert np.sum(f["un"] * vol) == pytest.approx(geo.fuel_volume, rel=1e-12)
        # all drum absorber is present at every angle
        assert d.drums is not None
        H = lay.mesh.z_edges[-1] - lay.mesh.z_edges[0]
        assert np.sum(f["b4c"] * vol) == pytest.approx(
            d.drums.n * d.drums.absorber_area * H, rel=1e-12
        )
        total = sum(f.values())
        assert np.all(total <= 1 + 1e-12)
    assert drum_weight(0.0) == 0.0 and drum_weight(180.0) == pytest.approx(1.0)


def test_layout_mesh_follows_settings(reference_scenario: Scenario) -> None:
    coarse = CoreNeutronicsLayout.from_design(
        reference_scenario.design, SolverSettings(nr_neutronics=10, nz_neutronics=10)
    )
    fine = CoreNeutronicsLayout.from_design(
        reference_scenario.design, SolverSettings(nr_neutronics=40, nz_neutronics=40)
    )
    assert fine.mesh.nr > 3 * coarse.mesh.nr and fine.mesh.nz > 3 * coarse.mesh.nz
    for lay in (coarse, fine):
        assert np.any(np.isclose(lay.mesh.r_edges, lay.R_core)) and np.any(
            np.isclose(lay.mesh.z_edges, lay.L_active)
        )


# --- solve and power ---------------------------------------------------------------------------
def test_power_integrates_to_P_and_is_symmetric(reference_neutronics: CoreNeutronics) -> None:
    sol = reference_neutronics.solve(90.0, reference_neutronics.reference_temperatures(T_REF))
    assert sol.eigen.converged
    q = sol.power_density(1.2e7)
    vol = reference_neutronics.layout.mesh.volumes
    assert np.sum(q * vol) == pytest.approx(1.2e7, rel=1e-12)
    assert np.all(sol.flux >= 0) and np.all(q >= 0)
    # power only where there is fuel
    assert np.all(q[~reference_neutronics.layout.fuel_cells] == 0.0)
    # equal axial reflectors: symmetric about the core mid-plane
    fuel_rows = np.any(reference_neutronics.layout.fuel_cells, axis=1)
    qa = q[fuel_rows]
    assert np.allclose(qa, qa[::-1], rtol=1e-4, atol=1e-6 * np.max(qa))
    assert 1.0 < sol.peaking_factor < 3.0


def test_doppler_lowers_k(reference_neutronics: CoreNeutronics) -> None:
    m = reference_neutronics
    k_cold = m.solve(90.0, {**m.reference_temperatures(T_REF), "un": 600.0}).k
    k_hot = m.solve(90.0, {**m.reference_temperatures(T_REF), "un": 1400.0}).k
    assert k_hot < k_cold


def test_per_cell_fuel_temperature_field(reference_neutronics: CoreNeutronics) -> None:
    """A uniform field gives the same k as the scalar temperature."""
    m = reference_neutronics
    field = np.full(m.layout.mesh.shape, 1100.0)
    k_field = m.solve(90.0, {**m.reference_temperatures(T_REF), "un": field}).k
    k_scalar = m.solve(90.0, {**m.reference_temperatures(T_REF), "un": 1100.0}).k
    assert k_field == pytest.approx(k_scalar, abs=1e-9)


def test_warm_start_matches_cold_start(reference_neutronics: CoreNeutronics) -> None:
    m = reference_neutronics
    T = m.reference_temperatures(T_REF)
    cold = m.solve(60.0, T, tol_k=1e-9, tol_source=1e-8)
    warm = m.solve(60.0, T, warm_start=m.solve(120.0, T), tol_k=1e-9, tol_source=1e-8)
    assert warm.k == pytest.approx(cold.k, abs=1e-8)
    assert warm.eigen.iterations < cold.eigen.iterations


def test_mesh_convergence_on_design(reference_scenario: Scenario, test_library: XSLibrary) -> None:
    """k converges as the mesh is refined (about second order); Richardson estimate reported."""
    ks = []
    for n in (10, 20, 40):
        model = CoreNeutronics(
            reference_scenario.design,
            test_library,
            SolverSettings(nr_neutronics=n, nz_neutronics=n),
        )
        ks.append(
            model.solve(90.0, model.reference_temperatures(T_REF), tol_k=1e-10, tol_source=1e-9).k
        )
    d1, d2 = abs(ks[1] - ks[0]), abs(ks[2] - ks[1])
    assert d2 < d1 / 2.5
    # default mesh (40) is ~32 pcm from the Richardson extrapolation with this test data (6 cm
    # drums; 16 pcm with the earlier 4 cm drums): small against the diffusion model error
    assert abs(ks[2] - (4 * ks[2] - ks[1]) / 3) < 5e-4


# --- drums and the critical search -------------------------------------------------------------
def test_drum_worth_monotonic(reference_neutronics: CoreNeutronics) -> None:
    m = reference_neutronics
    T = m.reference_temperatures(T_REF)
    ks = []
    prev = None
    for theta in np.linspace(0.0, 180.0, 7):
        prev = m.solve(float(theta), T, warm_start=prev, tol_k=1e-9)
        ks.append(prev.k)
    assert np.all(np.diff(ks) > 0)
    worth_pcm = 1e5 * ((ks[-1] - 1) / ks[-1] - (ks[0] - 1) / ks[0])
    assert worth_pcm > 500  # a visible worth with this test data


def test_critical_search_hits_k_one(reference_neutronics: CoreNeutronics) -> None:
    res = CriticalSearch(reference_neutronics).solve(
        reference_neutronics.reference_temperatures(T_REF)
    )
    assert res.is_critical and res.theta_deg is not None
    assert res.solution.k == pytest.approx(1.0, abs=2e-6)
    assert 60.0 < res.theta_deg < 120.0  # calibrated to k = 1 at 90°
    assert res.theta_deg == pytest.approx(90.0, abs=0.05)
    assert res.excess_reactivity > 0 and res.shutdown_margin > 0
    assert res.drum_worth == pytest.approx(res.excess_reactivity + res.shutdown_margin, rel=1e-12)
    assert res.evaluations < 15


@pytest.mark.parametrize(
    ("scale", "outcome"), [(0.8, "insufficient_reactivity"), (1.25, "cannot_shut_down")]
)
def test_critical_search_reports_impossible_cases(
    reference_scenario: Scenario, test_library: XSLibrary, scale: float, outcome: str
) -> None:
    lib = dataclasses.replace(
        test_library,
        tables={
            **test_library.tables,
            "un": dataclasses.replace(
                test_library.tables["un"],
                data={
                    **test_library.tables["un"].data,
                    "nu_sigma_f": test_library.tables["un"].data["nu_sigma_f"] * scale,
                },
            ),
        },
    )
    model = CoreNeutronics(reference_scenario.design, lib)
    res = CriticalSearch(model).solve(model.reference_temperatures(T_REF))
    assert res.outcome == outcome and res.theta_deg is None
    assert "not enough" in res.reason


# --- rods ------------------------------------------------------------------------------------
def test_rod_insertion_lowers_k(reference_scenario: Scenario, test_library: XSLibrary) -> None:
    ks = []
    for depth in (0.0, 0.25, 0.5):
        rods = Rods(count=1, ring_radius=0.0, radius=0.02, insertion_depth=depth, material="b4c")
        design = dataclasses.replace(reference_scenario.design, rods=rods)
        model = CoreNeutronics(design, test_library)
        ks.append(model.solve(90.0, model.reference_temperatures(T_REF)).k)
    assert ks[0] > ks[1] > ks[2]


def test_rod_volume_conserved_when_smeared(reference_scenario: Scenario) -> None:
    rods = Rods(count=1, ring_radius=0.0, radius=0.02, insertion_depth=0.5, material="b4c")
    lay = CoreNeutronicsLayout.from_design(
        dataclasses.replace(reference_scenario.design, rods=rods)
    )
    f = lay.fractions(90.0)
    vol = lay.mesh.volumes
    in_core = lay.mesh.r_centres < lay.R_core  # excludes the drum absorber
    top = lay.mesh.z_edges[-1]
    # absorber from the core bottom (depth = L) to the top of the outlet reflector
    rod_volume = np.sum((f["b4c"] * vol)[:, in_core])
    assert rod_volume == pytest.approx(math.pi * 0.02**2 * top, rel=1e-9)
    assert np.max(f["b4c"][:, :3]) <= 0.5 + 1e-12


# --- library files -----------------------------------------------------------------------------
def test_library_round_trip(test_library: XSLibrary, tmp_path: Path) -> None:
    XSLibraryWriter().write(test_library, tmp_path / "lib")
    again = XSLibrary.load(tmp_path / "lib")
    assert again.id == test_library.id and again.n_groups == 2
    for m, t in test_library.tables.items():
        for name, arr in t.data.items():
            assert np.array_equal(again.tables[m].data[name], arr)
    xs, warnings = again.table("un").at(1200.0, 0.1975)
    assert warnings == []
    assert xs.sigma_t.shape == (2,)


def test_temperature_interpolation_is_linear_in_sqrt_T(test_library: XSLibrary) -> None:
    t = test_library.table("un")
    a = t.at(300.0, 0.1975)[0].sigma_a[1]
    b = t.at(900.0, 0.1975)[0].sigma_a[1]
    T_mid = ((math.sqrt(300) + math.sqrt(900)) / 2) ** 2
    assert t.at(T_mid, 0.1975)[0].sigma_a[1] == pytest.approx((a + b) / 2, rel=1e-12)
    _, w = t.at(2500.0, 0.1975)
    assert w and "clamped" in w[0].message


def test_missing_material_names_the_generator(
    reference_scenario: Scenario, test_library: XSLibrary
) -> None:
    from reactorcore.errors import XSLibraryError

    lib = dataclasses.replace(
        test_library, tables={k: v for k, v in test_library.tables.items() if k != "beo"}
    )
    with pytest.raises(XSLibraryError, match=r"generate_xs\.py"):
        CoreNeutronics(reference_scenario.design, lib)


def test_xs_interpolation_reused_for_the_same_temperatures(
    reference_scenario: Scenario, test_library: XSLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Moving the drums at fixed temperatures must not re-interpolate the tables, and a new
    temperature field (even the same array object, changed in place) must."""
    from reactorcore.neutronics.xslib import MaterialXSTable

    calls = []
    original = MaterialXSTable.at

    def counting(self: MaterialXSTable, T: object, enrichment: float | None = None) -> object:
        calls.append(self.material)
        return original(self, T, enrichment)

    monkeypatch.setattr(MaterialXSTable, "at", counting)
    model = CoreNeutronics(reference_scenario.design, test_library)
    T_fuel = np.full(model.layout.mesh.shape, 900.0)
    T = {**model.reference_temperatures(900.0), "un": T_fuel}
    a, _ = model.cross_sections(10.0, T)
    first = len(calls)
    b, _ = model.cross_sections(150.0, T)
    assert len(calls) == first
    assert not np.allclose(a.sigma_t, b.sigma_t)  # the drums still move

    T_fuel += 300.0  # same object, new values
    c, _ = model.cross_sections(150.0, T)
    assert len(calls) > first
    fresh = CoreNeutronics(reference_scenario.design, test_library).cross_sections(150.0, T)[0]
    np.testing.assert_array_equal(c.sigma_t, fresh.sigma_t)
