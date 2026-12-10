"""The OpenMC model built from a design (run in the ``openmc`` conda env; skipped elsewhere).

Run with::

    OPENMC_CROSS_SECTIONS=$PWD/nuclear_data/endfb-viii.0-hdf5/cross_sections.xml PYTHONPATH=src \\
    ~/miniconda3/bin/conda run -n openmc python -m pytest -m openmc tests/montecarlo
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest

openmc = pytest.importorskip("openmc")

from reactorcore.geometry import HexChannelLayout  # noqa: E402
from reactorcore.model import Rods  # noqa: E402
from reactorcore.model.scenario import Scenario  # noqa: E402
from reactorcore.montecarlo.core_model import (  # noqa: E402
    SAB_T_MAX,
    MaterialState,
    OpenMCCoreModel,
    OpenMCMaterialFactory,
)

pytestmark = pytest.mark.openmc

HAS_DATA = (
    bool(os.environ.get("OPENMC_CROSS_SECTIONS"))
    and Path(os.environ.get("OPENMC_CROSS_SECTIONS", "")).exists()
)


def _states(T: float, e: float = 0.1975) -> dict[str, MaterialState]:
    return {m: MaterialState(T, e if m == "un" else None) for m in ("un", "sic", "beo", "b4c")}


def test_fuel_has_the_design_enrichment_as_atom_fraction() -> None:
    mat = OpenMCMaterialFactory().build("un", MaterialState(900.0, 0.1975))
    u = {n.name: n.percent for n in mat.nuclides if n.name.startswith("U")}
    assert set(u) == {"U235", "U238"}
    assert u["U235"] / (u["U235"] + u["U238"]) == pytest.approx(0.1975)


def test_thermal_scattering_dropped_above_the_data_range() -> None:
    f = OpenMCMaterialFactory()
    assert f.build("beo", MaterialState(900.0))._sab
    assert not f.build("beo", MaterialState(SAB_T_MAX + 300.0))._sab


def test_lattice_holds_exactly_the_schematic_channels(reference_scenario: Scenario) -> None:
    d = reference_scenario.design
    model = OpenMCCoreModel(d, _states(600.0))
    expected = HexChannelLayout(d.channels.pitch, d.channels.lattice).points_in(
        d.shape, d.channels.border_width, d.channels.d_channel
    )
    assert len(model.channel_centres) == len(expected)
    lattice = model._lattice(model._m("un", "fuel_0"), model._m("sic", "fuel_0"))
    channel_universes = [u for ring in lattice.universes for u in ring if len(u.cells) > 1]
    assert len(channel_universes) == len(expected)


def test_drum_absorber_faces_the_core_at_zero_degrees(reference_scenario: Scenario) -> None:
    d = reference_scenario.design
    assert d.drums is not None
    design0 = dataclasses.replace(d, drums=dataclasses.replace(d.drums, theta_deg=0.0))
    geom = OpenMCCoreModel(design0, _states(600.0)).geometry()
    Rc, rd = design0.drum_center_radius, d.drums.radius
    inner_rim = (Rc - rd + 0.5 * d.drums.t_absorber) * 100.0
    outer_rim = (Rc + rd - 0.5 * d.drums.t_absorber) * 100.0
    assert geom.find((inner_rim, 0.0, 25.0))[-1].fill.name == "b4c@drums"
    assert geom.find((outer_rim, 0.0, 25.0))[-1].fill.name == "beo@drums"


def test_every_region_has_its_own_materials(reference_scenario: Scenario) -> None:
    model = OpenMCCoreModel(reference_scenario.design, _states(600.0))
    expected = {
        "un@fuel_0", "un@fuel_1", "un@fuel_2", "sic@fuel_0", "sic@fuel_1", "sic@fuel_2",
        "sic@border", "beo@axial", "beo@reflector_inner", "beo@drums", "beo@reflector_outer",
        "b4c@drums",
    }  # fmt: skip
    assert set(model.materials) == expected
    ids = [m.id for m in model.materials.values()]
    assert len(set(ids)) == len(ids)
    geom = model.geometry()
    R_ch = model.R_ch * 100.0
    names = [c.name for c in geom.find((R_ch - 0.5, 0.0, 25.0)) if hasattr(c, "name")]
    assert "fuel_2" in names
    names = [c.name for c in geom.find((1.0, 0.0, 25.0)) if hasattr(c, "name")]
    assert "fuel_0" in names


def test_control_rods_are_absorber_above_the_tip_and_void_below(
    reference_scenario: Scenario,
) -> None:
    rods = Rods(count=6, ring_radius=0.12, radius=0.01, insertion_depth=0.2, material="b4c")
    d = dataclasses.replace(reference_scenario.design, rods=rods)
    model = OpenMCCoreModel(d, _states(600.0))
    assert "b4c@rods" in model.materials
    geom = model.geometry()
    x = 12.0  # cm, rod 0 sits on the +x axis
    assert geom.find((x, 0.0, 40.0))[-1].fill.name == "b4c@rods"  # inserted part (z > 30 cm)
    assert geom.find((x, 0.0, 55.0))[-1].fill.name == "b4c@rods"  # through the outlet reflector
    assert geom.find((x, 0.0, 20.0))[-1].fill is None  # empty rod channel below the tip
    assert geom.find((x, 0.0, -4.0))[-1].fill is None  # the channel runs through the inlet end
    # the fuel just outside the rod is still fuel
    names = [c.name for c in geom.find((x + 1.5, 0.0, 20.0)) if hasattr(c, "name")]
    assert "fuel_0" in names


@pytest.mark.skipif(not HAS_DATA, reason="needs OPENMC_CROSS_SECTIONS")
def test_short_mgxs_run_gives_physical_constants(
    reference_scenario: Scenario, tmp_path: Path
) -> None:
    from reactorcore.montecarlo.mgxs import MGXSGenerator, RunSettings

    gen = MGXSGenerator(
        reference_scenario.design, tmp_path, run=RunSettings(1000, 12, 5, threads=2)
    )
    r = gen.run_point(600.0, 0.1975)
    assert 0.5 < r.k_eff < 1.5
    assert {"un@fuel_0", "un@fuel_2", "beo@drums"} <= set(r.constants)
    assert set(r.fluxes) == set(r.constants)
    assert np.all(r.fluxes["un@fuel_0"] > 0)
    # the edge ring sees a softer spectrum: a larger share of its flux is in the lowest groups
    edge, core = r.fluxes["un@fuel_2"], r.fluxes["un@fuel_0"]
    assert edge[-3:].sum() / edge.sum() > core[-3:].sum() / core.sum()
    un = r.constants["un@fuel_0"]
    assert np.sum(un["chi"]) == pytest.approx(1.0)
    assert np.all(un["nu_sigma_f"] > 0)
    for m, c in r.constants.items():
        assert np.all(c["sigma_t"] > 0), m
        assert np.all(c["sigma_s"] >= 0), m
        # scattering out of a group cannot exceed the total, bar (n,2n) multiplicity: Be-9 (n,2n)
        # (threshold 1.85 MeV) only reaches the top group (2.2-20 MeV), where it is tens of %
        out = c["sigma_s"].sum(axis=1)
        assert out[0] <= 1.3 * c["sigma_t"][0], m
        assert np.all(out[1:] <= 1.05 * c["sigma_t"][1:]), m
    # B4C is a strong thermal absorber
    b4c = r.constants["b4c@drums"]
    assert b4c["sigma_t"][-1] > 10 * r.constants["beo@drums"]["sigma_t"][-1]


def test_library_holds_region_tables_and_merged_material_tables(
    reference_scenario: Scenario, tmp_path: Path
) -> None:
    from reactorcore.montecarlo.mgxs import MGXSGenerator, PointResult

    gen = MGXSGenerator(reference_scenario.design, tmp_path)
    G = gen.n_groups

    def consts(scale: float) -> dict[str, np.ndarray]:
        chi = np.zeros(G)
        chi[0] = 1.0
        return {
            "sigma_t": scale * np.ones(G),
            "sigma_tr": scale * np.ones(G),
            "sigma_s": scale * 0.5 * np.eye(G),
            "nu_sigma_f": scale * np.ones(G),
            "kappa_sigma_f": scale * np.ones(G),
            "chi": chi,
        }

    points = {}
    for e in (0.15, 0.1975):
        p = PointResult(1.0, 1e-4)
        for key in gen.region_keys():
            p.constants[key] = consts(2.0 if key.endswith("fuel_2") else 1.0)
            p.fluxes[key] = np.ones(G)
        points[(e, 900.0)] = p
    lib = gen.assemble("t", points, [900.0], [0.15, 0.1975])
    assert lib.tables["un@fuel_2"].enrichments is not None
    assert lib.tables["beo@drums"].enrichments is None
    # merged un: three rings with equal flux, Σ = (1 + 1 + 2)/3
    assert lib.tables["un"].data["sigma_t"][0, 0, 0] == pytest.approx(4.0 / 3.0)
    assert lib.tables["un"].enrichments is not None
    assert set(lib.tables) >= {"un", "sic", "beo", "b4c"}
