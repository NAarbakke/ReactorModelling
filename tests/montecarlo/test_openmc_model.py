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
    lattice = model._lattice(d.fuel.material, d.fuel.coating_material)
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
    assert geom.find((inner_rim, 0.0, 25.0))[-1].fill.name == "b4c"
    assert geom.find((outer_rim, 0.0, 25.0))[-1].fill.name == "beo"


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
    un = r.constants["un"]
    assert np.sum(un["chi"]) == pytest.approx(1.0)
    assert np.all(un["nu_sigma_f"] > 0)
    for m, c in r.constants.items():
        assert np.all(c["sigma_t"] > 0), m
        assert np.all(c["sigma_s"] >= 0), m
        # scattering out of a group cannot exceed the total, bar a little (n,2n) multiplicity
        assert np.all(c["sigma_s"].sum(axis=1) <= 1.05 * c["sigma_t"]), m
    # B4C is a strong thermal absorber
    b4c = r.constants["b4c"]
    assert b4c["sigma_t"][-1] > 10 * r.constants["beo"]["sigma_t"][-1]
