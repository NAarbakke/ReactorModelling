"""Derived lattice geometry, equivalent-annulus unit cell, radial rings."""

from __future__ import annotations

import math

import numpy as np
import pytest

from reactorcore.geometry import CoreGeometry, RingPartition, UnitCell
from reactorcore.model import ChannelLattice, Round, Square


def _lattice(kind: str = "hex", d: float = 0.003, p: float = 0.0045) -> ChannelLattice:
    return ChannelLattice(d_channel=d, pitch=p, lattice=kind, web_min=0.0005)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kind", "ro_over_p", "eps_coeff"), [("hex", 0.525, 0.907), ("square", 0.564, 0.785)]
)
def test_unit_cell_matches_theory_doc_section_4_2(
    kind: str, ro_over_p: float, eps_coeff: float
) -> None:
    cell = UnitCell.from_lattice(_lattice(kind), coating_thickness=0.0)
    assert cell.r_outer / 0.0045 == pytest.approx(ro_over_p, abs=1e-3)
    assert cell.void_fraction == pytest.approx(eps_coeff * (0.003 / 0.0045) ** 2, rel=1e-3)
    assert cell.area == pytest.approx(math.pi * cell.r_outer**2)  # equal-area


def test_unit_cell_with_coating() -> None:
    cell = UnitCell.from_lattice(_lattice(), coating_thickness=50e-6)
    assert cell.r_channel == pytest.approx(0.0015)
    assert cell.r_fuel_inner == pytest.approx(0.0015 + 50e-6)
    assert cell.fuel_area == pytest.approx(math.pi * (cell.r_outer**2 - cell.r_fuel_inner**2))
    assert cell.coating_area + cell.fuel_area + cell.flow_area == pytest.approx(cell.area)


def test_core_geometry_channel_count_and_areas() -> None:
    lat = _lattice()
    geo = CoreGeometry(Round(D=0.5), lat, L_active=0.5, coating_thickness=0.0, border_width=0.005)
    A_ch = math.pi * 0.245**2
    assert geo.channelled_area == pytest.approx(A_ch)
    assert geo.n_channels == pytest.approx(A_ch / geo.cell.area)  # smooth, not rounded
    assert geo.flow_area == pytest.approx(geo.n_channels * math.pi * 0.0015**2)
    assert geo.wetted_perimeter == pytest.approx(geo.n_channels * math.pi * 0.003)
    assert geo.hydraulic_diameter == pytest.approx(0.003)
    assert geo.core_void_fraction == pytest.approx(geo.flow_area / geo.shape.area)


def test_square_core_border_removes_a_frame() -> None:
    geo = CoreGeometry(
        Square(side=0.4), _lattice(), L_active=0.5, coating_thickness=0.0, border_width=0.01
    )
    assert geo.channelled_area == pytest.approx(0.38**2)


def test_channel_count_is_smooth_in_pitch() -> None:
    counts = [
        CoreGeometry(Round(D=0.5), _lattice(p=p), 0.5, 0.0, 0.0).n_channels
        for p in np.linspace(0.0045, 0.00451, 5)
    ]
    assert np.all(np.diff(counts) < 0)  # strictly decreasing, no integer jumps


def test_rings_are_equal_area_and_cover_channelled_region() -> None:
    rings = RingPartition.equal_area(R=0.245, n_rings=6)
    assert rings.r_edges[0] == 0.0 and rings.r_edges[-1] == pytest.approx(0.245)
    np.testing.assert_allclose(rings.areas, math.pi * 0.245**2 / 6)
    assert np.all(np.diff(rings.r_edges) > 0)
    assert np.all((rings.r_centroid > rings.r_edges[:-1]) & (rings.r_centroid < rings.r_edges[1:]))
