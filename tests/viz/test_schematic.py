"""Reactor schematic: geometry drawn to scale from the design."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from reactorcore.geometry import CoreGeometry
from reactorcore.model.scenario import Scenario

pytest.importorskip("matplotlib")

from reactorcore.viz.schematic import CoreSchematic, HexChannelLayout


def test_channel_layout_count_matches_the_smooth_channel_count(
    reference_scenario: Scenario,
) -> None:
    d = reference_scenario.design
    geo = CoreGeometry(
        d.shape, d.channels, d.L_active, d.fuel.coating_thickness, d.channels.border_width
    )
    xy = HexChannelLayout(d.channels.pitch).points_in(
        d.shape, d.channels.border_width, d.channels.d_channel
    )
    assert abs(len(xy) / geo.n_channels - 1) < 0.03
    # every channel lies wholly inside the channelled region
    r = np.hypot(xy[:, 0], xy[:, 1])
    assert np.all(r + d.channels.d_channel / 2 <= geo.R_channelled + 1e-12)
    # nearest-neighbour spacing is the pitch
    dist = np.hypot(*(xy[1:200, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    dist[dist == 0] = np.inf
    assert np.min(dist) == pytest.approx(d.channels.pitch, rel=1e-9)


def test_schematic_draws_both_views_and_saves(reference_scenario: Scenario, tmp_path: Path) -> None:
    sch = CoreSchematic(reference_scenario.design, reference_scenario.settings)
    fig = sch.figure()
    titles = " ".join(ax.get_title() for ax in fig.axes)
    assert "Cross-section" in titles and "Axial section" in titles
    out = sch.save(tmp_path / "core.png")
    assert out.stat().st_size > 10_000


def test_drum_absorber_faces_the_core_at_zero_angle(reference_scenario: Scenario) -> None:
    import dataclasses

    assert reference_scenario.design.drums is not None
    drums = dataclasses.replace(reference_scenario.design.drums, theta_deg=0.0)
    sch = CoreSchematic(
        dataclasses.replace(reference_scenario.design, drums=drums), reference_scenario.settings
    )
    centre, facing = sch.drum_absorber_directions()[0]
    # the absorber's mid-direction points from the drum centre towards the core axis
    assert np.dot(facing, -centre / np.linalg.norm(centre)) == pytest.approx(1.0)
