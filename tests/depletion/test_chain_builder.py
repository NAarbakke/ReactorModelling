"""Collapsing a full depletion chain into the short mission chain."""

from __future__ import annotations

from pathlib import Path

import pytest

from reactorcore.depletion.chain_builder import ShortChainBuilder

# A: fission product, short-lived (60 s) -> B (tracked, 1 h) -> 0.75 C (tracked, stable) + 0.25 Cm
# Cm: metastable, short (10 s) -> C.  L: long-lived (10 h), not tracked -> C (lost on purpose).
XML = """<depletion_chain>
  <nuclide name="A" half_life="60.0"><decay type="beta-" target="B" branching_ratio="1.0"/></nuclide>
  <nuclide name="B" half_life="3600.0">
    <decay type="beta-" target="C" branching_ratio="0.75"/>
    <decay type="beta-" target="Cm" branching_ratio="0.25"/>
  </nuclide>
  <nuclide name="Cm" half_life="10.0"><decay type="IT" target="C" branching_ratio="1.0"/></nuclide>
  <nuclide name="C"/>
  <nuclide name="L" half_life="36000.0"><decay type="beta-" target="C" branching_ratio="1.0"/></nuclide>
  <nuclide name="F" half_life="1e16">
    <reaction type="(n,gamma)" target="G"/>
    <reaction type="fission"/>
    <neutron_fission_yields>
      <energies>0.0253 500000.0</energies>
      <fission_yields energy="0.0253"><products>A B</products><data>0.9 0.9</data></fission_yields>
      <fission_yields energy="500000.0">
        <products>A B C Cm L</products><data>0.02 0.01 0.001 0.002 0.004</data>
      </fission_yields>
    </neutron_fission_yields>
  </nuclide>
  <nuclide name="G" half_life="100.0"><decay type="beta-" target="C" branching_ratio="1.0"/></nuclide>
</depletion_chain>"""


@pytest.fixture
def builder(tmp_path: Path) -> ShortChainBuilder:
    path = tmp_path / "chain.xml"
    path.write_text(XML, encoding="utf-8")
    return ShortChainBuilder.from_xml(path, tracked=["F", "B", "C"], short_s=1800.0)


def test_short_precursors_fold_into_effective_yields(builder: ShortChainBuilder) -> None:
    y = builder.fission_yields("F", energy_eV=5e5)
    assert y["B"] == pytest.approx(0.02 + 0.01)  # A decays to B within seconds
    assert y["C"] == pytest.approx(0.001 + 0.002)  # Cm -> C; L is long-lived and is not folded
    assert y["F"] == 0.0


def test_the_yield_set_closest_in_energy_is_used(builder: ShortChainBuilder) -> None:
    assert builder.yield_energy("F", 1e6) == 5e5
    assert builder.yield_energy("F", 1.0) == 0.0253


def test_decay_branches_go_through_short_lived_states(builder: ShortChainBuilder) -> None:
    assert builder.half_life("B") == 3600.0
    assert builder.decay_targets("B") == pytest.approx({"C": 1.0})
    assert builder.half_life("C") is None


def test_capture_products_fold_too(builder: ShortChainBuilder) -> None:
    assert builder.capture_targets("F") == pytest.approx({"C": 1.0})  # F(n,g)G, G -> C in 100 s


def test_lost_feeds_are_reported(builder: ShortChainBuilder) -> None:
    """Long-lived, untracked nuclides that feed a tracked one within the mission are listed."""
    lost = builder.lost_feeds("F", 5e5, horizon_s=48 * 3600.0)
    assert lost == pytest.approx({"C": 0.004})
