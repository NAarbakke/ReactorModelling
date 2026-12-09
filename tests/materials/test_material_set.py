"""Resolving every card a design needs."""

from __future__ import annotations

from reactorcore.errors import WarningCode
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.scenario import Scenario


def test_material_set_resolves_every_role(reference_scenario: Scenario) -> None:
    mats = MaterialSet.for_design(reference_scenario.design)
    assert mats.fuel.id == "un"
    assert mats.coating is not None and mats.coating.id == "sic"
    assert mats.drum_absorber is not None and mats.drum_absorber.id == "b4c"
    assert mats.rod_absorber is None
    # sic is both structure and coating, beo both reflectors: listed once each
    assert sorted(c.id for c in mats.cards()) == ["b4c", "beo", "sic", "un"]
    assert set(mats.versions()) == {"b4c", "beo", "sic", "un"}


def test_material_set_reports_placeholder_data(reference_scenario: Scenario) -> None:
    codes = {w.code for w in MaterialSet.for_design(reference_scenario.design).warnings()}
    assert WarningCode.PLACEHOLDER_DATA in codes
