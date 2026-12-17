"""The bundled material cards: generated from the published correlations, sourced, selectable."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from reactorcore.materials import MaterialLibrary
from reactorcore.materials.card import MaterialCard
from reactorcore.materials.correlations import B4C, UN, UO2, SiC
from reactorcore.model.scenario import Scenario
from reactorcore.modes import CoreModel

ROOT = Path(__file__).resolve().parents[2]
CARD_IDS = ("un", "uo2", "sic", "beo", "b4c")


def _build_tool():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "build_material_cards", ROOT / "tools/build_material_cards.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_material_cards"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def library() -> MaterialLibrary:
    return MaterialLibrary()


@pytest.mark.parametrize("card_id", CARD_IDS)
def test_bundled_card_is_what_the_tool_generates(card_id: str) -> None:
    """Cards are not edited by hand: regenerating reproduces the committed file's content."""
    tool = _build_tool()
    built = getattr(tool, f"{card_id}_card")()
    on_disk = tomllib.loads((tool.CARD_DIR / f"{card_id}.toml").read_text(encoding="utf-8"))
    assert tomllib.loads(tomllib_dumps(built)) == on_disk


def tomllib_dumps(d: dict) -> str:  # type: ignore[type-arg]
    from reactorcore.io import TomlWriter

    return TomlWriter().dumps(d)


@pytest.mark.parametrize("card_id", CARD_IDS)
def test_every_property_is_sourced_or_marked_placeholder(
    library: MaterialLibrary, card_id: str
) -> None:
    card = library.get(card_id)
    for name, prop in card.properties.items():
        if prop.placeholder:
            assert prop.source.startswith(("placeholder", "default")), name
        else:
            assert not prop.source.startswith("placeholder"), name
            assert len(prop.source) > 20, name


@pytest.mark.parametrize("card_id", CARD_IDS)
def test_thermal_scattering_round_trips(library: MaterialLibrary, card_id: str) -> None:
    card = library.get(card_id)
    assert (
        MaterialCard.from_dict(card.to_dict(), card_id).thermal_scattering
        == card.thermal_scattering
    )


def test_un_values_match_handbook_equations() -> None:
    # eq. 34 at 1000 K, P = 0.05: 2.123 exp(-0.107) 1000^0.338
    assert UN.conductivity(1000.0, 0.05) == pytest.approx(2.123 * np.exp(-0.107) * 1000.0**0.338)
    # eq. 38 tends to the Dulong-Petit 51.14 + 9.941e-3 T J/(mol K) at high T
    assert UN.specific_heat(2900.0) * UN.MOLAR_MASS == pytest.approx(
        51.14 + 9.941e-3 * 2900, rel=2e-3
    )
    # eq. 9 at 100 % TD, 300 K: 2.479e-4 * 100^3.013 * (1.0728 - 0.0728) GPa = 263.2 GPa
    assert UN.youngs_modulus(300.0, 100.0) / 1e9 == pytest.approx(263.2, rel=1e-3)


def test_uo2_expansion_is_the_derivative_of_the_published_strain() -> None:
    T = np.linspace(400.0, 2800.0, 13)
    h = 0.01
    fd = (UO2.thermal_strain(T + h) - UO2.thermal_strain(T - h)) / (2 * h)
    np.testing.assert_allclose(UO2.thermal_expansion(T), fd, rtol=1e-6)
    # MatLib says the strain is zero at 300 K, but its constants give 9.8e-6*300 - 2.61e-3 = 3.3e-4
    # (inherited from FRAPCON). Only the derivative is used, so the offset is harmless.
    assert float(UO2.thermal_strain(300.0)) == pytest.approx(3.3e-4, abs=1e-6)


def test_uo2_conductivity_and_strength_magnitudes() -> None:
    # NFI at 95 % TD, 1000 K ~ 1/(0.0452 + 0.246) = 3.43 W/(m K) (density factor ~1.0)
    assert UO2.conductivity(1000.0, 0.95) == pytest.approx(3.434, rel=2e-3)
    # fracture strength is flat above 1000 K (MATPRO A-11.6b)
    assert UO2.fracture_strength(1500.0) == pytest.approx(UO2.fracture_strength(1000.0))


def test_sic_specific_heat_spot_value() -> None:
    assert SiC.specific_heat(800.0) == pytest.approx(1126.8, abs=0.5)


def test_b4c_specific_heat_from_janaf() -> None:
    assert B4C.CP_MOLAR[0] / B4C.MOLAR_MASS == pytest.approx(973.0, abs=1.0)


def test_fuel_is_selectable_and_uo2_runs_hotter_with_higher_stress(
    reference_scenario: Scenario,
) -> None:
    results = {}
    for fuel in ("un", "uo2"):
        design = dataclasses.replace(
            reference_scenario.design,
            fuel=dataclasses.replace(reference_scenario.design.fuel, material=fuel),
        )
        settings = dataclasses.replace(reference_scenario.settings, power_shape="prescribed")
        scn = dataclasses.replace(reference_scenario, design=design, settings=settings)
        results[fuel] = CoreModel(scn).evaluate()
    un, uo2 = results["un"].margins, results["uo2"].margins
    assert uo2["T_fuel_max"].value > un["T_fuel_max"].value
    assert uo2["stress_fraction"].value > 5 * un["stress_fraction"].value
    assert any("material:uo2" in str(w) for w in results["uo2"].warnings)
