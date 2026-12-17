"""Material-card schema, interpolation, loader and dispersion mixing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from reactorcore.errors import InputError, MissingDataError, WarningCode
from reactorcore.io import TomlWriter
from reactorcore.materials import (
    PROPERTY_UNITS,
    DispersionMixer,
    MaterialCard,
    MaterialLibrary,
    Property,
)
from reactorcore.materials.mixing import MixingRules

dumps = TomlWriter().dumps
maxwell_eucken = MixingRules.maxwell_eucken


def _prop(name: str, **kw: object) -> dict[str, object]:
    return {"units": PROPERTY_UNITS[name], "source": "test", **kw}


def _minimal_card(
    cid: str = "x", category: str = "reflector", **extra: object
) -> dict[str, object]:
    d: dict[str, object] = {
        "id": cid,
        "name": cid,
        "version": "1",
        "category": category,
        "composition": "X",
        "xs_library_id": "none",
        "density": _prop("density", value=1000.0),
        "conductivity": _prop("conductivity", T_K=[300.0, 1300.0], values=[10.0, 20.0]),
        "specific_heat": _prop("specific_heat", value=500.0),
        "T_max": _prop("T_max", value=1500.0),
    }
    d.update(extra)
    return d


# --- bundled cards -----------------------------------------------------------------------------
def test_bundled_cards_load_and_are_flagged_placeholder() -> None:
    lib = MaterialLibrary()
    assert set(lib.available()) >= {"un", "sic", "beo", "b4c"}
    for cid in lib.available():
        card = lib.get(cid)
        assert card.id == cid
        for p in card.properties.values():
            assert p.source.strip()
            assert p.units == PROPERTY_UNITS[p.name]
        # Every bundled value is unverified, so every card must say so.
        warns = card.warnings()
        assert len(warns) == 1 and warns[0].code is WarningCode.PLACEHOLDER_DATA
        assert cid in warns[0].location


def test_fuel_card_has_all_required_fields() -> None:
    un = MaterialLibrary().get("un")
    for name in (
        "density",
        "conductivity",
        "specific_heat",
        "thermal_expansion",
        "youngs_modulus",
        "poisson_ratio",
        "fracture_strength",
        "T_max",
        "T_oxidation_limit",
    ):
        assert un.has(name)
    assert un.category == "fuel" and un.composition == "UN"


def test_card_round_trip_through_toml(tmp_path: Path) -> None:
    card = MaterialLibrary().get("un")
    path = tmp_path / "un.toml"
    path.write_text(dumps(card.to_dict()), encoding="utf-8")
    assert MaterialLibrary.read_card(path) == card


# --- Property ----------------------------------------------------------------------------------
def test_property_interpolation_and_clamping() -> None:
    p = Property.from_dict(
        "conductivity", _prop("conductivity", T_K=[300.0, 500.0, 900.0], values=[10.0, 20.0, 40.0])
    )
    np.testing.assert_allclose(p([300.0, 500.0, 900.0]), [10.0, 20.0, 40.0])  # nodes exact
    assert float(p(400.0)) == pytest.approx(15.0)  # linear between nodes
    assert float(p(700.0)) == pytest.approx(30.0)
    assert float(p(100.0)) == 10.0 and float(p(2000.0)) == 40.0  # held constant outside
    assert p.out_of_range(200.0, 800.0) and p.out_of_range(400.0, 1000.0)
    assert not p.out_of_range(300.0, 900.0)
    assert p(np.ones((2, 3)) * 400.0).shape == (2, 3)


def test_constant_property() -> None:
    p = Property.from_dict("density", _prop("density", value=3000.0))
    assert p.is_constant and float(p(1234.0)) == 3000.0
    assert not p.out_of_range(1.0, 1e6)


@pytest.mark.parametrize(
    ("name", "d", "match"),
    [
        ("conductivity", {"units": "W/mK", "source": "s", "value": 1.0}, "units"),
        ("conductivity", {"units": "W/(m*K)", "source": " ", "value": 1.0}, "source"),
        ("conductivity", {"units": "W/(m*K)", "value": 1.0}, "source"),
        ("conductivity", {"units": "W/(m*K)", "source": "s"}, "exactly one"),
        (
            "conductivity",
            {"units": "W/(m*K)", "source": "s", "T_K": [300, 200], "values": [1, 2]},
            "increasing",
        ),
        (
            "conductivity",
            {"units": "W/(m*K)", "source": "s", "T_K": [300, 400], "values": [1]},
            "length",
        ),
        ("conductivity", {"units": "W/(m*K)", "source": "s", "value": 1.0, "typo": 1}, "unknown"),
        ("colour", {"units": "-", "source": "s", "value": 1.0}, "unknown property"),
    ],
)
def test_property_validation(name: str, d: dict[str, object], match: str) -> None:
    with pytest.raises(InputError, match=match):
        Property.from_dict(name, d)


# --- MaterialCard ------------------------------------------------------------------------------
def test_card_validation() -> None:
    MaterialCard.from_dict(_minimal_card())
    with pytest.raises(InputError, match="missing properties"):
        MaterialCard.from_dict(_minimal_card(category="fuel"))
    with pytest.raises(InputError, match="category"):
        MaterialCard.from_dict(_minimal_card(category="moderator"))
    with pytest.raises(InputError, match="unknown keys"):
        MaterialCard.from_dict(_minimal_card(colour="red"))
    with pytest.raises(InputError, match="does not match"):
        MaterialCard.from_dict(_minimal_card(cid="a"), card_id="b")


def test_irradiation_factor_applied_to_k() -> None:
    card = MaterialCard.from_dict(
        _minimal_card(k_irradiation_factor=_prop("k_irradiation_factor", value=0.5))
    )
    assert float(card.k(300.0)) == pytest.approx(5.0)
    assert float(card.get("conductivity")(300.0)) == pytest.approx(10.0)


def test_range_warning_when_extrapolating() -> None:
    card = MaterialCard.from_dict(_minimal_card())
    assert card.range_warnings(300.0, 1300.0) == []
    (w,) = card.range_warnings(300.0, 2000.0)
    assert w.code is WarningCode.PROPERTY_RANGE and "conductivity" in w.message


def test_unsourced_card_without_placeholder_has_no_warning() -> None:
    assert MaterialCard.from_dict(_minimal_card()).warnings() == []


# --- loader ------------------------------------------------------------------------------------
def test_missing_material_lists_available() -> None:
    with pytest.raises(MissingDataError, match="available"):
        MaterialLibrary().get("unobtainium")


def test_search_path_order(tmp_path: Path) -> None:
    override = _minimal_card(cid="beo", name="BeO override")
    (tmp_path / "beo.toml").write_text(dumps(override), encoding="utf-8")
    lib = MaterialLibrary([tmp_path, MaterialLibrary.bundled_dir()])
    assert lib.get("beo").name == "BeO override"
    assert lib.get("un").category == "fuel"


def test_malformed_card_file_reports_path(tmp_path: Path) -> None:
    (tmp_path / "bad.toml").write_text("id = \n", encoding="utf-8")
    with pytest.raises(InputError, match=r"bad\.toml"):
        MaterialLibrary([tmp_path]).get("bad")


# --- dispersion --------------------------------------------------------------------------------
def test_maxwell_eucken_limits() -> None:
    km, kd = 20.0, 5.0
    assert float(maxwell_eucken(km, kd, 0.0)) == pytest.approx(km)
    assert float(maxwell_eucken(km, kd, 1.0)) == pytest.approx(kd)
    assert float(maxwell_eucken(km, km, 0.4)) == pytest.approx(km)
    k = maxwell_eucken(km, kd, np.linspace(0, 1, 11).mean())  # interior value lies between
    assert kd < float(k) < km
    # Maxwell–Eucken with continuous high-k matrix lies above the series (harmonic) bound
    phi = 0.3
    series = 1.0 / ((1 - phi) / km + phi / kd)
    parallel = (1 - phi) * km + phi * kd
    assert series < float(maxwell_eucken(km, kd, phi)) < parallel


def test_mixture_density_and_cp_are_exact_averages() -> None:
    assert float(MixingRules.density(1000.0, 3000.0, 0.25)) == pytest.approx(1500.0)
    # masses 750 and 750 -> equal mass weights
    assert float(MixingRules.specific_heat(400.0, 800.0, 1000.0, 3000.0, 0.25)) == pytest.approx(
        600.0
    )


def test_dispersion_card_resolved_by_loader(tmp_path: Path) -> None:
    matrix = _minimal_card(cid="mat")
    particle = _minimal_card(
        cid="par",
        density=_prop("density", value=3000.0),
        conductivity=_prop("conductivity", value=2.0),
        specific_heat=_prop("specific_heat", value=1000.0),
    )
    fuel = {
        "id": "disp",
        "name": "disp",
        "version": "1",
        "category": "fuel",
        "composition": "UO2-in-X",
        "xs_library_id": "none",
        "T_max": _prop("T_max", value=1800.0),
        "thermal_expansion": _prop("thermal_expansion", value=7e-6),
        "youngs_modulus": _prop("youngs_modulus", value=2e11),
        "poisson_ratio": _prop("poisson_ratio", value=0.3),
        "fracture_strength": _prop("fracture_strength", value=1e8),
        "T_oxidation_limit": _prop("T_oxidation_limit", value=700.0),
        "dispersion": {
            "matrix": "mat",
            "particle": "par",
            "particle_volume_fraction": 0.25,
            "source": "test",
            "placeholder": True,
        },
    }
    for c in (matrix, particle, fuel):
        (tmp_path / f"{c['id']}.toml").write_text(dumps(c), encoding="utf-8")
    card = MaterialLibrary([tmp_path]).get("disp")
    T = 800.0
    k_m = 15.0  # matrix k at 800 K (linear 10 -> 20 over 300-1300 K)
    assert float(card.k(T)) == pytest.approx(float(maxwell_eucken(k_m, 2.0, 0.25)), rel=1e-4)
    assert float(card.get("density")(T)) == pytest.approx(1500.0)
    assert float(card.get("specific_heat")(T)) == pytest.approx(750.0)
    assert "dispersion.particle_volume_fraction" in card.placeholder_properties()
    assert DispersionMixer.warnings(card) == []
