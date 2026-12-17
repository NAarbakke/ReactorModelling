"""Regenerate the bundled material cards from published correlations.

Usage::

    .venv/bin/python tools/build_material_cards.py

Writes ``src/reactorcore/data/materials/{un,uo2,sic,beo,b4c}.toml``. Sourced properties come from
:mod:`reactorcore.materials.correlations`, evaluated on temperature grids that stay inside each
correlation's stated validity range (the cards' range warnings then flag use outside it).
Properties with no source found are carried over from the existing card unchanged and keep
``placeholder = true``; nothing unsourced is presented as sourced.

Fuel density: both fuels are tabulated at 95 % of theoretical density (MatLib's reference density
for oxide fuel; the same is used for UN so the two are comparable). Change ``FUEL_FRACTION_TD``
and rerun to use another density.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from reactorcore.io import TomlWriter
from reactorcore.materials.correlations import B4C, UN, UO2, BeO, SiC

CARD_DIR = Path(__file__).resolve().parents[1] / "src/reactorcore/data/materials"
VERSION = "1.0"
FUEL_FRACTION_TD = 0.95


def grid(lo: float, hi: float, step: float = 100.0) -> list[float]:
    """lo, lo + step, ..., hi (hi always included)."""
    pts = list(np.arange(lo, hi, step))
    return [float(x) for x in [*pts, hi]]


def table(units: str, T: list[float], values: Any, source: str) -> dict[str, Any]:
    vals = np.atleast_1d(np.asarray(values, dtype=float))
    return {"T_K": T, "values": [float(f"{v:.6g}") for v in vals], "units": units, "source": source}


def const(units: str, value: float, source: str) -> dict[str, Any]:
    return {"value": float(f"{value:.6g}"), "units": units, "source": source}


def keep(old: dict[str, Any], name: str) -> dict[str, Any]:
    """An unsourced property carried over from the existing card (must already be a placeholder)."""
    prop = dict(old[name])
    if not prop.get("placeholder", False):
        raise SystemExit(f"{old['id']}.{name}: expected a placeholder to carry over")
    return prop


def placeholder(units: str, value: float, why: str) -> dict[str, Any]:
    return {"value": value, "units": units, "source": f"placeholder: {why}", "placeholder": True}


def load_old(card_id: str) -> dict[str, Any]:
    path = CARD_DIR / f"{card_id}.toml"
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


UNH = "Miller et al., Uranium Mononitride (UN) Handbook, LA-UR-24-29668 (2024)"
MATLIB = "Geelhood et al., MatLib-1.2.1, PNNL-35702 (2024)"
MATPRO = "MATPRO-Version 11, NUREG/CR-0497 (1979)"
SNEAD = "Snead et al., J. Nucl. Mater. 371 (2007) 329 (as implemented in MOOSE ThermalMonolithicSiCProperties)"
BEOH = "Petrovic & Haertling, Beryllium Oxide (BeO) Handbook, LA-UR-20-24561 (2020)"


def un_card() -> dict[str, Any]:
    old = load_old("un")
    P = 1.0 - FUEL_FRACTION_TD
    D = 100.0 * FUEL_FRACTION_TD
    Tk, Tc, Ta, Tm = grid(300, 1900), grid(300, 2900), grid(300, 2500), grid(300, 1800)
    return {
        "id": "un",
        "name": f"Uranium mononitride ({D:.0f} % TD)",
        "version": VERSION,
        "category": "fuel",
        "composition": "UN",
        "xs_library_id": "un",
        "description": "Dense, conductive fast-reactor fuel. Oxidises in air, so it needs a coating.",
        "thermal_scattering": ["c_U_in_UN", "c_N_in_UN"],
        "density": const(
            "kg/m^3",
            FUEL_FRACTION_TD * UN.THEORETICAL_DENSITY,
            f"{FUEL_FRACTION_TD:.2f} x theoretical density 14317 kg/m3 ({UNH}, sec. 1)",
        ),
        "conductivity": table(
            "W/(m*K)",
            Tk,
            UN.conductivity(Tk, P),
            f"{UNH}, eq. 34, porosity {P:.2f}; valid 298-1923 K, P 0-0.20",
        ),
        "specific_heat": table(
            "J/(kg*K)",
            Tc,
            UN.specific_heat(Tc),
            f"{UNH}, eq. 38 (Hayes et al.), / 252.036 g/mol; valid 298-2900 K",
        ),
        "thermal_expansion": table(
            "1/K",
            Ta,
            UN.thermal_expansion(Ta),
            f"{UNH}, eq. 24 (power-law fit to CTE data); valid 298-2523 K",
        ),
        "youngs_modulus": table(
            "Pa",
            Tm,
            UN.youngs_modulus(Tm, D),
            f"{UNH}, eq. 9, {D:.0f} % TD; valid 300-1800 K, porosity 0-0.30",
        ),
        "poisson_ratio": table(
            "-", Tm, UN.poisson_ratio(Tm, D), f"{UNH}, eq. 12, {D:.0f} % TD; valid 300-1800 K"
        ),
        "fracture_strength": keep(old, "fracture_strength"),
        "T_max": keep(old, "T_max"),
        "T_oxidation_limit": keep(old, "T_oxidation_limit"),
        "T_melt": const(
            "K", UN.T_MELT, f"{UNH}, sec. 1: 3120 +/- 30 K with 0.25 MPa N2 over-pressure"
        ),
        "k_irradiation_factor": keep(old, "k_irradiation_factor"),
    }


def uo2_card() -> dict[str, Any]:
    d = FUEL_FRACTION_TD
    T = grid(300, 3000)
    return {
        "id": "uo2",
        "name": f"Uranium dioxide ({100 * d:.0f} % TD, fresh)",
        "version": VERSION,
        "category": "fuel",
        "composition": "UO2",
        "xs_library_id": "uo2",
        "description": "Oxide fuel; low conductivity, very well characterised. Oxidises to U3O8 in hot air.",
        "thermal_scattering": ["c_U_in_UO2", "c_O_in_UO2"],
        "density": const(
            "kg/m^3",
            d * UO2.THEORETICAL_DENSITY,
            f"{d:.2f} x theoretical density 10960 kg/m3 ({MATLIB}, sec. 2.1.6)",
        ),
        "conductivity": table(
            "W/(m*K)",
            T,
            UO2.conductivity(T, d),
            f"{MATLIB}, eqs. 2-1 (NFI, burnup 0, no Gd) and 2-4 (density {d:.2f})",
        ),
        "specific_heat": table(
            "J/(kg*K)",
            T,
            UO2.specific_heat(T),
            f"{MATLIB}, eq. 2-5, Table 2-1 (Kerrisk & Clifton), O/M = 2.0",
        ),
        "thermal_expansion": table(
            "1/K",
            T,
            UO2.thermal_expansion(T),
            f"instantaneous: derivative of {MATLIB}, eq. 2-9, Table 2-2",
        ),
        "youngs_modulus": table(
            "Pa", T, UO2.youngs_modulus(T, d), f"{MATPRO}, eq. A-5.1, density {d:.2f}"
        ),
        "poisson_ratio": const(
            "-", UO2.POISSON_RATIO, f"{MATPRO}, sec. 5.2 (FPOIR, Wachtman et al.)"
        ),
        "fracture_strength": table(
            "Pa",
            T,
            UO2.fracture_strength(T, d),
            f"{MATPRO}, eqs. A-11.6a/b, density {d:.2f} (constant above 1000 K)",
        ),
        "T_max": placeholder(
            "K", 2200.0, "illustrative service limit (fission-gas release), not a design value"
        ),
        "T_oxidation_limit": placeholder(
            "K", 600.0, "illustrative: UO2 oxidises towards U3O8 in hot air; no source taken"
        ),
        "T_melt": const("K", UO2.T_MELT, f"{MATLIB}, eq. 2-8 at zero burnup"),
        "k_irradiation_factor": placeholder(
            "-", 1.0, "default: no irradiation degradation applied"
        ),
    }


def sic_card() -> dict[str, Any]:
    old = load_old("sic")
    Tk, Tc = grid(300, 1800), grid(300, 2400)
    Ta = [*grid(300, 1200), 1273.0]
    return {
        "id": "sic",
        "name": "Silicon carbide (CVD beta-SiC, unirradiated)",
        "version": VERSION,
        "category": "coating",
        "composition": "SiC",
        "xs_library_id": "sic",
        "description": "Oxidation-resistant coating and structure (forms a protective silica scale).",
        "thermal_scattering": ["c_Si_in_SiC", "c_C_in_SiC"],
        "density": const("kg/m^3", SiC.DENSITY, f"{SNEAD}: default density"),
        "conductivity": table(
            "W/(m*K)", Tk, SiC.conductivity(Tk), f"{SNEAD}: k = 1/(-0.0003 + 1.05e-5 T), 300-1800 K"
        ),
        "specific_heat": table("J/(kg*K)", Tc, SiC.specific_heat(Tc), f"{SNEAD}: 200-2400 K"),
        "thermal_expansion": table(
            "1/K",
            Ta,
            SiC.thermal_expansion(Ta),
            "Koyanagi et al., ORNL/TM-2018/912, eq. (1), instantaneous CTE of CVI SiC/SiC "
            "(stated to be essentially that of SiC); 293-1273 K",
        ),
        "youngs_modulus": keep(old, "youngs_modulus"),
        "poisson_ratio": keep(old, "poisson_ratio"),
        "fracture_strength": keep(old, "fracture_strength"),
        "T_max": keep(old, "T_max"),
        "T_oxidation_limit": keep(old, "T_oxidation_limit"),
        "k_irradiation_factor": keep(old, "k_irradiation_factor"),
    }


def beo_card() -> dict[str, Any]:
    old = load_old("beo")
    aT: list[float] = []
    aV: list[float] = []
    for lo, hi, a in BeO.ALPHA_BANDS:
        aT += [lo + 1.0 if aT else lo, hi - 1.0 if hi < 2366.0 else hi]
        aV += [a, a]
    return {
        "id": "beo",
        "name": "Beryllium oxide (dense, polycrystalline)",
        "version": VERSION,
        "category": "reflector",
        "composition": "BeO",
        "xs_library_id": "beo",
        "description": "Moderating reflector. Toxic as dust; stable in air.",
        "thermal_scattering": ["c_Be_in_BeO", "c_O_in_BeO"],
        "density": const(
            "kg/m^3", BeO.THEORETICAL_DENSITY, f"{BEOH}, sec. 2.021 (theoretical, hexagonal)"
        ),
        "conductivity": table(
            "W/(m*K)",
            list(BeO.K_TABLE_T),
            BeO.K_TABLE,
            f"{BEOH}, Fig. 2.013 curve A (100 % dense), digitised by eye, +/-5 %",
        ),
        "specific_heat": table(
            "J/(kg*K)",
            list(BeO.CP_TABLE_T),
            BeO.CP_TABLE,
            f"{BEOH}, Fig. 2.015, digitised by eye, +/-3 %",
        ),
        "thermal_expansion": table(
            "1/K",
            aT,
            aV,
            f"{BEOH}, Fig. 2.014: band coefficients 4.10/5.71/7.50e-6 per F (294-700, "
            "700-1477, 1477-2366 K) converted to per K",
        ),
        "youngs_modulus": const(
            "Pa", BeO.YOUNGS_MODULUS, f"{BEOH}, sec. 3.011 (Materion Thermalox 995: 50e6 psi)"
        ),
        "poisson_ratio": const(
            "-", BeO.POISSON_RATIO, f"{BEOH}, sec. 3.011 (Materion Thermalox 995)"
        ),
        "fracture_strength": const(
            "Pa",
            BeO.FLEXURAL_STRENGTH,
            f"{BEOH}, sec. 3.011: flexural strength 25,000 psi (20-40 um grains)",
        ),
        "T_max": keep(old, "T_max"),
        "T_melt": const("K", BeO.T_MELT, f"{BEOH}, sec. 2.011: 2570 C"),
        "k_irradiation_factor": keep(old, "k_irradiation_factor"),
    }


def b4c_card() -> dict[str, Any]:
    old = load_old("b4c")
    cpT = list(B4C.CP_TABLE_T)
    return {
        "id": "b4c",
        "name": "Boron carbide (hot-pressed, natural boron)",
        "version": VERSION,
        "category": "absorber",
        "composition": "B4C",
        "xs_library_id": "b4c",
        "description": "Drum and rod absorber. Oxidises in air above ~800 K.",
        "density": const(
            "kg/m^3",
            B4C.DENSITY,
            "Wood & Zoltan, SAND-83-2362C, Table 1: B4C EP specimens, 2.44 g/cm3 (97 % TD)",
        ),
        "conductivity": table(
            "W/(m*K)",
            list(B4C.K_TABLE_T),
            B4C.K_TABLE,
            "Wood & Zoltan, SAND-83-2362C, Fig. 3, B4C (EP), digitised by eye; 600-1700 K",
        ),
        "specific_heat": table(
            "J/(kg*K)",
            cpT,
            np.asarray(B4C.CP_MOLAR) / B4C.MOLAR_MASS,
            "NIST-JANAF table C-010 (B4C crystal), / 55.255 g/mol",
        ),
        "T_max": keep(old, "T_max"),
        "T_oxidation_limit": keep(old, "T_oxidation_limit"),
        "T_melt": const("K", B4C.T_MELT, "NIST-JANAF table C-010: crystal-liquid transition"),
    }


def in718_card() -> dict[str, Any]:
    note = "nominal alloy 718 value, not checked against a datasheet"
    return {
        "id": "in718",
        "name": "Nickel alloy 718 (shaft)",
        "version": VERSION,
        "category": "shaft",
        # Nominal 52.5 Ni, 19 Cr, 18.5 Fe, 5.1 Nb, 3.05 Mo wt% as atom ratios; Ti and Al as iron.
        "composition": "Ni105Cr43Fe42Nb6Mo4",
        "xs_library_id": "in718",
        "description": "Central shaft. Cross sections from tools/build_extra_xs.py.",
        "density": placeholder("kg/m^3", 8190.0, note),
        "conductivity": placeholder("W/(m*K)", 11.4, note + " (room temperature)"),
        "specific_heat": placeholder("J/(kg*K)", 435.0, note + " (room temperature)"),
        "T_max": placeholder("K", 920.0, "illustrative: typical service limit near 650 C"),
    }


def main() -> None:
    writer = TomlWriter()
    header = (
        "Generated by tools/build_material_cards.py from reactorcore.materials.correlations.\n"
        "Do not edit by hand: change the correlations or the tool and regenerate.\n"
        "Properties marked placeholder = true have no source yet."
    )
    for build in (un_card, uo2_card, sic_card, beo_card, b4c_card, in718_card):
        card = build()
        path = CARD_DIR / f"{card['id']}.toml"
        path.write_text(writer.dumps(card, header=header), encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
