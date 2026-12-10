"""A synthetic two-group test library for design-level solver tests (Phase 3a).

THESE ARE NOT PHYSICS DATA. They are illustrative magnitudes for a fast UN core with a BeO
reflector and B4C drums, chosen only so the solver has something realistic-looking to chew on.
The fuel's νΣ_f is scaled so that k = 1 at θ = 90° on the reference design (k scales exactly with a
common factor on νΣ_f), which puts the critical angle inside [0°, 180°]. Real constants come from
tools/generate_xs.py (Phase 3b).
"""

from __future__ import annotations

import numpy as np
import pytest

from reactorcore.model.scenario import Scenario
from reactorcore.neutronics.model import CoreNeutronics
from reactorcore.neutronics.xs import GroupXS
from reactorcore.neutronics.xslib import XS_FIELDS, MaterialXSTable, XSLibrary

T_GRID = np.array([300.0, 900.0, 1500.0])
GROUP_EDGES = np.array([2.0e7, 1.0e5, 1.0e-5])  # eV: fast / slow
ENRICHMENT_GRID = np.array([0.05, 0.95])


def _medium(
    D: tuple[float, float],
    sa: tuple[float, float],
    s11: float,
    s12: float,
    s22: float,
    nsf: tuple[float, float] = (0.0, 0.0),
) -> GroupXS:
    return GroupXS.from_absorption(
        list(sa),
        [[s11, s12], [0.0, s22]],
        list(D),
        list(nsf),
        [1.0, 0.0] if any(nsf) else None,
        kappa_per_nu=200e6 * 1.602176634e-19 / 2.45,
    )


def _table(
    material: str, media: list[GroupXS], density: float, fuel: bool = False
) -> MaterialXSTable:
    one = {name: np.stack([getattr(m, name) for m in media])[None, ...] for name in XS_FIELDS}
    # fuel: the same constants at both ends of a wide enrichment grid, so any design enrichment
    # in it interpolates to them
    data = {n: np.concatenate([a, a]) for n, a in one.items()} if fuel else one
    return MaterialXSTable(
        material, T_GRID, ENRICHMENT_GRID if fuel else None, data, density, "test"
    )


def build_test_library(fuel_scale: float = 1.0) -> XSLibrary:
    # fuel: Doppler raises the absorption of both groups with √T
    fuel = [
        _medium(
            (0.0085, 0.006),
            (1.8 * (1 + 0.02 * (np.sqrt(T / 300) - 1)), 20.0 * (1 + 0.05 * (np.sqrt(T / 300) - 1))),
            40.0,
            0.25,
            30.0,
            (2.6 * fuel_scale, 32.0 * fuel_scale),
        )
        for T in T_GRID
    ]
    sic = [_medium((0.014, 0.010), (0.08, 0.6), 22.0, 0.35, 30.0) for _ in T_GRID]
    beo = [_medium((0.013, 0.005), (0.004, 0.06), 24.0, 1.1, 60.0) for _ in T_GRID]
    b4c = [_medium((0.012, 0.008), (6.0, 400.0), 25.0, 0.6, 20.0) for _ in T_GRID]
    tables = {
        "un": _table("un", fuel, 14300.0, fuel=True),
        "sic": _table("sic", sic, 3210.0),
        "beo": _table("beo", beo, 3010.0),
        "b4c": _table("b4c", b4c, 2520.0),
    }
    return XSLibrary(
        "test-2g", GROUP_EDGES, tables, {"placeholder": True, "source": "synthetic test data"}
    )


@pytest.fixture(scope="session")
def test_library(reference_scenario: Scenario) -> XSLibrary:
    """The synthetic library, calibrated to k = 1 at θ = 90° on the reference design at 900 K."""
    raw = build_test_library()
    model = CoreNeutronics(reference_scenario.design, raw)
    k90 = model.solve(90.0, model.reference_temperatures(900.0)).k
    return build_test_library(fuel_scale=1.0 / k90)


@pytest.fixture(scope="session")
def reference_neutronics(reference_scenario: Scenario, test_library: XSLibrary) -> CoreNeutronics:
    return CoreNeutronics(reference_scenario.design, test_library)
