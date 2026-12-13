"""Mission burnup on the synthetic two-group library."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from reactorcore.coupling.picard import CoupledSolver
from reactorcore.depletion.chain import ShortChain
from reactorcore.depletion.micro import MERGED, MicroXS
from reactorcore.depletion.mission import MissionBurnup
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.scenario import Scenario
from reactorcore.neutronics.xslib import XSLibrary

B = 1e-28


def synthetic_micro(scale: float = 1.0) -> MicroXS:
    """Two groups (fast, thermal), roughly the size of real fast/thermal values."""

    def nuc(a: tuple[float, float], f: tuple[float, float] = (0.0, 0.0), nu: float = 2.45):
        return {
            "absorption": scale * B * np.array(a),
            "fission": scale * B * np.array(f),
            "nu_fission": scale * B * nu * np.array(f),
        }

    regions = {
        MERGED: {
            "U235": nuc((2.0, 50.0), (1.6, 40.0)),
            "U238": nuc((0.3, 2.7), (0.04, 0.0)),
            "U239": nuc((1.0, 20.0)),
            "Np239": nuc((1.0, 30.0)),
            "Pu239": nuc((2.2, 100.0), (1.8, 70.0), 2.9),
            "I135": nuc((0.1, 7.0)),
            "Xe135": nuc((0.5, 2e5)),
            "Nd149": nuc((0.1, 1.0)),
            "Pm149": nuc((0.5, 100.0)),
            "Sm149": nuc((0.5, 4e4)),
        }
    }
    return MicroXS.from_arrays(np.array([2e7, 0.625, 1e-5]), regions)


@pytest.fixture(scope="module")
def setup(reference_scenario: Scenario, test_library: XSLibrary):
    scn = reference_scenario
    solver = CoupledSolver(
        scn.design,
        scn.settings,
        scn.hot_channel_factors,
        MaterialSet.for_design(scn.design),
        test_library,
    )
    state = solver.solve(scn.inlet, scn.demand.P)
    return solver, state, scn


def test_reactivity_falls_over_the_mission(setup) -> None:
    solver, state, scn = setup
    burn = MissionBurnup.for_solver(solver, synthetic_micro(), ShortChain.bundled())
    res = burn.run(state, P=scn.demand.P, duration_s=48 * 3600.0, n_steps=4)
    assert res.times_s[0] == 0.0 and res.times_s[-1] == pytest.approx(48 * 3600.0)
    assert res.delta_rho_pcm[0] == pytest.approx(0.0, abs=1e-6)
    assert res.delta_rho_pcm[-1] < 0.0
    assert res.allowance_pcm == pytest.approx(-min(res.delta_rho_pcm))
    # the parts add up to the whole, to first order
    parts = sum(res.breakdown_pcm.values())
    assert parts == pytest.approx(res.delta_rho_pcm[-1], rel=0.05)
    assert set(res.breakdown_pcm) == {"uranium-235", "U-238 to Pu-239", "xenon", "samarium"}
    # U-235 consumed is proportional to the energy (fluxes scale with power)
    half = MissionBurnup.for_solver(solver, synthetic_micro(), ShortChain.bundled()).run(
        state, P=scn.demand.P / 2, duration_s=48 * 3600.0, n_steps=1
    )
    assert half.u235_consumed_kg == pytest.approx(res.u235_consumed_kg / 2, rel=1e-3)


def test_no_power_means_no_burnup(setup) -> None:
    solver, state, _ = setup
    res = MissionBurnup.for_solver(solver, synthetic_micro(), ShortChain.bundled()).run(
        state, P=0.0, duration_s=3600.0, n_steps=2
    )
    assert np.allclose(res.delta_rho_pcm, 0.0, atol=1e-6)


def test_stronger_absorbers_cost_more_reactivity(setup) -> None:
    solver, state, scn = setup
    chain = ShortChain.bundled()
    weak = MissionBurnup.for_solver(solver, synthetic_micro(), chain).run(
        state, scn.demand.P, 86400.0, 2
    )
    micro = synthetic_micro()
    micro.regions[MERGED]["Xe135"]["absorption"] = (
        micro.regions[MERGED]["Xe135"]["absorption"] * 10.0
    )
    strong = MissionBurnup.for_solver(solver, micro, chain).run(state, scn.demand.P, 86400.0, 2)
    assert strong.breakdown_pcm["xenon"] < weak.breakdown_pcm["xenon"] < 0.0
    _ = dataclasses
