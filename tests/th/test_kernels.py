"""The compiled channel kernel must reproduce the numpy local algebra of ChannelFlowSolver."""

from __future__ import annotations

import numpy as np
import pytest

from reactorcore.gas import CaloricallyPerfectGas, air
from reactorcore.th.channel import AxialHeating, ChannelFlowSolver, ChannelInlet
from reactorcore.th.correlations import (
    ColebrookFriction,
    ConstantFriction,
    FrictionModel,
    GnielinskiHeatTransfer,
    NoFriction,
    SmoothTubeFriction,
)
from reactorcore.th.kernels import ChannelKernel

FRICTIONS: list[FrictionModel] = [
    SmoothTubeFriction(),
    SmoothTubeFriction(smooth_transition=True),
    ColebrookFriction(2e-3),
    NoFriction(),
    ConstantFriction(0.02),
]


def _case(n: int = 40) -> tuple[ChannelInlet, AxialHeating]:
    """Channels spanning laminar, transition and turbulent flow, cold and hot (both NASA ranges)."""
    rng = np.random.default_rng(0)
    d = rng.uniform(2e-3, 8e-3, n)
    G = np.geomspace(0.3, 400.0, n)  # Re from ~50 to ~1e5
    T = rng.uniform(300.0, 1400.0, n)
    p = rng.uniform(2e5, 6e6, n)
    z = np.linspace(0.0, 1.0, 11)
    mdot = G * np.pi * d**2 / 4
    dT = rng.uniform(50.0, 500.0, n)  # bulk heating over the channel [K]
    q = np.outer(mdot * 1100.0 * dT / 0.6, np.sin(np.pi * (z + 0.05) / 1.1))
    return ChannelInlet(T=T, p=p, G=G, d=d), AxialHeating(z, q)


@pytest.mark.parametrize("friction", FRICTIONS, ids=lambda f: type(f).__name__)
@pytest.mark.parametrize("shape", ["1d", "2d"])
def test_kernel_matches_numpy(friction: FrictionModel, shape: str) -> None:
    inlet, heating = _case()
    fast = ChannelFlowSolver(air(), friction, GnielinskiHeatTransfer())
    slow = ChannelFlowSolver(air(), friction, GnielinskiHeatTransfer())
    slow.kernel = None
    assert fast.kernel is not None
    if shape == "1d":
        z: float | np.ndarray = 0.37
        p = inlet.p * 0.97
    else:
        z = np.linspace(0.0, 1.0, 7)
        p = inlet.p[:, None] * np.linspace(1.0, 0.9, 7)
    a = fast._local(z, p, fast._context(inlet, heating))
    b = slow._local(z, p, slow._context(inlet, heating))
    assert a.keys() == b.keys()
    assert all(np.all(np.isfinite(v)) for v in b.values())
    for key in a:
        np.testing.assert_allclose(a[key], b[key], rtol=1e-11, atol=0.0, err_msg=key)


def test_smooth_transition_flag_reaches_the_kernel() -> None:
    plain = ChannelKernel.build(air(), SmoothTubeFriction(), GnielinskiHeatTransfer(), 8)
    smooth = ChannelKernel.build(air(), SmoothTubeFriction(True), GnielinskiHeatTransfer(True), 8)
    assert plain is not None and smooth is not None
    assert plain.params.smooth_friction != smooth.params.smooth_friction


def test_unsupported_models_fall_back_to_numpy() -> None:
    assert ChannelKernel.build(CaloricallyPerfectGas(), NoFriction(), None, 8) is None

    class Custom(SmoothTubeFriction):
        pass

    assert ChannelKernel.build(air(), Custom(), GnielinskiHeatTransfer(), 8) is None
    solver = ChannelFlowSolver(CaloricallyPerfectGas(), NoFriction())
    assert solver.kernel is None
