"""The short chain and the per-cell Bateman solve against analytic solutions."""

from __future__ import annotations

import numpy as np
import pytest

from reactorcore.depletion.bateman import CellDepletion
from reactorcore.depletion.chain import ShortChain

LN2 = np.log(2.0)


@pytest.fixture(scope="module")
def chain() -> ShortChain:
    return ShortChain.bundled()


def test_the_bundled_chain_is_sourced(chain: ShortChain) -> None:
    assert "ENDF/B-VIII.0" in chain.source
    assert chain.nuclides[:2] == ("U235", "U238")
    assert chain.decay_constant("Xe135") == pytest.approx(LN2 / 32904.0)
    assert chain.decay_constant("Sm149") == 0.0
    assert chain.yields("U235")["I135"] == pytest.approx(0.0629, abs=2e-4)


def _rates(chain: ShortChain, **sig: tuple[float, float, float]) -> np.ndarray:
    """One-group rates (absorption, fission, capture) [1/s] per nuclide, one cell."""
    r = np.zeros((1, len(chain.nuclides), 3))
    for name, v in sig.items():
        r[0, chain.index(name)] = v
    return r


def test_u235_burns_exponentially(chain: ShortChain) -> None:
    ra = 1e-9
    rates = _rates(chain, U235=(ra, 0.8 * ra, 0.2 * ra))
    N0 = np.zeros((1, len(chain.nuclides)))
    N0[0, chain.index("U235")] = 1e27
    t = np.array([0.0, 1e5, 2e5])
    N = CellDepletion(chain).solve(N0, rates, t)
    assert N[:, 0, chain.index("U235")] == pytest.approx(1e27 * np.exp(-ra * t), rel=1e-10)


def test_iodine_and_xenon_follow_the_analytic_solution(chain: ShortChain) -> None:
    """Constant fission rate F, no absorption in I or Xe: textbook two-member chain."""
    rf = 1e-12
    rates = _rates(chain, U235=(0.0, rf, 0.0))  # fission without burn-up: F constant
    N0 = np.zeros((1, len(chain.nuclides)))
    N0[0, chain.index("U235")] = 1e27
    F = 1e27 * rf
    t = np.linspace(0.0, 48 * 3600.0, 7)
    N = CellDepletion(chain).solve(N0, rates, t)
    y = chain.yields("U235")
    lI, lX = chain.decay_constant("I135"), chain.decay_constant("Xe135")
    bI = chain.decay_branching("I135", "Xe135")
    iodine = y["I135"] * F / lI * (1 - np.exp(-lI * t))
    X = (y["Xe135"] + bI * y["I135"]) * F / lX * (1 - np.exp(-lX * t)) + bI * y["I135"] * F / (
        lX - lI
    ) * (np.exp(-lX * t) - np.exp(-lI * t))
    assert N[:, 0, chain.index("I135")] == pytest.approx(iodine, rel=1e-8)
    assert N[1:, 0, chain.index("Xe135")] == pytest.approx(X[1:], rel=1e-8)


def test_u238_capture_breeds_neptunium_then_plutonium(chain: ShortChain) -> None:
    rc = 1e-10
    rates = _rates(chain, U238=(rc, 0.0, rc))
    N0 = np.zeros((1, len(chain.nuclides)))
    N0[0, chain.index("U238")] = 1e28
    N = CellDepletion(chain).solve(N0, rates, np.array([0.0, 48 * 3600.0]))
    end = N[-1, 0]
    assert end[chain.index("Np239")] > end[chain.index("Pu239")] > 0.0
    total = sum(end[chain.index(n)] for n in ("U238", "U239", "Np239", "Pu239"))
    assert total == pytest.approx(1e28, rel=1e-10)  # capture conserves heavy atoms here


def test_the_batched_exponential_matches_scipy() -> None:
    from scipy.linalg import expm

    from reactorcore.depletion.bateman import expm_batched

    rng = np.random.default_rng(3)
    A = rng.normal(size=(50, 10, 10)) * np.logspace(-3, 2, 50)[:, None, None]
    ref = np.stack([expm(a) for a in A])
    assert np.allclose(expm_batched(A), ref, rtol=1e-11, atol=1e-13 * np.abs(ref).max())
    assert np.allclose(expm_batched(np.zeros((2, 3, 3))), np.eye(3))
