"""Per-cell Bateman equations of the short chain at constant one-group reaction rates.

dN/dt = A N, with for each tracked nuclide i (rates per atom, [1/s]):

* loss: A[i, i] = −λ_i − R_a,i (decay and absorption),
* decay: A[j, i] += λ_i b_ij,
* capture: A[j, i] += R_c,i c_ij ((n,γ) product, e.g. U-238 → U-239),
* fission: A[j, i] += R_f,i y_ij (effective fission yields).

The rates are held constant over the mission (the flux is the coupled state's, at constant
power). Over 48 h the fissile inventory changes by well under 0.1 %, so the flux would change by
less than that. N(t) = exp(A Δt)^k N₀ on each step, for all cells at once (:func:`expm_batched`).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from reactorcore.depletion.chain import ShortChain

FloatArray = npt.NDArray[np.float64]

# Higham (2005), "The scaling and squaring method for the matrix exponential revisited",
# SIAM J. Matrix Anal. Appl. 26(4): [13/13] Padé coefficients and θ13.
_B13 = (
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
)
_THETA13 = 5.371920351148152


def expm_batched(A: FloatArray) -> FloatArray:
    """exp(A) of a stack of square matrices (..., n, n): scaling and squaring with the [13/13]
    Padé approximant (Higham 2005), one common scaling for the whole stack, all in batched
    LAPACK calls. scipy.linalg.expm handles one matrix at a time, about 100x slower here."""
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[-1]
    norm = float(np.abs(A).sum(axis=-2).max()) if A.size else 0.0  # max 1-norm
    s = max(0, int(np.ceil(np.log2(norm / _THETA13)))) if norm > _THETA13 else 0
    X = A / 2.0**s
    eye = np.broadcast_to(np.eye(n), X.shape)
    X2 = X @ X
    X4 = X2 @ X2
    X6 = X4 @ X2
    b = _B13
    U = X @ (
        X6 @ (b[13] * X6 + b[11] * X4 + b[9] * X2) + b[7] * X6 + b[5] * X4 + b[3] * X2 + b[1] * eye
    )
    V = X6 @ (b[12] * X6 + b[10] * X4 + b[8] * X2) + b[6] * X6 + b[4] * X4 + b[2] * X2 + b[0] * eye
    R = np.linalg.solve(V - U, V + U)
    for _ in range(s):
        R = R @ R
    return np.asarray(R, dtype=np.float64)


class CellDepletion:
    """Solves the short chain in many cells at once."""

    def __init__(self, chain: ShortChain) -> None:
        self.chain = chain
        n = len(chain.nuclides)
        self._decay = np.zeros((n, n))
        for i, parent in enumerate(chain.nuclides):
            lam = chain.decay_constant(parent)
            self._decay[i, i] -= lam
            for daughter, b in chain.decay[parent].items():
                self._decay[chain.index(daughter), i] += lam * b
        self._capture = np.zeros((n, n))  # [j, i]: product j per capture in i
        for i, parent in enumerate(chain.nuclides):
            for product, c in chain.capture[parent].items():
                self._capture[chain.index(product), i] += c
        self._yield = np.zeros((n, n))  # [j, i]: atoms of j per fission of i
        for i, fissile in enumerate(chain.nuclides):
            for j, y in enumerate(chain.yields(fissile).values()):
                self._yield[j, i] = y

    def matrices(self, rates: FloatArray) -> FloatArray:
        """A for each cell. ``rates``: (cells, nuclides, 3) = (absorption, fission, capture)."""
        Ra, Rf, Rc = rates[..., 0], rates[..., 1], rates[..., 2]
        n = len(self.chain.nuclides)
        A = np.broadcast_to(self._decay, (rates.shape[0], n, n)).copy()
        idx = np.arange(n)
        A[:, idx, idx] -= Ra
        A += self._capture[None, :, :] * Rc[:, None, :]
        A += self._yield[None, :, :] * Rf[:, None, :]
        return A

    def solve(self, N0: FloatArray, rates: FloatArray, times_s: FloatArray) -> FloatArray:
        """N at ``times_s`` (starting at 0): shape (times, cells, nuclides)."""
        t = np.asarray(times_s, dtype=np.float64)
        if t[0] != 0.0 or np.any(np.diff(t) < 0):
            raise ValueError("times must start at 0 and increase")
        A = self.matrices(rates)
        out = np.empty((t.size, *N0.shape))
        out[0] = N0
        N = N0.copy()
        cache: dict[float, FloatArray] = {}
        for k in range(1, t.size):
            dt = float(t[k] - t[k - 1])
            key = round(dt, 6)
            if key not in cache:
                cache[key] = expm_batched(A * dt)
            N = np.einsum("cij,cj->ci", cache[key], N)
            out[k] = N
        return out
