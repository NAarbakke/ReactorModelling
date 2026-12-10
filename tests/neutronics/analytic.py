"""Analytic and semi-analytic diffusion eigenvalues used to verify the solver.

All are textbook results for homogeneous regions (e.g. Duderstadt & Hamilton, *Nuclear Reactor
Analysis*, 1976, ch. 5 and 7; Stacey, *Nuclear Reactor Physics*, 2nd ed., ch. 3).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import jn_zeros

J01 = float(jn_zeros(0, 1)[0])  # first zero of J0, 2.404825557695773


def k_one_group(nu_sigma_f: float, sigma_a: float, D: float, B2: float) -> float:
    """Bare homogeneous core, one group: k = νΣ_f / (Σ_a + D B²)."""
    return nu_sigma_f / (sigma_a + D * B2)


def k_two_group(
    D: tuple[float, float],
    sigma_r1: float,
    sigma_a2: float,
    sigma_12: float,
    nsf: tuple[float, float],
    B2: float,
) -> float:
    """Bare homogeneous core, two groups, all fission neutrons born fast, no upscatter."""
    L1 = sigma_r1 + D[0] * B2
    L2 = sigma_a2 + D[1] * B2
    return nsf[0] / L1 + nsf[1] * sigma_12 / (L1 * L2)


def marshak_slab_buckling(half_width: float, D: float) -> float:
    """B for a bare slab with Marshak vacuum faces: cos(Bx) with tan(B a) = 1/(2 D B)."""
    return float(
        brentq(
            lambda B: math.tan(B * half_width) - 1.0 / (2.0 * D * B),
            1e-9,
            (math.pi / 2 - 1e-12) / half_width,
        )
    )


def reflected_slab_one_group(
    a: float, b: float, core: tuple[float, float, float], refl: tuple[float, float]
) -> float:
    """k of a slab core (half-width a) with reflector thickness b, zero flux at the outer face.

    core = (D_c, Σ_a,c, νΣ_f); refl = (D_r, Σ_a,r). Condition: D_c B tan(B a) = D_r κ coth(κ b).
    """
    Dc, sac, nsf = core
    Dr, sar = refl
    kappa = math.sqrt(sar / Dr)
    rhs = Dr * kappa / math.tanh(kappa * b)
    B = brentq(lambda B: Dc * B * math.tan(B * a) - rhs, 1e-9, (math.pi / 2 - 1e-12) / a)
    return k_one_group(nsf, sac, Dc, B * B)


def reflected_slab_two_group(
    a: float,
    b: float,
    core: dict[str, float],
    refl: dict[str, float],
    k_bracket: tuple[float, float] = (0.3, 3.0),
) -> float:
    """k of a two-group reflected slab (zero flux at x = a + b), by the 4x4 interface determinant.

    Core: φ = P cos(μx) (1, s_μ) + Q cosh(νx) (1, s_ν), with μ², −ν² the roots of the two-group
    buckling equation and s = Σ_12/(D_2 B² + Σ_a2). Reflector (no fission): φ_1 = A sinh(κ₁ y),
    φ_2 = C sinh(κ₂ y) + A t sinh(κ₁ y), y = a + b − x, t = Σ_12/(Σ_a2 − D_2 κ₁²).
    Unknowns (P, Q, A, C); flux and current continuity of both groups at x = a.
    """
    D1, D2 = core["D1"], core["D2"]
    r1, a2, s12, f1, f2 = core["sr1"], core["sa2"], core["s12"], core["nsf1"], core["nsf2"]
    E1, E2 = refl["D1"], refl["D2"]
    k1 = math.sqrt(refl["sr1"] / E1)
    k2 = math.sqrt(refl["sa2"] / E2)
    t = refl["s12"] / (refl["sa2"] - E2 * k1 * k1)

    def det(k: float) -> float:
        # (D1 B² + r1 − f1/k)(D2 B² + a2) − f2 s12/k = 0, a quadratic in x = B²
        qa = D1 * D2
        qb = D1 * a2 + D2 * (r1 - f1 / k)
        qc = (r1 - f1 / k) * a2 - f2 * s12 / k
        disc = qb * qb - 4 * qa * qc
        x1 = (-qb + math.sqrt(disc)) / (2 * qa)  # μ² (> 0 near critical)
        x2 = (-qb - math.sqrt(disc)) / (2 * qa)  # −ν²
        mu = math.sqrt(max(x1, 1e-300))
        nu = math.sqrt(-x2)
        s_mu = s12 / (D2 * x1 + a2)
        s_nu = s12 / (D2 * x2 + a2)
        sh1, ch1 = math.sinh(k1 * b), math.cosh(k1 * b)
        sh2, ch2 = math.sinh(k2 * b), math.cosh(k2 * b)
        cm, sm = math.cos(mu * a), math.sin(mu * a)
        cn, sn = math.cosh(nu * a), math.sinh(nu * a)
        # rows: φ1, φ2, D1 φ1', D2 φ2' at x = a (reflector derivative d/dx = −d/dy)
        M = np.array(
            [
                [cm, cn, -sh1, 0.0],
                [s_mu * cm, s_nu * cn, -t * sh1, -sh2],
                [-D1 * mu * sm, D1 * nu * sn, E1 * k1 * ch1, 0.0],
                [-D2 * s_mu * mu * sm, D2 * s_nu * nu * sn, E2 * t * k1 * ch1, E2 * k2 * ch2],
            ]
        )
        return float(np.linalg.det(M))

    ks = np.linspace(*k_bracket, 400)
    vals = [det(k) for k in ks]
    for i in range(len(ks) - 1):
        if np.sign(vals[i]) != np.sign(vals[i + 1]):
            # the fundamental mode is the largest k with a sign change
            last = i
    return float(brentq(det, ks[last], ks[last + 1], xtol=1e-14))
