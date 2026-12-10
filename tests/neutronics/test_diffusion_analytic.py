"""Phase 3a: the diffusion solver against analytic and semi-analytic eigenvalues."""

from __future__ import annotations

import math

import numpy as np
import pytest

from reactorcore.geometry.mesh import Coordinates, StructuredMesh
from reactorcore.neutronics.diffusion import BoundaryConditions, BoundaryKind
from reactorcore.neutronics.eigen import EigenSolver
from reactorcore.neutronics.xs import GroupXS
from tests.neutronics.analytic import (
    J01,
    k_one_group,
    k_two_group,
    marshak_slab_buckling,
    reflected_slab_one_group,
    reflected_slab_two_group,
)

# One-group test medium (SI): D [m], Σ_a and νΣ_f [1/m]
D, SA, NSF = 0.012, 2.0, 2.5
ONE = GroupXS.from_absorption(SA, [[0.0]], D, NSF)


def solve_1d(
    xs: GroupXS,
    length: float,
    n: int,
    coords: Coordinates,
    outer: BoundaryKind = "zero_flux",
    inner: BoundaryKind = "reflective",
) -> float:
    mesh = StructuredMesh.uniform(length, n, coordinates=coords)
    sol = EigenSolver(
        mesh, xs.broadcast_to(mesh.shape), BoundaryConditions.one_dimensional(outer, inner)
    ).solve(tol_k=1e-12, tol_source=1e-10)
    assert sol.converged
    return sol.k


@pytest.mark.parametrize(
    ("coords", "length", "B"),
    [
        ("cartesian", 0.3, math.pi / (2 * 0.3)),  # half-slab, reflective centre
        ("cylindrical", 0.3, J01 / 0.3),
        ("spherical", 0.3, math.pi / 0.3),
    ],
)
def test_one_group_bare_second_order(coords: Coordinates, length: float, B: float) -> None:
    """k → analytic with second-order convergence (error ratio ≈ 4 per mesh doubling)."""
    exact = k_one_group(NSF, SA, D, B * B)
    errors = [abs(solve_1d(ONE, length, n, coords) - exact) for n in (20, 40, 80)]
    assert errors[-1] < 5e-5
    orders = [math.log2(errors[i] / errors[i + 1]) for i in range(2)]
    assert orders == pytest.approx([2.0, 2.0], abs=0.15)
    # Richardson extrapolation from the two finest meshes recovers the exact k much better
    k40, k80 = (solve_1d(ONE, length, n, coords) for n in (40, 80))
    assert abs((4 * k80 - k40) / 3 - exact) < errors[-1] / 20


def test_finite_cylinder_rz() -> None:
    R, H = 0.3, 0.5
    exact = k_one_group(NSF, SA, D, (J01 / R) ** 2 + (math.pi / H) ** 2)
    results = []
    for n in (16, 32, 64):
        mesh = StructuredMesh.uniform(R, n, H, n)
        bc = BoundaryConditions(
            r_min="reflective", r_max="zero_flux", z_min="zero_flux", z_max="zero_flux"
        )
        sol = EigenSolver(mesh, ONE.broadcast_to(mesh.shape), bc).solve(
            tol_k=1e-12, tol_source=1e-10
        )
        results.append(abs(sol.k - exact))
    assert results[-1] < 5e-5
    assert math.log2(results[1] / results[2]) == pytest.approx(2.0, abs=0.15)


def test_marshak_vacuum_slab() -> None:
    a = 0.3
    B = marshak_slab_buckling(a, D)
    exact = k_one_group(NSF, SA, D, B * B)
    k = solve_1d(ONE, a, 160, "cartesian", outer="vacuum")
    assert k == pytest.approx(exact, abs=5e-6)
    # Marshak extrapolates by about 2D: B ≈ π/(2(a + 2D))
    assert pytest.approx(math.pi / (2 * (a + 2 * D)), rel=2e-3) == B


TWO = {"D1": 0.015, "D2": 0.004, "sr1": 1.5, "sa2": 6.0, "s12": 1.2, "nsf1": 0.6, "nsf2": 9.0}


def two_group_xs(p: dict[str, float]) -> GroupXS:
    sa1 = p["sr1"] - p["s12"]
    return GroupXS.from_absorption(
        [sa1, p["sa2"]],
        [[0.0, p["s12"]], [0.0, 0.0]],
        [p["D1"], p["D2"]],
        [p.get("nsf1", 0.0), p.get("nsf2", 0.0)],
    )


def test_two_group_bare_slab() -> None:
    a = 0.25
    B = math.pi / (2 * a)
    exact = k_two_group(
        (TWO["D1"], TWO["D2"]),
        TWO["sr1"],
        TWO["sa2"],
        TWO["s12"],
        (TWO["nsf1"], TWO["nsf2"]),
        B * B,
    )
    ks = [solve_1d(two_group_xs(TWO), a, n, "cartesian") for n in (40, 80)]
    richardson = (4 * ks[1] - ks[0]) / 3
    assert richardson == pytest.approx(exact, abs=2e-7)


def test_one_group_reflected_slab() -> None:
    a, b = 0.2, 0.15
    refl = (0.008, 0.5)
    exact = reflected_slab_one_group(a, b, (D, SA, NSF), refl)
    for n_core, n_refl, tol in ((80, 60, 3e-5), (160, 120, 8e-6)):
        mesh = StructuredMesh(
            np.concatenate([np.linspace(0, a, n_core + 1), np.linspace(a, a + b, n_refl + 1)[1:]]),
            np.array([0.0, 1.0]),
            "cartesian",
        )
        core = mesh.r_centres < a
        xs = GroupXS.stack(
            np.where(core, 0, 1)[None, :], [ONE, GroupXS.from_absorption(refl[1], [[0.0]], refl[0])]
        )
        k = (
            EigenSolver(mesh, xs, BoundaryConditions.one_dimensional("zero_flux"))
            .solve(tol_k=1e-12, tol_source=1e-10)
            .k
        )
        assert k == pytest.approx(exact, abs=tol)
    # the reflector saves neutrons: k is above the bare value of the same core
    assert exact > k_one_group(NSF, SA, D, (math.pi / (2 * a)) ** 2)


def test_two_group_reflected_slab() -> None:
    a, b = 0.2, 0.15
    refl = {"D1": 0.012, "D2": 0.006, "sr1": 0.9, "sa2": 0.3, "s12": 0.85}
    exact = reflected_slab_two_group(a, b, TWO, refl)
    ks = []
    for n in (40, 80):
        mesh = StructuredMesh(
            np.concatenate(
                [np.linspace(0, a, 2 * n + 1), np.linspace(a, a + b, int(1.5 * n) + 1)[1:]]
            ),
            np.array([0.0, 1.0]),
            "cartesian",
        )
        idx = np.where(mesh.r_centres < a, 0, 1)[None, :]
        xs = GroupXS.stack(idx, [two_group_xs(TWO), two_group_xs(refl)])
        ks.append(
            EigenSolver(mesh, xs, BoundaryConditions.one_dimensional("zero_flux"))
            .solve(tol_k=1e-12, tol_source=1e-10)
            .k
        )
    assert abs(ks[1] - exact) < abs(ks[0] - exact) / 3  # converging at about second order
    assert (4 * ks[1] - ks[0]) / 3 == pytest.approx(exact, abs=2e-6)


def test_infinite_medium_with_upscatter() -> None:
    """All-reflective box = infinite medium: k∞ is the largest eigenvalue of M⁻¹F."""
    sa = np.array([0.1, 0.8, 5.0])
    ss = np.array([[2.0, 0.4, 0.05], [0.0, 3.0, 0.9], [0.0, 0.3, 6.0]])  # [from, to]; 3→2 upscatter
    nsf = np.array([0.15, 1.0, 9.0])
    chi = np.array([0.9, 0.1, 0.0])
    xs = GroupXS.from_absorption(sa, ss, [0.02, 0.01, 0.005], nsf, chi)
    assert xs.has_upscatter
    M = np.diag(xs.sigma_removal) - (ss - np.diag(np.diag(ss))).T
    k_inf = float(np.max(np.real(np.linalg.eigvals(np.linalg.solve(M, np.outer(chi, nsf))))))
    mesh = StructuredMesh.uniform(0.2, 4, 0.2, 3, "cartesian")
    bc = BoundaryConditions("reflective", "reflective", "reflective", "reflective")
    sol = EigenSolver(mesh, xs.broadcast_to(mesh.shape), bc).solve(tol_k=1e-12, tol_source=1e-10)
    assert sol.k == pytest.approx(k_inf, rel=1e-9)


def test_flux_positive_and_symmetric() -> None:
    """A core symmetric about its mid-plane gives a symmetric, positive flux."""
    mesh = StructuredMesh.uniform(0.3, 20, 0.6, 30)
    sol = EigenSolver(mesh, ONE.broadcast_to(mesh.shape)).solve()
    phi = sol.flux[0]
    assert np.all(phi > 0)
    assert np.allclose(phi, phi[::-1, :], rtol=1e-6)
    assert np.argmax(phi[:, 0]) in (14, 15)
