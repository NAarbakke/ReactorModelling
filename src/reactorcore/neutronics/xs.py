"""Macroscopic multigroup cross sections and volume-fraction mixing.

Units are SI: every Σ in 1/m, κΣ_f in J/m (energy per fission × Σ_f). Groups are numbered from the
highest energy (g = 0) down. The scattering matrix is ``sigma_s[..., g_from, g_to]`` (P0).

Mixing rules (spec "Cross sections"):

* Reaction cross sections (Σ_t, Σ_tr, Σ_s, νΣ_f, κΣ_f) mix linearly in volume fraction:
  Σ_mix = Σ_i f_i Σ_i. Void (air) has Σ = 0 and simply carries no weight.
* D = 1/(3 Σ_tr) is computed **after** mixing Σ_tr. D is never averaged.
* χ mixes weighted by each material's fission neutron production Σ_g νΣ_f.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from reactorcore.errors import InputError

__all__ = ["GroupXS"]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class GroupXS:
    """Macroscopic group constants of one medium, or of every cell of a mesh.

    Every array has the same leading shape ``S`` (``()`` for one medium, ``(nz, nr)`` for a mesh)
    followed by the group axis (and a second group axis for ``sigma_s``).

    Attributes
    ----------
    sigma_t : ndarray, shape S + (G,)
        Total cross section [1/m].
    sigma_tr : ndarray, shape S + (G,)
        Transport cross section [1/m]; sets D = 1/(3 Σ_tr).
    sigma_s : ndarray, shape S + (G, G)
        P0 scattering matrix [1/m], ``[from, to]``.
    nu_sigma_f : ndarray, shape S + (G,)
        Fission neutron production [1/m].
    kappa_sigma_f : ndarray, shape S + (G,)
        Fission energy production [J/m].
    chi : ndarray, shape S + (G,)
        Fission spectrum (sums to 1 where there is fission, else all zero).
    """

    sigma_t: FloatArray
    sigma_tr: FloatArray
    sigma_s: FloatArray
    nu_sigma_f: FloatArray
    kappa_sigma_f: FloatArray
    chi: FloatArray

    def __post_init__(self) -> None:
        names = ("sigma_t", "sigma_tr", "nu_sigma_f", "kappa_sigma_f", "chi")
        for name in (*names, "sigma_s"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        G = self.sigma_t.shape[-1]
        lead = self.sigma_t.shape[:-1]
        for name in names:
            if getattr(self, name).shape != (*lead, G):
                raise InputError(
                    f"GroupXS.{name} has shape {getattr(self, name).shape}, expected {(*lead, G)}"
                )
        if self.sigma_s.shape != (*lead, G, G):
            raise InputError(
                f"GroupXS.sigma_s has shape {self.sigma_s.shape}, expected {(*lead, G, G)}"
            )

    # --- constructors -----------------------------------------------------------------------
    @classmethod
    def void(cls, n_groups: int) -> GroupXS:
        """A medium with no interactions (vacuum, or air to a very good approximation)."""
        z = np.zeros(n_groups)
        return cls(z, z, np.zeros((n_groups, n_groups)), z, z, z)

    @classmethod
    def from_absorption(
        cls,
        sigma_a: npt.ArrayLike,
        sigma_s: npt.ArrayLike,
        D: npt.ArrayLike,
        nu_sigma_f: npt.ArrayLike | None = None,
        chi: npt.ArrayLike | None = None,
        kappa_per_nu: float = 0.0,
    ) -> GroupXS:
        """Build from textbook diffusion constants (D, Σ_a, Σ_s matrix); used by analytic tests.

        Σ_t = Σ_a + Σ_g' Σ_s[g, g'] and Σ_tr = 1/(3D). ``kappa_per_nu`` gives κΣ_f = κ/ν · νΣ_f.
        """
        sa = np.atleast_1d(np.asarray(sigma_a, dtype=np.float64))
        G = sa.size
        ss = np.asarray(sigma_s, dtype=np.float64).reshape(G, G)
        nsf = (
            np.zeros(G)
            if nu_sigma_f is None
            else np.atleast_1d(np.asarray(nu_sigma_f, dtype=np.float64))
        )
        ch = np.zeros(G) if chi is None else np.atleast_1d(np.asarray(chi, dtype=np.float64))
        if nu_sigma_f is not None and chi is None:
            ch = np.zeros(G)
            ch[0] = 1.0
        sigma_tr = 1.0 / (3.0 * np.atleast_1d(np.asarray(D, dtype=np.float64)))
        return cls(sa + ss.sum(axis=1), sigma_tr, ss, nsf, kappa_per_nu * nsf, ch)

    # --- derived quantities -----------------------------------------------------------------
    @property
    def n_groups(self) -> int:
        return int(self.sigma_t.shape[-1])

    @property
    def D(self) -> FloatArray:
        """Diffusion coefficient 1/(3 Σ_tr) [m]; infinite where Σ_tr = 0 (void)."""
        with np.errstate(divide="ignore"):
            return np.asarray(1.0 / (3.0 * self.sigma_tr), dtype=np.float64)

    @property
    def sigma_a(self) -> FloatArray:
        """Absorption Σ_t − Σ_g' Σ_s[g, g'] [1/m]."""
        return np.asarray(self.sigma_t - self.sigma_s.sum(axis=-1), dtype=np.float64)

    @property
    def sigma_removal(self) -> FloatArray:
        """Removal from the group: Σ_t − Σ_s[g, g] [1/m]."""
        self_scatter = np.diagonal(self.sigma_s, axis1=-2, axis2=-1)
        return np.asarray(self.sigma_t - self_scatter, dtype=np.float64)

    @property
    def has_upscatter(self) -> bool:
        """True if any Σ_s[g_from, g_to] with g_to < g_from is non-zero."""
        G = self.n_groups
        lower = np.tril(np.ones((G, G), dtype=bool), k=-1)
        return bool(np.any(self.sigma_s[..., lower] > 0.0))

    # --- algebra ----------------------------------------------------------------------------
    def scaled(self, factor: npt.ArrayLike) -> GroupXS:
        """Every Σ multiplied by ``factor`` (e.g. a density ratio); χ unchanged."""
        f = np.asarray(factor, dtype=np.float64)
        fg = f[..., None]
        return GroupXS(
            self.sigma_t * fg,
            self.sigma_tr * fg,
            self.sigma_s * fg[..., None],
            self.nu_sigma_f * fg,
            self.kappa_sigma_f * fg,
            np.broadcast_to(self.chi, self.sigma_t.shape).copy(),
        )

    @staticmethod
    def mix(parts: Sequence[tuple[GroupXS, npt.ArrayLike]]) -> GroupXS:
        """Volume-fraction mix Σ_i f_i Σ_i of media (fractions may be per-cell arrays).

        Fractions need not sum to one: the remainder is void.
        """
        if not parts:
            raise InputError("GroupXS.mix needs at least one part")
        total: dict[str, FloatArray] = {}
        production = None
        chi_weighted = None
        for xs, frac in parts:
            f = np.asarray(frac, dtype=np.float64)
            fg = f[..., None]
            for name in ("sigma_t", "sigma_tr", "nu_sigma_f", "kappa_sigma_f"):
                term = getattr(xs, name) * fg
                total[name] = term if name not in total else total[name] + term
            term_s = xs.sigma_s * fg[..., None]
            total["sigma_s"] = term_s if "sigma_s" not in total else total["sigma_s"] + term_s
            nu_total = (xs.nu_sigma_f * fg).sum(axis=-1, keepdims=True)
            production = nu_total if production is None else production + nu_total
            cw = xs.chi * nu_total
            chi_weighted = cw if chi_weighted is None else chi_weighted + cw
        assert production is not None and chi_weighted is not None
        with np.errstate(invalid="ignore", divide="ignore"):
            chi = np.where(
                production > 0.0, chi_weighted / np.where(production > 0, production, 1.0), 0.0
            )
        return GroupXS(
            total["sigma_t"],
            total["sigma_tr"],
            total["sigma_s"],
            total["nu_sigma_f"],
            total["kappa_sigma_f"],
            np.broadcast_to(chi, total["sigma_t"].shape).copy(),
        )

    def self_shielded(self, chord: float) -> GroupXS:
        """This absorber as lumps of mean chord ``chord`` [m] smeared into a larger volume.

        Smearing exposes every absorber atom to the full flux; in a solid lump the surface shades
        the inside. The flux in the lump is about 1/(1 + Σ_a·l) of the flux around it (Wigner's
        rational approximation; l = the diameter of a long rod), so Σ_a is reduced by that factor.
        For a black lump this is the surface-limited rate: every neutron that enters is absorbed.
        """
        sa = np.maximum(self.sigma_a, 0.0)
        removed = sa * (1.0 - 1.0 / (1.0 + sa * chord))
        return GroupXS(
            self.sigma_t - removed,
            self.sigma_tr - removed,
            self.sigma_s,
            self.nu_sigma_f,
            self.kappa_sigma_f,
            self.chi,
        )

    def perturbed(self, d_absorption: FloatArray, d_nu_fission: FloatArray) -> GroupXS:
        """This medium with extra absorption and ν-fission [1/m] (same shape as Σ_t), e.g. from
        a change of composition. Absorption adds to Σ_t and Σ_tr (so to the removal and to
        1/(3D)); scattering, χ and κΣ_f are unchanged."""
        return GroupXS(
            self.sigma_t + d_absorption,
            self.sigma_tr + d_absorption,
            self.sigma_s,
            self.nu_sigma_f + d_nu_fission,
            self.kappa_sigma_f,
            self.chi,
        )

    def broadcast_to(self, shape: tuple[int, ...]) -> GroupXS:
        """This medium repeated over an array of cells of the given shape."""
        G = self.n_groups

        def b(a: FloatArray, tail: tuple[int, ...]) -> FloatArray:
            return np.broadcast_to(a, shape + tail).copy()

        return GroupXS(
            b(self.sigma_t, (G,)),
            b(self.sigma_tr, (G,)),
            b(self.sigma_s, (G, G)),
            b(self.nu_sigma_f, (G,)),
            b(self.kappa_sigma_f, (G,)),
            b(self.chi, (G,)),
        )

    @staticmethod
    def stack(cells: FloatArray, media: Sequence[GroupXS]) -> GroupXS:
        """Per-cell XS where ``cells`` holds an index into ``media`` for each cell."""
        idx = np.asarray(cells, dtype=np.intp)

        def take(name: str) -> FloatArray:
            arr = np.stack([getattr(m, name) for m in media])
            return np.asarray(arr[idx], dtype=np.float64)

        return GroupXS(
            *(
                take(n)
                for n in ("sigma_t", "sigma_tr", "sigma_s", "nu_sigma_f", "kappa_sigma_f", "chi")
            )
        )
