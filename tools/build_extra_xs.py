"""Build 8-group constants for water and the shaft alloy from ENDF/B-VIII.0, without OpenMC.

The bundled OpenMC library holds only the materials of the dry core. This tool adds the
non-fissile materials it lacks, from the same nuclear data (the HDF5 files that
``tools/get_nuclear_data.sh`` downloads; only the nuclides in ``MATERIALS`` are needed)::

    python tools/build_extra_xs.py nuclear_data/endfb-viii.0-hdf5/neutron        # needs h5py

and writes ``src/reactorcore/data/xs/<library>_extra.{npz,toml}``.

Method: neutrons with energies drawn in each group collide once with each nuclide. Energies follow
a fission spectrum joined to 1/E and a Maxwellian, divided by Σ_t + 1/l (narrow-resonance
self-shielding in a body of mean chord l). Elastic scattering uses the evaluated angular
distributions, with a moving target below 4 eV; inelastic levels are isotropic in the centre of
mass; continuum neutrons follow an evaporation spectrum. Hydrogen below 4 eV uses the evaluated
bound cross section of H in H2O with free-proton kinematics. Σ_tr is the out-scatter P1 form, as in
the OpenMC library.

``--check`` rebuilds BeO and SiC the same way and prints them against the OpenMC library.
"""

from __future__ import annotations

import argparse
import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import h5py
import numpy as np

from reactorcore.io import XSLibraryWriter
from reactorcore.neutronics.xslib import XS_FIELDS, MaterialXSTable, XSLibrary

ROOT = Path(__file__).resolve().parents[1]
AVOGADRO = 6.02214076e23
K_B = 8.617333262e-5  # eV/K
THERMAL_CUTOFF = 4.0  # eV: target motion matters below this
MEV = 1.0e6


@dataclass(frozen=True)
class Recipe:
    """Atoms per formula unit, density [kg/m³], temperatures [K] and mean chord [m]."""

    atoms: dict[str, float]
    density: float
    temperatures: tuple[float, ...]
    chord: float
    bound_hydrogen: bool = False


def _natural(amount: float, isotopes: dict[str, float]) -> dict[str, float]:
    return {n: amount * a for n, a in isotopes.items()}


FE = {"Fe54": 0.05845, "Fe56": 0.91754, "Fe57": 0.02119, "Fe58": 0.00282}
CR = {"Cr50": 0.04345, "Cr52": 0.83789, "Cr53": 0.09501, "Cr54": 0.02365}
NI = {"Ni58": 0.68077, "Ni60": 0.26223, "Ni61": 0.011399, "Ni62": 0.036346, "Ni64": 0.009255}
MO = {"Mo92": 0.14649, "Mo94": 0.09187, "Mo95": 0.15873, "Mo96": 0.16673, "Mo97": 0.09582,
      "Mo98": 0.24292, "Mo100": 0.09744}  # fmt: skip
SI = {"Si28": 0.92223, "Si29": 0.04685, "Si30": 0.03092}
C = {"C12": 0.9893, "C13": 0.0107}

MATERIALS = {
    "water": Recipe({"H1": 2.0, "O16": 1.0}, 998.2, (293.6,), 0.003, bound_hydrogen=True),
    # Same atom ratios as the card in718: Ni105Cr43Fe42Nb6Mo4 (Ti and Al counted as iron).
    "in718": Recipe(
        {**_natural(105, NI), **_natural(43, CR), **_natural(42, FE), "Nb93": 6.0,
         **_natural(4, MO)},
        8190.0, (293.6, 600.0, 900.0, 1200.0), 0.05,
    ),
}  # fmt: skip
CHECKS = {
    "beo": Recipe({"Be9": 1.0, "O16": 1.0}, 3010.0, (600.0,), 0.15),
    "sic": Recipe({**_natural(1.0, SI), **_natural(1.0, C)}, 3216.0, (600.0,), 0.005),
}


class Nuclide:
    """Pointwise cross sections [barn] and elastic angular distribution of one nuclide."""

    #: Neutrons out of the reactions that emit any (others only absorb).
    YIELD: ClassVar = {2: 1, 16: 2, 17: 3, 22: 1, 28: 1, 91: 1, **dict.fromkeys(range(51, 91), 1)}

    def __init__(self, path: Path, temperature: float) -> None:
        with h5py.File(path) as f:
            g = f[path.stem]
            self.A = float(g.attrs["atomic_weight_ratio"])
            labels = {float(k[:-1]): k for k in g["energy"]}
            T = min(labels, key=lambda t: abs(t - temperature))
            if abs(T - temperature) > 10.0:
                raise ValueError(f"{path.name}: no data near {temperature} K")
            label = labels[T]
            self.E = g[f"energy/{label}"][()]
            self.reactions: dict[int, tuple[float, np.ndarray]] = {}
            self.threshold: dict[int, float] = {}
            self.sigma_t = np.zeros_like(self.E)
            for name, rx in g["reactions"].items():
                mt = int(name.split("_")[1])
                if rx.attrs.get("redundant", 0) or mt > 117 or (17 < mt < 22):
                    continue
                xs = rx[f"{label}/xs"]
                full = np.zeros_like(self.E)
                i = int(xs.attrs.get("threshold_idx", 0))
                full[i : i + xs.size] = xs[()]
                self.sigma_t += full
                if mt in self.YIELD:
                    self.reactions[mt] = (float(rx.attrs["Q_value"]), full)
                    self.threshold[mt] = float(self.E[i])
            angle = g["reactions/reaction_002/product_0/distribution_0/angle"]
            mu = angle["mu"]
            table, starts = mu[()], [*list(mu.attrs["offsets"]), mu.shape[1]]
            self.angle_E = angle["energy"][()]
            self.angle = [table[:, a:b] for a, b in itertools.pairwise(starts)]

    def xs(self, mt: int, E: np.ndarray) -> np.ndarray:
        return np.interp(E, self.E, self.reactions[mt][1])

    def total(self, E: np.ndarray) -> np.ndarray:
        return np.interp(E, self.E, self.sigma_t)

    def elastic_mu(self, E: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Centre-of-mass scattering cosines at energies ``E``."""
        hi = np.clip(np.searchsorted(self.angle_E, E), 1, len(self.angle) - 1)
        lo_E, hi_E = self.angle_E[hi - 1], self.angle_E[hi]
        f = np.clip((E - lo_E) / (hi_E - lo_E), 0.0, 1.0)
        pick = np.where(rng.random(E.size) < f, hi, hi - 1)
        out, xi = np.empty(E.size), rng.random(E.size)
        for i in np.unique(pick):
            m = pick == i
            mu, _, cdf = self.angle[i]
            out[m] = np.interp(xi[m], cdf, mu)
        return out


class BoundHydrogen:
    """Scattering cross section of H bound in water [barn per H atom]."""

    def __init__(self, path: Path, temperature: float) -> None:
        with h5py.File(path) as f:
            g = f[path.stem]
            label = min(
                (k for k in g if re.fullmatch(r"\d+K", k)),
                key=lambda k: abs(float(k[:-1]) - temperature),
            )
            xs = g[f"{label}/inelastic/xs"][()]
        self.E, self.sigma = xs[0], xs[1]

    def __call__(self, E: np.ndarray) -> np.ndarray:
        return np.interp(E, self.E, self.sigma)


def isotropic(n: int, rng: np.random.Generator) -> np.ndarray:
    mu, phi = rng.uniform(-1, 1, n), rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - mu**2)
    return np.stack([s * np.cos(phi), s * np.sin(phi), mu], axis=1)


class Collisions:
    """Single collisions: outgoing energy and lab cosine for incident energies ``E`` [eV]."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def at_rest(self, E: np.ndarray, A: float, mu: np.ndarray, Q: float) -> tuple[np.ndarray, ...]:
        """Two-body scattering off a target at rest with level energy −Q."""
        beta = np.sqrt(np.maximum(1.0 + (A + 1) / A * Q / E, 0.0)) * A
        E_out = E * (beta**2 + 2 * beta * mu + 1) / (A + 1) ** 2
        cos = (1 + beta * mu) / np.sqrt(np.maximum(beta**2 + 2 * beta * mu + 1, 1e-30))
        return E_out, cos, np.ones_like(E)

    def free_gas(self, E: np.ndarray, A: float, T: float) -> tuple[np.ndarray, ...]:
        """Isotropic scattering off a Maxwellian target. Samples carry weight ∝ relative speed."""
        n = E.size
        v = np.zeros((n, 3))
        v[:, 2] = np.sqrt(E)
        target = self.rng.normal(0.0, np.sqrt(K_B * T / (2 * A)), (n, 3))
        rel = np.linalg.norm(v - target, axis=1)
        cm = (v + A * target) / (A + 1)
        out = cm + (A / (A + 1) * rel)[:, None] * isotropic(n, self.rng)
        speed = np.linalg.norm(out, axis=1)
        return speed**2, out[:, 2] / speed, rel / np.sqrt(E)

    def evaporation(self, E: np.ndarray, A: float, Q: float) -> tuple[np.ndarray, ...]:
        """Continuum emission: E' exp(−E'/θ), θ = sqrt(8 (E + Q)/A) MeV, isotropic."""
        available = np.maximum(E + Q, 1.0)
        theta = np.sqrt(8.0 * available / MEV / A) * MEV
        E_out = -theta * np.log(self.rng.random(E.size) * self.rng.random(E.size))
        return np.minimum(E_out, available), self.rng.uniform(-1, 1, E.size), np.ones_like(E)


def weighting_flux(E: np.ndarray, T: float) -> np.ndarray:
    """Flux per unit energy: Maxwellian below 5 kT, 1/E, fission spectrum above 0.82 MeV."""
    kT, join_f = K_B * T, 0.82 * MEV
    join_t = 5.0 * kT

    def maxwell(e: np.ndarray | float) -> np.ndarray:
        return np.asarray(e * np.exp(-np.asarray(e) / kT))

    def fission(e: np.ndarray | float) -> np.ndarray:
        return np.asarray(np.sqrt(e) * np.exp(-np.asarray(e) / (1.35 * MEV)))

    return np.where(
        join_t > E,
        maxwell(E) / maxwell(join_t) / join_t,
        np.where(join_f > E, 1.0 / E, fission(E) / fission(join_f) / join_f),
    )


class Builder:
    """Group constants of one recipe at one temperature."""

    def __init__(self, data: Path, edges: np.ndarray, samples: int, seed: int = 1) -> None:
        self.data, self.edges, self.samples = data, edges, samples
        self.rng = np.random.default_rng(seed)
        self.collide = Collisions(self.rng)

    def constants(self, recipe: Recipe, T: float) -> dict[str, np.ndarray]:
        nuclides = {n: Nuclide(self.data / f"{n}.h5", T) for n in recipe.atoms}
        mass = sum(x * nuclides[n].A * 1.008665 for n, x in recipe.atoms.items())
        per_barn_m = recipe.density * 1e3 / mass * AVOGADRO * 1e-28
        N = {n: x * per_barn_m for n, x in recipe.atoms.items()}  # atoms/(barn·m)
        bound = BoundHydrogen(self.data / "c_H_in_H2O.h5", T) if recipe.bound_hydrogen else None

        G = self.edges.size - 1
        out = {name: np.zeros(G) for name in XS_FIELDS if name != "sigma_s"}
        out["sigma_s"] = np.zeros((G, G))
        for g in range(G):
            hi, lo = self.edges[g], max(self.edges[g + 1], 1e-4)
            # one energy in each of `samples` equal lethargy steps, ascending
            step = (np.arange(self.samples) + self.rng.random(self.samples)) / self.samples
            E = lo * (hi / lo) ** step
            correction = {}
            for n, nuc in nuclides.items():
                if n == "H1" and bound is not None and hi <= THERMAL_CUTOFF:
                    correction[n] = bound(E) - nuc.xs(2, E)
            macro = np.sum([N[n] * (x.total(E) + correction.get(n, 0.0))
                            for n, x in nuclides.items()], axis=0)  # fmt: skip
            w = weighting_flux(E, T) * E / (macro + 1.0 / recipe.chord)
            w /= w.sum()
            out["sigma_t"][g] = np.sum(w * macro)
            first_moment = 0.0
            for n, nuc in nuclides.items():
                for mt, (Q, _) in nuc.reactions.items():
                    if nuc.threshold[mt] >= hi:
                        continue
                    sigma = nuc.xs(mt, E) + (correction.get(n, 0.0) if mt == 2 else 0.0)
                    if not np.any(sigma > 0):
                        continue
                    if mt == 2 and hi <= THERMAL_CUTOFF:
                        E_out, mu, s = self.collide.free_gas(E, nuc.A, T)
                        s = s / np.average(s, weights=w * sigma)
                    elif mt == 2:
                        E_out, mu, s = self.collide.at_rest(
                            E, nuc.A, nuc.elastic_mu(E, self.rng), 0.0
                        )
                    elif 51 <= mt <= 90:
                        mu_cm = self.rng.uniform(-1, 1, E.size)
                        E_out, mu, s = self.collide.at_rest(E, nuc.A, mu_cm, Q)
                    else:
                        E_out, mu, s = self.collide.evaporation(E, nuc.A, Q)
                    rate = w * N[n] * sigma * s
                    first_moment += float(np.sum(rate * mu))
                    to = np.clip(np.searchsorted(-self.edges, -E_out, side="right") - 1, 0, G - 1)
                    out["sigma_s"][g] += Nuclide.YIELD[mt] * np.bincount(to, rate, minlength=G)
            out["sigma_tr"][g] = out["sigma_t"][g] - first_moment
        return out

    def table(self, name: str, recipe: Recipe) -> MaterialXSTable:
        points = [self.constants(recipe, T) for T in recipe.temperatures]
        data = {f: np.stack([p[f] for p in points])[None, ...] for f in XS_FIELDS}
        return MaterialXSTable(
            name, np.asarray(recipe.temperatures), None, data, recipe.density, "1.0"
        )


def print_table(label: str, table: MaterialXSTable, T: float) -> None:
    xs, _ = table.at(T)
    removal = xs.sigma_s.sum(axis=1) - np.diag(xs.sigma_s)
    for name, v in (("tr", xs.sigma_tr), ("abs", xs.sigma_a), ("out", removal)):
        print(f"  {label:<8}{name:<4}", " ".join(f"{x / 100:9.5f}" for x in v))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("data", type=Path, help="directory with the nuclide .h5 files")
    p.add_argument("--library", default="endfb80_8g")
    p.add_argument("--samples", type=int, default=60_000, help="collisions per group and nuclide")
    p.add_argument("--check", action="store_true", help="compare BeO and SiC with the library")
    p.add_argument("--only", nargs="+", help="with --check: these materials")
    p.add_argument("--out", type=Path, default=ROOT / "src/reactorcore/data/xs")
    args = p.parse_args()
    base = XSLibrary.bundled(args.library)
    builder = Builder(args.data, base.group_edges_eV, args.samples)
    if args.check:
        for name in args.only or CHECKS:
            recipe = CHECKS[name]
            T = recipe.temperatures[0]
            print(f"{name} at {T:.0f} K [1/cm]")
            print_table("OpenMC", base.table(name), T)
            print_table("here", builder.table(name, recipe), T)
        return
    tables = {name: builder.table(name, recipe) for name, recipe in MATERIALS.items()}
    for name, table in tables.items():
        print(f"{name} at {table.temperatures[0]:.0f} K [1/cm]")
        print_table("here", table, float(table.temperatures[0]))
    extra = XSLibrary(
        f"{args.library}_extra",
        base.group_edges_eV,
        tables,
        {
            "generator": "tools/build_extra_xs.py",
            "nuclear_data": "ENDF/B-VIII.0 (openmc.org HDF5)",
            "samples": args.samples,
            "placeholder": False,
        },
    )
    print("wrote", *XSLibraryWriter().write(extra, args.out / extra.id))


if __name__ == "__main__":
    main()
