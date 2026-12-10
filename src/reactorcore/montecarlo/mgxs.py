"""Multigroup constants per material from OpenMC runs of the explicit core model.

Method (plan §3b): each run is the full explicit core (:class:`OpenMCCoreModel`) with every
material at one temperature and the fuel at one enrichment. ``openmc.mgxs`` tallies, per material
domain, the flux-weighted

* total Σ_t, transport Σ_tr (out-scatter P1 approximation, Σ_t − Σ_s1),
* consistent P0 nu-scatter matrix (so (n,2n) in Be appears as scattering multiplicity),
* ν Σ_f, κ Σ_f (recoverable fission energy) and χ.

So the constants carry the core's own spectrum, including the self-shielding of the explicit
lattice and the drums, at the reference drum angle. The domains are the region materials of the
model (``"<material>@<region>"``, :class:`~reactorcore.neutronics.regions.XSRegions`), so each
fuel ring and each part of the reflector gets its own constants. The library also holds one table
per plain material, the region tables merged with their tallied group fluxes, for designs whose
regions the library does not cover.

Units: OpenMC gives 1/cm and eV/cm; the library stores 1/m and J/m.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import openmc
import openmc.mgxs

from reactorcore.model.design import CoreDesign
from reactorcore.montecarlo.core_model import MaterialState, OpenMCCoreModel, OpenMCMaterialFactory
from reactorcore.neutronics.regions import XSRegions
from reactorcore.neutronics.xslib import (
    XS_FIELDS,
    MaterialXSTable,
    XSLibrary,
    merge_region_tables,
)

EV = 1.602176634e-19  # J

#: 8 groups [eV], descending. Fast groups follow the fission and slowing-down spectrum of a fast
#: core; the three lowest resolve the thermal tail that the BeO reflector returns to the core
#: edge, which matters for drum worth.
GROUP_EDGES_8G = (2.0e7, 2.231e6, 8.21e5, 1.11e5, 9.119e3, 3.355e2, 4.0, 0.625, 1.0e-5)

_MGXS_TYPES = (
    "total",
    "transport",
    "consistent nu-scatter matrix",
    "nu-fission",
    "kappa-fission",
    "chi",
)


@dataclass(frozen=True)
class RunSettings:
    """Monte Carlo statistics of one run."""

    particles: int = 20_000
    batches: int = 150
    inactive: int = 50
    seed: int = 1
    threads: int | None = None


@dataclass
class PointResult:
    """Constants of every region material at one (enrichment, temperature) point.

    ``fluxes`` holds each region's volume-integrated group flux (descending groups), used to
    merge regions into plain material tables.
    """

    k_eff: float
    k_std: float
    constants: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    fluxes: dict[str, np.ndarray] = field(default_factory=dict)


class MGXSGenerator:
    """Runs OpenMC on the explicit model and turns the tallies into an :class:`XSLibrary`.

    Parameters
    ----------
    design : CoreDesign
        The design whose spectrum the constants are generated in.
    workdir : Path
        Where each run's input and statepoint are written (one sub-directory per point).
    group_edges_eV : sequence of float, descending
    run : RunSettings
    factory : OpenMCMaterialFactory, optional
    """

    def __init__(
        self,
        design: CoreDesign,
        workdir: Path,
        group_edges_eV: Sequence[float] = GROUP_EDGES_8G,
        run: RunSettings | None = None,
        factory: OpenMCMaterialFactory | None = None,
    ) -> None:
        self.design = design
        self.workdir = Path(workdir)
        self.edges = np.asarray(group_edges_eV, dtype=np.float64)
        if np.any(np.diff(self.edges) >= 0):
            raise ValueError("group edges must be descending")
        self.run_settings = run or RunSettings()
        self.factory = factory or OpenMCMaterialFactory()
        self.fuel = design.fuel.material

    @property
    def n_groups(self) -> int:
        return self.edges.size - 1

    # --- one point ----------------------------------------------------------------------------
    def states(self, temperature: float, enrichment: float) -> dict[str, MaterialState]:
        ids = OpenMCCoreModel._material_ids(self.design)
        return {m: MaterialState(temperature, enrichment if m == self.fuel else None) for m in ids}

    def region_keys(self) -> list[str]:
        R_ch = OpenMCCoreModel.channelled_radius(self.design)
        return OpenMCCoreModel.region_keys(self.design, XSRegions.for_radius(R_ch))

    def run_point(self, temperature: float, enrichment: float) -> PointResult:
        rs = self.run_settings
        core = OpenMCCoreModel(self.design, self.states(temperature, enrichment), self.factory)
        model = core.model(rs.particles, rs.batches, rs.inactive, rs.seed)
        lib = openmc.mgxs.Library(model.geometry)
        lib.energy_groups = openmc.mgxs.EnergyGroups(self.edges[::-1].copy())
        lib.mgxs_types = list(_MGXS_TYPES)
        lib.domain_type = "material"
        lib.domains = list(core.materials.values())
        lib.legendre_order = 0
        lib.correction = None
        lib.by_nuclide = False
        lib.build_library()
        tallies = openmc.Tallies()
        lib.add_to_tallies_file(tallies, merge=True)
        model.tallies = tallies

        cwd = self.workdir / f"T{temperature:.0f}_e{enrichment:.4f}"
        cwd.mkdir(parents=True, exist_ok=True)
        sp_path = model.run(cwd=cwd, threads=rs.threads, output=False)
        with openmc.StatePoint(sp_path) as sp:
            lib.load_from_statepoint(sp)
            keff = sp.keff
        result = PointResult(float(keff.nominal_value), float(keff.std_dev))
        for key, mat in core.materials.items():
            result.constants[key] = self._extract(lib, mat)
            flux = lib.get_mgxs(mat, "total").tallies["flux"].get_values().ravel()
            result.fluxes[key] = np.asarray(flux[::-1], dtype=np.float64)  # descending groups
        return result

    def _extract(self, lib: openmc.mgxs.Library, mat: openmc.Material) -> dict[str, np.ndarray]:
        def xs(kind: str) -> np.ndarray:
            a = np.asarray(lib.get_mgxs(mat, kind).get_xs(), dtype=np.float64)
            return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)

        G = self.n_groups
        scatter = xs("consistent nu-scatter matrix").reshape(G, G)  # [from, to]
        out = {
            "sigma_t": 100.0 * xs("total").reshape(G),
            "sigma_tr": 100.0 * xs("transport").reshape(G),
            "sigma_s": 100.0 * scatter,
            "nu_sigma_f": 100.0 * xs("nu-fission").reshape(G),
            "kappa_sigma_f": 100.0 * EV * xs("kappa-fission").reshape(G),
            "chi": xs("chi").reshape(G),
        }
        s = out["chi"].sum()
        out["chi"] = out["chi"] / s if s > 0 else np.zeros(G)
        return out

    # --- the library --------------------------------------------------------------------------
    def generate(
        self,
        library_id: str,
        temperatures: Sequence[float],
        enrichments: Sequence[float],
        metadata: Mapping[str, object] | None = None,
        log: object = print,
    ) -> XSLibrary:
        """Run every (enrichment, temperature) point and assemble the library.

        Non-fuel constants are taken from the runs at the enrichment closest to the design's.
        """
        T = sorted(float(t) for t in temperatures)
        E = sorted(float(e) for e in enrichments)
        points: dict[tuple[float, float], PointResult] = {}
        for e in E:
            for t in T:
                r = self.run_point(t, e)
                points[(e, t)] = r
                if callable(log):
                    log(
                        f"T = {t:.0f} K, enrichment {e:.4f}: "
                        f"k = {r.k_eff:.5f} ± {1e5 * r.k_std:.0f} pcm"
                    )
        return self.assemble(library_id, points, T, E, metadata)

    @staticmethod
    def _grid(
        points: Mapping[tuple[float, float], PointResult],
        temperatures: Sequence[float],
        enrichments: Sequence[float],
        key: str,
        field_name: str | None = None,
    ) -> np.ndarray:
        """Constant ``field_name`` of region ``key`` (its flux if None) over the (enrichment,
        temperature) grid: shape (nE, nT, ...)."""

        def value(p: PointResult) -> np.ndarray:
            return p.fluxes[key] if field_name is None else p.constants[key][field_name]

        return np.stack(
            [np.stack([value(points[(e, t)]) for t in temperatures]) for e in enrichments]
        )

    def assemble(
        self,
        library_id: str,
        points: Mapping[tuple[float, float], PointResult],
        temperatures: Sequence[float],
        enrichments: Sequence[float],
        metadata: Mapping[str, object] | None = None,
    ) -> XSLibrary:
        """Region tables plus flux-merged plain material tables from the run results.

        Fuel tables span every enrichment; non-fuel constants are taken from the runs at the
        enrichment closest to the design's.
        """
        T, E = list(temperatures), list(enrichments)
        e_ref = min(E, key=lambda e: abs(e - self.design.fuel.enrichment))
        tables: dict[str, MaterialXSTable] = {}
        fluxes: dict[str, np.ndarray] = {}
        for key in points[(E[0], T[0])].constants:
            base, _ = XSRegions.split(key)
            grid_E = E if base == self.fuel else [e_ref]

            data = {name: self._grid(points, T, grid_E, key, name) for name in XS_FIELDS}
            fluxes[key] = self._grid(points, T, grid_E, key)
            tables[key] = MaterialXSTable(
                material=key,
                temperatures=np.asarray(T),
                enrichments=np.asarray(E) if base == self.fuel else None,
                data=data,
                density_ref=self.factory.density(base),
                card_version=self.factory.card(base).version,
            )
        by_material: dict[str, list[str]] = {}
        for key in tables:
            by_material.setdefault(XSRegions.split(key)[0], []).append(key)
        for base, keys in by_material.items():
            if base not in tables:
                tables[base] = merge_region_tables(
                    base, [tables[k] for k in keys], [fluxes[k] for k in keys]
                )
        meta = {
            "regions": "per material and region (reactorcore.neutronics.regions)",
            "generator": "tools/generate_xs.py (openmc.mgxs, region material domains)",
            "openmc_version": openmc.__version__,
            "nuclear_data": os.path.basename(
                os.path.dirname(os.environ.get("OPENMC_CROSS_SECTIONS", ""))
            ),
            "design": self.design.name if hasattr(self.design, "name") else "",
            "drum_theta_deg": self.design.drums.theta_deg if self.design.drums else 0.0,
            "rod_insertion_m": self.design.rods.insertion_depth if self.design.rods else 0.0,
            "particles": self.run_settings.particles,
            "batches": self.run_settings.batches,
            "inactive": self.run_settings.inactive,
            "k_eff": {f"T{t:.0f}_e{e:.4f}": points[(e, t)].k_eff for (e, t) in points},
            "placeholder": False,
            **(metadata or {}),
        }
        return XSLibrary(library_id, self.edges, tables, meta)
