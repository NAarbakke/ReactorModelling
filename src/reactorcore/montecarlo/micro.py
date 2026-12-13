"""Microscopic multigroup cross sections of the depleting nuclides, from one OpenMC run.

The explicit core (:class:`OpenMCCoreModel`) is run with every material at one temperature and the
tracked nuclides added to the fuel at trace density (1e-9 atoms per formula unit: no effect on
the transport). ``openmc.mgxs`` tallies, per fuel region material and per nuclide, the
flux-weighted microscopic absorption, fission and nu-fission cross sections.

Units: OpenMC gives barns; :class:`~reactorcore.depletion.micro.MicroXS` stores m².
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import openmc
import openmc.mgxs

from reactorcore.depletion.micro import MicroXS
from reactorcore.model.design import CoreDesign
from reactorcore.montecarlo.core_model import MaterialState, OpenMCCoreModel, OpenMCMaterialFactory
from reactorcore.montecarlo.mgxs import GROUP_EDGES_8G, RunSettings
from reactorcore.neutronics.regions import XSRegions

BARN = 1e-28  # m²
TRACE = 1e-9  # atoms per formula unit of the fuel compound
_TYPES = {"absorption": "absorption", "fission": "fission", "nu_fission": "nu-fission"}


class TraceFuelFactory(OpenMCMaterialFactory):
    """Material factory that adds trace amounts of ``nuclides`` to the fuel material."""

    def __init__(self, fuel: str, nuclides: Sequence[str]) -> None:
        super().__init__()
        self.fuel = fuel
        self.nuclides = tuple(nuclides)

    def build(self, material_id: str, state: MaterialState) -> openmc.Material:
        mat = super().build(material_id, state)
        if material_id == self.fuel:
            present = {n.name for n in mat.nuclides}
            for nuc in self.nuclides:
                if nuc not in present:
                    mat.add_nuclide(nuc, TRACE, "ao")
            mat.set_density("kg/m3", self.density(material_id))
        return mat


class MicroXSGenerator:
    """Runs OpenMC once and returns :class:`MicroXS` for every fuel region."""

    def __init__(
        self,
        design: CoreDesign,
        nuclides: Sequence[str],
        workdir: Path,
        group_edges_eV: Sequence[float] = GROUP_EDGES_8G,
        run: RunSettings | None = None,
    ) -> None:
        self.design = design
        self.nuclides = tuple(nuclides)
        self.workdir = Path(workdir)
        self.edges = np.asarray(group_edges_eV, dtype=np.float64)
        self.run_settings = run or RunSettings()
        self.fuel = design.fuel.material
        self.factory = TraceFuelFactory(self.fuel, self.nuclides)

    def run(self, temperature: float) -> tuple[MicroXS, float, float]:
        """Constants at ``temperature`` [K]; also k_eff and its standard deviation."""
        rs = self.run_settings
        ids = OpenMCCoreModel._material_ids(self.design)
        states = {
            m: MaterialState(temperature, self.design.fuel.enrichment if m == self.fuel else None)
            for m in ids
        }
        core = OpenMCCoreModel(self.design, states, self.factory)
        fuel_keys = [k for k in core.materials if XSRegions.split(k)[0] == self.fuel]
        model = core.model(rs.particles, rs.batches, rs.inactive, rs.seed)
        lib = openmc.mgxs.Library(model.geometry)
        lib.energy_groups = openmc.mgxs.EnergyGroups(self.edges[::-1].copy())
        lib.mgxs_types = list(_TYPES.values())
        lib.domain_type = "material"
        lib.domains = [core.materials[k] for k in fuel_keys]
        lib.by_nuclide = True
        lib.build_library()
        tallies = openmc.Tallies()
        lib.add_to_tallies_file(tallies, merge=True)
        model.tallies = tallies

        cwd = self.workdir / f"micro_T{temperature:.0f}"
        cwd.mkdir(parents=True, exist_ok=True)
        sp_path = model.run(cwd=cwd, threads=rs.threads, output=False)
        regions: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        fluxes: dict[str, np.ndarray] = {}
        with openmc.StatePoint(sp_path) as sp:
            lib.load_from_statepoint(sp)
            k = sp.keff
        for key in fuel_keys:
            mat = core.materials[key]
            _, region = XSRegions.split(key)
            name = region or key
            regions[name] = {}
            for nuc in self.nuclides:
                regions[name][nuc] = {}
                for field_name, kind in _TYPES.items():
                    xs = lib.get_mgxs(mat, kind).get_xs(nuclides=[nuc], xs_type="micro")
                    a = np.nan_to_num(np.asarray(xs, dtype=np.float64).ravel(), nan=0.0)
                    regions[name][nuc][field_name] = BARN * a
            flux = lib.get_mgxs(mat, "absorption").tallies["flux"].get_values().ravel()
            fluxes[name] = np.asarray(flux[::-1], dtype=np.float64)
        meta = {
            "generator": "tools/generate_micro_xs.py (openmc.mgxs by nuclide, fuel regions)",
            "openmc_version": openmc.__version__,
            "nuclear_data": os.path.basename(
                os.path.dirname(os.environ.get("OPENMC_CROSS_SECTIONS", ""))
            ),
            "temperature_K": temperature,
            "enrichment": self.design.fuel.enrichment,
            "drum_theta_deg": self.design.drums.theta_deg if self.design.drums else 0.0,
            "particles": rs.particles,
            "batches": rs.batches,
            "inactive": rs.inactive,
            "k_eff": float(k.nominal_value),
            "trace_atoms_per_formula_unit": TRACE,
        }
        return (
            MicroXS(self.edges.copy(), regions, fluxes, meta),
            float(k.nominal_value),
            float(k.std_dev),
        )
