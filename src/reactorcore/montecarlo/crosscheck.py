"""Diffusion against full OpenMC on the same design: k, power shape and drum worth (plan §3b).

The comparison is reported, never tuned away: the numbers say how far the fast-fidelity R-Z
diffusion model (smeared lattice, smeared drums, one set of constants per material) is from a
continuous-energy Monte Carlo solution of the explicit geometry.

Both codes see the same design, every material at one uniform temperature, and the same drum
angle. OpenMC's fission power is tallied (κ-fission) on the diffusion mesh itself.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openmc

from reactorcore.model.design import CoreDesign
from reactorcore.montecarlo.core_model import OpenMCCoreModel
from reactorcore.montecarlo.mgxs import MGXSGenerator, RunSettings
from reactorcore.neutronics.model import CoreNeutronics, NeutronicsSolution
from reactorcore.neutronics.xslib import XSLibrary

CM = 100.0


@dataclass(frozen=True)
class PowerShape:
    """Fission power density shape on the diffusion mesh, ∫ shape dV = 1 [1/m³], (nz, nr)."""

    values: np.ndarray
    rel_std: np.ndarray | None = None


@dataclass(frozen=True)
class CrossCheckPoint:
    """One drum angle: both k values and the power-shape differences over the fuelled cells."""

    theta_deg: float
    k_openmc: float
    k_openmc_std: float
    k_diffusion: float
    shape_openmc: PowerShape
    shape_diffusion: PowerShape
    fuel_cells: np.ndarray
    volumes: np.ndarray
    r_centres: np.ndarray
    z_centres: np.ndarray

    @property
    def dk_pcm(self) -> float:
        """Reactivity difference ρ_diff − ρ_MC [pcm]."""
        return 1e5 * (1.0 / self.k_openmc - 1.0 / self.k_diffusion)

    def _rel(self) -> np.ndarray:
        mc, d = self.shape_openmc.values, self.shape_diffusion.values
        return np.asarray(((d - mc) / mc)[self.fuel_cells], dtype=np.float64)

    @property
    def shape_rms(self) -> float:
        """Volume-weighted RMS relative power difference over the fuel [-]."""
        v = self.volumes[self.fuel_cells]
        return float(np.sqrt(np.sum(v * self._rel() ** 2) / np.sum(v)))

    @property
    def shape_max(self) -> float:
        """Largest relative power difference over the fuel cells [-] (signed)."""
        rel = self._rel()
        return float(rel[np.argmax(np.abs(rel))])

    @property
    def openmc_noise(self) -> float:
        """Volume-weighted RMS of OpenMC's own relative standard deviation in the fuel [-]."""
        if self.shape_openmc.rel_std is None:
            return float("nan")
        v = self.volumes[self.fuel_cells]
        s = self.shape_openmc.rel_std[self.fuel_cells]
        return float(np.sqrt(np.sum(v * s**2) / np.sum(v)))

    def peaking(self, which: str) -> float:
        shape = (self.shape_openmc if which == "openmc" else self.shape_diffusion).values
        v = self.volumes
        avg = np.sum(shape * v) / np.sum(v[self.fuel_cells])
        return float(np.max(shape[self.fuel_cells]) / avg)


class OpenMCCrossCheck:
    """Runs both models of ``design`` at drum angles θ.

    Parameters
    ----------
    design : CoreDesign
    library : XSLibrary
        Constants for the diffusion model (normally generated from this design).
    temperature : float
        Uniform temperature of every material [K].
    workdir : Path
    run : RunSettings, optional
    """

    def __init__(
        self,
        design: CoreDesign,
        library: XSLibrary,
        temperature: float,
        workdir: Path,
        run: RunSettings | None = None,
    ) -> None:
        self.design = design
        self.library = library
        self.temperature = temperature
        self.workdir = Path(workdir)
        self.run_settings = run or RunSettings()
        self.diffusion = CoreNeutronics(design, library)

    def _design_at(self, theta_deg: float) -> CoreDesign:
        if self.design.drums is None:
            return self.design
        return dataclasses.replace(
            self.design, drums=dataclasses.replace(self.design.drums, theta_deg=theta_deg)
        )

    # --- OpenMC -------------------------------------------------------------------------------
    def openmc_point(self, theta_deg: float) -> tuple[float, float, PowerShape]:
        design = self._design_at(theta_deg)
        gen = MGXSGenerator(design, self.workdir)
        states = gen.states(self.temperature, design.fuel.enrichment)
        rs = self.run_settings
        model = OpenMCCoreModel(design, states).model(
            rs.particles, rs.batches, rs.inactive, rs.seed
        )

        mesh_d = self.diffusion.layout.mesh
        mesh = openmc.CylindricalMesh(
            r_grid=np.asarray(mesh_d.r_edges) * CM,
            z_grid=np.asarray(mesh_d.z_edges) * CM,
            phi_grid=[0.0, 2.0 * math.pi],
        )
        tally = openmc.Tally(name="power")
        tally.filters = [openmc.MeshFilter(mesh)]
        tally.scores = ["kappa-fission"]
        model.tallies = openmc.Tallies([tally])

        cwd = self.workdir / f"crosscheck_theta{theta_deg:.0f}"
        cwd.mkdir(parents=True, exist_ok=True)
        sp_path = model.run(cwd=cwd, threads=rs.threads, output=False)
        with openmc.StatePoint(sp_path) as sp:
            keff = sp.keff
            t = sp.get_tally(name="power")
            nz, nr = mesh_d.shape
            # Mesh bins run r fastest, then φ (one bin), then z.
            mean = np.asarray(t.mean, dtype=np.float64).reshape(nz, nr)
            std = np.asarray(t.std_dev, dtype=np.float64).reshape(nz, nr)
        vol = mesh_d.volumes
        density = mean / vol
        total = float(np.sum(mean))
        shape = density / total
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_std = np.where(mean > 0, std / mean, np.nan)
        return float(keff.nominal_value), float(keff.std_dev), PowerShape(shape, rel_std)

    # --- diffusion ----------------------------------------------------------------------------
    def diffusion_point(self, theta_deg: float) -> NeutronicsSolution:
        temps = {m: self.temperature for m in self.library.tables}
        return self.diffusion.solve(theta_deg, temps)

    def compare(self, theta_deg: float) -> CrossCheckPoint:
        k_mc, k_std, shape_mc = self.openmc_point(theta_deg)
        sol = self.diffusion_point(theta_deg)
        return CrossCheckPoint(
            theta_deg=theta_deg,
            k_openmc=k_mc,
            k_openmc_std=k_std,
            k_diffusion=sol.k,
            shape_openmc=shape_mc,
            shape_diffusion=PowerShape(sol.fission_power_shape),
            fuel_cells=sol.layout.fuel_cells,
            volumes=sol.layout.mesh.volumes,
            r_centres=sol.layout.mesh.r_centres,
            z_centres=sol.layout.mesh.z_centres,
        )

    @staticmethod
    def drum_worth_pcm(k_in: float, k_out: float) -> float:
        """Worth of turning every drum from θ = 0° (in) to 180° (out) [pcm]."""
        return 1e5 * (1.0 / k_in - 1.0 / k_out)
