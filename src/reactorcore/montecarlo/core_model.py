"""Explicit OpenMC model of a :class:`CoreDesign`, the Monte Carlo reference for diffusion.

Geometry (all lengths from the design; OpenMC works in cm):

* fuel block ``r < R_ch``, ``0 < z < L``: hexagonal lattice of unit cells. Every lattice position
  that :class:`HexChannelLayout` places a channel at holds a void channel lined with the coating;
  the other positions are solid fuel. The lattice is clipped by the cylinder ``R_ch``.
* border ``R_ch < r < R_core``: structure material (as in the diffusion layout).
* axial reflectors: the same channel positions run through them as void holes (no coating);
  solid reflector outside ``R_ch``.
* radial reflector ``R_core < r < R_out`` over the full height, holding the drums: cylinders of
  reflector material with an absorber sector of angular width ``absorber_arc_deg`` and radial
  thickness ``t_absorber`` on the rim, facing the core axis at θ = 0° and rotated by θ.
* vacuum outside ``r = R_out`` and the axial reflector faces.

Channels are void: the coolant gas (a few kg/m³) is neglected, as in the diffusion model.
Control rods are not modelled yet.

Requires the ``openmc`` package (conda-forge); nothing in the runtime model imports this module.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import openmc

from reactorcore.errors import InputError
from reactorcore.geometry import CoreGeometry, HexChannelLayout
from reactorcore.materials import MaterialLibrary
from reactorcore.materials.card import MaterialCard
from reactorcore.model.design import CoreDesign
from reactorcore.model.shapes import Round

CM = 100.0  # m -> cm

#: S(α,β) data in ENDF/B-VIII.0 stop at 1200 K; above it the free-gas model is used. The bound
#: lattices concerned (UN, UO2, SiC, BeO) are heavy or hot enough there that the difference is
#: confined to the lowest group.
SAB_T_MAX = 1200.0


@dataclass(frozen=True)
class MaterialState:
    """Temperature [K] and, for fuel, U-235 enrichment (atom fraction, as in the design)."""

    temperature: float
    enrichment: float | None = None


class OpenMCMaterialFactory:
    """OpenMC materials from material cards: formula, card density, S(α,β) from the card."""

    def __init__(self, library: MaterialLibrary | None = None) -> None:
        self.library = library or MaterialLibrary()

    def card(self, material_id: str) -> MaterialCard:
        return self.library.get(material_id)

    def density(self, material_id: str) -> float:
        """Card density at 300 K [kg/m³], the reference density of the generated constants."""
        return float(self.card(material_id).get("density")(300.0))

    def build(self, material_id: str, state: MaterialState) -> openmc.Material:
        card = self.card(material_id)
        mat = openmc.Material(name=material_id, temperature=state.temperature)
        mat.add_elements_from_formula(card.composition)
        if state.enrichment is not None:
            self._enrich(mat, state.enrichment)
        mat.set_density("kg/m3", self.density(material_id))
        if state.temperature <= SAB_T_MAX:
            for table in card.thermal_scattering:
                mat.add_s_alpha_beta(table)
        return mat

    @staticmethod
    def _enrich(mat: openmc.Material, enrichment: float) -> None:
        """Replace natural uranium by U-235/U-238 at the design's atom fraction (no U-234)."""
        u = [n for n in mat.nuclides if n.name.startswith("U2")]
        if not u:
            raise InputError(f"material '{mat.name}': enrichment given but no uranium")
        x_u = sum(n.percent for n in u)
        for n in u:
            mat.remove_nuclide(n.name)
        mat.add_nuclide("U235", enrichment * x_u, "ao")
        mat.add_nuclide("U238", (1.0 - enrichment) * x_u, "ao")


class OpenMCCoreModel:
    """Builds the OpenMC model of a design at given material states.

    Parameters
    ----------
    design : CoreDesign
        Round cores only (the lattice is clipped by cylinders).
    states : mapping of material id to MaterialState
        Every material the design uses must be present.
    factory : OpenMCMaterialFactory, optional
    """

    def __init__(
        self,
        design: CoreDesign,
        states: Mapping[str, MaterialState],
        factory: OpenMCMaterialFactory | None = None,
    ) -> None:
        if not isinstance(design.shape, Round):
            raise InputError("OpenMC model: only round cores are supported")
        if design.rods is not None:
            raise InputError("OpenMC model: control rods are not modelled yet")
        missing = set(self._material_ids(design)) - set(states)
        if missing:
            raise InputError(f"OpenMC model: no state for materials {sorted(missing)}")
        self.design = design
        self.factory = factory or OpenMCMaterialFactory()
        self.materials = {m: self.factory.build(m, states[m]) for m in self._material_ids(design)}
        self.geo = CoreGeometry(
            design.shape,
            design.channels,
            design.L_active,
            design.fuel.coating_thickness,
            design.channels.border_width,
        )
        self.R_ch = design.shape.D / 2.0 - design.channels.border_width
        self.R_core = design.R_core_equivalent
        self.R_out = self.R_core + design.radial_reflector.thickness
        self.z_bot = -design.axial_reflector.thickness_inlet
        self.z_top = design.L_active + design.axial_reflector.thickness_outlet
        self.channel_centres = HexChannelLayout(
            design.channels.pitch, design.channels.lattice
        ).points_in(design.shape, design.channels.border_width, design.channels.d_channel)

    @staticmethod
    def _material_ids(design: CoreDesign) -> list[str]:
        ids = [design.fuel.material, design.structure_material, design.radial_reflector.material]
        ids.append(design.axial_reflector.material)
        if design.fuel.coating_material is not None:
            ids.append(design.fuel.coating_material)
        if design.drums is not None:
            ids.append(design.drums.absorber_material)
        return sorted(set(ids))

    # --- geometry -----------------------------------------------------------------------------
    def _channel_universe(self, solid: str, coating: str | None) -> openmc.Universe:
        r = self.design.channels.d_channel / 2.0 * CM
        hole = openmc.ZCylinder(r=r)
        cells = [openmc.Cell(region=-hole)]  # void
        outer: Any = +hole
        if coating is not None:
            ring = openmc.ZCylinder(r=r + self.design.fuel.coating_thickness * CM)
            cells.append(openmc.Cell(fill=self.materials[coating], region=+hole & -ring))
            outer = +ring
        cells.append(openmc.Cell(fill=self.materials[solid], region=outer))
        return openmc.Universe(cells=cells)

    def _lattice(self, solid: str, coating: str | None) -> openmc.HexLattice:
        """Hex lattice with a channel wherever HexChannelLayout places one, solid elsewhere."""
        if self.design.channels.lattice != "hex":
            raise InputError("OpenMC model: only hex channel lattices are supported")
        p = self.design.channels.pitch
        channel = self._channel_universe(solid, coating)
        solid_u = openmc.Universe(cells=[openmc.Cell(fill=self.materials[solid])])
        lat = openmc.HexLattice()
        lat.center = (0.0, 0.0)
        lat.pitch = (p * CM,)
        lat.orientation = "x"  # rows of cells along x, as HexChannelLayout lays them out
        n_rings = int(self.R_ch / (p * math.sqrt(3.0) / 2.0)) + 2
        lat.universes = [[solid_u] * max(6 * (n_rings - 1 - i), 1) for i in range(n_rings)]
        lat.outer = solid_u
        for x, y in self.channel_centres:
            idx, local = lat.find_element((x * CM, y * CM, 0.0))
            if np.hypot(local[0], local[1]) > 1e-6 * p * CM:
                raise RuntimeError("HexLattice positions do not match HexChannelLayout centres")
            ring, pos = lat.get_universe_index(idx)
            lat.universes[ring][pos] = channel
        return lat

    def _drum_cells(
        self, bottom: openmc.ZPlane, top: openmc.ZPlane
    ) -> tuple[list[openmc.Cell], Any]:
        """Drum cells, and the region they occupy (to cut out of the radial reflector)."""
        drums = self.design.drums
        if drums is None:
            return [], None
        Rc, rd, t = self.design.drum_center_radius, drums.radius, drums.t_absorber
        refl = self.materials[self.design.radial_reflector.material]
        absorber = self.materials[drums.absorber_material]
        half = math.radians(drums.absorber_arc_deg) / 2.0
        if half >= math.pi / 2:
            raise InputError("OpenMC model: absorber arcs of 180° or more are not supported")
        cells: list[openmc.Cell] = []
        union: Any = None
        for i in range(drums.n):
            phi = 2.0 * math.pi * i / drums.n
            cx, cy = Rc * math.cos(phi) * CM, Rc * math.sin(phi) * CM
            outer = openmc.ZCylinder(x0=cx, y0=cy, r=rd * CM)
            inner = openmc.ZCylinder(x0=cx, y0=cy, r=(rd - t) * CM)
            facing = phi + math.pi + math.radians(drums.theta_deg)
            wedge = +self._line(cx, cy, facing - half) & -self._line(cx, cy, facing + half)
            body = -outer & +bottom & -top
            sector = body & +inner & wedge
            cells.append(openmc.Cell(name=f"drum{i}_absorber", fill=absorber, region=sector))
            cells.append(openmc.Cell(name=f"drum{i}_body", fill=refl, region=body & ~sector))
            union = body if union is None else union | body
        return cells, union

    @staticmethod
    def _line(cx: float, cy: float, angle: float) -> openmc.Plane:
        """Plane through (cx, cy) along ``angle``; its + side is to the left (counter-clockwise)."""
        ex, ey = math.cos(angle), math.sin(angle)
        return openmc.Plane(a=-ey, b=ex, c=0.0, d=-ey * cx + ex * cy)

    def geometry(self) -> openmc.Geometry:
        d = self.design
        r_ch = openmc.ZCylinder(r=self.R_ch * CM)
        r_core = openmc.ZCylinder(r=self.R_core * CM)
        r_out = openmc.ZCylinder(r=self.R_out * CM, boundary_type="vacuum")
        z_bot = openmc.ZPlane(z0=self.z_bot * CM, boundary_type="vacuum")
        z0 = openmc.ZPlane(z0=0.0)
        zL = openmc.ZPlane(z0=d.L_active * CM)
        z_top = openmc.ZPlane(z0=self.z_top * CM, boundary_type="vacuum")

        fuel_lat = self._lattice(d.fuel.material, d.fuel.coating_material)
        ax_lat = self._lattice(d.axial_reflector.material, None)
        ax = self.materials[d.axial_reflector.material]
        cells = [
            openmc.Cell(name="fuel", fill=fuel_lat, region=-r_ch & +z0 & -zL),
            openmc.Cell(name="axial_inlet", fill=ax_lat, region=-r_ch & +z_bot & -z0),
            openmc.Cell(name="axial_outlet", fill=ax_lat, region=-r_ch & +zL & -z_top),
            openmc.Cell(
                name="border",
                fill=self.materials[d.structure_material],
                region=+r_ch & -r_core & +z0 & -zL,
            ),
            openmc.Cell(name="axial_inlet_solid", fill=ax, region=+r_ch & -r_core & +z_bot & -z0),
            openmc.Cell(name="axial_outlet_solid", fill=ax, region=+r_ch & -r_core & +zL & -z_top),
        ]
        drum_cells, drums = self._drum_cells(z_bot, z_top)
        reflector = +r_core & -r_out & +z_bot & -z_top
        if drums is not None:
            reflector = reflector & ~drums
        cells.append(
            openmc.Cell(
                name="radial_reflector",
                fill=self.materials[d.radial_reflector.material],
                region=reflector,
            )
        )
        cells += drum_cells
        return openmc.Geometry(openmc.Universe(cells=cells))

    # --- model --------------------------------------------------------------------------------
    def model(
        self, particles: int = 20_000, batches: int = 150, inactive: int = 50, seed: int = 1
    ) -> openmc.Model:
        settings = openmc.Settings()
        settings.run_mode = "eigenvalue"
        settings.particles, settings.batches, settings.inactive = particles, batches, inactive
        settings.seed = seed
        settings.temperature = {"method": "interpolation"}
        source_region = openmc.stats.CylindricalIndependent(
            r=openmc.stats.PowerLaw(0.0, self.R_ch * CM, 1.0),
            phi=openmc.stats.Uniform(0.0, 2.0 * math.pi),
            z=openmc.stats.Uniform(0.0, self.design.L_active * CM),
        )
        settings.source = openmc.IndependentSource(
            space=source_region, constraints={"fissionable": True}
        )
        settings.output = {"tallies": False}
        return openmc.Model(
            geometry=self.geometry(),
            materials=openmc.Materials(list(self.materials.values())),
            settings=settings,
        )
