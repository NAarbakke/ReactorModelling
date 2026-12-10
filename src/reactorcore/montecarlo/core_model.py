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
* control rods: ``count`` holes of the rod radius on the rod ring, through the whole height
  (both axial reflectors included, as in the diffusion layout). Each is filled with the absorber
  from ``z = L − insertion_depth`` to the top (rods enter from the outlet end) and empty below.
* vacuum outside ``r = R_out`` and the axial reflector faces.

Every material is cloned per cross-section region (:class:`XSRegions`): the fuel and coating of
each fuel ring, the border, the axial reflectors, the radial reflector inside / among / outside
the drums, the drum absorber and the rod absorber are separate OpenMC materials named
``"<material>@<region>"``, so ``openmc.mgxs`` can tally constants per region.

Channels are void: the coolant gas (a few kg/m³) is neglected, as in the diffusion model.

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
from reactorcore.neutronics.regions import XSRegions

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
        missing = set(self._material_ids(design)) - set(states)
        if missing:
            raise InputError(f"OpenMC model: no state for materials {sorted(missing)}")
        self.design = design
        self.factory = factory or OpenMCMaterialFactory()
        self.R_ch = self.channelled_radius(design)
        self.regions = XSRegions.for_radius(self.R_ch)
        self.materials: dict[str, openmc.Material] = {}
        for key in self.region_keys(design, self.regions):
            base, _ = XSRegions.split(key)
            mat = self.factory.build(base, states[base])
            mat.name = key
            self.materials[key] = mat
        self.geo = CoreGeometry(
            design.shape,
            design.channels,
            design.L_active,
            design.fuel.coating_thickness,
            design.channels.border_width,
        )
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
        if design.rods is not None:
            ids.append(design.rods.material)
        return sorted(set(ids))

    @staticmethod
    def channelled_radius(design: CoreDesign) -> float:
        """R_ch of a round core [m]: the radius the channel lattice is clipped to."""
        if not isinstance(design.shape, Round):
            raise InputError("OpenMC model: only round cores are supported")
        return design.shape.D / 2.0 - design.channels.border_width

    @staticmethod
    def region_keys(design: CoreDesign, regions: XSRegions) -> list[str]:
        """Every ``material@region`` the model holds (one OpenMC material each)."""
        R, key = XSRegions, XSRegions.key
        keys = []
        for ring, _, _ in regions.fuel_rings:
            keys.append(key(design.fuel.material, ring))
            if design.fuel.coating_material is not None:
                keys.append(key(design.fuel.coating_material, ring))
        keys.append(key(design.structure_material, R.BORDER))
        keys.append(key(design.axial_reflector.material, R.AXIAL))
        refl = design.radial_reflector.material
        if design.drums is not None:
            keys += [key(refl, R.REFLECTOR_INNER), key(refl, R.DRUMS), key(refl, R.REFLECTOR_OUTER)]
            keys.append(key(design.drums.absorber_material, R.DRUMS))
        else:
            keys.append(key(refl, R.REFLECTOR))
        if design.rods is not None:
            keys.append(key(design.rods.material, R.RODS))
        return list(dict.fromkeys(keys))

    def _m(self, material: str, region: str) -> openmc.Material:
        return self.materials[XSRegions.key(material, region)]

    # --- geometry -----------------------------------------------------------------------------
    def _channel_universe(
        self, solid: openmc.Material, coating: openmc.Material | None
    ) -> openmc.Universe:
        r = self.design.channels.d_channel / 2.0 * CM
        hole = openmc.ZCylinder(r=r)
        cells = [openmc.Cell(region=-hole)]  # void
        outer: Any = +hole
        if coating is not None:
            ring = openmc.ZCylinder(r=r + self.design.fuel.coating_thickness * CM)
            cells.append(openmc.Cell(fill=coating, region=+hole & -ring))
            outer = +ring
        cells.append(openmc.Cell(fill=solid, region=outer))
        return openmc.Universe(cells=cells)

    def _lattice(
        self, solid: openmc.Material, coating: openmc.Material | None = None
    ) -> openmc.HexLattice:
        """Hex lattice with a channel wherever HexChannelLayout places one, solid elsewhere."""
        if self.design.channels.lattice != "hex":
            raise InputError("OpenMC model: only hex channel lattices are supported")
        p = self.design.channels.pitch
        channel = self._channel_universe(solid, coating)
        solid_u = openmc.Universe(cells=[openmc.Cell(fill=solid)])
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
        refl = self._m(self.design.radial_reflector.material, XSRegions.DRUMS)
        absorber = self._m(drums.absorber_material, XSRegions.DRUMS)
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

    def _rod_cells(
        self, bottom: openmc.ZPlane, top: openmc.ZPlane
    ) -> tuple[list[openmc.Cell], Any]:
        """Rod channels (absorber above the tip, void below), and the region they occupy."""
        rods = self.design.rods
        if rods is None:
            return [], None
        absorber = self._m(rods.material, XSRegions.RODS)
        tip = openmc.ZPlane(z0=(self.design.L_active - rods.insertion_depth) * CM)
        cells: list[openmc.Cell] = []
        union: Any = None
        n = 1 if rods.ring_radius == 0.0 else rods.count
        for i in range(n):
            phi = 2.0 * math.pi * i / n
            cx, cy = rods.ring_radius * math.cos(phi) * CM, rods.ring_radius * math.sin(phi) * CM
            hole = -openmc.ZCylinder(x0=cx, y0=cy, r=rods.radius * CM) & +bottom & -top
            cells.append(openmc.Cell(name=f"rod{i}", fill=absorber, region=hole & +tip))
            cells.append(openmc.Cell(name=f"rod{i}_channel", region=hole & -tip))
            union = hole if union is None else union | hole
        return cells, union

    def geometry(self) -> openmc.Geometry:
        d, R = self.design, XSRegions
        r_ch = openmc.ZCylinder(r=self.R_ch * CM)
        r_core = openmc.ZCylinder(r=self.R_core * CM)
        r_out = openmc.ZCylinder(r=self.R_out * CM, boundary_type="vacuum")
        z_bot = openmc.ZPlane(z0=self.z_bot * CM, boundary_type="vacuum")
        z0 = openmc.ZPlane(z0=0.0)
        zL = openmc.ZPlane(z0=d.L_active * CM)
        z_top = openmc.ZPlane(z0=self.z_top * CM, boundary_type="vacuum")
        rod_cells, rods = self._rod_cells(z_bot, z_top)

        def outside_rods(region: Any) -> Any:
            return region if rods is None else region & ~rods

        cells: list[openmc.Cell] = []
        coat = d.fuel.coating_material
        inner: Any = None
        for name, _, r1 in self.regions.fuel_rings:
            outer = r_ch if r1 == self.regions.ring_radii[-1] else openmc.ZCylinder(r=r1 * CM)
            ring = -outer if inner is None else +inner & -outer
            lat = self._lattice(
                self._m(d.fuel.material, name), self._m(coat, name) if coat else None
            )
            cells.append(openmc.Cell(name=name, fill=lat, region=outside_rods(ring & +z0 & -zL)))
            inner = outer

        ax_mat = self._m(d.axial_reflector.material, R.AXIAL)
        ax_lat = self._lattice(ax_mat)
        cells += [
            openmc.Cell(name="axial_inlet", fill=ax_lat, region=outside_rods(-r_ch & +z_bot & -z0)),
            openmc.Cell(
                name="axial_outlet", fill=ax_lat, region=outside_rods(-r_ch & +zL & -z_top)
            ),
            openmc.Cell(
                name="border",
                fill=self._m(d.structure_material, R.BORDER),
                region=outside_rods(+r_ch & -r_core & +z0 & -zL),
            ),
            openmc.Cell(
                name="axial_inlet_solid",
                fill=ax_mat,
                region=outside_rods(+r_ch & -r_core & +z_bot & -z0),
            ),
            openmc.Cell(
                name="axial_outlet_solid",
                fill=ax_mat,
                region=outside_rods(+r_ch & -r_core & +zL & -z_top),
            ),
        ]
        cells += rod_cells

        refl = d.radial_reflector.material
        height = +z_bot & -z_top
        if d.drums is None:
            cells.append(
                openmc.Cell(
                    name="radial_reflector",
                    fill=self._m(refl, R.REFLECTOR),
                    region=+r_core & -r_out & height,
                )
            )
        else:
            Rc, rd = d.drum_center_radius, d.drums.radius
            a = openmc.ZCylinder(r=(Rc - rd) * CM)
            b = openmc.ZCylinder(r=(Rc + rd) * CM)
            drum_cells, drums = self._drum_cells(z_bot, z_top)
            cells += [
                openmc.Cell(
                    name="reflector_inner",
                    fill=self._m(refl, R.REFLECTOR_INNER),
                    region=+r_core & -a & height,
                ),
                openmc.Cell(
                    name="reflector_drums",
                    fill=self._m(refl, R.DRUMS),
                    region=+a & -b & height & ~drums,
                ),
                openmc.Cell(
                    name="reflector_outer",
                    fill=self._m(refl, R.REFLECTOR_OUTER),
                    region=+b & -r_out & height,
                ),
            ]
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
