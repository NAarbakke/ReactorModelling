"""R-Z neutronics layout of a core design: mesh, zones and material volume fractions per cell.

Zones (fast fidelity, smeared R-Z; non-round cores use the equivalent-area cylinder):

=====================  ======================  =====================================================
zone                   extent                  composition (volume fractions)
=====================  ======================  =====================================================
fuel rings             r < R_ch, 0 < z < L     fuel, coating and void from the unit cell; split
                                               into the cross-section regions' fuel rings
border                 R_ch < r < R_core       structure material (the unchannelled border carries
                       0 < z < L               no fuel, matching the thermal-hydraulics)
axial reflector        r < R_ch, below/above   reflector with the channel void fraction (channels
                                               run through it); solid outside R_ch
radial reflector       R_core < r < R_out      reflector, full height
drum half-rings        R_c − r_d < r < R_c     reflector + absorber; the absorber sits in the inner
                       and R_c < r < R_c + r_d half when facing the core (θ = 0°), in the outer half
                                               when facing out (θ = 180°), blended with w(θ)
rods (overlay)         ring ± r_rod, all z     rod channel fraction f = n π r²/A_ring (ring widened
                                               until f ≤ 0.5: diffusion cannot treat pure void);
                                               absorber from z = L − depth up to the top, void below
shaft                  r < R_shaft, all z      shaft material; the fuel rings then start at R_shaft
water (flooding only)  open volumes            water_fraction × the void fraction of every zone
surrounding water      20 cm outside every     water, when the reactor is submerged (thicker water
(flooding only)        outer surface           adds no reactivity)
=====================  ======================  =====================================================

Every zone carries a cross-section region (:mod:`.regions`): each material in it uses the
library's constants for that region, so the fuel edge ring and the reflector parts get the
spectrum they see in the OpenMC model. The rod absorber is always in the ``rods`` region.

Drum weight (plan issue 11): composition(θ) = (1 − w) · c_in + w · c_out, w(θ) = (1 − cos θ)/2, or
the design's tabulated ``drums.weight_curve`` (calibrated against OpenMC) when it has one.
Outer boundaries are vacuum (Marshak) on the reflector surfaces; the axis is symmetric.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from reactorcore.errors import ModelWarning, Severity, WarningCode
from reactorcore.geometry.core_geometry import CoreGeometry
from reactorcore.geometry.mesh import StructuredMesh, edges_for_zones
from reactorcore.model.design import CoreDesign, DrumWeightCurve
from reactorcore.model.flooding import Flooding
from reactorcore.model.settings import SolverSettings
from reactorcore.model.shapes import Rectangular, Round
from reactorcore.neutronics.regions import XSRegions

__all__ = ["CoreNeutronicsLayout", "Zone", "drum_weight"]

FloatArray = npt.NDArray[np.float64]

#: Library key of liquid water.
WATER = "water"
#: Thickness of the water modelled around a submerged reactor [m].
WATER_JACKET = 0.20
#: Mesh cells across that water: thin next to the reactor, where the flux falls off.
JACKET_EDGES = (0.01, 0.03, 0.07, 0.12, WATER_JACKET)


def drum_weight(theta_deg: float, curve: DrumWeightCurve | None = None) -> float:
    """Drum blend weight: 0 with the absorber facing the core, 1 facing out.

    ``curve`` (tabulated, calibrated against OpenMC) when given, else (1 − cos θ)/2.
    """
    if curve is not None:
        return curve(theta_deg)
    return 0.5 * (1.0 - math.cos(math.radians(theta_deg)))


@dataclass(frozen=True)
class Zone:
    """A rectangle in (r, z) with a material composition.

    Attributes
    ----------
    name : str
    r, z : tuple of float
        Extent [m].
    composition : dict of str to float
        Material volume fractions (the rest is void). For drum zones, the absorber-facing-core
        composition.
    composition_out : dict of str to float, optional
        Drum zones only: the absorber-facing-out composition.
    channelled : bool
        True where coolant channels run axially (for an axial streaming correction).
    region : str, optional
        Cross-section region of the zone's materials (:class:`XSRegions`).
    material_regions : dict of str to str
        Per-material exceptions to ``region`` (the rod absorber is always in ``rods``).
    """

    name: str
    r: tuple[float, float]
    z: tuple[float, float]
    composition: Mapping[str, float]
    composition_out: Mapping[str, float] | None = None
    channelled: bool = False
    region: str | None = None
    material_regions: Mapping[str, str] = field(default_factory=dict)

    def region_for(self, material: str) -> str | None:
        """Cross-section region of ``material`` in this zone (see :mod:`.regions`)."""
        return self.material_regions.get(material, self.region)

    def composition_at(self, w: float) -> dict[str, float]:
        """Composition at drum blend weight ``w`` (see :func:`drum_weight`)."""
        if self.composition_out is None:
            return dict(self.composition)
        keys = set(self.composition) | set(self.composition_out)
        return {
            m: (1 - w) * self.composition.get(m, 0.0) + w * self.composition_out.get(m, 0.0)
            for m in keys
        }


@dataclass(frozen=True)
class CoreNeutronicsLayout:
    """Mesh plus a zone index per cell.

    Attributes
    ----------
    mesh : StructuredMesh
    zones : list of Zone
    zone_index : ndarray of int, shape (nz, nr)
    R_channelled, R_core, R_outer, L_active : float
        Key radii and the active length [m]; z = 0 at the bottom (inlet) of the active core.
    fuel_material : str
    fuel_enrichment : float
    regions : XSRegions
        Cross-section regions (fuel rings); every zone carries its region name.
    warnings : list of ModelWarning
    drum_curve : DrumWeightCurve, optional
        Tabulated drum blend weight (default: the cosine blend).
    """

    mesh: StructuredMesh
    zones: list[Zone]
    zone_index: npt.NDArray[np.intp]
    R_channelled: float
    R_core: float
    R_outer: float
    L_active: float
    fuel_material: str
    fuel_enrichment: float
    regions: XSRegions
    warnings: list[ModelWarning] = field(default_factory=list)
    drum_curve: DrumWeightCurve | None = None

    # --- construction -----------------------------------------------------------------------
    @classmethod
    def from_design(
        cls,
        design: CoreDesign,
        settings: SolverSettings | None = None,
        flooding: Flooding | None = None,
    ) -> CoreNeutronicsLayout:
        settings = settings or SolverSettings()
        warnings: list[ModelWarning] = []
        if not isinstance(design.shape, Round):
            msg = "non-round core modelled as the equivalent-area cylinder in R-Z neutronics"
            sev = Severity.WARNING
            if isinstance(design.shape, Rectangular):
                aspect = max(design.shape.W, design.shape.H) / min(design.shape.W, design.shape.H)
                if aspect > 1.5:
                    msg += f"; rectangle aspect ratio {aspect:.2f} > 1.5, the R-Z model is poor"
                    sev = Severity.SEVERE
            warnings.append(ModelWarning(WarningCode.EQUIVALENT_CYLINDER, msg, severity=sev))

        geo = CoreGeometry.from_design(design)
        cell = geo.cell
        f_fuel = cell.fuel_area / cell.area
        f_coat = cell.coating_area / cell.area
        f_void = cell.flow_area / cell.area
        R_ch, R_core, R_sh = geo.R_channelled, design.R_core_equivalent, design.R_shaft
        wet = flooding.water_fraction if flooding is not None else 0.0
        channel_water = {WATER: f_void * wet} if wet > 0.0 else {}
        R_out = R_core + design.radial_reflector.thickness
        L = design.L_active
        ax = design.axial_reflector
        z_bot, z_top = -ax.thickness_inlet, L + ax.thickness_outlet
        refl, ax_refl = design.radial_reflector.material, ax.material

        fuel_comp = {design.fuel.material: f_fuel}
        if design.fuel.coating_material is not None:
            fuel_comp[design.fuel.coating_material] = f_coat
        fuel_comp |= channel_water
        water_region = {WATER: XSRegions.FLOOD}
        regions = XSRegions.for_radius(R_ch, R_inner=R_sh)
        R = XSRegions
        zones = [
            Zone(
                name,
                (r0, r1),
                (0.0, L),
                fuel_comp,
                channelled=True,
                region=name,
                material_regions=water_region,
            )
            for name, r0, r1 in regions.fuel_rings
        ]
        zones += [
            Zone(
                "border",
                (R_ch, R_core),
                (0.0, L),
                {design.structure_material: 1.0},
                region=R.BORDER,
            ),
            Zone(
                "axial_reflector_inlet",
                (R_sh, R_ch),
                (z_bot, 0.0),
                {ax_refl: 1.0 - f_void, **channel_water},
                channelled=True,
                region=R.AXIAL,
                material_regions=water_region,
            ),
            Zone(
                "axial_reflector_inlet_solid",
                (R_ch, R_core),
                (z_bot, 0.0),
                {ax_refl: 1.0},
                region=R.AXIAL,
            ),
            Zone(
                "axial_reflector_outlet",
                (R_sh, R_ch),
                (L, z_top),
                {ax_refl: 1.0 - f_void, **channel_water},
                channelled=True,
                region=R.AXIAL,
                material_regions=water_region,
            ),
            Zone(
                "axial_reflector_outlet_solid",
                (R_ch, R_core),
                (L, z_top),
                {ax_refl: 1.0},
                region=R.AXIAL,
            ),
        ]
        r_breaks = [0.0, *regions.ring_radii, R_core]
        if design.shaft is not None:
            zones.append(
                Zone(
                    "shaft",
                    (0.0, R_sh),
                    (z_bot, z_top),
                    {design.shaft.material: 1.0},
                    region=R.SHAFT,
                )
            )
            r_breaks.append(R_sh)
        if design.drums is not None:
            dr = design.drums
            Rc, rd = design.drum_center_radius, dr.radius
            a_in = math.pi * (Rc**2 - (Rc - rd) ** 2)
            a_out = math.pi * ((Rc + rd) ** 2 - Rc**2)
            f_in = dr.n * dr.absorber_area / a_in
            f_out = dr.n * dr.absorber_area / a_out
            absorber = dr.absorber_material
            zones += [
                Zone(
                    "radial_reflector_inner",
                    (R_core, Rc - rd),
                    (z_bot, z_top),
                    {refl: 1.0},
                    region=R.REFLECTOR_INNER,
                ),
                Zone(
                    "drums_inner_half",
                    (Rc - rd, Rc),
                    (z_bot, z_top),
                    {refl: 1.0 - f_in, absorber: f_in},
                    composition_out={refl: 1.0},
                    region=R.DRUMS,
                ),
                Zone(
                    "drums_outer_half",
                    (Rc, Rc + rd),
                    (z_bot, z_top),
                    {refl: 1.0},
                    composition_out={refl: 1.0 - f_out, absorber: f_out},
                    region=R.DRUMS,
                ),
                Zone(
                    "radial_reflector_outer",
                    (Rc + rd, R_out),
                    (z_bot, z_top),
                    {refl: 1.0},
                    region=R.REFLECTOR_OUTER,
                ),
            ]
            r_breaks += [Rc - rd, Rc, Rc + rd, R_out]
            warnings.append(
                ModelWarning(
                    WarningCode.APPROXIMATION,
                    "control drums smeared into two reflector half-rings with the angle weight "
                    "w = (1 - cos θ)/2 (uncalibrated against Monte Carlo)",
                    severity=Severity.INFO,
                )
            )
        else:
            zones.append(
                Zone(
                    "radial_reflector",
                    (R_core, R_out),
                    (z_bot, z_top),
                    {refl: 1.0},
                    region=R.REFLECTOR,
                )
            )
            r_breaks.append(R_out)

        z_breaks = [z_bot, 0.0, L, z_top]
        if flooding is not None and flooding.submerged:
            R_wet = R_out + WATER_JACKET
            z_lo, z_hi = z_bot - WATER_JACKET, z_top + WATER_JACKET
            jacket = {
                "water_outside": ((R_out, R_wet), (z_bot, z_top)),
                "water_below": ((0.0, R_wet), (z_lo, z_bot)),
                "water_above": ((0.0, R_wet), (z_top, z_hi)),
            }
            zones += [
                Zone(name, r, z, {WATER: 1.0}, region=R.FLOOD) for name, (r, z) in jacket.items()
            ]
        rods = design.rods
        rod_ring: tuple[float, float] | None = None
        if rods is not None:
            rod_ring = cls._rod_ring(rods.ring_radius, rods.radius, rods.count, R_sh)
            r0, r1 = rod_ring
            r_breaks += [r0, r1]
            z_breaks.append(L - rods.insertion_depth)

        h_r = R_core / settings.nr_neutronics
        h_z = L / settings.nz_neutronics
        r_edges = edges_for_zones(sorted(set(r_breaks)), h_r)
        z_edges = edges_for_zones(sorted(set(z_breaks)), h_z)
        if flooding is not None and flooding.submerged:
            steps = np.array(JACKET_EDGES)
            r_edges = np.concatenate([r_edges, R_out + steps])
            z_edges = np.concatenate([z_bot - steps[::-1], z_edges, z_top + steps])
        mesh = StructuredMesh(r_edges, z_edges, "cylindrical")

        rc, zc = mesh.r_centres, mesh.z_centres
        index = np.full(mesh.shape, -1, dtype=np.intp)
        for i, zone in enumerate(zones):
            in_r = (rc > zone.r[0]) & (rc < zone.r[1])
            in_z = (zc > zone.z[0]) & (zc < zone.z[1])
            index[np.ix_(in_z, in_r)] = i
        if np.any(index < 0):
            raise AssertionError("neutronics layout: a mesh cell is not covered by any zone")

        if rods is not None and rod_ring is not None:
            index, zones = cls._overlay_rods(
                mesh,
                index,
                zones,
                rod_ring,
                rods.count,
                rods.radius,
                rods.material,
                (L - rods.insertion_depth, z_top),
                z_bot,
                wet,
            )
        return cls(
            mesh,
            zones,
            index,
            R_ch,
            R_core,
            R_out,
            L,
            design.fuel.material,
            design.fuel.enrichment,
            regions,
            warnings,
            design.drums.weight_curve if design.drums is not None else None,
        )

    #: Largest rod-channel volume fraction in the smeared rod ring. Diffusion cannot represent a
    #: pure void (D → ∞), so a withdrawn rod channel is smeared over at least twice its area.
    MAX_ROD_FRACTION = 0.5

    @classmethod
    def _rod_ring(
        cls, ring_radius: float, radius: float, count: int, R_shaft: float = 0.0
    ) -> tuple[float, float]:
        """Annulus [r0, r1] the rods are smeared over: ring ± radius, widened until f ≤ 0.5
        (outward only, where it would otherwise reach into the shaft)."""
        r0, r1 = cls._free_rod_ring(ring_radius, radius, count)
        if r0 >= R_shaft:
            return r0, r1
        need = count * math.pi * radius**2 / cls.MAX_ROD_FRACTION
        return R_shaft, max(r1, math.sqrt(R_shaft**2 + need / math.pi))

    @classmethod
    def _free_rod_ring(cls, ring_radius: float, radius: float, count: int) -> tuple[float, float]:
        area = count * math.pi * radius**2
        r0, r1 = max(0.0, ring_radius - radius), ring_radius + radius
        need = area / cls.MAX_ROD_FRACTION
        if math.pi * (r1**2 - r0**2) >= need:
            return r0, r1
        if ring_radius <= radius:  # central rod(s): a disc
            return 0.0, math.sqrt(need / math.pi)
        # widen symmetrically about the ring: π((R+a)² − (R−a)²) = 4πRa
        half = need / (4.0 * math.pi * ring_radius)
        if half > ring_radius:
            return 0.0, math.sqrt(need / math.pi)
        return ring_radius - half, ring_radius + half

    @staticmethod
    def _overlay_rods(
        mesh: StructuredMesh,
        index: npt.NDArray[np.intp],
        zones: list[Zone],
        ring: tuple[float, float],
        count: int,
        radius: float,
        material: str,
        z_rod: tuple[float, float],
        z_bot: float,
        water_fraction: float,
    ) -> tuple[npt.NDArray[np.intp], list[Zone]]:
        """Replace the cells in the rod ring by zones with the rod channels mixed in: absorber over
        ``z_rod``, else empty (or flooded). Water around a submerged reactor is left alone."""
        a_ring = math.pi * (ring[1] ** 2 - ring[0] ** 2)
        f = min(1.0, count * math.pi * radius**2 / a_ring)
        zones = list(zones)
        rc, zc = mesh.r_centres, mesh.z_centres
        in_ring = (rc > ring[0]) & (rc < ring[1])
        new_ids: dict[tuple[int, bool], int] = {}
        out = index.copy()
        for iz in range(mesh.nz):
            if not z_bot < zc[iz] < z_rod[1]:
                continue
            inserted = zc[iz] > z_rod[0]
            for ir in np.nonzero(in_ring)[0]:
                key = (int(index[iz, ir]), bool(inserted))
                if key not in new_ids:
                    base = zones[key[0]]
                    comp = {m: v * (1.0 - f) for m, v in base.composition.items()}
                    if inserted:
                        comp[material] = comp.get(material, 0.0) + f
                    elif water_fraction > 0.0:
                        comp[WATER] = comp.get(WATER, 0.0) + f * water_fraction
                    suffix = "rod_in" if inserted else "rod_channel"
                    zones.append(
                        Zone(
                            f"{base.name}+{suffix}",
                            base.r,
                            base.z,
                            comp,
                            channelled=base.channelled,
                            region=base.region,
                            material_regions={
                                **base.material_regions,
                                material: XSRegions.RODS,
                                WATER: XSRegions.FLOOD,
                            },
                        )
                    )
                    new_ids[key] = len(zones) - 1
                out[iz, ir] = new_ids[key]
        return out, zones

    # --- queries ----------------------------------------------------------------------------
    @property
    def materials(self) -> list[str]:
        names: set[str] = set()
        for z in self.zones:
            names |= set(z.composition)
            if z.composition_out:
                names |= set(z.composition_out)
        return sorted(names)

    def fractions(self, theta_deg: float) -> dict[str, FloatArray]:
        """Volume fraction of each material in every cell, shape (nz, nr), at drum angle θ."""
        w = drum_weight(theta_deg, self.drum_curve)
        per_zone = [z.composition_at(w) for z in self.zones]
        out: dict[str, FloatArray] = {}
        for m in self.materials:
            table = np.array([c.get(m, 0.0) for c in per_zone])
            out[m] = table[self.zone_index]
        return out

    def region_of(self, iz: int, ir: int, material: str) -> str | None:
        """Cross-section region of ``material`` in mesh cell (iz, ir)."""
        return self.zones[int(self.zone_index[iz, ir])].region_for(material)

    def region_masks(self, material: str) -> dict[str | None, npt.NDArray[np.bool_]]:
        """Cells grouped by the cross-section region ``material`` has in them."""
        per_zone = [z.region_for(material) for z in self.zones]
        out: dict[str | None, npt.NDArray[np.bool_]] = {}
        for region in dict.fromkeys(per_zone):
            ids = [i for i, r in enumerate(per_zone) if r == region]
            out[region] = np.isin(self.zone_index, ids)
        return out

    @property
    def channelled(self) -> npt.NDArray[np.bool_]:
        flags = np.array([z.channelled for z in self.zones])
        return np.asarray(flags[self.zone_index], dtype=bool)

    @property
    def fuel_cells(self) -> npt.NDArray[np.bool_]:
        """Cells that contain fuel."""
        return self.fractions(90.0)[self.fuel_material] > 0.0

    @property
    def z_offset(self) -> float:
        """z of the mesh's bottom edge (−inlet reflector thickness) [m]."""
        return float(self.mesh.z_edges[0])
