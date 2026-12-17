"""Cross-section regions: where a material gets its own set of group constants.

One constant set per material for the whole core misses the spectrum change across the core: the
fuel next to the BeO reflector sees neutrons the reflector has slowed down, the interior does not
(Phase 3 cross-check: the edge power spike and 20 % of the drum worth were lost). So the constants
are generated, and used, per (material, region):

==================  =====================================================================
region              where
==================  =====================================================================
``fuel_0`` …        radial rings of the channelled fuel cylinder, ``fuel_0`` innermost;
                    the outer rings are ``EDGE_WIDTHS`` wide, measured in from R_ch.
                    The coating belongs to the ring of its fuel.
``border``          the unchannelled border R_ch < r < R_core
``axial``           both axial reflectors (channelled and solid parts), r < R_core
``reflector_inner`` radial reflector between the core and the drums
``drums``           the drum annulus R_c ± r_d (drum bodies, absorbers, reflector between)
``reflector_outer`` radial reflector outside the drums
``reflector``       the whole radial reflector when there are no drums
``rods``            control rod absorber (wherever it is)
``shaft``           the central shaft, full height
``flood``           water in channels, rod holes and around the core (flooding analysis)
==================  =====================================================================

The library key of a material in a region is ``"<material>@<region>"``; a library without that key
falls back to the plain material table (:meth:`XSLibrary.table_for`). The scheme is shared by the
diffusion layout and the OpenMC model that generates the constants, so the two always agree.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["XSRegions"]

#: Widths of the outer fuel rings [m], measured inward from R_ch, outermost first. 15 mm is a few
#: thermal-group mean free paths in the fuel, where the reflector-returned neutrons are absorbed;
#: 50 mm covers the epithermal transition.
EDGE_WIDTHS = (0.015, 0.035)


@dataclass(frozen=True)
class XSRegions:
    """Fuel ring boundaries plus the fixed region names.

    Attributes
    ----------
    ring_radii : tuple of float
        Outer radius of each fuel ring [m], ascending; the last is R_ch.
    R_inner : float
        Inner radius of the first ring [m]: the shaft radius, 0 without a shaft.
    """

    ring_radii: tuple[float, ...]
    R_inner: float = 0.0

    BORDER = "border"
    AXIAL = "axial"
    REFLECTOR = "reflector"
    REFLECTOR_INNER = "reflector_inner"
    DRUMS = "drums"
    REFLECTOR_OUTER = "reflector_outer"
    RODS = "rods"
    SHAFT = "shaft"
    FLOOD = "flood"
    SEPARATOR = "@"

    @classmethod
    def for_radius(
        cls, R_ch: float, edge_widths: tuple[float, ...] = EDGE_WIDTHS, R_inner: float = 0.0
    ) -> XSRegions:
        """Rings for a channelled radius ``R_ch``; rings that do not fit are dropped."""
        radii = [R_ch]
        r = R_ch
        for w in edge_widths:
            r -= w
            if r <= R_inner:
                break
            radii.append(r)
        return cls(tuple(sorted(radii)), R_inner)

    @property
    def fuel_rings(self) -> list[tuple[str, float, float]]:
        """(name, r_inner, r_outer) of every fuel ring, innermost first."""
        inner = (self.R_inner, *self.ring_radii[:-1])
        return [
            (f"fuel_{i}", r0, r1)
            for i, (r0, r1) in enumerate(zip(inner, self.ring_radii, strict=True))
        ]

    @classmethod
    def key(cls, material: str, region: str | None) -> str:
        return material if region is None else f"{material}{cls.SEPARATOR}{region}"

    @classmethod
    def split(cls, key: str) -> tuple[str, str | None]:
        material, sep, region = key.partition(cls.SEPARATOR)
        return material, (region if sep else None)
