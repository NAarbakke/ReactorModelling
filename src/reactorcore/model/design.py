"""The core design: lattice, fuel, reflectors, control and bypass cooling.

Each component is its own small class, which validates its own fields. :class:`CoreDesign` puts
them together and checks the rules that involve more than one component, e.g. whether the drums
fit inside the reflector.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.interpolate import PchipInterpolator

from reactorcore.errors import InputError
from reactorcore.model.checks import LENGTH_TOLERANCE, Check
from reactorcore.model.shapes import Rectangular, Round, Square

__all__ = [
    "AxialReflector",
    "Bypass",
    "ChannelLattice",
    "CoreDesign",
    "DrumWeightCurve",
    "Drums",
    "FuelSpec",
    "RadialReflector",
    "Rods",
    "Shaft",
]


@dataclass(frozen=True, slots=True)
class ChannelLattice:
    """Cylindrical axial coolant channels on a regular lattice.

    Channel count, void fraction, flow area and wetted perimeter are **derived** (Phase 2,
    ``reactorcore.geometry``), not entered.

    Attributes
    ----------
    d_channel : float
        Channel diameter [m].
    pitch : float
        Centre-to-centre pitch [m].
    lattice : {"hex", "square"}
        Lattice type.
    web_min : float
        Minimum web thickness between channels [m], a manufacturing limit. A design with
        ``pitch - d_channel < web_min`` is rejected.
    roughness : float
        Absolute wall roughness [m]. 0 = smooth (Filonenko); > 0 = Colebrook.
    border_width : float
        Reserved unchannelled border inside the outer boundary [m].
    """

    d_channel: float
    pitch: float
    lattice: Literal["hex", "square"]
    web_min: float
    roughness: float = 0.0
    border_width: float = 0.0

    def __post_init__(self) -> None:
        Check.positive("channels.d_channel", self.d_channel)
        Check.positive("channels.pitch", self.pitch)
        Check.non_negative("channels.web_min", self.web_min)
        Check.non_negative("channels.roughness", self.roughness)
        Check.non_negative("channels.border_width", self.border_width)
        if self.web < self.web_min - LENGTH_TOLERANCE:
            raise InputError(
                f"channels: web thickness pitch-d = {self.web * 1e3:.3f} mm is below the "
                f"manufacturing minimum web_min = {self.web_min * 1e3:.3f} mm"
            )
        if self.roughness >= self.d_channel / 2:
            raise InputError("channels.roughness must be << d_channel")

    @property
    def web(self) -> float:
        """Web thickness between adjacent channels, pitch − d [m]."""
        return self.pitch - self.d_channel


@dataclass(frozen=True, slots=True)
class FuelSpec:
    """Fuel element: a monolithic ceramic block, with an optional coating on the channel walls.

    Attributes
    ----------
    material : str
        Fuel material-card id. For a dispersion, the card names its matrix and particles.
    enrichment : float
        U-235 atom fraction in uranium [-] (0.1975 = 19.75%).
    enrichment_cap : float, optional
        Maximum allowed enrichment [-] (e.g. 0.20). Exceeding it is an input error.
    coating_material : str, optional
        Coating card id. Give it together with ``coating_thickness``.
    coating_thickness : float
        Coating thickness on the channel wall [m]. 0 = no coating.
    """

    material: str
    enrichment: float
    enrichment_cap: float | None = None
    coating_material: str | None = None
    coating_thickness: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.enrichment <= 1.0:
            raise InputError(f"fuel.enrichment must be in (0, 1], got {self.enrichment}")
        if self.enrichment_cap is not None:
            if not 0.0 < self.enrichment_cap <= 1.0:
                raise InputError("fuel.enrichment_cap must be in (0, 1]")
            if self.enrichment > self.enrichment_cap:
                raise InputError(
                    f"fuel.enrichment {self.enrichment} exceeds cap {self.enrichment_cap}"
                )
        Check.non_negative("fuel.coating_thickness", self.coating_thickness)
        if (self.coating_material is None) != (self.coating_thickness == 0.0):
            raise InputError("fuel: give coating_material and coating_thickness > 0 together")

    @property
    def has_coating(self) -> bool:
        return self.coating_material is not None


@dataclass(frozen=True, slots=True)
class RadialReflector:
    """Radial reflector annulus around the core. ``material`` card id, ``thickness`` [m]."""

    material: str
    thickness: float

    def __post_init__(self) -> None:
        Check.positive("radial_reflector.thickness", self.thickness)


@dataclass(frozen=True, slots=True)
class AxialReflector:
    """Axial reflectors at the inlet (bottom) and outlet (top) of the active length.

    The coolant channels continue through them, unfuelled. These lengths add friction and Δp, and
    only gamma heating.

    Attributes
    ----------
    material : str
        Reflector card id.
    thickness_inlet, thickness_outlet : float
        Reflector thicknesses [m]. 0 = none.
    unfuelled_length_inlet, unfuelled_length_outlet : float, optional
        Unfuelled channel lengths [m]. Default: equal to the reflector thicknesses.
    """

    material: str
    thickness_inlet: float
    thickness_outlet: float
    unfuelled_length_inlet: float | None = None
    unfuelled_length_outlet: float | None = None

    def __post_init__(self) -> None:
        Check.non_negative("axial_reflector.thickness_inlet", self.thickness_inlet)
        Check.non_negative("axial_reflector.thickness_outlet", self.thickness_outlet)
        if self.unfuelled_length_inlet is not None:
            Check.non_negative(
                "axial_reflector.unfuelled_length_inlet", self.unfuelled_length_inlet
            )
        if self.unfuelled_length_outlet is not None:
            Check.non_negative(
                "axial_reflector.unfuelled_length_outlet", self.unfuelled_length_outlet
            )

    @property
    def L_unfuelled_inlet(self) -> float:
        """Unfuelled channel length upstream of the active core [m]."""
        if self.unfuelled_length_inlet is None:
            return self.thickness_inlet
        return self.unfuelled_length_inlet

    @property
    def L_unfuelled_outlet(self) -> float:
        """Unfuelled channel length downstream of the active core [m]."""
        if self.unfuelled_length_outlet is None:
            return self.thickness_outlet
        return self.unfuelled_length_outlet


@dataclass(frozen=True, slots=True)
class DrumWeightCurve:
    """Blend weight w(θ) of the smeared drum model, tabulated instead of (1 − cos θ)/2.

    The diffusion layout smears each drum into two half-rings and blends the absorber between them
    with w: w = 0 puts it in the inner half (facing the core), w = 1 in the outer half. A table
    calibrated against OpenMC (``tools/drum_worth_curve.py``) makes the diffusion worth curve
    follow the explicit drums' S-curve. It fixes the shape of the curve, not the total worth.

    Interpolation is monotone cubic (PCHIP): smooth in θ, and never overshoots the table.

    Attributes
    ----------
    theta_deg : tuple of float
        Angles [deg], strictly increasing from 0 to 180.
    weight : tuple of float
        w at those angles: 0 at 0°, 1 at 180°, non-decreasing.
    source : str
        How the table was obtained (design, library, OpenMC statistics).
    """

    theta_deg: tuple[float, ...]
    weight: tuple[float, ...]
    source: str

    def __post_init__(self) -> None:
        t, w = self.theta_deg, self.weight
        if len(t) != len(w) or len(t) < 2:
            raise InputError("drums.weight_curve: theta_deg and weight need the same length (>= 2)")
        if t[0] != 0.0 or t[-1] != 180.0:
            raise InputError("drums.weight_curve: theta_deg must run from 0° to 180°")
        if any(b <= a for a, b in itertools.pairwise(t)):
            raise InputError("drums.weight_curve: theta_deg must be strictly increasing")
        if w[0] != 0.0 or w[-1] != 1.0:
            raise InputError("drums.weight_curve: need w(0°) = 0 and w(180°) = 1")
        if any(b < a for a, b in itertools.pairwise(w)) or min(w) < 0.0 or max(w) > 1.0:
            raise InputError("drums.weight_curve: weight must be non-decreasing within [0, 1]")
        if not self.source.strip():
            raise InputError("drums.weight_curve: give a source")

    def __call__(self, theta_deg: float) -> float:
        """w at ``theta_deg`` (clamped to [0°, 180°])."""
        theta = min(max(float(theta_deg), 0.0), 180.0)
        curve = PchipInterpolator(np.asarray(self.theta_deg), np.asarray(self.weight))
        return float(np.clip(curve(theta), 0.0, 1.0))


@dataclass(frozen=True, slots=True)
class Drums:
    """Control drums in the radial reflector, all at one common angle.

    Angle convention: θ = 0° has the absorber facing the core (most negative reactivity); θ = 180°
    has it facing out. The valid range is [0°, 180°], since the worth is symmetric about 0°.

    Attributes
    ----------
    n : int
        Number of drums.
    radius : float
        Drum radius [m].
    absorber_arc_deg : float
        Angular extent of the absorber on the drum surface [deg].
    absorber_material : str
        Absorber card id.
    theta_deg : float
        Common drum angle [deg]. The critical angle is solved for; this value is the starting guess,
        and is used directly in fixed-angle studies.
    center_radius : float, optional
        Radius of the circle of drum centres [m]. Default: the middle of the radial reflector.
    absorber_thickness : float, optional
        Radial thickness of the absorber layer on the drum surface [m]. Default: 0.2 × radius
        (illustrative). The drum body is the radial reflector material.
    weight_curve : DrumWeightCurve, optional
        Tabulated blend weight of the smeared drums in the diffusion model. Default: the cosine
        blend (1 − cos θ)/2. The OpenMC model always has explicit drums.
    """

    n: int
    radius: float
    absorber_arc_deg: float
    absorber_material: str
    theta_deg: float = 90.0
    center_radius: float | None = None
    absorber_thickness: float | None = None
    weight_curve: DrumWeightCurve | None = None

    def __post_init__(self) -> None:
        if self.n < 1:
            raise InputError("drums.n must be >= 1")
        Check.positive("drums.radius", self.radius)
        if not 0.0 < self.absorber_arc_deg <= 360.0:
            raise InputError("drums.absorber_arc_deg must be in (0, 360]")
        Check.in_range("drums.theta_deg", self.theta_deg, 0.0, 180.0)
        if self.center_radius is not None:
            Check.positive("drums.center_radius", self.center_radius)
        if self.absorber_thickness is not None:
            Check.in_range("drums.absorber_thickness", self.absorber_thickness, 0.0, self.radius)
            Check.positive("drums.absorber_thickness", self.absorber_thickness)

    @property
    def t_absorber(self) -> float:
        """Absorber layer thickness [m] (the default if not given)."""
        return self.absorber_thickness if self.absorber_thickness is not None else 0.2 * self.radius

    @property
    def absorber_area(self) -> float:
        """Cross-section area of one drum's absorber layer [m²] (an annular sector)."""
        r, t = self.radius, self.t_absorber
        return math.radians(self.absorber_arc_deg) / 2.0 * (r * r - (r - t) ** 2)


@dataclass(frozen=True, slots=True)
class Rods:
    """Axially inserted control rods (inserted from the outlet end).

    Attributes
    ----------
    count : int
        Number of rods.
    ring_radius : float
        Radius of the circle the rods sit on [m]. 0 = one central rod.
    radius : float
        Rod radius [m].
    insertion_depth : float
        Insertion into the active core [m], from 0 to L_active.
    material : str
        Absorber card id.
    """

    count: int
    ring_radius: float
    radius: float
    insertion_depth: float
    material: str

    def __post_init__(self) -> None:
        if self.count < 1:
            raise InputError("rods.count must be >= 1")
        Check.non_negative("rods.ring_radius", self.ring_radius)
        Check.positive("rods.radius", self.radius)
        Check.non_negative("rods.insertion_depth", self.insertion_depth)


@dataclass(frozen=True, slots=True)
class Shaft:
    """A solid shaft on the core axis, through the core and both axial reflectors.

    It takes the place of fuel and channels, so the fuelled core becomes an annulus.

    Attributes
    ----------
    diameter : float
        Shaft diameter [m].
    material : str
        Card id of the shaft material.
    """

    diameter: float
    material: str = "in718"

    def __post_init__(self) -> None:
        Check.positive("shaft.diameter", self.diameter)

    @property
    def radius(self) -> float:
        """Shaft radius [m]."""
        return self.diameter / 2.0


@dataclass(frozen=True, slots=True)
class Bypass:
    """Reflector and drum cooling, plus the heat deposited outside the fuel.

    Attributes
    ----------
    mdot_fraction : float
        Fraction of the inlet ṁ routed through the reflector and drum passages [-].
    power_fraction_outside_fuel : float
        Fraction of P deposited outside the fuel (gamma and neutron heating of the reflector, drums
        and structure) [-].
    passage_d : float
        Equivalent hydraulic diameter of the bypass passages [m] (lumped model, plan issue 14).
    """

    mdot_fraction: float = 0.0
    power_fraction_outside_fuel: float = 0.0
    passage_d: float = 0.01

    def __post_init__(self) -> None:
        Check.fraction("bypass.mdot_fraction", self.mdot_fraction)
        Check.fraction("bypass.power_fraction_outside_fuel", self.power_fraction_outside_fuel)
        Check.positive("bypass.passage_d", self.passage_d)


@dataclass(frozen=True, slots=True)
class CoreDesign:
    """A complete core design.

    Attributes
    ----------
    shape : Round | Square | Rectangular
        Outer cross-section of the fuelled core.
    L_active : float
        Active (fuelled) length [m].
    channels : ChannelLattice
    fuel : FuelSpec
    radial_reflector : RadialReflector
    axial_reflector : AxialReflector
    structure_material : str
        Card id of the structural material (used in neutronics mixing).
    drums : Drums, optional
    rods : Rods, optional
        At least one of drums or rods is required.
    orifice_K : tuple[float, ...], optional
        Inlet orifice loss coefficient per radial ring [-], innermost first. Its length must equal
        ``SolverSettings.n_rings``; the solver checks this.
    bypass : Bypass
    shaft : Shaft, optional
        A shaft through the core centre. Default: none.
    """

    shape: Round | Square | Rectangular
    L_active: float
    channels: ChannelLattice
    fuel: FuelSpec
    radial_reflector: RadialReflector
    axial_reflector: AxialReflector
    structure_material: str
    drums: Drums | None = None
    rods: Rods | None = None
    orifice_K: tuple[float, ...] | None = None
    bypass: Bypass = field(default_factory=Bypass)
    shaft: Shaft | None = None

    def __post_init__(self) -> None:
        Check.positive("design.L_active", self.L_active)
        if self.drums is None and self.rods is None:
            raise InputError("design: at least one of drums or rods is required for control")
        self._check_lattice_fits()
        if self.orifice_K is not None:
            for i, k in enumerate(self.orifice_K):
                Check.non_negative(f"design.orifice_K[{i}]", k)
        if self.drums is not None:
            self._check_drums_fit(self.drums)
        if self.rods is not None:
            self._check_rods_fit(self.rods)
        if self.shaft is not None:
            self._check_shaft_fits(self.shaft)

    # --- cross-component checks -----------------------------------------------------------
    def _check_lattice_fits(self) -> None:
        free_width = self.shape.min_dimension - 2 * self.channels.border_width
        if free_width <= 0:
            raise InputError("channels.border_width leaves no room for channels")
        if self.channels.pitch >= free_width:
            raise InputError("channels.pitch is larger than the channelled region")

    def _check_drums_fit(self, drums: Drums) -> None:
        R_core = self.R_core_equivalent
        t = self.radial_reflector.thickness
        Rc = self.drum_center_radius
        if (
            Rc - drums.radius < R_core - LENGTH_TOLERANCE
            or Rc + drums.radius > R_core + t + LENGTH_TOLERANCE
        ):
            raise InputError(
                f"drums (radius {drums.radius} m at centre radius {Rc:.4f} m) do not fit inside "
                f"the "
                f"radial reflector [{R_core:.4f}, {R_core + t:.4f}] m"
            )
        chord_between_centres = 2 * Rc * math.sin(math.pi / drums.n)
        if drums.n > 1 and chord_between_centres < 2 * drums.radius:
            raise InputError(
                f"{drums.n} drums of radius {drums.radius} m overlap at centre radius {Rc:.4f} m"
            )

    def _check_rods_fit(self, rods: Rods) -> None:
        if rods.ring_radius + rods.radius > self.R_core_equivalent:
            raise InputError("rods lie outside the core")
        if rods.insertion_depth > self.L_active:
            raise InputError("rods.insertion_depth exceeds L_active")

    def _check_shaft_fits(self, shaft: Shaft) -> None:
        fuelled = self.shape.min_dimension / 2 - self.channels.border_width - shaft.radius
        if fuelled <= self.channels.pitch:
            raise InputError("shaft.diameter leaves no room for fuel around the shaft")
        rods = self.rods
        if rods is not None and rods.ring_radius - rods.radius < shaft.radius - LENGTH_TOLERANCE:
            raise InputError("rods.ring_radius: the rods run into the shaft")

    # --- derived quantities ---------------------------------------------------------------
    @property
    def R_core_equivalent(self) -> float:
        """Equivalent-area core radius [m]. Exact for a round core."""
        return self.shape.equivalent_radius

    @property
    def drum_center_radius(self) -> float:
        """Radius of the circle of drum centres [m]. Default: mid-reflector."""
        if self.drums is None or self.drums.center_radius is None:
            return self.R_core_equivalent + self.radial_reflector.thickness / 2
        return self.drums.center_radius

    @property
    def R_shaft(self) -> float:
        """Shaft radius [m]; 0 without a shaft."""
        return self.shaft.radius if self.shaft is not None else 0.0

    def material_ids(self) -> list[str]:
        """Every material card id the design refers to (sorted, unique)."""
        ids = {
            self.fuel.material,
            self.radial_reflector.material,
            self.axial_reflector.material,
            self.structure_material,
        }
        if self.fuel.coating_material:
            ids.add(self.fuel.coating_material)
        if self.drums:
            ids.add(self.drums.absorber_material)
        if self.rods:
            ids.add(self.rods.material)
        if self.shaft:
            ids.add(self.shaft.material)
        return sorted(ids)
