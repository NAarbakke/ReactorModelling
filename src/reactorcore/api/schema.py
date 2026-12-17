"""The input forms of the front end, described once here.

Groups follow the scenario data model (operating point, then ``CoreDesign`` in field order, then
requirements and settings). Each field names its scenario path, its display unit with the factor
from SI (``display = SI × scale``), sensible bounds and step, and, for selects, the allowed
values. The server still validates every scenario (``Scenario.from_dict``); the bounds here only
keep the controls in a useful range.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

__all__ = ["FieldSpec", "InputGroup", "InputSchema", "Option"]

Kind = Literal["number", "integer", "select", "boolean"]

#: Material card categories allowed in each role.
ROLE_CATEGORIES: dict[str, set[str]] = {
    "fuel": {"fuel"},
    "coating": {"coating", "structure"},
    "structure": {"coating", "structure"},
    "reflector": {"reflector"},
    "absorber": {"absorber"},
    "shaft": {"shaft", "structure", "coating"},
}


@dataclass(frozen=True)
class Option:
    """One choice of a select. ``needs_prescribed``: no cross sections, so only usable with the
    prescribed power shape."""

    value: str | float | None
    label: str
    needs_prescribed: bool = False


@dataclass(frozen=True)
class FieldSpec:
    path: str
    label: str
    kind: Kind = "number"
    unit: str = ""
    scale: float = 1.0
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple[Option, ...] | None = None
    nullable: bool = False  # number fields: empty means null (e.g. "use the material's limit")
    when: tuple[str, str] | None = None  # shown only when the scenario value at path == value
    help: str = ""


@dataclass(frozen=True)
class InputGroup:
    id: str
    label: str
    section: Literal["operation", "design", "requirements", "settings"]
    fields: tuple[FieldSpec, ...]
    optional: str | None = None  # scenario path of a block that may be absent (e.g. design.drums)
    default: Mapping[str, object] | None = None  # the block to add when it is switched on


@dataclass(frozen=True)
class InputSchema:
    groups: tuple[InputGroup, ...] = field(default_factory=tuple)

    @classmethod
    def build(
        cls,
        card_ids: Sequence[str],
        xs_ids: Sequence[str],
        categories: Mapping[str, str] | None = None,
    ) -> InputSchema:
        """The schema for the available material cards and cross-section materials."""

        def materials(role: str, nullable: bool = False) -> tuple[Option, ...]:
            allowed = ROLE_CATEGORIES[role]
            ids = [
                m for m in sorted(card_ids) if categories is None or categories.get(m) in allowed
            ]
            opts = [Option(m, m, needs_prescribed=m not in xs_ids) for m in ids]
            if nullable:
                opts.insert(0, Option(None, "none"))
            return tuple(opts)

        def mat(path: str, label: str, role: str, nullable: bool = False) -> FieldSpec:
            return FieldSpec(path, label, "select", options=materials(role, nullable))

        F = FieldSpec
        d = "design."
        groups = (
            InputGroup("operating_point", "Operating point", "operation", (
                F("inlet.p0", "Inlet total pressure", unit="MPa", scale=1e-6, min=0.1, max=20,
                  step=0.05),
                F("inlet.T0", "Inlet total temperature", unit="K", min=250, max=1200, step=5),
                F("inlet.mdot", "Mass flow", unit="kg/s", min=0.1, max=500, step=0.5),
                F("demand.P", "Thermal power", unit="MW", scale=1e-6, min=0, max=500, step=0.1),
            )),
            InputGroup("shape", "Core shape", "design", (
                F(d + "shape.kind", "Cross-section", "select", options=(
                    Option("round", "round"), Option("square", "square"),
                    Option("rectangular", "rectangular"))),
                F(d + "shape.D", "Diameter", unit="cm", scale=100, min=5, max=300, step=0.5,
                  when=(d + "shape.kind", "round")),
                F(d + "shape.side", "Side", unit="cm", scale=100, min=5, max=300, step=0.5,
                  when=(d + "shape.kind", "square")),
                F(d + "shape.W", "Width", unit="cm", scale=100, min=5, max=300, step=0.5,
                  when=(d + "shape.kind", "rectangular")),
                F(d + "shape.H", "Height", unit="cm", scale=100, min=5, max=300, step=0.5,
                  when=(d + "shape.kind", "rectangular")),
                F(d + "L_active", "Active length", unit="cm", scale=100, min=5, max=300,
                  step=0.5),
            )),
            InputGroup("channels", "Coolant channels", "design", (
                F(d + "channels.d_channel", "Channel diameter", unit="mm", scale=1e3, min=0.5,
                  max=30, step=0.1),
                F(d + "channels.pitch", "Pitch", unit="mm", scale=1e3, min=0.6, max=50, step=0.1),
                F(d + "channels.lattice", "Lattice", "select",
                  options=(Option("hex", "hex"), Option("square", "square"))),
                F(d + "channels.web_min", "Minimum web", unit="mm", scale=1e3, min=0.1, max=10,
                  step=0.05),
                F(d + "channels.roughness", "Wall roughness", unit="µm", scale=1e6, min=0, max=100,
                  step=1),
                F(d + "channels.border_width", "Unchannelled border", unit="mm", scale=1e3, min=0,
                  max=50, step=0.5),
            )),
            InputGroup("fuel", "Fuel", "design", (
                mat(d + "fuel.material", "Fuel material", "fuel"),
                F(d + "fuel.enrichment", "Enrichment (U-235 atom fraction)", unit="%", scale=100,
                  min=0.7, max=97, step=0.25,
                  help="Free study variable; the cross-section library limits the range."),
                mat(d + "fuel.coating_material", "Coating material", "coating", nullable=True),
                F(d + "fuel.coating_thickness", "Coating thickness", unit="µm", scale=1e6, min=0,
                  max=500, step=5),
            )),
            InputGroup("radial_reflector", "Radial reflector", "design", (
                mat(d + "radial_reflector.material", "Material", "reflector"),
                F(d + "radial_reflector.thickness", "Thickness", unit="cm", scale=100, min=0,
                  max=60, step=0.5),
            )),
            InputGroup("axial_reflector", "Axial reflectors", "design", (
                mat(d + "axial_reflector.material", "Material", "reflector"),
                F(d + "axial_reflector.thickness_inlet", "Inlet thickness", unit="cm", scale=100,
                  min=0, max=60, step=0.5),
                F(d + "axial_reflector.thickness_outlet", "Outlet thickness", unit="cm",
                  scale=100, min=0, max=60, step=0.5),
            )),
            InputGroup("structure", "Structure", "design", (
                mat(d + "structure_material", "Matrix material", "structure"),
            )),
            InputGroup("drums", "Control drums", "design", (
                F(d + "drums.n", "Number of drums", "integer", min=1, max=36, step=1),
                F(d + "drums.radius", "Drum radius", unit="cm", scale=100, min=1, max=30,
                  step=0.25),
                F(d + "drums.absorber_arc_deg", "Absorber arc", unit="°", min=10, max=360, step=5),
                mat(d + "drums.absorber_material", "Absorber", "absorber"),
                F(d + "drums.theta_deg", "Drum angle (0 = absorber in)", unit="°", min=0, max=180,
                  step=1, help="Used as is with a prescribed shape; the coupled solve searches "
                  "for the critical angle."),
                F(d + "drums.center_radius", "Centre radius (blank: mid-reflector)", unit="cm",
                  scale=100, min=1, max=200, step=0.25, nullable=True),
                F(d + "drums.absorber_thickness", "Absorber thickness (blank: 20 % of r)",
                  unit="mm", scale=1e3, min=1, max=200, step=0.5, nullable=True),
            ), optional=d + "drums", default={
                "n": 12, "radius": 0.06, "absorber_arc_deg": 120.0, "absorber_material": "b4c",
                "theta_deg": 90.0}),
            InputGroup("rods", "Control rods", "design", (
                F(d + "rods.count", "Number of rods", "integer", min=1, max=60, step=1),
                F(d + "rods.ring_radius", "Ring radius", unit="cm", scale=100, min=0, max=150,
                  step=0.25),
                F(d + "rods.radius", "Rod radius", unit="mm", scale=1e3, min=1, max=100,
                  step=0.5),
                F(d + "rods.insertion_depth", "Insertion depth", unit="cm", scale=100, min=0,
                  max=300, step=0.5),
                mat(d + "rods.material", "Absorber", "absorber"),
            ), optional=d + "rods", default={
                "count": 6, "ring_radius": 0.1, "radius": 0.01, "insertion_depth": 0.0,
                "material": "b4c"}),
            InputGroup("shaft", "Central shaft", "design", (
                F(d + "shaft.diameter", "Shaft diameter", unit="cm", scale=100, min=0.5, max=100,
                  step=0.25, help="Solid, through the core and both axial reflectors. It replaces "
                  "fuel and channels."),
                mat(d + "shaft.material", "Material", "shaft"),
            ), optional=d + "shaft", default={"diameter": 0.06, "material": "in718"}),
            InputGroup("bypass", "Bypass", "design", (
                F(d + "bypass.mdot_fraction", "Bypass flow fraction", unit="%", scale=100, min=0,
                  max=60, step=0.5),
                F(d + "bypass.power_fraction_outside_fuel", "Power deposited outside fuel",
                  unit="%", scale=100, min=0, max=20, step=0.5),
                F(d + "bypass.passage_d", "Bypass passage diameter", unit="mm", scale=1e3, min=1,
                  max=100, step=0.5),
            )),
            InputGroup("limits", "Limits", "requirements", (
                F("limits.T_fuel_max", "Max fuel temperature (blank: card)", unit="K", min=300,
                  max=3500, step=10, nullable=True),
                F("limits.T_coating_max", "Max coating temperature (blank: card)", unit="K",
                  min=300, max=3500, step=10, nullable=True),
                F("limits.T_reflector_max", "Max reflector temperature (blank: card)", unit="K",
                  min=300, max=3500, step=10, nullable=True),
                F("limits.T_drum_max", "Max drum temperature (blank: card)", unit="K", min=300,
                  max=3500, step=10, nullable=True),
                F("limits.stress_fraction_max", "Max stress / strength", unit="-", min=0.05,
                  max=1, step=0.05, nullable=True),
                F("limits.mach_max", "Max Mach", unit="-", min=0.05, max=1, step=0.05,
                  nullable=True),
                F("limits.dp0_over_p0_max", "Max Δp₀/p₀", unit="%", scale=100, min=0.5, max=50,
                  step=0.5, nullable=True),
                F("limits.excess_reactivity_min", "Min hot excess reactivity", unit="pcm",
                  scale=1e5, min=0, max=10000, step=100, nullable=True),
                F("limits.shutdown_margin_min", "Min shutdown margin", unit="pcm", scale=1e5,
                  min=0, max=20000, step=100, nullable=True),
                F("limits.shutdown_one_drum_stuck", "Shutdown with one drum stuck", "boolean"),
            )),
            InputGroup("hot_channel_factors", "Hot-channel factors", "requirements", (
                F("hot_channel_factors.power", "Power", min=1, max=2, step=0.01),
                F("hot_channel_factors.flow", "Flow", min=1, max=2, step=0.01),
                F("hot_channel_factors.k_fuel", "Fuel conductivity", min=1, max=2, step=0.01),
                F("hot_channel_factors.diameter", "Channel diameter", min=1, max=2, step=0.01),
            )),
            InputGroup("mission", "Mission", "requirements", (
                F("mission.energy_MWd", "Energy (burnup allowance)", unit="MWd", min=0, max=1e5,
                  step=10),
            ), optional="mission", default={"energy_MWd": 200.0}),
            InputGroup("flooding", "Water ingress", "requirements", (
                F("flooding.water_fraction", "Open volume filled with water", unit="%", scale=100,
                  min=0, max=100, step=5),
                F("flooding.submerged", "Reactor standing in water", "boolean"),
            ), optional="flooding", default={"water_fraction": 1.0, "submerged": True}),
            InputGroup("settings", "Solver", "settings", (
                F("settings.power_shape", "Power shape", "select", options=(
                    Option("coupled", "coupled (neutronics)"),
                    Option("prescribed", "prescribed (fast)"))),
                F("settings.n_rings", "Thermal rings", "integer", min=1, max=20, step=1),
                F("settings.n_axial", "Axial nodes", "integer", min=10, max=400, step=10),
                F("settings.nr_neutronics", "Neutronics radial cells", "integer", min=10,
                  max=200, step=5),
                F("settings.nz_neutronics", "Neutronics axial cells", "integer", min=10, max=200,
                  step=5),
                F("settings.smooth_transition", "Smooth laminar-turbulent blend", "boolean"),
            )),
        )  # fmt: skip
        return cls(groups)
