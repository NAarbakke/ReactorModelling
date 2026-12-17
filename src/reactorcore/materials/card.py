"""Material-card schema: properties with units, a source and a placeholder flag.

A card is a TOML file (see ``src/reactorcore/data/materials/``). Each property is a table with
either a constant ``value`` or a temperature table ``T_K`` + ``values``, which is interpolated
linearly. Every property must give ``units``, which must match the schema's units exactly, and a
``source``. ``placeholder = true`` marks values that are not from a verified primary source, and
every result that uses them lists them in its warnings (spec ground rule 5).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from reactorcore.errors import InputError, MissingDataError, ModelWarning, Severity, WarningCode

__all__ = ["CATEGORIES", "PROPERTY_UNITS", "Dispersion", "MaterialCard", "Property"]

FloatArray = npt.NDArray[np.float64]

Category = Literal["fuel", "coating", "reflector", "absorber", "structure", "shaft"]
CATEGORIES: tuple[str, ...] = ("fuel", "coating", "reflector", "absorber", "structure", "shaft")

#: Canonical SI units for each property. A card must state exactly these.
PROPERTY_UNITS: dict[str, str] = {
    "density": "kg/m^3",
    "conductivity": "W/(m*K)",
    "specific_heat": "J/(kg*K)",
    "thermal_expansion": "1/K",
    "youngs_modulus": "Pa",
    "poisson_ratio": "-",
    "fracture_strength": "Pa",
    "T_max": "K",
    "T_oxidation_limit": "K",
    "T_melt": "K",
    "k_irradiation_factor": "-",
}

#: Properties every card must have; the others depend on the category.
_REQUIRED_ALL = ("density", "conductivity", "specific_heat", "T_max")
_REQUIRED_BY_CATEGORY: dict[str, tuple[str, ...]] = {
    "fuel": (
        "thermal_expansion",
        "youngs_modulus",
        "poisson_ratio",
        "fracture_strength",
        "T_oxidation_limit",
    ),
    "coating": ("thermal_expansion", "T_oxidation_limit"),
    "reflector": (),
    "absorber": (),
    "structure": (),
    "shaft": (),
}


@dataclass(frozen=True, slots=True)
class Property:
    """A material property: a constant, or a linear table in temperature.

    Attributes
    ----------
    name : str
        Property name (a key of :data:`PROPERTY_UNITS`).
    units : str
        Units, equal to ``PROPERTY_UNITS[name]``.
    source : str
        Citation or description of where the value came from.
    placeholder : bool
        True if the value is not from a verified primary source.
    T_K : tuple[float, ...]
        Temperatures [K] of the table points (strictly increasing). Empty for a constant.
    values : tuple[float, ...]
        Values at ``T_K``. A constant has one value.
    """

    name: str
    units: str
    source: str
    placeholder: bool
    T_K: tuple[float, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.name not in PROPERTY_UNITS:
            raise InputError(f"unknown property '{self.name}'")
        if self.units != PROPERTY_UNITS[self.name]:
            raise InputError(
                f"property '{self.name}': units '{self.units}' != "
                f"required '{PROPERTY_UNITS[self.name]}'"
            )
        if not self.source.strip():
            raise InputError(f"property '{self.name}': empty source")
        if not self.values:
            raise InputError(f"property '{self.name}': no values")
        if self.T_K:
            if len(self.T_K) != len(self.values):
                raise InputError(f"property '{self.name}': T_K and values differ in length")
            if len(self.T_K) < 2 or np.any(np.diff(self.T_K) <= 0):
                raise InputError(
                    f"property '{self.name}': T_K must be strictly increasing, >= 2 points"
                )
        elif len(self.values) != 1:
            raise InputError(f"property '{self.name}': constant needs exactly one value")
        if not np.all(np.isfinite(self.values)):
            raise InputError(f"property '{self.name}': non-finite value")

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> Property:
        """Build from a card table: ``{value | T_K+values, units, source, placeholder}``."""
        allowed = {"value", "T_K", "values", "units", "source", "placeholder"}
        extra = set(d) - allowed
        if extra:
            raise InputError(f"property '{name}': unknown keys {sorted(extra)}")
        if ("value" in d) == ("values" in d):
            raise InputError(f"property '{name}': give exactly one of 'value' or 'T_K'+'values'")
        if "value" in d:
            if "T_K" in d:
                raise InputError(f"property '{name}': 'T_K' given with constant 'value'")
            T: tuple[float, ...] = ()
            vals: tuple[float, ...] = (float(d["value"]),)
        else:
            if "T_K" not in d:
                raise InputError(f"property '{name}': 'values' needs 'T_K'")
            T = tuple(float(x) for x in d["T_K"])
            vals = tuple(float(x) for x in d["values"])
        try:
            units, source = str(d["units"]), str(d["source"])
        except KeyError as exc:
            raise InputError(f"property '{name}': missing {exc.args[0]!r}") from None
        return cls(name, units, source, bool(d.get("placeholder", False)), T, vals)

    def to_dict(self) -> dict[str, Any]:
        """Inverse of :meth:`from_dict`."""
        d: dict[str, Any] = {}
        if self.T_K:
            d["T_K"] = list(self.T_K)
            d["values"] = list(self.values)
        else:
            d["value"] = self.values[0]
        d["units"] = self.units
        d["source"] = self.source
        d["placeholder"] = self.placeholder
        return d

    @property
    def is_constant(self) -> bool:
        return not self.T_K

    @property
    def T_range(self) -> tuple[float, float]:
        """Temperature range of the table [K]; (-inf, inf) for a constant."""
        if self.is_constant:
            return (-np.inf, np.inf)
        return (self.T_K[0], self.T_K[-1])

    def __call__(self, T: npt.ArrayLike = 300.0) -> FloatArray:
        """Value at temperature ``T`` [K]. Outside the table, the end value is held constant.

        Use :meth:`out_of_range` to detect that, so the caller can warn.
        """
        T_arr = np.asarray(T, dtype=np.float64)
        if self.is_constant:
            return np.full(T_arr.shape, self.values[0], dtype=np.float64)
        return np.asarray(np.interp(T_arr, self.T_K, self.values), dtype=np.float64)

    def out_of_range(self, T_min: float, T_max: float) -> bool:
        """True if [T_min, T_max] extends beyond the tabulated range."""
        lo, hi = self.T_range
        return bool(T_min < lo or T_max > hi)

    def scaled(self, factor: float, source_note: str) -> Property:
        """Return a copy multiplied by ``factor`` (e.g. a hot-channel or irradiation factor)."""
        return Property(
            self.name,
            self.units,
            f"{self.source}; {source_note}",
            self.placeholder,
            self.T_K,
            tuple(v * factor for v in self.values),
        )


@dataclass(frozen=True, slots=True)
class Dispersion:
    """Dispersion fuel description: particles of one material in a matrix of another.

    Attributes
    ----------
    matrix : str
        Material id of the continuous matrix.
    particle : str
        Material id of the dispersed particles.
    particle_volume_fraction : float
        Particle volume fraction φ [-], 0 <= φ < 1.
    source : str
        Source of the volume fraction.
    placeholder : bool
        Whether φ is a placeholder.
    """

    matrix: str
    particle: str
    particle_volume_fraction: float
    source: str
    placeholder: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.particle_volume_fraction < 1.0:
            raise InputError("dispersion: particle_volume_fraction must be in [0, 1)")


@dataclass(frozen=True, slots=True)
class MaterialCard:
    """One material, as read from a card file.

    Attributes
    ----------
    id : str
        Unique material id (the file stem).
    name : str
        Human-readable name.
    version : str
        Card version, recorded in result provenance.
    category : str
        One of :data:`CATEGORIES`.
    composition : str
        Chemical formula (e.g. ``"UN"``). For fuel, used to look up cross sections.
    xs_library_id : str
        Key of this material in the cross-section library (``"none"`` until Phase 3).
    description : str
        Free text.
    properties : dict[str, Property]
        Properties by name. A dispersion card may omit density, conductivity and specific_heat;
        the loader computes those from the constituents.
    dispersion : Dispersion | None
        Set for dispersion fuels.
    thermal_scattering : tuple of str
        Bound-scattering S(α,β) table names (ENDF/B-VIII.0, as OpenMC names them) used when
        generating cross sections, e.g. ``("c_Be_in_BeO", "c_O_in_BeO")``.
    """

    id: str
    name: str
    version: str
    category: str
    composition: str
    xs_library_id: str
    description: str = ""
    properties: Mapping[str, Property] = field(default_factory=dict)
    dispersion: Dispersion | None = None
    thermal_scattering: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise InputError(
                f"material '{self.id}': category '{self.category}' not in {CATEGORIES}"
            )
        required = _REQUIRED_ALL + _REQUIRED_BY_CATEGORY[self.category]
        if self.dispersion is not None:
            required = tuple(
                r for r in required if r not in ("density", "conductivity", "specific_heat")
            )
        missing = [r for r in required if r not in self.properties]
        if missing:
            raise InputError(
                f"material '{self.id}' ({self.category}): missing properties {missing}"
            )
        for key, prop in self.properties.items():
            if key != prop.name:
                raise InputError(
                    f"material '{self.id}': property key '{key}' != name '{prop.name}'"
                )

    # Convenience accessors -----------------------------------------------------------------
    def get(self, name: str) -> Property:
        """Return property ``name``.

        Raises
        ------
        reactorcore.errors.MissingDataError
            If the card does not define it.
        """
        try:
            return self.properties[name]
        except KeyError:
            raise MissingDataError(f"material '{self.id}' has no property '{name}'") from None

    def has(self, name: str) -> bool:
        """True if the card defines property ``name``."""
        return name in self.properties

    def with_properties(self, properties: Mapping[str, Property]) -> MaterialCard:
        """Copy of this card with ``properties`` replacing its property set."""
        return replace(self, properties=dict(properties))

    def k(self, T: npt.ArrayLike) -> FloatArray:
        """Thermal conductivity [W/(m·K)], including ``k_irradiation_factor`` if present."""
        k = self.get("conductivity")(T)
        if self.has("k_irradiation_factor"):
            k = k * self.get("k_irradiation_factor")(T)
        return k

    def thermal_diffusivity(self, T: npt.ArrayLike) -> FloatArray:
        """α = k/(ρ c_p) [m²/s]. Density is the card's room-temperature value."""
        return np.asarray(
            self.k(T) / (self.get("density")(T) * self.get("specific_heat")(T)), dtype=np.float64
        )

    def placeholder_properties(self) -> list[str]:
        """Names of the properties flagged as placeholders."""
        names = [p.name for p in self.properties.values() if p.placeholder]
        if self.dispersion is not None and self.dispersion.placeholder:
            names.append("dispersion.particle_volume_fraction")
        return names

    def warnings(self) -> list[ModelWarning]:
        """A placeholder warning if any property of this card is a placeholder."""
        names = self.placeholder_properties()
        if not names:
            return []
        return [
            ModelWarning(
                WarningCode.PLACEHOLDER_DATA,
                f"material '{self.id}' v{self.version} uses placeholder data: {', '.join(names)}",
                f"material:{self.id}",
                Severity.WARNING,
            )
        ]

    def range_warnings(self, T_min: float, T_max: float, where: str = "") -> list[ModelWarning]:
        """Warnings for properties evaluated outside their tabulated range."""
        bad = [p.name for p in self.properties.values() if p.out_of_range(T_min, T_max)]
        if not bad:
            return []
        return [
            ModelWarning(
                WarningCode.PROPERTY_RANGE,
                f"material '{self.id}': {', '.join(bad)} extrapolated (held constant) for "
                f"{T_min:.0f}-{T_max:.0f} K",
                where or f"material:{self.id}",
            )
        ]

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], card_id: str | None = None) -> MaterialCard:
        """Build from a parsed TOML card.

        Parameters
        ----------
        d : mapping
            Parsed card.
        card_id : str, optional
            Expected id (the file stem). Must match ``d["id"]`` if both are given.
        """
        meta_keys = {f.name for f in fields(cls)} - {"properties", "dispersion"}
        known = meta_keys | set(PROPERTY_UNITS) | {"dispersion"}
        extra = set(d) - known
        if extra:
            raise InputError(f"material card: unknown keys {sorted(extra)}")
        cid = str(d.get("id", card_id or ""))
        if card_id is not None and cid != card_id:
            raise InputError(f"material card id '{cid}' does not match file name '{card_id}'")
        for k in ("name", "version", "category", "composition", "xs_library_id"):
            if k not in d:
                raise InputError(f"material card '{cid}': missing '{k}'")
        props = {name: Property.from_dict(name, d[name]) for name in PROPERTY_UNITS if name in d}
        disp = None
        if "dispersion" in d:
            dd = d["dispersion"]
            disp = Dispersion(
                matrix=str(dd["matrix"]),
                particle=str(dd["particle"]),
                particle_volume_fraction=float(dd["particle_volume_fraction"]),
                source=str(dd["source"]),
                placeholder=bool(dd.get("placeholder", False)),
            )
        return cls(
            id=cid,
            name=str(d["name"]),
            version=str(d["version"]),
            category=str(d["category"]),
            composition=str(d["composition"]),
            xs_library_id=str(d["xs_library_id"]),
            description=str(d.get("description", "")),
            properties=props,
            dispersion=disp,
            thermal_scattering=tuple(str(x) for x in d.get("thermal_scattering", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        """Inverse of :meth:`from_dict`."""
        d: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "category": self.category,
            "composition": self.composition,
            "xs_library_id": self.xs_library_id,
            "description": self.description,
        }
        if self.thermal_scattering:
            d["thermal_scattering"] = list(self.thermal_scattering)
        for name, p in self.properties.items():
            d[name] = p.to_dict()
        if self.dispersion is not None:
            ds = self.dispersion
            d["dispersion"] = {
                "matrix": ds.matrix,
                "particle": ds.particle,
                "particle_volume_fraction": ds.particle_volume_fraction,
                "source": ds.source,
                "placeholder": ds.placeholder,
            }
        return d
