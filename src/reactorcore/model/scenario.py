"""A scenario: everything needed to reproduce one run.

``Scenario.from_dict`` and ``Scenario.to_dict`` convert to and from plain nested dicts (as
parsed from TOML). Reading and writing files is in :mod:`reactorcore.io.scenario_file`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from reactorcore.errors import InputError
from reactorcore.gas.composition import GasComposition
from reactorcore.model.design import CoreDesign
from reactorcore.model.flooding import Flooding
from reactorcore.model.operating_point import CoreInlet, Demand
from reactorcore.model.requirements import HotChannelFactors, Limits, Mission
from reactorcore.model.settings import SolverSettings
from reactorcore.model.shapes import Rectangular, Round, Square
from reactorcore.serialization import DataclassCodec

__all__ = ["SCHEMA_VERSION", "Scenario"]

#: Version of the scenario schema. It is written to every file and checked on reading.
SCHEMA_VERSION = 1


def _parse_composition(value: Any) -> GasComposition:
    if not isinstance(value, dict):
        raise InputError(f"composition must be a table {{species = mole_fraction}}, got {value!r}")
    return GasComposition.from_mapping(value)


#: The codec configured for the input data model.
CODEC = DataclassCodec()
CODEC.register_tagged_union(Round, Square, Rectangular)
CODEC.register_special_type(GasComposition, _parse_composition, GasComposition.as_dict)


@dataclass(frozen=True, slots=True)
class Scenario:
    """One complete, reproducible model run.

    Attributes
    ----------
    name : str
        Short identifier.
    inlet : CoreInlet
    demand : Demand
    design : CoreDesign
    limits : Limits
    settings : SolverSettings
    hot_channel_factors : HotChannelFactors
    mission : Mission, optional
    flooding : Flooding, optional
        Water state of the flooding analysis; no effect on the operating modes.
    description : str
        Free text, e.g. to say which values are illustrative.
    """

    name: str
    inlet: CoreInlet
    demand: Demand
    design: CoreDesign
    limits: Limits = field(default_factory=Limits)
    settings: SolverSettings = field(default_factory=SolverSettings)
    hot_channel_factors: HotChannelFactors = field(default_factory=HotChannelFactors)
    mission: Mission | None = None
    flooding: Flooding | None = None
    description: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        """Build from a parsed scenario mapping. Strict: unknown keys are errors.

        Raises
        ------
        InputError
            With the dotted key path of the offending entry.
        """
        data = dict(data)
        version = data.pop("schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            raise InputError(
                f"scenario schema_version {version} unsupported (expected {SCHEMA_VERSION})"
            )
        return CODEC.decode(cls, data)

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dict, ready to be written as TOML. Inverse of :meth:`from_dict`."""
        encoded = CODEC.encode(self)
        assert isinstance(encoded, dict)
        return {"schema_version": SCHEMA_VERSION, **encoded}
