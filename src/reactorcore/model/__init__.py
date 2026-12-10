"""Input data model: frozen dataclasses, each validating itself in ``__post_init__``.

Units are SI throughout (m, kg, s, K, Pa, W). Angles are in degrees at the API (``*_deg``).
Reactivity is dimensionless Δk/k.

Modules:

* ``operating_point``: CoreInlet, Demand
* ``shapes``: Round, Square, Rectangular
* ``design``: ChannelLattice, FuelSpec, reflectors, Drums, Rods, Bypass, CoreDesign
* ``requirements``: Limits, HotChannelFactors, Mission
* ``settings``: SolverSettings
* ``scenario``: Scenario (all of the above, plus dict conversion)

Validation happens only here, at the input boundary. Physical outcomes (choking, infeasibility,
non-criticality) are reported in results, not raised.
"""

from reactorcore.model.design import (
    AxialReflector,
    Bypass,
    ChannelLattice,
    CoreDesign,
    Drums,
    DrumWeightCurve,
    FuelSpec,
    RadialReflector,
    Rods,
)
from reactorcore.model.operating_point import CoreInlet, Demand
from reactorcore.model.requirements import HotChannelFactors, Limits, Mission
from reactorcore.model.scenario import Scenario
from reactorcore.model.settings import SolverSettings
from reactorcore.model.shapes import OuterShape, Rectangular, Round, Square

__all__ = [
    "AxialReflector",
    "Bypass",
    "ChannelLattice",
    "CoreDesign",
    "CoreInlet",
    "Demand",
    "DrumWeightCurve",
    "Drums",
    "FuelSpec",
    "HotChannelFactors",
    "Limits",
    "Mission",
    "OuterShape",
    "RadialReflector",
    "Rectangular",
    "Rods",
    "Round",
    "Scenario",
    "SolverSettings",
    "Square",
]
