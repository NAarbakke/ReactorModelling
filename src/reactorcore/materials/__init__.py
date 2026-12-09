"""Material cards: thermal and mechanical properties.

Each property carries units, a source and a placeholder flag.
"""

from reactorcore.materials.card import PROPERTY_UNITS, Dispersion, MaterialCard, Property
from reactorcore.materials.loader import MaterialLibrary
from reactorcore.materials.mixing import DispersionMixer, MixingRules

__all__ = [
    "PROPERTY_UNITS",
    "Dispersion",
    "DispersionMixer",
    "MaterialCard",
    "MaterialLibrary",
    "MixingRules",
    "Property",
]
