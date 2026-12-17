"""The material cards a design uses, resolved once and grouped by their role in the core."""

from __future__ import annotations

from dataclasses import dataclass

from reactorcore.errors import ModelWarning
from reactorcore.materials.card import MaterialCard
from reactorcore.materials.loader import MaterialLibrary
from reactorcore.materials.mixing import DispersionMixer
from reactorcore.model.design import CoreDesign

__all__ = ["MaterialSet"]


@dataclass(frozen=True)
class MaterialSet:
    """Resolved material cards for one design. Physics code receives this, never the loader.

    Attributes
    ----------
    fuel, structure, radial_reflector, axial_reflector : MaterialCard
    coating, drum_absorber, rod_absorber, shaft : MaterialCard or None
    """

    fuel: MaterialCard
    structure: MaterialCard
    radial_reflector: MaterialCard
    axial_reflector: MaterialCard
    coating: MaterialCard | None = None
    drum_absorber: MaterialCard | None = None
    rod_absorber: MaterialCard | None = None
    shaft: MaterialCard | None = None

    @classmethod
    def for_design(cls, design: CoreDesign, library: MaterialLibrary | None = None) -> MaterialSet:
        """Load every card the design names (from the bundled cards by default)."""
        lib = library or MaterialLibrary()
        return cls(
            fuel=lib.get(design.fuel.material),
            structure=lib.get(design.structure_material),
            radial_reflector=lib.get(design.radial_reflector.material),
            axial_reflector=lib.get(design.axial_reflector.material),
            coating=lib.get(design.fuel.coating_material) if design.fuel.coating_material else None,
            drum_absorber=lib.get(design.drums.absorber_material) if design.drums else None,
            rod_absorber=lib.get(design.rods.material) if design.rods else None,
            shaft=lib.get(design.shaft.material) if design.shaft else None,
        )

    def cards(self) -> list[MaterialCard]:
        """Every distinct card, in a stable order."""
        seen: dict[str, MaterialCard] = {}
        for card in (
            self.fuel,
            self.coating,
            self.structure,
            self.radial_reflector,
            self.axial_reflector,
            self.drum_absorber,
            self.rod_absorber,
            self.shaft,
        ):
            if card is not None:
                seen.setdefault(card.id, card)
        return list(seen.values())

    def versions(self) -> dict[str, str]:
        """``{material_id: card version}``, for provenance."""
        return {c.id: c.version for c in self.cards()}

    def warnings(self) -> list[ModelWarning]:
        """Placeholder-data and mixing-rule warnings for every card in use."""
        out: list[ModelWarning] = []
        for card in self.cards():
            out.extend(card.warnings())
            out.extend(DispersionMixer.warnings(card))
        return out
