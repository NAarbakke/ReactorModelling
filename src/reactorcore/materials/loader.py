"""Load material cards by id from one or more directories.

This is I/O: physics code receives resolved :class:`MaterialCard` objects and never calls the
loader.
Each :class:`MaterialLibrary` keeps its own cache, so there is no global state.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable, Sequence
from importlib import resources
from pathlib import Path

from reactorcore.errors import InputError, MissingDataError
from reactorcore.materials.card import MaterialCard
from reactorcore.materials.mixing import DispersionMixer

__all__ = ["MaterialLibrary"]


class MaterialLibrary:
    """Material cards found in an ordered list of directories (the first match wins).

    Parameters
    ----------
    search_paths : sequence of Path, optional
        Directories to search. Default: the cards bundled with the package.
    mixer : DispersionMixer, optional
        Computes the properties of dispersion-fuel cards.

    Examples
    --------
    >>> lib = MaterialLibrary()
    >>> un = lib.get("un")
    >>> float(un.k(1200.0))  # doctest: +SKIP
    """

    def __init__(
        self, search_paths: Sequence[Path] | None = None, mixer: DispersionMixer | None = None
    ) -> None:
        self.search_paths: tuple[Path, ...] = tuple(
            Path(p) for p in (search_paths or [self.bundled_dir()])
        )
        self.mixer = mixer or DispersionMixer()
        self._cache: dict[str, MaterialCard] = {}

    @staticmethod
    def bundled_dir() -> Path:
        """Directory of the material cards shipped with the package."""
        return Path(str(resources.files("reactorcore") / "data" / "materials"))

    @staticmethod
    def read_card(path: Path) -> MaterialCard:
        """Parse one card file. The card's id must equal the file stem."""
        with path.open("rb") as fh:
            try:
                data = tomllib.load(fh)
            except tomllib.TOMLDecodeError as exc:
                raise InputError(f"{path}: invalid TOML: {exc}") from exc
        try:
            return MaterialCard.from_dict(data, card_id=path.stem)
        except InputError as exc:
            raise InputError(f"{path}: {exc}") from exc

    def available(self) -> list[str]:
        """Ids of every card on the search path."""
        ids: set[str] = set()
        for d in self.search_paths:
            if d.is_dir():
                ids.update(p.stem for p in d.glob("*.toml"))
        return sorted(ids)

    def get(self, material_id: str) -> MaterialCard:
        """Return the card for ``material_id``, with any dispersion properties resolved.

        Raises
        ------
        MissingDataError
            If no card exists.
        InputError
            If the card is malformed.
        """
        if material_id not in self._cache:
            card = self.read_card(self._find(material_id))
            if card.dispersion is not None:
                card = self.mixer.resolve(
                    card, self.get(card.dispersion.matrix), self.get(card.dispersion.particle)
                )
            self._cache[material_id] = card
        return self._cache[material_id]

    def get_many(self, ids: Iterable[str]) -> dict[str, MaterialCard]:
        """Return ``{id: card}`` for several ids."""
        return {i: self.get(i) for i in ids}

    def _find(self, material_id: str) -> Path:
        for d in self.search_paths:
            candidate = d / f"{material_id}.toml"
            if candidate.is_file():
                return candidate
        raise MissingDataError(
            f"material '{material_id}' not found in {[str(p) for p in self.search_paths]}; "
            f"available: {self.available()}"
        )
