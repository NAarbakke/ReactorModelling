"""Reading and writing scenario files (TOML)."""

from __future__ import annotations

import tomllib
from importlib import resources
from pathlib import Path

from reactorcore.errors import InputError
from reactorcore.io.toml_writer import TomlWriter
from reactorcore.model.scenario import Scenario

__all__ = ["ScenarioFile"]


class ScenarioFile:
    """Loads and saves :class:`~reactorcore.model.Scenario` objects as TOML files.

    ``ScenarioFile.load(path)`` after ``ScenarioFile.save(s, path)`` gives a scenario equal to
    ``s``.

    Examples
    --------
    >>> s = ScenarioFile.load(ScenarioFile.reference_path())        # doctest: +SKIP
    >>> ScenarioFile.save(s, "copy.toml", header="my notes")        # doctest: +SKIP
    """

    @staticmethod
    def load(path: str | Path) -> Scenario:
        """Read a scenario file.

        Raises
        ------
        InputError
            Malformed TOML, unknown keys, or invalid values. The message gives the file and the
            dotted key path.
        """
        p = Path(path)
        with p.open("rb") as fh:
            try:
                data = tomllib.load(fh)
            except tomllib.TOMLDecodeError as exc:
                raise InputError(f"{p}: invalid TOML: {exc}") from exc
        try:
            return Scenario.from_dict(data)
        except InputError as exc:
            raise InputError(f"{p}: {exc}") from exc

    @staticmethod
    def save(scenario: Scenario, path: str | Path, header: str = "") -> None:
        """Write a scenario file, with an optional comment ``header``."""
        Path(path).write_text(ScenarioFile.dumps(scenario, header), encoding="utf-8")

    @staticmethod
    def dumps(scenario: Scenario, header: str = "") -> str:
        """The scenario file's text."""
        return TomlWriter().dumps(scenario.to_dict(), header=header)

    @staticmethod
    def loads(text: str, source: str = "<text>") -> Scenario:
        """Parse a scenario file's text (errors name ``source`` and the key path)."""
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise InputError(f"{source}: invalid TOML: {exc}") from exc
        try:
            return Scenario.from_dict(data)
        except InputError as exc:
            raise InputError(f"{source}: {exc}") from exc

    @staticmethod
    def reference_path() -> Path:
        """Path of the bundled reference-design scenario."""
        return Path(
            str(resources.files("reactorcore") / "data" / "reference" / "reference_design.toml")
        )
