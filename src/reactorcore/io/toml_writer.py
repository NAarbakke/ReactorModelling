"""A minimal TOML writer for scenario and material files (the stdlib ``tomllib`` only reads).

Supported: nested tables, str, bool, int, float (including inf and nan), and arrays of those or of
tables (written as arrays of inline tables). The output round-trips exactly through ``tomllib``.
Floats are written with ``repr``, the shortest form that round-trips.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, ClassVar

__all__ = ["TomlWriter"]


class TomlWriter:
    """Serialises nested dicts to TOML text.

    Examples
    --------
    >>> TomlWriter().dumps({"inlet": {"p0": 1e6}})
    '[inlet]\\np0 = 1000000.0\\n'
    """

    _BARE_KEY: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]+$")
    _ESCAPES: ClassVar[dict[str, str]] = {
        '"': '\\"',
        "\\": "\\\\",
        "\b": "\\b",
        "\t": "\\t",
        "\n": "\\n",
        "\f": "\\f",
        "\r": "\\r",
    }

    def dumps(self, data: Mapping[str, Any], header: str = "") -> str:
        """Serialise ``data`` to a TOML string.

        Parameters
        ----------
        data : mapping
            Nested dict of supported types. ``None`` is not allowed (omit the key instead).
        header : str
            Optional comment block for the top of the file (each line gets a ``# `` prefix).
        """
        lines: list[str] = [f"# {ln}" if ln else "#" for ln in header.splitlines()]
        if lines:
            lines.append("")
        self._write_table(data, [], lines)
        return "\n".join(lines).rstrip() + "\n"

    # --- tables ---------------------------------------------------------------------------
    def _write_table(self, table: Mapping[str, Any], path: list[str], lines: list[str]) -> None:
        """Write ``table``'s scalars under a ``[path]`` header, then recurse into its subtables."""
        scalars = [(k, v) for k, v in table.items() if not isinstance(v, Mapping)]
        subtables = [(k, v) for k, v in table.items() if isinstance(v, Mapping)]
        needs_header = bool(path) and (bool(scalars) or not subtables)  # empty tables need one too
        if needs_header:
            lines.append("[" + ".".join(self._key(p) for p in path) + "]")
        for k, v in scalars:
            if v is None:
                raise TypeError(f"None value at {'.'.join([*path, k])}; omit it instead")
            lines.append(f"{self._key(k)} = {self._value(v)}")
        if needs_header:
            lines.append("")
        for k, v in subtables:
            self._write_table(v, [*path, k], lines)

    # --- values ---------------------------------------------------------------------------
    def _value(self, v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            return self._float(v)
        if isinstance(v, str):
            return self._string(v)
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(self._value(x) for x in v) + "]"
        if isinstance(v, Mapping):
            return (
                "{"
                + ", ".join(f"{self._key(str(k))} = {self._value(x)}" for k, x in v.items())
                + "}"
            )
        raise TypeError(f"cannot write {type(v).__name__} to TOML")

    @staticmethod
    def _float(v: float) -> str:
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        text = repr(v)
        return text if any(c in text for c in ".eE") else text + ".0"

    def _string(self, s: str) -> str:
        out = []
        for ch in s:
            if ch in self._ESCAPES:
                out.append(self._ESCAPES[ch])
            elif ord(ch) < 0x20 or ord(ch) == 0x7F:
                out.append(f"\\u{ord(ch):04X}")
            else:
                out.append(ch)
        return '"' + "".join(out) + '"'

    def _key(self, k: str) -> str:
        return k if self._BARE_KEY.match(k) else self._string(k)
