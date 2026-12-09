"""Strict conversion between nested dicts (parsed TOML) and the frozen input dataclasses.

:class:`DataclassCodec` reads each dataclass's type annotations and converts field by field. This
means the dataclasses need no hand-written ``from_dict``/``to_dict``, and every class follows the
same rules:

* An unknown key raises :class:`InputError` (this catches typos in scenario files).
* A missing field with no default raises :class:`InputError`.
* ``bool`` is never accepted where a number is expected (TOML ``true`` is not ``1.0``).
* A field typed as a union of several dataclasses (e.g. the outer shape ``Round | Square |
  Rectangular``) is chosen by a ``kind`` key. Each member class declares ``kind: ClassVar[str]``.
* Non-dataclass value types (e.g. ``GasComposition``) are registered with a parse and a dump
  function.
* Fields declared with ``metadata={"serialise": False}`` are skipped (e.g. ``warm_start``).
* ``None`` values are omitted when writing, because TOML has no null.

Error messages give the dotted key path, e.g. ``design.channels.pitch: expected a number``.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Callable, Mapping
from typing import Any, Literal, TypeVar, Union, get_args, get_origin

from reactorcore.errors import InputError

__all__ = ["DataclassCodec"]

T = TypeVar("T")


class DataclassCodec:
    """Converts dataclasses to and from plain nested dicts.

    Examples
    --------
    >>> codec = DataclassCodec()
    >>> codec.register_tagged_union(Round, Square)            # doctest: +SKIP
    >>> scenario = codec.decode(Scenario, toml_dict)          # doctest: +SKIP
    >>> toml_dict = codec.encode(scenario)                    # doctest: +SKIP
    """

    def __init__(self) -> None:
        self._tagged_unions: dict[frozenset[type], dict[str, type]] = {}
        self._special_types: dict[type, tuple[Callable[[Any], Any], Callable[[Any], Any]]] = {}

    # --- registration ---------------------------------------------------------------------
    def register_tagged_union(self, *classes: type) -> None:
        """Declare that ``classes`` form a union chosen by their ``kind`` class attribute."""
        self._tagged_unions[frozenset(classes)] = {c.kind: c for c in classes}  # type: ignore[attr-defined]

    def register_special_type(
        self, cls: type, parse: Callable[[Any], Any], dump: Callable[[Any], Any]
    ) -> None:
        """Declare how to convert a non-dataclass value type, e.g. ``GasComposition``."""
        self._special_types[cls] = (parse, dump)

    # --- dict -> dataclass ----------------------------------------------------------------
    def decode(self, cls: type[T], data: Mapping[str, Any], path: str = "") -> T:
        """Build dataclass ``cls`` from ``data``.

        Raises
        ------
        InputError
            On unknown keys, missing required fields, wrong types or failed validation.
        """
        where = path or cls.__name__
        if not isinstance(data, Mapping):
            raise InputError(f"{where}: expected a table")
        hints = typing.get_type_hints(cls)
        fields = {f.name: f for f in self._serialised_fields(cls)}
        unknown = set(data) - set(fields)
        if unknown:
            raise InputError(f"{where}: unknown keys {sorted(unknown)}; allowed {sorted(fields)}")
        kwargs: dict[str, Any] = {}
        for name, f in fields.items():
            key_path = f"{path}.{name}" if path else name
            if name in data:
                kwargs[name] = self._decode_value(data[name], hints[name], key_path)
            elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                raise InputError(f"{key_path}: required")
        try:
            return cls(**kwargs)
        except InputError as exc:  # validation in __post_init__
            raise InputError(f"{where}: {exc}") from exc

    def _decode_value(self, value: Any, tp: Any, path: str) -> Any:
        """Convert one value to annotation ``tp``."""
        origin = get_origin(tp)
        if tp is Any:
            return value
        if origin in (Union, types.UnionType):
            return self._decode_union(value, tp, path)
        if origin is Literal:
            if value not in get_args(tp):
                raise InputError(f"{path}: '{value}' not one of {list(get_args(tp))}")
            return value
        if origin is tuple:
            return self._decode_tuple(value, tp, path)
        if tp in self._special_types:
            try:
                return self._special_types[tp][0](value)
            except InputError as exc:
                raise InputError(f"{path}: {exc}") from exc
        if isinstance(tp, type) and dataclasses.is_dataclass(tp):
            return self.decode(tp, value, path)
        return self._decode_scalar(value, tp, path)

    def _decode_union(self, value: Any, tp: Any, path: str) -> Any:
        members = [a for a in get_args(tp) if a is not type(None)]
        optional = len(members) != len(get_args(tp))
        if value is None:
            if optional:
                return None
            raise InputError(f"{path}: value required")
        choices = self._tagged_unions.get(frozenset(members))
        if choices is not None:
            if not isinstance(value, Mapping) or "kind" not in value:
                raise InputError(f"{path}: expected a table with 'kind' in {sorted(choices)}")
            kind = value["kind"]
            if kind not in choices:
                raise InputError(f"{path}.kind: '{kind}' not in {sorted(choices)}")
            return self.decode(choices[kind], {k: v for k, v in value.items() if k != "kind"}, path)
        if len(members) == 1:  # X | None
            return self._decode_value(value, members[0], path)
        raise InputError(f"{path}: unsupported union {tp}")  # pragma: no cover

    def _decode_tuple(self, value: Any, tp: Any, path: str) -> tuple[Any, ...]:
        if not isinstance(value, (list, tuple)):
            raise InputError(f"{path}: expected an array")
        args = get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:  # tuple[X, ...]
            return tuple(
                self._decode_value(v, args[0], f"{path}[{i}]") for i, v in enumerate(value)
            )
        if len(args) != len(value):
            raise InputError(f"{path}: expected {len(args)} items")
        return tuple(
            self._decode_value(v, a, f"{path}[{i}]")
            for i, (v, a) in enumerate(zip(value, args, strict=True))
        )

    @staticmethod
    def _decode_scalar(value: Any, tp: Any, path: str) -> Any:
        if tp is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InputError(f"{path}: expected a number, got {value!r}")
            return float(value)
        if tp is int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise InputError(f"{path}: expected an integer, got {value!r}")
            return value
        if tp is bool:
            if not isinstance(value, bool):
                raise InputError(f"{path}: expected true/false, got {value!r}")
            return value
        if tp is str:
            if not isinstance(value, str):
                raise InputError(f"{path}: expected a string, got {value!r}")
            return value
        raise InputError(f"{path}: unsupported type {tp}")  # pragma: no cover

    # --- dataclass -> dict ----------------------------------------------------------------
    def encode(self, obj: Any) -> Any:
        """Inverse of :meth:`decode`: give nested dicts and lists, omitting ``None`` values."""
        if type(obj) in self._special_types:
            return self._special_types[type(obj)][1](obj)
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            out: dict[str, Any] = {}
            if self._is_tagged(type(obj)):
                out["kind"] = type(obj).kind  # type: ignore[attr-defined]
            for f in self._serialised_fields(type(obj)):
                v = getattr(obj, f.name)
                if v is not None:
                    out[f.name] = self.encode(v)
            return out
        if isinstance(obj, (list, tuple)):
            return [self.encode(v) for v in obj]
        return obj

    # --- helpers --------------------------------------------------------------------------
    def _is_tagged(self, cls: type) -> bool:
        return any(cls in choices.values() for choices in self._tagged_unions.values())

    @staticmethod
    def _serialised_fields(cls: type) -> list[dataclasses.Field[Any]]:
        return [f for f in dataclasses.fields(cls) if f.init and f.metadata.get("serialise", True)]
