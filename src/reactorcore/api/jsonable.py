"""Conversion of results to strict JSON: numpy to lists, NaN and ±inf to null."""

from __future__ import annotations

import dataclasses
import enum
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

__all__ = ["to_json"]


def _float(x: float) -> float | None:
    return x if math.isfinite(x) else None


def to_json(obj: Any) -> Any:
    """A JSON-safe copy of ``obj`` (dicts, lists, str, int, float, bool, None).

    Handles numpy arrays and scalars, dataclasses, enums, tuples and mappings. Non-finite floats
    become ``None`` so the browser receives strict JSON.
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, enum.Enum):
        return to_json(obj.value)
    if isinstance(obj, (int, np.integer)) and not isinstance(obj, np.bool_):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        return _float(float(obj))
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == "f":
            out = np.where(np.isfinite(obj), obj, np.nan).astype(object)
            out[~np.isfinite(obj)] = None
            return out.tolist()
        return to_json(obj.tolist())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_json(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_json(v) for v in obj]
    raise TypeError(f"cannot convert {type(obj).__name__} to JSON")
