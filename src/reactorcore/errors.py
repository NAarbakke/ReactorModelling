"""Exceptions and the warning record collected into results.

Convention (docs/conventions.md):

* **Exceptions** are for things the caller must fix: invalid or inconsistent input,
  missing material/cross-section data.
* **Result flags / warnings** are for physical outcomes: choking, infeasibility,
  non-criticality, correlations out of range, placeholder data in use.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "InputError",
    "MissingDataError",
    "ModelWarning",
    "ReactorModelError",
    "Severity",
    "WarningCode",
    "XSLibraryError",
    "log_warnings",
]


class ReactorModelError(Exception):
    """Base class for all errors raised by reactorcore."""


class InputError(ReactorModelError, ValueError):
    """Invalid or inconsistent user input (raised at the input boundary)."""


class MissingDataError(ReactorModelError, LookupError):
    """A required material card, property or file is missing."""


class XSLibraryError(MissingDataError):
    """Cross-section data missing for a composition/enrichment.

    The message names the ``tools/generate_xs.py`` invocation that would create it.
    """


class Severity(Enum):
    INFO = "info"
    WARNING = "warning"
    SEVERE = "severe"


class WarningCode(Enum):
    """Machine-readable warning categories (spec "Diagnostics")."""

    PROPERTY_RANGE = "property_out_of_range"
    AIR_ABOVE_2000K = "air_above_2000K"
    CORRELATION_RANGE = "correlation_out_of_range"
    LAMINARISATION = "laminarisation_risk"
    PLACEHOLDER_DATA = "placeholder_data"
    DIFFUSION_VALIDITY = "diffusion_validity"
    EQUIVALENT_CYLINDER = "equivalent_cylinder"
    COMPOSITION = "non_standard_composition"
    APPROXIMATION = "approximation"
    MODEL_UNCERTAINTY = "model_uncertainty"
    CONVERGENCE = "convergence"


@dataclass(frozen=True, slots=True)
class ModelWarning:
    """One warning attached to a result.

    Attributes
    ----------
    code : WarningCode
        Category.
    message : str
        Human-readable explanation.
    location : str
        Where it applies (e.g. ``"ring 3, z=0.41 m"`` or ``"material:un"``); may be empty.
    severity : Severity
        INFO, WARNING or SEVERE.
    """

    code: WarningCode
    message: str
    location: str = ""
    severity: Severity = Severity.WARNING


_LEVELS = {
    Severity.INFO: logging.INFO,
    Severity.WARNING: logging.WARNING,
    Severity.SEVERE: logging.ERROR,
}


def log_warnings(warnings: list[ModelWarning] | tuple[ModelWarning, ...], logger_name: str) -> None:
    """Forward collected warnings to standard :mod:`logging` (never ``print``)."""
    logger = logging.getLogger(logger_name)
    for w in warnings:
        where = f" [{w.location}]" if w.location else ""
        logger.log(_LEVELS[w.severity], "%s: %s%s", w.code.value, w.message, where)
