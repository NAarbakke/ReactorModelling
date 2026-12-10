"""Multigroup cross-section library: macroscopic group constants per pure material.

Format (plan §2): ``<id>.npz`` holds the arrays and ``<id>.toml`` the metadata. For each material
``m`` the npz has ``m/sigma_t``, ``m/sigma_tr``, ``m/nu_sigma_f``, ``m/kappa_sigma_f``, ``m/chi``
(shape (nE, nT, G)) and ``m/sigma_s`` (nE, nT, G, G), in SI units (1/m, J/m). The TOML gives the
library id, version, generator, source, group edges [eV] (descending, G + 1), the design hash it was
generated for, and per material the temperature grid [K], the enrichment grid (fuels only), the
reference density [kg/m³] and the card version it was generated from.

Interpolation:

* temperature: linear in √T between grid points (Doppler broadening scales roughly with √T);
  clamped outside the grid, with a warning;
* enrichment: linear in the macroscopic cross sections (plan issue 10), with a warning near or
  beyond the grid edges;
* density: the caller scales by ρ/ρ_ref (:meth:`GroupXS.scaled`).

Loading reads files, like the material-card loader. Solvers never do; they receive objects.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from reactorcore.errors import ModelWarning, Severity, WarningCode, XSLibraryError
from reactorcore.neutronics.xs import GroupXS

__all__ = ["XS_FIELDS", "MaterialXSTable", "XSLibrary"]

FloatArray = npt.NDArray[np.float64]
XS_FIELDS = ("sigma_t", "sigma_tr", "sigma_s", "nu_sigma_f", "kappa_sigma_f", "chi")


def _weights(grid: FloatArray, x: FloatArray) -> tuple[npt.NDArray[np.intp], FloatArray]:
    """Lower index and weight of the upper point for linear interpolation (clamped)."""
    if grid.size == 1:
        return np.zeros(x.shape, dtype=np.intp), np.zeros(x.shape)
    xc = np.clip(x, grid[0], grid[-1])
    i = np.clip(np.searchsorted(grid, xc, side="right") - 1, 0, grid.size - 2)
    w = (xc - grid[i]) / (grid[i + 1] - grid[i])
    return i, w


@dataclass(frozen=True)
class MaterialXSTable:
    """Group constants of one material on a (enrichment, temperature) grid.

    Attributes
    ----------
    material : str
        Material card id.
    temperatures : ndarray, shape (nT,)
        [K], increasing.
    enrichments : ndarray, shape (nE,), or None
        U-235 atom fractions (as in the design) for fuels, increasing; None for non-fuels (nE = 1).
    data : dict of str to ndarray
        The fields of :data:`XS_FIELDS`, each shaped (nE, nT, G) or (nE, nT, G, G).
    density_ref : float
        Density the constants were generated at [kg/m³].
    card_version : str
        Version of the material card used by the generator.
    """

    material: str
    temperatures: FloatArray
    enrichments: FloatArray | None
    data: Mapping[str, FloatArray]
    density_ref: float
    card_version: str = ""

    def __post_init__(self) -> None:
        T = np.asarray(self.temperatures, dtype=np.float64)
        object.__setattr__(self, "temperatures", T)
        if T.ndim != 1 or np.any(np.diff(T) <= 0):
            raise XSLibraryError(f"{self.material}: temperature grid must be increasing")
        nE = 1
        if self.enrichments is not None:
            E = np.asarray(self.enrichments, dtype=np.float64)
            object.__setattr__(self, "enrichments", E)
            nE = E.size
        for name in XS_FIELDS:
            if name not in self.data:
                raise XSLibraryError(f"{self.material}: missing {name}")
            if self.data[name].shape[:2] != (nE, T.size):
                raise XSLibraryError(
                    f"{self.material}/{name}: leading shape must be ({nE}, {T.size})"
                )

    @property
    def n_groups(self) -> int:
        return int(self.data["sigma_t"].shape[2])

    def at(
        self, T: npt.ArrayLike, enrichment: float | None = None
    ) -> tuple[GroupXS, list[ModelWarning]]:
        """Interpolated constants at temperature(s) ``T`` [K] (scalar or per-cell array)."""
        warnings: list[ModelWarning] = []
        T_arr = np.asarray(T, dtype=np.float64)
        Tg = self.temperatures
        if np.any(T_arr < Tg[0] - 1e-9) or np.any(T_arr > Tg[-1] + 1e-9):
            warnings.append(
                ModelWarning(
                    WarningCode.PROPERTY_RANGE,
                    f"XS for '{self.material}' requested at "
                    f"{float(np.min(T_arr)):.0f}-{float(np.max(T_arr)):.0f} K, "
                    f"outside the tabulated {Tg[0]:.0f}-{Tg[-1]:.0f} K: clamped",
                    severity=Severity.WARNING,
                )
            )
        iT, wT = _weights(np.sqrt(Tg), np.sqrt(np.maximum(T_arr, 0.0)))
        if self.enrichments is None:
            iE, wE = 0, 0.0
        else:
            if enrichment is None:
                raise XSLibraryError(
                    f"{self.material}: an enrichment is needed for this fuel table"
                )
            Eg = self.enrichments
            if enrichment < Eg[0] - 1e-12 or enrichment > Eg[-1] + 1e-12:
                raise XSLibraryError(
                    f"{self.material}: enrichment {enrichment} outside the library's "
                    f"{Eg[0]}-{Eg[-1]}; regenerate with "
                    f"tools/generate_xs.py --enrichments ... including it"
                )
            iE_arr, wE_arr = _weights(Eg, np.asarray(enrichment))
            iE, wE = int(iE_arr), float(wE_arr)
            if Eg.size == 1 and abs(enrichment - Eg[0]) > 1e-9:
                raise XSLibraryError(f"{self.material}: library has only enrichment {Eg[0]}")

        def interp(a: FloatArray) -> FloatArray:
            a_e = a[iE] if wE == 0.0 else (1 - wE) * a[iE] + wE * a[min(iE + 1, a.shape[0] - 1)]
            lo = a_e[iT]
            hi = a_e[np.minimum(iT + 1, a_e.shape[0] - 1)]
            w = wT.reshape(wT.shape + (1,) * (a_e.ndim - 1))
            return np.asarray((1 - w) * lo + w * hi, dtype=np.float64)

        xs = GroupXS(*(interp(np.asarray(self.data[n])) for n in XS_FIELDS))
        return xs, warnings


@dataclass(frozen=True)
class XSLibrary:
    """A set of material tables on one group structure.

    Attributes
    ----------
    id : str
    group_edges_eV : ndarray, shape (G + 1,)
        Group boundaries, descending (group 0 is the fastest).
    tables : dict of str to MaterialXSTable
    metadata : dict
        Version, generator, source, design hash and similar provenance.
    """

    id: str
    group_edges_eV: FloatArray
    tables: Mapping[str, MaterialXSTable]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        edges = np.asarray(self.group_edges_eV, dtype=np.float64)
        object.__setattr__(self, "group_edges_eV", edges)
        if np.any(np.diff(edges) >= 0):
            raise XSLibraryError(f"library {self.id}: group edges must be descending")
        for t in self.tables.values():
            if t.n_groups != self.n_groups:
                raise XSLibraryError(
                    f"library {self.id}: {t.material} has {t.n_groups} groups, "
                    f"expected {self.n_groups}"
                )

    @property
    def n_groups(self) -> int:
        return int(self.group_edges_eV.size - 1)

    def table(self, material: str) -> MaterialXSTable:
        if material not in self.tables:
            raise XSLibraryError(
                f"cross-section library '{self.id}' has no data for material '{material}'. "
                "Generate it with: "
                f"tools/generate_xs.py --library {self.id} --materials {material}"
            )
        return self.tables[material]

    @property
    def is_placeholder(self) -> bool:
        return bool(self.metadata.get("placeholder", False))

    # --- files ------------------------------------------------------------------------------
    @classmethod
    def load(cls, stem: str | Path) -> XSLibrary:
        """Read ``stem.npz`` + ``stem.toml``."""
        stem = Path(stem)
        toml_path, npz_path = stem.with_suffix(".toml"), stem.with_suffix(".npz")
        if not toml_path.exists() or not npz_path.exists():
            raise XSLibraryError(f"cross-section library files not found: {toml_path} / {npz_path}")
        meta = tomllib.loads(toml_path.read_text())
        with np.load(npz_path) as arrays:
            tables = {
                m: MaterialXSTable(
                    material=m,
                    temperatures=np.asarray(info["temperatures_K"], dtype=np.float64),
                    enrichments=np.asarray(info["enrichments"], dtype=np.float64)
                    if "enrichments" in info
                    else None,
                    data={
                        name: np.asarray(arrays[f"{m}/{name}"], dtype=np.float64)
                        for name in XS_FIELDS
                    },
                    density_ref=float(info["density_ref"]),
                    card_version=str(info.get("card_version", "")),
                )
                for m, info in meta["materials"].items()
            }
        return cls(meta["id"], np.asarray(meta["group_edges_eV"]), tables, meta.get("metadata", {}))

    @classmethod
    def bundled(cls, library_id: str) -> XSLibrary:
        """Load a library shipped in ``reactorcore/data/xs``."""
        base = resources.files("reactorcore.data").joinpath("xs")
        return cls.load(Path(str(base.joinpath(library_id))))
