"""Write a cross-section library (``.npz`` arrays + ``.toml`` metadata); used by tools only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from reactorcore.io.toml_writer import TomlWriter
from reactorcore.neutronics.xslib import XS_FIELDS, XSLibrary

__all__ = ["XSLibraryWriter"]


class XSLibraryWriter:
    """Writes :class:`XSLibrary` objects in the format :meth:`XSLibrary.load` reads."""

    def write(self, library: XSLibrary, stem: str | Path) -> tuple[Path, Path]:
        """Write ``stem.npz`` and ``stem.toml``; returns both paths."""
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            f"{m}/{name}": np.asarray(t.data[name])
            for m, t in library.tables.items()
            for name in XS_FIELDS
        }
        np.savez_compressed(stem.with_suffix(".npz"), **arrays)  # type: ignore[arg-type]
        meta: dict[str, Any] = {
            "id": library.id,
            "group_edges_eV": [float(e) for e in library.group_edges_eV],
            "metadata": dict(library.metadata),
            "materials": {},
        }
        for m, t in library.tables.items():
            entry: dict[str, Any] = {"temperatures_K": [float(x) for x in t.temperatures]}
            if t.enrichments is not None:
                entry["enrichments"] = [float(x) for x in t.enrichments]
            entry["density_ref"] = float(t.density_ref)
            entry["card_version"] = t.card_version
            meta["materials"][m] = entry
        header = f"Cross-section library '{library.id}'. Arrays in {stem.with_suffix('.npz').name}."
        stem.with_suffix(".toml").write_text(
            TomlWriter().dumps(meta, header=header), encoding="utf-8"
        )
        return stem.with_suffix(".npz"), stem.with_suffix(".toml")
