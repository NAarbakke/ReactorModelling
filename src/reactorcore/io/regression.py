"""A compact record of a result's headline quantities, for regression tests.

``tests/data/reference_result.toml`` holds the record of the reference design;
``tools/update_regression.py`` regenerates it after an intended change.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from reactorcore.io.toml_writer import TomlWriter
from reactorcore.results import CoreResult

__all__ = ["RegressionRecord"]

Value = float | str


@dataclass(frozen=True)
class RegressionRecord:
    """Named scalar quantities (numbers, or names such as the binding limit).

    Attributes
    ----------
    values : dict
    library : str
        Cross-section library id the values were computed with.
    note : str
        Free text (what the record is, how it was made).
    """

    values: dict[str, Value]
    library: str
    note: str = ""
    meta: dict[str, str] = field(default_factory=dict, compare=False)

    @classmethod
    def from_result(cls, result: CoreResult, note: str = "") -> RegressionRecord:
        th = result.th
        v: dict[str, Value] = {
            "P": result.P,
            "feasible": str(result.feasible),
            "binding": str(result.binding),
        }
        if th is not None:
            v |= {
                "T_fuel_max": float(np.nanmax(th.profiles.T_fuel_max)),
                "T0_out_mixed": th.exit.mixed.T0,
                "p0_out_mixed": th.exit.mixed.p0,
                "dp0_over_p0": th.exit.dp0_over_p0,
                "mdot_ring_1": float(th.flow_split.mdot_rings[0]),
                "stress_fraction": th.structure.stress_fraction,
            }
        c, rep = result.coupled, result.neutronics
        if c is not None and rep is not None:
            v |= {
                "outcome": c.outcome,
                "theta_critical_deg": c.theta_deg,
                "k": c.k,
                "excess_reactivity_pcm": rep.excess_reactivity_pcm,
                "shutdown_margin_pcm": rep.shutdown_margin_pcm,
                "alpha_T_pcm_per_K": rep.alpha_T_pcm_per_K,
                "peaking_total": rep.peaking_total,
                "fissile_mass_kg": rep.fissile_mass_kg,
                "leakage_fraction": rep.leakage_fraction,
            }
        for name, m in result.margins.items():
            v[f"margin.{name}"] = m.margin_fraction
        return cls(v, result.provenance.xs_library, note)

    def compare(self, other: RegressionRecord, rtol: float) -> list[str]:
        """Quantities that differ: names exactly, numbers beyond ``rtol`` (relative)."""
        out = []
        for name, ref in self.values.items():
            new = other.values.get(name)
            if isinstance(ref, str) or isinstance(new, str) or new is None:
                if new != ref:
                    out.append(f"{name}: {ref!r} -> {new!r}")
            elif not math.isclose(ref, new, rel_tol=rtol, abs_tol=rtol * 1e-3):
                out.append(f"{name}: {ref!r} -> {new!r}")
        out += [
            f"{n}: missing -> {other.values[n]!r}" for n in other.values if n not in self.values
        ]
        return out

    def save(self, path: str | Path) -> None:
        doc = {"library": self.library, "note": self.note, "values": dict(self.values)}
        Path(path).write_text(
            TomlWriter().dumps(doc, header="regression record (generated)"), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> RegressionRecord:
        d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        return cls(dict(d["values"]), str(d["library"]), str(d.get("note", "")))
