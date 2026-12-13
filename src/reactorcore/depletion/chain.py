"""The short depletion chain of a mission (``data/depletion/short_chain_endfb80.toml``).

Built from the ENDF/B-VIII.0 fast-spectrum chain by ``tools/build_short_chain.py``: U-235, the
U-238 → U-239 → Np-239 → Pu-239 chain, I-135 → Xe-135 and Nd-149 → Pm-149 → Sm-149, with shorter-
lived precursors folded into effective fission yields.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path


@dataclass(frozen=True)
class ShortChain:
    """Nuclides, decay, capture and fission-yield data of the short chain."""

    source: str
    nuclides: tuple[str, ...]
    half_lives_s: dict[str, float | None]
    decay: dict[str, dict[str, float]]
    capture: dict[str, dict[str, float]]
    fission_yields: dict[str, dict[str, float]]

    @classmethod
    def load(cls, path: Path) -> ShortChain:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        return cls._from_dict(data)

    @classmethod
    def bundled(cls) -> ShortChain:
        path = resources.files("reactorcore") / "data/depletion/short_chain_endfb80.toml"
        return cls._from_dict(tomllib.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def _from_dict(cls, data: dict) -> ShortChain:  # type: ignore[type-arg]
        nucs = tuple(data["tracked"])
        info = data["nuclides"]
        hl = {
            n: (None if info[n]["half_life_s"] == "stable" else float(info[n]["half_life_s"]))
            for n in nucs
        }
        yields = {
            f: {k: float(v) for k, v in y.items() if k != "energy_eV"}
            for f, y in data["fission_yields"].items()
        }
        return cls(
            source=data["source"],
            nuclides=nucs,
            half_lives_s=hl,
            decay={n: dict(info[n].get("decay", {})) for n in nucs},
            capture={n: dict(info[n].get("capture", {})) for n in nucs},
            fission_yields=yields,
        )

    def index(self, nuclide: str) -> int:
        return self.nuclides.index(nuclide)

    def decay_constant(self, nuclide: str) -> float:
        """λ [1/s]; 0 for stable nuclides."""
        hl = self.half_lives_s[nuclide]
        return 0.0 if hl is None else math.log(2.0) / hl

    def decay_branching(self, parent: str, daughter: str) -> float:
        return self.decay[parent].get(daughter, 0.0)

    def yields(self, fissile: str) -> dict[str, float]:
        """Effective yield of each tracked nuclide per fission of ``fissile`` (0 if none)."""
        y = self.fission_yields.get(fissile, {})
        return {n: y.get(n, 0.0) for n in self.nuclides}
