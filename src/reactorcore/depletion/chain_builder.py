"""Collapse a full OpenMC depletion chain (``chain.xml``) into a short chain for one mission.

Over a mission of hours to days, only a handful of nuclides change reactivity measurably. The
builder keeps a *tracked* set and folds every untracked, short-lived nuclide (half-life below
``short_s``) into the tracked nuclides it decays to, so

* the effective fission yield of a tracked nuclide is its independent yield plus the independent
  yields of its short-lived precursors, weighted by their branching into it;
* decay and capture of a tracked nuclide lead to tracked nuclides through short-lived states.

Untracked nuclides with longer half-lives end the walk. Those that would still feed a tracked
nuclide within the mission are reported by :meth:`ShortChainBuilder.lost_feeds`, so the cut can be
checked. Pure Python (``xml.etree``); no OpenMC needed.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path


@dataclass(frozen=True)
class _Nuclide:
    half_life: float | None
    decays: tuple[tuple[str, float], ...]  # (target, branching)
    captures: tuple[tuple[str, float], ...]  # (n,gamma) targets
    yields: dict[float, dict[str, float]]  # energy [eV] -> product -> independent yield


class ShortChainBuilder:
    """The tracked part of a depletion chain, with short-lived states folded in."""

    def __init__(
        self, nuclides: dict[str, _Nuclide], tracked: Iterable[str], short_s: float
    ) -> None:
        self.nuclides = nuclides
        self.tracked = tuple(tracked)
        self.short_s = short_s
        missing = set(self.tracked) - set(nuclides)
        if missing:
            raise KeyError(f"not in the chain: {sorted(missing)}")
        self._reach = cache(self._reach_uncached)

    @classmethod
    def from_xml(cls, path: Path, tracked: Iterable[str], short_s: float) -> ShortChainBuilder:
        root = ET.parse(path).getroot()
        nuclides: dict[str, _Nuclide] = {}
        for n in root.findall("nuclide"):
            hl = n.get("half_life")
            decays = tuple(
                (d.get("target") or "", float(d.get("branching_ratio") or 1.0))
                for d in n.findall("decay")
                if d.get("target") and d.get("type") != "sf"
            )
            captures = tuple(
                (r.get("target") or "", float(r.get("branching_ratio") or 1.0))
                for r in n.findall("reaction")
                if r.get("type") == "(n,gamma)" and r.get("target")
            )
            yields: dict[float, dict[str, float]] = {}
            fy = n.find("neutron_fission_yields")
            if fy is not None:
                for block in fy.findall("fission_yields"):
                    products = (block.findtext("products") or "").split()
                    data = [float(v) for v in (block.findtext("data") or "").split()]
                    yields[float(block.get("energy") or 0.0)] = dict(
                        zip(products, data, strict=True)
                    )
            nuclides[n.get("name") or ""] = _Nuclide(
                float(hl) if hl is not None else None, decays, captures, yields
            )
        return cls(nuclides, tracked, short_s)

    # --- walking ------------------------------------------------------------------------------
    def _short(self, name: str) -> bool:
        hl = self.nuclides[name].half_life if name in self.nuclides else None
        return hl is not None and hl < self.short_s

    def _reach_uncached(self, name: str) -> tuple[tuple[str, float], ...]:
        """Tracked nuclides ``name`` ends up as, through untracked short-lived states."""
        if name in self.tracked:
            return ((name, 1.0),)
        if name not in self.nuclides or not self._short(name):
            return ()
        out: dict[str, float] = {}
        for target, br in self.nuclides[name].decays:
            for t, p in self._reach(target):
                out[t] = out.get(t, 0.0) + br * p
        return tuple(out.items())

    def _fold(self, branches: Iterable[tuple[str, float]]) -> dict[str, float]:
        out: dict[str, float] = {}
        for target, br in branches:
            for t, p in self._reach(target):
                out[t] = out.get(t, 0.0) + br * p
        return out

    # --- chain data ---------------------------------------------------------------------------
    def half_life(self, name: str) -> float | None:
        """Half-life [s], or None if stable."""
        return self.nuclides[name].half_life

    def decay_targets(self, name: str) -> dict[str, float]:
        """Tracked daughters of ``name`` and their branching (through short-lived states)."""
        return self._fold(self.nuclides[name].decays)

    def capture_targets(self, name: str) -> dict[str, float]:
        """Tracked products of (n,γ) on ``name`` (through short-lived states)."""
        return self._fold(self.nuclides[name].captures)

    def yield_energy(self, fissile: str, energy_eV: float) -> float:
        """The tabulated yield energy closest to ``energy_eV`` (in log energy)."""
        energies = self.nuclides[fissile].yields
        if not energies:
            raise KeyError(f"{fissile} has no fission yields")
        return min(energies, key=lambda e: abs(math.log(max(e, 1e-5) / energy_eV)))

    def fission_yields(self, fissile: str, energy_eV: float) -> dict[str, float]:
        """Effective yields of every tracked nuclide per fission of ``fissile``."""
        independent = self.nuclides[fissile].yields[self.yield_energy(fissile, energy_eV)]
        out = dict.fromkeys(self.tracked, 0.0)
        out.update(self._fold(independent.items()))
        return out

    def lost_feeds(self, fissile: str, energy_eV: float, horizon_s: float) -> dict[str, float]:
        """Yield that reaches a tracked nuclide only through an untracked nuclide with a
        half-life between ``short_s`` and ``horizon_s`` (so the short chain drops it)."""
        independent = self.nuclides[fissile].yields[self.yield_energy(fissile, energy_eV)]
        lost: dict[str, float] = {}
        for product, y in independent.items():
            if product in self.tracked or product not in self.nuclides:
                continue
            hl = self.nuclides[product].half_life
            if hl is None or hl < self.short_s or hl > horizon_s:
                continue
            for t, p in self._fold(self.nuclides[product].decays).items():
                lost[t] = lost.get(t, 0.0) + y * p
        return lost
