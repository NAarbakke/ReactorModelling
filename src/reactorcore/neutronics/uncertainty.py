"""Known gaps between the diffusion model and full OpenMC, reported rather than calibrated away.

The record comes from the Phase 3c cross-check of the reference design
(``data/reference/openmc_crosscheck.toml``). Two gaps matter for results:

* reactivity: k is low, more so with the drums turned out, and the total drum worth is low. So
  excess reactivity is pessimistic and the shutdown margin optimistic;
* the edge spike: the 8-group, region-averaged constants cannot resolve the ~1 cm power spike in
  the outer fuel row next to the BeO reflector, so the hot-channel power (and its fuel temperature)
  is under-predicted.

Other designs are not cross-checked; the reference numbers indicate the size of the gaps.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from importlib import resources

from reactorcore.errors import ModelWarning, Severity, WarningCode


def _pcm(value: float) -> str:
    """pcm with a space as thousands separator, e.g. ``-1 250``."""
    return f"{value:,.0f}".replace(",", " ")


@dataclass(frozen=True)
class CrossCheckRecord:
    """Diffusion against OpenMC at a few drum angles for one design."""

    source: str
    design: str
    theta_deg: tuple[float, ...]
    k_openmc: tuple[float, ...]
    k_diffusion: tuple[float, ...]
    peaking_openmc: tuple[float, ...]
    peaking_diffusion: tuple[float, ...]
    edge_power_error: tuple[float, ...]

    @classmethod
    def reference(cls) -> CrossCheckRecord:
        """The bundled record of the reference design."""
        path = resources.files("reactorcore") / "data/reference/openmc_crosscheck.toml"
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls(
            source=data["source"],
            design=data["design"],
            **{
                k: tuple(float(v) for v in data[k])
                for k in (
                    "theta_deg",
                    "k_openmc",
                    "k_diffusion",
                    "peaking_openmc",
                    "peaking_diffusion",
                    "edge_power_error",
                )
            },
        )

    # --- derived ------------------------------------------------------------------------------
    def reactivity_gap_pcm(self) -> tuple[float, ...]:
        """ρ_diffusion − ρ_OpenMC at each angle [pcm]."""
        return tuple(
            1e5 * (1.0 / ko - 1.0 / kd)
            for ko, kd in zip(self.k_openmc, self.k_diffusion, strict=True)
        )

    @staticmethod
    def _worth(k: tuple[float, ...]) -> float:
        return 1.0 / k[0] - 1.0 / k[-1]

    @property
    def drum_worth_ratio(self) -> float:
        """Total drum worth (first to last angle), diffusion / OpenMC."""
        return self._worth(self.k_diffusion) / self._worth(self.k_openmc)

    @property
    def worst_edge_error(self) -> float:
        """Most negative local power difference at the fuel edge (angles compared)."""
        return min(e for e in self.edge_power_error if not math.isnan(e))

    # --- warnings -----------------------------------------------------------------------------
    def warnings(self) -> list[ModelWarning]:
        gap = self.reactivity_gap_pcm()
        low = 100.0 * (1.0 - self.drum_worth_ratio)
        where = f"diffusion vs OpenMC: {self.source}"
        reactivity = (
            f"reactivity is lower than OpenMC by {_pcm(-gap[0])} pcm with the drums in and "
            f"{_pcm(-gap[-1])} pcm with them out (Δρ {_pcm(gap[0])} to {_pcm(gap[-1])} pcm): the "
            f"total drum worth is {low:.0f} % low ({_pcm(1e5 * self._worth(self.k_diffusion))} "
            f"against {_pcm(1e5 * self._worth(self.k_openmc))} pcm). Excess reactivity is "
            "therefore pessimistic and the shutdown margin optimistic by about that much. "
            "Not calibrated."
        )
        edge = (
            "the 8-group, region-averaged constants do not resolve the power spike in the outer "
            "fuel row next to the reflector: peaking "
            f"{self.peaking_diffusion[-1]:.2f} against {self.peaking_openmc[-1]:.2f} with the "
            f"drums out, local power up to {100 * -self.worst_edge_error:.0f} % low at the "
            "edge. The hot-channel fuel temperature is non-conservative."
        )
        return [
            ModelWarning(
                WarningCode.MODEL_UNCERTAINTY, reactivity, where, severity=Severity.WARNING
            ),
            ModelWarning(WarningCode.MODEL_UNCERTAINTY, edge, where, severity=Severity.WARNING),
        ]
