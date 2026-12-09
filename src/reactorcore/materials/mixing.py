"""Effective properties of dispersion fuels (particles in a continuous matrix).

Conductivity follows the Maxwell–Eucken relation (theory doc §4.2):

    k_eff = k_m [2 k_m + k_d − 2φ(k_m − k_d)] / [2 k_m + k_d + φ(k_m − k_d)]

Here k_m is the matrix conductivity, k_d the dispersed-particle conductivity and φ the particle
volume fraction. Source: J. C. Maxwell, *A Treatise on Electricity and Magnetism* (1873), as
extended by A. Eucken (1932) to thermal conductivity; the form is as in theory doc §4.2. It is
reasonable up to moderate φ, so check it against data for the actual material. There is a warning
above φ = 0.5.

Density mixes exactly by volume, and specific heat exactly by mass.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from reactorcore.errors import ModelWarning, WarningCode
from reactorcore.materials.card import MaterialCard, Property

__all__ = ["DispersionMixer", "MixingRules"]

FloatArray = npt.NDArray[np.float64]


class MixingRules:
    """The mixing formulas themselves. Pure functions, vectorised over temperature."""

    #: Above this particle fraction the Maxwell–Eucken relation is flagged as extrapolated.
    MAXWELL_EUCKEN_PHI_WARN = 0.5

    @staticmethod
    def maxwell_eucken(k_m: npt.ArrayLike, k_d: npt.ArrayLike, phi: float) -> FloatArray:
        """Effective conductivity of a dispersion [W/(m·K)].

        Parameters
        ----------
        k_m : array_like
            Matrix (continuous phase) conductivity [W/(m·K)].
        k_d : array_like
            Dispersed-phase conductivity [W/(m·K)].
        phi : float
            Dispersed-phase volume fraction [-].
        """
        km = np.asarray(k_m, dtype=np.float64)
        kd = np.asarray(k_d, dtype=np.float64)
        return np.asarray(
            km * (2 * km + kd - 2 * phi * (km - kd)) / (2 * km + kd + phi * (km - kd)),
            dtype=np.float64,
        )

    @staticmethod
    def density(rho_m: npt.ArrayLike, rho_d: npt.ArrayLike, phi: float) -> FloatArray:
        """Volume-weighted density [kg/m³] (exact)."""
        return np.asarray(
            (1 - phi) * np.asarray(rho_m, dtype=np.float64)
            + phi * np.asarray(rho_d, dtype=np.float64),
            dtype=np.float64,
        )

    @staticmethod
    def specific_heat(
        cp_m: npt.ArrayLike,
        cp_d: npt.ArrayLike,
        rho_m: npt.ArrayLike,
        rho_d: npt.ArrayLike,
        phi: float,
    ) -> FloatArray:
        """Mass-weighted specific heat [J/(kg·K)] (exact for a mechanical mixture)."""
        w_m = (1 - phi) * np.asarray(rho_m, dtype=np.float64)
        w_d = phi * np.asarray(rho_d, dtype=np.float64)
        cp = (
            w_m * np.asarray(cp_m, dtype=np.float64) + w_d * np.asarray(cp_d, dtype=np.float64)
        ) / (w_m + w_d)
        return np.asarray(cp, dtype=np.float64)


class DispersionMixer:
    """Fills in the thermal properties of a dispersion card from its matrix and particle cards.

    The mixed properties are tabulated on a fine temperature grid (``grid_step`` apart, covering
    the constituents' tables). Maxwell–Eucken is nonlinear in k, so a coarse grid would give
    interpolation errors.

    Parameters
    ----------
    grid_step : float
        Temperature spacing of the tabulated result [K].
    """

    #: Grid used when both constituents give constant properties [K].
    DEFAULT_RANGE = (300.0, 3000.0)

    def __init__(self, grid_step: float = 10.0) -> None:
        self.grid_step = grid_step

    def resolve(
        self, card: MaterialCard, matrix: MaterialCard, particle: MaterialCard
    ) -> MaterialCard:
        """Return a copy of ``card`` with density, specific heat and conductivity filled in.

        Values the card gives explicitly are kept as they are.
        """
        assert card.dispersion is not None
        phi = card.dispersion.particle_volume_fraction
        T = self._grid(matrix, particle)
        placeholder = (
            card.dispersion.placeholder
            or bool(matrix.placeholder_properties())
            or bool(particle.placeholder_properties())
        )
        note = f"computed from '{matrix.id}' (matrix) and '{particle.id}' (particles), phi={phi}"

        rho_m, rho_d = matrix.get("density")(T), particle.get("density")(T)
        computed = {
            "density": ("kg/m^3", "volume-weighted", MixingRules.density(rho_m, rho_d, phi)),
            "specific_heat": (
                "J/(kg*K)",
                "mass-weighted",
                MixingRules.specific_heat(
                    matrix.get("specific_heat")(T),
                    particle.get("specific_heat")(T),
                    rho_m,
                    rho_d,
                    phi,
                ),
            ),
            "conductivity": (
                "W/(m*K)",
                "Maxwell–Eucken (theory §4.2)",
                MixingRules.maxwell_eucken(matrix.k(T), particle.k(T), phi),
            ),
        }
        props = dict(card.properties)
        for name, (units, rule, values) in computed.items():
            if name not in props:
                props[name] = Property(
                    name,
                    units,
                    f"{rule}; {note}",
                    placeholder,
                    tuple(T.tolist()),
                    tuple(values.tolist()),
                )
        return card.with_properties(props)

    def _grid(self, matrix: MaterialCard, particle: MaterialCard) -> FloatArray:
        """Temperatures covering every constituent table, ``grid_step`` apart."""
        nodes = [
            T
            for c in (matrix, particle)
            for name in ("density", "specific_heat", "conductivity")
            for T in c.get(name).T_K
        ]
        lo, hi = (min(nodes), max(nodes)) if nodes else self.DEFAULT_RANGE
        n = max(2, int(np.ceil((hi - lo) / self.grid_step)) + 1)
        return np.linspace(lo, hi, n)

    @staticmethod
    def warnings(card: MaterialCard) -> list[ModelWarning]:
        """Warn when Maxwell–Eucken is used beyond moderate volume fractions."""
        phi_warn = MixingRules.MAXWELL_EUCKEN_PHI_WARN
        if card.dispersion and card.dispersion.particle_volume_fraction > phi_warn:
            return [
                ModelWarning(
                    WarningCode.CORRELATION_RANGE,
                    f"Maxwell–Eucken used at phi={card.dispersion.particle_volume_fraction} "
                    f"> {phi_warn}",
                    f"material:{card.id}",
                )
            ]
        return []
