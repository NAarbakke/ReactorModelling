"""Numerical solver settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from reactorcore.errors import InputError
from reactorcore.model.checks import Check

__all__ = ["SolverSettings"]


@dataclass(frozen=True, slots=True)
class SolverSettings:
    """Numerical settings. Ring count and mesh are fixed within a run, which keeps results smooth.

    Attributes
    ----------
    fidelity : {"fast", "full"}
        "fast" = 2D R-Z diffusion. "full" (3D) is Phase 6.
    power_shape : {"coupled", "prescribed"}
        "coupled" (default) iterates neutronics and thermal-hydraulics to a critical state.
        "prescribed" uses the Phase 2 J0 cos shape with no neutronics (thermal studies only).
    xs_library : str
        Id of the bundled cross-section library (``data/xs/<id>.npz``).
    n_rings : int
        Number of radial thermal-hydraulic rings (plus one hot channel).
    n_axial : int
        Axial thermal-hydraulic output nodes over the active length.
    nr_neutronics, nz_neutronics : int
        Neutronics mesh cells per region dimension.
    ode_rtol, ode_atol : float
        ``solve_ivp`` tolerances.
    picard_tol_q : float
        Convergence tolerance on ‖Δq'''‖/‖q'''‖.
    picard_tol_k_pcm : float
        Convergence tolerance on |Δk| [pcm].
    max_iter : int
        Maximum number of Picard iterations.
    relax : float
        Starting under-relaxation factor on the power shape, in (0, 1] (then adapted by Aitken).
    smooth_transition : bool
        Use a C¹ smoothstep instead of Gnielinski's linear laminar–turbulent blend (plan issue 3).
    stress_model : {"generalised_plane_strain", "plane_strain"}
        Thermoelastic model of the unit cell (plan issue 5).
    neutronics_cache_dT : float
        Reuse the cached neutronics if fuel temperatures moved less than this [K].
    warm_start : CoreResult, optional
        A previous result to start the iteration from. Not saved in scenario files, and not
        included in equality comparisons.
    """

    fidelity: Literal["fast", "full"] = "fast"
    power_shape: Literal["coupled", "prescribed"] = "coupled"
    xs_library: str = "endfb80_8g"
    n_rings: int = 6
    n_axial: int = 60
    nr_neutronics: int = 40
    nz_neutronics: int = 40
    ode_rtol: float = 1e-8
    ode_atol: float = 1e-10
    picard_tol_q: float = 1e-4
    picard_tol_k_pcm: float = 10.0
    max_iter: int = 50
    relax: float = 0.5
    smooth_transition: bool = False
    stress_model: Literal["generalised_plane_strain", "plane_strain"] = "generalised_plane_strain"
    neutronics_cache_dT: float = 5.0
    warm_start: Any = field(default=None, compare=False, metadata={"serialise": False})

    def __post_init__(self) -> None:
        for name in ("n_rings", "n_axial", "nr_neutronics", "nz_neutronics", "max_iter"):
            if getattr(self, name) < 1:
                raise InputError(f"settings.{name} must be >= 1")
        for name in (
            "ode_rtol",
            "ode_atol",
            "picard_tol_q",
            "picard_tol_k_pcm",
            "neutronics_cache_dT",
        ):
            Check.positive(f"settings.{name}", getattr(self, name))
        if self.power_shape not in ("coupled", "prescribed"):
            raise InputError("settings.power_shape must be 'coupled' or 'prescribed'")
        if not self.xs_library.strip():
            raise InputError("settings.xs_library must not be empty")
        if not 0.0 < self.relax <= 1.0:
            raise InputError("settings.relax must be in (0, 1]")
