"""Result containers of the core thermal-hydraulics.

Per-channel arrays have shape (n_rings + 1, n_z): one row per radial ring (innermost first), then
the hot channel as the last row (label ``"hot"``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from reactorcore.errors import ModelWarning
from reactorcore.th.gas_dynamics import MixedOutState

__all__ = [
    "BypassResult",
    "ChannelProfiles",
    "ExitState",
    "FlowSplitSummary",
    "StructureResult",
    "ThermalHydraulicSolution",
]

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class ChannelProfiles:
    """Axial profiles for every ring and the hot channel.

    Attributes
    ----------
    labels : list of str
        ``"ring 1"`` … ``"ring n"``, then ``"hot"``.
    z : ndarray (n_z,)
        Axial position [m] measured from the start of the active (fuelled) length. Negative in the
        unfuelled inlet length, above L_active in the outlet length.
    active : ndarray of bool (n_z,)
        True on the fuelled length.
    p, p0 : ndarray
        Static and total pressure [Pa].
    T, T0, T_wall : ndarray
        Bulk static, total and wall temperature [K].
    V, M, rho : ndarray
        Velocity [m/s], Mach [-], density [kg/m³].
    Re, Nu, h_conv : ndarray
        Reynolds [-], Nusselt [-], heat-transfer coefficient [W/(m²·K)].
    q_wall, q_lin : ndarray
        Wall heat flux [W/m²] and linear power per channel [W/m].
    K_v, q_plus : ndarray
        Laminarisation acceleration and heating parameters [-].
    T_fuel_max, T_fuel_avg, T_coating_max : ndarray
        Peak and volume-averaged fuel temperature, and coating peak temperature [K]. NaN off the
        active length; ``T_coating_max`` is NaN everywhere without a coating.
    G : ndarray (n_rings + 1,)
        Mass flux per channel [kg/(m²·s)].
    mdot_channel : ndarray (n_rings + 1,)
        Mass flow of one channel [kg/s].
    n_channels : ndarray (n_rings + 1,)
        Number of channels the row stands for (non-integer; 1 for the hot channel).
    """

    labels: list[str]
    z: FloatArray
    active: BoolArray
    p: FloatArray
    p0: FloatArray
    T: FloatArray
    T0: FloatArray
    T_wall: FloatArray
    V: FloatArray
    M: FloatArray
    rho: FloatArray
    Re: FloatArray
    Nu: FloatArray
    h_conv: FloatArray
    q_wall: FloatArray
    q_lin: FloatArray
    K_v: FloatArray
    q_plus: FloatArray
    T_fuel_max: FloatArray
    T_fuel_avg: FloatArray
    T_coating_max: FloatArray
    G: FloatArray
    mdot_channel: FloatArray
    n_channels: FloatArray


@dataclass(frozen=True)
class ExitState:
    """Air leaving the core: per ring, and mixed out with the bypass in the exit plenum.

    Attributes
    ----------
    T0_rings, p0_rings, T_rings, p_rings, rho_rings, V_rings, M_rings : ndarray (n_rings,)
        Channel exit state of each ring (SI units).
    mdot_rings : ndarray (n_rings,)
        Ring total mass flow [kg/s].
    mixed : MixedOutState
        Constant-area mixed-out state of all rings plus the bypass (conserves mass, momentum and
        energy). This is the headline exit state.
    p0_mass_averaged : float
        Mass-flow-averaged total pressure of the same streams [Pa].
    dp0_over_p0 : float
        Core total-pressure loss (p0_in − p0_mixed) / p0_in [-].
    T0_max_over_mean : float
        Exit non-uniformity: highest ring T0 over the mass-averaged ring T0 [-].
    """

    T0_rings: FloatArray
    p0_rings: FloatArray
    T_rings: FloatArray
    p_rings: FloatArray
    rho_rings: FloatArray
    V_rings: FloatArray
    M_rings: FloatArray
    mdot_rings: FloatArray
    mixed: MixedOutState
    p0_mass_averaged: float
    dp0_over_p0: float
    T0_max_over_mean: float


@dataclass(frozen=True)
class FlowSplitSummary:
    """Outcome of the ring flow split.

    Attributes
    ----------
    G_rings : ndarray (n_rings,)
        Mass flux in each ring [kg/(m²·s)].
    mdot_rings : ndarray (n_rings,)
        Ring total mass flow [kg/s].
    G_hot_balanced : float
        Hot-channel mass flux at the common pressure drop, before the flow factor [kg/(m²·s)].
    p_plenum : float
        Exit-plenum static pressure [Pa].
    p_plenum_rings : ndarray (n_rings,)
        Exit-plenum pressure each ring reaches at the final split [Pa] (equal at convergence).
    converged : bool
    iterations : int
    residual_history : list of float
    """

    G_rings: FloatArray
    mdot_rings: FloatArray
    G_hot_balanced: float
    p_plenum: float
    p_plenum_rings: FloatArray
    converged: bool
    iterations: int
    residual_history: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class StructureResult:
    """Thermal stress in the fuel unit cell.

    Attributes
    ----------
    peak_stress : float
        Largest tensile thermal stress anywhere in the core, hot channel included [Pa].
    fracture_strength : float
        Fracture strength at the location of the peak [Pa].
    stress_fraction : float
        peak_stress / fracture_strength [-].
    location : str
        Where the peak occurs.
    peak_stress_profile : ndarray (n_rings + 1, n_z)
        Peak tensile stress at each node [Pa]; NaN off the active length.
    model : str
        ``"generalised_plane_strain"`` or ``"plane_strain"``.
    """

    peak_stress: float
    fracture_strength: float
    stress_fraction: float
    location: str
    peak_stress_profile: FloatArray
    model: str


@dataclass(frozen=True)
class BypassResult:
    """Lumped reflector and drum cooling channel (plan issue 14).

    Attributes
    ----------
    mdot : float
        Bypass mass flow [kg/s].
    Q : float
        Heat picked up outside the fuel [W].
    T0_out : float
        Bypass exit total temperature [K].
    T_surface_max : float
        Estimated peak reflector/drum surface temperature [K] (flagged approximation).
    h_conv : float
        Heat-transfer coefficient in the passages [W/(m²·K)].
    Re : float
        Passage Reynolds number [-].
    n_passages : float
        Number of passages of the given diameter that carry the flow at the core's mean mass flux.
    """

    mdot: float
    Q: float
    T0_out: float
    T_surface_max: float
    h_conv: float
    Re: float
    n_passages: float


@dataclass(frozen=True)
class ThermalHydraulicSolution:
    """Everything the core thermal-hydraulics computes for one operating point.

    Attributes
    ----------
    P, P_fuel : float
        Total power and the part deposited in the fuel [W].
    inlet_p0, inlet_T0 : float
        Inlet-plenum state [Pa], [K].
    energy_absorbed : float
        Σ ṁ Δh0 over rings and bypass [W]; equals P to round-off when converged.
    profiles : ChannelProfiles
    exit : ExitState
    flow_split : FlowSplitSummary
    structure : StructureResult
    bypass : BypassResult
    tau_thermal : float
        Core thermal time constant (Σ m c_p)/(Σ h A) [s] (plan issue 1).
    peaking_radial, peaking_axial : float
        Peaking factors of the power shape used [-].
    choked : bool
    choke_location : str
    warnings : list of ModelWarning
    """

    P: float
    P_fuel: float
    inlet_p0: float
    inlet_T0: float
    energy_absorbed: float
    profiles: ChannelProfiles
    exit: ExitState
    flow_split: FlowSplitSummary
    structure: StructureResult
    bypass: BypassResult
    tau_thermal: float
    peaking_radial: float
    peaking_axial: float
    choked: bool
    choke_location: str
    warnings: list[ModelWarning] = field(default_factory=list)
