"""Lumped reflector and drum cooling channel (plan issue 14).

A fraction of the inlet flow passes through cooling passages in the reflector and drums and picks
up the heat deposited outside the fuel. It is modelled as one lumped stream:

* exit total enthalpy from the energy balance, h0_out = h0_in + Q / ṁ (exact);
* the stream joins the exit plenum at the plenum static pressure, at the core's mean mass flux
  (this sets its flow area for the mixed-out average);
* the peak surface temperature is estimated as T0_out + q''_peak / h, with the passage heat flux
  peaked by the axial power-shape factor and h from Gnielinski at the hottest air temperature.

This is a deliberately simple estimate, and the result carries an approximation warning.
"""

from __future__ import annotations

import math

import numpy as np

from reactorcore.gas.base import GasModel
from reactorcore.th.correlations import GnielinskiHeatTransfer
from reactorcore.th.gas_dynamics import CompressibleFlow, FlowState
from reactorcore.th.solution import BypassResult

__all__ = ["LumpedBypass"]


class LumpedBypass:
    """Bypass stream and reflector/drum temperature estimate.

    Parameters
    ----------
    gas : GasModel
    heat_transfer : GnielinskiHeatTransfer
    passage_d : float
        Equivalent passage diameter [m].
    length : float
        Passage length, taken as the full channel length [m].
    peaking_axial : float
        Axial peak-to-average of the heating along the passages [-].
    """

    def __init__(
        self,
        gas: GasModel,
        heat_transfer: GnielinskiHeatTransfer,
        passage_d: float,
        length: float,
        peaking_axial: float,
    ) -> None:
        self.gas = gas
        self.flow = CompressibleFlow(gas)
        self.heat_transfer = heat_transfer
        self.d = passage_d
        self.length = length
        self.peaking_axial = peaking_axial

    def solve(
        self, T0_in: float, mdot: float, Q: float, G_ref: float, p_plenum: float
    ) -> tuple[BypassResult, FlowState | None]:
        """Bypass result and its exit stream (None if there is no bypass flow).

        Parameters
        ----------
        T0_in : float
            Inlet-plenum total temperature [K].
        mdot : float
            Bypass mass flow [kg/s].
        Q : float
            Heat deposited outside the fuel [W].
        G_ref : float
            Mass flux at which the stream joins the exit plenum [kg/(m²·s)].
        p_plenum : float
            Exit-plenum static pressure [Pa].
        """
        if mdot <= 0.0:
            return BypassResult(0.0, 0.0, T0_in, T0_in, math.nan, math.nan, 0.0), None
        gas = self.gas
        h0_out = float(gas.h(T0_in)) + Q / mdot
        T0_out = float(gas.T_from_h(h0_out))
        T = self.flow.static_T_from_h0(
            np.array([h0_out]), np.array([p_plenum]), np.array([G_ref]), np.array([T0_out])
        )
        V = G_ref * gas.R * T / p_plenum
        area = mdot / G_ref

        n_passages = area / (math.pi * self.d**2 / 4.0)
        q_wall_peak = Q / (n_passages * math.pi * self.d * self.length) * self.peaking_axial
        mu, k_gas = float(gas.mu(T0_out)), float(gas.k(T0_out))
        Re = G_ref * self.d / mu
        Pr = mu * float(gas.cp(T0_out)) / k_gas
        h = float(self.heat_transfer.nusselt(Re, Pr)) * k_gas / self.d
        result = BypassResult(
            mdot=mdot,
            Q=Q,
            T0_out=T0_out,
            T_surface_max=T0_out + q_wall_peak / h,
            h_conv=h,
            Re=Re,
            n_passages=n_passages,
        )
        stream = FlowState(
            T=T, p=np.array([p_plenum]), V=V, mdot=np.array([mdot]), area=np.array([area])
        )
        return result, stream
