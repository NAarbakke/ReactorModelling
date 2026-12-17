"""Whole-core thermal-hydraulics: ring flow split, hot channel, fuel temperatures, exit state.

Steps of :meth:`CoreThermalHydraulics.solve`:

1. Map the power shape onto the rings (exactly conserving P_fuel) and onto the hot channel.
2. Solve the flow split: every ring, and the hot channel, starts at the inlet-plenum total pressure
   and must reach the same exit-plenum static pressure (plan issue 4). The hot channel shares that
   pressure drop but is not part of the mass balance (plan issue 15).
3. Re-solve all channels with full profiles. The hot channel runs at its balanced flow divided by
   the flow factor.
4. Fuel temperatures and thermal stress from the unit-cell conduction model.
5. Lumped bypass stream, mixed-out exit state, thermal time constant and warnings.

All channels are integrated together in one ``solve_ivp`` call (plan issue 12).
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy.integrate import trapezoid

from reactorcore.errors import InputError, ModelWarning, Severity, WarningCode
from reactorcore.gas import ThermallyPerfectMixture
from reactorcore.geometry.unit_cell import UnitCell
from reactorcore.materials.material_set import MaterialSet
from reactorcore.model.design import CoreDesign
from reactorcore.model.operating_point import CoreInlet
from reactorcore.model.requirements import HotChannelFactors
from reactorcore.model.settings import SolverSettings
from reactorcore.th.bypass import LumpedBypass
from reactorcore.th.channel import AxialHeating, ChannelFlowSolver, ChannelInlet, ChannelSolution
from reactorcore.th.correlations import (
    ColebrookFriction,
    FrictionModel,
    GnielinskiHeatTransfer,
    SmoothTubeFriction,
)
from reactorcore.th.diagnostics import ThermalHydraulicDiagnostics
from reactorcore.th.flow_split import FlowSplitSolution, FlowSplitSolver
from reactorcore.th.fuel_analysis import FuelAnalysis, FuelResult
from reactorcore.th.gas_dynamics import CompressibleFlow, FlowState, MixedOutState
from reactorcore.th.layout import CoreChannelLayout
from reactorcore.th.plenum import PlenumLosses
from reactorcore.th.power_shape import PowerDistribution, PrescribedPowerShape
from reactorcore.th.solution import (
    ChannelProfiles,
    ExitState,
    FlowSplitSummary,
    StructureResult,
    ThermalHydraulicSolution,
)

__all__ = ["CoreThermalHydraulics", "ThermalHydraulicSolution"]

FloatArray = npt.NDArray[np.float64]


class CoreThermalHydraulics:
    """Steady thermal-hydraulics of the whole core for a given power distribution.

    Parameters
    ----------
    design : CoreDesign
    settings : SolverSettings
    hot_channel_factors : HotChannelFactors
    materials : MaterialSet
    """

    #: Extrapolation distance used by the prescribed power shape when none is given [m]. Stands in
    #: for the reflector savings until the neutronics supplies the shape (Phase 4).
    DEFAULT_EXTRAPOLATION = 0.1

    def __init__(
        self,
        design: CoreDesign,
        settings: SolverSettings,
        hot_channel_factors: HotChannelFactors,
        materials: MaterialSet,
    ) -> None:
        self.design = design
        self.settings = settings
        self.hcf = hot_channel_factors
        self.materials = materials
        self.layout = CoreChannelLayout.from_design(design, settings)
        n = self.layout.n_rings
        orifice = design.orifice_K if design.orifice_K is not None else (0.0,) * n
        if len(orifice) != n:
            raise InputError(
                f"design.orifice_K has {len(orifice)} entries but settings.n_rings is {n}"
            )
        self.orifice_K = np.asarray(orifice, dtype=np.float64)
        self.heat_transfer = GnielinskiHeatTransfer(settings.smooth_transition)

    # --- set-up ---------------------------------------------------------------------------
    def prescribed_shape(self) -> PrescribedPowerShape:
        """The Phase 2 bare-core shape over the channelled region."""
        d = self.DEFAULT_EXTRAPOLATION
        geo = self.layout.geometry
        return PrescribedPowerShape(geo.R_channelled, self.design.L_active, d, d, geo.R_shaft)

    def _friction(self) -> FrictionModel:
        roughness = self.design.channels.roughness
        smooth = self.settings.smooth_transition
        if roughness > 0.0:
            return ColebrookFriction(roughness / self.layout.geometry.cell.d_channel, smooth)
        return SmoothTubeFriction(smooth)

    @property
    def hot_cell(self) -> UnitCell:
        """Unit cell of the hot channel: its diameter is divided by the diameter factor."""
        cell = self.layout.geometry.cell
        r_ch = cell.r_channel / self.hcf.diameter
        return UnitCell(r_ch, r_ch + (cell.r_fuel_inner - cell.r_channel), cell.r_outer)

    # --- solve ----------------------------------------------------------------------------
    def solve(
        self, inlet: CoreInlet, P: float, power: PowerDistribution | None = None
    ) -> ThermalHydraulicSolution:
        """Solve the core for inlet-plenum state ``inlet`` and total power ``P`` [W].

        Raises
        ------
        InputError
            If the channel flow is zero, or heat is deposited outside the fuel with no bypass flow.
        """
        design, layout, hcf = self.design, self.layout, self.hcf
        bypass_spec = design.bypass
        mdot_bypass = inlet.mdot * bypass_spec.mdot_fraction
        mdot_channels = inlet.mdot - mdot_bypass
        P_outside = P * bypass_spec.power_fraction_outside_fuel
        P_fuel = P - P_outside
        if mdot_channels <= 0.0:
            raise InputError("no flow through the fuel channels (inlet.mdot is zero)")
        if P_outside > 0.0 and mdot_bypass <= 0.0:
            raise InputError(
                "bypass: heat is deposited outside the fuel but there is no bypass flow"
            )

        shape = power if power is not None else self.prescribed_shape()
        cell = layout.geometry.cell
        power_map = shape.map_to_rings(layout.rings, cell.area, layout.z_active, P_fuel)
        q_active = np.vstack([power_map.q_lin_rings, hcf.power * power_map.q_lin_hot[None, :]])
        hot_ring = layout.ring_containing(power_map.r_hot)

        n = layout.n_rings
        d_rows = np.append(np.full(n, cell.d_channel), self.hot_cell.d_channel)
        K_rows = np.append(self.orifice_K, self.orifice_K[hot_ring])
        weights = np.append(layout.channels_per_ring * cell.flow_area, 0.0)

        gas = ThermallyPerfectMixture(inlet.composition)
        flow = CompressibleFlow(gas)
        plenum = PlenumLosses(flow, sigma=cell.void_fraction)
        settings = self.settings
        solver = ChannelFlowSolver(
            gas,
            self._friction(),
            self.heat_transfer,
            rtol=settings.ode_rtol,
            atol=settings.ode_atol,
        )
        q_heating = layout.heating_rows(q_active)

        def channel_problem(G: FloatArray) -> tuple[ChannelInlet, AxialHeating]:
            """Inputs for all channels at mass fluxes G (whole copies of the channel rows)."""
            copies = G.size // d_rows.size
            entrance = plenum.entrance_state(
                np.full(G.size, inlet.T0), np.full(G.size, inlet.p0), G, np.tile(K_rows, copies)
            )
            heating = AxialHeating(layout.x_heating, np.tile(q_heating, (copies, 1)))
            return ChannelInlet(entrance.T, entrance.p, G, np.tile(d_rows, copies)), heating

        split_solver = FlowSplitSolver(
            weights,
            mdot_channels,
            p_scale=inlet.p0,
            tol=self.FLOW_SPLIT_TOL,
            max_iter=settings.max_iter,
        )
        # One adaptive solve at the starting flows picks the integration steps (error control at
        # ode_rtol). Every later solve reuses them, so the exit pressure is a smooth function of G
        # and the Newton iteration is not disturbed by step-size changes.
        scout = solver.solve(*channel_problem(split_solver.initial_guess()), layout.x_output)
        grid = scout.z_steps
        x_end = np.array([layout.length])

        def exit_plenum_pressure(G: FloatArray) -> FloatArray:
            sol = solver.solve_on_grid(*channel_problem(G.ravel()), grid, x_end)
            p_pl = plenum.plenum_pressure(sol.p[:, -1], sol.rho[:, -1], sol.V[:, -1])
            return np.asarray(p_pl.reshape(G.shape), dtype=np.float64)

        split = split_solver.solve(exit_plenum_pressure)

        G_final = split.G.copy()
        G_final[-1] /= hcf.flow
        channels = solver.solve_on_grid(*channel_problem(G_final), grid, layout.x_output)
        p_plenum_rows = plenum.plenum_pressure(
            channels.p[:, -1], channels.rho[:, -1], channels.V[:, -1]
        )

        fuel = self._fuel(channels)
        profiles = self._profiles(channels, fuel, G_final, d_rows)
        structure = self._structure(fuel, profiles)

        ring_area = layout.channels_per_ring * cell.flow_area
        mdot_rings = ring_area * split.G[:n]
        bypass_model = LumpedBypass(
            gas, self.heat_transfer, bypass_spec.passage_d, layout.length, shape.peaking_axial
        )
        G_mean = mdot_channels / float(np.sum(ring_area))
        bypass, bypass_stream = bypass_model.solve(
            inlet.T0, mdot_bypass, P_outside, G_mean, float(split.p_plenum)
        )
        exit_state = self._exit_state(
            flow, channels, mdot_rings, ring_area, bypass_stream, inlet.p0
        )

        h0_in = float(gas.h(inlet.T0))
        energy = float(np.sum(mdot_rings * (channels.h0[:n, -1] - h0_in)))
        if mdot_bypass > 0.0:
            energy += mdot_bypass * (float(gas.h(bypass.T0_out)) - h0_in)

        choked = bool(np.any(channels.choked))
        choke_location = ""
        if choked:
            row = int(np.flatnonzero(channels.choked)[0])
            z_c = float(channels.z_choke[row]) - layout.L_inlet
            choke_location = f"{profiles.labels[row]}, z={z_c:.3f} m"

        summary = FlowSplitSummary(
            G_rings=split.G[:n],
            mdot_rings=mdot_rings,
            G_hot_balanced=float(split.G[-1]),
            p_plenum=float(split.p_plenum),
            p_plenum_rings=p_plenum_rows[:n],
            converged=split.converged,
            iterations=split.iterations,
            residual_history=split.residual_history,
        )
        warnings = self._warnings(profiles, gas, split, mdot_bypass > 0.0, power is None)
        return ThermalHydraulicSolution(
            P=P,
            P_fuel=P_fuel,
            inlet_p0=inlet.p0,
            inlet_T0=inlet.T0,
            energy_absorbed=energy,
            profiles=profiles,
            exit=exit_state,
            flow_split=summary,
            structure=structure,
            bypass=bypass,
            tau_thermal=self._time_constant(profiles),
            peaking_radial=shape.peaking_radial,
            peaking_axial=shape.peaking_axial,
            choked=choked,
            choke_location=choke_location,
            warnings=warnings,
        )

    #: Flow-split convergence on max |p_i − P| / p0_in.
    FLOW_SPLIT_TOL = 1e-10

    # --- pieces of the solution -----------------------------------------------------------
    def _fuel(self, channels: ChannelSolution) -> FuelResult:
        """Conduction and stress on the active nodes: rings share one unit cell, the hot channel
        has its own (diameter and conductivity factors)."""
        act = self.layout.active
        T_wall, q_lin = channels.T_wall[:, act], channels.q_lin[:, act]
        model = self.settings.stress_model
        rings = FuelAnalysis(self.layout.geometry.cell, self.materials, 1.0, model).solve(
            T_wall[:-1], q_lin[:-1]
        )
        hot = FuelAnalysis(self.hot_cell, self.materials, self.hcf.k_fuel, model).solve(
            T_wall[-1:], q_lin[-1:]
        )
        return FuelResult(
            *(
                np.vstack([getattr(rings, f), getattr(hot, f)])
                for f in FuelResult.__dataclass_fields__
            )
        )

    def _profiles(
        self, ch: ChannelSolution, fuel: FuelResult, G: FloatArray, d_rows: FloatArray
    ) -> ChannelProfiles:
        layout = self.layout
        act = layout.active

        def on_active(values: FloatArray) -> FloatArray:
            full = np.full(ch.p.shape, np.nan)
            full[:, act] = values
            return full

        labels = [f"ring {i + 1}" for i in range(layout.n_rings)] + ["hot"]
        return ChannelProfiles(
            labels=labels,
            z=layout.z_output,
            active=act,
            p=ch.p,
            p0=ch.p0,
            T=ch.T,
            T0=ch.T0,
            T_wall=ch.T_wall,
            V=ch.V,
            M=ch.M,
            rho=ch.rho,
            Re=ch.Re,
            Nu=ch.Nu,
            h_conv=ch.h_conv,
            q_wall=ch.q_wall,
            q_lin=ch.q_lin,
            K_v=ch.K_v,
            q_plus=ch.q_plus,
            T_fuel_max=on_active(fuel.T_fuel_max),
            T_fuel_avg=on_active(fuel.T_fuel_avg),
            T_coating_max=on_active(fuel.T_coating_max),
            G=G,
            mdot_channel=G * math.pi * d_rows**2 / 4.0,
            n_channels=np.append(layout.channels_per_ring, 1.0),
        )

    def _structure(self, fuel: FuelResult, profiles: ChannelProfiles) -> StructureResult:
        stress = np.full(profiles.p.shape, np.nan)
        stress[:, profiles.active] = fuel.peak_stress
        fraction = fuel.peak_stress / fuel.fracture_strength
        if not np.any(np.isfinite(fraction)):
            return StructureResult(
                math.nan, math.nan, math.nan, "", stress, self.settings.stress_model
            )
        row, col = np.unravel_index(int(np.nanargmax(fraction)), fraction.shape)
        z = profiles.z[profiles.active][col]
        return StructureResult(
            peak_stress=float(fuel.peak_stress[row, col]),
            fracture_strength=float(fuel.fracture_strength[row, col]),
            stress_fraction=float(fraction[row, col]),
            location=f"{profiles.labels[row]}, z={z:.3f} m",
            peak_stress_profile=stress,
            model=self.settings.stress_model,
        )

    def _exit_state(
        self,
        flow: CompressibleFlow,
        ch: ChannelSolution,
        mdot_rings: FloatArray,
        ring_area: FloatArray,
        bypass: FlowState | None,
        p0_in: float,
    ) -> ExitState:
        n = self.layout.n_rings
        T, p, V = ch.T[:n, -1], ch.p[:n, -1], ch.V[:n, -1]
        streams = FlowState(T=T, p=p, V=V, mdot=mdot_rings, area=ring_area)
        p0_streams = ch.p0[:n, -1]
        if bypass is not None:
            streams = FlowState(
                *(
                    np.append(getattr(streams, f), getattr(bypass, f))
                    for f in ("T", "p", "V", "mdot", "area")
                )
            )
            _, p0_b = flow.stagnation(bypass.T, bypass.p, bypass.V)
            p0_streams = np.append(p0_streams, p0_b)
        mixed = flow.mixed_out(streams) if np.all(np.isfinite(T)) else None
        T0_rings = ch.T0[:n, -1]
        T0_mean = float(np.sum(mdot_rings * T0_rings) / np.sum(mdot_rings))
        p0_mixed = mixed.p0 if mixed is not None else math.nan
        return ExitState(
            T0_rings=T0_rings,
            p0_rings=ch.p0[:n, -1],
            T_rings=T,
            p_rings=p,
            rho_rings=ch.rho[:n, -1],
            V_rings=V,
            M_rings=ch.M[:n, -1],
            mdot_rings=mdot_rings,
            mixed=mixed if mixed is not None else _nan_mixed(float(np.sum(streams.mdot))),
            p0_mass_averaged=float(np.sum(streams.mdot * p0_streams) / np.sum(streams.mdot)),
            dp0_over_p0=(p0_in - p0_mixed) / p0_in,
            T0_max_over_mean=float(np.max(T0_rings)) / T0_mean,
        )

    def _time_constant(self, prof: ChannelProfiles) -> float:
        """τ = Σ m c_p / Σ h A over the rings' active length (plan issue 1) [s]."""
        layout, mats = self.layout, self.materials
        cell = layout.geometry.cell
        act = prof.active
        z = prof.z[act]
        n_ch = layout.channels_per_ring
        T_fuel = prof.T_fuel_avg[:-1, act]
        heat_capacity = (
            mats.fuel.get("density")(T_fuel)
            * mats.fuel.get("specific_heat")(T_fuel)
            * cell.fuel_area
        )
        if mats.coating is not None and cell.coating_area > 0:
            T_c = prof.T_coating_max[:-1, act]
            heat_capacity = heat_capacity + (
                mats.coating.get("density")(T_c)
                * mats.coating.get("specific_heat")(T_c)
                * cell.coating_area
            )
        conductance = prof.h_conv[:-1, act] * cell.wetted_perimeter
        C = float(np.sum(n_ch * trapezoid(heat_capacity, z, axis=1)))
        G = float(np.sum(n_ch * trapezoid(conductance, z, axis=1)))
        return C / G if G > 0 else math.nan

    def _warnings(
        self,
        prof: ChannelProfiles,
        gas: ThermallyPerfectMixture,
        split: FlowSplitSolution,
        has_bypass: bool,
        prescribed: bool,
    ) -> list[ModelWarning]:
        diag = ThermalHydraulicDiagnostics(prof)
        out = [
            *diag.laminarisation(),
            *diag.correlation_range(),
            *diag.gas_range(gas),
            *diag.material_range(self.materials),
            *diag.equivalent_cylinder(self.design.shape),
            *diag.approximations(has_bypass, prescribed),
            *self.materials.warnings(),
        ]
        if not split.converged:
            out.append(
                ModelWarning(
                    WarningCode.CONVERGENCE,
                    f"flow split did not converge in {split.iterations} iterations"
                    + (" (a channel choked)" if split.choked else ""),
                    "flow split",
                    Severity.SEVERE,
                )
            )
        return out


def _nan_mixed(mdot: float) -> MixedOutState:
    """A mixed-out state of NaNs, for a choked core whose exit is not reached."""
    nan = math.nan
    return MixedOutState(nan, nan, nan, nan, nan, nan, nan, mdot)
