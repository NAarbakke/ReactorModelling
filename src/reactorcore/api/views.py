"""What the browser receives: plain dicts built from scenarios and results.

Every view returns SI values (K, Pa, m, W, kg/s); the front end converts for display. Arrays keep
the model's layout: profiles are (channel, z) with the hot channel last, R-Z fields are (z, r)
and flux is (group, z, r). Pass a view through :func:`~reactorcore.api.jsonable.to_json` before
sending it.
"""

from __future__ import annotations

import re
from typing import Any

from reactorcore.coupling.reactivity import WorthCurve
from reactorcore.geometry.core_geometry import CoreGeometry
from reactorcore.io.results_io import PROFILE_COLUMNS, ResultWriter
from reactorcore.model.scenario import Scenario
from reactorcore.modes.flood import FloodReport
from reactorcore.modes.sweep import SweepResult
from reactorcore.neutronics.layout import CoreNeutronicsLayout, drum_weight
from reactorcore.results import CoreResult
from reactorcore.th.layout import CoreChannelLayout

__all__ = ["FloodView", "GeometryView", "ResultView", "SweepView", "WorthCurveView"]

#: Units of the profile series, SI.
PROFILE_UNITS: dict[str, str] = {
    "p": "Pa", "p0": "Pa", "T": "K", "T0": "K", "T_wall": "K", "V": "m/s", "M": "-",
    "rho": "kg/m³", "Re": "-", "Nu": "-", "h_conv": "W/(m²·K)", "q_wall": "W/m²",
    "q_lin": "W/m", "T_fuel_max": "K", "T_fuel_avg": "K", "T_coating_max": "K",
    "K_v": "-", "q_plus": "-", "stress": "Pa",
}  # fmt: skip

#: The profile on which each margin's limit is drawn (None: not a profile quantity).
MARGIN_PROFILE: dict[str, str] = {
    "T_fuel_max": "T_fuel_max",
    "T_coating_max": "T_coating_max",
    "mach_max": "M",
}

_LOCATION = re.compile(r"^(?P<channel>.+?), z=(?P<z>[-+0-9.eE]+) m$")


class GeometryView:
    """Everything needed to draw the core, from the scenario alone (no solve)."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario

    def to_dict(self) -> dict[str, Any]:
        scn = self.scenario
        d = scn.design
        geo = CoreGeometry.from_design(d)
        layout = CoreNeutronicsLayout.from_design(d, scn.settings)
        rings = CoreChannelLayout.from_design(d, scn.settings).rings
        theta = d.drums.theta_deg if d.drums is not None else 0.0
        w = drum_weight(theta, layout.drum_curve)
        zones = []
        for zone in layout.zones:
            comp = {m: f for m, f in zone.composition_at(w).items() if f > 0}
            zones.append(
                {
                    "name": zone.name,
                    "r": zone.r,
                    "z": zone.z,
                    "composition": comp,
                    "material": max(comp, key=lambda m: comp[m]) if comp else None,
                    "channelled": zone.channelled,
                }
            )
        drums = None
        if d.drums is not None:
            dr = d.drums
            drums = {
                "n": dr.n,
                "radius": dr.radius,
                "center_radius": d.drum_center_radius,
                "absorber_arc_deg": dr.absorber_arc_deg,
                "absorber_thickness": dr.t_absorber,
                "absorber_material": dr.absorber_material,
                "theta_deg": dr.theta_deg,
            }
        rods = None
        if d.rods is not None:
            r = d.rods
            rods = {
                "count": r.count,
                "ring_radius": r.ring_radius,
                "radius": r.radius,
                "insertion_depth": r.insertion_depth,
            }
        ax = d.axial_reflector
        return {
            "shape": scn.to_dict()["design"]["shape"],
            "R_channelled": geo.R_channelled,
            "R_core": d.R_core_equivalent,
            "R_outer": d.R_core_equivalent + d.radial_reflector.thickness,
            "L_active": d.L_active,
            "z_bottom": -ax.thickness_inlet,
            "z_top": d.L_active + ax.thickness_outlet,
            "channels": {
                "d_channel": d.channels.d_channel,
                "pitch": d.channels.pitch,
                "lattice": d.channels.lattice,
                "border_width": d.channels.border_width,
            },
            "materials": {
                "fuel": d.fuel.material,
                "structure": d.structure_material,
                "radial_reflector": d.radial_reflector.material,
                "axial_reflector": ax.material,
            },
            "drums": drums,
            "rods": rods,
            "shaft": None
            if d.shaft is None
            else {"radius": d.shaft.radius, "material": d.shaft.material},
            "th_ring_edges": rings.r_edges,
            "zones": zones,
        }


class FloodView:
    """The flooding analysis as the front end plots it."""

    def __init__(self, report: FloodReport) -> None:
        self.report = report

    def to_dict(self) -> dict[str, Any]:
        r = self.report
        return {
            "water_fraction": r.flooding.water_fraction,
            "submerged": r.flooding.submerged,
            "required_margin_pcm": r.required_margin_pcm,
            "can_be_held": r.can_be_held,
            "states": [
                {
                    "name": s.name,
                    "k_dry": s.k_dry,
                    "k_flooded": s.k_flooded,
                    "k_worst": s.k_worst,
                    "worst_fraction": s.worst_fraction,
                    "water_worth_pcm": s.water_worth_pcm,
                    "shutdown_margin_pcm": s.shutdown_margin_pcm,
                    "verdict": s.verdict,
                }
                for s in r.states
            ],
            "drums": {
                "theta_deg": r.theta_deg,
                "k_dry": r.k_drums_dry,
                "k_flooded": r.k_drums_flooded,
                "k_flooded_rods_in": r.k_drums_flooded_rods_in,
                "theta_critical_dry_deg": r.theta_critical_dry_deg,
                "theta_critical_flooded_deg": r.theta_critical_flooded_deg,
            },
            "rods": {
                "depth": r.rod_depth,
                "k_drums_in": r.k_rods_drums_in,
                "k_drums_out": r.k_rods_drums_out,
            },
            "water": {"fraction": r.water_fraction, "k": r.k_water},
            "warnings": [w.message for w in r.warnings],
        }


class ResultView:
    """A solved scenario: summary, margins, profiles, R-Z fields, neutronics and warnings."""

    def __init__(self, result: CoreResult, scenario: Scenario) -> None:
        self.result = result
        self.scenario = scenario

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "margins": self.margins(),
            "profiles": self.profiles(),
            "rz": self.rz(),
            "neutronics": self.neutronics(),
            "geometry": GeometryView(self.scenario).to_dict(),
            "warnings": [
                {
                    "code": w.code,
                    "severity": w.severity,
                    "message": w.message,
                    "location": w.location,
                }
                for w in self.result.warnings
            ],
            "provenance": {
                "code_version": self.result.provenance.code_version,
                "xs_library": self.result.provenance.xs_library,
            },
        }

    def summary(self) -> dict[str, Any]:
        r = self.result
        out: dict[str, Any] = {
            "feasible": r.feasible,
            "infeasible_reason": r.infeasible_reason,
            "binding": r.binding,
            "choked": r.choked,
            "choke_location": r.choke_location,
            "converged": r.converged,
            "iterations": r.iterations,
            "residual_history": r.residual_history,
            "P": r.P,
            "power_shape": self.scenario.settings.power_shape,
            "mdot": self.scenario.inlet.mdot,
            "T0_in": self.scenario.inlet.T0,
            "p0_in": self.scenario.inlet.p0,
        }
        if r.th is not None:
            ex = r.th.exit
            out.update(
                T0_out=ex.mixed.T0,
                p0_out=ex.p0_mass_averaged,
                dp0_over_p0=ex.dp0_over_p0,
                T0_max_over_mean=ex.T0_max_over_mean,
                tau_thermal=r.th.tau_thermal,
                peaking_radial=r.th.peaking_radial,
                peaking_axial=r.th.peaking_axial,
            )
        if r.coupled is not None:
            out.update(
                theta_deg=r.coupled.theta_deg,
                k=r.coupled.k,
                outcome=r.coupled.outcome,
                picard_iterations=r.coupled.iterations,
            )
        return out

    def margins(self) -> list[dict[str, Any]]:
        out = []
        for m in self.result.margins.values():
            match = _LOCATION.match(m.location)
            out.append(
                {
                    "name": m.name,
                    "value": m.value,
                    "limit": m.limit,
                    "kind": m.kind,
                    "units": m.units,
                    "location": m.location,
                    "channel": match["channel"] if match else None,
                    "z": float(match["z"]) if match else None,
                    "binding": m.binding,
                    "margin": m.margin,
                    "margin_fraction": m.margin_fraction,
                    "satisfied": m.satisfied,
                    "profile": MARGIN_PROFILE.get(m.name),
                }
            )
        return out

    def profiles(self) -> dict[str, Any] | None:
        th = self.result.th
        if th is None:
            return None
        p = th.profiles
        series = {name: getattr(p, name) for name in (*PROFILE_COLUMNS, "K_v", "q_plus")}
        series["stress"] = th.structure.peak_stress_profile
        return {
            "labels": list(p.labels),
            "z": p.z,
            "active": p.active,
            "G": p.G,
            "mdot_channel": p.mdot_channel,
            "n_channels": p.n_channels,
            "series": series,
            "units": {k: PROFILE_UNITS[k] for k in series},
        }

    def rz(self) -> dict[str, Any] | None:
        data = ResultWriter.neutronics_arrays(self.result)
        if not data:
            return None
        return {
            "r_edges": data["neutronics.r_edges"],
            "z_edges": data["neutronics.z_edges"],
            "power_density": data["neutronics.power_density"],
            "T_fuel": data["neutronics.T_fuel"],
            "T_structure": data["neutronics.T_structure"],
            "flux": data["neutronics.flux"],
            "group_edges_eV": data["neutronics.group_edges_eV"],
        }

    def neutronics(self) -> dict[str, Any] | None:
        rep, c = self.result.neutronics, self.result.coupled
        if rep is None or c is None:
            return None
        out = {k: v for k, v in vars(rep).items() if k != "burnup"}
        out.update(k=c.k, outcome=c.outcome, dk_dtheta=c.dk_dtheta)
        b = rep.burnup
        out["burnup"] = (
            None
            if b is None
            else {
                "times_s": b.times_s.tolist(),
                "delta_rho_pcm": b.delta_rho_pcm.tolist(),
                "allowance_pcm": b.allowance_pcm,
                "breakdown_pcm": dict(b.breakdown_pcm),
                "u235_consumed_kg": b.u235_consumed_kg,
                "inventory_kg": dict(b.inventory_kg),
                "power_W": b.power_W,
                "duration_s": b.duration_s,
            }
        )
        return out


class WorthCurveView:
    """k(θ) hot and cold, with the reactivity limits for the view's markers."""

    def __init__(self, curve: WorthCurve, result: CoreResult) -> None:
        self.curve = curve
        self.result = result

    def to_dict(self) -> dict[str, Any]:
        rep = self.result.neutronics
        return {
            "theta_deg": self.curve.theta_deg,
            "k_hot": self.curve.k_hot,
            "k_cold": self.curve.k_cold,
            "theta_critical_deg": self.curve.theta_critical_deg,
            "shutdown_margin_pcm": rep.shutdown_margin_pcm if rep is not None else None,
            "excess_reactivity_pcm": rep.excess_reactivity_pcm if rep is not None else None,
        }


class SweepView:
    """Grids of a two-variable sweep, (y, x) indexed."""

    def __init__(self, sweep: SweepResult) -> None:
        self.sweep = sweep

    def to_dict(self) -> dict[str, Any]:
        s = self.sweep
        return {
            "x": {"path": s.x.path, "values": s.x.values},
            "y": {"path": s.y.path, "values": s.y.values},
            "feasible": s.feasible,
            "binding": s.binding.tolist(),
            "outputs": s.outputs,
            "evaluations": s.evaluations,
            "errors": [[iy, ix, msg] for (iy, ix), msg in s.errors.items()],
        }
