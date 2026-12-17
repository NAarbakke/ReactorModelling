"""Writes a :class:`~reactorcore.results.CoreResult` to disk.

Files (plan §5):

* ``result.npz``: every array, with dotted keys (``profiles.T_fuel_max``, ``exit.T0_rings`` ...);
  with the coupled power shape also the R-Z fields and the neutronics outputs
  (``neutronics.power_density``, ``neutronics.flux``, ``neutronics.T_fuel`` ...);
* ``margins.csv``: one row per limit;
* ``profiles.csv``: long format, one row per channel and axial node;
* ``summary.txt``: a human-readable summary;
* ``scenario.toml``: a copy of the inputs, so the run can be repeated.
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from reactorcore.io.scenario_file import ScenarioFile
from reactorcore.model.scenario import Scenario
from reactorcore.results import CoreResult

if TYPE_CHECKING:
    from reactorcore.depletion.mission import BurnupResult

__all__ = ["ResultWriter"]

#: Profile columns written to profiles.csv, in order.
PROFILE_COLUMNS = (
    "p",
    "p0",
    "T",
    "T0",
    "T_wall",
    "V",
    "M",
    "rho",
    "Re",
    "Nu",
    "h_conv",
    "q_wall",
    "q_lin",
    "T_fuel_max",
    "T_fuel_avg",
    "T_coating_max",
)


class ResultWriter:
    """Writes the result files of one run into a directory."""

    def write(
        self, result: CoreResult, outdir: str | Path, scenario: Scenario | None = None
    ) -> list[Path]:
        """Write every file; return their paths. The directory is created if needed."""
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, data in self.contents(result, scenario).items():
            (out / name).write_bytes(data)
            paths.append(out / name)
        return paths

    def contents(self, result: CoreResult, scenario: Scenario | None = None) -> dict[str, bytes]:
        """Every file of :meth:`write`, rendered in memory (file name → bytes)."""
        files = {
            "result.npz": self.npz_bytes(result),
            "margins.csv": self.margins_csv(result).encode(),
            "summary.txt": SummaryText(result).render().encode(),
        }
        if result.th is not None:
            files["profiles.csv"] = self.profiles_csv(result).encode()
        if scenario is not None:
            files["scenario.toml"] = ScenarioFile.dumps(scenario, "inputs of this run").encode()
        return files

    # --- individual files -----------------------------------------------------------------
    @staticmethod
    def arrays(result: CoreResult) -> dict[str, np.ndarray]:
        """Everything numeric in the result, as named arrays."""
        data: dict[str, np.ndarray] = {
            "P": np.array(result.P),
            "feasible": np.array(result.feasible),
            "choked": np.array(result.choked),
            "converged": np.array(result.converged),
            "residual_history": np.array(result.residual_history, dtype=float),
        }
        th = result.th
        if th is None:
            return data
        prof = th.profiles
        data["profiles.labels"] = np.array(prof.labels)
        for name in (
            "z",
            "active",
            "G",
            "mdot_channel",
            "n_channels",
            "K_v",
            "q_plus",
            *PROFILE_COLUMNS,
        ):
            data[f"profiles.{name}"] = np.asarray(getattr(prof, name))
        ex = th.exit
        for name in (
            "T0_rings",
            "p0_rings",
            "T_rings",
            "p_rings",
            "rho_rings",
            "V_rings",
            "M_rings",
            "mdot_rings",
        ):
            data[f"exit.{name}"] = np.asarray(getattr(ex, name))
        for name in ("T", "p", "V", "M", "rho", "T0", "p0", "mdot"):
            data[f"exit.mixed.{name}"] = np.array(getattr(ex.mixed, name))
        data["exit.p0_mass_averaged"] = np.array(ex.p0_mass_averaged)
        data["exit.dp0_over_p0"] = np.array(ex.dp0_over_p0)
        data["exit.T0_max_over_mean"] = np.array(ex.T0_max_over_mean)
        fs = th.flow_split
        data["flow_split.G_rings"] = fs.G_rings
        data["flow_split.mdot_rings"] = fs.mdot_rings
        data["flow_split.p_plenum"] = np.array(fs.p_plenum)
        data["structure.peak_stress_profile"] = th.structure.peak_stress_profile
        data["structure.stress_fraction"] = np.array(th.structure.stress_fraction)
        data["bypass.T0_out"] = np.array(th.bypass.T0_out)
        data["bypass.T_surface_max"] = np.array(th.bypass.T_surface_max)
        data["tau_thermal"] = np.array(th.tau_thermal)
        data["energy_absorbed"] = np.array(th.energy_absorbed)
        data.update(ResultWriter.neutronics_arrays(result))
        return data

    @staticmethod
    def neutronics_arrays(result: CoreResult) -> dict[str, np.ndarray]:
        """R-Z fields and neutronics outputs of a coupled result (empty otherwise)."""
        c, rep = result.coupled, result.neutronics
        if c is None or rep is None:
            return {}
        mesh = c.neutronics.layout.mesh
        data = {
            "neutronics.r_edges": mesh.r_edges,
            "neutronics.z_edges": mesh.z_edges,
            "neutronics.power_density": c.power_density(),
            "neutronics.flux": c.neutronics.flux,
            "neutronics.T_fuel": c.temperatures.fuel,
            "neutronics.T_structure": c.temperatures.structure,
            "neutronics.k": np.array(c.k),
            "neutronics.outcome": np.array(c.outcome),
            "neutronics.picard_iterations": np.array(c.iterations),
        }
        for name, value in vars(rep).items():
            if name != "burnup":
                data[f"neutronics.{name}"] = np.asarray(value)
        if rep.burnup is not None:
            data.update(ResultWriter.burnup_arrays(rep.burnup))
        return data

    @staticmethod
    def burnup_arrays(b: BurnupResult) -> dict[str, np.ndarray]:
        """Mission burnup as flat ``neutronics.burnup.*`` arrays."""
        out = {
            "neutronics.burnup.times_s": b.times_s,
            "neutronics.burnup.delta_rho_pcm": b.delta_rho_pcm,
            "neutronics.burnup.allowance_pcm": np.array(b.allowance_pcm),
            "neutronics.burnup.u235_consumed_kg": np.array(b.u235_consumed_kg),
            "neutronics.burnup.power_W": np.array(b.power_W),
            "neutronics.burnup.duration_s": np.array(b.duration_s),
        }
        for name, v in b.breakdown_pcm.items():
            out[f"neutronics.burnup.breakdown_pcm.{name}"] = np.array(v)
        for name, v in b.inventory_kg.items():
            out[f"neutronics.burnup.inventory_kg.{name}"] = np.array(v)
        return out

    def npz_bytes(self, result: CoreResult) -> bytes:
        buf = io.BytesIO()
        np.savez(buf, **self.arrays(result))  # type: ignore[arg-type]
        return buf.getvalue()

    def write_npz(self, result: CoreResult, path: Path) -> Path:
        path.write_bytes(self.npz_bytes(result))
        return path

    @staticmethod
    def write_margins(result: CoreResult, path: Path) -> Path:
        path.write_text(ResultWriter.margins_csv(result), newline="", encoding="utf-8")
        return path

    @staticmethod
    def margins_csv(result: CoreResult) -> str:
        fields = [
            "name",
            "value",
            "limit",
            "kind",
            "units",
            "margin",
            "margin_fraction",
            "satisfied",
            "binding",
            "location",
        ]
        with io.StringIO(newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(fields)
            for m in result.margins.values():
                writer.writerow(
                    [
                        m.name,
                        repr(m.value),
                        repr(m.limit),
                        m.kind,
                        m.units,
                        repr(m.margin),
                        repr(m.margin_fraction),
                        m.satisfied,
                        m.binding,
                        m.location,
                    ]
                )
            return fh.getvalue()

    @staticmethod
    def write_profiles(result: CoreResult, path: Path) -> Path:
        path.write_text(ResultWriter.profiles_csv(result), newline="", encoding="utf-8")
        return path

    @staticmethod
    def profiles_csv(result: CoreResult) -> str:
        prof = result.profiles
        with io.StringIO(newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["channel", "z", *PROFILE_COLUMNS])
            columns = [np.asarray(getattr(prof, c)) for c in PROFILE_COLUMNS]
            for row, label in enumerate(prof.labels):
                for col, z in enumerate(prof.z):
                    writer.writerow(
                        [label, repr(float(z)), *(repr(float(c[row, col])) for c in columns)]
                    )
            return fh.getvalue()

    def write_summary(self, result: CoreResult, path: Path) -> Path:
        path.write_text(SummaryText(result).render(), encoding="utf-8")
        return path


class SummaryText:
    """The text of summary.txt."""

    def __init__(self, result: CoreResult) -> None:
        self.r = result

    def render(self) -> str:
        r = self.r
        prov = r.provenance
        name = prov.scenario.get("name", "") if isinstance(prov.scenario, dict) else ""
        lines = [
            f"reactorcore evaluate: scenario '{name}'",
            f"code {prov.code_version}; cross sections: {prov.xs_library}",
            "materials: " + ", ".join(f"{k} v{v}" for k, v in prov.material_versions.items()),
            "",
            ("FEASIBLE" if r.feasible else f"INFEASIBLE: {r.infeasible_reason}"),
            f"binding: {r.binding}",
            f"P = {r.P / 1e6:.4f} MW",
        ]
        if r.th is not None:
            lines += self._solution_lines()
        if r.neutronics is not None:
            lines += self._neutronics_lines()
        lines += ["", "Margins", self._margin_table()]
        if r.warnings:
            lines += ["", "Warnings"]
            lines += [
                f"  [{w.severity.value}] {w.code.value}: {w.message} ({w.location})"
                for w in r.warnings
            ]
        return "\n".join(lines) + "\n"

    def _solution_lines(self) -> list[str]:
        th = self.r.th
        assert th is not None
        ex, fs, prof, st, bp = th.exit, th.flow_split, th.profiles, th.structure, th.bypass
        T_fuel = np.nanmax(prof.T_fuel_max, axis=1)
        closure = abs(th.energy_absorbed - th.P) / max(th.P, 1.0)
        return [
            f"P_fuel = {th.P_fuel / 1e6:.4f} MW; energy closure {closure:.1e}",
            f"inlet: p0 = {th.inlet_p0 / 1e5:.4f} bar, T0 = {th.inlet_T0:.2f} K",
            f"exit (mixed out): T0 = {ex.mixed.T0:.2f} K, p0 = {ex.mixed.p0 / 1e5:.4f} bar, "
            f"M = {ex.mixed.M:.4f}, dp0/p0 = {ex.dp0_over_p0:.4%}, "
            f"T0 max/mean = {ex.T0_max_over_mean:.4f}",
            f"flow split: converged = {fs.converged} in {fs.iterations} iterations",
            "ring G [kg/m2/s]: " + " ".join(f"{g:.1f}" for g in fs.G_rings),
            "ring exit T0 [K]: " + " ".join(f"{t:.1f}" for t in ex.T0_rings),
            "peak fuel T [K]:  "
            + " ".join(f"{t:.1f}" for t in T_fuel[:-1])
            + f" | hot {T_fuel[-1]:.1f}",
            f"peak Mach {np.nanmax(prof.M):.4f}; peak stress {st.peak_stress / 1e6:.2f} MPa "
            f"({st.stress_fraction:.3f} of fracture strength, {st.location})",
            f"bypass: T0_out = {bp.T0_out:.1f} K, "
            f"reflector/drum surface ~ {bp.T_surface_max:.1f} K",
            f"thermal time constant {th.tau_thermal:.3f} s; "
            f"peaking radial {th.peaking_radial:.3f}, axial {th.peaking_axial:.3f}",
            f"choked: {th.choked} {th.choke_location}",
        ]

    def _neutronics_lines(self) -> list[str]:
        c, rep = self.r.coupled, self.r.neutronics
        assert c is not None
        assert rep is not None
        leak = " ".join(f"{x:.3g}" for x in rep.leakage_per_group)
        return [
            "",
            "Neutronics (coupled)",
            f"outcome {c.outcome}: drum angle {c.theta_deg:.2f} deg, k = {c.k:.5f} "
            f"({c.iterations} Picard iterations, converged = {c.converged})",
            f"hot excess reactivity {rep.excess_reactivity_pcm:.0f} pcm (drums out, "
            f"k = {rep.k_hot_drums_out:.5f})",
            f"cold shutdown margin {rep.shutdown_margin_pcm:.0f} pcm (drums in, "
            f"k = {rep.k_cold_shutdown:.5f})",
            f"temperature defect {rep.temperature_defect_pcm:.0f} pcm; temperature coefficient "
            f"{rep.alpha_T_pcm_per_K:.3f} pcm/K (fuel {rep.alpha_fuel_pcm_per_K:.3f} pcm/K)",
            f"peaking radial {rep.peaking_radial:.3f}, axial {rep.peaking_axial:.3f}, "
            f"total {rep.peaking_total:.3f}",
            f"fuel mass {rep.fuel_mass_kg:.1f} kg, U-235 {rep.fissile_mass_kg:.1f} kg",
            f"leakage {rep.leakage_fraction:.1%} of production; per group [n/s]: {leak}",
            *self._burnup_lines(),
        ]

    def _burnup_lines(self) -> list[str]:
        rep = self.r.neutronics
        if rep is None or rep.burnup is None:
            return []
        b = rep.burnup
        parts = ", ".join(f"{k} {v:.1f}" for k, v in b.breakdown_pcm.items())
        inv = ", ".join(
            f"{k} {1e3 * v:.3g} g" for k, v in b.inventory_kg.items() if k not in ("U235", "U238")
        )
        return [
            "",
            f"Mission burnup ({b.duration_s / 3600.0:.1f} h at {b.power_W / 1e6:.2f} MW)",
            f"reactivity allowance {b.allowance_pcm:.1f} pcm; at the end [pcm]: {parts}",
            f"U-235 consumed {1e3 * b.u235_consumed_kg:.1f} g; at the end: {inv}",
        ]

    def _margin_table(self) -> str:
        if not self.r.margins:
            return "  (none)"
        rows = [f"  {'limit':<16}{'value':>14}{'limit':>14}{'margin':>12}  units  where"]
        for m in self.r.margins.values():
            flag = " *binding*" if m.binding else ""
            value = "nan" if math.isnan(m.value) else f"{m.value:.6g}"
            numbers = f"{value:>14}{m.limit:>14.6g}{m.margin_fraction:>11.2%}"
            rows.append(f"  {m.name:<16}{numbers}  {m.units:<5}  {m.location}{flag}")
        return "\n".join(rows)
