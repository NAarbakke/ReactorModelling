"""Text and CSV output of the flooding analysis."""

from __future__ import annotations

from reactorcore.modes.flood import FloodReport

__all__ = ["FloodText"]


class FloodText:
    """Renders a :class:`FloodReport` as a summary and as rows of k against each control."""

    def __init__(self, report: FloodReport) -> None:
        self.report = report

    def render(self) -> str:
        r = self.report
        around = "submerged in water" if r.flooding.submerged else "dry outside"
        lines = [
            f"Flooding: channels {100 * r.flooding.water_fraction:.0f} % full, reactor {around}",
            f"Required shutdown margin: {r.required_margin_pcm:.0f} pcm",
            "",
            f"{'controls':<22}{'k dry':>9}{'k wet':>9}{'water':>12}{'margin':>12}  verdict",
        ]
        for s in r.states:
            lines.append(
                f"{s.name:<22}{s.k_dry:9.4f}{s.k_flooded:9.4f}{s.water_worth_pcm:+8.0f} pcm"
                f"{s.shutdown_margin_pcm:+8.0f} pcm  {s.verdict}"
            )
        lines.append("")
        for label, angle in (
            ("dry", r.theta_critical_dry_deg),
            ("flooded", r.theta_critical_flooded_deg),
        ):
            if r.theta_deg.size:
                text = f"{angle:.1f} deg" if angle is not None else "none in 0-180 deg"
                lines.append(f"critical drum angle, {label}, rods out: {text}")
        lines += [f"note: {w.message}" for w in r.warnings]
        return "\n".join(lines) + "\n"

    def rows(self) -> list[list[object]]:
        r = self.report
        out: list[list[object]] = [["curve", "x", "k"]]
        curves = {
            "drum angle [deg], dry": (r.theta_deg, r.k_drums_dry),
            "drum angle [deg], flooded": (r.theta_deg, r.k_drums_flooded),
            "drum angle [deg], flooded, rods in": (r.theta_deg, r.k_drums_flooded_rods_in),
            "rod depth [m], flooded, drums in": (r.rod_depth, r.k_rods_drums_in),
            "rod depth [m], flooded, drums out": (r.rod_depth, r.k_rods_drums_out),
            **{f"water fraction, {n}": (r.water_fraction, k) for n, k in r.k_water.items()},
        }
        for name, (x, k) in curves.items():
            out += [[name, f"{a:.6g}", f"{b:.6f}"] for a, b in zip(x, k, strict=False)]
        return out
