import { Panel } from "../components/Panel";
import { fmt, fmtPcm } from "../lib/format";
import { useModel } from "../state";

const SEVERITY_ICON: Record<string, string> = { info: "i", warning: "!", severe: "✕" };

export function Details() {
  const { result, stale } = useModel();
  if (!result) return <div className="empty">Run the model first.</div>;
  const s = result.summary, n = result.neutronics;
  const rows: [string, string][] = [
    ["Thermal power", `${fmt(s.P / 1e6, 4)} MW`],
    ["Mass flow", `${fmt(s.mdot, 4)} kg/s`],
    ["Inlet T₀ / p₀", `${fmt(s.T0_in)} K / ${fmt(s.p0_in / 1e6, 3)} MPa`],
    ["Mixed exit T₀ / p₀", `${fmt(s.T0_out)} K / ${fmt(s.p0_out == null ? null : s.p0_out / 1e6, 4)} MPa`],
    ["Exit T₀ max / mean", fmt(s.T0_max_over_mean, 4)],
    ["Thermal time constant", `${fmt(s.tau_thermal)} s`],
    ["Converged", `${s.converged ? "yes" : "NO"} (${s.iterations} iterations)`],
  ];
  if (n) rows.push(
    ["k hot (critical state)", n.k_hot?.toFixed(5) ?? "–"],
    ["k hot, drums out", n.k_hot_drums_out?.toFixed(5) ?? "–"],
    ["Temperature defect", fmtPcm(n.temperature_defect_pcm)],
    ["α_T / α_fuel", `${fmt(n.alpha_T_pcm_per_K, 3)} / ${fmt(n.alpha_fuel_pcm_per_K, 3)} pcm/K`],
    ["Peaking radial / axial / total", `${fmt(n.peaking_radial, 3)} / ${fmt(n.peaking_axial, 3)} / ${fmt(n.peaking_total, 3)}`],
    ["Fuel / fissile mass", `${fmt(n.fuel_mass_kg)} / ${fmt(n.fissile_mass_kg)} kg`],
    ["Leakage fraction", `${fmt(n.leakage_fraction == null ? null : n.leakage_fraction * 100, 3)} %`],
    ["Picard iterations", String(s.picard_iterations ?? "–")],
  );
  return (
    <div className={`grid-2${stale ? " stale" : ""}`}>
      <Panel title="Numbers">
        <table className="data"><tbody>
          {rows.map(([k, v]) => <tr key={k}><td>{k}</td><td>{v}</td></tr>)}
        </tbody></table>
        <p className="muted">code {result.provenance.code_version} · cross sections {result.provenance.xs_library}</p>
      </Panel>
      <Panel title="Warnings" sub={`${result.warnings.length}`}>
        {result.warnings.length === 0 ? <div className="muted">None.</div> : (
          <table className="data"><tbody>
            {result.warnings.map((w, i) => (
              <tr key={i}>
                <td style={{ textAlign: "left", whiteSpace: "normal" }}>
                  <span className={`status ${w.severity === "severe" ? "critical" : "warning"}`}>{SEVERITY_ICON[w.severity] ?? "!"} {w.code}</span>
                  <div>{w.message}</div>
                  {w.location && <div className="muted">{w.location}</div>}
                </td>
              </tr>
            ))}
          </tbody></table>
        )}
      </Panel>
    </div>
  );
}
