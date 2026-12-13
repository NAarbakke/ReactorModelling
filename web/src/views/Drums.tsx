import { useEffect, useState } from "react";
import { api } from "../api";
import { LineChart } from "../charts/LineChart";
import { ModelLimits } from "../components/ModelLimits";
import { MissionBurnup } from "./MissionBurnup";
import { Panel } from "../components/Panel";
import { usePalette } from "../lib/colors";
import { fmt, fmtPcm } from "../lib/format";
import { useModel } from "../state";
import type { WorthCurve } from "../types";

export function Drums() {
  const { result, resultScenario, stale } = useModel();
  const pal = usePalette();
  const [curve, setCurve] = useState<WorthCurve | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [table, setTable] = useState(false);

  const coupled = result?.summary.power_shape === "coupled" && result.geometry.drums !== null;
  useEffect(() => {
    if (!coupled || !resultScenario) return;
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    api.worthCurve(resultScenario, 19, ctrl.signal)
      .then((c) => { setCurve(c); setLoading(false); })
      .catch((e: Error) => { if (!ctrl.signal.aborted) { setError(e.message); setLoading(false); } });
    return () => ctrl.abort();
  }, [coupled, resultScenario]);

  if (!result) return <div className="empty">Run the model first.</div>;
  if (!coupled) return <div className="empty">The worth curve needs drums and the coupled power shape.</div>;
  if (error) return <div className="banner error">{error}</div>;
  if (!curve) return <div className="empty"><span className="spinner" /> Computing k(θ) at 19 angles, hot and cold…</div>;

  const pts = (k: (number | null)[]) => curve.theta_deg.map((t, i) => [t, k[i]] as [number, number | null]);
  const theta = curve.theta_critical_deg;
  const kCold0 = curve.k_cold[0];
  const kHot180 = curve.k_hot[curve.k_hot.length - 1];
  return (
    <div className={stale || loading ? "stale" : ""}>
      <Panel title="Drum worth curve" sub="k against drum angle (0° = absorber facing the core)" exportName="drum-worth"
        tools={<button className="btn small" onClick={() => setTable((t) => !t)}>{table ? "Chart" : "Table"}</button>}>
        {table ? (
          <table className="data">
            <thead><tr><th>θ [°]</th><th>k hot</th><th>k cold</th><th>ρ hot [pcm]</th></tr></thead>
            <tbody>
              {curve.theta_deg.map((t, i) => (
                <tr key={t}>
                  <td>{fmt(t)}</td><td>{curve.k_hot[i]?.toFixed(5)}</td><td>{curve.k_cold[i]?.toFixed(5)}</td>
                  <td>{fmtPcm(curve.k_hot[i] === null ? null : ((curve.k_hot[i]! - 1) / curve.k_hot[i]!) * 1e5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <>
            <div className="legend" style={{ marginBottom: 6 }}>
              <span className="item"><span className="line" style={{ background: pal.series1 }} />hot (operating temperatures)</span>
              <span className="item"><span className="line" style={{ background: pal.series2 }} />cold (inlet temperature)</span>
            </div>
            <LineChart height={340}
              series={[
                { id: "hot", label: "k hot", color: pal.series1, points: pts(curve.k_hot), emphasis: true },
                { id: "cold", label: "k cold", color: pal.series2, points: pts(curve.k_cold), emphasis: true },
              ]}
              xLabel="Drum angle θ [°]" yLabel="Multiplication factor k" xDomain={[0, 180]}
              formatY={(v) => v.toFixed(3)}
              refLines={[
                { y: 1, label: "k = 1", color: pal.textSecondary },
                ...(theta !== null ? [{ x: theta, label: `θ critical ${fmt(theta, 4)}°`, color: pal.textSecondary }] : []),
              ]}
              markers={[
                ...(theta !== null ? [{ x: theta, y: 1, label: "critical", color: pal.series1 }] : []),
                ...(kCold0 !== null ? [{ x: 0, y: kCold0, label: `shutdown margin ${fmtPcm(curve.shutdown_margin_pcm)}`, color: pal.series2, below: true }] : []),
                ...(kHot180 !== null ? [{ x: 180, y: kHot180, label: `excess ${fmtPcm(curve.excess_reactivity_pcm)}`, color: pal.series1 }] : []),
              ]}
            />
          </>
        )}
      </Panel>
      <p className="muted">
        Diffusion model. The shape of the curve follows OpenMC through the drum weight curve (docs/phases/phase3_notes.md);
        its end points, and so the total worth, are the diffusion model's own.
      </p>
      {result.neutronics?.burnup && <MissionBurnup burnup={result.neutronics.burnup} />}
      <ModelLimits warnings={result?.warnings} />
    </div>
  );
}
