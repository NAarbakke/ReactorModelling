import { useEffect, useState } from "react";
import { api } from "../api";
import { LineChart, type Series } from "../charts/LineChart";
import { Panel } from "../components/Panel";
import { usePalette } from "../lib/colors";
import { fmt, fmtPcm } from "../lib/format";
import { useModel } from "../state";
import type { Flood as FloodResult, Num } from "../types";

const VERDICT: Record<string, { mark: string; tone: string; label: string }> = {
  held: { mark: "✓", tone: "good", label: "held subcritical" },
  "thin margin": { mark: "!", tone: "warning", label: "subcritical, margin too small" },
  critical: { mark: "✕", tone: "critical", label: "goes critical" },
};
/** Dashes mark the rods being in; colour marks the drums (or dry against flooded). */
const RODS_IN = "6 4";
const pairs = (x: number[], y: Num[]) => x.map((v, i) => [v, y[i]] as [number, Num]);

function Legend({ series }: { series: Series[] }) {
  return (
    <div className="legend" style={{ marginBottom: 6 }}>
      {series.map((s) => (
        <span className="item" key={s.id}><span className="line" style={{
          background: s.dash ? `repeating-linear-gradient(90deg, ${s.color} 0 5px, transparent 5px 8px)` : s.color,
        }} />{s.label}</span>
      ))}
    </div>
  );
}

/** Water in the shut-down core: what it does to k, and whether drums or rods can hold it. */
export function Flood() {
  const { scenario, validation, setValue, schema } = useModel();
  const pal = usePalette();
  const [data, setData] = useState<FloodResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ok = validation?.ok ?? false;

  useEffect(() => {
    if (!scenario || !ok) return;
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      setLoading(true);
      setError(null);
      api.flood(scenario, ctrl.signal)
        .then((r) => { setData(r); setLoading(false); })
        .catch((e: Error) => { if (!ctrl.signal.aborted) { setError(e.message); setLoading(false); } });
    }, 500);
    return () => { clearTimeout(timer); ctrl.abort(); };
  }, [scenario, ok]);

  if (error) return <div className="banner error">{error}</div>;
  if (!data) return <div className="empty"><span className="spinner" /> Solving the dry and flooded core…</div>;

  const hasRods = data.rods.depth.length > 0;
  const hasDrums = data.drums.theta_deg.length > 0;
  const critical = { y: 1, label: "k = 1", color: pal.textSecondary };
  const addRods = () => {
    const group = schema?.groups.find((g) => g.id === "rods");
    if (group?.default) setValue("design.rods", { ...group.default });
  };

  const drums: Series[] = [
    { id: "dry", label: "dry", color: pal.series2, points: pairs(data.drums.theta_deg, data.drums.k_dry), emphasis: true },
    { id: "wet", label: "flooded", color: pal.series1, points: pairs(data.drums.theta_deg, data.drums.k_flooded), emphasis: true },
    ...(hasRods ? [{ id: "rods", label: "flooded, rods fully in", color: pal.series1, dash: RODS_IN, points: pairs(data.drums.theta_deg, data.drums.k_flooded_rods_in), emphasis: true }] : []),
  ];
  const depthCm = data.rods.depth.map((d) => d * 100);
  const rods: Series[] = [
    { id: "out", label: "drums out (180°)", color: pal.series1, points: pairs(depthCm, data.rods.k_drums_out), emphasis: true },
    ...(hasDrums ? [{ id: "in", label: "drums in (0°)", color: pal.series2, points: pairs(depthCm, data.rods.k_drums_in), emphasis: true }] : []),
  ];
  const water: Series[] = Object.entries(data.water.k).map(([name, k]) => ({
    id: name, label: name,
    color: name.startsWith("drums in") || name === "drums and rods in" ? pal.series2 : pal.series1,
    dash: name.endsWith("rods in") ? RODS_IN : undefined,
    points: pairs(data.water.fraction.map((f) => f * 100), k), emphasis: true,
  }));

  return (
    <div className={loading || !ok ? "stale" : ""}>
      <Panel title="Can the flooded core be held subcritical?"
        sub={`${fmt(data.water_fraction * 100)} % of the open volume flooded · ${data.submerged ? "standing in water" : "dry outside"} · cold, no power`}
        tools={hasRods ? undefined : <button className="btn small" onClick={addRods}>Add control rods</button>}>
        <table className="data">
          <thead>
            <tr><th>Controls</th><th>k dry</th><th>k flooded</th><th>Water adds</th><th>Shutdown margin</th><th>Verdict</th></tr>
          </thead>
          <tbody>
            {data.states.map((s) => {
              const v = VERDICT[s.verdict];
              return (
                <tr key={s.name}>
                  <td>{s.name}</td>
                  <td>{s.k_dry.toFixed(4)}</td>
                  <td>{s.k_flooded.toFixed(4)}</td>
                  <td>{fmtPcm(s.water_worth_pcm)}</td>
                  <td>{fmtPcm(s.shutdown_margin_pcm)}</td>
                  <td><span className={`status ${v.tone}`}>{v.mark} {v.label}</span></td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <p className="muted" style={{ marginTop: 6 }}>
          The margin is taken at the worst water level up to the one set; {fmtPcm(data.required_margin_pcm)} is required.
          {!hasRods && " This design has no control rods: add them to see what they can hold."}
        </p>
      </Panel>
      {hasDrums && (
        <Panel title="Turning the drums" sub="k against drum angle (0° = absorber facing the core)" exportName="flood-drums">
          <Legend series={drums} />
          <LineChart height={300} series={drums} xLabel="Drum angle θ [°]" yLabel="Multiplication factor k"
            xDomain={[0, 180]} formatY={(v) => v.toFixed(3)} refLines={[critical]} />
        </Panel>
      )}
      {hasRods && (
        <Panel title="Inserting the rods" sub="flooded core, k against insertion depth" exportName="flood-rods">
          <Legend series={rods} />
          <LineChart height={300} series={rods} xLabel="Rod insertion [cm]" yLabel="Multiplication factor k"
            xDomain={[0, depthCm[depthCm.length - 1]]} formatY={(v) => v.toFixed(3)} refLines={[critical]} />
        </Panel>
      )}
      {data.water.fraction.length > 1 && (
        <Panel title="How much water it takes" sub="k against the share of the open volume that is water" exportName="flood-water">
          <Legend series={water} />
          <LineChart height={300} series={water} xLabel="Water in the open volume [%]" yLabel="Multiplication factor k"
            formatY={(v) => v.toFixed(3)} refLines={[critical]} />
        </Panel>
      )}
      {data.warnings.map((w) => <p className="muted" key={w}>⚠ {w}</p>)}
    </div>
  );
}
