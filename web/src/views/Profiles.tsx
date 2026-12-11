import { useMemo, useState } from "react";
import { LineChart, type Marker, type RefLine, type Series } from "../charts/LineChart";
import { Panel } from "../components/Panel";
import { ringRamp, usePalette } from "../lib/colors";
import { fmt, QUANTITIES } from "../lib/format";
import { useModel } from "../state";
import type { Result } from "../types";

const DEFAULT = ["T", "T_wall", "T_fuel_max", "M", "p0"];
const MORE = ["T0", "T_coating_max", "T_fuel_avg", "q_lin", "q_wall", "h_conv", "Re", "V", "stress", "K_v", "q_plus"];

function unfuelledBands(r: Result) {
  const p = r.profiles!;
  const z = p.z;
  const first = p.active.indexOf(true);
  const last = p.active.lastIndexOf(true);
  const bands = [];
  if (first > 0) bands.push({ x0: z[0] * 100, x1: z[first] * 100, label: "inlet reflector" });
  if (last >= 0 && last < z.length - 1) bands.push({ x0: z[last] * 100, x1: z[z.length - 1] * 100, label: "outlet reflector" });
  return bands;
}

export function Profiles() {
  const { result, stale } = useModel();
  const pal = usePalette();
  const [extra, setExtra] = useState<string[]>([]);
  const [hideRings, setHideRings] = useState(false);

  const colors = useMemo(() => {
    const n = (result?.profiles?.labels.length ?? 1) - 1;
    return ringRamp(n, pal.ringLight, pal.ringDark);
  }, [result, pal.ringLight, pal.ringDark]);

  if (!result?.profiles) return <div className="empty">Run the model to see the axial profiles.</div>;
  const p = result.profiles;
  const n = p.labels.length - 1;
  const bands = unfuelledBands(result);

  const chart = (name: string) => {
    const qty = QUANTITIES[name];
    const rows = p.series[name];
    if (!rows || !qty) return null;
    const series: Series[] = rows.map((row, i) => {
      const hot = i === n;
      return {
        id: p.labels[i],
        label: hot ? "hot channel" : p.labels[i],
        color: hot ? pal.hot : colors[i],
        emphasis: hot,
        width: hot ? 2.5 : 1.5,
        points: row.map((v, j) => [p.z[j] * 100, v === null ? null : qty.toDisplay(v)] as [number, number | null]),
      };
    }).filter((s) => !(hideRings && s.id !== "hot"));
    const margins = result.margins.filter((m) => m.profile === name);
    const refLines: RefLine[] = margins.flatMap((m) =>
      m.limit === null ? [] : [{ y: qty.toDisplay(m.limit), label: `limit ${fmt(qty.toDisplay(m.limit))} ${qty.unit}`, color: pal.critical }],
    );
    const markers: Marker[] = margins.flatMap((m) =>
      m.z !== null && m.value !== null
        ? [{ x: m.z * 100, y: qty.toDisplay(m.value), label: m.binding ? "binding" : "peak", color: m.binding ? pal.critical : pal.text }]
        : [],
    );
    return (
      <Panel key={name} title={qty.label} sub={qty.unit} exportName={`profile-${name}`}>
        <LineChart series={series} xLabel="Axial position z [cm]" yLabel={`${qty.label} [${qty.unit}]`}
          refLines={refLines} markers={markers} bands={bands} />
      </Panel>
    );
  };

  return (
    <div className={stale ? "stale" : ""}>
      <div className="panel" style={{ marginBottom: 16, display: "flex", gap: 16, alignItems: "center", flexWrap: "wrap" }}>
        <div className="legend">
          {colors.map((c, i) => (
            <span key={i} className="item"><span className="line" style={{ background: c }} />{p.labels[i]}</span>
          ))}
          <span className="item"><span className="line" style={{ background: pal.hot, height: 3 }} />hot channel</span>
          <span className="item"><span className="line" style={{ background: pal.critical, height: 2, backgroundImage: "none" }} />limit (dashed)</span>
        </div>
        <label className="check" style={{ marginLeft: "auto" }}>
          <input type="checkbox" checked={hideRings} onChange={(e) => setHideRings(e.target.checked)} /> hot channel only
        </label>
        <select aria-label="Add a profile" value="" onChange={(e) => e.target.value && setExtra((x) => [...x, e.target.value])}>
          <option value="">+ add profile…</option>
          {MORE.filter((m) => !extra.includes(m) && p.series[m]).map((m) => <option key={m} value={m}>{QUANTITIES[m].label}</option>)}
        </select>
        {n > 7 && <span className="muted">More than 7 rings: hover a line to identify it.</span>}
      </div>
      <div className="grid-2">{[...DEFAULT, ...extra].map(chart)}</div>
    </div>
  );
}
