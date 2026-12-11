import { scaleLinear, scaleLog } from "d3-scale";
import { useState } from "react";
import { ColorBar } from "../charts/ColorBar";
import { Panel } from "../components/Panel";
import { COLOR_MAPS, type ColorMap } from "../lib/colors";
import { fmt } from "../lib/format";
import { useWidth } from "../lib/useSize";
import { useModel } from "../state";
import type { Geometry, Num } from "../types";

function energy(eV: number): string {
  if (eV >= 1e6) return `${fmt(eV / 1e6, 3)} MeV`;
  if (eV >= 1e3) return `${fmt(eV / 1e3, 3)} keV`;
  return `${fmt(eV, 3)} eV`;
}

function GroupMap({ rEdges, zEdges, values, geometry, cmap, log }: {
  rEdges: number[];
  zEdges: number[];
  values: Num[][];
  geometry: Geometry;
  cmap: ColorMap;
  log: boolean;
}) {
  const [wrap, width] = useWidth<HTMLDivElement>(280);
  const [tip, setTip] = useState<{ x: number; y: number; t: string } | null>(null);
  const R = rEdges[rEdges.length - 1];
  const z0 = zEdges[0], z1 = zEdges[zEdges.length - 1];
  const left = 40, bottom = 30, barW = 62;
  const plotW = width - left - barW - 8;
  const k = plotW / R;
  const height = (z1 - z0) * k + bottom + 8;
  const max = Math.max(...values.flat().map((v) => v ?? 0));
  const s = log
    ? scaleLog().domain([1e-3, 1]).range([0, 1]).clamp(true)
    : scaleLinear().domain([0, 1]).range([0, 1]);
  const interp = COLOR_MAPS[cmap];
  const Y = (z: number) => 4 + (z1 - z) * k;
  return (
    <div className="chart" ref={wrap}>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Neutron flux map">
        <g transform={`translate(${left},0)`}>
          {values.map((row, iz) =>
            row.map((v, ir) => {
              const rel = v === null || max <= 0 ? 0 : v / max;
              return (
                <rect key={`${iz}-${ir}`} x={rEdges[ir] * k} width={(rEdges[ir + 1] - rEdges[ir]) * k + 0.4}
                  y={Y(zEdges[iz + 1])} height={(zEdges[iz + 1] - zEdges[iz]) * k + 0.4} fill={interp(s(Math.max(rel, 1e-3)))}
                  onMouseMove={(e) => setTip({ x: e.nativeEvent.offsetX, y: e.nativeEvent.offsetY,
                    t: `r ${fmt(((rEdges[ir] + rEdges[ir + 1]) / 2) * 100)} cm, z ${fmt(((zEdges[iz] + zEdges[iz + 1]) / 2) * 100)} cm: ${fmt(rel, 3)} of peak` })}
                  onMouseLeave={() => setTip(null)} />
              );
            }),
          )}
          {geometry.zones.map((zn) => (
            <rect key={zn.name} x={zn.r[0] * k} width={(zn.r[1] - zn.r[0]) * k} y={Y(zn.z[1])} height={(zn.z[1] - zn.z[0]) * k}
              fill="none" stroke="white" strokeOpacity={0.35} strokeWidth={0.75} pointerEvents="none" />
          ))}
          {[0, R / 2, R].map((r) => (
            <text key={r} x={r * k} y={height - bottom + 14} textAnchor="middle">{fmt(r * 100)}</text>
          ))}
          <text className="axis-title" x={plotW / 2} y={height - 2} textAnchor="middle">r [cm]</text>
          {[z0, 0, geometry.L_active, z1].map((z) => (
            <text key={z} x={-6} y={Y(z)} dy="0.32em" textAnchor="end">{fmt(z * 100)}</text>
          ))}
          <ColorBar x={plotW + 26} y={4} height={(z1 - z0) * k} domain={log ? [0.001, 1] : [0, 1]} interpolate={(t) => interp(t)}
            label="φ / φ_max" format={(v) => (log ? v.toExponential(0) : fmt(v, 2))} />
        </g>
      </svg>
      {tip && <div className="tooltip" style={{ left: tip.x + 12, top: tip.y + 8 }}>{tip.t}</div>}
    </div>
  );
}

export function Flux() {
  const { result, stale } = useModel();
  const [cmap, setCmap] = useState<ColorMap>("viridis");
  const [log, setLog] = useState(false);
  if (!result?.rz) {
    return <div className="empty">The flux needs the coupled power shape (Solver → Power shape → coupled).</div>;
  }
  const { rz, geometry } = result;
  const E = rz.group_edges_eV;
  const leak = result.neutronics?.leakage_per_group;
  return (
    <div className={stale ? "stale" : ""}>
      <div className="panel" style={{ marginBottom: 16, display: "flex", gap: 16, alignItems: "center" }}>
        <span className="muted">Each group normalised to its own peak. Outlines: material zones. z = 0 at the inlet end of the fuel.</span>
        <label className="check" style={{ marginLeft: "auto" }}>
          <input type="checkbox" checked={log} onChange={(e) => setLog(e.target.checked)} /> log scale
        </label>
        <select aria-label="Colour map" value={cmap} onChange={(e) => setCmap(e.target.value as ColorMap)}>
          <option value="viridis">viridis</option>
          <option value="cividis">cividis</option>
        </select>
      </div>
      <div className="grid-3">
        {rz.flux.map((g, i) => (
          <Panel key={i} title={`Group ${i + 1}`} sub={`${energy(E[i + 1])} – ${energy(E[i])}${leak ? ` · leakage ${fmt(((leak[i] ?? 0) / (result.neutronics!.production_rate ?? 1)) * 100, 2)} %` : ""}`}
            exportName={`flux-group-${i + 1}`}>
            <GroupMap rEdges={rz.r_edges} zEdges={rz.z_edges} values={g} geometry={geometry} cmap={cmap} log={log} />
          </Panel>
        ))}
      </div>
    </div>
  );
}
