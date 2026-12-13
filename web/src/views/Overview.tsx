import { useEffect, useMemo, useState } from "react";
import { Cutaway } from "../charts/Cutaway";
import { buildField, FIELD_LABELS, type FieldKind } from "../charts/fields";
import { MarginBars, MARGIN_LABELS } from "../charts/MarginBars";
import { ModelLimits, modelLimits } from "../components/ModelLimits";
import { Panel } from "../components/Panel";
import type { ColorMap } from "../lib/colors";
import { fmt, fmtPcm } from "../lib/format";
import { useModel } from "../state";

function Tile({ k, v, u, title, flag }: { k: string; v: string; u?: string; title?: string; flag?: string }) {
  return (
    <div className="tile" title={title}>
      <div className="k">{k}{flag && <span className="flag" title={flag}>⚠ {flag}</span>}</div>
      <div className="v">{v}{u && <span className="u">{u}</span>}</div>
    </div>
  );
}

export function Overview() {
  const { result, geometry, stale } = useModel();
  const [kind, setKind] = useState<FieldKind>("power_density");
  const [cmap, setCmap] = useState<ColorMap>("viridis");
  const geo = geometry ?? result?.geometry ?? null;
  const [zCut, setZCut] = useState<number>(geo ? geo.L_active / 2 : 0.25);
  useEffect(() => {
    if (geo && (zCut < geo.z_bottom || zCut > geo.z_top)) setZCut(geo.L_active / 2);
  }, [geo, zCut]);
  // a stale result drawn on new geometry would mislead: show the field only for its own inputs
  const field = useMemo(() => (result && !stale ? buildField(result, kind) : null), [result, kind, stale]);

  const s = result?.summary;
  const n = result?.neutronics;
  const fuel = result?.margins.find((m) => m.name === "T_fuel_max");
  const limited = modelLimits(result?.warnings).length > 0;
  return (
    <>
      {s && (
        <div className={`tiles${stale ? " stale" : ""}`}>
          <div className="tile">
            <div className="k">Verdict</div>
            <div className="v">
              <span className={`status ${s.feasible ? "good" : "critical"}`}>
                {s.feasible ? "✓ Feasible" : "✕ Infeasible"}
              </span>
            </div>
            <div className="muted" style={{ fontSize: 11.5 }}>
              {s.binding ? `binding: ${MARGIN_LABELS[s.binding] ?? s.binding}` : s.infeasible_reason}
            </div>
          </div>
          <Tile k="Peak fuel temperature" v={fmt(fuel?.value)} u="K" flag={limited ? "non-conservative" : undefined} />
          <Tile k="Mixed exit temperature" v={fmt(s.T0_out)} u="K" />
          <Tile k="Pressure loss Δp₀/p₀" v={fmt(s.dp0_over_p0 == null ? null : s.dp0_over_p0 * 100, 3)} u="%" />
          {n ? (
            <>
              <Tile k="Critical drum angle (hot)" v={fmt(s.theta_deg, 4)} u="°" />
              <Tile k="Hot excess reactivity" v={fmtPcm(n.excess_reactivity_pcm)} flag={limited ? "pessimistic" : undefined} />
              <Tile k="Cold shutdown margin" v={fmtPcm(n.shutdown_margin_pcm)} flag={limited ? "optimistic" : undefined} />
              <Tile k="Temperature coefficient" v={fmt(n.alpha_T_pcm_per_K, 3)} u="pcm/K" />
              {n.burnup && (
                <Tile k={`Burnup allowance (${fmt(n.burnup.duration_s / 3600, 3)} h)`}
                  v={fmt(n.burnup.allowance_pcm, 3)} u="pcm"
                  title="Largest reactivity loss over the mission; it raises the excess-reactivity limit" />
              )}
            </>
          ) : (
            <Tile k="Power shape" v="prescribed" title="No neutronics: reactivity limits are not checked" />
          )}
        </div>
      )}
      <div style={{ display: "grid", gap: 16 }}>
        {!stale && <ModelLimits warnings={result?.warnings} />}
        <Panel
          title="Core cutaway"
          sub={field ? `${FIELD_LABELS[kind]} · ${field.source === "mesh" ? "neutronics mesh" : "thermal rings"}` : "geometry"}
          exportName={`cutaway-${kind}`}
          tools={
            <>
              <select aria-label="Field" value={kind} onChange={(e) => setKind(e.target.value as FieldKind)}>
                {Object.entries(FIELD_LABELS).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
              </select>
              <select aria-label="Colour map" value={cmap} onChange={(e) => setCmap(e.target.value as ColorMap)}>
                <option value="viridis">viridis</option>
                <option value="cividis">cividis</option>
              </select>
            </>
          }
        >
          {geo ? (
            <>
              <Cutaway geometry={geo} field={field} cmap={cmap} result={stale ? null : result} zCut={zCut} onZCut={setZCut} />
              <div className="field" style={{ marginTop: 6 }}>
                <div className="label"><span>Radial section height (click the axial section to move it)</span><span className="unit">cm</span></div>
                <div className="control">
                  <input type="range" aria-label="Section height" min={geo.z_bottom * 100} max={geo.z_top * 100} step={0.5}
                    value={zCut * 100} onChange={(e) => setZCut(Number(e.target.value) / 100)} />
                  <span className="num" style={{ minWidth: 48, textAlign: "right" }}>{fmt(zCut * 100)}</span>
                </div>
              </div>
            </>
          ) : <div className="empty">Waiting for valid inputs…</div>}
        </Panel>
        <Panel title="Margins" sub="one bar per limit" exportName="margins" className={stale ? "stale" : ""}>
          {result ? <MarginBars margins={result.margins} /> : <div className="empty">Run the model to see the margins.</div>}
        </Panel>
      </div>
    </>
  );
}
