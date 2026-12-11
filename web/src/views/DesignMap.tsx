// Design-space map: sweep two inputs, colour one output, hatch the infeasible region, mark the
// current design; click a cell to load that design (it comes from the server's cache).
import { scaleLinear } from "d3-scale";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { ColorBar } from "../charts/ColorBar";
import { finiteExtent } from "../charts/fields";
import { isolines } from "../charts/isolines";
import { MARGIN_LABELS } from "../charts/MarginBars";
import { Panel } from "../components/Panel";
import { COLOR_MAPS, type ColorMap } from "../lib/colors";
import { fmt } from "../lib/format";
import { fromDisplay, getPath, setPath, toDisplay } from "../lib/paths";
import { useWidth } from "../lib/useSize";
import { useModel } from "../state";
import type { FieldSpec, JobStatus, Num, SweepResult } from "../types";

interface Output { label: string; unit: string; toDisplay: (v: number) => number }
const OUTPUTS: Record<string, Output> = {
  T_fuel_max: { label: "Peak fuel temperature", unit: "K", toDisplay: (v) => v },
  dp0_over_p0: { label: "Pressure loss Δp₀/p₀", unit: "%", toDisplay: (v) => v * 100 },
  excess_reactivity_pcm: { label: "Hot excess reactivity", unit: "pcm", toDisplay: (v) => v },
  binding_margin: { label: "Smallest margin", unit: "%", toDisplay: (v) => v * 100 },
  T0_out: { label: "Mixed exit temperature", unit: "K", toDisplay: (v) => v },
  theta_critical_deg: { label: "Critical drum angle", unit: "°", toDisplay: (v) => v },
};
const SECONDS_PER_POINT = { coupled: 3.5, prescribed: 0.3 };

interface AxisDraft { path: string; lo: number; hi: number; n: number }

function linspace(lo: number, hi: number, n: number): number[] {
  if (n <= 1) return [lo];
  return Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1));
}

function AxisControls({ label, axis, fields, onChange }: {
  label: string;
  axis: AxisDraft;
  fields: FieldSpec[];
  onChange: (a: AxisDraft) => void;
}) {
  const spec = fields.find((f) => f.path === axis.path);
  return (
    <div className="field">
      <div className="label"><span>{label}</span><span className="unit">{spec?.unit}</span></div>
      <select value={axis.path} onChange={(e) => onChange({ ...axis, path: e.target.value })}>
        {fields.map((f) => <option key={f.path} value={f.path}>{f.label}</option>)}
      </select>
      <div className="control">
        <input type="number" aria-label={`${label} from`} value={axis.lo} onChange={(e) => onChange({ ...axis, lo: Number(e.target.value) })} />
        <span className="muted">to</span>
        <input type="number" aria-label={`${label} to`} value={axis.hi} onChange={(e) => onChange({ ...axis, hi: Number(e.target.value) })} />
        <span className="muted">in</span>
        <input type="number" aria-label={`${label} points`} min={2} max={25} value={axis.n} onChange={(e) => onChange({ ...axis, n: Math.max(2, Math.min(25, Math.round(Number(e.target.value)))) })} />
        <span className="muted">points</span>
      </div>
    </div>
  );
}

function MapChart({ sweep, output, cmap, xSpec, ySpec, current, onPick }: {
  sweep: SweepResult;
  output: string;
  cmap: ColorMap;
  xSpec: FieldSpec;
  ySpec: FieldSpec;
  current: [number, number] | null;
  onPick: (ix: number, iy: number) => void;
}) {
  const [wrap, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<{ ix: number; iy: number; px: number; py: number } | null>(null);
  const out = OUTPUTS[output];
  const grid: Num[][] = sweep.outputs[output] ?? [];
  const xs = sweep.x.values.map((v) => toDisplay(v, xSpec.scale));
  const ys = sweep.y.values.map((v) => toDisplay(v, ySpec.scale));
  const nx = xs.length, ny = ys.length;
  const M = { top: 12, right: 96, bottom: 42, left: 64 };
  const height = Math.min(520, Math.max(320, width * 0.6));
  const iw = width - M.left - M.right, ih = height - M.top - M.bottom;
  const dx = nx > 1 ? (xs[nx - 1] - xs[0]) / (nx - 1) : 1;
  const dy = ny > 1 ? (ys[ny - 1] - ys[0]) / (ny - 1) : 1;
  const x = scaleLinear().domain([xs[0] - dx / 2, xs[nx - 1] + dx / 2]).range([0, iw]);
  const y = scaleLinear().domain([ys[0] - dy / 2, ys[ny - 1] + dy / 2]).range([ih, 0]);
  const shown = grid.map((row) => row.map((v) => (v === null ? null : out.toDisplay(v))));
  const ext = finiteExtent(shown);
  const interp = COLOR_MAPS[cmap];
  const c = scaleLinear().domain(ext ?? [0, 1]).range([0, 1]).clamp(true);

  // contour lines between grid points (linear interpolation; cells with a missing point skipped)
  const lines = useMemo(() => {
    if (!ext || nx < 2 || ny < 2) return [];
    const px = ([i, j]: [number, number]) => `${x(xs[0] + i * dx)},${y(ys[0] + j * dy)}`;
    return scaleLinear().domain(ext).ticks(7).map((level) => ({
      value: level,
      d: isolines(shown, level).map(([a, b]) => `M${px(a)}L${px(b)}`).join(""),
    }));
  }, [shown, ext, nx, ny, xs, ys, dx, dy, x, y]);

  const invalid = new Map(sweep.errors.map(([iy, ix, m]) => [`${iy},${ix}`, m]));
  return (
    <div className="chart" ref={wrap}>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${out.label} over ${xSpec.label} and ${ySpec.label}`}>
        <defs>
          <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="6" style={{ stroke: "var(--surface-1)" }} strokeWidth={1.6} strokeOpacity={0.75} />
          </pattern>
        </defs>
        <g transform={`translate(${M.left},${M.top})`}>
          {shown.map((row, iy) => row.map((v, ix) => (
            <rect key={`${iy}-${ix}`} x={x(xs[ix] - dx / 2)} y={y(ys[iy] + dy / 2)} width={x(xs[0] + dx) - x(xs[0]) + 0.5}
              height={y(ys[0]) - y(ys[0] + dy) + 0.5} fill={v === null || !ext ? "var(--surface-2)" : interp(c(v))} />
          )))}
          {lines.map((l) => (
            <path key={l.value} d={l.d} fill="none" style={{ stroke: "var(--text-primary)" }} strokeOpacity={0.55} strokeWidth={1} pointerEvents="none" />
          ))}
          {sweep.feasible.map((row, iy) => row.map((ok, ix) => ok ? null : (
            <rect key={`h${iy}-${ix}`} x={x(xs[ix] - dx / 2)} y={y(ys[iy] + dy / 2)} width={x(xs[0] + dx) - x(xs[0]) + 0.5}
              height={y(ys[0]) - y(ys[0] + dy) + 0.5} fill="url(#hatch)" pointerEvents="none" />
          )))}
          {x.ticks(6).map((t) => (
            <g key={t} transform={`translate(${x(t)},${ih})`}>
              <line y2={5} style={{ stroke: "var(--axis)" }} /><text y={18} textAnchor="middle">{fmt(t)}</text>
            </g>
          ))}
          {y.ticks(6).map((t) => (
            <g key={t} transform={`translate(0,${y(t)})`}>
              <line x2={-5} style={{ stroke: "var(--axis)" }} /><text x={-8} dy="0.32em" textAnchor="end">{fmt(t)}</text>
            </g>
          ))}
          <text className="axis-title" x={iw / 2} y={ih + 36} textAnchor="middle">{xSpec.label} [{xSpec.unit}]</text>
          <text className="axis-title" transform={`translate(${-50},${ih / 2}) rotate(-90)`} textAnchor="middle">{ySpec.label} [{ySpec.unit}]</text>
          {current && (
            <g transform={`translate(${x(current[0])},${y(current[1])})`} pointerEvents="none">
              <circle r={7} fill="none" style={{ stroke: "var(--surface-1)" }} strokeWidth={4} />
              <circle r={7} fill="none" style={{ stroke: "var(--text-primary)" }} strokeWidth={2} />
              <text x={11} y={-9} style={{ fill: "var(--text-primary)", fontWeight: 600, paintOrder: "stroke", stroke: "var(--surface-1)", strokeWidth: 3 }}>current</text>
            </g>
          )}
          {hover && (
            <rect x={x(xs[hover.ix] - dx / 2)} y={y(ys[hover.iy] + dy / 2)} width={x(xs[0] + dx) - x(xs[0])}
              height={y(ys[0]) - y(ys[0] + dy)} fill="none" style={{ stroke: "var(--text-primary)" }} strokeWidth={2} pointerEvents="none" />
          )}
          <rect width={iw} height={ih} fill="transparent" style={{ cursor: "pointer" }}
            onMouseMove={(e) => {
              const b = (e.currentTarget as SVGRectElement).getBoundingClientRect();
              const vx = x.invert(((e.clientX - b.left) / b.width) * iw);
              const vy = y.invert(((e.clientY - b.top) / b.height) * ih);
              const ix = Math.max(0, Math.min(nx - 1, Math.round((vx - xs[0]) / dx)));
              const iy = Math.max(0, Math.min(ny - 1, Math.round((vy - ys[0]) / dy)));
              setHover({ ix, iy, px: e.nativeEvent.offsetX, py: e.nativeEvent.offsetY });
            }}
            onMouseLeave={() => setHover(null)}
            onClick={() => hover && onPick(hover.ix, hover.iy)} />
        </g>
        {ext && (
          <ColorBar x={width - M.right + 34} y={M.top} height={ih} domain={ext} interpolate={interp}
            label={`${out.label} [${out.unit}]`} />
        )}
      </svg>
      <div className="legend" style={{ marginTop: 4 }}>
        <span className="item">
          <svg width="16" height="12" style={{ flex: "none" }}><rect width="16" height="12" style={{ fill: "var(--text-tertiary)" }} /><rect width="16" height="12" fill="url(#hatch)" /></svg>
          hatched: infeasible (a limit violated, or invalid inputs)
        </span>
        <span className="item">thin lines: contours at the colour-bar ticks</span>
        <span className="item">○ current design · click a cell to load it</span>
      </div>
      {hover && (() => {
        const v = shown[hover.iy]?.[hover.ix] ?? null;
        const bind = sweep.binding[hover.iy]?.[hover.ix];
        const err = invalid.get(`${hover.iy},${hover.ix}`);
        return (
          <div className="tooltip" style={{ left: Math.min(hover.px + 14, width - 260), top: hover.py + 10 }}>
            <div>{xSpec.label}: <span className="num">{fmt(xs[hover.ix], 4)} {xSpec.unit}</span></div>
            <div>{ySpec.label}: <span className="num">{fmt(ys[hover.iy], 4)} {ySpec.unit}</span></div>
            <div><strong>{out.label}: <span className="num">{fmt(v, 4)} {out.unit}</span></strong></div>
            <div className={sweep.feasible[hover.iy][hover.ix] ? "status good" : "status critical"}>
              {sweep.feasible[hover.iy][hover.ix] ? "✓ feasible" : "✕ infeasible"}
              {bind ? ` · binding: ${MARGIN_LABELS[bind] ?? bind}` : ""}
            </div>
            {err && <div className="muted" style={{ whiteSpace: "normal", maxWidth: 260 }}>{err}</div>}
          </div>
        );
      })()}
    </div>
  );
}

export function DesignMap() {
  const { schema, scenario, setScenario, run } = useModel();
  const numeric = useMemo(
    () => schema?.groups.filter((g) => g.section !== "settings").flatMap((g) => g.fields.filter((f) => (f.kind === "number" || f.kind === "integer") && !f.nullable)) ?? [],
    [schema],
  );
  const spec = (path: string) => numeric.find((f) => f.path === path);
  const around = (path: string): AxisDraft => {
    const f = spec(path);
    const v = scenario ? Number(getPath(scenario, path)) : 1;
    const d = f && Number.isFinite(v) ? toDisplay(v, f.scale) : 1;
    return { path, lo: Number((d * 0.8).toPrecision(3)), hi: Number((d * 1.2).toPrecision(3)), n: 7 };
  };
  const [xa, setXa] = useState<AxisDraft | null>(null);
  const [ya, setYa] = useState<AxisDraft | null>(null);
  useEffect(() => {
    if (scenario && numeric.length && !xa) {
      const shapeD = getPath(scenario, "design.shape.D") !== undefined ? "design.shape.D" : "design.L_active";
      setXa(around(shapeD));
      setYa(around("design.channels.d_channel"));
    }
  }); // runs until the axes are initialised from the first scenario

  const [output, setOutput] = useState("T_fuel_max");
  const [cmap, setCmap] = useState<ColorMap>("viridis");
  const [job, setJob] = useState<JobStatus | null>(null);
  const [sweep, setSweep] = useState<SweepResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const poll = useRef<number | null>(null);
  const pendingRun = useRef(false);

  useEffect(() => () => { if (poll.current) window.clearInterval(poll.current); }, []);
  useEffect(() => {
    if (pendingRun.current) { pendingRun.current = false; run(); }
  }, [scenario, run]);

  if (!scenario || !xa || !ya) return <div className="empty">Loading…</div>;
  const xSpec = spec(xa.path), ySpec = spec(ya.path);
  if (!xSpec || !ySpec) return null;
  const mode = (getPath(scenario, "settings.power_shape") as "coupled" | "prescribed") ?? "coupled";
  const estimate = xa.n * ya.n * SECONDS_PER_POINT[mode];
  const toSI = (f: FieldSpec, a: AxisDraft) =>
    linspace(a.lo, a.hi, a.n).map((v) => {
      const si = fromDisplay(v, f.scale);
      return f.kind === "integer" ? Math.round(si) : si;
    });

  const start = async () => {
    setError(null);
    setSweep(null);
    try {
      const { id } = await api.startSweep(scenario, { path: xa.path, values: toSI(xSpec, xa) }, { path: ya.path, values: toSI(ySpec, ya) });
      poll.current = window.setInterval(async () => {
        const st = await api.job(id);
        setJob(st);
        if (st.state === "done") {
          window.clearInterval(poll.current!);
          setSweep(await api.sweepResult(id));
        } else if (st.state === "failed" || st.state === "cancelled") {
          window.clearInterval(poll.current!);
          if (st.error) setError(st.error);
        }
      }, 400);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const running = job !== null && (job.state === "queued" || job.state === "running");
  const sx = sweep ? spec(sweep.x.path) : undefined;
  const sy = sweep ? spec(sweep.y.path) : undefined;
  const current: [number, number] | null = sweep && sx && sy
    ? [toDisplay(Number(getPath(scenario, sweep.x.path)), sx.scale), toDisplay(Number(getPath(scenario, sweep.y.path)), sy.scale)]
    : null;

  return (
    <div className="grid-2" style={{ gridTemplateColumns: "minmax(300px, 360px) 1fr" }}>
      <Panel title="Sweep" sub={`${xa.n * ya.n} points · about ${Math.ceil(estimate / 60)} min (${mode})`}>
        <div style={{ display: "grid", gap: 12 }}>
          <AxisControls label="x axis" axis={xa} fields={numeric} onChange={(a) => setXa(a.path !== xa.path ? around(a.path) : a)} />
          <AxisControls label="y axis" axis={ya} fields={numeric} onChange={(a) => setYa(a.path !== ya.path ? around(a.path) : a)} />
          <div style={{ display: "flex", gap: 8 }}>
            <button className="btn primary" disabled={running || xa.path === ya.path} onClick={start}>Run sweep</button>
            {running && <button className="btn" onClick={() => job && api.cancelJob(job.id)}>Cancel</button>}
          </div>
          {running && job && (
            <div>
              <div className="progress"><div style={{ width: `${(100 * job.progress[0]) / Math.max(job.progress[1], 1)}%` }} /></div>
              <div className="muted num">{job.progress[0]} / {job.progress[1] || xa.n * ya.n} points</div>
            </div>
          )}
          {error && <div className="banner error">{error}</div>}
          <p className="muted" style={{ margin: 0 }}>
            The sweep uses the current inputs for everything else. Points already solved come from the cache.
          </p>
        </div>
      </Panel>
      <Panel title="Design-space map" sub={sweep ? `${sweep.evaluations} solved, rest cached` : undefined} exportName="design-map"
        tools={
          <>
            <select aria-label="Output" value={output} onChange={(e) => setOutput(e.target.value)}>
              {Object.entries(OUTPUTS).map(([k, o]) => <option key={k} value={k}>{o.label}</option>)}
            </select>
            <select aria-label="Colour map" value={cmap} onChange={(e) => setCmap(e.target.value as ColorMap)}>
              <option value="viridis">viridis</option>
              <option value="cividis">cividis</option>
            </select>
          </>
        }>
        {sweep && sx && sy ? (
          <MapChart sweep={sweep} output={output} cmap={cmap} xSpec={sx} ySpec={sy} current={current}
            onPick={(ix, iy) => {
              const s = setPath(setPath(scenario, sweep.x.path, sweep.x.values[ix]), sweep.y.path, sweep.y.values[iy]);
              pendingRun.current = true;
              setScenario(s);
            }} />
        ) : (
          <div className="empty">{running ? <><span className="spinner" /> Sweeping…</> : "Choose two inputs and run the sweep."}</div>
        )}
      </Panel>
    </div>
  );
}
