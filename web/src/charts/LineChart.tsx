// A line chart with a crosshair tooltip, limit lines and point markers.
// Lines 2 px (1.5 px for de-emphasised series), recessive grid, one y-axis only.
import { scaleLinear } from "d3-scale";
import { line } from "d3-shape";
import { forwardRef, useMemo, useState, type ReactNode } from "react";
import { fmt } from "../lib/format";
import { useWidth } from "../lib/useSize";

export interface Series {
  id: string;
  label: string;
  color: string;
  points: [number, number | null][];
  width?: number;
  dash?: string;
  emphasis?: boolean;
}

export interface RefLine {
  y?: number;
  x?: number;
  label: string;
  color: string;
}

export interface Marker {
  x: number;
  y: number;
  label: string;
  color: string;
  below?: boolean; // put the label under the point (when the line runs up-right from it)
}

interface Props {
  series: Series[];
  xLabel: string;
  yLabel: string;
  height?: number;
  refLines?: RefLine[];
  markers?: Marker[];
  xDomain?: [number, number];
  yDomain?: [number, number];
  formatY?: (v: number) => string;
  formatX?: (v: number) => string;
  bands?: { x0: number; x1: number; label: string }[];
  children?: ReactNode;
}

const M = { top: 10, right: 16, bottom: 38, left: 56 };

function extent(values: number[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!Number.isFinite(lo)) return [0, 1];
  if (lo === hi) return [lo - 1, hi + 1];
  return [lo, hi];
}

export const LineChart = forwardRef<SVGSVGElement, Props>(function LineChart(
  { series, xLabel, yLabel, height = 220, refLines = [], markers = [], xDomain, yDomain,
    formatY, formatX, bands = [] },
  ref,
) {
  const [wrap, width] = useWidth<HTMLDivElement>();
  const [hoverX, setHoverX] = useState<number | null>(null);
  const innerW = Math.max(width - M.left - M.right, 50);
  const innerH = height - M.top - M.bottom;

  const { x, y } = useMemo(() => {
    const xs = series.flatMap((s) => s.points.map((p) => p[0]));
    const ys = series.flatMap((s) => s.points.flatMap((p) => (p[1] === null ? [] : [p[1]])));
    const yRef = refLines.flatMap((r) => (r.y === undefined ? [] : [r.y]));
    const yd = yDomain ?? extent([...ys, ...yRef, ...markers.map((m) => m.y)]);
    return {
      x: scaleLinear().domain(xDomain ?? extent(xs)).range([0, innerW]),
      y: scaleLinear().domain(yd).range([innerH, 0]).nice(),
    };
  }, [series, refLines, markers, xDomain, yDomain, innerW, innerH]);

  const fx = formatX ?? x.tickFormat(8);
  const fy = formatY ?? y.tickFormat(6);
  const path = line<[number, number | null]>()
    .defined((p) => p[1] !== null && Number.isFinite(p[1]))
    .x((p) => x(p[0]))
    .y((p) => y(p[1] as number));

  const hover = hoverX === null ? null : (() => {
    const rows = series.map((s) => {
      let best: [number, number | null] | null = null;
      for (const p of s.points) {
        if (p[1] === null) continue;
        if (best === null || Math.abs(p[0] - hoverX) < Math.abs(best[0] - hoverX)) best = p;
      }
      return { s, p: best };
    });
    const xNear = rows.find((r) => r.p)?.p?.[0] ?? hoverX;
    return { xNear, rows: rows.filter((r) => r.p).sort((a, b) => (b.p![1] as number) - (a.p![1] as number)) };
  })();

  return (
    <div className="chart" ref={wrap}>
      <svg ref={ref} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${yLabel} against ${xLabel}`}>
        <g transform={`translate(${M.left},${M.top})`}>
          {bands.map((b) => (
            <g key={b.label}>
              <rect x={x(b.x0)} width={Math.max(x(b.x1) - x(b.x0), 0)} y={0} height={innerH}
                style={{ fill: "var(--surface-2)" }} />
              <text x={(x(b.x0) + x(b.x1)) / 2} y={innerH - 6} textAnchor="middle" style={{ fill: "var(--text-tertiary)", fontSize: 10 }}>
                {b.label}
              </text>
            </g>
          ))}
          {y.ticks(5).map((t) => (
            <g key={t} transform={`translate(0,${y(t)})`} className="tick">
              <line x2={innerW} />
              <text x={-8} dy="0.32em" textAnchor="end">{fy(t)}</text>
            </g>
          ))}
          {x.ticks(Math.max(2, Math.floor(innerW / 80))).map((t) => (
            <g key={t} transform={`translate(${x(t)},${innerH})`}>
              <line y2={5} style={{ stroke: "var(--axis)" }} />
              <text y={18} textAnchor="middle">{fx(t)}</text>
            </g>
          ))}
          <line y1={innerH} y2={innerH} x2={innerW} className="domain" />
          <text className="axis-title" x={innerW / 2} y={innerH + 34} textAnchor="middle">{xLabel}</text>
          <text className="axis-title" transform={`translate(${-44},${innerH / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>

          {series.filter((s) => !s.emphasis).map((s) => (
            <path key={s.id} d={path(s.points) ?? ""} fill="none" stroke={s.color}
              strokeWidth={s.width ?? 1.5} strokeDasharray={s.dash} strokeLinejoin="round" strokeLinecap="round" />
          ))}
          {series.filter((s) => s.emphasis).map((s) => (
            <path key={s.id} d={path(s.points) ?? ""} fill="none" stroke={s.color}
              strokeWidth={s.width ?? 2} strokeDasharray={s.dash} strokeLinejoin="round" strokeLinecap="round" />
          ))}

          {refLines.map((r) =>
            r.y !== undefined ? (
              <g key={r.label}>
                <line x2={innerW} y1={y(r.y)} y2={y(r.y)} stroke={r.color} strokeWidth={1.5} strokeDasharray="5 4" />
                <text x={innerW - 4} y={y(r.y) - 5} textAnchor="end" style={{ fill: "var(--text-primary)", fontWeight: 500 }}>
                  {r.label}
                </text>
              </g>
            ) : (
              <g key={r.label}>
                <line y2={innerH} x1={x(r.x!)} x2={x(r.x!)} stroke={r.color} strokeWidth={1.5} strokeDasharray="5 4" />
                <text x={x(r.x!) + 5} y={12} style={{ fill: "var(--text-primary)", fontWeight: 500 }}>{r.label}</text>
              </g>
            ),
          )}
          {markers.map((m) => (
            <g key={m.label} transform={`translate(${x(m.x)},${y(m.y)})`}>
              <circle r={5.5} fill={m.color} stroke="var(--surface-1)" strokeWidth={2} />
              <text x={x(m.x) > innerW * 0.65 ? -9 : 9} y={m.below ? 16 : -8} textAnchor={x(m.x) > innerW * 0.65 ? "end" : "start"}
                style={{ fill: "var(--text-primary)", fontWeight: 600 }}>{m.label}</text>
            </g>
          ))}

          {hover && (
            <line x1={x(hover.xNear)} x2={x(hover.xNear)} y2={innerH} style={{ stroke: "var(--axis)" }} strokeWidth={1} />
          )}
          {hover?.rows.map(({ s, p }) => (
            <circle key={s.id} cx={x(p![0])} cy={y(p![1] as number)} r={3.5} fill={s.color} stroke="var(--surface-1)" strokeWidth={1.5} />
          ))}
          <rect
            width={innerW}
            height={innerH}
            fill="transparent"
            onMouseMove={(e) => {
              const box = (e.currentTarget as SVGRectElement).getBoundingClientRect();
              const px = ((e.clientX - box.left) / box.width) * innerW;
              setHoverX(x.invert(px));
            }}
            onMouseLeave={() => setHoverX(null)}
          />
        </g>
      </svg>
      {hover && hover.rows.length > 0 && (
        <div
          className="tooltip"
          style={{
            left: Math.min(M.left + x(hover.xNear) + 12, width - 180),
            top: M.top + 4,
          }}
        >
          <div className="muted">{xLabel}: {fmt(hover.xNear, 4)}</div>
          {hover.rows.map(({ s, p }) => (
            <div className="row" key={s.id}>
              <span><span className="swatch" style={{ background: s.color }} />{s.label}</span>
              <span className="num">{formatY ? formatY(p![1] as number) : fmt(p![1] as number, 4)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
});
