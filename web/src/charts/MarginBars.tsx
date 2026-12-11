// One bar per limit: the fraction of the limit still available (negative = violated).
// Status colour always comes with an icon and a word; the binding limit is outlined and labelled.
import { scaleLinear } from "d3-scale";
import { useState } from "react";
import { fmt } from "../lib/format";
import { useWidth } from "../lib/useSize";
import type { Margin } from "../types";

export const MARGIN_LABELS: Record<string, string> = {
  T_fuel_max: "Peak fuel temperature",
  T_coating_max: "Peak coating temperature",
  T_reflector_max: "Reflector temperature",
  T_drum_max: "Drum temperature",
  stress_fraction: "Thermal stress / strength",
  mach_max: "Peak Mach number",
  dp0_over_p0: "Pressure loss Δp₀/p₀",
  excess_reactivity: "Hot excess reactivity",
  shutdown_margin: "Cold shutdown margin",
};

export type Status = "good" | "warning" | "critical";
export const WARN_BELOW = 0.1; // less than 10 % of the limit left

export function marginStatus(m: Margin): Status {
  const f = m.margin_fraction;
  if (f === null || !m.satisfied) return "critical";
  return f < WARN_BELOW ? "warning" : "good";
}
export const STATUS_TEXT: Record<Status, string> = { good: "OK", warning: "Tight", critical: "Violated" };
const STATUS_ICON: Record<Status, string> = { good: "✓", warning: "!", critical: "✕" };

/** Value and limit in display units. */
export function marginValueText(m: Margin): string {
  const v = m.value, l = m.limit;
  if (m.units === "dk/k") return `${fmt(v === null ? null : v * 1e5)} / ${fmt(l === null ? null : l * 1e5)} pcm`;
  if (m.name === "dp0_over_p0") return `${fmt(v === null ? null : v * 100, 3)} / ${fmt(l === null ? null : l * 100, 3)} %`;
  const unit = m.units === "-" ? "" : ` ${m.units}`;
  return `${fmt(v, 3)} / ${fmt(l, 3)}${unit}`;
}

const ROW = 30;
const LABEL_W = 178;
const VALUE_W = 150;

export function MarginBars({ margins }: { margins: Margin[] }) {
  const [wrap, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<string | null>(null);
  const rows = [...margins].sort((a, b) => (a.margin_fraction ?? -9) - (b.margin_fraction ?? -9));
  const plotW = Math.max(width - LABEL_W - VALUE_W - 70, 80);
  const x = scaleLinear().domain([-0.5, 1]).range([0, plotW]).clamp(true);
  const height = rows.length * ROW + 28;
  const color: Record<Status, string> = { good: "var(--good)", warning: "var(--warning)", critical: "var(--critical)" };

  return (
    <div className="chart" ref={wrap}>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Margin to each limit">
        <g transform={`translate(${LABEL_W},6)`}>
          {(plotW > 320 ? [-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1] : [-0.5, 0, 0.5, 1]).map((t) => (
            <g key={t} transform={`translate(${x(t)},0)`} className="tick">
              <line y2={rows.length * ROW} style={t === 0 ? { stroke: "var(--axis)", strokeWidth: 1.5 } : undefined} />
              <text y={rows.length * ROW + 14} textAnchor="middle">{`${Math.round(t * 100)} %`}</text>
            </g>
          ))}
          {rows.map((m, i) => {
            const st = marginStatus(m);
            const f = m.margin_fraction ?? -0.5;
            const x0 = x(Math.min(0, f)), x1 = x(Math.max(0, f));
            const yy = i * ROW + 7;
            return (
              <g key={m.name} onMouseEnter={() => setHover(m.name)} onMouseLeave={() => setHover(null)}>
                <rect x={-LABEL_W} y={i * ROW} width={width} height={ROW} fill={hover === m.name ? "var(--surface-2)" : "transparent"} />
                <text x={-10} y={yy + 9} textAnchor="end" style={{ fill: "var(--text-primary)", fontWeight: m.binding ? 650 : 400 }}>
                  {MARGIN_LABELS[m.name] ?? m.name}
                </text>
                <rect x={x0} y={yy} width={Math.max(x1 - x0, 2)} height={14} rx={3} fill={color[st]}
                  stroke={m.binding ? "var(--text-primary)" : "none"} strokeWidth={m.binding ? 1.5 : 0} />
                <text x={plotW + 12} y={yy + 10} style={{ fill: "var(--text-primary)", fontWeight: 600 }}>
                  {STATUS_ICON[st]} {STATUS_TEXT[st]}{m.binding ? " · binding" : ""}
                </text>
                <text x={plotW + 12 + 108} y={yy + 10} className="num">{marginValueText(m)}</text>
              </g>
            );
          })}
        </g>
      </svg>
      <div className="muted" style={{ fontSize: 11.5 }}>
        Bar: fraction of the limit still available (left of 0 = violated). Tight = under {WARN_BELOW * 100} % left.
      </div>
      {hover && (() => {
        const m = rows.find((r) => r.name === hover)!;
        return (
          <div className="tooltip" style={{ left: LABEL_W, top: rows.indexOf(m) * ROW + 36 }}>
            <strong>{MARGIN_LABELS[m.name] ?? m.name}</strong>
            <div>value / limit: <span className="num">{marginValueText(m)}</span></div>
            <div>margin: <span className="num">{fmt(m.margin_fraction === null ? null : m.margin_fraction * 100, 3)} %</span></div>
            {m.location && <div className="muted">at {m.location}</div>}
          </div>
        );
      })()}
    </div>
  );
}
