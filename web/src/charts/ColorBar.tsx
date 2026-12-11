import { scaleLinear } from "d3-scale";
import { useId } from "react";
import { fmt } from "../lib/format";

/** Vertical colour legend for a sequential map, drawn inside a parent <svg>. */
export function ColorBar({ x, y, height, domain, interpolate, label, format = (v) => fmt(v) }: {
  x: number;
  y: number;
  height: number;
  domain: [number, number];
  interpolate: (t: number) => string;
  label: string;
  format?: (v: number) => string;
}) {
  const id = useId().replace(/:/g, "");
  const s = scaleLinear().domain(domain).range([height, 0]);
  const stops = Array.from({ length: 11 }, (_, i) => i / 10);
  return (
    <g transform={`translate(${x},${y})`}>
      <defs>
        <linearGradient id={`cb${id}`} x1="0" y1="1" x2="0" y2="0">
          {stops.map((t) => <stop key={t} offset={t} stopColor={interpolate(t)} />)}
        </linearGradient>
      </defs>
      <rect width={12} height={height} rx={2} fill={`url(#cb${id})`} />
      {s.ticks(5).map((t) => (
        <g key={t} transform={`translate(12,${s(t)})`}>
          <line x2={4} style={{ stroke: "var(--axis)" }} />
          <text x={7} dy="0.32em">{format(t)}</text>
        </g>
      ))}
      <text className="axis-title" transform={`translate(-6,${height / 2}) rotate(-90)`} textAnchor="middle">
        {label}
      </text>
    </g>
  );
}
