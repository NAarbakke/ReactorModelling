// Core cutaway: a radial section at height z_cut (left) and the axial R-Z section (right), with
// the drums at their current angle. Materials are neutral greys; the chosen field carries colour.
import { scaleLinear } from "d3-scale";
import { useMemo, useState } from "react";
import { COLOR_MAPS, type ColorMap } from "../lib/colors";
import { fmt, QUANTITIES } from "../lib/format";
import { useWidth } from "../lib/useSize";
import type { Geometry, Result } from "../types";
import { ColorBar } from "./ColorBar";
import { type CellField, finiteExtent, rowAt } from "./fields";

const MATERIAL_FILL: Record<string, string> = {
  fuel: "var(--mat-fuel)",
  structure: "var(--mat-structure)",
  radial_reflector: "var(--mat-reflector)",
  axial_reflector: "var(--mat-reflector)",
  absorber: "var(--mat-absorber)",
};

function materialFill(g: Geometry, material: string | null): string {
  if (!material) return "transparent";
  if (g.drums && material === g.drums.absorber_material) return MATERIAL_FILL.absorber;
  for (const [role, id] of Object.entries(g.materials)) if (id === material) return MATERIAL_FILL[role];
  return "var(--mat-structure)";
}

/** Annular sector path (angles in radians, counter-clockwise, y up → SVG y down handled by caller). */
function sector(cx: number, cy: number, r0: number, r1: number, a0: number, a1: number): string {
  const p = (r: number, a: number) => `${cx + r * Math.cos(a)},${cy - r * Math.sin(a)}`;
  const large = a1 - a0 > Math.PI ? 1 : 0;
  return `M${p(r1, a0)} A${r1},${r1} 0 ${large} 0 ${p(r1, a1)} L${p(r0, a1)} A${r0},${r0} 0 ${large} 1 ${p(r0, a0)} Z`;
}

function annulus(cx: number, cy: number, r0: number, r1: number): string {
  const ring = (r: number, sweep: number) =>
    `M${cx + r},${cy} A${r},${r} 0 1 ${sweep} ${cx - r},${cy} A${r},${r} 0 1 ${sweep} ${cx + r},${cy} Z`;
  return r0 > 0 ? `${ring(r1, 0)} ${ring(r0, 1)}` : ring(r1, 0);
}

export function Cutaway({ geometry, field, cmap, result, zCut, onZCut }: {
  geometry: Geometry;
  field: CellField | null;
  cmap: ColorMap;
  result: Result | null;
  zCut: number;
  onZCut: (z: number) => void;
}) {
  const [wrap, width] = useWidth<HTMLDivElement>();
  const [tip, setTip] = useState<{ x: number; y: number; text: string[] } | null>(null);
  const g = geometry;
  const R = g.R_outer;
  const H = g.z_top - g.z_bottom;
  const height = Math.min(420, Math.max(260, width * 0.42));
  const pad = 24;
  const legendW = field ? 84 : 0;
  const avail = width - legendW - 3 * pad;
  // radial view: square 2R; axial view: 2R × H — share one length scale
  const k = Math.min((height - 2 * pad - 16) / Math.max(2 * R, H), avail / (2 * R + 2 * R));
  const radialC = { x: pad + R * k, y: pad + 16 + R * k };
  const axialX0 = pad * 2 + 2 * R * k + R * k; // centre line of the axial view
  const axialY = (z: number) => pad + 16 + (g.z_top - z) * k;

  const interp = COLOR_MAPS[cmap];
  const extent = field ? finiteExtent(field.values) : null;
  const color = useMemo(() => {
    if (!extent) return () => "transparent";
    const s = scaleLinear().domain(extent).range([0, 1]).clamp(true);
    return (v: number | null) => (v === null ? "transparent" : interp(s(v)));
  }, [extent, interp]);
  const quantity = field ? QUANTITIES[field.quantity === "T_fuel_avg" ? "T_fuel_avg" : field.quantity] : null;
  const disp = (v: number) => (quantity ? quantity.toDisplay(v) : v);

  // --- radial section ----------------------------------------------------------------------
  const iz = field ? rowAt(field.zEdges, zCut) : 0;
  const shape = g.shape;
  const clipId = "core-clip";
  const corePath =
    shape.kind === "round"
      ? annulus(radialC.x, radialC.y, 0, (shape.D / 2) * k)
      : (() => {
          const [W, Hh] = shape.kind === "square" ? [shape.side, shape.side] : [shape.W, shape.H];
          return `M${radialC.x - (W / 2) * k},${radialC.y - (Hh / 2) * k} h${W * k} v${Hh * k} h${-W * k} Z`;
        })();

  const drums = g.drums
    ? Array.from({ length: g.drums.n }, (_, i) => {
        const phi = (2 * Math.PI * i) / g.drums!.n;
        const cx = radialC.x + g.drums!.center_radius * k * Math.cos(phi);
        const cy = radialC.y - g.drums!.center_radius * k * Math.sin(phi);
        const facing = phi + Math.PI + (g.drums!.theta_deg * Math.PI) / 180;
        const half = ((g.drums!.absorber_arc_deg / 2) * Math.PI) / 180;
        return { cx, cy, a0: facing - half, a1: facing + half };
      })
    : [];

  const tipFor = (r: number, z: number, v: number | null): string[] => [
    `r = ${fmt(r * 100)} cm, z = ${fmt(z * 100)} cm`,
    v === null || !quantity ? "no value" : `${quantity.label}: ${fmt(disp(v))} ${quantity.unit}`,
  ];

  return (
    <div className="chart" ref={wrap}>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Core cutaway: radial and axial sections">
        <text x={radialC.x} y={14} textAnchor="middle" style={{ fill: "var(--text-primary)", fontWeight: 600 }}>
          Radial section at z = {fmt(zCut * 100)} cm
        </text>
        <defs>
          <clipPath id={clipId}><path d={corePath} /></clipPath>
        </defs>
        <path d={annulus(radialC.x, radialC.y, 0, R * k)} style={{ fill: "var(--mat-reflector)", stroke: "var(--axis)" }} strokeWidth={1} />
        <path d={corePath} style={{ fill: "var(--mat-structure)", stroke: "var(--axis)" }} strokeWidth={1} />
        <g clipPath={`url(#${clipId})`}>
          {field &&
            field.rEdges.slice(0, -1).map((r0, ir) => {
              const r1 = field.rEdges[ir + 1];
              if (r0 >= g.R_channelled) return null;
              const v = field.values[iz]?.[ir] ?? null;
              return (
                <path key={ir} d={annulus(radialC.x, radialC.y, r0 * k, Math.min(r1, g.R_channelled) * k)}
                  fill={color(v)} fillRule="evenodd"
                  onMouseMove={(e) => setTip({ x: e.nativeEvent.offsetX, y: e.nativeEvent.offsetY, text: tipFor((r0 + r1) / 2, zCut, v) })}
                  onMouseLeave={() => setTip(null)} />
              );
            })}
          {!field && <path d={annulus(radialC.x, radialC.y, 0, g.R_channelled * k)} style={{ fill: "var(--mat-fuel)" }} />}
          {g.shaft && (
            <circle cx={radialC.x} cy={radialC.y} r={g.shaft.radius * k} pointerEvents="none"
              style={{ fill: "var(--mat-structure)", stroke: "var(--axis)" }} strokeWidth={1} />
          )}
        </g>
        {g.th_ring_edges.slice(1, -1).map((r) => (
          <path key={r} d={annulus(radialC.x, radialC.y, 0, r * k)} fill="none" style={{ stroke: "var(--surface-1)" }}
            strokeOpacity={0.6} strokeWidth={1} strokeDasharray="3 3" pointerEvents="none" />
        ))}
        {drums.map((d, i) => (
          <g key={i}>
            <circle cx={d.cx} cy={d.cy} r={g.drums!.radius * k} style={{ fill: "var(--mat-drum)", stroke: "var(--axis)" }} strokeWidth={1} />
            <path d={sector(d.cx, d.cy, (g.drums!.radius - g.drums!.absorber_thickness) * k, g.drums!.radius * k, d.a0, d.a1)}
              style={{ fill: "var(--mat-absorber)" }} />
          </g>
        ))}
        {g.rods && Array.from({ length: g.rods.count }, (_, i) => {
          const phi = (2 * Math.PI * i) / g.rods!.count;
          return <circle key={i} cx={radialC.x + g.rods!.ring_radius * k * Math.cos(phi)} cy={radialC.y - g.rods!.ring_radius * k * Math.sin(phi)}
            r={Math.max(g.rods!.radius * k, 1.5)} style={{ fill: "var(--mat-absorber)" }} />;
        })}

        {/* --- axial section --- */}
        <text x={axialX0} y={14} textAnchor="middle" style={{ fill: "var(--text-primary)", fontWeight: 600 }}>
          Axial section (air flows up)
        </text>
        {g.zones.flatMap((zn) =>
          [1, -1].map((side) => {
            const xa = axialX0 + side * zn.r[0] * k, xb = axialX0 + side * zn.r[1] * k;
            return (
              <rect key={`${zn.name}${side}`} x={Math.min(xa, xb)} width={Math.abs(xb - xa)} y={axialY(zn.z[1])}
                height={(zn.z[1] - zn.z[0]) * k} fill={materialFill(g, zn.material)} />
            );
          }),
        )}
        {field &&
          field.values.map((row, jz) =>
            row.map((v, ir) => {
              if (v === null) return null;
              const r0 = field.rEdges[ir], r1 = field.rEdges[ir + 1];
              const z0 = field.zEdges[jz], z1 = field.zEdges[jz + 1];
              const h = (z1 - z0) * k;
              return [1, -1].map((side) => {
                const xa = axialX0 + side * r0 * k, xb = axialX0 + side * r1 * k;
                return (
                  <rect key={`${jz}-${ir}-${side}`} x={Math.min(xa, xb)} width={Math.abs(xb - xa) + 0.4} y={axialY(z1)} height={h + 0.4}
                    fill={color(v)}
                    onMouseMove={(e) => setTip({ x: e.nativeEvent.offsetX, y: e.nativeEvent.offsetY, text: tipFor((r0 + r1) / 2, (z0 + z1) / 2, v) })}
                    onMouseLeave={() => setTip(null)}
                    onClick={() => onZCut((z0 + z1) / 2)} />
                );
              });
            }),
          )}
        {g.shaft && (
          <rect x={axialX0 - g.shaft.radius * k} y={axialY(g.z_top)} width={2 * g.shaft.radius * k} height={H * k}
            pointerEvents="none" style={{ fill: "var(--mat-structure)", stroke: "var(--axis)" }} strokeWidth={1} />
        )}
        <rect x={axialX0 - R * k} y={axialY(g.z_top)} width={2 * R * k} height={H * k} fill="none" style={{ stroke: "var(--axis)" }} />
        <line x1={axialX0} x2={axialX0} y1={axialY(g.z_top) - 4} y2={axialY(g.z_bottom) + 4} style={{ stroke: "var(--text-tertiary)" }} strokeDasharray="6 3 1 3" />
        {/* plane of the radial section */}
        <line x1={axialX0 - R * k - 6} x2={axialX0 + R * k + 6} y1={axialY(zCut)} y2={axialY(zCut)} style={{ stroke: "var(--text-primary)" }} strokeWidth={1.5} strokeDasharray="4 3" />
        <text x={axialX0 + R * k + 8} y={axialY(zCut)} dy="0.32em">cut</text>
        {[0, g.L_active].map((z) => (
          <text key={z} x={axialX0 - R * k - 6} y={axialY(z)} dy="0.32em" textAnchor="end">{fmt(z * 100)} cm</text>
        ))}
        {/* binding location */}
        {result?.margins.filter((m) => m.binding && m.z !== null && m.channel).map((m) => {
          const ring = m.channel === "hot" ? 0 : Number(m.channel!.replace("ring ", "")) - 1;
          const r = (g.th_ring_edges[ring] + g.th_ring_edges[ring + 1]) / 2;
          return (
            <g key={m.name} transform={`translate(${axialX0 + r * k},${axialY(m.z!)})`}>
              <circle r={6} fill="none" style={{ stroke: "var(--critical)" }} strokeWidth={2} />
              <text x={9} dy="0.32em" style={{ fill: "var(--text-primary)", fontWeight: 600 }}>binding: {m.name}</text>
            </g>
          );
        })}

        {field && extent && quantity && (
          <ColorBar x={width - legendW + 22} y={pad + 20} height={height - 2 * pad - 40}
            domain={[disp(extent[0]), disp(extent[1])]} interpolate={interp} label={`${quantity.label} [${quantity.unit}]`} />
        )}
      </svg>
      {tip && (
        <div className="tooltip" style={{ left: tip.x + 14, top: tip.y + 10 }}>
          {tip.text.map((t) => <div key={t}>{t}</div>)}
        </div>
      )}
    </div>
  );
}
