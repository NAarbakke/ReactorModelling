// Fields to colour the cutaway: on the neutronics R-Z mesh when the result is coupled, otherwise on
// thermal rings × axial nodes from the channel profiles. Both become one cell grid.
import type { Geometry, Num, Result } from "../types";

export type FieldKind = "power_density" | "T_fuel" | "T_air";

export interface CellField {
  rEdges: number[]; // m, from 0
  zEdges: number[]; // m
  values: Num[][]; // [iz][ir], null where there is no value
  quantity: "power_density" | "T_fuel_avg" | "T";
  source: "mesh" | "rings";
}

export const FIELD_LABELS: Record<FieldKind, string> = {
  power_density: "Power density",
  T_fuel: "Fuel temperature",
  T_air: "Air temperature",
};

/** Edges of cells centred on nodes `z` (half-way between nodes; ends at the first/last node). */
export function nodeEdges(z: number[]): number[] {
  const e = [z[0]];
  for (let i = 0; i + 1 < z.length; i++) e.push((z[i] + z[i + 1]) / 2);
  e.push(z[z.length - 1]);
  return e;
}

function unitCellArea(g: Geometry): number {
  const p = g.channels.pitch;
  return g.channels.lattice === "hex" ? (Math.sqrt(3) / 2) * p * p : p * p;
}

export function buildField(result: Result, kind: FieldKind): CellField | null {
  const { rz, profiles, geometry } = result;
  if (rz && kind !== "T_air") {
    const values = kind === "power_density" ? rz.power_density : rz.T_fuel;
    // keep only the channelled core: fuel temperature outside it is not a fuel value
    const masked = values.map((row, iz) =>
      row.map((v, ir) => {
        const r = (rz.r_edges[ir] + rz.r_edges[ir + 1]) / 2;
        const z = (rz.z_edges[iz] + rz.z_edges[iz + 1]) / 2;
        const inCore = r < geometry.R_channelled && z > 0 && z < geometry.L_active;
        return inCore && v !== null && (kind === "T_fuel" || v > 0) ? v : null;
      }),
    );
    return {
      rEdges: rz.r_edges, zEdges: rz.z_edges, values: masked,
      quantity: kind === "power_density" ? "power_density" : "T_fuel_avg", source: "mesh",
    };
  }
  if (!profiles) return null;
  const n = geometry.th_ring_edges.length - 1; // rings; the hot channel (last row) is not a place
  const series =
    kind === "T_air" ? profiles.series.T
      : kind === "T_fuel" ? profiles.series.T_fuel_avg
        : profiles.series.q_lin;
  if (!series) return null;
  const area = unitCellArea(geometry);
  const values: Num[][] = profiles.z.map((_, iz) =>
    Array.from({ length: n }, (_, ir) => {
      const v = series[ir]?.[iz] ?? null;
      if (v === null) return null;
      if (kind === "power_density") return profiles.active[iz] ? v / area : null;
      if (kind === "T_fuel" && !profiles.active[iz]) return null;
      return v;
    }),
  );
  return {
    rEdges: geometry.th_ring_edges, zEdges: nodeEdges(profiles.z), values,
    quantity: kind === "power_density" ? "power_density" : kind === "T_fuel" ? "T_fuel_avg" : "T",
    source: "rings",
  };
}

export function finiteExtent(values: Num[][]): [number, number] | null {
  let lo = Infinity, hi = -Infinity;
  for (const row of values) for (const v of row) if (v !== null && Number.isFinite(v)) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return Number.isFinite(lo) ? (lo === hi ? [lo - 1, hi + 1] : [lo, hi]) : null;
}

/** Row index of the cell containing z (clamped). */
export function rowAt(zEdges: number[], z: number): number {
  for (let i = 0; i + 1 < zEdges.length; i++) if (z < zEdges[i + 1]) return i;
  return zEdges.length - 2;
}
