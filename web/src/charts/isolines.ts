// Contour lines on a grid of point values (marching squares). Coordinates are grid indices
// [ix, iy]; a cell with a missing corner draws nothing, and the grid boundary is never stroked.

export type Point = [number, number];
export type Segment = [Point, Point];

export function isolines(values: (number | null)[][], level: number): Segment[] {
  const out: Segment[] = [];
  const ny = values.length;
  const nx = values[0]?.length ?? 0;
  const lerp = (p: Point, q: Point, vp: number, vq: number): Point => {
    const t = (level - vp) / (vq - vp);
    return [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])];
  };
  for (let j = 0; j + 1 < ny; j++) {
    for (let i = 0; i + 1 < nx; i++) {
      const corners: Point[] = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]];
      const v = corners.map(([x, y]) => values[y][x]);
      if (v.some((c) => c === null || !Number.isFinite(c))) continue;
      const val = v as number[];
      const above = val.map((c) => c >= level);
      // crossing on each edge (bottom, right, top, left), or null
      const cross: (Point | null)[] = [0, 1, 2, 3].map((e) => {
        const a = e, b = (e + 1) % 4;
        return above[a] !== above[b] ? lerp(corners[a], corners[b], val[a], val[b]) : null;
      });
      const hits = cross.map((c, e) => (c ? e : -1)).filter((e) => e >= 0);
      if (hits.length === 2) {
        out.push([cross[hits[0]]!, cross[hits[1]]!]);
      } else if (hits.length === 4) {
        // saddle: the centre value decides which corners are joined
        const centreAbove = val.reduce((s, c) => s + c, 0) / 4 >= level;
        if (centreAbove === above[0]) {
          out.push([cross[0]!, cross[1]!], [cross[2]!, cross[3]!]); // cut off corners 1 and 3
        } else {
          out.push([cross[3]!, cross[0]!], [cross[1]!, cross[2]!]); // cut off corners 0 and 2
        }
      }
    }
  }
  return out;
}
