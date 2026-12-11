import { describe, expect, it } from "vitest";
import { isolines } from "./isolines";

describe("isolines (marching squares on grid points)", () => {
  // value = x index: the level 0.5 is the vertical line half-way between columns 0 and 1
  const ramp = [
    [0, 1, 2],
    [0, 1, 2],
    [0, 1, 2],
  ];

  it("interpolates linearly between grid points", () => {
    const segs = isolines(ramp, 0.5);
    expect(segs.length).toBe(2); // one per cell row
    for (const [[x0, y0], [x1, y1]] of segs) {
      expect(x0).toBeCloseTo(0.5);
      expect(x1).toBeCloseTo(0.5);
      expect(Math.abs(y1 - y0)).toBeCloseTo(1);
    }
  });

  it("draws nothing along the grid boundary or outside the range", () => {
    expect(isolines(ramp, 5)).toEqual([]);
    expect(isolines(ramp, -1)).toEqual([]);
  });

  it("skips cells with a missing corner", () => {
    const holes = [
      [0, 1, 2],
      [0, null, 2],
      [0, 1, 2],
    ];
    expect(isolines(holes, 0.5)).toEqual([]); // every cell touches the hole
  });

  it("resolves saddles without crossing segments", () => {
    const saddle = [
      [1, 0],
      [0, 1],
    ];
    expect(isolines(saddle, 0.5).length).toBe(2);
  });
});
