import { describe, expect, it } from "vitest";
import { finiteExtent, nodeEdges, rowAt } from "./fields";

describe("field helpers", () => {
  it("puts cell edges half-way between nodes", () => {
    expect(nodeEdges([0, 1, 3])).toEqual([0, 0.5, 2, 3]);
  });
  it("finds the row containing z, clamped to the grid", () => {
    const e = [0, 0.5, 2, 3];
    expect(rowAt(e, 0.2)).toBe(0);
    expect(rowAt(e, 1.0)).toBe(1);
    expect(rowAt(e, 9)).toBe(2);
  });
  it("ignores nulls in the extent and widens a constant field", () => {
    expect(finiteExtent([[null, 2], [5, null]])).toEqual([2, 5]);
    expect(finiteExtent([[3, 3]])).toEqual([2, 4]);
    expect(finiteExtent([[null]])).toBeNull();
  });
});
