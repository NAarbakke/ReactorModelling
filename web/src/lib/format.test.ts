import { describe, expect, it } from "vitest";
import { fmt, fmtPcm, QUANTITIES } from "./format";

describe("fmt", () => {
  it("uses significant digits and tabular-friendly output", () => {
    expect(fmt(1315.38)).toBe("1315");
    expect(fmt(0.07281, 2)).toBe("0.073");
    expect(fmt(12.0)).toBe("12.0");
  });
  it("shows a dash for missing values", () => {
    expect(fmt(null)).toBe("–");
    expect(fmt(undefined)).toBe("–");
    expect(fmt(Number.NaN)).toBe("–");
  });
  it("formats reactivity with a sign and thousands separator", () => {
    expect(fmtPcm(861.8)).toBe("+862 pcm");
    expect(fmtPcm(-7578.2)).toBe("−7,578 pcm");
  });
});

describe("quantities", () => {
  it("converts SI to display units", () => {
    expect(QUANTITIES.p0.toDisplay(1.5e6)).toBeCloseTo(1.5);
    expect(QUANTITIES.p0.unit).toBe("MPa");
    expect(QUANTITIES.z.toDisplay(0.25)).toBeCloseTo(25);
    expect(QUANTITIES.T.unit).toBe("K");
  });
});
