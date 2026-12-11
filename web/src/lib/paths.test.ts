import { describe, expect, it } from "vitest";
import { fromDisplay, getPath, setPath, toDisplay } from "./paths";

describe("paths", () => {
  const s = { design: { channels: { pitch: 0.0045 }, drums: { n: 12 } }, name: "x" };

  it("reads nested values and returns undefined for missing ones", () => {
    expect(getPath(s, "design.channels.pitch")).toBe(0.0045);
    expect(getPath(s, "design.rods.count")).toBeUndefined();
  });

  it("sets immutably and keeps untouched branches shared", () => {
    const t = setPath(s, "design.channels.pitch", 0.005);
    expect(getPath(t, "design.channels.pitch")).toBe(0.005);
    expect(getPath(s, "design.channels.pitch")).toBe(0.0045);
    expect((t.design as Record<string, unknown>).drums).toBe(s.design.drums);
  });

  it("creates missing branches and removes keys with undefined", () => {
    const t = setPath(s, "design.rods.count", 6);
    expect(getPath(t, "design.rods.count")).toBe(6);
    const u = setPath(t, "design.rods", undefined);
    expect(getPath(u, "design.rods")).toBeUndefined();
    expect("rods" in (u.design as object)).toBe(false);
  });

  it("converts units without floating-point noise", () => {
    expect(toDisplay(0.0045, 1e3)).toBe(4.5);
    expect(toDisplay(0.25, 100)).toBe(25);
    expect(fromDisplay(4.5, 1e3)).toBe(0.0045);
    expect(fromDisplay(1.5, 1e-6)).toBe(1.5e6);
  });
});
