// Chart colours from the theme's CSS variables, plus the colour maps for fields.
import { color } from "d3-color";
import { interpolateLab } from "d3-interpolate";
import { interpolateCividis, interpolateViridis } from "d3-scale-chromatic";
import { useTheme } from "./theme";

export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** n ring colours, centre (light) to edge (dark), evenly spaced in Lab: validated as an ordinal
 * ramp for up to 7 rings in both themes. */
export function ringRamp(n: number, light: string, dark: string): string[] {
  if (n <= 1) return [dark];
  const f = interpolateLab(light, dark);
  return Array.from({ length: n }, (_, i) => color(f(i / (n - 1)))?.formatHex() ?? dark);
}

export type ColorMap = "viridis" | "cividis";
export const COLOR_MAPS: Record<ColorMap, (t: number) => string> = {
  viridis: interpolateViridis,
  cividis: interpolateCividis,
};

/** The theme's chart colours, re-read whenever the theme changes. */
export function usePalette() {
  const { resolved } = useTheme();
  // `resolved` in the dependency list of callers' memos; reading here keeps it fresh.
  return {
    theme: resolved,
    ringLight: cssVar("--ring-light"),
    ringDark: cssVar("--ring-dark"),
    hot: cssVar("--hot"),
    series1: cssVar("--series-1"),
    series2: cssVar("--series-2"),
    critical: cssVar("--critical"),
    good: cssVar("--good"),
    warning: cssVar("--warning"),
    text: cssVar("--text-primary"),
    textSecondary: cssVar("--text-secondary"),
    grid: cssVar("--grid"),
    axis: cssVar("--axis"),
    surface: cssVar("--surface-1"),
  };
}
