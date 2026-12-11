// Number formatting and the display units used everywhere (one unit per quantity, so every chart
// and tile agrees): temperatures K, pressures MPa, lengths cm (mm for channel sizes), power MW,
// reactivity pcm.

type Maybe = number | null | undefined;

const MINUS = "−";

/** `sig` significant digits below 100; whole numbers from 100 up; exponent past 10⁶. */
export function fmt(v: Maybe, sig = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  let s: string;
  if (a >= 1e6) s = v.toExponential(2);
  else if (a >= 100) s = String(Math.round(v));
  else if (a === 0) s = "0";
  else s = v.toPrecision(sig);
  return s.replace("-", MINUS);
}

export function fmtPcm(v: Maybe): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  const s = Math.round(Math.abs(v)).toLocaleString("en-US");
  return `${v < 0 ? MINUS : "+"}${s} pcm`;
}

export interface Quantity {
  label: string;
  unit: string;
  toDisplay: (si: number) => number;
}

const q = (label: string, unit: string, scale = 1, offset = 0): Quantity => ({
  label,
  unit,
  toDisplay: (si) => si * scale + offset,
});

/** Display of each profile / field quantity (keys follow the API's series names). */
export const QUANTITIES: Record<string, Quantity> = {
  z: q("Axial position", "cm", 100),
  r: q("Radius", "cm", 100),
  T: q("Air static temperature", "K"),
  T0: q("Air total temperature", "K"),
  T_wall: q("Wall temperature", "K"),
  T_fuel_max: q("Peak fuel temperature", "K"),
  T_fuel_avg: q("Mean fuel temperature", "K"),
  T_coating_max: q("Peak coating temperature", "K"),
  p: q("Static pressure", "MPa", 1e-6),
  p0: q("Total pressure", "MPa", 1e-6),
  M: q("Mach number", "–"),
  V: q("Velocity", "m/s"),
  rho: q("Density", "kg/m³"),
  Re: q("Reynolds number", "–"),
  Nu: q("Nusselt number", "–"),
  h_conv: q("Heat-transfer coefficient", "kW/(m²·K)", 1e-3),
  q_wall: q("Wall heat flux", "kW/m²", 1e-3),
  q_lin: q("Linear power", "kW/m", 1e-3),
  K_v: q("Acceleration parameter K_v", "–"),
  q_plus: q("Heating parameter q⁺", "–"),
  stress: q("Peak thermal stress", "MPa", 1e-6),
  power_density: q("Power density", "MW/m³", 1e-6),
  T_structure: q("Structure temperature", "K"),
  flux: q("Neutron flux (relative)", "–"),
};
