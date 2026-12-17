// Shapes of the API's JSON (see src/reactorcore/api/views.py). Values are SI unless noted.
// `null` stands for NaN/inf/absent: every numeric array may contain nulls.

export type Num = number | null;
export type Scenario = Record<string, unknown>;

export interface Option {
  value: string | number | null;
  label: string;
  needs_prescribed: boolean;
}

export interface FieldSpec {
  path: string;
  label: string;
  kind: "number" | "integer" | "select" | "boolean";
  unit: string;
  scale: number;
  min: number | null;
  max: number | null;
  step: number | null;
  options: Option[] | null;
  nullable: boolean;
  when: [string, string] | null;
  help: string;
}

export interface InputGroup {
  id: string;
  label: string;
  section: "operation" | "design" | "requirements" | "settings";
  fields: FieldSpec[];
  optional: string | null;
  default: Record<string, unknown> | null;
}

export interface Schema {
  groups: InputGroup[];
}

export interface Validation {
  ok: boolean;
  error: string | null;
  path: string | null;
}

export interface Zone {
  name: string;
  r: [number, number];
  z: [number, number];
  composition: Record<string, number>;
  material: string | null;
  channelled: boolean;
}

export interface Geometry {
  shape: { kind: "round"; D: number } | { kind: "square"; side: number } | { kind: "rectangular"; W: number; H: number };
  R_channelled: number;
  R_core: number;
  R_outer: number;
  L_active: number;
  z_bottom: number;
  z_top: number;
  channels: { d_channel: number; pitch: number; lattice: string; border_width: number };
  materials: Record<string, string>;
  drums: {
    n: number;
    radius: number;
    center_radius: number;
    absorber_arc_deg: number;
    absorber_thickness: number;
    absorber_material: string;
    theta_deg: number;
  } | null;
  rods: { count: number; ring_radius: number; radius: number; insertion_depth: number } | null;
  shaft: { radius: number; material: string } | null;
  th_ring_edges: number[];
  zones: Zone[];
}

export interface Margin {
  name: string;
  value: Num;
  limit: Num;
  kind: "max" | "min";
  units: string;
  location: string;
  channel: string | null;
  z: number | null;
  binding: boolean;
  margin: Num;
  margin_fraction: Num;
  satisfied: boolean;
  profile: string | null;
}

export interface Profiles {
  labels: string[];
  z: number[];
  active: boolean[];
  G: Num[];
  mdot_channel: Num[];
  n_channels: Num[];
  series: Record<string, Num[][]>;
  units: Record<string, string>;
}

export interface RZ {
  r_edges: number[];
  z_edges: number[];
  power_density: Num[][];
  T_fuel: Num[][];
  T_structure: Num[][];
  flux: Num[][][];
  group_edges_eV: number[];
}

export interface Summary {
  feasible: boolean;
  infeasible_reason: string;
  binding: string | null;
  choked: boolean;
  choke_location: string;
  converged: boolean;
  iterations: number;
  residual_history: Num[];
  P: number;
  power_shape: "coupled" | "prescribed";
  mdot: number;
  T0_in: number;
  p0_in: number;
  T0_out?: Num;
  p0_out?: Num;
  dp0_over_p0?: Num;
  T0_max_over_mean?: Num;
  tau_thermal?: Num;
  peaking_radial?: Num;
  peaking_axial?: Num;
  theta_deg?: Num;
  k?: Num;
  outcome?: string;
  picard_iterations?: number;
}

export interface Neutronics {
  theta_critical_deg: Num;
  k_hot: Num;
  k_hot_drums_out: Num;
  excess_reactivity_pcm: Num;
  k_cold_operating: Num;
  temperature_defect_pcm: Num;
  k_cold_shutdown: Num;
  shutdown_margin_pcm: Num;
  alpha_T_pcm_per_K: Num;
  alpha_fuel_pcm_per_K: Num;
  peaking_radial: Num;
  peaking_axial: Num;
  peaking_total: Num;
  fuel_mass_kg: Num;
  fissile_mass_kg: Num;
  group_edges_eV: number[];
  leakage_per_group: Num[];
  production_rate: Num;
  leakage_fraction: Num;
  k: Num;
  outcome: string;
  dk_dtheta: Num;
  burnup: Burnup | null;
}

export interface Burnup {
  times_s: number[];
  delta_rho_pcm: number[];
  allowance_pcm: number;
  breakdown_pcm: Record<string, number>;
  u235_consumed_kg: number;
  inventory_kg: Record<string, number>;
  power_W: number;
  duration_s: number;
}

export interface ModelWarning {
  code: string;
  severity: string;
  message: string;
  location: string;
}

export interface Result {
  summary: Summary;
  margins: Margin[];
  profiles: Profiles | null;
  rz: RZ | null;
  neutronics: Neutronics | null;
  geometry: Geometry;
  warnings: ModelWarning[];
  provenance: { code_version: string; xs_library: string };
}

export interface WorthCurve {
  theta_deg: number[];
  k_hot: Num[];
  k_cold: Num[];
  theta_critical_deg: Num;
  shutdown_margin_pcm: Num;
  excess_reactivity_pcm: Num;
}

export interface Flood {
  water_fraction: number;
  submerged: boolean;
  required_margin_pcm: number;
  can_be_held: boolean;
  states: {
    name: string;
    k_dry: number;
    k_flooded: number;
    k_worst: number;
    worst_fraction: number;
    water_worth_pcm: number;
    shutdown_margin_pcm: number;
    verdict: "held" | "thin margin" | "critical";
  }[];
  drums: {
    theta_deg: number[];
    k_dry: Num[];
    k_flooded: Num[];
    k_flooded_rods_in: Num[];
    theta_critical_dry_deg: Num;
    theta_critical_flooded_deg: Num;
  };
  rods: { depth: number[]; k_drums_in: Num[]; k_drums_out: Num[] };
  water: { fraction: number[]; k: Record<string, Num[]> };
  warnings: string[];
}

export interface JobStatus {
  id: string;
  kind: string;
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  progress: [number, number];
  error: string | null;
}

export interface SweepResult {
  x: { path: string; values: number[] };
  y: { path: string; values: number[] };
  feasible: boolean[][];
  binding: (string | null)[][];
  outputs: Record<string, Num[][]>;
  evaluations: number;
  errors: [number, number, string][];
}
