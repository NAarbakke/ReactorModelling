# Phase 0 plan: air-cooled fast reactor core model

Status: **APPROVED** (2026-12-09). Phase 1 follow-ups:
- The reference size is fixed by the user at D = 0.5 m, L = 0.5 m.
- The user asked for class-based, modular code, so the package layout below was refined: `model/` is a package, plus `serialization.py` and `io/scenario_file.py`. `docs/conventions.md` is the current record.

**Theory doc checks (all pass):**
- Rayleigh choking table: 21.38, 9.81, 5.76, 3.89, 2.88 ✓
- Worked example: M_in = 0.2 → M_exit = 0.395 and Δp0/p0 = 6.15%; M_in = 0.15 → 3.30% ✓
- Annulus ΔT and q''_w ✓
- Equal-area radii (0.525p, 0.564p) and void fractions ✓
- Shapiro coefficients ✓
- (1−ε) scaling ✓
- Burnup: 1.05 g/MWd ✓
- Way–Wigner: 6.6% and 1.3% ✓
- c_p and γ of air ✓
- Marshak extrapolation distance 2D ✓

---

## 1. Points to resolve before building (spec issues and physics concerns)

| # | Item | Issue | Proposal |
|---|------|-------|----------|
| 1 | **Core thermal time constant** | The spec says "stored heat divided by conductance", which has units of J ÷ (W/K) = K·s, not a time. Theory doc §7 correctly says (m c)/(h A). | Follow the theory doc: τ = C_th / G, with C_th = Σ m·c_p(T) [J/K] for the fuel, coating and structure, and G = Σ h·A_wet [W/K]. The spec wording is the error. |
| 2 | **Gnielinski range** | The spec says both "Gnielinski for Re ≥ 3000" and "linear blend across 2300–10⁴". Theory doc §4.3 settles it as the blend. | Laminar Nu = 4.36 for Re ≤ 2300, Gnielinski/Filonenko for Re ≥ 10⁴, and a linear blend in Re between Nu_lam(2300) and Nu_turb(10⁴). Use the same blend for the friction factor, between 64/Re and Filonenko or Colebrook. |
| 3 | **Smoothness vs. the blend** | A linear blend is C⁰ but not C¹ at 2300 and 10⁴, which can make the outer optimisers chatter. | Keep Gnielinski's linear blend by default, since it is the cited method. Add an optional C¹ smoothstep blend (`settings.smooth_transition`) for use by `size` and `capability`. Test that the two agree at the endpoints. |
| 4 | **Flow-split boundary condition** | "The same Δp" is ambiguous between total and static pressure. | All rings share the inlet-plenum **total** pressure p0_in and the exit-plenum **static** pressure p_exit. Each ring's flow is the one that reaches p_exit after the contraction loss, friction and heating, the unfuelled reflector lengths, and the exit expansion loss. The unknowns are the ring flows ṁ_i plus p_exit, with Σṁ_i = ṁ_core. |
| 5 | **Thermal stress model** | True plane strain (ε_z = 0) overestimates the axial stress in a long, free-ended block. | Use **generalised plane strain** (uniform ε_z, zero net axial force), which is the standard choice for long cylinders. Report the hoop, axial and radial stresses, with the peak usually hoop or axial at the channel wall. Offer plane strain as an option. |
| 6 | **Energy closure to 1e-8** | An ODE integrator will not close energy to 1e-8 at practical tolerances. | Do **not** integrate energy as an ODE. Get h0(z) exactly from cumulative quadrature, h0(z) = h0_in + ∫q′dz/ṁ, and invert it for T0(z) with a Newton solve on the NASA polynomial. The Shapiro ODE then carries only M (or p) and p0, using dT0/dz from the quadrature. Closure then holds to round-off. |
| 7 | **Rayleigh/Fanno analytic tests** | These need constant γ, but the model uses γ(T). | The gas model takes a `CaloricallyPerfectGas(γ, R)` variant. It shares the interface and is used only in verification tests. |
| 8 | **Scenario round-trip** | `tomllib` reads TOML but cannot write it. | Write a small TOML writer for our restricted schema (tables, floats, ints, strings, bools and arrays only), about 60 lines, and test it by round-trip. The alternative is the `tomli-w` dependency, which needs your approval. |
| 9 | **Mission and burnup** | Burnup is out of scope (Phase 6), but `Mission` is an input. | In Phase 4, estimate Δρ_burnup ≈ −α_BU · E_mission / M_fissile with a **placeholder** coefficient α_BU [pcm per MWd/kg], flagged in the warnings. Hot excess must be ≥ min_excess + Δρ_burnup. A real estimate waits for Phase 6. |
| 10 | **Cross sections per pure material** | Macroscopic XS for each material, generated in isolation, lose spectral and self-shielding effects. | `generate_xs.py` tallies each material's MGXS **inside the full core model**, built from `CoreDesign`, so the spectrum is right. The library records the design hash it came from, and the result warns if it is used far from that design. Enrichment interpolation is linear in macroscopic XS between tabulated enrichments, with a warning near the edges. |
| 11 | **Drum weight convention** | w(θ) = (1−cos θ)/2 gives w(0) = 0 and w(180°) = 1. | Define w as the weight of the *absorber-facing-out* XS set: Σ_ring = (1−w)·Σ_in + w·Σ_out. Then θ = 0° is most negative, which matches the spec. Hot excess is taken at θ = 180° and cold shutdown at θ = 0°. |
| 12 | **Performance (0.5 s)** | Calling `solve_ivp` once per ring, per flow-split iteration and per Picard iteration would take seconds. | Integrate **all rings plus the hot channel in a single `solve_ivp` call** with a vector state of 7 × 2. The flow split is a Newton solve on the ring ṁ vector, with a Jacobian estimated once and Broyden updates after that. The Picard loop warm-starts the split. If 0.5 s is still missed, I will profile it and report before suggesting anything else, such as Numba. |
| 13 | **Choking event with a vector state** | A terminal event in one `solve_ivp` call stops every ring at once. | The event triggers on max_i(M_i) ≥ 0.99. The result records which ring choked and where, and marks the design infeasible. Rings that did not choke are not continued: the design is infeasible anyway. For `capability`, choking just makes the bisection predicate false. |
| 14 | **Heat outside the fuel** | f_ext·P goes to the reflector and structure, and its share of ṁ is f_bypass. Theory doc §6 says only that these parts need their own cooling flow and limits. | Model the reflector and drum cooling as one lumped bypass channel: ṁ_bypass = f_bypass·ṁ, heated by f_ext·P, with one equivalent passage diameter as a design input. It mixes at the exit plenum. Reflector and drum temperatures come from a 1D lumped estimate with a flagged correlation. |
| 15 | **Hot channel** | Its relation to the flow split is not specified. | The hot channel shares the hottest ring's Δp. Its flow is set by HCF_flow, its power by HCF_power on the peak ring, its diameter by HCF_diameter, and its conductivity by HCF_k. It does not take part in the ring flow balance, since it is a single channel. |
| 16 | **Shapiro equations with γ(T)** | Theory doc §4.4 writes the heating term as dT0/T0, which is exact only for constant c_p. The spec asks for local γ(T) and c_p(T). | Use the locally exact form for a thermally perfect gas. In the coefficients, replace (1+(γ−1)/2·M²)·dT0/T0 by dh0/(c_p(T)·T), with local γ = c_p/(c_p − R). For constant γ the two forms are identical, so the Rayleigh test still checks it. The ODE carries M² and p. p0 and T0 are computed afterwards by real-gas isentropic stagnation: h(T0) = h + V²/2 and s(T0, p0) = s(T, p). They are not integrated from the dp0/p0 equation. I will add this to theory doc §4.4 in the same change. |
| 17 | **Heated-gas friction correction** | The spec asks for one, but the theory doc gives none. | f/f_iso = (T_w/T_b)^(−0.1) for heated gas in turbulent flow (Petukhov, as given in Kays, Crawford & Weigand). It is cited in code and noted in theory doc §4.3. Please confirm, or name your preferred correlation. |
| 18 | **Shutdown margin with a stuck drum** | Theory doc §3.8/§6 says it is "often required with the most valuable drum stuck out". The spec says only "drums fully in". | Add `Limits.shutdown_one_drum_stuck: bool = False`. In smeared R-Z geometry, "stuck" means the drum ring blends (n−1)/n absorber-in with 1/n absorber-out. A warning says this is approximate, because a stuck drum breaks azimuthal symmetry. A proper treatment is a Phase 6 (3D) item. |
| 19 | **Irradiation conductivity degradation** | Theory doc §4.2 says to apply a degradation factor or test sensitivity to it. | Add an optional `k_irradiation_factor` (default 1.0, with a source) to material cards, in addition to HCF_k. It is included in the sensitivity outputs. |
| 20 | **Name clash: D** | In the theory doc, D means both the diffusion coefficient and the channel diameter. | In code, `D_diff` is the diffusion coefficient. `d_ch` and `d_h` are the channel and hydraulic diameters. `D_core` is the core diameter. |

**Critical search placement (the spec asks for a decision):** put it **inside the loop, as a joint fixed point**. Theory doc §5 says either is defensible, with inside more consistent and outside faster. I want the consistency of inside at close to the cost of outside:

1. **Before the loop:** run a single Brent search on θ, at the inlet temperature with the cosine × J₀ starting shape. This brackets the critical angle, or proves there is none and returns that as a result. A warm start skips this step.
2. **In each Picard iteration:** run one eigen-solve at the current θ, warm-started from the previous flux. Update θ with one **secant step** toward k = 1, using dk/dθ from the previous iterations. The step is clipped to [0°, 180°]. If the secant step leaves the bracket, fall back to a Brent step.
3. **Converged when** ‖Δq'''‖/‖q'''‖ < 1e-4, |k − 1| < 10 pcm and |Δθ| < 0.01°.
4. **After convergence:** compute the hot excess (θ = 180°) and the temperature coefficient by finite difference, with temperatures frozen at the converged state, and the cold shutdown margin (θ = 0° at inlet temperature, clean).

*Reasons:* a fully nested Brent search costs about 8 eigen-solves per Picard iteration, and an outer search costs a full Picard solve per Brent step. Both would break the 0.5 s budget. The joint secant costs about one eigen-solve per iteration. It converges to the same fixed point as the fully nested search, which a test will confirm.

---

## 2. Project setup

- **Python ≥ 3.11** (3.12.3 is on this machine). `pyproject.toml`, `src/` layout, **hatchling** build backend.
- **Environment:** stdlib `venv` plus `pip install -e .[dev]`. `uv` is not installed: if you prefer it, it works with the same `pyproject.toml` without changes.
- **Tooling:** ruff (lint and format) and mypy (strict on `src/`), run through pre-commit.
- **Tests:** pytest with markers `slow` and `openmc`. The default `addopts = -m "not slow and not openmc"`.
- **CI (optional):** a GitHub Actions workflow that runs ruff, mypy and pytest on 3.11 and 3.12.
- **Git:** `git init` on `main` with an initial commit at the start of Phase 1, then branches `phase-1-skeleton`, `phase-2-th` and so on.

## 3. Conventions

- **Units:** plain SI floats and NumPy arrays, with no pint. Temperatures are in K and pressures in Pa. Angles are in **degrees** at the API (for drums) and radians internally. Units go in docstrings and, where a name could be ambiguous, in the name (`p0_Pa` is not needed if the docstring says so). Reasons: pint costs 10–100× in the hot loops and does not work with `solve_ivp` callbacks.
- **Containers:** `@dataclass(frozen=True, slots=True)` everywhere. All validation happens in the **boundary** constructors (`from_dict`, `__post_init__` on input classes only). Result classes skip validation. There is no pydantic.
- **File formats:**
  - Scenarios: TOML (reading via `tomllib`, writing via our own writer; see issue 8).
  - Material cards: TOML. Each property is a table `{value | T_K + values, units, source, placeholder}`.
  - Cross-section library: `.npz` (arrays) plus a `.toml` sidecar for metadata, giving the library id, version, group bounds, the materials with their temperature and density grids, the design hash and the generator version. **No HDF5**, so h5py is not needed.
  - Results: `.npz` for fields and profiles, CSV for scalar and margin tables, and `summary.txt`.
- **Errors:**
  - Exceptions (`ReactorModelError` subclasses `InputError`, `MissingDataError` and `XSLibraryError`) cover invalid or inconsistent input, missing materials or XS compositions (with the needed `generate_xs.py` command in the message), and enrichment above the cap.
  - Result flags cover choking, infeasibility, non-criticality, unmet limits, non-convergence and ṁ → 0.
- **Warnings:** a `Warning` record holds `code`, `message`, `location` and `severity`. Warnings are collected in `result.warnings` and also sent to `logging.getLogger("reactorcore.*")`. There is no `print`.
- **Docstrings:** NumPy style, with units on every physical parameter and return value.
- **Friction factor:** variables are always named `f_darcy` or `f_fanning`. Conversion goes only through `th.friction.darcy_to_fanning`.

## 4. Package layout (`src/reactorcore/`)

```
reactorcore/
  __init__.py          # public API re-exports
  units.py             # constants only (R_u, g0, ...); no unit system
  errors.py            # exception classes, Warning record, WarningCollector
  model.py             # input dataclasses: CoreInlet, Demand, CoreDesign (+ sub-dataclasses),
                       #   HotChannelFactors, Mission, Limits, SolverSettings
  results.py           # CoreResult, CapabilityResult, SizingResult, SweepResult, Margin, Provenance
  gas/
    nasa7.py           # NASA-7 coefficients (cited) + cp, h, s evaluators, vectorised
    transport.py       # mu(T), k(T) fits (cited)
    mixture.py         # GasModel (real mixture) & CaloricallyPerfectGas; T-from-h inversion
    flowfuncs.py       # isentropic relations, mixed-out averaging, Rayleigh/Fanno analytic
  materials/
    card.py            # MaterialCard schema, Property(T) with source/placeholder
    loader.py          # load cards by id from data dir
    mixing.py          # effective conductivity for dispersions (Maxwell–Eucken, theory §4.2)
  geometry/
    lattice.py         # channel count, void fraction, flow area, wetted perimeter, web check
    unitcell.py        # equivalent annulus radii
    rings.py           # radial ring partition (fixed count), volumes
    rz_mesh.py         # neutronics R-Z mesh, region map, equivalent cylinder
  th/
    correlations.py    # Gnielinski, Filonenko, Colebrook, blends, property-ratio corrections, laminarisation params
    friction.py        # darcy<->fanning, loss coefficients
    channel.py         # Shapiro ODEs, vectorised multi-channel integrator, choke event
    conduction.py      # annulus T(r) (Kirchhoff), coating resistance, thermoelastic stress
    flowsplit.py       # equal-Δp split solver
    core_th.py         # TH driver for a given q'''(r,z)
  neutronics/
    xslib.py           # library load, T/enrichment interpolation
    xsmix.py           # volume-fraction mixing (Σ_tr then D), Behrens correction, drum blend
    diffusion.py       # FV operator assembly (scipy.sparse), Marshak BC
    eigen.py           # power iteration, splu caching, upscatter inner iterations
    critical.py        # Brent drum search, reactivity bookkeeping
    power.py           # q''' normalisation, leakage currents, peaking
  coupling/
    mapping.py         # conservative power mapping, volume-averaged T mapping
    picard.py          # the coupled loop, neutronics cache, warm start
  modes/
    evaluate.py  capability.py  size.py  sweep.py
  io/
    scenario.py        # TOML load/save (+ tiny writer)
    results_io.py      # npz/CSV/summary writers
  cli.py               # `reactorcore run scenario.toml --mode evaluate|capability|size|sweep -o out/`
  viz/                 # optional extra; never imported by physics
data/materials/*.toml, data/xs/*.npz(+.toml), data/reference/reference_design.toml
tools/generate_xs.py   # OpenMC MGXS generator (openmc extra)
tests/ examples/ docs/
```

**Dependency direction:** `gas, materials, geometry → th, neutronics → coupling → modes → io, cli, viz`. Physics modules never import `io` or `viz`. An import-linter style test enforces this.

## 5. Public API

```python
@dataclass(frozen=True) class CoreInlet:  p0: float; T0: float; mdot: float; composition: GasComposition = DRY_AIR
@dataclass(frozen=True) class Demand:     P: float | None = None; T0_out: float | None = None   # exactly one
@dataclass(frozen=True) class CoreDesign:
    shape: OuterShape            # Round(D) | Square(side) | Rectangular(W, H)
    L_active: float
    channels: ChannelLattice     # d, pitch, lattice: "hex"|"square", roughness, web_min, border_width
    axial_reflector: AxialReflector   # top/bottom material+thickness, unfuelled channel lengths
    radial_reflector: RadialReflector # material, thickness
    fuel: FuelSpec               # matrix material id, enrichment, enrichment_cap, coating (id, t) | None
    structure_material: str
    drums: Drums | None          # n, radius, absorber_arc_deg, absorber_material, theta_deg
    rods: Rods | None            # count, ring_radius, insertion_depth, material
    orifice_K: tuple[float, ...] | None
    bypass: Bypass               # mdot_fraction, power_fraction_outside_fuel, passage_d
@dataclass(frozen=True) class HotChannelFactors: power=1.0, flow=1.0, k_fuel=1.0, diameter=1.0
@dataclass(frozen=True) class Mission: energy_MWd: float
@dataclass(frozen=True) class Limits: T_fuel_max=None, T_coating_max=None (→ card defaults), T_reflector_max, T_drum_max,
                                      stress_fraction_max, mach_max, dp0_over_p0_max, excess_reactivity_min, shutdown_margin_min
@dataclass(frozen=True) class SolverSettings: fidelity="fast", n_rings=6, n_axial=60, nr_neutronics, nz_neutronics,
                                      rtol/atol, picard_tol_q=1e-4, picard_tol_k_pcm=10, max_iter=50, relax=0.5,
                                      warm_start: CoreResult | None = None, smooth_transition=False

def evaluate(inlet, demand, design, limits, settings=SolverSettings()) -> CoreResult
def capability(inlet, design, limits, settings) -> CapabilityResult          # P_max, binding limit, CoreResult@P_max
def size(envelope, design_bounds, limits, settings, objective="min_mass") -> SizingResult
def sweep(base_scenario, var_x, values_x, var_y, values_y, settings, cache_dir=None, progress=None) -> SweepResult
def load_scenario(path) -> Scenario;  def save_scenario(scenario, path)
```

`CoreResult` contains every output the spec lists, grouped as `exit` (`ExitState` per ring plus the mixed-out state), `profiles` (per ring plus the hot channel, in arrays shaped `(n_ch, n_z)`), `fields`, `neutronics`, `structure`, `tau_thermal`, `sensitivities | None`, `provenance`, `margins: dict[str, Margin]`, `feasible`, `binding`, `choked`, `choke_location`, `converged`, `iterations`, `residual_history` and `warnings`. Design paths in `size` and `sweep` use dotted field names (`"channels.d"`) and are applied with `dataclasses.replace`.

**Handling `size` discontinuities:**
1. Run a coarse Latin-hypercube or grid search. Every infeasible or choked point gets objective = +∞ and is used only to bracket the feasible region.
2. Start the refinement from the best feasible points, using SciPy `minimize(method="SLSQP")` (or `trust-constr`). The **margins are smooth inequality constraints** (margin ≥ 0) instead of a penalty.
3. Choking enters as a smooth surrogate constraint, M_exit_max ≤ 0.99·M_choke_margin, using the last Mach reached. If an evaluation chokes, the optimiser gets a large finite constraint violation, not NaN.
4. Every candidate is re-checked with a full `evaluate` on all envelope points.

## 6. Dependencies

- **Core:** numpy and scipy.
- **Extras:**
  - `dev`: pytest, ruff, mypy and pre-commit.
  - `plot`: matplotlib.
  - `openmc`: openmc, for `tools/generate_xs.py` only, installed through conda. I will document how to download ENDF/B-VIII.0 HDF5 and set `OPENMC_CROSS_SECTIONS`.
  - `ref`: CoolProp, only for the optional property-reference tests.
  - `ui`: decided in Phase 5.
- **Needs your approval:** CoolProp (`ref` extra, tests only), OpenMC (offline tool only), matplotlib (`plot` extra), and optionally `tomli-w` if you'd rather not have our own writer.

## 7. Entry points

- **CLI:** `reactorcore run SCENARIO.toml [--mode evaluate|capability|size|sweep] -o OUTDIR`. It writes `result.npz`, `margins.csv`, `profiles.csv`, `summary.txt` and a copy of the scenario.
- **Python API:** as in §5.
- **Examples:** scripts in `examples/`, one per mode, using the reference design.

## 8. Test plan

Every item in the spec's "Verification tests" list becomes at least one test, in `tests/<package>/`.

- **Tolerances:**
  - Air: c_p and h within 0.2% and μ and k within 2% of the cited tables.
  - Rayleigh and Fanno: within 1e-4.
  - Energy closure: within 1e-8.
  - Neutronics k: 2nd-order convergence shown by Richardson extrapolation on three meshes.
- **Property tests (no new dependency, written as parametrised pytest):** monotonicity of drum worth, symmetry, positivity, and exact conservation of the power mapping on random meshes.
- **Regression:** `data/reference/reference_result.npz` with tolerances. A `slow` marker goes on the coupled regression and the sweep tests.
- **OpenMC cross-check:** `@pytest.mark.openmc`. It reports the Δk in pcm and the power-shape L2 and max differences. It does not assert agreement, apart from a loose sanity bound.

## 9. Deviations from the spec (summary)

1. τ_thermal = (m c)/(hA), following the theory doc rather than the spec's wording (issue 1).
2. Gnielinski 2013 blend, with an optional C¹ smoothing (issues 2–3).
3. Generalised plane strain is the default (issue 5).
4. Energy is integrated by quadrature, not as an ODE (issue 6).
5. A home-made TOML writer (issue 8).
6. Burnup Δρ uses a placeholder linear model until Phase 6 (issue 9).
7. Lumped bypass/reflector cooling channel (issue 14).
8. Shapiro heating term in the exact thermally-perfect form; p0 and T0 from real-gas stagnation (issue 16). The theory doc §4.4 will be updated to match.
9. Heated-gas friction correction from Petukhov (issue 17), stuck-drum shutdown option (issue 18) and irradiation k factor (issue 19). These are additions.
10. Critical search as a joint secant step inside the Picard loop (see §1).

## 10. Reference design (Phase 1)

You said you'll provide the values. If you don't, at Phase 1 I will propose an **illustrative** design and label it as such, for example:
- a round core, D ≈ 0.6 m, L ≈ 0.6 m
- UN or UO₂ ceramic matrix, HALEU below 20%
- a BeO radial reflector with 12 B₄C drums
- d ≈ 3 mm on a hex pitch of about 4.5 mm
- ṁ ≈ 20 kg/s, p0 ≈ 1 MPa, T0_in ≈ 600 K, P ≈ 50 MW

I would ask you to confirm it before it is used.
