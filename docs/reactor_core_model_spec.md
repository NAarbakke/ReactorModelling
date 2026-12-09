# Project spec: Air-cooled fast reactor core model (neutronics + thermal-hydraulics)

> Paste this whole file into Claude Code as the first message in an **empty repository**. Put `reactor_modelling_theory.md` at `docs/reactor_modelling_theory.md` first.

## Context

This is a **new, standalone Python project**: a systems model of an air-cooled fast reactor core for nuclear air-breathing propulsion. It models only the core: neutronics and thermal-hydraulics (conduction in the fuel, convective heat transfer to the air, and compressible flow through the coolant channels). You give it the air conditions at the core inlet and a reactor design. It returns:

- the air conditions at the core exit,
- the reactor's temperatures,
- its criticality state,
- its margin to every limit.

The physics, equations and design lessons are in `docs/reactor_modelling_theory.md`. **Read it fully before planning.** If this spec and the theory doc disagree, or if anything here looks physically wrong, tell me before building it.

**Scope boundary.** The model starts at the core inlet plenum and ends at the core exit plenum. The inlet, the compressor, the engine cycle, the nozzle and thrust are **out of scope**: the inlet state is a given boundary condition. Channel flow, friction, pressure drop and thermal choking are **in scope**, because heat transfer to the air cannot be computed without them.

**Future coupling.** An engine/flight model may call this module later. Don't build any adapter for it now. Design the public API so that one could be added without changes to the physics: pure functions, structured results, smooth behaviour in the inputs, and warm starts (see "Robustness").

## Ground rules

1. **Plan before writing.** Phase 0 makes no code changes. No code until I approve the plan.
2. **Set the conventions once and follow them everywhere.** There is no existing codebase, so Phase 0 proposes the conventions (see below) and I approve them. After that, be consistent. Don't write a second version of something the project already has: gas properties, compressible-flow helpers, root-finding wrappers, result containers, caching, plotting helpers.
3. **Python only.** No Rust, Cython or C extensions. NumPy and SciPy are the core dependencies. **Any other dependency needs my approval** (for example CoolProp, Numba, OpenMC, h5py, pint, pydantic or a UI library). Put heavy or optional ones in an optional extra.
4. **Physics code is pure and deterministic.** No global state, no file I/O inside solvers and no plotting inside physics. `evaluate` is called many times inside `capability`, `size`, sweeps and (later) an engine loop, so it must be safe, fast, and return structured results rather than raise on physical outcomes such as choking.
5. **Never invent material data silently.** Every property value carries a `source` field. Unsourced placeholder values are allowed only if flagged `placeholder=True`, and every result that uses them must list them in its warnings.
6. **Stop at the end of every phase.** Make sure tests pass, then give me a short summary of what changed, the decisions you made and any open questions. Wait for me before starting the next phase. Use git from the start: initial commit on `main`, then one feature branch per phase.
7. Prefer clarity over cleverness. This code will be read by engineers checking the physics, so name variables after the physics (`T0_out`, `mdot`, `k_eff`) and put units in docstrings.

## Phase 0: plan (no code)

Read `docs/` fully. Then **propose**, for my approval:

- **Project setup:**
  - Python version, build backend and environment tool (default suggestion: Python ≥ 3.11, `pyproject.toml`, `src/` layout)
  - lint, format and type-check tooling (default suggestion: ruff, ruff format, mypy, pre-commit)
  - test framework and markers (default suggestion: pytest with `slow` and `openmc` markers; default run excludes both)
  - CI is optional; propose it but don't block on it
- **Conventions:**
  - units: default suggestion is plain SI floats/arrays with units in names or docstrings, **not** pint, for speed inside the solvers. Justify any alternative.
  - data containers: frozen dataclasses vs pydantic. Keep validation at the input boundary, not inside hot loops.
  - input/scenario file format (default suggestion: TOML via stdlib `tomllib`, so no new dependency) and the materials/cross-section file format (npz or HDF5)
  - error handling: what is an exception (invalid input, missing data) vs a result flag (choking, infeasibility, non-criticality)
  - warnings: collected into the result object, plus standard `logging`. No `print`.
  - docstring style (default suggestion: NumPy style)
- **Package layout:** modules for gas properties, materials, geometry, thermal-hydraulics, neutronics, coupling, modes, I/O and visualisation, with dependencies flowing one way (physics never imports I/O or plotting).
- **Public API:** signatures and data classes.
- **Dependencies:** core vs optional extras.
- **Entry points:** a small CLI that runs a scenario file and writes results, plus a Python API. Examples as scripts or notebooks.
- **Test plan.**
- **Deviations from this spec**, with reasons.

Wait for my approval.

## Interface contract

### Inputs

- **`CoreInlet`**: total pressure `p0` [Pa], total temperature `T0` [K], mass flow `mdot` [kg/s], gas composition (default dry air).
- **`Demand`**: **exactly one** of:
  - thermal power `P` [W], or
  - target exit total temperature `T0_out` [K]. Then P = ṁ·∫c_p(T)dT, using real c_p(T), not a constant.
- **`CoreDesign`**
  - **Outer shape:** `round | square | rectangular`, with dimensions D, side, or W × H; active length L.
  - **Coolant channels** are **cylindrical only**. Do not build an abstraction for other channel shapes.
    - channel diameter d and pitch p
    - lattice type `hex | square`
    - surface roughness
    - minimum web thickness between channels. This is a manufacturing limit: reject designs that violate it.
    - optional reserved non-channel border width
    - unfuelled channel lengths through the axial reflectors

    Channel count, void fraction, flow area and wetted perimeter are **derived**, not entered.
  - **Fuel element form:** the baseline is a monolithic ceramic block with axial channels, modelled as an equivalent-annulus unit cell (see theory doc §4.2). There is an optional coating layer on the channel wall (material id and thickness). If the fuel is a dispersion (fuel particles in a matrix), the material card gives the particle volume fraction and the code computes effective properties with a cited mixing rule (theory doc §4.2).
  - **Materials by id:**
    - fuel matrix, as composition plus enrichment, with an optional enrichment cap (for example below 20%).
      - Cross sections exist only for compositions and enrichments in the library. Tabulate a few enrichments and interpolate between them.
      - If a composition is missing, fail clearly and say which `tools/generate_xs.py` run is needed.
    - coating
    - radial and axial reflectors: material and thickness
    - structure
  - **Reactivity control:**
    - `n_drums` drums in the radial reflector: drum radius, absorber arc and absorber material, and a **common drum angle θ**. Convention: θ = 0° has the absorber facing the core (most negative reactivity), and θ = 180° has it facing out.
    - and/or rods: count, ring radius, insertion depth
  - Optional per-ring inlet orifice loss coefficients.
  - **Reflector and drum cooling:**
    - the fraction of ṁ routed through the reflector and drum cooling passages
    - the fraction of P deposited outside the fuel, as gamma and neutron heating in the reflector, drums and structure
- **`HotChannelFactors`**: engineering uncertainty factors on local power, channel flow, fuel conductivity and channel size. Default 1.0; I will set the values.
- **`Mission`** (optional): energy delivered over the mission [MW·day]. It is used to estimate the burnup reactivity loss that the hot excess reactivity must cover.
- **`Limits`**:
  - max fuel temperature and max coating temperature. Defaults come from the material cards and can be overridden.
  - max reflector temperature and max drum-absorber temperature
  - max thermal stress in the fuel, as a fraction of fracture strength
  - max local Mach
  - max core total-pressure loss Δp0/p0_in
  - min hot excess reactivity
  - min cold shutdown margin
- **`SolverSettings`**:
  - `fidelity` (`"fast"` | `"full"`)
  - mesh sizes
  - number of radial thermal-hydraulic rings
  - tolerances, max iterations, relaxation factor
  - optional `warm_start`: a previous `CoreResult` to start the iteration from

A **scenario file** holds all of the above in one file, so a run is fully reproducible from it.

### Outputs: `CoreResult`

- **Exit air:** p0, T0, p, T, ρ, V, Mach and ṁ, both per ring and mixed out.
  - The headline exit state is a **mixed-out average**, conserving mass, momentum and energy.
  - Also report the mass-averaged p0.
  - Also report the exit non-uniformity (per-ring T0, and max/mean).
- **Axial profiles**, per ring and for the hot channel:
  - temperatures: T_bulk, T_wall, T_fuel_max
  - flow: p, p0, Mach, V
  - heat transfer: Re, Nu, h, q''_wall
- **Fields:** power density q'''(r,z), flux per energy group, fuel temperature.
- **Neutronics:**
  - k_eff at cold-clean and at hot operating state
  - **drum angle for criticality** at this state
  - hot excess reactivity (drums fully out)
  - cold shutdown margin (drums fully in)
  - temperature reactivity coefficient
  - radial, axial and total peaking factors
  - fuel mass and fissile mass
  - neutron leakage current per group at the outer reflector surface, for a future shielding model
- **Structure and components:** peak thermal stress in the unit cell against its allowable value; peak reflector and drum temperatures.
- **Core thermal time constant:** stored heat divided by the heat-transfer conductance to the air. A future engine model would use it to judge whether quasi-steady coupling is valid.
- **Sensitivities** (optional, by finite difference, low priority):
  - of exit p0, exit T0 and peak fuel temperature with respect to ṁ, T0_in, p0_in and P;
  - one at a time with respect to the uncertain inputs: Nu ±20%, fuel conductivity, and the diffusion k bias.
- **Provenance:** code version (git hash), cross-section library id and version, the material card versions used, and the scenario inputs.
- **Margins:** for every limit, give `{value, limit, margin, location, binding}`. Also return a `feasible` flag and name the binding constraint.
- **Diagnostics:** converged flag, iteration count and residual history. Also return warnings for:
  - a correlation used outside its validity range
  - laminarisation risk
  - air hotter than 2000 K
  - placeholder data in use
  - diffusion-validity concerns
  - the equivalent-cylinder approximation being in use
- **Choking is a result, not an exception.** If any ring thermally chokes, return `choked=True` with its location and mark the design infeasible.

### Modes (public functions)

- `evaluate(inlet, demand, design, limits, settings) -> CoreResult`: the check mode.
- `capability(inlet, design, limits, settings) -> CapabilityResult`: finds P_max, the binding limit, and the CoreResult at P_max. Bracket P, then bisect.
- `size(envelope, design_bounds, limits, settings, objective="min_mass") -> SizingResult`:
  - `envelope` is a list of (inlet, demand) operating points, and every one of them must be feasible.
  - The design variables are a chosen subset of the CoreDesign fields with bounds.
  - Start with a coarse grid, then refine with a bounded optimiser from SciPy. Choking and infeasibility make the objective discontinuous, so explain how you handle that.
- `sweep(...)`: a two-variable design-space sweep with caching and progress reporting, used by the design-space map.
- **CLI:** run a scenario file in any mode and write results (CSV/HDF5 or npz, as agreed in Phase 0) plus a short text summary.

### Robustness

These matter for `capability`, `size` and sweeps now, and for any future engine coupling.
- Keep `evaluate` smooth in its inputs: no hard switches, and a fixed ring count and mesh within a run. Otherwise the outer solvers will chatter.
- Handle edge cases cleanly:
  - P = 0 gives an isothermal result;
  - ṁ → 0 is reported as infeasible, not a crash;
  - inputs outside the property ranges produce a warning.
- **Cache the neutronics.** Air is nearly transparent to neutrons, so flow changes the flux shape only through temperatures.
  - Reuse the last neutronics solution when the design is unchanged and temperatures have moved less than a set tolerance.
  - Warm-start the Picard loop from the previous result.

## Physics

Details and equations are in the theory doc.

### Air properties (built in this project)

- NASA 7-coefficient polynomials for c_p, h and s of the N₂/O₂/Ar/CO₂ mixture, with cited coefficient sources.
- Sutherland or Lemmon–Jacobsen fits for μ(T) and k(T), with cited sources.
- Valid range at least 200–2000 K; warn above 2000 K (dissociation is not modelled).
- Vectorised over arrays, since the channel ODEs call it at every step.
- CoolProp only as an optional reference in tests (needs approval), skipped when not installed.

### Thermal-hydraulics

- **Unit cell:** each channel plus its share of fuel is modelled as an equivalent annulus:
  - inner radius d/2, outer radius from the pitch by equal area
  - insulated outer boundary
  - locally uniform q'''

  Use the analytic peak-temperature solution, with k(T) handled by a Kirchhoff transform or fixed-point iteration. The coating is a series thermal resistance. **Peak fuel temperature sits at the cell boundary between channels.**
- **Thermal stress:** compute the analytic thermoelastic stress in the unit cell (plane strain) from the temperature profile, and compare it with the fracture strength.
- **Unfuelled channel lengths** through the axial reflectors are unheated apart from gamma heating, but they still add friction and Δp.
- **Channel flow:** 1D compressible flow with heat addition and friction. Use Shapiro influence-coefficient ODEs with local γ(T) and c_p(T), integrated with `scipy.integrate.solve_ivp`. Set a terminal event at M ≈ 0.99, which reports the ring as choked.
- **Heat transfer:**
  - Gnielinski with the Filonenko friction factor for Re ≥ 3000 (some sources use 2300 as the lower bound)
  - laminar Nu = 4.36 (uniform flux)
  - Gnielinski's linear blend across 2300–10⁴
  - gas property-ratio correction (T_b/T_w)^0.45
  - flag laminarisation risk from the acceleration parameter K_v and the heating parameter q⁺
- **Friction:** from the same correlation, or Colebrook when roughness is set, with a heated-gas correction. Add inlet contraction and exit expansion losses.
  - **Use one friction-factor convention throughout.** Filonenko and Colebrook give the Darcy factor; Gnielinski uses it as f_D/8; the Shapiro equations are usually written with the Fanning factor f_F = f_D/4. Name variables `f_darcy` / `f_fanning` explicitly and test the conversion.
- **Parallel channels:** split the core into N radial rings (default 6) plus one hot channel.
  - Every ring shares the inlet and exit plenum pressures, so **solve for the flow split that gives every ring the same Δp**.
  - Hot rings get less flow. Never assume uniform flow.
  - Per-ring orifice coefficients are optional.

### Neutronics

- **Method:** multigroup neutron diffusion with a finite-volume discretisation. Take the group count and structure from the cross-section library: 4–8 groups, with dedicated low-energy groups if the reflector moderates.
- **`fast` fidelity: 2D R-Z geometry.**
  - Non-round shapes use an equivalent-area cylinder, with a warning. Warn strongly when a rectangle's aspect ratio is above about 1.5.
  - Drums are smeared into a reflector ring whose cross sections blend between absorber-facing-core and absorber-facing-out, using an angle weight w(θ). The default is w(θ) = (1 − cos θ)/2 until it has been calibrated to OpenMC.
  - Rods are an axial region boundary set by insertion depth.
- **`full` fidelity (Phase 6, not now):** 3D Cartesian geometry with explicit drums and the true cross-section shape.
- **Boundary conditions:** Marshak vacuum condition (zero incoming partial current) at the outer reflector surfaces, and a symmetry condition on the axis.
- **Solution:**
  - power iteration on the fission source, using `scipy.sparse` matrices
  - factorise each group's matrix once (`splu`) and reuse the factorisation
  - converge k to 1e-6 and the fission source to 1e-5
  - inner iterations for upscatter only if the library has it
- **Cross sections:**
  - The library stores macroscopic multigroup cross sections **per pure material**, tabulated against temperature (and density where relevant), in the format agreed in Phase 0.
  - Region cross sections are built by volume-fraction mixing of fuel, coating, structure and void.
  - **Mix Σ_tr, then compute D = 1/(3Σ_tr).** Never average D directly.
  - Offer an optional axial-streaming correction to D for channelled regions (a Behrens-type correction).
- **Power:** q''' = P · κΣ_f φ / ∫κΣ_f φ dV. Add an optional fraction of the energy deposited outside the fuel, in the reflector and structure.
- **Critical search:** use Brent root-finding on the drum angle for k_hot = 1. If the core can't be made critical at any angle, return that as a result with the reason (not enough reactivity, or not enough shutdown margin). Do not raise an exception.
- **Cross-section sources:**
  - **3a:** analytic or textbook test sets, for solver verification only.
  - **3b:** an offline tool, `tools/generate_xs.py`, under an optional `openmc` extra. It uses `openmc.mgxs` to produce the library for each material card and the reflector. It needs the ENDF/B-VIII.0 HDF5 data: I will install that, so just document how. Never import OpenMC at runtime. The tool builds the OpenMC model directly from the same `CoreDesign` object, so the diffusion model and the Monte Carlo cross-check always describe identical geometry.

### Coupling (neutronics ↔ thermal-hydraulics)

- Use Picard iteration:
  1. Run neutronics with cross sections at the current temperatures.
  2. Compute q''' from the power shape.
  3. Run the thermal-hydraulics.
  4. Get the temperature fields.
  5. Update the cross sections: fuel temperature for Doppler, and thermal expansion for density.
  6. Repeat, with under-relaxation on the power shape.
- Converge on ‖Δq'''‖/‖q'''‖ < 1e-4 and |Δk| < 10 pcm.
- Decide whether the drum critical search goes inside or outside the Picard loop, and justify your choice.
- Report the temperature reactivity coefficient by finite difference.
- **Mesh mapping:** the neutronics mesh differs from the thermal-hydraulic rings and axial nodes.
  - Map power to the rings conservatively: ∫q''' dV must be preserved exactly, and tested.
  - Map temperatures back to the neutronics mesh by volume averaging.
- **Doppler temperature:** in each neutronics cell, use the volume-averaged fuel temperature of the unit-cell profile, not the peak.

## Phases

0. **Plan**, as above. No code.
1. **Project skeleton, data model, air properties and materials:**
   - repository scaffolding, tooling and the agreed conventions, with a passing empty test suite
   - the interface dataclasses and scenario-file loader/writer
   - the air-property model, with tests against tabulated reference values
   - a material-card schema covering:
     - thermal properties: k(T), c_p(T), ρ, α, E, ν, fracture strength, temperature limits
     - an oxidation-limit temperature
     - the cross-section library id
     - a `source` on every field
   - the material loader
   - 2–3 example cards, marked placeholder where unsourced
   - tests for the schema and the interpolation
   - the **reference design** used for regression tests and examples. I'll give you its values. If I haven't, propose one, label it illustrative, and ask me to confirm it.
2. **Thermal-hydraulics with a prescribed power shape**, J₀(2.405 r/R̃)·cos(π z/H̃) using extrapolated dimensions:
   1. a single channel
   2. multi-ring flow split
   3. the hot channel

   Pass the verification tests below, and get `evaluate` and the CLI working with the prescribed shape.
3. **Neutronics:** R-Z multigroup diffusion, cross-section mixing, drums and rods, critical search. 3a is verification against analytic results. 3b is the OpenMC cross-section tool plus one cross-check against full OpenMC for a reference design: report the pcm difference and the power-shape difference, and don't tune them away.
4. **Coupling and modes:** the Picard loop, feedback, `evaluate`, `capability`, `size` and `sweep`, and a regression test on a reference design stored as a data file.
5. **Visualisation** (see below).
6. **Later. Don't start without me.** Full-fidelity 3D Cartesian solver, point-kinetics transients with feedback, burnup estimate, an adapter for an external engine/flight model.

## Verification tests (minimum)

**Air properties**
- c_p, h, γ, μ and k match cited reference tables over the valid range, to a stated tolerance.
- h is consistent with ∫c_p dT.

**Thermal-hydraulics**
- Energy closure: |Σṁᵢ·Δh0ᵢ − P|/P < 1e-8.
- Rayleigh flow (no friction, constant γ): exit Mach and p0 ratio match analytic values to < 1e-4.
- Fanno flow (no heating): matches the analytic solution.
- Thermal choking is detected at the analytic critical heat input. For γ = 1.4 and M_in = 0.2, the T0 ratio limit is 5.76.
- Unit-cell conduction matches the analytic annulus solution.
- Gnielinski matches hand-computed points and is continuous across the transition blend.
- Darcy/Fanning conversion is applied consistently (a test that would catch a factor-of-4 error in Δp).
- Results don't change when ODE tolerances are tightened.
- Flow split: identical rings get identical flows; a hotter ring gets less flow; Δp is equal across rings within tolerance.

**Neutronics**
- One-group bare slab, cylinder and sphere: k matches the analytic buckling formula, with second-order mesh convergence shown.
- Two-group bare and reflected cases match analytic or semi-analytic results.
- Symmetry and positivity hold, and ∫q''' dV = P.
- Drum worth is monotonic in θ, and the critical search hits k = 1 within tolerance.

**Coupled**
- Converges on the reference design and is deterministic.
- A test case with negative feedback shows k falling as temperature rises.
- OpenMC cross-check, marked and skipped when OpenMC isn't installed.

**General**
- Power mapping between meshes conserves ∫q''' dV exactly.
- A warm start gives the same answer as a cold start.
- A scenario file round-trips (write → read → identical inputs) and a CLI run reproduces the Python API result.
- Slow tests and OpenMC tests are marked (`slow`, `openmc`) so the default test run stays fast.

## Performance

Aim for `evaluate(fidelity="fast")` under about 0.5 s for the reference design on a laptop. Profile it and report the timing. Vectorise first, and use Numba only with my approval. Design-space sweeps run in the background with caching and progress reporting, and never block the UI.

## Visualisation (Phase 5)

There is no existing UI stack. At the start of Phase 5, **stop and propose 2–3 options with their trade-offs** and wait for my choice. Options include Panel/HoloViz with PyVista or trame for 3D, Plotly Dash, or a FastAPI backend with a web front end. Static matplotlib figures for reports and tests may be added earlier if useful, behind an optional extra.

Views:
1. **Core cutaway:** radial and axial sections coloured by power density, fuel temperature or air temperature, with the drums drawn at their current angle.
2. **Axial profiles:** average rings against the hot channel, showing T_bulk, T_wall, T_fuel_max, Mach and p0. Draw the limit lines and mark the binding point.
3. **Neutron flux per group** on the R-Z mesh.
4. **Margin panel:** one bar per limit, coloured by margin, with the binding constraint highlighted.
5. **Drum worth curve:** k against θ, with the critical angle and shutdown margin marked.
6. **Design-space map:**
   - sweep two design variables (default: core diameter against channel diameter)
   - contour peak fuel temperature, Δp0/p0 and hot excess reactivity
   - shade the infeasible regions
   - mark the current design; clicking a point loads that design

Standards:
- every axis labelled with units, and units consistent throughout
- perceptually uniform colour maps (cividis or viridis), with diverging maps only for signed quantities, colour-blind safe
- works on light and dark backgrounds, no chart junk
- input controls grouped exactly as the `CoreDesign` data model, with invalid combinations prevented in the UI
- scenarios can be saved and loaded (the same scenario file format as the CLI)
- figures export as PNG/SVG, and results export in the agreed format

## Documentation

- Docstrings in the agreed style, with units on every physical argument.
- A top-level README covering: what the model does and its scope boundary, installation and extras, the API and CLI, assumptions and validity ranges, how to regenerate cross sections, and how to run the verification suite.
- A short `CONTRIBUTING.md` or `docs/conventions.md` recording the conventions agreed in Phase 0.
- If an implementation choice departs from `docs/reactor_modelling_theory.md`, update the doc in the same change.

## Out of scope

- engine cycle, inlet, compressor, nozzle and thrust (the inlet state is a given boundary condition)
- an engine/flight coupling adapter (Phase 6 at the earliest)
- shielding design
- detailed burnup and depletion
- structural finite-element analysis
- any non-Python compiled code
