# Future development

Options for work after Phase 6. None of this is started. Each item says what it would fix, what it
would cost and what to decide first. The phase notes (`docs/phases/`) hold the evidence behind each
item.

Status (December 2026):

* Phases 0-5 are done.
* Of the Phase 6 list in the spec, two items are done:
  * the diffusion-OpenMC gaps are reported with every coupled result, not calibrated;
  * the mission burnup estimate for missions of up to 48 h. Its OpenMC depletion check is not
    done (section 5).
* Left from that list: the full-fidelity 3D solver, point-kinetics transients and an engine/flight
  adapter.

## 1. Full-fidelity 3D solver (`fidelity="full"`)

The spec asks for 3D Cartesian geometry with explicit drums and the true cross-section shape. It
would sit beside the R-Z model as `fidelity="full"`, with the same constants, Picard coupling,
critical search and outputs.

### What it fixes and what it does not

| Problem | Fixed by the 3D solver alone? |
|---|---|
| Drums smeared into a ring with a blend weight w(θ) fitted to OpenMC | **Yes.** Each drum's B4C arc rotates explicitly, so the fitted curve goes away. |
| Square and rectangular cores modelled as an equal-area cylinder | **Yes.** |
| Total drum worth 25 % low (8 590 against 11 459 pcm) | **Probably not.** Phase 3 shows the cause is the constants, not the mesh: 160 radial cells give 8 458 pcm against 8 590 at 40. Explicit drums will move the number, in a direction not known in advance. |
| Edge power spike (peaking 1.82 against 2.73, local power up to 36 % low) | **No.** It comes from the region-averaged 8-group constants in the outer ~1 cm of fuel. |

**Decide first: is the goal closer agreement with OpenMC, or geometry the R-Z model cannot
represent?**
* For geometry, the solver alone is enough.
* For agreement, it needs one or more of the constant upgrades in section 2.

### Proposed build

* **Mesh.**
  * Structured Cartesian x-y-z, about 1 cm in x-y and 2 cm in z. For the reference design that is
    80 × 80 × 37, about 240 000 cells × 8 groups.
  * Each cell gets volume fractions of every material by sub-cell sampling of the true outline,
    drums and rods. Circles and arcs are then smeared only at the cell scale.
  * Same finite-volume operator as now (harmonic face coupling, Marshak vacuum), extended to six
    faces.
* **Symmetry.**
  * Full core first.
  * The 12 drums allow a quarter core with rotational periodic boundaries; only worth it if the
    runtime matters.
* **Linear solver.**
  * One `splu` per group, as now, is probably too much fill-in in 3D at 240 000 cells.
  * Preconditioned CG per group (the matrix is symmetric positive definite), warm-started from the
    previous outer iteration.
  * Try `pyamg` as preconditioner if allowed as a dependency, else incomplete Cholesky or Jacobi.
  * Coarse-mesh finite difference (CMFD) acceleration on the outer iteration if convergence is
    slow.
* **Coupling.**
  * Map power to the thermal-hydraulic rings by integrating over azimuth: conservative, tested like
    the R-Z mapping.
  * Map temperatures back by ring. Azimuthal temperature variation is not modelled. The rings are
    axisymmetric, so a strong azimuthal power tilt near a drum would be averaged out; report the
    azimuthal peaking so this is visible.
* **Cost.** Tens of seconds per `evaluate`, against about 3.7 s for R-Z. So the 3D solver is for
  single designs and checks, not for sweeps or design maps.

### Verification

* Bare cube and bare finite cylinder (on the Cartesian mesh): k against the analytic buckling
  formula, with mesh convergence shown.
* Round core without drums: 3D against R-Z, which should agree to the mesh error.
* Symmetry: each drum carries the same power share with every drum at the same angle.
* OpenMC: compare at 0°, 90° and 180° against the existing cross-check record
  (`data/reference/openmc_crosscheck.toml`); report the gap, do not tune it.

## 2. Better constants (the real cause of the OpenMC gaps)

These options apply to both the R-Z and the 3D solver.

| Option | Targets | Cost |
|---|---|---|
| (a) Finer fuel regions at the edge (0.5 cm rings) with their own tallied constants | edge spike | One OpenMC tally run; more regions in the library. Cheap. |
| (b) More groups in the thermal and epithermal range (8 → 12-16) | edge spike, BeO reflector return | New library; every eigenvalue solve gets proportionally slower. |
| (c) Transport-corrected constants for B4C (SPH factors, or blackness-theory boundary conditions at the absorber surface) | total drum worth | SPH: an iterative fit to an OpenMC reference per design. Blackness: analytic, but needs explicit drums (so the 3D solver). |
| (d) SP3 instead of diffusion | both, partly | New operator; about 2× the unknowns. |
| (e) Hot-channel factor on the edge row from the OpenMC peaking | edge spike (conservatism only) | Trivial, but it is a calibration. Rejected in Phase 6 for the total worth, so it would need a fresh decision. |

Already decided:
* The gaps are reported with every coupled result, not calibrated.
* Any of (a)-(d) would change the numbers in the cross-check record, so rerun
  `tools/crosscheck_openmc.py` afterwards.

## 3. Point-kinetics transients with feedback

* **Model.**
  * Point kinetics with 6 delayed-neutron groups.
  * Reactivity from the drum angle (the R-Z worth curve) plus temperature feedback. Use the
    whole-core and fuel-only temperature coefficients that the reactivity report already gives by
    finite difference.
  * Lumped fuel and air heat balances, using the core thermal time constant already computed.
* **Inputs.** Prescribed drum-angle or power-demand histories, e.g. a step or a ramp.
* **Outputs.** Power, k, fuel and exit temperatures against time.
* **New parts.** A `transient` mode, and a time-plot view on the site.
* **Size.** Medium.
* **Decide first:**
  * Is point kinetics enough, or is the power shape needed in time? Space-time kinetics would be a
    much larger job.
  * Which events matter: drum steps, inlet-flow changes, loss of flow?

## 4. Engine/flight adapter

* **Why it is small.** The API was built for it: pure functions, structured results, smooth
  behaviour in the inputs, warm starts.
* **What it adds.** A thin wrapper: inlet state and power demand in; exit state, Δp, margins and
  feasibility out. It caches warm starts between calls.
* **Size.** Small to medium.
* **When.** Only worth building once an engine model exists to define the interface. Point
  kinetics (section 3) would let it handle fast transients.

## 5. Burnup: OpenMC depletion check

The 48 h burnup estimate has not been checked against OpenMC depletion beyond a 1 h smoke run.

* **Tool.** `tools/deplete_check.py` is ready.
* **Suggested run.** `--hours 48 --particles 15000 --batches 80 --inactive 30`: one step, 3
  transport solves, about 3 h on 8 threads.
* **Compare.** End inventories first. k(t) only bounds the 17 pcm loss.
* **Details.** Phase 6 notes, "OpenMC depletion check".

## 6. Longer missions (burnup beyond 48 h)

The short chain is built for missions of up to 48 h, and longer missions are flagged.

* **What changes for days to weeks:**
  * Xe-135 reaches equilibrium (2-3 days).
  * Long-lived fission products, absent from the short chain, start to matter.
  * The flux shape drifts.
* **What it needs:**
  * A wider chain, or a lumped fission-product pseudo-nuclide.
  * A predictor-corrector over several flux updates.
  * Microscopic constants at more than one spectrum.
* **Out of scope.** The spec rules out detailed depletion.

## 7. OpenMC check of the flooded core

The water-ingress results are diffusion estimates with the dry core's fuel constants
(`docs/phases/phase7_notes.md`). Needed: water and the shaft in `OpenMCCoreModel`, a flooded
cross-check at 0° and 180°, and a flooded set of fuel constants. Do this before relying on any
design that looks subcritical by less than several thousand pcm.

## 8. Smaller items

* **Coupled `evaluate` runtime.** About 3.7 s against the spec's 0.5 s target; the prescribed-shape
  path meets it.
  * The coupled time is dominated by the 21 eigenvalue solves (Phase 4 notes, Performance).
  * Options: fewer solves (critical search warm-started inside Picard), or a cheaper solver per
    group.
* **Default profile charts.**
  * Add V, Re and h_conv to the site's default axial charts. They are now only in "add profile".
  * Velocity sets Re and so h. At constant mass flux G = ρV, h changes along the channel through
    the gas properties.
* **Recalibrate the drum curve** after any large change to the drums or reflector. The fitted w(θ)
  belongs to the reference design (`tools/drum_worth_curve.py`). The 3D solver would remove the need
  for it.
