# Phase 6 notes

## Model limits reported, not calibrated

Decision: the remaining diffusion-OpenMC gaps are reported, not tuned away. Every coupled result
carries two `model_uncertainty` warnings built from the Phase 3c cross-check record
(`src/reactorcore/data/reference/openmc_crosscheck.toml`, read by
`reactorcore.neutronics.uncertainty.CrossCheckRecord`):

1. **Reactivity.** Diffusion is 1 250 pcm low with the drums in and 4 119 pcm low with them out.
   The total drum worth is 25 % low (8 590 against 11 459 pcm). So excess reactivity is
   pessimistic and the shutdown margin optimistic, each by about that much.
2. **Edge spike.** Region-averaged 8-group constants do not resolve the ~1 cm power spike in the
   outer fuel row next to the BeO reflector. Peaking with the drums out is 1.82 against 2.73, and
   local power is up to 36 % low. So the hot-channel fuel temperature is non-conservative.

A finer mesh does not change this: 160 radial cells give 8 458 pcm of worth against 8 590 at 40.
The cause is the constants.

The site shows these warnings in a "Model limits" box on the Overview and Drum worth tabs. It also
flags the tiles they qualify: peak fuel temperature, excess reactivity and shutdown margin.
`summary.txt` lists them with the other warnings.

The numbers belong to the reference design. Other designs have not been cross-checked, so the
reference numbers only indicate how large the gaps are likely to be.

The drum weight curve (Phase 3 notes) stays. It fixes only the shape of the worth curve, and with
it the critical angle, not its end points.

## Mission burnup (missions up to 48 h)

Replaces the placeholder allowance (0.5 × 1.2 g/MWd × E / M_fissile). The mission is still given
as energy (`[mission] energy_MWd`, per the spec). It runs at full power, so it lasts E / P. The
reference mission is now 24 MWd, which is 48 h at 12 MW.

### Method

1. **Short chain** (`data/depletion/short_chain_endfb80.toml`, written by
   `tools/build_short_chain.py`):
   * Source: the ENDF/B-VIII.0 fast-spectrum depletion chain from openmc.org/data (downloaded by
     `tools/get_nuclear_data.sh`).
   * Tracked nuclides: U-235; U-238 → U-239 → Np-239 → Pu-239; I-135 → Xe-135; Nd-149 → Pm-149
     → Sm-149.
   * Untracked precursors with half-lives under 30 min are folded into effective fission yields
     (500 keV yield sets), and decay branches through short-lived states are folded the same way
     (e.g. I-135 → Xe-135m → Xe-135).
   * Check: no untracked nuclide with a half-life between 30 min and 48 h feeds a tracked one.
2. **Microscopic constants** (`data/xs/endfb80_8g_micro.npz`, written by
   `tools/generate_micro_xs.py`):
   * One OpenMC run of the explicit reference design: 900 K, drums at 90°, 50 000 × 250 batches,
     k = 0.99309 ± 25 pcm.
   * The tracked nuclides sit in the fuel at trace density.
   * Tallied per fuel region and per nuclide: 8-group σ_a, σ_f and νσ_f.
3. **Depletion** (`reactorcore.depletion`):
   * Start from the coupled state's group flux, scaled to the mission power by κΣ_f.
   * For each fuel cell, collapse the constants to one group with that flux.
   * Solve the Bateman equations for every cell at once, using a batched [13/13] Padé matrix
     exponential (Higham 2005), checked against SciPy.
4. **Reactivity:**
   * At each time, re-solve k at the hot critical drum angle and temperatures, with
     ΔΣ_a = Σ ΔN_i σ_a,i and Δ(νΣ_f) = Σ ΔN_i νσ_f,i added to the fuel cells.
   * The allowance is the largest loss, −min Δρ(t). It raises the excess-reactivity limit.
   * At the end of the mission, each group of nuclides is also re-solved alone, to give the
     breakdown.

The cost is 5 extra eigenvalue solves plus 4 for the breakdown, about 1.3 s, and only for
scenarios with a mission.

### Reference design (48 h at 12 MW, hot critical state)

| t [h] | 0 | 12 | 24 | 36 | 48 |
|---|---:|---:|---:|---:|---:|
| Δρ [pcm] | 0 | −5.4 | −10.9 | −14.8 | −17.4 |

Breakdown at 48 h:

| Nuclides | Δρ [pcm] |
|---|---:|
| I-135 / Xe-135 | −10.3 |
| U-235 burned | −6.9 |
| U-239, Np-239, Pu-239 | −0.03 |
| Nd / Pm / Sm-149 | −0.14 |

Inventories:

* U-235 consumed: 28.7 g, which is **1.198 g/MWd**. The usual figure is about 1.2 g/MWd (fission
  plus capture). Nothing is tuned to it.
* At the end: Xe-135 0.25 g, I-135 0.19 g, Np-239 6.0 g, Pu-239 1.9 g, Sm-149 0.04 g.

The allowance is 17 pcm. The placeholder gave 8.4 pcm for the same 24 MWd (0.5 × 1.2 g/MWd ×
24 MWd / 171 kg). It counted only fissile loss, at an assumed sensitivity, and missed Xe-135,
which carries most of the loss.

Over 48 h, burnup is small next to the reactivity limits. Xe-135 alone is still building up at
48 h: its equilibrium is reached after about 2-3 days.

### Approximations

* **Constant flux over the mission.** The fissile inventory changes by 0.02 %.
* **One spectrum for the microscopic constants:** reference design, 900 K, drums at 90°. Each
  fuel region has its own constants, and the mission uses the hot critical state's flux.
* **Fission products outside the chain are not counted.** Over 48 h in a fast spectrum, their
  absorption is small. Not yet checked against OpenMC depletion (below).
* **Missions longer than 48 h** are computed but flagged: long-lived fission products are missing.

### OpenMC depletion check: not done

* **Tool.** `tools/deplete_check.py` runs OpenMC depletion on the same design:
  * `CoupledOperator` and the CECM integrator, with the full ENDF/B-VIII.0 fast chain (3 820
    nuclides);
  * fuel region volumes taken from the diffusion layout.
  * It compares the end inventories with `reactorcore` and gives k(t) with its error bars.
* **Smoke run only.** 1 h with tiny statistics, so indicative only:
  * Inventories agree within 2-4 %.
  * Exception: Xe-135, which is 26 % high at 1 h. Folding Xe-135m into an instantaneous decay
    makes Xe-135 appear sooner; the effect fades as Xe-135 builds up.
* **Full run stopped by choice.** 48 h in three steps, 15 000 × 120 batches. Each batch takes
  about 43 s on 8 threads, because every nuclide of the chain is tallied in every fuel region.
  That is about 10 h in total. Left as a future option (`docs/future_development.md`).
* **Recommended setup.** One 48 h step: 3 transport solves, about 3-4 h. It matches the
  constant-flux model directly.
* **Main comparison.** End inventories (U-235, Xe-135, Np-239, Pu-239). The 17 pcm reactivity
  change is below the Monte Carlo resolution (about ±25 pcm), so k(t) can only bound it.

