# Phase 3 notes: neutronics

Status: 3a-3c complete, awaiting review (2026-12-10).

## What was built

* **3a, R-Z multigroup diffusion** (`reactorcore.neutronics`): finite-volume operator on a
  structured R-Z mesh (Marshak vacuum, zero-flux and reflective boundaries), power iteration with
  per-group sparse LU and Gauss-Seidel scattering sweeps, volume-fraction mixing of the
  per-material constants, a smeared layout of the design (fuel lattice, border, channelled axial
  reflectors, radial reflector, drums, rods), a Brent critical search on the drum angle, and power
  shapes normalised to the fuel power. Verified against analytic one- and two-group bare and
  reflected slabs, cylinders and spheres (second-order convergence shown).
* **3b, cross sections from OpenMC** (`reactorcore.montecarlo`, `tools/generate_xs.py`): an
  explicit OpenMC model of the same `CoreDesign` (all 10,651 channels in a hex lattice at the
  schematic's positions, coated void channels, SiC border, channelled BeO axial reflectors, 12 drums
  with a B4C sector rotated by θ). Per-material 8-group constants are tallied with `openmc.mgxs` in
  the full core. The bundled library `endfb80_8g` (ENDF/B-VIII.0, OpenMC 0.16.0) covers
  600/900/1200/1500 K and U-235 atom fractions 0.05/0.10/0.1975/0.25/0.30/0.50/0.70/0.93, with
  region-wise constants (3c). 32 OpenMC runs, 2 h 4 min on 8 threads.
* **Cross-check** (`reactorcore.montecarlo.crosscheck`, `tools/crosscheck_openmc.py`): diffusion
  against full continuous-energy OpenMC on the reference design. Results: `docs/phases/phase3_crosscheck.md`.
* **Material cards from published data** (`tools/build_material_cards.py`,
  `reactorcore.materials.correlations`): UN, UO2 (new; selectable as the fuel), SiC, BeO, B4C.
* **Schematic** of the design (`reactorcore.viz.schematic`, `docs/figures/reference_schematic.png`).

## Decisions made during the phase

1. **Smeared R-Z layout.** The border R_ch < r < R_core is structure material (no fuel, as in
   the thermal-hydraulics). Axial reflectors are channelled inside R_ch (reflector fraction 1 − void
   fraction).
2. **Drums** are smeared into two half-rings around the drum-centre circle: the absorber sits in the
   inner half at θ = 0° and the outer half at θ = 180°, blended with w(θ) = (1 − cos θ)/2. New
   design field `drums.absorber_thickness` (default 0.2 × drum radius).
3. **Rods** are smeared into a ring of ±r around their ring radius, widened until the rod-channel
   fraction is ≤ 0.5 (diffusion cannot treat pure void). In the OpenMC model (3c) each rod is an
   explicit hole through the full height: absorber from z = L − insertion depth up, void below.
4. **Library interpolation:** linear in √T (clamped with a warning outside the grid), linear in
   enrichment (an error outside it). Density changes are applied by the caller as ρ/ρ_ref.
5. **Constants:** region-wise since 3c (below), flux-weighted in the full-core spectrum at the
   reference drum angle (90°). Transport cross section by the out-scatter approximation
   (Σ_t − Σ_s1); P0 consistent nu-scatter matrix, so Be (n,2n) appears as scattering multiplicity.
   8 groups (20 MeV, 2.231 MeV, 821 keV, 111 keV, 9.119 keV, 335.5 eV, 4 eV, 0.625 eV, 1e-5 eV); the
   lowest three resolve the thermal tail from the BeO reflector.
6. **Enrichment is an atom fraction** (as the design defines it). The OpenMC fuel holds U-235 and
   U-238 only; OpenMC's built-in U-234 correlation is not valid at HALEU enrichment.
7. **S(α,β)** from the material cards (`thermal_scattering`): UN, UO2, SiC, BeO tables exist in
   ENDF/B-VIII.0 up to 1200 K. Above that the free-gas model is used.
8. **Channels are void** in both models (the gas density, a few kg/m³, is neglected).
9. **Diffusion mesh:** the default (about 40 radial cells over the core) is about 16 pcm from the
   Richardson-extrapolated value on the reference design.

## Phase 3c: region-wise constants, rods in OpenMC, reference design D

* **Region-wise constants.** Each material gets constants per region, tallied in that region of
  the OpenMC model: fuel in three rings (`fuel_0` interior, `fuel_1` 1.5-3.5 cm and `fuel_2` the
  outer 1.5 cm of the channelled radius), SiC in the border, BeO in the axial reflectors, the inner
  and outer radial reflector and the drum band, B4C in the drums and rods. Keys are
  `material@region`; the plain material table (the flux-weighted merge of its regions) remains as
  a fallback. The diffusion layout carries the same regions.
* **Rods in OpenMC** (decision 3).
* **Reference design, option D (your choice).** The 3b design (19.75 %, 10 cm reflector) could
  not be made critical: OpenMC k = 0.83-0.88. Design D: 25 % enrichment, 15 cm radial and 12/12 cm axial
  BeO, 6 cm drums. Enrichment is a free study variable with no grade cap.

OpenMC k at θ = 90° against enrichment, every material at 900 K (library runs, ±70 pcm):

| enrichment | 5 % | 10 % | 19.75 % | 25 % | 30 % | 50 % | 70 % | 93 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| k | 0.493 | 0.667 | 0.899 | 0.992 | 1.069 | 1.297 | 1.451 | 1.579 |

At 25 %, heating every material from 600 K to 1500 K costs 411 pcm in OpenMC (k 0.9949 → 0.9908),
about −0.46 pcm/K. This is consistent with the coupled diffusion's −0.40 pcm/K (Phase 4).

## Diffusion against OpenMC (reference design D)

Full table: `docs/phases/phase3_crosscheck.md`; figure: `docs/figures/crosscheck_power.png`. Every
material at 900 K, OpenMC 50 000 particles × 250 active batches (±21-24 pcm). The 3b numbers (old
design, one constant set per material) are in brackets.

| θ [°] | k OpenMC | k diffusion | Δρ [pcm] | power RMS / max diff | peaking OpenMC / diffusion |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.9392 | 0.9283 | −1 251 (−1 994) | 4.4 % / −22.4 % | 1.38 / 1.38 |
| 90 | 0.9929 | 0.9454 | −5 065 (−3 769) | 10.7 % / −42.9 % | 1.89 / 1.33 |
| 180 | 1.0525 | 1.0088 | −4 119 (−3 381) | 9.4 % / −36.4 % | 2.73 / 1.82 |

Drum worth (0° → 180°): OpenMC 11 458 pcm, diffusion 8 590 pcm (−25 %).

What this says:

* **With the drums in, region-wise constants work.** The gap fell from about 2 000 to 1 250 pcm,
  and the peaking and the shape agree (RMS 4.4 %).
* **With the drums turned out, the gap grew,** to 4 000-5 000 pcm. Two effects, both about the BeO
  reflector returning slow neutrons into the edge fuel:
  * **Edge spike.** OpenMC has a sharp power spike in the outermost centimetre of fuel, about 1.6×
    the mid-core value at θ = 90° and stronger at 180°. The thicker BeO of design D returns more
    thermalised neutrons than the 10 cm reflector did. The diffusion edge ring now shows an
    upturn, but a 1.5 cm region with 8-group constants cannot resolve a spike that is about 1 cm
    wide. Peaking is under-predicted by 0.6-0.9 with the drums out.
  * **Drum worth curve.** OpenMC gains 5 370 pcm from 0° to 90°, half its total worth, so its
    curve follows the cosine shape (1 − cos θ)/2 closely. Diffusion gains only 1 700 pcm there.
    The smeared absorber is far more effective in the inner half-ring than in the outer one, so
    the linear blend between them puts too little of the worth in the first half-turn. Fixed by
    the calibrated weight curve (below).
* **The axial shape agrees** within about 1 % except in the end centimetre next to each axial
  reflector, where OpenMC also spikes.

Per the spec these are reported, not tuned. Options are in the open questions.

**Consequence for the thermal-hydraulics:** the hot channel is the outer fuel row next to the
reflector, and diffusion under-predicts its power by up to 40 % with the drums out. Peak fuel
temperatures from diffusion shapes are non-conservative at the edge.

## Drum weight curve (after Phase 4)

`drums.weight_curve` tabulates the blend weight w(θ) of the smeared drums (monotone cubic
interpolation). `tools/drum_worth_curve.py` calibrates it. It runs OpenMC at 30°, 60°, 120° and
150° (20 000 × 100 active batches, ±60 pcm) and reuses the cross-check's 0°, 90° and 180°. For
each angle it then finds the w at which diffusion has OpenMC's fraction of the total worth. This
is a calibration to OpenMC, and it fixes only the shape: the end points, and so the total worth,
excess reactivity and shutdown margin, are unchanged.

| θ [°] | 0 | 30 | 60 | 90 | 120 | 150 | 180 |
|---|---:|---:|---:|---:|---:|---:|---:|
| k OpenMC | 0.9392 | 0.9467 | 0.9668 | 0.9929 | 1.0208 | 1.0436 | 1.0525 |
| worth fraction OpenMC | 0 | 0.07 | 0.27 | 0.50 | 0.74 | 0.93 | 1 |
| worth fraction diffusion, cosine blend | 0 | 0.02 | 0.10 | 0.23 | 0.42 | 0.68 | 1 |
| w fitted (cosine: 0, 0.07, 0.25, 0.5, 0.75, 0.93, 1) | 0 | 0.191 | 0.562 | 0.827 | 0.958 | 0.995 | 1 |
| Δρ diffusion − OpenMC with the curve [pcm] | −1 250 | −1 460 | −2 011 | −2 692 | −3 380 | −3 911 | −4 119 |

The error now grows smoothly with θ (it was −5 065 pcm at 90°): what is left is the 25 % low total
worth and the edge spike. The curve belongs to this design: recalibrate it after changing the
drums or the reflector a lot.

## Open questions

1. **Total drum worth** is 25 % low in diffusion even with the curve. Decided (Phase 6): not
   calibrated. The gap is reported with every coupled result instead (`model_uncertainty`
   warnings from `data/reference/openmc_crosscheck.toml`, shown on the site's Overview and Drum
   worth tabs). A finer mesh does not close it (160 radial cells: 8 458 pcm against 8 590 at 40), so
   it comes from the region-averaged 8-group constants, the same cause as the edge spike.
2. **Edge spike.** Options: (a) more fuel regions near the edge (0.5 cm rings), (b) more groups in
   the thermal and epithermal range, (c) a hot-channel factor on the edge row from the OpenMC
   peaking, (d) accept and report it as model uncertainty. Decided: (d), reported with every
   coupled result as a `model_uncertainty` warning.
3. **Reference design D** has about 5 % excess reactivity in OpenMC (drums out, 900 K). Diffusion
   gives 0.9 % (k = 1.009), so checks against the 1 % excess limit are pessimistic in diffusion
   by about the cross-check gap.
