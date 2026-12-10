# Phase 3 notes: neutronics

Status: complete, awaiting review (2026-12-10).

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
  600/900/1200/1500 K and U-235 atom fractions 0.10/0.15/0.1975. It took 58 min on 8 threads.
* **Cross-check** (`reactorcore.montecarlo.crosscheck`, `tools/crosscheck_openmc.py`): diffusion
  against full continuous-energy OpenMC on the reference design. Results: `docs/phase3_crosscheck.md`.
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
   fraction is ≤ 0.5 (diffusion cannot treat pure void). Not yet in the OpenMC model.
4. **Library interpolation:** linear in √T (clamped with a warning outside the grid), linear in
   enrichment (an error outside it). Density changes are applied by the caller as ρ/ρ_ref.
5. **Constants:** one set per material for the whole core, flux-weighted in the full-core spectrum
   at the reference drum angle (90°). Transport cross section by the out-scatter approximation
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

## Results on the reference design

**The reference design cannot be made critical.** With the generated library the critical search
returns `insufficient_reactivity`: k = 0.818 with the drums in and 0.857 out (diffusion, fuel
1200 K). Full OpenMC agrees on the magnitude: k = 0.857 at θ = 90° and 900 K. The core holds about
150 kg of U-235 diluted by 39 % void, which is too little for a 0.5 m core with a 10 cm reflector.
D and L were specified, so the design has not been changed.

Design sensitivity (diffusion, constants from the reference spectrum, so indicative only; fuel
1200 K, reflectors 800 K; axial reflectors 0.8 × radial thickness):

| D [m] | reflector [m] | pitch [mm] | k drums in | k drums out |
|---:|---:|---:|---:|---:|
| 0.50 | 0.10 | 4.5 | 0.818 | 0.857 |
| 0.50 | 0.15 | 5.5 | 0.976 | 1.012 |
| 0.50 | 0.20 | 5.5 | 1.013 | 1.051 |
| 0.60 | 0.15 | 5.5 | 1.035 | 1.063 |
| 0.70 | 0.15 | 4.5 | 0.979 | 1.007 |

The drums are weak, about 3 000 to 5 600 pcm in total, so a design with enough excess reactivity
easily ends up unable to shut down (row 3). Within D = 0.5 m, a thicker reflector (15 cm) and a
larger pitch (5.5 mm, void fraction 0.27) meet both 1 % reactivity limits on paper. The
thermal-hydraulic consequences (less flow area, higher pressure drop) are not yet checked.

## Diffusion against OpenMC

Full table: `docs/phase3_crosscheck.md`; figure: `docs/figures/crosscheck_power.png`. Reference
design, every material at 900 K, OpenMC 50 000 particles × 250 active batches (±20 pcm).

| θ [°] | k OpenMC | k diffusion | Δρ [pcm] | power RMS / max diff | peaking OpenMC / diffusion |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.8327 | 0.8191 | −1 994 | 6.1 % / −25.5 % | 1.43 / 1.44 |
| 90 | 0.8582 | 0.8313 | −3 769 | 8.5 % / −32.3 % | 1.66 / 1.40 |
| 180 | 0.8843 | 0.8587 | −3 381 | 8.2 % / −31.0 % | 1.96 / 1.41 |

Drum worth (0° → 180°): OpenMC 7 008 pcm, diffusion 5 622 pcm (−20 %).

What this says:

* **Diffusion is pessimistic by 2 000 to 3 800 pcm.** Δρ is far above the OpenMC noise, so it is
  model error, as expected for a 0.5 m core with a 10 cm reflector where leakage dominates and
  diffusion theory is weakest.
* **The axial shape agrees to within about 1 %.** The radial shape is where it fails. OpenMC shows
  a sharp power spike in the outermost fuel ring (about 15 % above the diffusion value at θ = 90°,
  more at 180°). Neutrons that thermalise in the BeO reflector come back into the edge fuel. One
  constant set per material, weighted with the core-average spectrum, cannot reproduce that local
  softening, so diffusion misses the spike and under-predicts peaking by up to 0.55 with the drums
  out.
* **Drum worth is 20 % low in diffusion**, for the same reason (the B4C sees a softer flux than
  the smeared constants assume).
* The small ripple in the inner OpenMC points is the hex lattice aliasing on the annular tally
  bins (each ring holds a different solid fraction), not statistics (noise 0.3 %).

Likely causes, largest first: (1) spatially uniform constants (no edge or reflector-interface
spectrum), (2) diffusion leakage in an optically small core, (3) smeared drums and the
self-shielded B4C sector, (4) the out-scatter transport approximation and the Marshak boundary.
Per the spec these are reported, not tuned. A per-region (core interior / edge ring / reflector)
constant set from the same OpenMC run is the cheapest fix if a closer match is wanted.

**Consequence for the thermal-hydraulics:** with diffusion shapes, the hot channel sits in the
centre. In reality it is the outer fuel ring next to the reflector. Peak fuel temperature from
diffusion shapes is therefore non-conservative near the edge.

## Open questions

1. **Reference design:** which way to make it critical? Thicker reflector, larger pitch (less
   void), larger diameter, or more/larger drums for shutdown. Phase 4's design modes can search it
   once you choose what may change.
2. **Diffusion bias:** see the cross-check section. Accept and report it as model uncertainty
   (current approach, as the spec says), or invest in a correction (more groups, region-wise
   constants for reflector and drums, or an SPN/transport-corrected boundary treatment)?
3. **Rods in OpenMC** are not modelled yet; the reference design has none.
