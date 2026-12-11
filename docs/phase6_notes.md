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
