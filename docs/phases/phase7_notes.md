# Phase 7 notes: water ingress and a central shaft

## Central shaft

`[design.shaft]` puts a solid shaft on the axis, through the core and both axial reflectors.

* It replaces fuel and channels. The fuelled core becomes an annulus R_shaft < r < R_ch: channel
  count, flow split, equal-area rings, fuel mass, power shape and the R-Z mesh all follow.
* Default material: `in718` (nickel alloy 718). Its density, conductivity, heat capacity and
  temperature limit are placeholders.
* **Not modelled:** the shaft's own heating and cooling, a clearance gap, a liner, a hollow bore,
  stress. The shaft takes the wall temperature of the innermost channels, and a warning compares that
  with the material's limit.
* The OpenMC model refuses a design with a shaft.

Reference design with an `in718` shaft (12 MW, 40 kg/s):

| Shaft | Hot excess [pcm] | Cold shutdown margin [pcm] | Peak fuel [K] |
|---|---|---|---|
| none | 862 | 7 578 | 1315 |
| 2 cm | 759 | 7 724 | 1325 |
| 4 cm | 459 | 8 151 | 1353 |
| 6 cm | -31 | 8 848 | 1397 |
| 10 cm | -1 567 (cannot reach k = 1) | 11 037 | 1404 |

The channel wall next to the shaft reaches 1050-1080 K, above the 920 K placeholder limit of the
alloy, so a real shaft would need its own cooling.

## Water ingress

`--mode flood`, or the "Water ingress" tab. Method: module docstring of
`src/reactorcore/modes/flood.py`.

Reference design, all channels flooded and the reactor standing in water:

| Controls | k dry | k flooded | Verdict |
|---|---|---|---|
| drums out | 1.013 | 1.346 | critical |
| drums in | 0.930 | 1.309 | critical |

* **The drums cannot hold the flooded core.** It passes k = 1 with the drums in well before the
  channels are a quarter full (k = 1.085 at 25 %).
* Water moderates the neutrons inside the core, so fewer reach the drums: total drum worth falls
  from about 8 800 to 2 100 pcm.
* B4C rods help but did not hold it in any case tried, fully inserted with the drums in:
  6 × 2 cm rods k = 1.27; 18 × 2.5 cm k = 1.19; 36 × 3 cm k = 1.07 (default mesh). The larger sets
  also leave the dry core short of reactivity, because their empty channels displace fuel.

### How far to trust it

The flooded k is an estimate. It has **not** been checked against OpenMC.

* **Fuel constants.** They were generated in the dry core's fast spectrum, at 600 K or hotter. This
  is the largest error. Changing them by hand for the flooded core with the drums in (k = 1.308 on a
  coarse mesh):

  | Change | k |
  |---|---|
  | all fuel absorption below 335 eV × 0.6 / × 1.8 | 1.341 / 1.271 |
  | capture below 335 eV × 1.5 / × 2 | 1.184 / 1.091 |
  | water constants × 0.85 / × 1.15 | 1.272 / 1.341 |

  None makes the core subcritical, so the verdict on the drums stands. A design within several
  thousand pcm of k = 1 cannot be judged with this model.
* **Rods.** Smeared, with Wigner self-shielding of the absorber. Without it, smeared rods look much
  stronger in a thermal spectrum than they are.
* **Water.** Full density at 293.6 K, spread evenly. A core flooded to a level is not modelled.

### Constants for water and the alloy

`tools/build_extra_xs.py` builds them from the ENDF/B-VIII.0 files that the OpenMC library used, and
writes `data/xs/endfb80_8g_extra`. Checks:

* BeO and SiC rebuilt the same way (`--check`): Σ_tr within 4 % of OpenMC, 9 % in BeO's second group.
  Slowing-down between groups differs more (up to about a factor of 2-3 in the epithermal groups),
  because the spectrum inside each group is assumed, not computed.
* Water: age from fission to 4 eV 29.7 cm² (measured, to 1.46 eV: about 27). Thermal D 0.19 cm
  (measured 0.16), because hydrogen scatters as a free proton; diffusion length 3.4 cm (measured 2.8).

### Next step

Run the flooded core in OpenMC. It needs Linux (WSL on Windows), the water and shaft added to
`OpenMCCoreModel`, and fuel constants generated in the flooded spectrum.
