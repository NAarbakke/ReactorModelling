# Modelling an air-cooled fast reactor core: theory, ideas and lessons

This document is the physics reference for the reactor core module. It explains what the model computes and why, the equations it uses, and the lessons that shape the design. It assumes an engineering background in thermodynamics and compressible flow, but no nuclear background.

**Scope.** The model is the steady-state reactor core of an open-cycle air-breathing system. The engine module supplies the air state at the core inlet: p0, T0, ṁ and composition. This module returns:
- the air state at the core exit,
- the temperatures in the fuel and air,
- whether and how the core stays critical,
- the margin to every limit.

The engine cycle, inlet, nozzle and thrust live elsewhere.

**Contents**
1. The big picture: what sets what
2. Fast vs thermal, and why "fast" is a consequence
3. Neutronics
4. Thermal-hydraulics
5. Coupling neutronics and thermal-hydraulics
6. Limits and margins
7. Operating the reactor: power, control and throttling
8. Air-specific issues
9. Fidelity ladder, verification and validation
10. Glossary
11. Further reading

---

## 1. The big picture: what sets what

### 1.1 Exit temperature is just an energy balance

$$P = \dot m \int_{T_{0,in}}^{T_{0,out}} c_p(T)\,dT \;\approx\; \dot m\,\bar c_p\,(T_{0,out}-T_{0,in})$$

The core geometry does not appear in this equation. For a given ṁ and inlet state, the exit total temperature depends only on the thermal power P.

Geometry instead decides **what it costs to deliver that heat**:
- how hot the fuel must get to push P into the air,
- how much total pressure the air loses,
- whether the flow chokes,
- whether the core can be critical with enough margin to control it.

Those are the real design questions.

### 1.2 Power is a control variable, not a property of the reactor

A critical reactor has no natural power level. k_eff = 1 means each generation of neutrons exactly replaces itself, and that is equally true at 1 W or 1 GW. Mathematically, the neutron balance is an eigenvalue problem: it fixes the **shape** of the neutron flux but not its **amplitude**.

To change power, the control drums are rotated so that k is slightly above 1. Power rises, and the drums are then returned to k = 1 at the new level. Reducing power works the same way with k slightly below 1.

So the model takes P (or a target T0_out, from which P follows) as an input. The reactor's design determines:
- **P_max**: the highest power reachable before the first limit is hit (fuel temperature, coating temperature, choking, or running out of control reactivity), at the given inlet conditions;
- the drum angle needed to hold criticality at the requested P.

An analogy is an electric heater whose dial goes up forever. Any wattage can be set. The question is whether the element melts at that setting.

Because P_max depends on ṁ and inlet temperature, a reactor's capability is a **map over the operating envelope**, not a single number.

### 1.3 The central trade: coolant channels against criticality

Let ε be the coolant void fraction, the fraction of the core cross-section that is open channel.

- **More channels (higher ε):** more heat-transfer area and more flow area. That means a lower fuel temperature, a lower Mach number, and less total-pressure loss.
- **But** the channels dilute the fuel. For an idealised homogenised bare core, every neutron length scale goes as 1/density. So with homogenised density ρ_h = (1 − ε)ρ_fuel:
  - critical radius ∝ 1/(1 − ε)
  - core volume ∝ 1/(1 − ε)³
  - fuel mass ∝ 1/(1 − ε)²

  For example, raising ε from 0.3 to 0.5 multiplies core volume by about 2.7 and fuel mass by about 2.0. A reflector softens these numbers but does not remove the trend.
- A bigger core needs a bigger reflector and a bigger radiation shield. In aircraft studies the shield is often the dominant mass.
- **Enrichment is the other lever.** Higher enrichment shrinks the core. But enrichment may be capped (for example below 20%), and a small, heavily channelled core may not reach criticality under that cap at all.

So the design problem is to find the **smallest, densest core that still meets the thermal-hydraulic limits** across the envelope. The design-space map, with core size on one axis, channel size on the other, and the feasible region shaded, exists to show this trade.

---

## 2. Fast vs thermal, and why "fast" is a consequence

Neutrons are born from fission at about 2 MeV. A **thermal** reactor slows them to about 0.025 eV with a moderator: light nuclei such as H, Be, C, BeO or graphite. Slow neutrons are far more likely to cause fission in U-235. A **fast** reactor has no moderator, so most fissions are caused by neutrons above roughly 0.1 MeV.

The spectrum is not a setting. **It follows from the materials in the core.**
- A fast core is dense fissile fuel (for example UO₂, UN or UC at high enrichment) plus refractory structure, with no light elements.
- The historical Pluto ramjet reactor (Tory II-C) used BeO–UO₂ ceramic fuel elements (UCRL-7036). BeO is a moderator, so that core's spectrum was far from fast. The same is true of most 1950s aircraft reactors.
- Even a BeO or graphite **reflector** around a fast core sends slowed-down neutrons back into the outer fuel. They cause a **power spike at the core periphery**, so the outer ring can become the hot channel. The group structure must resolve these low-energy neutrons, and the thermal-hydraulic model must resolve the outer ring.

Consequences of a fast core:
- It is compact but needs a high fissile inventory and high enrichment.
- The Doppler feedback is weak, especially when there is little U-238, so thermal expansion dominates feedback.
- The neutron generation time is short (roughly 10⁻⁷–10⁻⁶ s).
- With plutonium fuel the delayed-neutron fraction is small, so the reactor is less forgiving to control.
- Fission-product poisoning (Xe-135, Sm-149) is negligible in a hard fast spectrum. It becomes significant if the spectrum softens, for example with a moderating matrix or reflector. It then constrains restarts after shutdown and power changes.

---

## 3. Neutronics

### 3.1 Multiplication and reactivity

- k_eff = (neutrons in generation n+1) / (neutrons in generation n).
- Reactivity is ρ = (k − 1)/k. It is often quoted in **pcm** (10⁻⁵), or in **dollars**, which is ρ/β where β is the delayed-neutron fraction.
- k = 1 is critical, k > 1 supercritical, and k < 1 subcritical.

### 3.2 Cross sections

- The **microscopic cross section** σ is the effective target area of one nucleus for a given reaction, in barns (1 b = 10⁻²⁴ cm²). It depends strongly on neutron energy and has sharp **resonances**.
- The **macroscopic cross section** is Σ = Nσ, where N is number density, in units of 1/cm. The mean free path is 1/Σ, and the reaction rate density is Σφ, where φ is the neutron flux.
- Raising the temperature broadens the resonances, which is **Doppler broadening**. This changes absorption and is the main prompt feedback in thermal and low-enriched cores.
- The raw data comes from evaluated nuclear data libraries (ENDF/B-VIII.0). Monte Carlo codes use it at continuous energy. Deterministic codes need it averaged into energy groups.

### 3.3 From transport to diffusion

The exact neutron balance is the **Boltzmann transport equation**. It tracks neutrons in space, energy and direction: a 6-D phase space plus time. There are two families of methods for solving it:

- **Monte Carlo** (OpenMC, Serpent, MCNP) simulates huge numbers of individual neutron histories, sampling each collision from the nuclear data. It is the reference for accuracy, but it takes seconds to hours per solution and the answers carry statistical noise. Think of it as ray tracing for neutrons.
- **Deterministic** methods discretise phase space. The simplest is **diffusion theory**.

Diffusion assumes the flux is nearly the same in every direction. Then net neutron current follows **Fick's law**:

$$\mathbf J = -D\,\nabla\phi, \qquad D = \frac{1}{3\Sigma_{tr}}, \qquad \Sigma_{tr} = \Sigma_t - \bar\mu_0\Sigma_s,\;\; \bar\mu_0 \approx \tfrac{2}{3A}$$

The result is **mathematically the same as steady heat conduction with sources and sinks**:

| Heat conduction | Neutron diffusion |
|---|---|
| temperature T | scalar flux φ |
| conductivity k | diffusion coefficient D |
| volumetric heat source | fission neutron source |
| volumetric sink | absorption |
| heat lost through boundary | leakage |
| — | eigenvalue k_eff (the factor by which fission production must be divided to balance) |

**Multigroup diffusion.** Neutron energies are split into G groups. Group g loses neutrons by leakage and by removal (absorption, plus scattering out of the group). It gains them by scattering in from other groups and from fission:

$$-\nabla\!\cdot\!D_g\nabla\phi_g + \Sigma_{r,g}\,\phi_g \;=\; \sum_{g'\neq g}\Sigma_{s,g'\to g}\,\phi_{g'} \;+\; \frac{\chi_g}{k}\sum_{g'}\nu\Sigma_{f,g'}\,\phi_{g'}$$

Here χ_g is the fraction of fission neutrons born in group g, and ν is the number of neutrons released per fission.

**One-group bare-core check.** This analytic result is the first verification test:

$$k = \frac{\nu\Sigma_f}{\Sigma_a + D B^2}$$

The **geometric buckling** B² is:
- (π/H̃)² for a slab,
- (π/R̃)² for a sphere,
- (2.405/R̃)² + (π/H̃)² for a finite cylinder.

Here R̃ and H̃ are extrapolated dimensions (see the boundary conditions below). The leakage term DB² makes it obvious why small cores leak more.

**Solving it: power iteration.**
1. Guess φ and k.
2. Compute the fission source S = Σ_g νΣ_f,g φ_g.
3. Solve the group equations in turn, highest energy first, with the source held fixed. Iterate if there is upscatter.
4. Update k_new = k_old · ∫S_new / ∫S_old.
5. Repeat until k and S converge.

Factorise each group's sparse matrix once and reuse it.

**Discretisation.** Use cell-centred finite volumes. Take D at cell interfaces as the harmonic mean, which keeps the current continuous across material boundaries, like conductivity at a material interface.

**Boundary conditions.**
- At a free (vacuum) surface no neutrons come back. The Marshak condition sets the incoming partial current to zero: φ/4 + (D/2)∂φ/∂n = 0. That is equivalent to the flux extrapolating to zero a distance 2D beyond the surface. Exact transport gives 0.71 λ_tr ≈ 2.13D.
- On a symmetry plane or the axis, ∂φ/∂n = 0.

### 3.4 Where diffusion fails, and why that matters here

Diffusion is least accurate in exactly the situations that describe a small air-cooled fast core:
- within a few mean free paths of a **vacuum boundary**;
- near **strong absorbers** such as B₄C drum faces;
- in **voids and channels**, where neutrons stream axially without colliding;
- in **small, leaky cores** only a few to ten mean free paths across (fast mean free paths are several cm).

Errors of order 1% in k (about 1000 pcm), and noticeable errors in power shape, are possible. There are four remedies, in order of effort:
1. Generate the group cross sections with Monte Carlo for this geometry, so the homogenisation captures most of the heterogeneity.
2. Correct the diffusion coefficients for streaming: an axial D enhancement in channelled regions (Behrens-type).
3. Calibrate a reference design against full Monte Carlo, and report the k bias and the power-shape error rather than hiding them.
4. For the high-fidelity tier, move to a transport method: SP_N, S_N or MOC. OpenMC's random-ray solver is one option.

### 3.5 Homogenisation and mixing

A design tool cannot mesh every channel, so each region is **homogenised**:
- Macroscopic cross sections are volume-fraction-weighted mixtures of fuel, coating, structure and void. The flux-weighted mixture is more accurate; the volume-weighted one is acceptable in a fast spectrum, where self-shielding heterogeneity is milder.
- **Mix Σ_tr, then compute D = 1/(3Σ_tr).** Do not average D directly: D is a reciprocal quantity and averaging it is wrong.
- Axial channels make the axial D larger than the radial D (streaming). Some codes model this as anisotropic diffusion.

### 3.6 Where the cross sections come from: the OpenMC pipeline

1. Build the unit cell, or better, a full-core model in OpenMC with continuous-energy ENDF/B-VIII.0 data.
2. Tally group-wise reaction rates per region with `openmc.mgxs` on the chosen group structure. Do this at several fuel temperatures (and densities, for expansion).
3. Store the tables per material and temperature. The diffusion solver interpolates and mixes them at run time.
4. Validate: compare diffusion against full OpenMC for k, the power map and the drum worth curve on a reference design.

**Group structure.** For a hard fast core, 4–8 groups spanning roughly 20 MeV down to around 1 keV may be enough. If the reflector moderates, add groups down to thermal energies so that the neutrons returning from the reflector are represented.

**Why not run OpenMC interactively?** Its run time (seconds to minutes) and statistical noise rule out live sliders and gradient-based optimisation. Its role is to be the cross-section factory and the source of truth. A useful product feature is a "verify with OpenMC" button that runs a chosen design offline.

### 3.7 Reflectors

A reflector scatters escaping neutrons back into the core. That reduces the critical size (the reduction is called the **reflector savings**) and flattens the power distribution.

The trade-offs:
- Reflector mass.
- Edge power peaking if the reflector moderates (§2).
- The reflector is also where the control drums sit.

### 3.8 Control drums and rods

- **Drums** are cylinders in the radial reflector, with an absorber (for example B₄C) on part of their circumference.
  - Rotating the absorber towards the core inserts negative reactivity.
  - Rotating it away leaves reflector facing the core, which inserts positive reactivity.
  - The worth curve k(θ) is S-shaped, roughly (1 − cos θ)/2 times the total worth.
- **Rods** are inserted axially. In R-Z geometry they become a region boundary that moves with insertion depth.
- **Modelling in R-Z:** a drum's rotation is azimuthal, which R-Z cannot represent. The drum ring is therefore smeared into an annular region whose cross sections blend between absorber-in and absorber-out with a weight w(θ), calibrated to an OpenMC worth curve. An X-Y or 3D model can represent drums explicitly.
- **Quantities that matter:**
  - **Critical drum angle** at the operating state. This is the real meaning of the "criticality" input.
  - **Hot excess reactivity:** with drums fully out at operating temperature, k must still exceed 1 by enough to cover burnup, feedback and control margin.
  - **Cold shutdown margin:** with drums fully in, cold and clean, k must be below 1 by a set margin. Often this is required even with the most valuable drum stuck out.

### 3.9 Power, energy deposition, decay heat and burnup

- **Energy per fission** is about 200 MeV.
  - About 168 MeV is fission-fragment kinetic energy, deposited in the fuel within microns.
  - Neutrons and gammas carry around 10–15 MeV, part of which is deposited in the reflector and structure.
  - About 10 MeV leaves as neutrinos and is lost.
- **Normalisation:** q'''(**r**) = P · κΣ_f φ(**r**) / ∫κΣ_f φ dV, where κ is the energy released per fission.
- **Decay heat** follows the Way–Wigner approximation after long operation, P_d/P₀ ≈ 0.066 t^(−0.2) with t in seconds. That is about 6.6% at 1 s and about 1.3% after one hour. In an open-cycle engine, **loss of airflow** is the defining accident, because decay heat keeps coming even when the reactor is shut down.
- **Burnup:** fissioning 1 g of U-235 releases about 1 MW·day, i.e. about 1.05 g fissioned per MWd. Total consumption is somewhat higher because some absorptions are captures. For example, 200 MW for 100 h is about 833 MWd, which fissions about 0.9 kg. That costs excess reactivity over a mission.

### 3.10 Reactivity feedback

- **Doppler:** fuel temperature broadens the resonances. It is strong in low-enriched thermal cores and weak in highly enriched fast cores.
- **Thermal expansion:** a hotter core is larger and less dense, so it leaks more and k falls. This is usually the main negative feedback in a fast core. It has an axial component (fuel lengthening) and a radial one (core and grid-plate expansion).
- **Coolant density:** air is nearly transparent to neutrons, so this effect is negligible. That is a real advantage over liquid-metal coolants, which can have positive void coefficients.

The model reports the overall temperature coefficient α_T = dρ/dT. **It must be negative** for the reactor to self-stabilise.

### 3.11 Kinetics (later phase)

About 0.65% of U-235 fission neutrons (β ≈ 0.0065) are **delayed** by seconds to a minute. For Pu-239, β ≈ 0.0021. Delayed neutrons make reactor control possible: below ρ = β the power changes on a timescale of seconds; at ρ ≥ β (**prompt critical**) it changes on the prompt-neutron timescale.

The **point-kinetics** equations, with 6 delayed-neutron groups plus temperature feedback, are the next step after steady state. They model transients such as drum moves, flow changes and loss of flow.

---

## 4. Thermal-hydraulics

### 4.1 Air properties

- c_p rises from about 1.00 kJ/(kg·K) at 300 K to about 1.21 at 1500 K, and γ falls from 1.40 to about 1.31. **Use real c_p(T), not a constant.**
- CoolProp's air model (Lemmon et al. 2000) is valid from 60 to 2000 K. **Above about 2000 K, O₂ dissociation starts to matter** and an equilibrium-chemistry model is needed (NASA CEA or Cantera).
- For fast in-loop evaluation, use NASA 7-coefficient polynomials (c_p, h, s) for the N₂/O₂/Ar/CO₂ mixture. For transport properties, use Sutherland's law or the Lemmon–Jacobsen (2004) fits. μ_air scales roughly as T^0.7.

### 4.2 The unit cell: conduction in the fuel

Each coolant channel, together with its share of the fuel block, is modelled as an **equivalent annulus**:
- inner radius r_i = d/2;
- outer radius r_o from equal area:
  - hex lattice: r_o = 0.525 p
  - square lattice: r_o = 0.564 p
- void fraction:
  - hex: ε = 0.907 (d/p)²
  - square: ε = 0.785 (d/p)²

With uniform q''', constant k and an insulated outer boundary (by symmetry with the neighbouring cells), the temperature rise from the wall to the cell boundary is:

$$T_{max}-T_{wall} = \frac{q''' r_o^2}{4k}\left[2\ln\frac{r_o}{r_i} - 1 + \left(\frac{r_i}{r_o}\right)^2\right]$$

and the wall heat flux is:

$$q''_w = \frac{q'''\,(r_o^2-r_i^2)}{2r_i}$$

Points to remember:
- **The peak fuel temperature is at the cell boundary, midway between channels**, not at the channel wall.
- For k(T), use the **Kirchhoff transform** θ = ∫k dT / k_ref, which makes the equation linear again, or iterate.
- A **coating** on the channel wall adds a series resistance, ΔT ≈ q''_w t/k_c.
- **Irradiation lowers the conductivity of ceramics**, sometimes several-fold (BeO is notorious). Apply a degradation factor, or at least test sensitivity to it.
- Axial conduction is usually negligible next to radial conduction.
- **Dispersion fuels** (fuel particles in a continuous matrix) need an effective conductivity. The Maxwell–Eucken relation, with matrix conductivity k_m, particle conductivity k_d and particle volume fraction φ, is
  k_eff = k_m [2k_m + k_d − 2φ(k_m − k_d)] / [2k_m + k_d + φ(k_m − k_d)].
  It is reasonable up to moderate φ. Check it against data for the actual material.
- **Doppler temperature:** for feedback, use the volume-averaged fuel temperature of the cell profile, not the peak.
- **How good is the equivalent annulus?** It is a standard approximation, but its error grows as channels get large relative to the pitch. Check it once against a 2D finite-element solution of the true hex or square cell.

### 4.3 Convection: channel wall to air

Definitions: Re = G d/μ (G = ṁ/A_flow), Pr = μc_p/k_air, Nu = h d/k_air.

**Turbulent: Gnielinski** (valid for 3000 ≲ Re ≲ 5×10⁶ and 0.5 ≲ Pr ≲ 2000):

$$Nu = \frac{(f_D/8)(Re-1000)Pr}{1+12.7\sqrt{f_D/8}\,(Pr^{2/3}-1)}, \qquad f_D = (0.790\ln Re - 1.64)^{-2}$$

Multiply by **(T_b/T_w)^0.45** for gases being heated. This corrects for the property variation across a hot wall.

**Laminar, fully developed:** Nu = 4.36 for uniform heat flux and 3.66 for uniform wall temperature. Across 2300 < Re < 10⁴, blend linearly between the laminar value at 2300 and the Gnielinski value at 10⁴.

**Entrance effects** raise Nu in short channels (L/d ≲ 60). This is conservative to ignore at first.

**Why the model uses cylindrical channels only.** At a fixed void fraction ε and hydraulic diameter D_h, every channel shape gives the same heat-transfer area per unit core volume (4ε/D_h), and the same wall heat flux. Shape changes only the conduction path through the fuel. At ε = 0.4, a hexagonal honeycomb's fuel conduction ΔT is about 15% lower than round channels' (before allowing for hot spots where its walls meet), and plates are about 40% worse at the same D_h. So ε and D_h are the first-order design variables. Round channels have no corners, which means no corner hot spots and no stress concentrations in a brittle ceramic. They are also the simplest to make, and they have the best-validated correlations.

**Lesson: Re *falls* along a heated gas channel.** G is constant, but μ rises with T. Tripling the temperature roughly doubles μ (3^0.7 ≈ 2.2), so **Re roughly halves**. A channel that is comfortably turbulent at the inlet can be transitional at the outlet.

**Lesson: laminarisation of strongly heated gas flow.** Strong heating and the acceleration it causes can suppress turbulence, and Nu can then drop several-fold, which produces a fuel-temperature spike that steady correlations miss. Flag the risk with:
- the acceleration parameter K_v = (ν/U²)(dU/dx), where values ≳ 3×10⁻⁶ indicate laminarisation tendency;
- the heating parameter q⁺ = q''_w/(G c_p T_in), where values of order 10⁻³ indicate risk; thresholds in the literature, mostly from McEligot and co-workers, range over a few ×10⁻³ and depend on Re.

### 4.4 Compressible channel flow with heating and friction

Air in a heated channel is **not** incompressible. In 1D, for a constant-area channel, a perfect gas and Fanning friction factor f (4f = f_Darcy), Shapiro's influence coefficients are:

$$\frac{dM^2}{M^2} = \frac{(1+\gamma M^2)\left(1+\frac{\gamma-1}{2}M^2\right)}{1-M^2}\frac{dT_0}{T_0} + \frac{\gamma M^2\left(1+\frac{\gamma-1}{2}M^2\right)}{1-M^2}\,4f\frac{dx}{D}$$

$$\frac{dp}{p} = -\frac{\gamma M^2\left(1+\frac{\gamma-1}{2}M^2\right)}{1-M^2}\frac{dT_0}{T_0} - \frac{\gamma M^2\left[1+(\gamma-1)M^2\right]}{2(1-M^2)}\,4f\frac{dx}{D}$$

$$\frac{dp_0}{p_0} = -\frac{\gamma M^2}{2}\left(\frac{dT_0}{T_0} + 4f\frac{dx}{D}\right)$$

The heating comes in through the energy equation: ṁ dh₀ = q''_w P_w dx, where P_w is the wetted perimeter.

**Lessons from these equations:**
- **Heating accelerates subsonic flow towards M = 1.** This is Rayleigh flow. The denominator 1 − M² means a heated subsonic channel **thermally chokes**: there is a maximum amount of heat it can accept for a given inlet Mach number. Friction (Fanno flow) pushes M the same way.
- **Heating costs total pressure.** Every bit of heat addition at Mach M costs p₀ in proportion to γM²/2. That pressure is lost to the engine.
- Maximum T0 ratio before thermal choking, for γ = 1.4 with no friction:

| Inlet Mach | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 |
|---|---|---|---|---|---|
| Max T0,out / T0,in | 21.4 | 9.8 | 5.8 | 3.9 | **2.9** |

  At an inlet Mach of 0.3, you **cannot triple T0**: the channel chokes first. Friction lowers these limits further.
- **Worked example:** M_in = 0.2, T0 tripled, γ = 1.4, no friction. The exit Mach is about 0.40 and the **total-pressure loss is about 6%**. With M_in = 0.15, the loss is about 3.3%. The low-Mach estimate Δp₀/p₀ ≈ γM_in²(T0_out/T0_in − 1)/2 underestimates the loss as M grows.
- **Design consequence:** keep the core inlet Mach low (roughly 0.15–0.2 for T0 ratios around 3). That needs a large flow area, meaning high ε, which collides with the criticality trade of §1.3. This is the coupling at the heart of the problem.

Inlet contraction and exit expansion losses (K-factors) add to the channel losses.

### 4.5 Parallel channels and flow distribution

All the channels share an inlet plenum and an exit plenum, so **every channel sees the same Δp**. Each channel's Δp is the sum of friction, acceleration and the inlet and exit losses. The acceleration term is roughly G²(1/ρ_out − 1/ρ_in), and it **grows with heating**. So:

- A channel with more power heats its air more, which raises its flow resistance and draws less flow. Less flow makes it hotter still. This is a **positive feedback** characteristic of gas-cooled cores.
- The consequence is that the hot channel is hotter than a uniform-flow model predicts. Always solve the flow split.
- The remedy is **orificing**: fixed inlet restrictors per ring, chosen so that exit temperatures match at the design point. Off-design, the match degrades, which is another reason to map capability over the envelope.

The model therefore uses N radial rings, each represented by an average channel, plus one explicit **hot channel** at the peak local power. It solves for the ring flows that equalise Δp.

### 4.6 Peaking factors and hot-channel factors

- The **power peaking factor** is F_q = F_r · F_z · F_local: the peak over the average q''', from the radial, axial and local distributions.
- **Engineering hot-channel factors** cover tolerances in channel diameter, fuel loading, conductivity and flow maldistribution. They are typically a few percent to about 20% each, and are input parameters, not physics. Limits are checked on the hot channel with these factors applied.

---

## 5. Coupling neutronics and thermal-hydraulics

```
 inlet (p0, T0, ṁ) + demand (P or T0_out) + design
                     │
                     ▼
 ┌──► neutronics: XS(T_fuel, ρ) ─► k, φ_g(r,z) ─► q'''(r,z) = P · shape
 │                                                   │
 │                                                   ▼
 │                 thermal-hydraulics: flow split ─► channel ODEs ─► unit cells
 │                                                   │
 └──── update XS (Doppler, expansion) ◄── T_fuel(r,z), T_air(r,z)

  converged (‖Δq'''‖ < tol, |Δk| < 10 pcm) ─► drum critical search ─► margins
```

- This is a **Picard (fixed-point) iteration** with under-relaxation on the power shape. Start from the analytic cosine × J₀ shape. 5–15 outer iterations are typical.
- The critical search (on drum angle) can go inside the loop or outside it. Because the power shape depends a little on drum angle, nesting it inside the loop is more consistent, and putting it outside is faster. Either is defensible if documented.
- **Mesh mapping.** The neutronics mesh and the thermal-hydraulic rings differ. Map power to the rings conserving ∫q''' dV exactly, and map temperatures back by volume averaging.
- **Steady state is one-way at first order:** power sets temperatures. The feedback path (temperature → cross sections → k and shape) matters mostly for the drum angle and for reactivity margins, and only modestly for the power shape in a fast core.

---

## 6. Limits and margins

The limits come in three families, and the model reports the margin to each one along with which one binds.

**Material limits**
- **Peak fuel temperature.** Melting is far above the practical limit. The practical limit comes from fission-gas release, swelling, vaporisation, fuel loss, and compatibility with the coating and air.
- **Oxidation.** Hot air attacks most fuels. UO₂ oxidises to U₃O₈ with a large volume increase, and carbides and nitrides also oxidise. So an **oxidation-resistant coating or cladding** and its temperature limit are usually what bind.
- **Thermal stress.** In a ceramic with internal heating, stress scales roughly as Eα q''' r²/(k(1 − ν)) times a geometry factor. The material's merit indices are R = σ_f(1 − ν)/(Eα) in K and R' = kR in W/m. Ceramics often crack because of the temperature *gradient*, not the peak temperature. Startup and shutdown transients are the thermal-shock cases.

**Flow limits**
- Margin to thermal choking, and the maximum local Mach.
- Core total-pressure loss Δp₀/p₀. The engine module decides what loss is acceptable, but the reactor module must report it.

**Neutronic limits**
- Hot excess reactivity, which must cover burnup, feedback and control margin.
- Cold shutdown margin with the drums in, possibly with one drum stuck.
- Peaking factors.

**Reflector and drums**
- A few percent of the power is deposited outside the fuel by gammas and neutrons. The reflector and the drum absorbers therefore need their own cooling flow and their own temperature limits.

**Open cycle tightens the fuel limits:** a failed fuel element releases fission products straight into the exhaust.

### 6.1 Materials for hot air

Oxidation narrows the choice of materials more than anything else. Qualitatively:

| Material | Typical role | Behaviour in hot air | Notes |
|---|---|---|---|
| UO₂ | fuel | oxidises to U₃O₈, which swells badly | needs a coating; low conductivity gives steep gradients |
| UN, UC | fuel | oxidise | dense and conductive, good for compact fast cores. Natural nitrogen's N-14 absorbs neutrons and makes C-14, so N-15 enrichment helps |
| Mo, W | cermet matrix (rocket-reactor heritage) | oxidise rapidly; their oxides are volatile at high temperature | unusable in hot air without protection |
| SiC | coating or matrix | forms a protective silica scale, but can switch to destructive "active" oxidation at low oxygen pressure and high temperature | a leading coating candidate |
| Ni/Co superalloys, ODS alloys | structure, cladding | form protective oxide scales | limited to temperatures well below ceramics |
| BeO | reflector (or matrix) | stable in air | moderates, so it softens the spectrum (§2) |
| B₄C | drum absorber | oxidises at elevated temperature | needs cladding or a cool location |

---

## 7. Operating the reactor: power, control and throttling

- **P_max and the capability map.** At fixed inlet conditions, raise P until the first limit binds. Sweep across the operating envelope. Low ṁ (high altitude, low flight speed) and high inlet T both reduce P_max.
- **Load-following through feedback.** With a negative temperature coefficient, the reactor partly follows heat demand by itself. More airflow cools the fuel, k rises, power rises, and a new equilibrium forms. 1950s aircraft-reactor studies called this a "demand-sensitive" reactor–engine combination (ORNL-1976).
- **Throttle at constant core temperature.** Move P and ṁ together (P ∝ ṁ):
  - T0_out stays fixed.
  - The fuel-to-air temperature difference scales as q''/h ∝ ṁ/ṁ^0.8 = ṁ^0.2, so fuel temperatures barely move.
  - This minimises thermal cycling of the ceramic.
- **Never cut core flow faster than power.** At constant P, ΔT0 = P/(ṁ c̄p). Anything that reduces the flow through the core, such as compressor bleed or a turbine slowing down, raises temperatures at a fixed power.
- **Throttling by dumping air at constant power** is possible only if the flow through the core is maintained. Where the air is dumped decides whether it is:
  - **Downstream of the turbine** (a side dump port, or a larger nozzle area): the turbine sees a bigger pressure ratio, so the spool tends to speed up and core flow holds or rises. This is the safe place, but it needs a spool-speed limit.
  - **Around the turbine:** the turbine does less work, so the spool slows and core flow falls. At constant power the core overheats. A turbine bypass suits overspeed protection, or throttling while reactor power is also being cut.
  - **Around the core** (compressor air rejoining the flow before the turbine): this starves the core of flow directly.

  Even when done safely, it costs radiation dose, exhaust activation, core life and decay-heat inventory, all of which scale with power × time. Generally prefer to move power with flow, and keep only a small reserve where fast thrust response matters.
- **Quasi-steady validity.** The core stores heat. Its thermal time constant is roughly its heat capacity divided by its heat-transfer conductance to the air, (m c)/(h A). For small-channel ceramic cores this is typically seconds to tens of seconds. Steady-state coupling to the engine is valid when flight conditions change slowly compared with this; faster manoeuvres need the transient model.
- **Engine–reactor iteration.** Neutronics depends on flow only through temperatures, because air is nearly transparent to neutrons. Within one engine iteration the flux shape barely changes, so it can be cached and the Picard loop warm-started.
- **Loss of flow:** after any shutdown, decay heat (§3.9) must still be removed. In an open-cycle engine with no flow, the core heats up.

---

## 8. Air-specific issues

- **Oxidation** of fuel, coatings and structure (§6). This shapes the material choice more than anything else.
- **Activation of the air:**
  - Ar-40 makes up about 0.93% of air. Neutron capture makes **Ar-41** (half-life about 110 min, gamma emitter), and it leaves in the exhaust. Its production scales with neutron flux and with how long the argon spends in the core.
  - N-14(n,p) makes **C-14**, which is long-lived.
  - O-16(n,p) makes **N-16** (7 s half-life, energetic gammas), but this reaction needs neutrons above about 10 MeV, so only the high-energy tail of the fission spectrum contributes.
- **Fission-product release** from damaged fuel goes straight to atmosphere in an open cycle.
- **Dust and erosion** in the channels, and **humidity**. Water vapour is a mild moderator and corrosion agent; its effect is small but non-zero.

---

## 9. Fidelity ladder, verification and validation

| Level | Neutronics | Thermal-hydraulics | Speed | Role |
|---|---|---|---|---|
| L0 | one-group bare-core buckling | 0D energy balance | instant | sanity checks, first sizing |
| L1 | few-group diffusion, R-Z, homogenised | 1D compressible rings + hot channel + unit cell | ~0.1–1 s | interactive engine of the tool |
| L2 | 3D Cartesian diffusion, explicit drums | same | seconds | non-round cores, drum detail |
| L3 | OpenMC Monte Carlo | single-channel CFD | minutes–hours | cross-section generation, truth, calibration |

**Verification** asks whether the equations are solved correctly:
- analytic Rayleigh and Fanno flow, thermal choking, and the unit-cell conduction solution;
- one-group buckling in slab, cylinder and sphere, two-group reflected cases, and mesh-convergence order;
- energy closure and power normalisation.

**Validation** asks whether the equations are the right ones:
- diffusion against OpenMC for k, the power map and drum worth;
- the cross-section pipeline against ICSBEP fast critical benchmarks;
- heat transfer against heated-gas data, mostly the McEligot body of work.

**Know your error budget and show it.** Report the diffusion-versus-Monte-Carlo bias, how sensitive results are to the heat-transfer correlation (±10–20% on Nu is realistic), and the uncertainty in ceramic conductivity under irradiation.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| k_eff | effective multiplication factor; 1 = critical |
| ρ (reactivity) | (k − 1)/k; in pcm (10⁻⁵) or dollars (ρ/β) |
| β | delayed-neutron fraction |
| φ | scalar neutron flux [n/(cm²·s)] |
| σ, Σ | microscopic [barn] and macroscopic [1/cm] cross sections |
| D | diffusion coefficient = 1/(3Σ_tr) |
| B² | geometric buckling; curvature of the flux shape |
| χ_g | fission spectrum: fraction of fission neutrons born in group g |
| ν | neutrons released per fission |
| κ | energy released per fission |
| MGXS | multigroup cross sections |
| homogenisation | smearing a heterogeneous region into equivalent uniform properties |
| reflector savings | reduction in critical dimension due to a reflector |
| drum worth | change in reactivity across a drum's rotation |
| shutdown margin | how far below critical the core is with all control inserted |
| excess reactivity | how far above critical the core could go with all control withdrawn |
| peaking factor | peak / average power density |
| ε | coolant void fraction |
| D_h | hydraulic diameter, 4 × flow area / wetted perimeter |
| mixed-out average | the single uniform state that conserves the mass, momentum and energy of a non-uniform flow |
| HALEU | high-assay low-enriched uranium, 5–20% U-235 |
| Rayleigh / Fanno flow | 1D compressible flow with heat addition / friction |
| thermal choking | heat addition driving subsonic flow to M = 1 |
| laminarisation | suppression of turbulence by strong heating or acceleration |
| Picard iteration | fixed-point iteration between coupled solvers |

---

## 11. Further reading

**Reactor physics**
- J. J. Duderstadt & L. J. Hamilton, *Nuclear Reactor Analysis* (Wiley, 1976). The diffusion and multigroup chapters are the basis of §3.
- J. R. Lamarsh & A. J. Baratta, *Introduction to Nuclear Engineering*. A gentler introduction.
- W. M. Stacey, *Nuclear Reactor Physics*.
- A. E. Waltar, D. R. Todd & P. V. Tsvetkov (eds.), *Fast Spectrum Reactors* (Springer, 2012).
- W. Boyd et al., "Multigroup Cross-Section Generation with the OpenMC Monte Carlo Particle Transport Code", *Nuclear Technology* 205(7), 928–944 (2019).
- OpenMC documentation: https://docs.openmc.org. See the `openmc.mgxs` and random-ray sections.
- OECD/NEA, *International Handbook of Evaluated Criticality Safety Benchmark Experiments* (ICSBEP).

**Thermal-hydraulics and gas dynamics**
- N. E. Todreas & M. S. Kazimi, *Nuclear Systems I: Thermal Hydraulic Fundamentals*.
- A. H. Shapiro, *The Dynamics and Thermodynamics of Compressible Fluid Flow*, Vol. 1 (1953). The influence coefficients in §4.4.
- W. M. Kays, M. E. Crawford & B. Weigand, *Convective Heat and Mass Transfer*.
- V. Gnielinski, "New equations for heat and mass transfer in turbulent pipe and channel flow", *Int. Chem. Eng.* 16, 359–368 (1976); also *VDI Heat Atlas*.
- D. M. McEligot and co-workers: papers on laminarisation and property variation in strongly heated gas flows.
- B. A. Boley & J. H. Weiner, *Theory of Thermal Stresses*. Thermoelastic stress in heat-generating cylinders and plates.
- E. W. Lemmon et al., "Thermodynamic Properties of Air and Mixtures of Nitrogen, Argon, and Oxygen from 60 to 2000 K at Pressures to 2000 MPa", *J. Phys. Chem. Ref. Data* 29, 331 (2000).
- E. W. Lemmon & R. T Jacobsen, "Viscosity and Thermal Conductivity Equations for Nitrogen, Oxygen, Argon, and Air", *Int. J. Thermophys.* 25, 21–69 (2004).

**Historical air-cooled aircraft and ramjet reactors**
- UCRL-7036, *The Tory II-C Program* (LLNL, 1962). Part 3 covers the BeO–UO₂ ceramic fuel elements: https://www.osti.gov/biblio/4318480
- ORNL-1976: aircraft reactor–turbojet throttling and control studies, including control-rod and air-bypass throttling and demand-sensitive reactor–turbojet stability.
- General Electric ANP reports: HTRE-1/2/3 and the XNJ140E nuclear turbojet (INL digital library).
