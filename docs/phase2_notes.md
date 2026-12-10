# Phase 2 notes: thermal-hydraulics with a prescribed power shape

Status: complete, awaiting review (2026-12-10).

## Decisions made during the phase

1. **Integration grid is chosen once, then frozen.** The adaptive integrator picks different steps
   when the flows change. That made the exit pressure jump by about 0.5 Pa (5e-7 of p0) between
   flow-split iterations, and Newton stalled at that noise. Now one adaptive "scout" solve at the
   starting flows picks the steps (error control at `ode_rtol`). Every later solve reuses them with
   fixed Dormand-Prince steps (the same 5th-order formula `RK45` uses), so the exit pressure is a
   smooth function of the flows. The split now converges quadratically (3 iterations on the
   reference design). Outputs between steps use cubic Hermite interpolation. Accuracy is the same as
   the adaptive solve, about 5e-7 in p at `ode_rtol = 1e-8`, and tightening the tolerance 100x
   changes results by < 1e-6 (tested).
2. **Power steps at the fuel ends** are represented exactly: repeated heating nodes, with the
   integrator stopping at each step. Profiles report the fuel-side value there.
3. **Inlet loss:** sudden contraction K = 0.42 (1 - σ) (White), plus the optional ring orifice.
   **Exit:** Borda-Carnot expansion into the plenum. σ is the lattice void fraction.
4. **Hot channel:** at the peak of the power shape. It takes the common pressure drop (its own
   balanced flow), then its flow is divided by HCF_flow. HCF_power, HCF_diameter and HCF_k act on
   it only.
5. **Bypass (plan issue 14):** the stream leaves at the exit-plenum pressure with the core's mean
   mass flux (this sets its area for the mixed-out average). The reflector and drums are given
   the same surface-temperature estimate, T0_out + q''_peak / h. It is flagged as an approximation.
6. **Extrapolation distance** for the prescribed shape: 0.1 m radially and axially (Phase 4
   replaces the shape with the neutronics one).
7. **Margins:** a temperature limit left unset falls back to the card's `T_max`. Other unset limits
   are not checked. Feasible = solved, not choked, split converged, every margin met.
8. **CLI exit codes:** 0 feasible, 1 solved but infeasible, 2 input error.
9. **Reference operating point retuned** (illustrative): P = 12 MW, ṁ = 40 kg/s, p0 = 1.5 MPa,
   15 % bypass, to put the peak fuel temperature in the requested 1000-1500 K band (≈ 1263 K,
   hot channel). The binding margin is the drum temperature (lumped estimate, B4C placeholder limit
   870 K).

## Performance

`evaluate` on the reference design takes about 0.86 s, against the plan's 0.5 s target. Profile:
almost all of the time is right-hand-side evaluations of the channel ODE (about 0.75 ms each, mostly
NumPy call overhead in the air-property polynomials and the wall-temperature solve), about 1 300
calls per evaluation: one adaptive scout, four flow-split evaluations, one final solve.

Done so far: entrance state by bracketed Newton instead of bisection, the sonic temperature computed
once per entrance solve, scalar NASA-7 coefficients when all temperatures are in one range, and the
fixed grid without extra output nodes (13.8 s → 0.86 s).

Options, not taken without approval:
- reuse the scout solve as the first flow-split evaluation (about -15 %);
- warm-starting the split and the grid from the previous Picard iteration (Phase 4; this will
  matter more there than here);
- Numba (a new dependency) on the right-hand side, likely 5-10x.
