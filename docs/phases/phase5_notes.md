# Phase 5: interactive site

A local web site for the model. A FastAPI back end (`src/reactorcore/api/`) wraps the same
`CoreModel`, `Sweep` and `ReactivityAnalysis` the CLI uses. A React + TypeScript front end
(`web/`) draws everything with SVG and d3 scales. No Python UI framework is involved, so layout
and styling are fully under our control (plain CSS with variables for the two themes).

```bash
.venv/bin/pip install -e ".[web]"
cd web && npm install && npm run build && cd ..
reactorcore serve            # http://127.0.0.1:8765
```

The server binds to 127.0.0.1 only. It has no authentication and is meant for one user on their
own machine.

## Views

| Tab | What it shows |
|---|---|
| Overview | Verdict and key numbers; core cutaway (radial section at a chosen height with drums at their angle and rods, plus the axial R-Z section), with power density, fuel or structure temperature, or flux; margin bars |
| Axial profiles | One chart per quantity against z: rings (blue ramp) and the hot channel (orange). Limit lines are dashed red, the peak or binding point is marked, and reflector regions are shaded. Defaults: T, T_wall, T_fuel_max, Mach, p0. Others can be added (T0, p, V, Re, Nu, h, q_wall, q⁺, K_v, stress, coating T, ...) |
| Neutron flux | R-Z map for every group, each normalised to its own peak, with an optional log scale. Material zones are outlined, and the leakage fraction of each group is shown |
| Reactivity (was Drum worth) | Mission burnup (Phase 6): Δρ over the mission, its parts and the end inventories. Drum worth: k against drum angle at the hot operating temperatures and at inlet temperature (cold), 19 points. Marked: k = 1, the critical angle, the excess reactivity at 180° and the shutdown margin at 0°. Table view |
| Design-space map | Any two numeric inputs (default core diameter and channel diameter, ±20 %) on a grid run as a background job with progress and cancel. Shows a chosen output (peak fuel T, Δp0/p0, excess reactivity, binding margin, exit T, critical angle) with contour lines. Infeasible points are hatched. The current design is marked, and clicking a cell loads that design |
| Details & warnings | Every scalar output, all warnings with their codes, and provenance (versions, library, material cards) |

The input panel is built from `GET /api/schema`, grouped like `CoreDesign`. Every field shows its
unit, its bounds and a slider. Rules:

- A field that is not valid is outlined with the server's message.
- Options that need a prescribed power shape are disabled when the run is coupled.
- Switching the core shape keeps the cross-section area the same.
- Optional groups (drums, rods, mission) can be switched off.
- `auto-run` re-evaluates 0.5 s after the last edit. The cutaway geometry updates live, without a solve.

Top bar actions:

- **Open/Save:** the same TOML format the CLI reads.
- **Reference design:** reload the reference scenario.
- **Export results:** a zip with `result.npz`, `margins.csv`, `profiles.csv`, `summary.txt` and
  `scenario.toml`, exactly what `reactorcore run` writes.
- **Theme:** system, light or dark.

Every chart exports to PNG (2× scale) or SVG.

## Design decisions

- **Stack.** React 19, Vite and TypeScript. d3 is used only for scales, shapes and colour maps,
  and React renders the SVG. Contour lines come from a small marching-squares routine on the grid
  points (`web/src/charts/isolines.ts`). d3-contour treats each value as a cell and draws along
  the grid border, which looked wrong on a 3×3 to 9×9 grid.
- **Colour.**
  - Field maps use viridis or cividis.
  - Rings use one blue ramp interpolated in Lab, light to dark from ring 1 outwards. It was
    checked with the palette validator: adjacent rings stay distinguishable up to 7 rings in both
    themes.
  - The hot channel is orange.
  - Statuses (OK / tight under 10 % / violated) always carry an icon and a word as well as the colour.
  - Limits are dashed red lines.
  - Dark mode has its own chosen colours (CSS variables), not an inversion.
- **Units.** SI on the wire. The schema gives a display unit and scale per field (cm, mm, MPa,
  MW, kW/m, ...), and the front end converts in one place (`lib/paths.ts`, `lib/format.ts`).
- **Caching and warm starts.** Results are cached by scenario (LRU, 400 entries), and the cache
  is shared with sweeps, so a map re-run or a click on a cell that was already solved returns at
  once. Coupled solves warm-start from the last critical result.
- **Jobs.** Sweeps run on one worker thread with progress reporting and cancel. Only one heavy job
  runs at a time, because the solver is CPU-bound and single-threaded.

## Fixes to the model found while building the site

- **Choked cores crashed the coupled solve.** If a Picard iterate choked, the NaN temperatures
  downstream of the choke reached the cross-section interpolation, and the diffusion solver
  raised "pure void". The coupled solver now stops at that iterate with outcome `choked`, and
  `evaluate` reports it as infeasible ("choked at ..."), with no reactivity report. This showed up
  in the default design map at D = 40 cm, d = 2.4 mm. Test:
  `test_a_choked_core_is_infeasible_not_an_error`.
- **Sweeps no longer stop on an invalid point.** For example, a pitch too small for a larger
  channel diameter. Such a point is infeasible with binding "invalid input", the message is kept
  in `SweepResult.errors`, and the sweep goes on.

## Checks

```bash
.venv/bin/pytest && .venv/bin/ruff check . && .venv/bin/mypy
cd web && npm test && npx tsc --noEmit -p .
PLAYWRIGHT_BROWSERS_PATH=web/.playwright node web/scripts/smoke.mjs   # with the site running
```

`smoke.mjs` drives every tab in headless Chromium:

- it runs the reference design and a 3×3 sweep;
- it switches to the dark theme;
- it saves screenshots to `web/screenshots/` (ignored by git);
- it fails on any console error.

## Known limits

- A coupled evaluation takes about 3.7 s cold and 2.6 s warm (21 eigenvalue solves dominate). With
  auto-run on, the slider feedback waits on that. The cutaway geometry updates immediately.
  A prescribed-shape run takes 0.2 s.
- A design map takes about 3.5 s per coupled point. A 7×7 grid is about 3 min, and the page shows
  an estimate before starting.
- With more than 7 rings, neighbouring rings are no longer distinguishable by colour. The hot
  channel and the tooltip still identify each line.
- The drum worth curve is the diffusion model with the calibrated blend weight. Its total worth is
  about 25 % below OpenMC (see phase3_notes.md), so the shutdown margin is optimistic by about
  that much.
