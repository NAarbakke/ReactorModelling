# reactorcore

A steady-state systems model of an **air-cooled fast reactor core** for nuclear air-breathing
propulsion: neutronics plus thermal-hydraulics. You give it the air at the core inlet and a core
design. It returns the air at the core exit, the reactor's temperatures, its criticality state and
its margin to every limit.

> **Status: Phase 2 of 5.** Done so far: the data model, scenario files, air properties, material
> cards, and the full thermal-hydraulics with a **prescribed** J0 x cos power shape, including
> `evaluate` and the `reactorcore run` command. Neutronics (Phase 3) and coupling and the other
> modes (Phase 4) come next. See `docs/phase0_plan.md`.

## Scope

The model starts at the core inlet plenum and ends at the core exit plenum. In scope: channel flow,
friction, pressure drop and thermal choking. Out of scope: the inlet, compressor, engine cycle,
nozzle, thrust, shielding, burnup and depletion, and structural FE analysis. Physics and equations
are in `docs/reactor_modelling_theory.md`. The specification is `docs/reactor_core_model_spec.md`.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Core dependencies are numpy and scipy only. Optional extras (`plot`, `ref`, `openmc`) are listed in
`pyproject.toml` and are pending approval.

## Use

```bash
reactorcore validate src/reactorcore/data/reference/reference_design.toml
reactorcore run src/reactorcore/data/reference/reference_design.toml -o out/
```

`run` writes `result.npz` (every array, dotted keys such as `profiles.T_fuel_max`), `margins.csv`,
`profiles.csv` (one row per channel and axial node), `summary.txt` and a copy of the scenario. Exit
code 0 = feasible, 1 = solved but infeasible, 2 = input error.

```python
from reactorcore.io import ScenarioFile
from reactorcore.modes import CoreModel, evaluate

scenario = ScenarioFile.load(ScenarioFile.reference_path())
result = CoreModel(scenario).evaluate()          # or evaluate(inlet, demand, design, limits, ...)
result.feasible, result.binding                  # feasibility and the binding limit
result.margins["T_fuel_max"]                     # value, limit, margin, location
result.exit.mixed.T0, result.exit.dp0_over_p0    # mixed-out exit state
result.profiles.T_fuel_max                       # (n_rings + 1, n_z); last row = hot channel
```

```python
from reactorcore.io import ScenarioFile
from reactorcore.gas import air
from reactorcore.materials import MaterialLibrary

s = ScenarioFile.load(ScenarioFile.reference_path())
gas = air()
gas.cp(1000.0), gas.gamma(1000.0), gas.mu(1000.0)  # SI units
un = MaterialLibrary().get("un")
un.k(1200.0)  # W/(m K)
```

## Assumptions and validity (so far)

- **Channel flow:** 1D, steady, constant area, thermally perfect air with local c_p and γ. Energy
  comes from exact quadrature of the heating (closure to round-off); only p is integrated.
  Friction is Darcy throughout. Choking (M = 0.99) is reported in the result, not raised.
- **Flow split:** all rings start at the inlet-plenum total pressure and end at the exit-plenum
  static pressure, with an inlet contraction (+ optional orifice) and a Borda-Carnot exit. The hot
  channel shares that pressure drop; hot-channel factors act on it alone.
- **Fuel:** equivalent-annulus unit cell, Kirchhoff transform for k(T), generalised plane strain for
  the thermal stress.
- **Reflector and drums:** one lumped bypass stream with a flagged surface-temperature estimate.
- **Power shape (Phase 2 only):** bare-cylinder J0 x cos with 0.1 m extrapolation distances.

- **Air:** an ideal-gas N2/O2/Ar/CO2 mixture, with NASA-7 polynomials (Burcat and GRI-Mech 3.0) for
  200-3500 K, and Sutherland's law for μ and k (White; ±2%, 170-1900 K). Dissociation is not
  modelled, so there is a warning above 2000 K.
- **Material cards:** every bundled card is a **placeholder** (it has `placeholder = true`), and every
  result that uses one says so in its warnings.
- **Reference design:** D = 0.5 m and L = 0.5 m are as specified. Every other value is
  illustrative. The operating point (12 MW, 40 kg/s, 1.5 MPa) puts the peak fuel temperature at
  about 1260 K, inside the requested 1000-1500 K band.

## Tests

```bash
.venv/bin/pytest                 # fast suite (excludes slow and openmc markers)
.venv/bin/pytest -m slow         # slow tests
.venv/bin/ruff check . && .venv/bin/mypy
```

Conventions are recorded in `docs/conventions.md`.
