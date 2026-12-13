# Conventions

These were agreed in Phase 0 (`docs/phases/phase0_plan.md`) and follow-ups. Every new code change follows them.

## Code style

- **Class-based, modular and easy to read.** Behaviour lives in small classes, each with one job,
  and modules stay focused (one concept per module). Clarity beats cleverness: engineers read this
  code to check the physics.
- Name variables after the physics: `T0_out`, `mdot`, `k_eff`, `f_darcy`, `f_fanning`.
- Use NumPy-style docstrings, with units on every physical argument and return value.
- Tooling: `ruff format`, `ruff check`, `mypy --strict` and `pytest` must all pass before a commit.
  The pre-commit hooks run the first three.

## Units

- Plain SI floats and arrays: m, kg, s, K, Pa, W. **No pint**, because it is too slow in solver
  loops.
- Angles are in degrees at the API (`*_deg`) and radians internally.
- Reactivity is dimensionless Δk/k (0.01 = 1000 pcm). Fields named in pcm say so (`*_pcm`).
- Friction factors are always named `f_darcy` or `f_fanning`, with f_fanning = f_darcy / 4.

## Data containers

- Inputs are `@dataclass(frozen=True, slots=True)` classes in `reactorcore.model`, which validate
  themselves in `__post_init__`. This is the **only** place inputs are validated, so hot loops
  never re-check them.
- Result containers are frozen dataclasses in `reactorcore.results`, with no validation.
- Dict and TOML conversion goes through `reactorcore.serialization.DataclassCodec`. A union of
  dataclasses uses a `kind` key. An unknown key is an error.

## Files

| What | Format | Class |
|---|---|---|
| Scenario | TOML (`schema_version = 1`) | `io.ScenarioFile` |
| Material card | TOML, one per material, id = file stem | `materials.MaterialLibrary` |
| Cross sections | `.npz` arrays + `.toml` metadata sidecar (Phase 3) | — |
| Results | `.npz` fields/profiles, CSV tables, `summary.txt` (Phase 2) | — |

Writing TOML uses our own `io.TomlWriter`, since the stdlib `tomllib` only reads.

## Material data

- Every property has `units` (which must match `materials.PROPERTY_UNITS` exactly), a `source`, and
  `placeholder = true` when the value is not from a verified primary source.
- A result that uses placeholder data lists it in its warnings.
- Tables are interpolated linearly in T and held constant outside their range, with a
  `PROPERTY_RANGE` warning.

## Errors and warnings

- **Exceptions** (`errors.InputError`, `MissingDataError`, `XSLibraryError`) are for the caller to
  fix: malformed input, missing data. Messages give the dotted key path or the file.
- **Results** carry physical outcomes: choking, infeasibility, non-criticality, ṁ = 0.
- **Warnings** are `errors.ModelWarning(code, message, location, severity)` objects, collected in
  the result and forwarded to `logging` (loggers `reactorcore.*`). **No `print`** in the library;
  a test enforces this.

## Architecture

Dependencies flow one way:

```
gas, materials, model  →  geometry, th, neutronics  →  coupling  →  modes  →  io, cli, viz
```

Physics packages never import `io`, `cli`, `viz` or plotting libraries; a test enforces this.
Physics code is pure and deterministic: no global mutable state, no file I/O, no plotting.

## Git

`main` holds approved phases only. Each phase gets its own branch (`phase-N-...`), and the user
reviews it before it is merged.
