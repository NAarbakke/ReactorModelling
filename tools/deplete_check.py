"""Check the mission burnup model against OpenMC depletion (openmc.deplete) of the reference design.

Runs in the ``openmc`` conda environment::

    OPENMC_CROSS_SECTIONS=$PWD/nuclear_data/endfb-viii.0-hdf5/cross_sections.xml \\
    PYTHONPATH=src ~/miniconda3/bin/conda run -n openmc python tools/deplete_check.py

Both sides use the same conditions:

* the reference design at its demand power;
* every material at --temperature, drums at the design's angle;
* the same output times.

OpenMC:

* the explicit core with the full ENDF/B-VIII.0 fast chain (3 820 nuclides);
* every fuel region material is depletable, with its volume from the diffusion layout;
* CE/CM predictor-corrector, fission-Q normalisation.

reactorcore: ``MissionBurnup`` on the diffusion model.

Reports Δρ(t) and the end-of-mission inventories. The numbers are reported, not tuned. Writes
``openmc_runs/deplete/comparison.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NUCLIDES = ("U235", "U239", "Np239", "Pu239", "I135", "Xe135", "Nd149", "Pm149", "Sm149")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", default="endfb80_8g")
    p.add_argument("--temperature", type=float, default=900.0)
    p.add_argument("--hours", type=float, nargs="+", default=[3, 3, 6, 12, 24])
    p.add_argument("--particles", type=int, default=30_000)
    p.add_argument("--batches", type=int, default=200)
    p.add_argument("--inactive", type=int, default=50)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--workdir", type=Path, default=ROOT / "openmc_runs/deplete")
    p.add_argument(
        "--chain", type=Path, default=ROOT / "nuclear_data/chains/chain_endfb80_fast.xml"
    )
    p.add_argument("--reuse", action="store_true", help="read depletion_results.h5 if present")
    args = p.parse_args(argv)
    if not os.environ.get("OPENMC_CROSS_SECTIONS"):
        os.environ["OPENMC_CROSS_SECTIONS"] = str(
            ROOT / "nuclear_data/endfb-viii.0-hdf5/cross_sections.xml"
        )

    import openmc
    import openmc.deplete

    from reactorcore.depletion.chain import ShortChain
    from reactorcore.depletion.micro import MicroXS
    from reactorcore.depletion.mission import MissionBurnup, NeutronicsState
    from reactorcore.io import ScenarioFile
    from reactorcore.materials import MaterialLibrary
    from reactorcore.montecarlo.core_model import MaterialState, OpenMCCoreModel
    from reactorcore.neutronics.model import CoreNeutronics
    from reactorcore.neutronics.regions import XSRegions
    from reactorcore.neutronics.xslib import XSLibrary

    scn = ScenarioFile.load(ScenarioFile.reference_path())
    design, P = scn.design, float(scn.demand.P)
    fuel = design.fuel.material
    times_s = np.concatenate([[0.0], np.cumsum(args.hours)]) * 3600.0

    # --- reactorcore ------------------------------------------------------------------------
    library = XSLibrary.load(ROOT / "src/reactorcore/data/xs" / args.library)
    neutronics = CoreNeutronics(design, library)
    layout = neutronics.layout
    theta = design.drums.theta_deg if design.drums else 0.0
    temps = {m: args.temperature for m in library.tables}
    sol = neutronics.solve(theta, temps, tol_k=1e-9)
    burn = MissionBurnup(
        neutronics,
        MaterialLibrary().get(fuel).composition,
        MicroXS.bundled(args.library),
        ShortChain.bundled(),
    ).run(NeutronicsState(theta, temps, {}, sol), P, float(times_s[-1]), times_s=times_s)

    # --- OpenMC -----------------------------------------------------------------------------
    args.workdir.mkdir(parents=True, exist_ok=True)
    h5 = args.workdir / "depletion_results.h5"
    if not (args.reuse and h5.exists()):
        states = {
            m: MaterialState(args.temperature, design.fuel.enrichment if m == fuel else None)
            for m in OpenMCCoreModel._material_ids(design)
        }
        core = OpenMCCoreModel(design, states)
        frac = layout.fractions(theta)[fuel]
        vol = layout.mesh.volumes
        for region, mask in layout.region_masks(fuel).items():
            key = XSRegions.key(fuel, region)
            if key not in core.materials:
                if np.any(frac[mask] > 0):
                    raise SystemExit(f"fuel in region {region} has no OpenMC material")
                continue
            mat = core.materials[key]
            mat.depletable = True
            mat.volume = float(np.sum(frac[mask] * vol[mask])) * 1e6  # cm³
        model = core.model(args.particles, args.batches, args.inactive)
        cwd = os.getcwd()
        os.chdir(args.workdir)
        try:
            op = openmc.deplete.CoupledOperator(model, chain_file=str(args.chain))
            t0 = time.perf_counter()
            integrator = openmc.deplete.CECMIntegrator(
                op, list(args.hours), power=P, timestep_units="h"
            )
            integrator.integrate()
            print(f"OpenMC depletion: {time.perf_counter() - t0:.0f} s")
        finally:
            os.chdir(cwd)
    res = openmc.deplete.Results(str(h5))
    t_omc, k = res.get_keff()
    k_n, k_s = k[:, 0], k[:, 1]
    rho = 1e5 * (1.0 - 1.0 / k_n)
    drho_omc = rho - rho[0]
    drho_std = np.sqrt((1e5 * k_s / k_n**2) ** 2 + (1e5 * k_s[0] / k_n[0] ** 2) ** 2)
    drho_std[0] = 0.0
    mats = [m for m in res[0].index_mat]
    omc_inv = {}
    for nuc in NUCLIDES:
        atoms = sum(res.get_atoms(m, nuc)[1] for m in mats)
        omc_inv[nuc] = atoms
    mass = {n: float("".join(c for c in n if c.isdigit())) for n in NUCLIDES}
    to_g = {n: mass[n] / 6.02214076e23 for n in NUCLIDES}

    print(f"\n{'t [h]':>6} {'k OpenMC':>10} {'Δρ OpenMC [pcm]':>18} {'Δρ reactorcore [pcm]':>22}")
    for i, t in enumerate(t_omc):
        print(
            f"{t / 3600:6.1f} {k_n[i]:10.5f} {drho_omc[i]:10.1f} ± {drho_std[i]:5.1f} "
            f"{burn.delta_rho_pcm[i]:22.1f}"
        )
    print(f"\nend of mission ({times_s[-1] / 3600:.0f} h), core totals [g]:")
    print(f"{'nuclide':>8} {'OpenMC':>12} {'reactorcore':>12}")
    u235 = (omc_inv["U235"][0] - omc_inv["U235"][-1]) * to_g["U235"]
    print(f"{'U235 -':>8} {u235:12.4g} {1e3 * burn.u235_consumed_kg:12.4g}")
    for nuc in NUCLIDES[1:]:
        print(f"{nuc:>8} {omc_inv[nuc][-1] * to_g[nuc]:12.4g} {1e3 * burn.inventory_kg[nuc]:12.4g}")
    breakdown = {k: round(v, 1) for k, v in burn.breakdown_pcm.items()}
    print("reactorcore breakdown at the end [pcm]:", breakdown)

    out = {
        "conditions": {
            "design": scn.name,
            "power_W": P,
            "temperature_K": args.temperature,
            "theta_deg": theta,
            "particles": args.particles,
            "batches": args.batches,
            "inactive": args.inactive,
            "chain": "ENDF/B-VIII.0 fast (openmc.org/data)",
        },
        "times_h": (t_omc / 3600).tolist(),
        "k_openmc": k_n.tolist(),
        "k_openmc_std": k_s.tolist(),
        "drho_openmc_pcm": drho_omc.tolist(),
        "drho_openmc_std_pcm": drho_std.tolist(),
        "drho_reactorcore_pcm": burn.delta_rho_pcm.tolist(),
        "breakdown_reactorcore_pcm": burn.breakdown_pcm,
        "end_inventory_g": {
            "openmc": {"U235_consumed": u235}
            | {n: float(omc_inv[n][-1] * to_g[n]) for n in NUCLIDES[1:]},
            "reactorcore": {"U235_consumed": 1e3 * burn.u235_consumed_kg}
            | {n: 1e3 * burn.inventory_kg[n] for n in NUCLIDES[1:]},
        },
    }
    (args.workdir / "comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.workdir / 'comparison.json'}")


if __name__ == "__main__":
    main()
