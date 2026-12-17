"""Microscopic multigroup cross sections of the mission-burnup nuclides, from OpenMC.

Runs in the ``openmc`` conda environment::

    OPENMC_CROSS_SECTIONS=$PWD/nuclear_data/endfb-viii.0-hdf5/cross_sections.xml \\
    PYTHONPATH=src ~/miniconda3/bin/conda run -n openmc python tools/generate_micro_xs.py

One run of the explicit reference design (every material at --temperature, fuel at the design's
enrichment, drums at the design's angle) with the tracked nuclides of the short chain at trace
density in the fuel. Writes ``src/reactorcore/data/xs/<library>_micro.npz``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", default="endfb80_8g")
    p.add_argument("--temperature", type=float, default=900.0)
    p.add_argument("--particles", type=int, default=50_000)
    p.add_argument("--batches", type=int, default=250)
    p.add_argument("--inactive", type=int, default=50)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--workdir", type=Path, default=ROOT / "openmc_runs/micro")
    args = p.parse_args(argv)
    if not os.environ.get("OPENMC_CROSS_SECTIONS"):
        os.environ["OPENMC_CROSS_SECTIONS"] = str(
            ROOT / "nuclear_data/endfb-viii.0-hdf5/cross_sections.xml"
        )

    from reactorcore.io import ScenarioFile
    from reactorcore.montecarlo.mgxs import RunSettings
    from reactorcore.montecarlo.micro import MicroXSGenerator

    chain = tomllib.loads(
        (ROOT / "src/reactorcore/data/depletion/short_chain_endfb80.toml").read_text(
            encoding="utf-8"
        )
    )
    design = ScenarioFile.load(ScenarioFile.reference_path()).design
    run = RunSettings(args.particles, args.batches, args.inactive, threads=args.threads)
    gen = MicroXSGenerator(design, chain["tracked"], args.workdir, run=run)
    t0 = time.perf_counter()
    micro, k, std = gen.run(args.temperature)
    out = ROOT / f"src/reactorcore/data/xs/{args.library}_micro.npz"
    micro.save(out)
    print(f"k = {k:.5f} ± {1e5 * std:.0f} pcm, {time.perf_counter() - t0:.0f} s; wrote {out}")
    for region in micro.regions:
        xe = micro.get(region, "Xe135", "absorption")
        print(f"{region:>12}: Xe-135 σ_a by group [b] " + " ".join(f"{v / 1e-28:.3g}" for v in xe))
    sys.exit(0)


if __name__ == "__main__":
    main()
