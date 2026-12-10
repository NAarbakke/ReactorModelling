"""Generate a multigroup cross-section library with OpenMC from a scenario's design.

Runs in the ``openmc`` conda environment (OpenMC is not a runtime dependency)::

    OPENMC_CROSS_SECTIONS=$PWD/nuclear_data/endfb-viii.0-hdf5/cross_sections.xml \\
    PYTHONPATH=src ~/miniconda3/bin/conda run -n openmc python tools/generate_xs.py \\
        --library endfb80_8g --temperatures 600 900 1200 1500 --enrichments 0.10 0.15 0.1975

Every (enrichment, temperature) point is one OpenMC eigenvalue run of the explicit core
(``reactorcore.montecarlo``); the per-material constants are written to
``src/reactorcore/data/xs/<library>.{npz,toml}`` (or ``--out``). Nuclear data from
``tools/get_nuclear_data.sh``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--scenario", type=Path, default=None, help="scenario TOML (default: reference)")
    p.add_argument("--library", default="endfb80_8g", help="library id (file stem)")
    p.add_argument("--temperatures", type=float, nargs="+", default=[600.0, 900.0, 1200.0, 1500.0])
    p.add_argument(
        "--enrichments",
        type=float,
        nargs="+",
        default=None,
        help="U-235 atom fractions (default: the design's)",
    )
    p.add_argument("--particles", type=int, default=20_000)
    p.add_argument("--batches", type=int, default=150)
    p.add_argument("--inactive", type=int, default=50)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--out", type=Path, default=ROOT / "src/reactorcore/data/xs")
    p.add_argument("--workdir", type=Path, default=ROOT / "build/openmc")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not os.environ.get("OPENMC_CROSS_SECTIONS"):
        default = ROOT / "nuclear_data/endfb-viii.0-hdf5/cross_sections.xml"
        if not default.exists():
            print("set OPENMC_CROSS_SECTIONS or run tools/get_nuclear_data.sh", file=sys.stderr)
            return 2
        os.environ["OPENMC_CROSS_SECTIONS"] = str(default)

    from reactorcore.io import ScenarioFile, XSLibraryWriter
    from reactorcore.montecarlo.mgxs import MGXSGenerator, RunSettings

    scenario = ScenarioFile.load(args.scenario or ScenarioFile.reference_path())
    design = scenario.design
    enrichments = args.enrichments or [design.fuel.enrichment]
    run = RunSettings(args.particles, args.batches, args.inactive, threads=args.threads)
    gen = MGXSGenerator(design, args.workdir / args.library, run=run)
    t0 = time.time()
    library = gen.generate(
        args.library,
        args.temperatures,
        enrichments,
        metadata={"scenario": scenario.name},
    )
    npz, toml = XSLibraryWriter().write(library, args.out / args.library)
    print(f"wrote {npz} and {toml} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
