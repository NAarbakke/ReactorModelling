"""Calibrate the diffusion drum blend weight w(θ) against full OpenMC (explicit drums).

Runs in the ``openmc`` conda environment::

    OPENMC_CROSS_SECTIONS=$PWD/nuclear_data/endfb-viii.0-hdf5/cross_sections.xml \\
    PYTHONPATH=src ~/miniconda3/bin/conda run -n openmc python tools/drum_worth_curve.py \\
        --known 0=0.93924 90=0.99294 180=1.05252

OpenMC runs the design at every angle in ``--thetas`` not given with ``--known`` (k from an
earlier run with the same design, library and temperature, e.g. the cross-check). The worth
fractions F(θ) = (ρ(θ) − ρ(0°))/(ρ(180°) − ρ(0°)) are then matched by the diffusion model
(``reactorcore.neutronics.drum_curve``). The resulting ``[design.drums.weight_curve]`` table is
printed and written to ``--out``. It fixes the shape of the worth curve, not the total worth.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--scenario", type=Path, default=None)
    p.add_argument("--library", default="endfb80_8g")
    p.add_argument("--temperature", type=float, default=900.0)
    p.add_argument("--thetas", type=float, nargs="+", default=[0, 30, 60, 90, 120, 150, 180])
    p.add_argument("--known", nargs="*", default=[], help="THETA=K from earlier OpenMC runs")
    p.add_argument("--particles", type=int, default=20_000)
    p.add_argument("--batches", type=int, default=150)
    p.add_argument("--inactive", type=int, default=50)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--workdir", type=Path, default=ROOT / "openmc_runs/drumcurve")
    p.add_argument("--out", type=Path, default=ROOT / "build/drum_weight_curve.toml")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    from reactorcore.io import ScenarioFile
    from reactorcore.io.toml_writer import TomlWriter
    from reactorcore.montecarlo.crosscheck import OpenMCCrossCheck
    from reactorcore.montecarlo.mgxs import RunSettings
    from reactorcore.neutronics.drum_curve import DrumCurveCalibration
    from reactorcore.neutronics.layout import drum_weight
    from reactorcore.neutronics.model import CoreNeutronics
    from reactorcore.neutronics.xslib import XSLibrary

    scenario = ScenarioFile.load(args.scenario or ScenarioFile.reference_path())
    design = scenario.design
    if design.drums is None:
        raise SystemExit("the design has no drums")
    plain = dataclasses.replace(design, drums=dataclasses.replace(design.drums, weight_curve=None))
    library = XSLibrary.load(ROOT / "src/reactorcore/data/xs" / args.library)

    k: dict[float, float] = {}
    for item in args.known:
        theta, _, value = item.partition("=")
        k[float(theta)] = float(value)
    run = RunSettings(args.particles, args.batches, args.inactive, threads=args.threads)
    check = OpenMCCrossCheck(plain, library, args.temperature, args.workdir, run)
    for theta in sorted(set(args.thetas) - set(k)):
        t0 = time.perf_counter()
        k[theta], std, _ = check.openmc_point(theta)
        print(
            f"OpenMC θ = {theta:.0f}°: k = {k[theta]:.5f} ± {1e5 * std:.0f} pcm "
            f"({time.perf_counter() - t0:.0f} s)",
            flush=True,
        )

    temps = {m: args.temperature for m in library.tables}
    calib = DrumCurveCalibration(CoreNeutronics(plain, library), temps)
    source = (
        f"calibrated to OpenMC (explicit drums) by tools/drum_worth_curve.py: design "
        f"'{scenario.name}', library {args.library}, every material at {args.temperature:.0f} K"
    )
    curve = calib.fit(k, source)

    F = calib.worth_fractions(k)
    print("\nθ [°]   k OpenMC   F OpenMC   F diffusion (cosine)   w cosine   w fitted")
    for theta, w in zip(curve.theta_deg, curve.weight, strict=True):
        print(
            f"{theta:5.0f}   {k[theta]:.5f}   {F[theta]:8.3f}   "
            f"{calib._diffusion_fraction(theta):20.3f}   {drum_weight(theta):8.3f}   {w:8.4f}"
        )

    text = TomlWriter().dumps(
        {"design": {"drums": {"weight_curve": dataclasses.asdict(curve)}}},
        header="drum blend weight curve: paste into the scenario's [design.drums]",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"\n{text}\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
