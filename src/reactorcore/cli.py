"""Command-line interface: ``reactorcore <command> ...``.

* ``validate`` loads a scenario, resolves its materials and lists any placeholder data.
* ``run`` solves a scenario in one mode and writes the result files:

  - ``evaluate`` (default): the scenario's operating point;
  - ``capability``: P_max at the scenario's inlet state (``capability.txt`` plus the result
    files at P_max);
  - ``sweep``: a grid over two scenario fields, ``--x PATH=v1,v2,... --y PATH=...``
    (``sweep.npz``, ``sweep.csv``);
  - ``size``: the lightest design with ``--var PATH=lo:hi`` (paths below ``design``) feasible at
    the scenario's operating point (``size.txt``, and ``scenario.toml`` holds the sized design).

Exit codes: 0 = solved and feasible, 1 = solved but infeasible, 2 = input error.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

import numpy as np

from reactorcore.errors import InputError, ReactorModelError
from reactorcore.io.flood_io import FloodText
from reactorcore.io.results_io import ResultWriter
from reactorcore.io.scenario_file import ScenarioFile
from reactorcore.materials.loader import MaterialLibrary
from reactorcore.model import Demand
from reactorcore.model.scenario import Scenario
from reactorcore.modes import CoreModel, FloodAnalysis, Sweep, SweepAxis, capability, size
from reactorcore.results import CoreResult

__all__ = ["CommandLine", "main"]


class CommandLine:
    """The ``reactorcore`` command. Each subcommand is one method, returning an exit code."""

    EXIT_OK = 0
    EXIT_INFEASIBLE = 1
    EXIT_INPUT_ERROR = 2

    def __init__(self, out: TextIO | None = None, err: TextIO | None = None) -> None:
        self.out = out or sys.stdout
        self.err = err or sys.stderr

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog="reactorcore", description="Air-cooled fast reactor core model"
        )
        parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
        sub = parser.add_subparsers(dest="command", required=True)

        validate = sub.add_parser("validate", help="check a scenario file and its materials")
        validate.add_argument("scenario", type=Path)
        validate.add_argument(
            "--materials",
            type=Path,
            action="append",
            default=[],
            help="extra material-card directory (searched before the bundled cards)",
        )

        run = sub.add_parser("run", help="evaluate a scenario and write the results")
        run.add_argument("scenario", type=Path)
        run.add_argument("-o", "--outdir", type=Path, required=True, help="output directory")
        run.add_argument(
            "--mode",
            choices=["evaluate", "capability", "sweep", "size", "flood"],
            default="evaluate",
        )
        run.add_argument("--x", help="sweep: PATH=v1,v2,... (scenario field, e.g. demand.P)")
        run.add_argument("--y", help="sweep: PATH=v1,v2,...")
        run.add_argument(
            "--var",
            action="append",
            default=[],
            help="size: PATH=lo:hi below design (e.g. channels.pitch=0.004:0.006); repeatable",
        )
        run.add_argument(
            "--objective", choices=["min_mass", "min_fissile_mass"], default="min_mass"
        )
        run.add_argument("--n-initial", type=int, default=None, help="size: coarse grid points")
        run.add_argument("--max-iter", type=int, default=30, help="size: optimiser iterations")

        serve = sub.add_parser("serve", help="start the interactive site on this machine")
        serve.add_argument("--port", type=int, default=8765)
        serve.add_argument(
            "--static", type=Path, default=None, help="built front end (default: web/dist)"
        )
        serve.add_argument("--no-browser", action="store_true", help="do not open a browser")
        serve.add_argument(
            "--no-warmup", action="store_true", help="skip loading the compiled kernels first"
        )
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        """Parse ``argv`` and dispatch. Input errors are printed, with exit code 2."""
        args = self.build_parser().parse_args(argv)
        logging.basicConfig(
            level=logging.DEBUG if args.verbose else logging.WARNING,
            format="%(levelname)s %(name)s: %(message)s",
        )
        try:
            return int(getattr(self, f"cmd_{args.command}")(args))
        except ReactorModelError as exc:
            self.err.write(f"error: {exc}\n")
            return self.EXIT_INPUT_ERROR

    def cmd_validate(self, args: argparse.Namespace) -> int:
        """Load the scenario and its materials, and report placeholder data."""
        scenario = ScenarioFile.load(args.scenario)
        library = MaterialLibrary([*args.materials, MaterialLibrary.bundled_dir()])
        cards = library.get_many(scenario.design.material_ids())
        self.out.write(f"scenario '{scenario.name}': OK\n")
        if scenario.description:
            self.out.write(f"  {scenario.description}\n")
        for cid, card in cards.items():
            placeholders = card.placeholder_properties()
            status = f"PLACEHOLDER: {', '.join(placeholders)}" if placeholders else "sourced"
            self.out.write(f"  material {cid:<8} v{card.version:<5} {card.category:<10} {status}\n")
        return self.EXIT_OK

    def cmd_run(self, args: argparse.Namespace) -> int:
        """Solve the scenario in ``args.mode`` and write its files into ``args.outdir``."""
        scenario = ScenarioFile.load(args.scenario)
        return int(getattr(self, f"_run_{args.mode}")(scenario, args))

    def _verdict(self, scenario: Scenario, result: CoreResult, outdir: Path) -> int:
        verdict = "feasible" if result.feasible else f"INFEASIBLE ({result.infeasible_reason})"
        self.out.write(f"scenario '{scenario.name}': {verdict}; binding: {result.binding}\n")
        self.out.write(f"results written to {outdir}\n")
        return self.EXIT_OK if result.feasible else self.EXIT_INFEASIBLE

    def _run_evaluate(self, scenario: Scenario, args: argparse.Namespace) -> int:
        result = CoreModel(scenario).evaluate()
        ResultWriter().write(result, args.outdir, scenario)
        return self._verdict(scenario, result, args.outdir)

    def _run_capability(self, scenario: Scenario, args: argparse.Namespace) -> int:
        scn = scenario
        cap = capability(
            scn.inlet, scn.design, scn.limits, scn.settings, scn.hot_channel_factors, scn.mission
        )
        at_max = dataclasses.replace(scn, demand=Demand(P=cap.result.P))
        ResultWriter().write(cap.result, args.outdir, at_max)
        lines = [
            f"P_max = {cap.P_max / 1e6:.4f} MW (binding: {cap.binding})",
            f"{cap.evaluations} evaluations",
            "P [MW]  feasible",
            *(f"{P / 1e6:10.4f}  {ok}" for P, ok in cap.history),
        ]
        (Path(args.outdir) / "capability.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.out.write(lines[0] + "\n")
        return self.EXIT_OK if cap.P_max > 0.0 else self.EXIT_INFEASIBLE

    @staticmethod
    def _axis(spec: str | None, flag: str) -> SweepAxis:
        if not spec or "=" not in spec:
            raise InputError(f"sweep: give {flag} PATH=v1,v2,...")
        path, _, values = spec.partition("=")
        try:
            numbers = tuple(float(v) for v in values.split(",") if v.strip())
        except ValueError:
            raise InputError(f"sweep: {flag} values must be numbers: '{values}'") from None
        return SweepAxis(path.strip(), numbers)

    def _run_sweep(self, scenario: Scenario, args: argparse.Namespace) -> int:
        x, y = self._axis(args.x, "--x"), self._axis(args.y, "--y")
        total = len(x.values) * len(y.values)

        def progress(done: int, n: int) -> None:
            self.err.write(f"\rsweep {done}/{n}")
            if done == n:
                self.err.write("\n")

        result = Sweep(scenario, x, y).run(progress=progress)
        out = Path(args.outdir)
        out.mkdir(parents=True, exist_ok=True)
        arrays = {"x": np.array(x.values), "y": np.array(y.values), "feasible": result.feasible}
        arrays |= result.outputs
        np.savez(out / "sweep.npz", **arrays)  # type: ignore[arg-type]
        with (out / "sweep.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([x.path, y.path, "feasible", "binding", *result.outputs])
            for iy, yv in enumerate(y.values):
                for ix, xv in enumerate(x.values):
                    values = [f"{g[iy, ix]:.8g}" for g in result.outputs.values()]
                    writer.writerow(
                        [xv, yv, result.feasible[iy, ix], result.binding[iy, ix], *values]
                    )
        ScenarioFile.save(scenario, out / "scenario.toml", header="base scenario of this sweep")
        self.out.write(f"sweep of {total} points written to {out}\n")
        return self.EXIT_OK

    @staticmethod
    def _bounds(specs: list[str]) -> dict[str, tuple[float, float]]:
        if not specs:
            raise InputError("size: give at least one --var PATH=lo:hi")
        bounds: dict[str, tuple[float, float]] = {}
        for spec in specs:
            path, _, rng = spec.partition("=")
            lo, sep, hi = rng.partition(":")
            if not sep:
                raise InputError(f"size: --var needs PATH=lo:hi, got '{spec}'")
            try:
                bounds[path.strip()] = (float(lo), float(hi))
            except ValueError:
                raise InputError(f"size: bounds must be numbers: '{spec}'") from None
        return bounds

    def _run_size(self, scenario: Scenario, args: argparse.Namespace) -> int:
        scn = scenario
        out = size(
            [(scn.inlet, scn.demand)],
            scn.design,
            self._bounds(args.var),
            scn.limits,
            scn.settings,
            scn.hot_channel_factors,
            args.objective,
            scn.mission,
            n_initial=args.n_initial,
            max_iter=args.max_iter,
        )
        outdir = Path(args.outdir)
        sized = dataclasses.replace(scn, design=out.design)
        if out.results:
            ResultWriter().write(out.results[0], outdir, sized)
        else:
            outdir.mkdir(parents=True, exist_ok=True)
        lines = [
            ("FEASIBLE" if out.feasible else f"INFEASIBLE: {out.reason}"),
            f"{args.objective} = {out.objective:.3f} kg",
            *(f"{k} = {v:.6g}" for k, v in out.variables.items()),
            f"{len(out.samples)} designs evaluated",
        ]
        (outdir / "size.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.out.write("; ".join(lines[:3]) + "\n")
        return self.EXIT_OK if out.feasible else self.EXIT_INFEASIBLE

    def _run_flood(self, scenario: Scenario, args: argparse.Namespace) -> int:
        """Water ingress: exit code 0 if the controls can hold the flooded core subcritical."""
        report = FloodAnalysis(scenario).run()
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        text = FloodText(report).render()
        (outdir / "flood.txt").write_text(text, encoding="utf-8")
        with (outdir / "flood.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(FloodText(report).rows())
        ScenarioFile.save(scenario, outdir / "scenario.toml", header="scenario of this analysis")
        self.out.write(text + f"results written to {outdir}\n")
        return self.EXIT_OK if report.can_be_held else self.EXIT_INFEASIBLE

    # --- serve ------------------------------------------------------------------------------
    HOST = "127.0.0.1"  # local only: the site is not meant to be reachable from the network

    @staticmethod
    def default_static_dir() -> Path:
        """``web/dist`` of the source checkout this package runs from, or of the cwd."""
        repo = Path(__file__).resolve().parents[2] / "web" / "dist"
        return repo if repo.is_dir() else Path.cwd() / "web" / "dist"

    def cmd_serve(self, args: argparse.Namespace) -> int:
        """Run the API and the front end with uvicorn until interrupted."""
        try:
            import uvicorn

            from reactorcore.api import Session, create_app
        except ImportError as exc:
            raise InputError(
                f"the site needs the web extra: pip install -e '.[web]' ({exc})"
            ) from exc
        static = args.static or self.default_static_dir()
        if not (static / "index.html").is_file():
            self.out.write(
                f"no built front end in {static}: the API runs alone. Build it with "
                "'cd web && npm install && npm run build'.\n"
            )
        session = Session()
        if not args.no_warmup:
            self.out.write("loading the compiled kernels and the reference design...\n")
            session.evaluate(ScenarioFile.load(ScenarioFile.reference_path()))
        url = f"http://{self.HOST}:{args.port}"
        self.out.write(f"reactorcore site at {url}  (Ctrl+C to stop)\n")
        if not args.no_browser:
            import threading
            import webbrowser

            threading.Timer(1.0, webbrowser.open, (url,)).start()
        uvicorn.run(create_app(session, static), host=self.HOST, port=args.port)
        session.jobs.shutdown()
        return self.EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``reactorcore`` console script."""
    return CommandLine().run(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
