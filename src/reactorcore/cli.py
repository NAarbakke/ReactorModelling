"""Command-line interface: ``reactorcore <command> ...``.

Phase 1 provides ``validate``, which loads a scenario, resolves its materials and lists any
placeholder data. ``run`` (evaluate, capability, size, sweep) arrives in Phase 2 and later.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from reactorcore.errors import ReactorModelError
from reactorcore.io.scenario_file import ScenarioFile
from reactorcore.materials.loader import MaterialLibrary

__all__ = ["CommandLine", "main"]


class CommandLine:
    """The ``reactorcore`` command. Each subcommand is one method, returning an exit code."""

    EXIT_OK = 0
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


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``reactorcore`` console script."""
    return CommandLine().run(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
