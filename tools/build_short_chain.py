"""Write the short depletion chain used for mission burnup from the full ENDF/B-VIII.0 chain.

    tools/get_nuclear_data.sh    # downloads nuclear_data/chains/chain_endfb80_fast.xml
    PYTHONPATH=src .venv/bin/python tools/build_short_chain.py

Tracks the nuclides that change reactivity over a mission of up to 48 h: U-235 burn-up, the
U-238 -> U-239 -> Np-239 -> Pu-239 chain, I-135 -> Xe-135 and Nd-149 -> Pm-149 -> Sm-149. Shorter-
lived precursors (below 30 min) are folded into effective yields
(``reactorcore.depletion.chain_builder``). Yields are the chain's 500 keV sets (fast spectrum).
Writes ``src/reactorcore/data/depletion/short_chain_endfb80.toml``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reactorcore.depletion.chain_builder import ShortChainBuilder  # noqa: E402
from reactorcore.io.toml_writer import TomlWriter  # noqa: E402

TRACKED = ("U235", "U238", "U239", "Np239", "Pu239", "I135", "Xe135", "Nd149", "Pm149", "Sm149")
FISSILE = ("U235", "U238", "Pu239")
CHAIN_URL = "https://anl.box.com/shared/static/x3kp739hr5upmeqpbwx9zk9ep04fnmtg.xml"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--chain", type=Path, default=ROOT / "nuclear_data/chains/chain_endfb80_fast.xml"
    )
    p.add_argument("--energy", type=float, default=5e5, help="fission yield energy [eV]")
    p.add_argument("--short", type=float, default=1800.0, help="fold half-lives below [s]")
    p.add_argument("--horizon-h", type=float, default=48.0)
    p.add_argument(
        "--out", type=Path, default=ROOT / "src/reactorcore/data/depletion/short_chain_endfb80.toml"
    )
    args = p.parse_args(argv)

    b = ShortChainBuilder.from_xml(args.chain, TRACKED, args.short)
    lost = {f: b.lost_feeds(f, args.energy, args.horizon_h * 3600.0) for f in FISSILE}
    if any(lost.values()):
        print(f"warning: yields lost through dropped long-lived precursors: {lost}")
    data: dict[str, object] = {
        "source": (
            f"ENDF/B-VIII.0 depletion chain, fast spectrum (OpenMC data, {CHAIN_URL}), "
            f"collapsed by tools/build_short_chain.py: half-lives below {args.short:.0f} s folded "
            f"into effective yields; fission yields at {args.energy:.0f} eV"
        ),
        "tracked": list(TRACKED),
        "nuclides": {
            n: {
                "half_life_s": b.half_life(n) if b.half_life(n) is not None else "stable",
                "decay": b.decay_targets(n),
                "capture": b.capture_targets(n),
            }
            for n in TRACKED
        },
        "fission_yields": {
            f: {
                "energy_eV": b.yield_energy(f, args.energy),
                **{k: v for k, v in b.fission_yields(f, args.energy).items() if v > 0.0},
            }
            for f in FISSILE
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        TomlWriter().dumps(data, header="Short depletion chain for missions <= 48 h"),
        encoding="utf-8",
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
