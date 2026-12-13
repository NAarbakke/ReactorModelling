#!/usr/bin/env bash
# Download and unpack the official OpenMC ENDF/B-VIII.0 HDF5 library into ./nuclear_data/.
# Source: https://openmc.org/data/ ("Official Data Libraries", ENDF/B-VIII.0; NJOY 2016.68;
# incident-neutron data at 250, 293.6, 600, 900, 1200 and 2500 K).
# Resumable: rerun after an interruption. Only needed for tools/generate_xs.py and openmc tests.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/nuclear_data"
URL="https://anl.box.com/shared/static/uhbxlrx7hvxqw27psymfbhi7bx7s6u6a.xz"
ARCHIVE="$DEST/endfb80.tar.xz"
SIZE=3383607420  # bytes, from the server on 2026-12-10

mkdir -p "$DEST"

# ENDF/B-VIII.0 depletion chain, fast spectrum (openmc.org/data), for mission burnup (Phase 6)
CHAIN="$DEST/chains/chain_endfb80_fast.xml"
if [ ! -f "$CHAIN" ]; then
    mkdir -p "$DEST/chains"
    curl -fL --retry 10 -o "$CHAIN" "https://anl.box.com/shared/static/x3kp739hr5upmeqpbwx9zk9ep04fnmtg.xml"
fi

if [ -n "$(find "$DEST" -name cross_sections.xml -print -quit)" ]; then
    echo "already unpacked: $(find "$DEST" -name cross_sections.xml -print -quit)"
    exit 0
fi
if [ ! -f "$ARCHIVE" ] || [ "$(stat -c %s "$ARCHIVE")" -lt "$SIZE" ]; then
    curl -fL --retry 10 --retry-all-errors -C - -o "$ARCHIVE" "$URL"
fi
[ "$(stat -c %s "$ARCHIVE")" -eq "$SIZE" ] || { echo "size mismatch for $ARCHIVE" >&2; exit 1; }
tar -xJf "$ARCHIVE" -C "$DEST"
rm "$ARCHIVE"
echo "cross_sections.xml: $(find "$DEST" -name cross_sections.xml -print -quit)"
