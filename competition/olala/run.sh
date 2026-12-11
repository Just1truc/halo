#!/usr/bin/env bash
# Olala SFT step time: the base commit and the submission measured in one job, on the same fixed batch. Prints one
# REFERENCE_RESULT line per side. Run from the root of the checkout: bash competition/olala/run.sh
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=${OLALA_OUT:-$(mktemp -d)}
mkdir -p "$out"

for side in baseline optimized; do
  flag=1
  [ "$side" = baseline ] && flag=0
  echo "--- $side (HALO_OLALA_PATCHES=$flag) ---"
  HALO_OLALA_PATCHES=$flag python "$here/bench.py" --out "$out/$side.json"
done
echo "outputs in $out"
