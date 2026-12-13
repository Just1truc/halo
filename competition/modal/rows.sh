#!/usr/bin/env bash
# Modal CPU container: the given reference rows, base 2ffbfc15 vs head 64a75db7, through compare.py run.
set -uo pipefail
BASE=2ffbfc15639dc288163214618e17a2e76d63c1fa
WORK=/tmp/halo-job
export HF_HOME=$WORK/hf TMPDIR=$WORK/tmp HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$TMPDIR"
git config --global --add safe.directory '*'
echo "==== host"; date -u; nproc; lscpu | grep -E 'Model name' || true
git clone -q -b tokenization-native /in/halo.bundle "$WORK/halo" && cd "$WORK/halo"
HEAD_SHA=$(git rev-parse HEAD); echo "head $HEAD_SHA base $BASE"
[[ "$HEAD_SHA" != 64a75db738a2f773e86892fc08c5e6d98dc6f8ce ]] && { echo "unexpected head"; exit 1; }
for ROW in "$@"; do
  echo "==== run $ROW"
  python scripts/benchmarks/reference/compare.py run "$ROW" --base "$BASE" --root "$WORK/ref" 2>&1 | grep -v "it/s\]\|B/s\]"
  echo "==== report $ROW"; python scripts/benchmarks/reference/compare.py report "$WORK/ref/results/$ROW"
  echo "==== result.json $ROW"; cat "$WORK/ref/results/$ROW/result.json"; echo
done
echo "==== done"
