#!/usr/bin/env bash
# Modal CPU container: cold runs of `compare.py measure ROW` from an empty HF cache and an empty root, base 2ffbfc15 and
# head 64a75db7 alternating, 3 each. Prints one COLD line per launch: side, wall seconds, then the REFERENCE_RESULT.
set -uo pipefail
ROW=$1
BASE=2ffbfc15639dc288163214618e17a2e76d63c1fa HEAD=64a75db738a2f773e86892fc08c5e6d98dc6f8ce
WORK=/tmp/halo-cold
export TMPDIR=$WORK/tmp HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$TMPDIR"
git config --global --add safe.directory '*'
echo "==== host"; date -u; nproc; lscpu | grep -E 'Model name' || true
git clone -q /in/halo.bundle "$WORK/head" && git -C "$WORK/head" checkout -q "$HEAD"
git clone -q /in/halo.bundle "$WORK/base" && git -C "$WORK/base" checkout -q "$BASE"
echo "head $(git -C $WORK/head rev-parse HEAD) base $(git -C $WORK/base rev-parse HEAD)"
for round in 1 2 3; do
  order="base head"; [ $((round % 2)) -eq 0 ] && order="head base"
  for side in $order; do
    run=$WORK/runs/$side-$round
    rm -rf "$run"; mkdir -p "$run"
    cd "$WORK/$side"
    start=$(date +%s.%N)
    HF_HOME=$run/hf python scripts/benchmarks/reference/compare.py measure "$ROW" --root "$run/root" > "$run/log" 2>&1
    rc=$?
    end=$(date +%s.%N)
    wall=$(python -c "print(f'{$end - $start:.1f}')")
    result=$(grep '^REFERENCE_RESULT' "$run/log" | tail -1)
    echo "COLD $ROW R$round $side rc=$rc wall_s=$wall $result"
    [ $rc -ne 0 ] && tail -15 "$run/log"
    rm -rf "$run/hf" "$run/root"
  done
done
echo "==== done"
