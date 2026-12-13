#!/usr/bin/env bash
# Modal H200 job: both preparation rows (tokenization, data-processing), base 2ffbfc15 vs head, then lint and tests in the
# image after the measurements. Everything prints to the job log between ==== markers.
set -uo pipefail
BASE=2ffbfc15639dc288163214618e17a2e76d63c1fa
WORK=/tmp/halo-job
export HF_HOME=$WORK/hf TMPDIR=$WORK/tmp HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$TMPDIR"
git config --global --add safe.directory '*'
echo "==== host"; date -u; nproc; cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
nvidia-smi --query-gpu=name,driver_version --format=csv || true
git clone -q -b tokenization-native /in/halo.bundle "$WORK/halo" && cd "$WORK/halo"
HEAD_SHA=$(git rev-parse HEAD); echo "head $HEAD_SHA base $BASE"
[[ "$HEAD_SHA" != 64a75db738a2f773e86892fc08c5e6d98dc6f8ce ]] && { echo "unexpected head"; exit 1; }
for ROW in gpt-oss-20b-tokenization-cpu16 gpt-oss-20b-data-processing-cpu16; do
  echo "==== run $ROW"
  python scripts/benchmarks/reference/compare.py run "$ROW" --base "$BASE" --root "$WORK/ref" 2>&1 | grep -v "it/s\]\|B/s\]"
  echo "==== report $ROW"; python scripts/benchmarks/reference/compare.py report "$WORK/ref/results/$ROW"
  echo "==== result.json $ROW"; cat "$WORK/ref/results/$ROW/result.json"; echo
done
echo "==== cold run.command"
start=$(date +%s)
HF_HOME=$WORK/hf-cold python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16 \
  --root "$WORK/ref-cold" 2>&1 | grep '^REFERENCE_RESULT'
echo "cold_seconds $(( $(date +%s) - start ))"
echo "==== ruff"
CHANGED=$(git diff --name-only --diff-filter=d "$BASE" -- "*.py")
ruff check $CHANGED && ruff format --check $CHANGED
echo "==== gcc warnings"
gcc -O1 -pthread -std=c11 -Wall -Wextra -shared -fPIC halo/data/pipeline/native_chunk_bpe.c -o /tmp/ncb.so && echo "gcc clean"
echo "==== pytest conventions + touched data tests"
pytest -m cpu -q -p no:cacheprovider tests/cpu/conventions tests/cpu/data/test_cache_file_naming.py \
  tests/cpu/data/test_tokenizer_content_sig_fallback.py tests/cpu/data/test_map_callable_pickling.py \
  tests/cpu/data/test_chunk_cached_bpe.py tests/cpu/data/test_native_chunk_bpe.py \
  tests/cpu/data/test_text_batch_tokenization.py tests/cpu/data/test_rejection_sentinels.py \
  tests/cpu/data/test_coordinated_threaded_map.py -rfE 2>&1 | grep -E '^(FAILED|ERROR) |passed|failed'
echo "==== done"
