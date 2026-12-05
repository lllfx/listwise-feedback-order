#!/usr/bin/env bash
# the paper, natural-replay extension (docs/the paper-replay-extension-preregistration.md, E1-E4):
#
#   GPUS="0 1 2" MAX_JOBS=12 bash scripts/run_replay_extension.sh
#
# Stage 1: fixed rates (seeds 0-5), the rate grid (seeds 0-2) and right-only (seeds 0-5); stage 2: seeds 3-5 at the
# validation-selected rates; then scripts/replay_extension_analysis.py writes logs/replay-ext.log and
# results/online/replay-ext/summary.json.  Jobs whose output exists are skipped, so the script can be rerun after a stop.
# Defaults keep to GPUs 0-2 so that other work on GPUs 3-7 is not disturbed.
set -euo pipefail
ROOT_DIR=${IRIS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$ROOT_DIR"
read -r -a gpus <<< "${GPUS:-0 1 2}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p logs
git rev-parse HEAD > logs/replay-ext-commit.txt
started=$(date +%s)
run_stage() {
  local stage=$1 n=0
  while IFS=$'\t' read -r out cmd; do
    [ -f "$out" ] && continue
    mkdir -p "$(dirname "$out")"
    while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-12}" ]; do wait -n || true; done
    log="logs/replay-ext-$(basename "$(dirname "$out")")-$(basename "$out" .json).log"
    CUDA_VISIBLE_DEVICES=${gpus[$((n % ${#gpus[@]}))]} bash -c "$cmd" > "$log" 2>&1 &
    n=$((n + 1))
  done < <(python3 scripts/replay_extension_jobs.py "$stage")
  wait
  local fail
  fail=$( (grep -lE "Traceback|Error" logs/replay-ext-*.log 2>/dev/null || true) | wc -l)
  echo "$(date -Is) $stage: $n jobs started, $fail failed logs, $(( $(date +%s) - started )) s elapsed"
  [ "$fail" -eq 0 ] || exit 1
}
run_stage stage1
python3 scripts/replay_extension_jobs.py selected | tee logs/replay-ext-selected.log
run_stage stage2
python3 scripts/replay_extension_analysis.py | tee logs/replay-ext.log
echo "$(date -Is) replay extension complete"
