#!/usr/bin/env bash
# the paper, checks asked for by the pre-submission review: natural-frequency replay and extra seeds.
#
#   SIM_GPU=1 bash scripts/run_review_checks.sh replay     # 48 jobs (scripts/review_jobs.py replay)
#   SIM_GPU=1 bash scripts/run_review_checks.sh seeds      # 42 jobs (scripts/review_jobs.py seeds)
#
# Each job reruns a stored run with its own arguments and one seed (scripts/rerun_from_json.py); results go to
# results/online/natural-replay/ or results/online/extra-seeds/, logs to logs/review-<mode>-*.log; jobs whose output
# exists are skipped.  Then scripts/review_analysis.py <mode> writes logs/review-<mode>.log.
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
mode=${1:?replay or seeds}
export CUDA_VISIBLE_DEVICES=${SIM_GPU:-1}
mkdir -p logs
started=$(date +%s); n=0
while IFS=$'\t' read -r out cmd; do
  [ -f "$out" ] && continue
  mkdir -p "$(dirname "$out")"
  while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-12}" ]; do wait -n || true; done
  log="logs/review-$mode-$(basename "$(dirname "$out")")-$(basename "$out" .json).log"
  bash -c "$cmd" > "$log" 2>&1 &
  n=$((n + 1))
done < <(python3 scripts/review_jobs.py "$mode")
wait
fail=$( (grep -lE "Traceback|Error" logs/review-$mode-*.log 2>/dev/null || true) | wc -l)
echo "$n jobs done in $(( $(date +%s) - started )) s, $fail failed (logs/review-$mode-*.log)"
[ "$fail" -eq 0 ] || exit 1
python3 scripts/review_analysis.py "$mode" | tee "logs/review-$mode.log"
