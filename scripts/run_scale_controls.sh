#!/usr/bin/env bash
# the paper, controls added after the second review (scripts/scale_control_jobs.py describes each):
#
#   bash scripts/run_scale_controls.sh temperature   # T = 8 slot bias at the T = 1 learning rates divided by 8 (45 jobs)
#   bash scripts/run_scale_controls.sh replay        # natural replay on MovieLens, learning rate re-selected (72 jobs)
#   bash scripts/run_scale_controls.sh clamp         # unlikelihood runs again with --log-train-stats (21 jobs)
#   bash scripts/run_scale_controls.sh mf            # mean field of the temperature intervention at matched step size
#   bash scripts/run_scale_controls.sh perm-export   # each judge's test_idd in 4 random candidate orders (20 exports, ~45 min)
#   bash scripts/run_scale_controls.sh perm          # the runs of tab:families (a), evaluated in those orders too (210 jobs)
#
# Jobs are spread round-robin over the GPUs in GPUS (default 0-7), MAX_JOBS at a time; jobs whose output exists are
# skipped; logs go to logs/scale-<mode>-*.log.  Then scripts/scale_control_analysis.py <mode> writes logs/scale-<mode>.log.
set -euo pipefail
ROOT_DIR=${IRIS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$ROOT_DIR"
mode=${1:?temperature, replay, clamp, mf, perm-export or perm}
read -r -a gpus <<< "${GPUS:-0 1 2 3 4 5 6 7}"
if [ "$mode" = perm-export ]; then MAX_JOBS=${MAX_JOBS:-${#gpus[@]}}; fi  # one judge per GPU at a time
mkdir -p logs
started=$(date +%s)
if [ "$mode" = mf ]; then  # every (temperature, step, loss) path as its own process, round-robin over the GPUs
  n=0
  for v in "1 1" "8 1" "8 1/8" "8 1/64"; do
    for loss in full unlikelihood uniform-mass right-only unlikelihood+IPS; do
      set -- $v; f="results/online/temperature-scale-mf/$1-$(python3 -c "print(f'{eval(\"$2\"):g}')")-$loss.json"
      [ -f "$f" ] && continue
      CUDA_VISIBLE_DEVICES=${gpus[$((n % ${#gpus[@]}))]} python3 scripts/temperature_scale_mf.py --one "$1" "$2" "$loss" \
        > "logs/scale-mf-$1-${2//\//_}-$loss.log" 2>&1 &
      n=$((n + 1))
    done
  done
  wait
  python3 scripts/temperature_scale_mf.py --merge 2>&1 | tee logs/scale-mf.log
  echo "$n paths done in $(( $(date +%s) - started )) s"; exit 0
fi
n=0
while IFS=$'\t' read -r out cmd; do
  [ -f "$out" ] && continue
  mkdir -p "$(dirname "$out")"
  while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-32}" ]; do wait -n || true; done
  stem=$(basename "$out"); log="logs/scale-$mode-$(basename "$(dirname "$out")")-${stem%.*}.log"  # several judges share file names
  CUDA_VISIBLE_DEVICES=${gpus[$((n % ${#gpus[@]}))]} bash -c "$cmd" > "$log" 2>&1 &
  n=$((n + 1))
done < <(python3 scripts/scale_control_jobs.py "$mode")
wait
fail=$( (grep -lE "Traceback|Error" logs/scale-$mode-*.log 2>/dev/null || true) | wc -l)
echo "$n jobs done in $(( $(date +%s) - started )) s, $fail failed (logs/scale-$mode-*.log)"
[ "$fail" -eq 0 ] || exit 1
python3 scripts/scale_control_analysis.py "$mode" | tee "logs/scale-$mode.log"
