#!/usr/bin/env bash
# Extend the MovieLens natural-frequency slot-bias comparison from three to six seeds.
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
mkdir -p logs
export CUDA_VISIBLE_DEVICES=${SIM_GPU:-1}
started=$(date +%s)
jobs=0
while IFS=$'\t' read -r out command; do
  [ -f "$out" ] && continue
  mkdir -p "$(dirname "$out")"
  log="logs/moviereplay-seed-extension-$(basename "$out" .json).log"
  bash -c "$command" >"$log" 2>&1 || { cat "$log"; exit 1; }
  jobs=$((jobs + 1))
done < <(python3 scripts/movielens_natural_replay_seed_jobs.py)
python3 scripts/analyze_moviereplay_seed_extension.py | tee logs/moviereplay-seed-extension-analysis.log
echo "$jobs new seed runs completed in $(( $(date +%s) - started )) seconds"
