#!/usr/bin/env bash
# the paper, a second judge family on AndroidControl: decider-12b-vision (Gemma-4-12B) read as a listwise letter-slot judge
# over the crop candidates (scripts/export_hf_listwise.py, decider's own prompt construction, one record per forward),
# then the comparisons of run_second_domain.sh on its exports.
#
#   SIM_GPU=3 bash scripts/run_decider_ac.sh                          # stream 10k, test 1,200, about 4 h of exports
#
# A record is ~5k tokens (16 crops of ~260 image tokens) and takes ~1.1 s on an A800, so the stream is the first TRAIN_N
# training steps (default 10,000, against OneJev's 30k) and the test split its first TEST_N steps (default 1,200 of
# 2,421; file order keeps episodes together but the last one may be cut), in its order and reversed; validation in full
# (415, for selecting learning rates).  TRAIN_N=30000 TEST_N=0 gives OneJev's sizes (~11 h).  EXPORT_ONLY=1 stops after
# the exports.  Exports to results/head_inputs/ac-decider (existing ones are kept), results to results/online/ac-decider.
# Tolerance 0.3 on the recomputed letter logits: with the softcap of 30 the logits reach 16-32, where bf16 steps are 0.125.
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
export CUDA_VISIBLE_DEVICES=${SIM_GPU:-3}
D=data/iris/android_control_v2 MODEL=${MODEL:-$MODELS/decider-12b-vision}
TRAIN_N=${TRAIN_N:-10000} TEST_N=${TEST_N:-1200}
OUT=${OUT:-results/head_inputs/ac-decider} RESULTS=${RESULTS:-results/online/ac-decider}
TRAIN=listwise-ac-train$((TRAIN_N / 1000))k.pt
mkdir -p "$OUT"; started=$(date +%s)
for job in "test_idd original test_idd $TEST_N" "test_idd-reverse reverse test_idd $TEST_N" "validation original validation 0" \
           "train$((TRAIN_N / 1000))k original train $TRAIN_N"; do
  set -- $job; f=$1 order=$2 src=$3 n=$4
  [ -f "$OUT/listwise-ac-$f.pt" ] && continue
  python3 scripts/export_hf_listwise.py "$MODEL" "$D/$src.jsonl" --media-root "$D" --order "$order" --tolerance 0.3 \
    --records "$n" --out "$OUT/listwise-ac-$f.pt" > "logs/decider-ac-export-$f.log" 2>&1 || { tail -3 "logs/decider-ac-export-$f.log"; exit 1; }
  grep -E "^wrote" "logs/decider-ac-export-$f.log"
done
echo "exports done in $(( $(date +%s) - started )) s"
[ -z "${EXPORT_ONLY:-}" ] || exit 0
SIM_GPU=${SIM_GPU:-3} OUT=$OUT RESULTS=$RESULTS TRAIN=$TRAIN bash scripts/run_second_domain.sh > logs/decider-ac-runs.log 2>&1
echo "runs: $(grep -E 'all done' logs/decider-ac-runs.log)"
echo "all done in $(( $(date +%s) - started )) s"
