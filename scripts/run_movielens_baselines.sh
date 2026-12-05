#!/usr/bin/env bash
# the paper, the alternatives to the flat target on MovieLens (as run_listwise_control.sh baselines on AndroidControl):
# on the unlikelihood loss with bandit feedback at its validation-selected rate (readout 1e-4, readout + MLP 1e-5), a KL
# trust region to the zero-shot head (lambda 0.1 / 1 / 10) and an entropy bonus (beta 0.01 / 0.1 / 1), each selected on
# the validation split; a post-hoc slot correction of the final head, label-free (prior) or fitted on the validation
# labels (val); and the flat target (its selected rate, 1e-5 for both) with the label-free correction.  Three seeds, one
# job per seed (MAX_JOBS at once, default 12), merged; then user-clustered paired comparisons with the unlikelihood
# loss and the flat target.
#
#   SIM_GPU=1 bash scripts/run_movielens_baselines.sh
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
export CUDA_VISIBLE_DEVICES=${SIM_GPU:-1}
OUT=results/head_inputs/movielens RESULTS=results/online/movielens TAG=X SEEDS=3
started=$(date +%s); NAMES=()
run() {  # name policy lr [extra args]: one job per seed
  local name=$1 policy=$2 lr=$3; shift 3; NAMES+=("$name")
  for seed in $(seq 0 $((SEEDS - 1))); do
    while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-12}" ]; do wait -n || true; done
    python3 scripts/simulate_online_head.py "$OUT/listwise-ac-train30k.pt" --policies "$policy" --feedback bandit \
      --lr "$lr" --every 100 --steps 20 --order file --seeds 1 --seed-start "$seed" --threads 2 --device cuda \
      --heldout "$OUT/listwise-ac-test_idd.pt" --heldout-reversed "$OUT/listwise-ac-test_idd-reverse.pt" \
      --validation "$OUT/listwise-ac-validation.pt" --curve-every 5000 --keep-predictions \
      --out "$RESULTS/listwise-$TAG-$name.s$seed.json" "$@" > "logs/$TAG-movielens-$name.s$seed.log" 2>&1 &
  done
}
for part in "readout 1e-4 1e-5" "mlp 1e-5 1e-5"; do
  set -- $part; p=$1 lr=$2 flr=$3
  for h in 0.1 1 10; do run "$p-trust-h$h" "lw-$p" "$lr" --trust "$h"; done
  for h in 0.01 0.1 1; do run "$p-entropy-h$h" "lw-$p" "$lr" --trust 0 --entropy-reg "$h"; done
  for k in prior val; do run "$p-posthoc-$k" "lw-$p" "$lr" --trust 0 --posthoc "$k"; done
  run "$p-flat-posthoc-prior" "lw-$p" "$flr" --trust 0 --posthoc prior --bandit-negative flat
done
wait
fail=$( (grep -lE "Traceback|Error" logs/$TAG-movielens-*.log || true) | wc -l)
echo "runs done in $(( $(date +%s) - started )) s, $fail failed (logs/$TAG-movielens-*.log)"
[ "$fail" -eq 0 ] || exit 1
for name in "${NAMES[@]}"; do
  python3 scripts/merge_seed_runs.py "$RESULTS/listwise-$TAG-$name.json" \
    $(for seed in $(seq 0 $((SEEDS - 1))); do echo "$RESULTS/listwise-$TAG-$name.s$seed.json"; done) --remove > /dev/null
done
sel() {  # the hyperparameter of listwise-<prefix>-h*.json with the best mean validation accuracy (ties: the smaller)
  python3 - "$RESULTS" "$1" <<'PY'
import glob, json, sys
best = None
for f in sorted(glob.glob(f"{sys.argv[1]}/listwise-{sys.argv[2]}-h*.json"), key=lambda q: float(q.rsplit("-h", 1)[1][:-5])):
    (_, s), = json.load(open(f))["results"].items(); (_, a), = s.items()
    v = sum(x["validation_final"] for x in a["per_seed"]) / len(a["per_seed"])
    if best is None or v > best[0] + 1e-12:
        best = (v, f.rsplit("-h", 1)[1][:-5])
print(best[1])
PY
}
pairs=$RESULTS/pairs-baselines.txt; : > "$pairs"
for p in readout mlp; do
  P=$([ "$p" = readout ] && echo readout || echo "readout + MLP")
  ul=$([ "$p" = readout ] && echo D-readout-bandit-lr1e-4 || echo D-mlp-bandit-lr1e-5); fl=D-$p-flat-lr1e-5
  tr=$(sel "$TAG-$p-trust"); en=$(sel "$TAG-$p-entropy"); echo "$p: trust $tr, entropy $en (validation-selected)"
  for b in "KL trust region ($tr)|$TAG-$p-trust-h$tr" "entropy bonus ($en)|$TAG-$p-entropy-h$en" "post-hoc prior|$TAG-$p-posthoc-prior" "post-hoc val|$TAG-$p-posthoc-val"; do
    name=${b%%|*}; r=${b##*|}
    echo "baseline vs unlikelihood|$P: unlikelihood -> $name|$ul|$r" >> "$pairs"
    echo "baseline vs flat|$P: flat -> $name|$fl|$r" >> "$pairs"
  done
  echo "flat + post-hoc|$P: flat -> flat + post-hoc prior|$fl|$TAG-$p-flat-posthoc-prior" >> "$pairs"
done
python3 scripts/bootstrap_listwise.py --pairs "$pairs" --results "$RESULTS" --inputs "$OUT" \
  --out "$RESULTS/listwise-bootstrap-baselines.json" ${RESAMPLES:+--resamples $RESAMPLES --flips $RESAMPLES} | tee logs/$TAG-movielens-bootstrap.log
echo "all done in $(( $(date +%s) - started )) s"
