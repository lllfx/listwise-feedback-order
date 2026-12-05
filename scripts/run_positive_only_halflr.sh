#!/usr/bin/env bash
# positive-only at half the validation-selected learning rate of the unlikelihood loss and of positive-only itself (TAG Q)
# SIM GPU fixed to 1 (CUDA_VISIBLE_DEVICES below); run after scripts/run_positive_only.sh (needs its full / unlikelihood runs).
# ONLY=ac or ONLY=movielens: one domain.
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
export CUDA_VISIBLE_DEVICES=1
started=$(date +%s)
JOBS=("ac results/head_inputs results/online bias 5e-4" "ac results/head_inputs results/online readout 1.5e-5"
      "ac results/head_inputs results/online readout 5e-5" "ac results/head_inputs results/online mlp 5e-6"
      "movielens results/head_inputs/movielens results/online/movielens bias 5e-4"
      "movielens results/head_inputs/movielens results/online/movielens readout 5e-5"
      "movielens results/head_inputs/movielens results/online/movielens mlp 5e-6"
      "movielens results/head_inputs/movielens results/online/movielens mlp 1.5e-5")
for j in "${JOBS[@]}"; do
  set -- $j; dom=$1 OUT=$2 RESULTS=$3 p=$4 lr=$5
  [ -z "${ONLY:-}" ] || [ "$dom" = "$ONLY" ] || continue
  for seed in 0 1 2; do
    while [ "$(jobs -rp | wc -l)" -ge 12 ]; do wait -n || true; done
    python3 scripts/simulate_online_head.py "$OUT/listwise-ac-train30k.pt" --policies "lw-$p" --feedback bandit \
      --bandit-negative none --lr "$lr" --trust 0 --every 100 --steps 20 --order file --seeds 1 --seed-start "$seed" \
      --threads 2 --device cuda --heldout "$OUT/listwise-ac-test_idd.pt" \
      --heldout-reversed "$OUT/listwise-ac-test_idd-reverse.pt" --validation "$OUT/listwise-ac-validation.pt" \
      --curve-every 5000 --keep-predictions --out "$RESULTS/listwise-Q-$p-lr$lr.s$seed.json" \
      > "logs/Q-$dom-$p-lr$lr.s$seed.log" 2>&1 &
  done
done
wait
fail=$( (grep -lE "Traceback|Error" logs/Q-*.log || true) | wc -l)
echo "runs done in $(( $(date +%s) - started )) s, $fail failed"
[ "$fail" -eq 0 ] || exit 1
for j in "${JOBS[@]}"; do
  set -- $j; dom=$1 RESULTS=$3 p=$4 lr=$5
  [ -z "${ONLY:-}" ] || [ "$dom" = "$ONLY" ] || continue
  python3 scripts/merge_seed_runs.py "$RESULTS/listwise-Q-$p-lr$lr.json" $RESULTS/listwise-Q-$p-lr$lr.s{0,1,2}.json --remove > /dev/null
done
cat > results/online/pairs-halflr.txt <<'P'
6 half lr|slot bias: unlikelihood -> positive-only half lr|L-bias-bandit-lr1e-3|Q-bias-lr5e-4
6 half lr|readout: unlikelihood -> positive-only half (UL lr)|readout-bandit|Q-readout-lr1.5e-5
6 half lr|readout: unlikelihood -> positive-only half (own lr)|readout-bandit|Q-readout-lr5e-5
6 half lr|readout + MLP: unlikelihood -> positive-only half lr|mlp-bandit|Q-mlp-lr5e-6
6 half lr|slot bias: full -> positive-only half lr|L-bias-full-lr1e-3|Q-bias-lr5e-4
6 half lr|readout: full -> positive-only half (UL lr)|readout-full|Q-readout-lr1.5e-5
6 half lr|readout: full -> positive-only half (own lr)|readout-full|Q-readout-lr5e-5
6 half lr|readout + MLP: full -> positive-only half lr|mlp-full|Q-mlp-lr5e-6
P
cat > results/online/movielens/pairs-halflr.txt <<'P'
6 half lr|slot bias: unlikelihood -> positive-only half lr|D-bias-bandit-lr1e-3|Q-bias-lr5e-4
6 half lr|readout: unlikelihood -> positive-only half lr|D-readout-bandit-lr1e-4|Q-readout-lr5e-5
6 half lr|readout + MLP: unlikelihood -> positive-only half (UL lr)|D-mlp-bandit-lr1e-5|Q-mlp-lr5e-6
6 half lr|readout + MLP: unlikelihood -> positive-only half (own lr)|D-mlp-bandit-lr1e-5|Q-mlp-lr1.5e-5
6 half lr|slot bias: full -> positive-only half lr|D-bias-full-lr1e-3|Q-bias-lr5e-4
6 half lr|readout: full -> positive-only half lr|D-readout-full-lr1e-5|Q-readout-lr5e-5
6 half lr|readout + MLP: full -> positive-only half (UL lr)|D-mlp-full-lr1e-5|Q-mlp-lr5e-6
6 half lr|readout + MLP: full -> positive-only half (own lr)|D-mlp-full-lr1e-5|Q-mlp-lr1.5e-5
P
[ "${ONLY:-ac}" != ac ] || python3 scripts/bootstrap_listwise.py --pairs results/online/pairs-halflr.txt --results results/online --inputs results/head_inputs \
  --out results/online/listwise-bootstrap-halflr.json
[ "${ONLY:-movielens}" != movielens ] || python3 scripts/bootstrap_listwise.py --pairs results/online/movielens/pairs-halflr.txt --results results/online/movielens \
  --inputs results/head_inputs/movielens --out results/online/movielens/listwise-bootstrap-halflr.json
echo "all done in $(( $(date +%s) - started )) s"
