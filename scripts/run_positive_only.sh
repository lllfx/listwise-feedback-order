#!/usr/bin/env bash
# the paper, positive-only bandit feedback (--bandit-negative none): a wrong choice is not learned from at all, a right
# one exactly as under the unlikelihood loss.  It separates the two readings of "bandit is more order-dependent than
# full feedback": less information (the learner never sees the gold of a wrong choice) or the redistribution of the
# negative term.  If positive-only lands with full feedback, the extra order dependence comes from the negative term;
# if it lands with the unlikelihood loss, from the missing information.
#
#   SIM_GPU=1 ONLY="ac movielens" bash scripts/run_positive_only.sh     # without ONLY: all five (also llama, mistral, decider)
#
# Both domains (AndroidControl: results/head_inputs, results/online; MovieLens: results/head_inputs/movielens,
# results/online/movielens), the three learners at the learning rates of run_second_domain.sh, three seeds, one job per
# seed (MAX_JOBS at once, default 12), the run settings of the existing full / unlikelihood runs.  Then each learner at
# its validation-selected rate (ties: the smaller), paired against the existing full and unlikelihood runs.
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
export CUDA_VISIBLE_DEVICES=${SIM_GPU:-1}; DEVICE=${DEVICE:-cuda}; TAG=P; SEEDS=${SEEDS:-3}
mkdir -p logs
started=$(date +%s)
DOMAINS=("ac results/head_inputs results/online" "movielens results/head_inputs/movielens results/online/movielens"
         "llama results/head_inputs/movielens-llama results/online/movielens-llama"
         "mistral results/head_inputs/movielens-mistral results/online/movielens-mistral"
         "decider results/head_inputs/ac-decider results/online/ac-decider")
# ONLY="ac movielens ...": these domains only (llama / mistral: MovieLens with those judges, run_hf_movielens.sh;
# decider: AndroidControl with decider-12b-vision, run_decider_ac.sh at TRAIN_N=30000)
[ -n "${ONLY:-}" ] && for i in "${!DOMAINS[@]}"; do [[ " $ONLY " == *" ${DOMAINS[$i]%% *} "* ]] || unset "DOMAINS[$i]"; done
PARTS=("bias 1e-3 3e-3 1e-2" "readout 1e-5 3e-5 1e-4" "mlp 1e-5 3e-5 1e-4")

for d in "${DOMAINS[@]}"; do
  set -- $d; dom=$1 OUT=$2 RESULTS=$3
  for part in "${PARTS[@]}"; do
    set -- $part; p=$1; shift
    for lr in "$@"; do for seed in $(seq 0 $((SEEDS - 1))); do
      while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-12}" ]; do wait -n || true; done
      python3 scripts/simulate_online_head.py "$OUT/listwise-ac-train30k.pt" --policies "lw-$p" --feedback bandit \
        --bandit-negative none --lr "$lr" --trust 0 --every 100 --steps 20 --order file --seeds 1 --seed-start "$seed" \
        --threads "${THREADS:-2}" --device "$DEVICE" --heldout "$OUT/listwise-ac-test_idd.pt" \
        --heldout-reversed "$OUT/listwise-ac-test_idd-reverse.pt" --validation "$OUT/listwise-ac-validation.pt" \
        --curve-every 5000 --keep-predictions --out "$RESULTS/listwise-$TAG-$p-lr$lr.s$seed.json" \
        > "logs/$TAG-$dom-$p-lr$lr.s$seed.log" 2>&1 &
    done; done
  done
done
wait
fail=$( (grep -lE "Traceback|Error" logs/$TAG-*.log || true) | wc -l)
echo "runs done in $(( $(date +%s) - started )) s, $fail failed (logs/$TAG-*.log)"
[ "$fail" -eq 0 ] || exit 1

for d in "${DOMAINS[@]}"; do
  set -- $d; dom=$1 OUT=$2 RESULTS=$3
  for part in "${PARTS[@]}"; do
    set -- $part; p=$1; shift
    for lr in "$@"; do
      python3 scripts/merge_seed_runs.py "$RESULTS/listwise-$TAG-$p-lr$lr.json" \
        $(for seed in $(seq 0 $((SEEDS - 1))); do echo "$RESULTS/listwise-$TAG-$p-lr$lr.s$seed.json"; done) --remove > /dev/null
    done
  done
  sel() { python3 -c "import sys; sys.path.insert(0, 'scripts'); import bootstrap_listwise as B; from pathlib import Path; B.RESULTS = Path('$RESULTS'); print(B.selected_lr('$1'))"; }
  pairs="$RESULTS/pairs-positive-only.txt"; : > "$pairs"
  for p in bias readout mlp; do
    P=$p; [ "$p" = mlp ] && P="readout + MLP"; [ "$p" = bias ] && P="slot bias"
    pos="$TAG-$p-lr$(sel "$TAG-$p")"
    if [ "$dom" = ac ]; then  # the Table 1 runs: slot bias from the L sweep, readout / MLP the listwise-B-* runs
      if [ "$p" = bias ]; then full=L-bias-full-lr1e-3 ul=L-bias-bandit-lr1e-3; else full=$p-full ul=$p-bandit; fi
    else
      full="D-$p-full-lr$(sel "D-$p-full")"; ul="D-$p-bandit-lr$(sel "D-$p-bandit")"
    fi
    echo "  $dom $p: positive-only $pos, full $full, unlikelihood $ul"
    echo "5 information|$P: full -> positive-only|$full|$pos" >> "$pairs"
    echo "5 information|$P: positive-only -> unlikelihood|$pos|$ul" >> "$pairs"
  done
  python3 scripts/bootstrap_listwise.py --pairs "$pairs" --results "$RESULTS" --inputs "$OUT" \
    --out "$RESULTS/listwise-bootstrap-positive-only.json" ${RESAMPLES:+--resamples $RESAMPLES --flips $RESAMPLES} \
    | tee "logs/$TAG-$dom-bootstrap.log"
done
echo "all done in $(( $(date +%s) - started )) s"
