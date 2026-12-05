#!/usr/bin/env bash
# the paper, a second domain for the listwise judge: the core comparisons of Table 1 on another export directory
# (written by run_listwise_control.sh export with AC/MODEL/SPANS overridden; file names listwise-ac-*.pt as there).
#
#   SIM_GPU=1 OUT=results/head_inputs/movielens RESULTS=results/online/movielens bash scripts/run_second_domain.sh
#
# Learned parts: slot bias (lr 1e-3 / 3e-3 / 1e-2), slot readout and readout + MLP (lr 1e-5 / 3e-5 / 1e-4).
# Feedback / loss: full; bandit with the unlikelihood loss, with IPS, with the uniform-mass and the flat target.
# Three seeds, held-out decisions kept, flip rate on the reversed test export.  Every seed is its own job (MAX_JOBS at
# once, default 12, about 1.4 GB of GPU memory each); scripts/merge_seed_runs.py merges a run's seeds into the report a
# --seeds 3 run would write.  Then each (part, loss) at its
# validation-selected learning rate (ties: the smaller), episode-clustered paired comparisons (an "episode" is a
# user for MovieLens ids user:step), and the mean-field path of the slot bias on this domain's zero-shot logits.
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
OUT=${OUT:?set OUT to the export directory}; RESULTS=${RESULTS:?set RESULTS to a results directory}
export CUDA_VISIBLE_DEVICES=${SIM_GPU:-1}; DEVICE=${DEVICE:-cuda}; TAG=${TAG:-D}
TRAIN=${TRAIN:-listwise-ac-train30k.pt}  # the stream export in OUT
mkdir -p "$RESULTS" logs
started=$(date +%s)

SEEDS=${SEEDS:-3}; NAMES=()
run() {  # name feedback policy lr [extra args]: one job per seed
  local name=$1 feedback=$2 policy=$3 lr=$4; shift 4; NAMES+=("$name")
  for seed in $(seq 0 $((SEEDS - 1))); do
    while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-12}" ]; do wait -n || true; done
    python3 scripts/simulate_online_head.py "$OUT/$TRAIN" --policies "$policy" --feedback "$feedback" \
      --lr "$lr" --trust 0 --every 100 --steps 20 --order file --seeds 1 --seed-start "$seed" --threads "${THREADS:-2}" \
      --device "$DEVICE" --heldout "$OUT/listwise-ac-test_idd.pt" --heldout-reversed "$OUT/listwise-ac-test_idd-reverse.pt" \
      --validation "$OUT/listwise-ac-validation.pt" --curve-every 5000 --keep-predictions \
      --out "$RESULTS/listwise-$TAG-$name.s$seed.json" "$@" > "logs/$TAG-$(basename "$RESULTS")-$name.s$seed.log" 2>&1 &
  done
}

for part in "bias 1e-3 3e-3 1e-2" "readout 1e-5 3e-5 1e-4" "mlp 1e-5 3e-5 1e-4"; do
  set -- $part; p=$1; shift
  for lr in "$@"; do
    run "$p-full-lr$lr" full "lw-$p" "$lr"
    run "$p-bandit-lr$lr" bandit "lw-$p" "$lr"
    run "$p-uniform-mass-lr$lr" bandit "lw-$p" "$lr" --bandit-negative uniform-mass
    run "$p-flat-lr$lr" bandit "lw-$p" "$lr" --bandit-negative flat
    [ "$p" = bias ] || run "$p-ips-lr$lr" bandit "lw-$p" "$lr" --ips
  done
done
wait
fail=$( (grep -lE "Traceback|Error" logs/$TAG-$(basename "$RESULTS")-*.log || true) | wc -l)
echo "runs done in $(( $(date +%s) - started )) s, $fail failed (logs/$TAG-$(basename "$RESULTS")-*.log)"
[ "$fail" -eq 0 ] || exit 1
for name in "${NAMES[@]}"; do
  python3 scripts/merge_seed_runs.py "$RESULTS/listwise-$TAG-$name.json" \
    $(for seed in $(seq 0 $((SEEDS - 1))); do echo "$RESULTS/listwise-$TAG-$name.s$seed.json"; done) --remove > /dev/null
done
echo "merged ${#NAMES[@]} runs of $SEEDS seeds"

sel() { python3 -c "import sys; sys.path.insert(0, 'scripts'); import bootstrap_listwise as B; from pathlib import Path; B.RESULTS = Path('$RESULTS'); print(B.selected_lr('$TAG-$1'))"; }
pairs="$RESULTS/pairs.txt"; : > "$pairs"
echo "validation-selected learning rates:"
for p in bias readout mlp; do
  P=$p; [ "$p" = mlp ] && P="readout + MLP"; [ "$p" = bias ] && P="slot bias"
  declare -A L=()
  for loss in full bandit uniform-mass flat $([ "$p" = bias ] || echo ips); do L[$loss]=$(sel "$p-$loss"); done
  echo "  $p: $(for k in "${!L[@]}"; do printf '%s %s  ' "$k" "${L[$k]}"; done)"
  r() { echo "$TAG-$p-$1-lr${L[$1]}"; }
  echo "1 amplification|$P: full -> bandit|$(r full)|$(r bandit)" >> "$pairs"
  [ "$p" = bias ] || echo "2 selection (IPS)|$P: bandit -> IPS|$(r bandit)|$(r ips)" >> "$pairs"
  echo "3 the fix|$P: bandit -> uniform-mass|$(r bandit)|$(r uniform-mass)" >> "$pairs"
  echo "3 the fix|$P: bandit -> flat|$(r bandit)|$(r flat)" >> "$pairs"
  echo "4 fix vs gold answers|$P: full -> flat|$(r full)|$(r flat)" >> "$pairs"
  unset L
done
python3 scripts/bootstrap_listwise.py --pairs "$pairs" --results "$RESULTS" --inputs "$OUT" \
  --out "$RESULTS/listwise-bootstrap.json" ${RESAMPLES:+--resamples $RESAMPLES --flips $RESAMPLES} | tee "logs/$TAG-$(basename "$RESULTS")-bootstrap.log"
python3 scripts/meanfield_bias.py --inputs "$OUT" --train "$TRAIN" --out "$RESULTS/meanfield-bias.json" ${MF_ITERS:+--iters $MF_ITERS} | tee "logs/$TAG-$(basename "$RESULTS")-meanfield.log"
echo "all done in $(( $(date +%s) - started )) s"
