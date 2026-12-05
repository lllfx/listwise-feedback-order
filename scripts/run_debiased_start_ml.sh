#!/usr/bin/env bash
# the paper, online check of the stability analysis: OneJev on MovieLens from a debiased starting point.
#
#   SIM_GPU=0 bash scripts/run_debiased_start_ml.sh
#
# The judge's slot logits carry the fixed label-free correction of start_bias_intervention.py at strength 0.3
# (results/online/movielens-debiased/offset-prior0.3.pt: zero-shot position gap 0.275 -> 0.036, flip rate 53.6% ->
# 29.2%), passed to the simulator as --start-offset; nothing else changes.  The spectrum predicts that the unbiased
# point of OneJev on MovieLens is unstable under right-only learning whatever the start, so from this start right-only
# should still end far above the unlikelihood loss in flip rate, and IPS should still help.  Slot bias and readout,
# gold answers, the unlikelihood loss, right-only, the uniform-mass target (and IPS for the readout), each at the
# learning rate validation selected in the original MovieLens runs, three seeds, the run settings of
# run_second_domain.sh.  Then the paired bootstrap within the debiased runs and a table against the original runs.
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
export CUDA_VISIBLE_DEVICES=${SIM_GPU:-1}; DEVICE=${DEVICE:-cuda}; TAG=S; SEEDS=${SEEDS:-3}
OUT=results/head_inputs/movielens; RESULTS=results/online/movielens-debiased; OFFSET=$RESULTS/offset-prior0.3.pt
[ -f "$OFFSET" ] || python3 scripts/start_bias_intervention.py --domains movielens --alphas 0.3 --save-offset "$OFFSET"
mkdir -p logs "$RESULTS"
started=$(date +%s)
# name feedback policy lr extra-args
RUNS=("bias-full-lr1e-3 full lw-bias 1e-3" "bias-bandit-lr1e-3 bandit lw-bias 1e-3"
      "bias-right-only-lr1e-3 bandit lw-bias 1e-3 --bandit-negative none" "bias-uniform-mass-lr1e-3 bandit lw-bias 1e-3 --bandit-negative uniform-mass"
      "readout-full-lr1e-5 full lw-readout 1e-5" "readout-bandit-lr1e-4 bandit lw-readout 1e-4"
      "readout-right-only-lr1e-4 bandit lw-readout 1e-4 --bandit-negative none"
      "readout-uniform-mass-lr1e-4 bandit lw-readout 1e-4 --bandit-negative uniform-mass" "readout-ips-lr1e-5 bandit lw-readout 1e-5 --ips")
for r in "${RUNS[@]}"; do
  set -- $r; name=$1 feedback=$2 policy=$3 lr=$4; shift 4
  for seed in $(seq 0 $((SEEDS - 1))); do
    while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-12}" ]; do wait -n || true; done
    python3 scripts/simulate_online_head.py "$OUT/listwise-ac-train30k.pt" --policies "$policy" --feedback "$feedback" \
      --lr "$lr" --trust 0 --every 100 --steps 20 --order file --seeds 1 --seed-start "$seed" --threads "${THREADS:-2}" \
      --device "$DEVICE" --heldout "$OUT/listwise-ac-test_idd.pt" --heldout-reversed "$OUT/listwise-ac-test_idd-reverse.pt" \
      --validation "$OUT/listwise-ac-validation.pt" --curve-every 5000 --keep-predictions --start-offset "$OFFSET" \
      --out "$RESULTS/listwise-$TAG-$name.s$seed.json" "$@" > "logs/$TAG-movielens-debiased-$name.s$seed.log" 2>&1 &
  done
done
wait
fail=$( (grep -lE "Traceback|Error" logs/$TAG-movielens-debiased-*.log || true) | wc -l)
echo "runs done in $(( $(date +%s) - started )) s, $fail failed (logs/$TAG-movielens-debiased-*.log)"
[ "$fail" -eq 0 ] || exit 1
for r in "${RUNS[@]}"; do
  set -- $r; name=$1
  python3 scripts/merge_seed_runs.py "$RESULTS/listwise-$TAG-$name.json" \
    $(for seed in $(seq 0 $((SEEDS - 1))); do echo "$RESULTS/listwise-$TAG-$name.s$seed.json"; done) --remove > /dev/null
done
pairs="$RESULTS/pairs.txt"; : > "$pairs"
for p in bias readout; do
  P=$p; [ "$p" = bias ] && P="slot bias"; lr=1e-3; [ "$p" = readout ] && lr=1e-4; lf=1e-3; [ "$p" = readout ] && lf=1e-5
  echo "1 debiased start|$P: full -> unlikelihood|S-$p-full-lr$lf|S-$p-bandit-lr$lr" >> "$pairs"
  echo "2 debiased start|$P: unlikelihood -> right-only|S-$p-bandit-lr$lr|S-$p-right-only-lr$lr" >> "$pairs"
  echo "3 debiased start|$P: unlikelihood -> uniform-mass|S-$p-bandit-lr$lr|S-$p-uniform-mass-lr$lr" >> "$pairs"
done
echo "2 debiased start|readout: unlikelihood -> IPS|S-readout-bandit-lr1e-4|S-readout-ips-lr1e-5" >> "$pairs"
python3 scripts/bootstrap_listwise.py --pairs "$pairs" --results "$RESULTS" --inputs "$OUT" \
  --out "$RESULTS/listwise-bootstrap.json" ${RESAMPLES:+--resamples $RESAMPLES --flips $RESAMPLES} | tee "logs/$TAG-movielens-debiased-bootstrap.log"
python3 - <<'EOF' | tee logs/S-movielens-debiased-table.log
import json
from pathlib import Path
def summary(path):
    (_, s), = json.loads(Path(path).read_text())["results"].items(); (_, a), = s.items(); ps = a["per_seed"]
    acc = sum(p["heldout_final"] for p in ps) / len(ps); flips = [100 * p["flip_rate"] for p in ps]
    gap = sum(p["position_tv_curve"][-1][1] for p in ps) / len(ps)
    return f"acc {100 * acc:5.1f}  flip {sum(flips) / len(flips):5.1f}  gap {gap:.3f}  (per seed {' '.join(f'{x:.1f}' for x in flips)})"
orig = {"bias-full-lr1e-3": "D-bias-full-lr1e-3", "bias-bandit-lr1e-3": "D-bias-bandit-lr1e-3", "bias-right-only-lr1e-3": "P-bias-lr1e-3",
        "bias-uniform-mass-lr1e-3": "D-bias-uniform-mass-lr1e-3", "readout-full-lr1e-5": "D-readout-full-lr1e-5",
        "readout-bandit-lr1e-4": "D-readout-bandit-lr1e-4", "readout-right-only-lr1e-4": "P-readout-lr1e-4",
        "readout-uniform-mass-lr1e-4": "D-readout-uniform-mass-lr1e-4", "readout-ips-lr1e-5": "D-readout-ips-lr1e-5"}
print("condition                     | original start (gap 0.275)                            | debiased start (gap 0.036)")
for s, o in orig.items():
    print(f"{s:29s} | {summary(f'results/online/movielens/listwise-{o}.json')} | {summary(f'results/online/movielens-debiased/listwise-S-{s}.json')}")
EOF
echo "all done in $(( $(date +%s) - started )) s"
