#!/usr/bin/env bash
# the paper, online check of the temperature intervention: OneJev's slot bias on AndroidControl with the judge's slot
# readout divided by T (simulate_online_head.py --slot-temperature), which leaves its zero-shot decisions, accuracy and
# flip rate unchanged and only lowers its confidence.
#
#   SIM_GPU=1 bash scripts/run_temperature_ac.sh            # T=8 by default
#
# The mean field (stability_checks.py temperature-mf) predicts that at T = 8 right-only learning runs away (98.6%
# flip rate against 43.3% for the unlikelihood loss) and inverse-propensity weighting helps (-23.2 points) instead of
# hurting (+55.3 at T = 1).  Gold answers, the unlikelihood loss, right-only, uniform-mass and the unlikelihood loss
# with IPS, slot bias at lr {1e-3, 3e-3, 1e-2}, three seeds (one job per seed), the run settings of
# run_listwise_control.sh bias-only.  Then each loss at its validation-selected rate, the paired bootstrap, and a table
# against the T = 1 runs (L-bias-*, P-bias-*).
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
export CUDA_VISIBLE_DEVICES=${SIM_GPU:-1}; DEVICE=${DEVICE:-cuda}; T=${T:-8}; SEEDS=${SEEDS:-3}; TAG=T$T
OUT=results/head_inputs; RESULTS=results/online/ac-temperature-T$T
mkdir -p logs "$RESULTS"
started=$(date +%s)
LOSSES=("full full" "bandit bandit" "right-only bandit --bandit-negative none" "uniform-mass bandit --bandit-negative uniform-mass" "ips bandit --ips")
for l in "${LOSSES[@]}"; do
  set -- $l; loss=$1 feedback=$2; shift 2
  for lr in 1e-3 3e-3 1e-2; do for seed in $(seq 0 $((SEEDS - 1))); do
    while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-12}" ]; do wait -n || true; done
    python3 scripts/simulate_online_head.py "$OUT/listwise-ac-train30k.pt" --policies lw-bias --feedback "$feedback" \
      --lr "$lr" --trust 0 --every 100 --steps 20 --order file --seeds 1 --seed-start "$seed" --threads "${THREADS:-2}" \
      --device "$DEVICE" --heldout "$OUT/listwise-ac-test_idd.pt" --heldout-reversed "$OUT/listwise-ac-test_idd-reverse.pt" \
      --validation "$OUT/listwise-ac-validation.pt" --curve-every 5000 --keep-predictions --slot-temperature "$T" \
      --out "$RESULTS/listwise-$TAG-bias-$loss-lr$lr.s$seed.json" "$@" > "logs/$TAG-ac-bias-$loss-lr$lr.s$seed.log" 2>&1 &
  done; done
done
wait
fail=$( (grep -lE "Traceback|Error" logs/$TAG-ac-bias-*.log || true) | wc -l)
echo "runs done in $(( $(date +%s) - started )) s, $fail failed (logs/$TAG-ac-bias-*.log)"
[ "$fail" -eq 0 ] || exit 1
for l in "${LOSSES[@]}"; do
  set -- $l; loss=$1
  for lr in 1e-3 3e-3 1e-2; do
    python3 scripts/merge_seed_runs.py "$RESULTS/listwise-$TAG-bias-$loss-lr$lr.json" \
      $(for seed in $(seq 0 $((SEEDS - 1))); do echo "$RESULTS/listwise-$TAG-bias-$loss-lr$lr.s$seed.json"; done) --remove > /dev/null
  done
done
sel() { python3 -c "import sys; sys.path.insert(0, 'scripts'); import bootstrap_listwise as B; from pathlib import Path; B.RESULTS = Path('$RESULTS'); print(B.selected_lr('$1'))"; }
r() { echo "$TAG-bias-$1-lr$(sel "$TAG-bias-$1")"; }
pairs="$RESULTS/pairs.txt"
printf '%s\n' "1 temperature|slot bias: full -> unlikelihood|$(r full)|$(r bandit)" \
  "2 temperature|slot bias: unlikelihood -> right-only|$(r bandit)|$(r right-only)" \
  "2 temperature|slot bias: unlikelihood -> IPS|$(r bandit)|$(r ips)" \
  "3 temperature|slot bias: unlikelihood -> uniform-mass|$(r bandit)|$(r uniform-mass)" > "$pairs"
cat "$pairs"
python3 scripts/bootstrap_listwise.py --pairs "$pairs" --results "$RESULTS" --inputs "$OUT" \
  --out "$RESULTS/listwise-bootstrap.json" ${RESAMPLES:+--resamples $RESAMPLES --flips $RESAMPLES} | tee "logs/$TAG-ac-bootstrap.log"
RESULTS=$RESULTS TAG=$TAG python3 - <<'EOF' | tee "logs/$TAG-ac-table.log"
import json, os, sys
from pathlib import Path
sys.path.insert(0, "scripts"); import bootstrap_listwise as B
res, tag = Path(os.environ["RESULTS"]), os.environ["TAG"]
def summary(results, name):
    B.RESULTS = results; lr = B.selected_lr(name)
    if lr is None:
        return "--"
    (_, s), = json.loads((results / f"listwise-{name}-lr{lr}.json").read_text())["results"].items(); (_, a), = s.items(); ps = a["per_seed"]
    acc = sum(p["heldout_final"] for p in ps) / len(ps); flips = [100 * p["flip_rate"] for p in ps]
    gap = sum(p["position_tv_curve"][-1][1] for p in ps) / len(ps)
    return f"lr {lr}: acc {100 * acc:5.1f} flip {sum(flips) / len(flips):5.1f} gap {gap:.3f} (per seed {' '.join(f'{x:.1f}' for x in flips)})"
orig = {"full": "L-bias-full", "bandit": "L-bias-bandit", "right-only": "P-bias", "uniform-mass": "L-bias-uniform-mass", "ips": None}
print(f"slot bias, AndroidControl: T = 1 (existing runs) | {tag}")
for loss, o in orig.items():
    print(f"{loss:13s} | {summary(Path('results/online'), o) if o else '-- (not run online)'} | {summary(res, f'{tag}-bias-{loss}')}")
EOF
echo "all done in $(( $(date +%s) - started )) s"
