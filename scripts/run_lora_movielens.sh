#!/usr/bin/env bash
# the paper, the backbone check: OneJev-4B on MovieLens learning online with LoRA on its language model
# (scripts/lora_online.py).  Caches the engine's requests (stream: the first 5k decisions; validation; 150 test users in
# both orders, checked against the frozen-head exports), then four conditions (full feedback; bandit with the
# unlikelihood loss; right-only; the flat target) at two learning rates with seed 0, the rate selected per condition on
# validation (ties: the smaller), seeds 1 and 2 at the selected rate, merged, and user-clustered paired comparisons.
#
#   SIM_GPU=1 bash scripts/run_lora_movielens.sh
#
# Each run: 5k decisions, an update of 5 Adam steps on batches of 16 (micro-batches of 8, no gradient checkpointing,
# about 47 GB) every 100 decisions; about 20 minutes on an A800, one run at a time (JOBS; the runs are compute-bound).
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
export CUDA_VISIBLE_DEVICES=${SIM_GPU:-1}
C=results/lora/movielens R=results/online/movielens-lora I=results/head_inputs/movielens-lora D=data/iris/movielens
LRS=${LRS:-"3e-5 1e-4"} JOBS=${JOBS:-1}
mkdir -p "$C" "$R" logs; started=$(date +%s)
cache() { [ -f "$C/cache-$1.pt" ] || PYTHONPATH=$ONEJEV_DIR python3 scripts/lora_online.py cache "${@:2}" --out "$C/cache-$1.pt" 2>&1 | grep -E "wrote|max \||Error"; }
cache train "$D/train.jsonl" --records 5000
cache validation "$D/validation.jsonl"
cache test "$D/test_idd.jsonl" --users 150 --order original --check results/head_inputs/movielens/listwise-ac-test_idd.pt --subset-export "$I"
cache test-rev "$D/test_idd.jsonl" --users 150 --order reverse --check results/head_inputs/movielens/listwise-ac-test_idd-reverse.pt --subset-export "$I"
echo "caches done in $(( $(date +%s) - started )) s"

CONDS=("full|--feedback full" "bandit|--feedback bandit --bandit-negative proportional"
       "right-only|--feedback bandit --bandit-negative none" "flat|--feedback bandit --bandit-negative flat")
one() {  # name lr seed args...: one run unless its output exists
  local name=$1 lr=$2 seed=$3; shift 3
  local out="$R/listwise-L-$name-lr$lr.s$seed.json"
  [ -f "$out" ] && return 0
  python3 scripts/lora_online.py run --cache-dir "$C" --lr "$lr" --seed "$seed" --batch 16 --steps 5 --every 100 \
    --eval-every 2500 --micro-batch 8 --out "$out" "$@" > "logs/lora-$name-lr$lr.s$seed.log" 2>&1
}
for c in "${CONDS[@]}"; do for lr in $LRS; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || true; done
  one "${c%%|*}" "$lr" 0 ${c#*|} &
done; done
wait
fail=$( (grep -lE "Traceback|Error" logs/lora-*.log || true) | wc -l); echo "grid done in $(( $(date +%s) - started )) s, $fail failed"
[ "$fail" -eq 0 ] || exit 1

declare -A SEL=()
for c in "${CONDS[@]}"; do  # the rate with the best seed-0 validation accuracy (ties: the smaller)
  n=${c%%|*}
  SEL[$n]=$(python3 - "$R" "$n" $LRS <<'PY'
import json, sys
best = None
for lr in sorted(sys.argv[3:], key=float):
    d = json.load(open(f"{sys.argv[1]}/listwise-L-{sys.argv[2]}-lr{lr}.s0.json")); (_, s), = d["results"].items(); (_, a), = s.items()
    if best is None or a["validation_final"] > best[0] + 1e-12:
        best = (a["validation_final"], lr)
print(best[1])
PY
)
  echo "$n: selected lr ${SEL[$n]}"
done
for seed in 1 2; do for c in "${CONDS[@]}"; do
  n=${c%%|*}
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || true; done
  one "$n" "${SEL[$n]}" "$seed" ${c#*|} &
done; done
wait
fail=$( (grep -lE "Traceback|Error" logs/lora-*.log || true) | wc -l); echo "seeds done in $(( $(date +%s) - started )) s, $fail failed"
[ "$fail" -eq 0 ] || exit 1
for c in "${CONDS[@]}"; do
  n=${c%%|*}; lr=${SEL[$n]}
  python3 scripts/merge_seed_runs.py "$R/listwise-L-$n-lr$lr.json" $R/listwise-L-$n-lr$lr.s{0,1,2}.json > /dev/null
done
pairs=$R/pairs.txt; L() { echo "L-$1-lr${SEL[$1]}"; }
cat > "$pairs" <<P
1 amplification|LoRA: full -> bandit|$(L full)|$(L bandit)
2 mechanism|LoRA: bandit -> right-only|$(L bandit)|$(L right-only)
3 the fix|LoRA: bandit -> flat|$(L bandit)|$(L flat)
4 fix vs gold answers|LoRA: full -> flat|$(L full)|$(L flat)
P
python3 scripts/bootstrap_listwise.py --pairs "$pairs" --results "$R" --inputs "$I" --out "$R/listwise-bootstrap.json" | tee logs/lora-bootstrap.log
echo "all done in $(( $(date +%s) - started )) s"
