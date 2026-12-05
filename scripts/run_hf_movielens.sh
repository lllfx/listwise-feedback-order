#!/usr/bin/env bash
# the paper, a second and third judge family on MovieLens: Hugging Face chat models read as listwise letter-slot judges
# (scripts/export_hf_listwise.py), then the comparisons of run_second_domain.sh on their exports.
#
#   SIM_GPU=1 bash scripts/run_hf_movielens.sh llama:$MODELS/Llama-3.2-3B-Instruct mistral:$MODELS/Mistral-7B-Instruct-v0.3
#
# Per model NAME:PATH: exports to results/head_inputs/movielens-NAME (train30k = the first 30k stream decisions, as for
# OneJev; validation; test_idd in its order and reversed; existing exports are kept), results to results/online/movielens-NAME.
# All exports first, then the simulations.
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
export CUDA_VISIBLE_DEVICES=${SIM_GPU:-1}
D=data/iris/movielens; started=$(date +%s)
for spec in "$@"; do
  name=${spec%%:*} model=${spec#*:} OUT=results/head_inputs/movielens-${spec%%:*}
  mkdir -p "$OUT"
  for job in "test_idd original test_idd" "test_idd-reverse reverse test_idd" "validation original validation" "train30k original train"; do
    set -- $job; f=$1 order=$2 src=$3
    [ -f "$OUT/listwise-ac-$f.pt" ] && continue
    extra=$([ "$f" = train30k ] && echo "--records 30000" || true)
    python3 scripts/export_hf_listwise.py "$model" "$D/$src.jsonl" --order "$order" --batch "${BATCH:-32}" $extra \
      --out "$OUT/listwise-ac-$f.pt" 2>&1 | grep -E "wrote|Error|error" | sed "s|^|$name $f: |"
  done
done
echo "exports done in $(( $(date +%s) - started )) s"
for spec in "$@"; do
  name=${spec%%:*}
  SIM_GPU=${SIM_GPU:-1} OUT=results/head_inputs/movielens-$name RESULTS=results/online/movielens-$name \
    bash scripts/run_second_domain.sh > "logs/hf-movielens-$name.log" 2>&1
  echo "$name: second-domain runs done ($(grep -E 'all done' "logs/hf-movielens-$name.log"))"
done
echo "all done in $(( $(date +%s) - started )) s"
