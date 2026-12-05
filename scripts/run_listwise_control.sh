#!/usr/bin/env bash
# the paper, listwise control: what deployment-time learning above the backbone reaches for a LISTWISE judge
# (OneJev-4B fine-tuned on Mind2Web crops, the counterpart of iris-stage3-null) zero-shot on AndroidControl,
# with the same stream (first 30k train records, file order), held-out split (test_idd) and update schedule
# as the Iris runs.  Also exports test_idd in reverse order (flip rate) and the validation split (early stopping).
#
#   bash scripts/run_listwise_control.sh export                # GPU 2 by default (GPUS="2 4" to split); ~75 min for 30k at 7 req/s
#   bash scripts/run_listwise_control.sh ips                    # direction A: selection-biased feedback, --ips, 3 seeds (~15 min)
#   bash scripts/run_listwise_control.sh neg                    # direction A: complementary-label bandit losses, 3 seeds (~20 min)
#   bash scripts/run_listwise_control.sh boot                   # Table 1 rows with predictions kept + paired bootstrap (~20 min)
#   bash scripts/run_listwise_control.sh simulate               # all runs in parallel on GPU 2 (SIM_GPU); DEVICE=cpu for the CPU
#
# Outputs: results/head_inputs/listwise-ac-*.pt (train30k ~2.5 GB with span vectors),
#          results/online/listwise-*.json, logs/listwise-*.log
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}  # the repository root
cd $REPO
GPUS=(${GPUS:-2})
MODEL=${MODEL:-train/runs/onejev_4b_mind2web/merged}  # relative to $ONEJEV_DIR, or a Hub id in the local cache
AC=${AC:-$REPO/data/iris/android_control_v2}  # another dataset: AC=<dir with train/validation/test_idd.jsonl>, SPANS= (text candidates)
OUT=${OUT:-$REPO/results/head_inputs}        # overridable for a smoke test:
RESULTS=${RESULTS:-results/online}                  #   OUT=/tmp/x RESULTS=/tmp/x TRAIN_RECORDS=300 EVAL_RECORDS=100
TRAIN_RECORDS=${TRAIN_RECORDS:-30000}; EVAL_RECORDS=${EVAL_RECORDS:-0}
mkdir -p logs "$RESULTS" "$OUT"

export_split() {  # data out records order
  local data=$1 out=$2 records=$3 order=$4 n=${#GPUS[@]} pids=()
  [ -f "$out" ] && { echo "exists: $out"; return; }
  for i in "${!GPUS[@]}"; do
    (cd $ONEJEV_DIR && CUDA_VISIBLE_DEVICES=${GPUS[$i]} OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
      PYTHONPATH=$ONEJEV_DIR:$REPO/scripts/conv3d_patch \
      python3 $REPO/scripts/export_listwise_inputs.py "$data" --media-root "$AC" --model "$MODEL" \
        --records "$records" --order "$order" ${SPANS---spans} --shard "$i/$n" --out "$out") \
      > "logs/listwise-$(basename "$out" .pt)-shard$i.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  if [ "$n" -gt 1 ]; then
    python3 scripts/export_listwise_inputs.py x --media-root "$AC" --out "$out" --merge
    rm -f "$out".shard*-of-*
  fi
  tail -n 1 logs/listwise-$(basename "$out" .pt)-shard*.log
}

DEVICE=${DEVICE:-cuda}                    # simulate: all runs on one GPU (SIM_GPU, default 2); DEVICE=cpu for the CPU
export CUDA_VISIBLE_DEVICES=${SIM_GPU:-2}  # (export sets its own CUDA_VISIBLE_DEVICES per shard)
simulate() {  # name feedback policies lr [extra args]: one background job, at most $MAX_JOBS at once
  local name=$1 feedback=$2 policies=$3 lr=$4; shift 4
  while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-8}" ]; do wait -n || true; done
  python3 scripts/simulate_online_head.py "$OUT/listwise-ac-train30k.pt" --policies $policies --feedback "$feedback" \
    --lr "$lr" --trust 0 --every 100 --steps 20 --order file --seeds 1 --threads "${THREADS:-4}" --device "$DEVICE" \
    --heldout "$OUT/listwise-ac-test_idd.pt" --heldout-reversed "$OUT/listwise-ac-test_idd-reverse.pt" \
    --validation "$OUT/listwise-ac-validation.pt" --curve-every "${CURVE_EVERY:-10000}" --out "$RESULTS/listwise-$name.json" "$@" \
    > "logs/listwise-sim-$name.log" 2>&1 &
}

case "${1:-}" in
  export)
    export_split "$AC/test_idd.jsonl"   "$OUT/listwise-ac-test_idd.pt"         "$EVAL_RECORDS"  original
    export_split "$AC/test_idd.jsonl"   "$OUT/listwise-ac-test_idd-reverse.pt" "$EVAL_RECORDS"  reverse
    export_split "$AC/validation.jsonl" "$OUT/listwise-ac-validation.pt"       "$EVAL_RECORDS"  original
    export_split "$AC/train.jsonl"      "$OUT/listwise-ac-train30k.pt"         "$TRAIN_RECORDS" original
    ;;
  simulate)
    # 31 independent jobs, MAX_JOBS (default 8) at a time: on the GPU ~1 GB each (5 GB for the span runs), 10-45 s each.
    # The slot rows of the output head are small weights: the readout needs lr ~1e-5 (1e-3 diverges in the smoke
    # test); the probes from scratch use the Iris probes' rates (3e-2 linear, 1e-2 MLP).  Report the best lr.
    started=$(date +%s)
    simulate static full "lw-static" 1e-5
    for lr in 1e-3 1e-2; do simulate "bias-lr$lr" full "lw-bias" "$lr"; done
    for fb in full bandit episode; do
      for lr in 3e-6 1e-5 3e-5 1e-4; do
        extra=(); [ "$fb" = episode ] && extra=(--episode-failure-weight 0)
        for p in readout mlp; do simulate "$p-$fb-lr$lr" "$fb" "lw-$p" "$lr" "${extra[@]}"; done
      done
    done
    simulate span-linear full "lw-span-linear" 3e-2
    simulate span-mlp    full "lw-span-mlp"    1e-2
    simulate offline-readout full "lw-offline-readout" 1e-5 --offline-epochs 5
    simulate offline-mlp     full "lw-offline-mlp"     1e-5 --offline-epochs 5
    wait
    fail=$( (grep -lE "Traceback|Error" logs/listwise-sim-*.log || true) | wc -l)
    echo "done in $(( $(date +%s) - started )) s, $fail failed (logs/listwise-sim-*.log)"
    for f in logs/listwise-sim-*.log; do grep -hE "^  lw-" "$f" | sed "s|^|$(basename "$f" .log | sed 's/listwise-sim-//'): |"; done
    ;;
  ips)
    # Direction A: does learning from the judge's own decisions feed its position bias back into it?  Bandit and
    # episode feedback (only the chosen slot is observed) against full feedback (no selection), each with and without
    # inverse-propensity weighting (--ips); flip rate and position profile every 5k decisions; 3 seeds; the final
    # validation accuracy is reported for learning-rate selection.  Iris (candidate memory) as the control.
    started=$(date +%s); export CURVE_EVERY=5000
    for lr in 1e-5 3e-5 1e-4; do
      for p in readout mlp; do
        simulate "A-$p-full-lr$lr" full "lw-$p" "$lr" --seeds 3
        simulate "A-$p-bandit-lr$lr" bandit "lw-$p" "$lr" --seeds 3
        simulate "A-$p-bandit-ips-lr$lr" bandit "lw-$p" "$lr" --seeds 3 --ips
      done
    done
    for p in readout mlp; do
      simulate "A-$p-episode-lr1e-4" episode "lw-$p" 1e-4 --seeds 3 --episode-failure-weight 0
      simulate "A-$p-episode-ips-lr1e-4" episode "lw-$p" 1e-4 --seeds 3 --episode-failure-weight 0 --ips
    done
    simulate "A-span-mlp-bandit" bandit "lw-span-mlp" 1e-2 --seeds 3
    simulate "A-span-mlp-bandit-ips" bandit "lw-span-mlp" 1e-2 --seeds 3 --ips
    I=$REPO/results/head_inputs; IRIS_TRAIN=${IRIS_TRAIN:-$I/zeroshot-ac-train30k-pre.pt}  # smoke test: a small export
    for ips in "" "--ips"; do
      while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-8}" ]; do wait -n || true; done
      name="A-iris-proj-bandit${ips:+-ips}"
      python3 scripts/simulate_online_head.py "$IRIS_TRAIN" --policies proj --feedback bandit --lr 3e-4 \
        --trust 0 --every 100 --steps 20 --order file --seeds 3 --threads "${THREADS:-4}" --device "$DEVICE" $ips \
        --heldout "$I/zeroshot-ac-test_idd-pre.pt" --validation "$I/zeroshot-ac-validation-pre.pt" --curve-every 5000 \
        --out "$RESULTS/listwise-$name.json" > "logs/listwise-sim-$name.log" 2>&1 &
    done
    wait
    fail=$( (grep -lE "Traceback|Error" logs/listwise-sim-A-*.log || true) | wc -l)
    echo "done in $(( $(date +%s) - started )) s, $fail failed (logs/listwise-sim-A-*.log)"
    for f in logs/listwise-sim-A-*.log; do grep -hE "^  (lw-|proj)" "$f" | sed -E 's/ +/ /g' | sed "s|^|$(basename "$f" .log | sed 's/listwise-sim-//'): |"; done
    ;;
  neg)
    # Direction A, mechanism test: the bandit loss for a wrong choice (a complementary label) with the removed mass
    # spread evenly (uniform-mass) or a flat target over the other candidates, against -log(1-q_y), whose gradient
    # spreads it in proportion to the judge's current preferences (the A-*-bandit-lr* runs of `ips`).  3 seeds.
    started=$(date +%s); export CURVE_EVERY=5000
    for neg in uniform-mass flat; do
      for lr in 1e-5 3e-5 1e-4; do
        for p in readout mlp; do simulate "N-$p-bandit-$neg-lr$lr" bandit "lw-$p" "$lr" --seeds 3 --bandit-negative "$neg"; done
      done
      simulate "N-span-mlp-bandit-$neg" bandit "lw-span-mlp" 1e-2 --seeds 3 --bandit-negative "$neg"
    done
    I=$REPO/results/head_inputs; IRIS_TRAIN=${IRIS_TRAIN:-$I/zeroshot-ac-train30k-pre.pt}
    for neg in uniform-mass flat; do
      while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-8}" ]; do wait -n || true; done
      name="N-iris-proj-bandit-$neg"
      python3 scripts/simulate_online_head.py "$IRIS_TRAIN" --policies proj --feedback bandit --lr 3e-4 --bandit-negative "$neg" \
        --trust 0 --every 100 --steps 20 --order file --seeds 3 --threads "${THREADS:-4}" --device "$DEVICE" \
        --heldout "$I/zeroshot-ac-test_idd-pre.pt" --validation "$I/zeroshot-ac-validation-pre.pt" --curve-every 5000 \
        --out "$RESULTS/listwise-$name.json" > "logs/listwise-sim-$name.log" 2>&1 &
    done
    wait
    fail=$( (grep -lE "Traceback|Error" logs/listwise-sim-N-*.log || true) | wc -l)
    echo "done in $(( $(date +%s) - started )) s, $fail failed (logs/listwise-sim-N-*.log)"
    for f in logs/listwise-sim-N-*.log; do grep -hE "^  (lw-|proj)" "$f" | sed -E 's/ +/ /g' | sed "s|^|$(basename "$f" .log | sed 's/listwise-sim-//'): |"; done
    ;;
  boot)
    # Table 1 rows rerun at their validation-selected learning rates with every seed's held-out decisions kept, then
    # the episode-clustered paired bootstrap (scripts/bootstrap_listwise.py defines the rows and checks the rates).
    started=$(date +%s)
    python3 scripts/bootstrap_listwise.py --list-runs --results "$RESULTS" --inputs "$OUT" > /tmp/listwise-boot-runs.txt
    while IFS='|' read -r name feedback policy lr extra train held; do
      while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-8}" ]; do wait -n || true; done
      rev="${held%.pt}-reverse.pt"; revarg=(); [ -f "$rev" ] && revarg=(--heldout-reversed "$rev")
      val="${held/test_idd/validation}"
      python3 scripts/simulate_online_head.py "$train" --policies "$policy" --feedback "$feedback" --lr "$lr" $extra \
        --trust 0 --every 100 --steps 20 --order file --seeds 3 --threads "${THREADS:-4}" --device "$DEVICE" \
        --heldout "$held" "${revarg[@]}" --validation "$val" --curve-every 5000 --keep-predictions \
        --out "$RESULTS/listwise-B-$name.json" > "logs/listwise-sim-B-$name.log" 2>&1 &
    done < /tmp/listwise-boot-runs.txt
    wait
    fail=$( (grep -lE "Traceback|Error" logs/listwise-sim-B-*.log || true) | wc -l)
    echo "runs done in $(( $(date +%s) - started )) s, $fail failed (logs/listwise-sim-B-*.log)"
    [ "$fail" -eq 0 ] && python3 scripts/bootstrap_listwise.py --results "$RESULTS" --inputs "$OUT" ${RESAMPLES:+--resamples $RESAMPLES --flips $RESAMPLES} | tee logs/listwise-bootstrap.log
    ;;
  iris-lr)
    # The candidate-memory control over learning rates: Iris proj, bandit feedback, three losses x three rates x three
    # seeds, held-out decisions kept; bootstrap_listwise.py then reads each loss at its validation-selected rate.
    started=$(date +%s); I=$REPO/results/head_inputs; IRIS_TRAIN=${IRIS_TRAIN:-$I/zeroshot-ac-train30k-pre.pt}
    for neg in proportional uniform-mass flat; do
      for lr in 1e-4 3e-4 1e-3; do
        while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-8}" ]; do wait -n || true; done
        tag=$([ "$neg" = proportional ] && echo bandit || echo "$neg"); name="I-iris-$tag-lr$lr"
        python3 scripts/simulate_online_head.py "$IRIS_TRAIN" --policies proj --feedback bandit --lr "$lr" --bandit-negative "$neg" \
          --trust 0 --every 100 --steps 20 --order file --seeds 3 --threads "${THREADS:-4}" --device "$DEVICE" --keep-predictions \
          --heldout "$I/zeroshot-ac-test_idd-pre.pt" --validation "$I/zeroshot-ac-validation-pre.pt" --curve-every 5000 \
          --out "$RESULTS/listwise-$name.json" > "logs/listwise-sim-$name.log" 2>&1 &
      done
    done
    wait
    fail=$( (grep -lE "Traceback|Error" logs/listwise-sim-I-*.log || true) | wc -l)
    echo "done in $(( $(date +%s) - started )) s, $fail failed (logs/listwise-sim-I-*.log)"
    for f in logs/listwise-sim-I-*.log; do grep -hE "^  proj" "$f" | sed -E 's/ +/ /g' | sed "s|^|$(basename "$f" .log | sed 's/listwise-sim-//'): |"; done
    [ "$fail" -eq 0 ] && python3 scripts/bootstrap_listwise.py --results "$RESULTS" --inputs "$OUT" ${RESAMPLES:+--resamples $RESAMPLES --flips $RESAMPLES} | tee logs/listwise-bootstrap.log
    ;;
  noise)
    # Imperfect feedback (the v1 limitation "replayed feedback is immediate and noise-free"): bandit feedback with the
    # observed outcome flipped with probability 0.1 / 0.2 / 0.3, or arriving 500 / 2000 decisions late, for the slot readout
    # (lr 3e-5) and readout + MLP (1e-5) -- the validation-selected bandit rates of Table 1, not re-selected -- with the
    # unlikelihood loss and the flat target; episode feedback (successes only) with a flipped outcome.  3 seeds, decisions
    # kept; then paired comparisons against the noise-free reruns of `boot` (listwise-B-*).
    started=$(date +%s); export CURVE_EVERY=5000
    for part in "readout 3e-5" "mlp 1e-5"; do
      set -- $part; p=$1; lr=$2
      for neg in proportional flat; do
        tag=$([ "$neg" = proportional ] && echo bandit || echo flat)
        for e in 0.1 0.2 0.3; do simulate "F-$p-noise$e-$tag" bandit "lw-$p" "$lr" --seeds 3 --keep-predictions --bandit-negative "$neg" --feedback-noise "$e"; done
        for d in 500 2000; do simulate "F-$p-delay$d-$tag" bandit "lw-$p" "$lr" --seeds 3 --keep-predictions --bandit-negative "$neg" --feedback-delay "$d"; done
      done
      for e in 0.1 0.2; do simulate "F-$p-episode-noise$e" episode "lw-$p" 1e-4 --seeds 3 --keep-predictions --feedback-noise "$e"; done
    done
    wait
    fail=$( (grep -lE "Traceback|Error" logs/listwise-sim-F-*.log || true) | wc -l)
    echo "runs done in $(( $(date +%s) - started )) s, $fail failed (logs/listwise-sim-F-*.log)"
    for f in logs/listwise-sim-F-*.log; do grep -hE "^  lw-" "$f" | sed -E 's/ +/ /g' | sed "s|^|$(basename "$f" .log | sed 's/listwise-sim-//'): |"; done
    pairs=/tmp/listwise-noise-pairs.txt; : > "$pairs"
    for p in readout mlp; do
      P=$([ "$p" = readout ] && echo readout || echo "readout + MLP")
      for c in noise0.1 noise0.2 noise0.3 delay500 delay2000; do
        fam=$([[ $c == noise* ]] && echo "noise" || echo "delay")
        echo "$fam: amplification|$P, $c: full -> bandit|$p-full|F-$p-$c-bandit" >> "$pairs"
        echo "$fam: the fix|$P, $c: bandit -> flat|F-$p-$c-bandit|F-$p-$c-flat" >> "$pairs"
      done
    done
    [ "$fail" -eq 0 ] && python3 scripts/bootstrap_listwise.py --pairs "$pairs" --results "$RESULTS" --inputs "$OUT" \
      --out "$RESULTS/listwise-bootstrap-noise.json" ${RESAMPLES:+--resamples $RESAMPLES --flips $RESAMPLES} | tee logs/listwise-bootstrap-noise.log
    ;;
  bias-only)
    # The slot bias alone (lw-bias): full / bandit with the unlikelihood, uniform-mass and flat targets, lr {1e-3, 3e-3,
    # 1e-2} x 3 seeds, decisions kept; then paired comparisons at the validation-selected rates (ties to the smaller)
    # and the mean-field analysis of the same learner (scripts/meanfield_bias.py).
    started=$(date +%s); export CURVE_EVERY=5000
    for lr in 1e-3 3e-3 1e-2; do
      simulate "L-bias-full-lr$lr" full "lw-bias" "$lr" --seeds 3 --keep-predictions
      for neg in proportional uniform-mass flat; do
        tag=$([ "$neg" = proportional ] && echo bandit || echo "$neg")
        simulate "L-bias-$tag-lr$lr" bandit "lw-bias" "$lr" --seeds 3 --keep-predictions --bandit-negative "$neg"
      done
    done
    wait
    fail=$( (grep -lE "Traceback|Error" logs/listwise-sim-L-*.log || true) | wc -l)
    echo "runs done in $(( $(date +%s) - started )) s, $fail failed (logs/listwise-sim-L-*.log)"
    for f in logs/listwise-sim-L-*.log; do grep -hE "^  lw-" "$f" | sed -E 's/ +/ /g' | sed "s|^|$(basename "$f" .log | sed 's/listwise-sim-//'): |"; done
    sel() { python3 -c "import sys; sys.path.insert(0, 'scripts'); import bootstrap_listwise as B; from pathlib import Path; B.RESULTS = Path('$RESULTS'); print(B.selected_lr('$1'))"; }
    full=$(sel L-bias-full); bandit=$(sel L-bias-bandit); um=$(sel L-bias-uniform-mass); flat=$(sel L-bias-flat)
    echo "validation-selected: full $full, bandit $bandit, uniform-mass $um, flat $flat"
    pairs=/tmp/listwise-bias-pairs.txt
    printf '%s\n' "bias only: amplification|slot bias: full -> bandit|L-bias-full-lr$full|L-bias-bandit-lr$bandit" \
      "bias only: the fix|slot bias: bandit -> uniform-mass|L-bias-bandit-lr$bandit|L-bias-uniform-mass-lr$um" \
      "bias only: the fix|slot bias: bandit -> flat|L-bias-bandit-lr$bandit|L-bias-flat-lr$flat" > "$pairs"
    [ "$fail" -eq 0 ] && python3 scripts/bootstrap_listwise.py --pairs "$pairs" --results "$RESULTS" --inputs "$OUT" \
      --out "$RESULTS/listwise-bootstrap-bias.json" ${RESAMPLES:+--resamples $RESAMPLES --flips $RESAMPLES} | tee logs/listwise-bootstrap-bias.log
    [ "$fail" -eq 0 ] && python3 scripts/meanfield_bias.py --inputs "$OUT" --out "$RESULTS/meanfield-bias.json" | tee logs/meanfield-bias.log
    ;;
  ips-split)
    # Where IPS hurts: the inverse-propensity weights on the wrong decisions of each batch only, or on the right ones only
    # (bandit, unlikelihood loss, Table 1 rates: readout 3e-5, readout + MLP 1e-5; 3 seeds).  Compare with
    # listwise-B-*-bandit (no IPS) and listwise-A-*-bandit-ips (both halves).
    started=$(date +%s); export CURVE_EVERY=5000
    for part in "readout 3e-5" "mlp 1e-5"; do
      set -- $part
      for on in wrong right; do simulate "S-$1-ips-$on" bandit "lw-$1" "$2" --seeds 3 --keep-predictions --ips --ips-on "$on"; done
    done
    wait
    fail=$( (grep -lE "Traceback|Error" logs/listwise-sim-S-*.log || true) | wc -l)
    echo "runs done in $(( $(date +%s) - started )) s, $fail failed (logs/listwise-sim-S-*.log)"
    for f in logs/listwise-sim-S-*.log; do grep -hE "^  lw-" "$f" | sed -E 's/ +/ /g' | sed "s|^|$(basename "$f" .log | sed 's/listwise-sim-//'): |"; done
    pairs=/tmp/listwise-ips-split-pairs.txt; : > "$pairs"
    for p in readout mlp; do
      P=$([ "$p" = readout ] && echo readout || echo "readout + MLP")
      echo "ips split|$P: bandit -> IPS on wrong only|$p-bandit|S-$p-ips-wrong" >> "$pairs"
      echo "ips split|$P: bandit -> IPS on right only|$p-bandit|S-$p-ips-right" >> "$pairs"
    done
    [ "$fail" -eq 0 ] && python3 scripts/bootstrap_listwise.py --pairs "$pairs" --results "$RESULTS" --inputs "$OUT" \
      --out "$RESULTS/listwise-bootstrap-ips-split.json" ${RESAMPLES:+--resamples $RESAMPLES --flips $RESAMPLES} | tee logs/listwise-bootstrap-ips-split.log
    ;;
  runnerup)
    # Where the gold sits when the adapted judge is wrong: Table 1's full / unlikelihood / flat rows for the readout and
    # the readout + MLP rerun with --keep-ranking, then scripts/runnerup_listwise.py.
    started=$(date +%s); export CURVE_EVERY=10000
    for part in "readout 3e-5" "mlp 1e-5"; do
      set -- $part
      simulate "R-$1-full" full "lw-$1" "$2" --seeds 3 --keep-ranking
      simulate "R-$1-bandit" bandit "lw-$1" "$2" --seeds 3 --keep-ranking
      simulate "R-$1-flat" bandit "lw-$1" "$2" --seeds 3 --keep-ranking --bandit-negative flat
    done
    wait
    fail=$( (grep -lE "Traceback|Error" logs/listwise-sim-R-*.log || true) | wc -l)
    echo "runs done in $(( $(date +%s) - started )) s, $fail failed (logs/listwise-sim-R-*.log)"
    [ "$fail" -eq 0 ] && python3 scripts/runnerup_listwise.py --results "$RESULTS" --ids "$OUT/listwise-ac-test_idd.pt" \
      ${RESAMPLES:+--resamples $RESAMPLES} | tee logs/listwise-runnerup.log
    ;;
  baselines)
    # Standard alternatives to the flat target, on the unlikelihood loss with bandit feedback (Table 1 rates: readout 3e-5,
    # readout + MLP 1e-5; 3 seeds; decisions kept): a KL trust region to the zero-shot head (lambda 0.1 / 1 / 10), an
    # entropy bonus (beta 0.01 / 0.1 / 1), each selected on the validation split; a post-hoc slot correction of the final
    # head, label-free (prior) or fitted on the validation labels (val); and the flat target with the label-free correction.
    started=$(date +%s); export CURVE_EVERY=5000
    for part in "readout 3e-5" "mlp 1e-5"; do
      set -- $part; p=$1; lr=$2
      for h in 0.1 1 10; do simulate "X-$p-trust-h$h" bandit "lw-$p" "$lr" --seeds 3 --keep-predictions --trust "$h"; done
      for h in 0.01 0.1 1; do simulate "X-$p-entropy-h$h" bandit "lw-$p" "$lr" --seeds 3 --keep-predictions --entropy-reg "$h"; done
      for k in prior val; do simulate "X-$p-posthoc-$k" bandit "lw-$p" "$lr" --seeds 3 --keep-predictions --posthoc "$k"; done
      simulate "X-$p-flat-posthoc-prior" bandit "lw-$p" "$lr" --seeds 3 --keep-predictions --posthoc prior --bandit-negative flat
    done
    wait
    fail=$( (grep -lE "Traceback|Error" logs/listwise-sim-X-*.log || true) | wc -l)
    echo "runs done in $(( $(date +%s) - started )) s, $fail failed (logs/listwise-sim-X-*.log)"
    for f in logs/listwise-sim-X-*.log; do grep -hE "^  lw-" "$f" | sed -E 's/ +/ /g' | sed "s|^|$(basename "$f" .log | sed 's/listwise-sim-//'): |"; done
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
    pairs=/tmp/listwise-baseline-pairs.txt; : > "$pairs"
    for p in readout mlp; do
      P=$([ "$p" = readout ] && echo readout || echo "readout + MLP")
      tr=$(sel "X-$p-trust"); en=$(sel "X-$p-entropy"); echo "$p: trust $tr, entropy $en (validation-selected)"
      for b in "KL trust region ($tr)|X-$p-trust-h$tr" "entropy bonus ($en)|X-$p-entropy-h$en" "post-hoc prior|X-$p-posthoc-prior" "post-hoc val|X-$p-posthoc-val"; do
        name=${b%%|*}; run=${b##*|}
        echo "baseline vs unlikelihood|$P: unlikelihood -> $name|$p-bandit|$run" >> "$pairs"
        echo "baseline vs flat|$P: flat -> $name|$p-flat|$run" >> "$pairs"
      done
      echo "flat + post-hoc|$P: flat -> flat + post-hoc prior|$p-flat|X-$p-flat-posthoc-prior" >> "$pairs"
    done
    [ "$fail" -eq 0 ] && python3 scripts/bootstrap_listwise.py --pairs "$pairs" --results "$RESULTS" --inputs "$OUT" \
      --out "$RESULTS/listwise-bootstrap-baselines.json" ${RESAMPLES:+--resamples $RESAMPLES --flips $RESAMPLES} | tee logs/listwise-bootstrap-baselines.log
    ;;
  *) echo "usage: [GPUS=\"2\"] $0 export | $0 simulate | $0 ips | $0 neg | $0 boot | $0 iris-lr | $0 noise | $0 bias-only | $0 ips-split | $0 runnerup | $0 baselines"; exit 1 ;;
esac
