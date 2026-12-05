# the paper: natural-replay extension, preregistration

Registered on 2026-12-06, before any of the new runs below was started. This is a
within-project timestamped registration committed to Git, not a registration with an
external registry. The job generator, runner and analysis are committed together with
this document and are not changed after the first job starts; any change is recorded
below under "Deviations" with its reason and date.

- Jobs: `scripts/replay_extension_jobs.py` (stage1, stage2, selected)
- Runner: `scripts/run_replay_extension.sh`
- Analysis: `scripts/replay_extension_analysis.py`
- Outputs: `results/online/replay-ext/`, `logs/replay-ext.log`, `results/online/replay-ext/summary.json`

## Why

The submitted version of the paper tests natural-frequency replay on OneJev only (slot bias
and readout, both domains), re-selects learning rates on MovieLens only, has three seeds for
most natural-replay cells, and measures natural-replay order dependence with the reversed
order only. Its limitations section lists each of these. This extension closes them:

- E1: six seeds for the rate-re-selected natural-replay comparisons.
- E2: learning-rate re-selection under natural replay on AndroidControl as well.
- E3: random-order flip rates for every natural-replay run.
- E4: natural replay for all five judge-domain pairs (OneJev/AC, decider/AC, OneJev/MovieLens,
  Mistral/MovieLens, Llama/MovieLens) and all three learned parts (slot bias, readout,
  readout + MLP).

## What is already known (not blind)

The following results were seen before this registration and are re-run here as
reproduction checks, not as new evidence: OneJev natural replay at the balanced runs' rates
(slot bias and readout, both domains, seeds 0-2); the MovieLens OneJev slot-bias gold and
unlikelihood runs at those rates, seeds 3-5; the MovieLens OneJev rate grid under natural
replay (slot bias and readout, seeds 0-2); and the balanced right-only runs with random
orders (seeds 0-2). Everything else (the decider, Mistral and Llama judges under natural
replay; every readout + MLP natural-replay run; AC re-selection; seeds 3-5 elsewhere;
random-order flip rates under natural replay) has not been run.

## Design

- Judges and source runs: the validation-selected balanced-replay runs behind
  `tab:families` (a), as listed by `scale_control_jobs.perm_table`. Every run reuses its
  source run's stored arguments (`rerun_from_json.py`) and changes only the replay rule
  (`--replay natural`), the seed, the learning rate (tuned condition) and the evaluation
  outputs (`--keep-predictions`, `--heldout-perms` on the four existing random-order
  exports).
- Losses: gold answers, unlikelihood, flat target, MSR (slot bias: unlikelihood run with
  `--ips`, at its rate, as in the paper). Right-only learning holds only right decisions in
  its buffer, so replay does not change it; its balanced runs are rerun for seeds 0-5 and
  serve both conditions.
- Conditions:
  - fixed: each loss at its balanced-selected rate, seeds 0-5.
  - tuned: grid slot bias {1e-3, 3e-3, 1e-2}, readout and readout + MLP {1e-5, 3e-5, 1e-4}
    (the balanced grids), seeds 0-2; the rate with the highest mean validation accuracy over
    those seeds is selected (ties to the smaller rate); seeds 3-5 are then run at the
    selected rate. Selection uses validation only.
- Size: 990 stage-1 jobs and 180 stage-2 jobs.

## Outcomes and inference

Metrics: reversed-order flip rate (rev, the paper's main measure), mean flip rate over the
four random orders (perm), held-out accuracy (acc). Comparisons B - A: gold -> unlikelihood,
unlikelihood -> flat, unlikelihood -> MSR, unlikelihood -> right-only.

For every judge x part x condition x comparison x metric:

- Record level: per-record difference averaged over the six seeds; episode- (AC) or
  user-clustered (MovieLens) bootstrap, 2,000 resamples, 95% percentile interval;
  two-sided cluster sign-flip test, 10,000 draws; Holm within each (domain, condition,
  comparison, metric) family across judges and parts, as in the paper.
- Seed level: exact two-sided sign-flip test over the six per-seed differences (64
  patterns; the smallest attainable p is 0.031, so this test is reported descriptively and
  with Holm but is not the decision criterion), and a two-level bootstrap over seeds and
  clusters, 5,000 resamples, 95% percentile interval.

Primary question: gold -> unlikelihood, rev, tuned condition, for each of the 15 judge x
part cells. A cell is described as "more order-dependent under bandit feedback" if its
two-level interval lies above zero, "less order-dependent" if it lies below zero, and
"not resolved" otherwise. Secondary: the same under the fixed condition; the perm metric;
the remedy comparisons; accuracy.

## Reporting commitments

- All 15 primary cells are reported in the paper (main text table), whatever their
  direction. Secondary results appear in full in an appendix table.
- The paper's claims about natural replay are rewritten to match these results. If the
  MovieLens OneJev slot-bias reversal is not resolved at six seeds in the tuned condition,
  the abstract no longer states it as a finding.
- Where rev and perm disagree in sign, both are reported and the claim is limited to the
  agreeing measure, as in the paper's balanced-replay random-order appendix.
- Reproduction checks (identical held-out accuracy and reversed-order flip rate for the
  re-run known settings) are reported; a failed reproduction is investigated and reported,
  not dropped.

## Deviations

None yet.
