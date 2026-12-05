"""Where the right answer sits when the adapted listwise judge is wrong (the paper, Section 4.3).

    python3 scripts/runnerup_listwise.py            # after run_listwise_control.sh runnerup

Reads listwise-R-<name>.json (simulate_online_head.py --keep-ranking: each seed's top-3 candidates and the gold's rank
on test_idd).  On held-out steps with a gold candidate it reports, averaged over the three seeds: accuracy (gold
ranked first), top-2 accuracy, the share of the judge's mistakes whose runner-up is the gold, and the gold's mean
rank among the mistakes; then B - A for each comparison with a 95% interval from an episode-level bootstrap of the
per-step values averaged over seeds.  Writes results/online/listwise-runnerup.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RUNS = ["readout-full", "readout-bandit", "readout-flat", "mlp-full", "mlp-bandit", "mlp-flat"]
COMPARISONS = [("readout: unlikelihood -> flat", "readout-bandit", "readout-flat"),
               ("readout + MLP: unlikelihood -> flat", "mlp-bandit", "mlp-flat"),
               ("readout: gold answers -> unlikelihood", "readout-full", "readout-bandit"),
               ("readout + MLP: gold answers -> unlikelihood", "mlp-full", "mlp-bandit")]


def per_step(path: Path):
    """Per seed and step (steps with a gold): rank of the gold (1 = first)."""
    (_, split), = json.loads(path.read_text())["results"].items(); (_, agg), = split.items()
    return np.array([s["heldout_gold_rank"] for s in agg["per_seed"]])  # seeds x steps, 0 where the gold is null


def summary(rank):
    pos = rank[0] > 0; r = rank[:, pos]
    wrong = r > 1
    return {"accuracy": 100 * (r == 1).mean(), "top2": 100 * (r <= 2).mean(),
            "runner_up_is_gold": 100 * ((r == 2) & wrong).sum() / max(wrong.sum(), 1),
            "gold_rank_when_wrong": float(r[wrong].mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results/online"))
    ap.add_argument("--ids", type=Path, default=Path("results/head_inputs/listwise-ac-test_idd.pt"))
    ap.add_argument("--resamples", type=int, default=2000)
    args = ap.parse_args()
    import torch
    ids = torch.load(args.ids, weights_only=False)["ids"]
    ranks = {n: per_step(args.results / f"listwise-R-{n}.json") for n in RUNS}
    pos = ranks[RUNS[0]][0] > 0
    ep = np.unique(np.array([i.rsplit(":", 1)[0] for i in ids])[pos], return_inverse=True)[1]
    members = [np.flatnonzero(ep == e) for e in range(ep.max() + 1)]
    report = {"runs": {}, "comparisons": {}}
    print(f"{'run':16s} {'accuracy':>9s} {'top-2':>7s} {'runner-up is gold (% of mistakes)':>34s} {'gold rank | wrong':>18s}")
    for n in RUNS:
        s = summary(ranks[n]); report["runs"][n] = s
        print(f"{n:16s} {s['accuracy']:9.1f} {s['top2']:7.1f} {s['runner_up_is_gold']:34.1f} {s['gold_rank_when_wrong']:18.2f}")
    rng = np.random.default_rng(0)
    print("\nB - A, mean over seeds [episode-level 95% CI]")
    for label, a, b in COMPARISONS:
        ra, rb = ranks[a][:, pos], ranks[b][:, pos]
        top2 = 100 * ((rb <= 2).mean(0) - (ra <= 2).mean(0))
        boot = [top2[np.concatenate([members[e] for e in rng.integers(0, len(members), len(members))])].mean() for _ in range(args.resamples)]
        sa, sb = summary(ranks[a]), summary(ranks[b])
        row = {"top2": [float(top2.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
               "runner_up_is_gold": sb["runner_up_is_gold"] - sa["runner_up_is_gold"],
               "gold_rank_when_wrong": sb["gold_rank_when_wrong"] - sa["gold_rank_when_wrong"]}
        report["comparisons"][label] = row
        print(f"  {label:44s} top-2 {row['top2'][0]:+.2f} [{row['top2'][1]:+.2f}, {row['top2'][2]:+.2f}]  "
              f"runner-up is gold {row['runner_up_is_gold']:+.1f}  gold rank | wrong {row['gold_rank_when_wrong']:+.2f}")
    out = args.results / "listwise-runnerup.json"
    out.write_text(json.dumps(report, indent=1)); print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
