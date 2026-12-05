"""Paired seed and user-cluster analysis for MovieLens natural-replay slot bias."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path("results/online")
ORIGINAL = ROOT / "natural-replay" / "movielens"
EXTENSION = ROOT / "natural-replay-extra-seeds" / "movielens"
INPUTS = Path("results/head_inputs/movielens/listwise-ac-test_idd.pt")
REVERSE = Path("results/head_inputs/movielens/listwise-ac-test_idd-reverse.pt")


def per_seed(path: Path) -> dict:
    report = json.loads(path.read_text())
    (_, policies), = report["results"].items()
    (_, result), = policies.items()
    return result["per_seed"][0]


def flip_vector(run: dict, original_order: list, reversed_order: list) -> np.ndarray:
    def to_original(slots: list, order: list) -> list[int]:
        return [-1 if slot == 0 else order[i][slot - 1] for i, slot in enumerate(slots)]

    first = to_original(run["heldout_slots"], original_order)
    reverse = to_original(run["heldout_rev_slots"], reversed_order)
    return (np.asarray(first) != np.asarray(reverse)).astype(float)


def main() -> None:
    base = torch.load(INPUTS, weights_only=False)
    rev = torch.load(REVERSE, weights_only=False)
    ids = base["ids"]
    if list(ids) != list(rev["ids"]):
        raise SystemExit("original and reversed exports do not contain the same records/order map")
    clusters = np.asarray([str(record).rsplit(":", 1)[0] for record in ids])

    diffs = []
    print("MovieLens natural-frequency replay, slot bias: unlikelihood minus gold flip rate")
    for seed in range(6):
        if seed < 3:
            folder = ORIGINAL
            gold_label, bandit_label = "full", "bandit"
        else:
            folder = EXTENSION
            gold_label, bandit_label = "gold", "unlikelihood"
        suffix = f"s{seed}.json"
        gold_name = f"listwise-NR-bias-{gold_label}.{suffix}"
        bandit_name = f"listwise-NR-bias-{bandit_label}.{suffix}"
        gold = flip_vector(per_seed(folder / gold_name), base["order"], rev["order"])
        bandit = flip_vector(per_seed(folder / bandit_name), base["order"], rev["order"])
        diffs.append(bandit - gold)

    D = np.stack(diffs)
    seed_diffs = 100 * D.mean(axis=1)
    mean = float(seed_diffs.mean())
    observed = abs(mean)
    p = sum(abs(float(np.mean(seed_diffs * signs))) >= observed - 1e-12
            for signs in itertools.product((1, -1), repeat=6)) / 64

    user_ids = sorted(set(clusters))
    user_rows = {user: np.flatnonzero(clusters == user) for user in user_ids}
    rng = np.random.default_rng(20261205)
    boot = np.empty(10000)
    for b in range(len(boot)):
        seeds = rng.integers(0, 6, size=6)
        sampled_users = rng.choice(user_ids, size=len(user_ids), replace=True)
        rows = np.concatenate([user_rows[user] for user in sampled_users])
        boot[b] = 100 * D[np.ix_(seeds, rows)].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])

    print("Per-seed differences in percentage points (unlikelihood - gold): " +
          " ".join(f"{x:+.2f}" for x in seed_diffs))
    print(f"Mean: {mean:+.2f} pp; same direction: {int(np.sum(np.sign(seed_diffs) == np.sign(mean)))}/6")
    print(f"Exact two-sided sign-flip test over seeds: p={p:.4f}")
    print(f"Two-level bootstrap (seeds and users, 95% percentile CI): [{lo:+.2f}, {hi:+.2f}] pp")


if __name__ == "__main__":
    main()
