"""Seed-level check of the paired comparisons of the paper (the learned heads; the LoRA runs have their own analysis).

    python3 scripts/seed_level_check.py

bootstrap_listwise.py averages each held-out step over the seeds before resampling users, so its intervals carry the
sampling error over users but not the variation between seeds.  This script takes the seed as the unit: for every
comparison in the paper's pairs files it pairs the runs by seed (the simulator's seeds 0, 1, 2 share the replay
sampling stream) and reports the per-seed flip-rate differences, how many have the sign of the mean, their mean and
standard deviation, and the ratio of the seed-level standard error to the mean.  A comparison is flagged when a seed
disagrees in sign or the seed-level standard error exceeds half the mean.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bootstrap_listwise as B  # noqa: E402

AC = ROOT / "results/online"
DOMAINS = {  # name: (results dir, pairs files, extra pairs)
    "OneJev / AndroidControl": (AC, ["pairs-positive-only.txt"], [
        "1|slot bias: full -> bandit|L-bias-full-lr1e-3|L-bias-bandit-lr1e-3",
        "1|slot bias: bandit -> flat|L-bias-bandit-lr1e-3|L-bias-flat-lr1e-3",
        "1|readout: full -> bandit|readout-full|readout-bandit", "1|readout: bandit -> IPS|readout-bandit|readout-ips",
        "1|readout: bandit -> uniform-mass|readout-bandit|readout-uniform", "1|readout: bandit -> flat|readout-bandit|readout-flat",
        "1|readout + MLP: full -> bandit|mlp-full|mlp-bandit", "1|readout + MLP: bandit -> IPS|mlp-bandit|mlp-ips",
        "1|readout + MLP: bandit -> uniform-mass|mlp-bandit|mlp-uniform", "1|readout + MLP: bandit -> flat|mlp-bandit|mlp-flat"]),
    "decider / AndroidControl": (AC / "ac-decider", ["pairs.txt", "pairs-positive-only.txt"], []),
    "Mistral / MovieLens": (AC / "movielens-mistral", ["pairs.txt", "pairs-positive-only.txt"], []),
    "OneJev / MovieLens": (AC / "movielens", ["pairs.txt", "pairs-positive-only.txt", "pairs-baselines.txt"], []),
    "Llama / MovieLens": (AC / "movielens-llama", ["pairs.txt", "pairs-positive-only.txt"], []),
}


def flips(results: Path, name: str) -> list[float]:
    B.RESULTS = results
    (_, split), = json.loads(B.result_file(name).read_text())["results"].items(); (_, agg), = split.items()
    return [100 * s["flip_rate"] for s in agg["per_seed"]]


def main() -> None:
    flagged = total = 0
    for dom, (res, files, extra) in DOMAINS.items():
        lines = list(extra)
        for f in files:
            if (res / f).exists():
                lines += [l.strip() for l in (res / f).read_text().splitlines() if l.strip()]
        print(f"== {dom}")
        seen = set()
        for line in lines:
            _, label, a, b = line.split("|")
            if (a, b) in seen:
                continue
            seen.add((a, b))
            fa, fb = flips(res, a), flips(res, b)
            if len(fa) != len(fb):
                print(f"  {label}: seed counts differ ({len(fa)} vs {len(fb)}), skipped"); continue
            d = [y - x for x, y in zip(fa, fb)]; m = st.mean(d); sd = st.stdev(d) if len(d) > 1 else 0.0
            same = sum((x > 0) == (m > 0) and x != 0 for x in d); se = sd / len(d) ** 0.5
            flag = same < len(d) or (abs(m) > 0 and se > abs(m) / 2)
            flagged += flag; total += 1
            print(f"  {'!' if flag else ' '} {label:45s} {m:+6.2f}  per seed {' '.join(f'{x:+.1f}' for x in d):24s} "
                  f"same sign {same}/{len(d)}  s.d. {sd:4.1f}  s.e./|mean| {se / abs(m) if m else float('inf'):.2f}")
    print(f"{flagged} of {total} comparisons flagged (a seed disagrees in sign, or the seed-level s.e. exceeds half the mean)")


if __name__ == "__main__":
    main()
