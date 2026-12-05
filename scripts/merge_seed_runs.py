"""Merge per-seed simulator reports into the report a multi-seed run would have written.

    python3 scripts/merge_seed_runs.py OUT.json SEED0.json SEED1.json SEED2.json [--remove]

Each input is a simulate_online_head.py --out report of one seed (--seeds 1 --seed-start s), with the same inputs,
policies and arguments except the seed.  The merge repeats the simulator's own aggregation over seeds: numeric fields
are averaged, every *_curve is averaged point by point, per_seed lists are concatenated in seed order, and the fields
the simulator takes from the first seed (heldout_position, stream_position, propensity, ...) come from the first
input.  The arguments recorded are the first input's, with seeds and seed_start set to the merged range.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def merge(reports: list[dict]) -> dict:
    out = {"args": dict(reports[0]["args"]), "results": {}}
    starts = [int(r["args"].get("seed_start", 0)) for r in reports]
    if starts != sorted(starts) or len(set(starts)) != len(starts):
        raise SystemExit(f"seeds must be distinct and in order, got {starts}")
    for r in reports[1:]:
        a, b = dict(r["args"]), dict(reports[0]["args"])
        for k in ("seed_start", "out", "seeds", "seed"):  # "seed": lora_online.py records its seed by that name
            a.pop(k, None); b.pop(k, None)
        if a != b:
            raise SystemExit(f"arguments differ beyond the seed: {sorted(k for k in a if a.get(k) != b.get(k))}")
    out["args"]["seeds"] = str(sum(int(r["args"]["seeds"]) for r in reports))
    out["args"]["seed_start"] = str(starts[0])
    for split in reports[0]["results"]:
        out["results"][split] = {}
        for policy, first in reports[0]["results"][split].items():
            aggs = [r["results"][split][policy] for r in reports]
            weights = [len(a["per_seed"]) for a in aggs]
            total = sum(weights)
            merged = {}
            for k, v in first.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                merged[k] = sum(a[k] * w for a, w in zip(aggs, weights)) / total
            for k, v in first.items():
                if k.endswith("_curve"):
                    merged[k] = [[t, sum(a[k][i][1] * w for a, w in zip(aggs, weights)) / total] for i, (t, _) in enumerate(v)]
            for k, v in first.items():
                if k not in merged and k != "per_seed":
                    merged[k] = v  # taken from the first seed, as the simulator does
            merged["per_seed"] = [s for a in aggs for s in a["per_seed"]]
            out["results"][split][policy] = merged
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--remove", action="store_true", help="delete the per-seed inputs after a successful merge")
    args = ap.parse_args()
    reports = [json.loads(p.read_text()) for p in args.inputs]
    args.out.write_text(json.dumps(merge(reports), indent=1))
    if args.remove:
        for p in args.inputs:
            p.unlink()
    print(f"merged {len(reports)} seeds -> {args.out}")


if __name__ == "__main__":
    main()
