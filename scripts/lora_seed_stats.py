"""Seed-level statistics of the LoRA backbone runs (the paper, Section 3.4 and appendix app:lora).

    python3 scripts/lora_seed_stats.py > logs/lora-seed-stats.log

Per seed and condition: held-out accuracy, flip rate, position gap, flip rate at 2.5k decisions, validation accuracy;
per comparison (paired by seed): mean difference, s.d., sign count, t(5), exact sign-flip p over the 2^6 sign patterns,
and a two-level bootstrap (seeds, then users within them; 4,000 resamples, numpy seed 0, the order of the draws as in the
analysis that produced the paper's intervals); the correlation of the flip rates across seeds; the within-seed standard
error of the unlikelihood flip rate over users (1,000 user resamples per seed); the number of seeds for 80% power.
"""
from __future__ import annotations

import itertools
import json
import math
import statistics as st
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
R, I = ROOT / "results/online/movielens-lora", ROOT / "results/head_inputs/movielens-lora"
RUNS = {"full": "full-lr3e-5", "bandit": "bandit-lr1e-4", "right-only": "right-only-lr1e-4", "flat": "flat-lr3e-5"}


def main() -> None:
    H = torch.load(I / "listwise-ac-test_idd.pt", weights_only=False); Hr = torch.load(I / "listwise-ac-test_idd-reverse.pt", weights_only=False)
    gold = np.array(H["gold"]); users = np.array([str(i).rsplit(":", 1)[0] for i in H["ids"]]); K = H["mask"].sum(1).numpy()
    seeds = {}
    for c, n in RUNS.items():
        d = json.loads((R / f"listwise-L-{n}.json").read_text()); (_, s), = d["results"].items(); (_, a), = s.items()
        rows = []
        for ps in a["per_seed"]:
            f = np.array(ps["heldout_slots"]); r = ps["heldout_rev_slots"]
            fo = np.array([-1 if p == 0 else H["order"][i][p - 1] for i, p in enumerate(f)])
            ro = np.array([-1 if p == 0 else Hr["order"][i][p - 1] for i, p in enumerate(r)])
            rows.append({"flip": (fo != ro).astype(float), "slots": f, "acc": ps["heldout_final"], "flipr": ps["flip_rate"],
                         "gap": ps["position_tv_curve"][-1][1], "flip2500": dict(ps["flip_curve"]).get(2500),
                         "val": ps["validation_final"]})
        seeds[c] = rows
    print("== per seed: accuracy / flip / gap / flip at 2.5k / validation (%)")
    for c, rows in seeds.items():
        for i, r in enumerate(rows):
            print(f"  {c:10s} s{i}: {100*r['acc']:.2f} / {100*r['flipr']:.2f} / {r['gap']:.3f} / {100*r['flip2500']:.1f} / {100*r['val']:.1f}")
        A = [100 * r["acc"] for r in rows]; F = [100 * r["flipr"] for r in rows]
        print(f"  {c:10s} mean (pstdev): accuracy {st.mean(A):.2f} ({st.pstdev(A):.2f}), flip {st.mean(F):.2f} ({st.pstdev(F):.2f}); "
              f"flip at 2.5k mean {100*st.mean(r['flip2500'] for r in rows):.1f}")
    acc = {c: np.array([r["acc"] for r in v]) for c, v in seeds.items()}
    d = 100 * (acc["full"] - acc["bandit"])
    print(f"== accuracy, full minus unlikelihood, per seed: {[round(x, 3) for x in d]}, min {d.min():.3f}, max {d.max():.3f}, positive {int((d > 0).sum())}/6")
    val = {c: np.array([r["val"] for r in v]) for c, v in seeds.items()}
    print(f"== validation accuracy, full minus unlikelihood, positive in {int((val['full'] > val['bandit']).sum())}/6")
    F = {c: np.array([r["flipr"] for r in v]) for c, v in seeds.items()}
    print("== correlation over seeds of the flip rate")
    for a_, b_ in (("full", "bandit"), ("bandit", "right-only"), ("bandit", "flat"), ("right-only", "flat")):
        print(f"  {a_} vs {b_}: r = {np.corrcoef(F[a_], F[b_])[0, 1]:+.2f}")
    print("== seed-level tests (n = 6, paired by seed)")
    for a_, b_ in (("full", "bandit"), ("bandit", "right-only"), ("bandit", "flat"), ("full", "flat")):
        x = 100 * (F[b_] - F[a_]); t = x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))
        perms = [np.mean(x * np.array(sg)) for sg in itertools.product([1, -1], repeat=len(x))]
        p = np.mean([abs(v) >= abs(x.mean()) - 1e-12 for v in perms])
        print(f"  {a_} -> {b_}: per seed {[round(v, 1) for v in x]}, mean {x.mean():+.2f}, s.d. {x.std(ddof=1):.2f}, "
              f"t(5) = {t:+.2f}, exact sign-flip p = {p:.3f}, positive {int((x > 0).sum())}/6")
    print("== two-level bootstrap (seeds, then users), 4000 resamples")
    uids = sorted(set(users)); uidx = {u: np.where(users == u)[0] for u in uids}
    rng = np.random.default_rng(0)
    for a_, b_ in (("full", "bandit"), ("bandit", "right-only"), ("bandit", "flat")):
        A = np.stack([r["flip"] for r in seeds[a_]]); B = np.stack([r["flip"] for r in seeds[b_]]); D = B - A
        boots = []
        for _ in range(4000):
            ss = rng.integers(0, 6, 6); us = rng.choice(len(uids), len(uids))
            idx = np.concatenate([uidx[uids[u]] for u in us]); boots.append(100 * D[ss][:, idx].mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        boots2 = []
        for _ in range(4000):  # the seeds of the two conditions resampled independently (drawn here to keep the stream)
            sa = rng.integers(0, 6, 6); sb = rng.integers(0, 6, 6); us = rng.choice(len(uids), len(uids))
            idx = np.concatenate([uidx[uids[u]] for u in us]); boots2.append(100 * (B[sb][:, idx].mean() - A[sa][:, idx].mean()))
        print(f"  {a_} -> {b_}: {100 * D.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] (seeds independent: "
              f"[{np.percentile(boots2, 2.5):+.2f}, {np.percentile(boots2, 97.5):+.2f}])")
    Bf = np.stack([r["flip"] for r in seeds["bandit"]])
    rng = np.random.default_rng(0); ses = []
    for fl in Bf:
        bs = [fl[np.concatenate([uidx[uids[k]] for k in rng.integers(0, len(uids), len(uids))])].mean() for _ in range(1000)]
        ses.append(100 * np.std(bs))
    sd_seed = 100 * Bf.mean(1).std(ddof=1)
    print(f"== unlikelihood flip rate: s.d. of the seed means {sd_seed:.2f} points; within-seed standard error over users "
          f"{[round(x, 2) for x in ses]} (mean {np.mean(ses):.2f}); ratio {sd_seed / np.mean(ses):.1f}")
    x = 100 * (F["bandit"] - F["full"]); n = ((2.8 * x.std(ddof=1)) / x.mean()) ** 2
    print(f"== seeds for 80% power at alpha 0.05 (normal approximation) to detect the full -> unlikelihood mean {x.mean():.2f} "
          f"with seed s.d. {x.std(ddof=1):.2f}: {n:.1f}")
    print("== first-quarter share of the choices (right candidates: "
          f"{np.mean([(g - 1) * 4 // k == 0 for g, k in zip(gold, K) if g > 0]):.3f})")
    for c in ("bandit", "right-only"):
        print(f"  {c}: " + ", ".join(f"s{i} {np.mean([(p - 1) * 4 // k == 0 for p, k in zip(r['slots'], K) if p > 0]):.3f}"
                                     for i, r in enumerate(seeds[c])))


if __name__ == "__main__":
    main()
