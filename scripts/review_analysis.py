"""Analysis of the review checks of the paper (scripts/run_review_checks.sh).

    python3 scripts/review_analysis.py replay   # natural vs balanced replay, OneJev on AndroidControl and MovieLens
    python3 scripts/review_analysis.py seeds    # six seeds for the section-marked comparisons of tab:families

replay: merges the three seeds of every natural-replay run (merge_seed_runs.py), copies the right-only runs (whose
buffer holds right decisions only, so replay changes nothing) next to them, and runs the paired bootstrap
(bootstrap_listwise.py; Holm within this file) for gold -> unlikelihood, unlikelihood -> right-only, -> flat and -> MSR;
then prints each loss's held-out accuracy and flip rate under balanced and natural replay.
seeds: per-seed flip-rate differences B - A for seeds 0-5 (0-2 from the paper's runs, 3-5 from results/online/
extra-seeds), the number with the sign of the mean, the exact sign-flip p over the 2^6 sign patterns, and a two-level
bootstrap (seeds, then episodes or users; 4,000 resamples, numpy seed 0).
"""
from __future__ import annotations

import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_jobs as RJ  # noqa: E402

ROOT = Path("results/online")
INPUTS = {"ac": "results/head_inputs", "movielens": "results/head_inputs/movielens", "decider": "results/head_inputs/ac-decider",
          "mistral": "results/head_inputs/movielens-mistral", "llama": "results/head_inputs/movielens-llama"}
RESULTS = {"ac": ROOT, "movielens": ROOT / "movielens", "decider": ROOT / "ac-decider", "mistral": ROOT / "movielens-mistral",
           "llama": ROOT / "movielens-llama"}


def agg(path: Path):
    (_, s), = json.loads(path.read_text())["results"].items(); (_, a), = s.items()
    return a


def replay() -> None:
    orig = {"ac": {"bias-full": "L-bias-full-lr1e-3", "bias-bandit": "L-bias-bandit-lr1e-3", "bias-right-only": "P-bias-lr3e-3",
                   "bias-flat": "L-bias-flat-lr1e-3", "bias-msr": None, "readout-full": "B-readout-full", "readout-bandit": "B-readout-bandit",
                   "readout-right-only": "sel:P-readout", "readout-flat": "B-readout-flat", "readout-msr": "B-readout-ips"},
            "movielens": {"bias-full": "sel:D-bias-full", "bias-bandit": "sel:D-bias-bandit", "bias-right-only": "sel:P-bias",
                          "bias-flat": "sel:D-bias-flat", "bias-msr": None, "readout-full": "sel:D-readout-full",
                          "readout-bandit": "sel:D-readout-bandit", "readout-right-only": "sel:P-readout",
                          "readout-flat": "sel:D-readout-flat", "readout-msr": "sel:D-readout-ips"}}
    for dom in ("ac", "movielens"):
        d = ROOT / "natural-replay" / dom
        for name in ("bias-full", "bias-bandit", "bias-flat", "bias-msr", "readout-full", "readout-bandit", "readout-flat", "readout-msr"):
            m = d / f"listwise-NR-{name}.json"
            if not m.exists():
                subprocess.run(["python3", "scripts/merge_seed_runs.py", str(m), *[str(d / f"listwise-NR-{name}.s{s}.json") for s in range(3)]],
                               check=True, capture_output=True)
        for p in ("bias", "readout"):  # right-only: the balanced runs
            shutil.copy(RJ.sel(RESULTS[dom], orig[dom][f"{p}-right-only"]), d / f"listwise-NR-{p}-right-only.json")
        pairs = d / "pairs.txt"
        pairs.write_text("".join(f"{k} natural replay|{P}: {a} -> {b}|NR-{p}-{a}|NR-{p}-{b}\n"
                                 for p, P in (("bias", "slot bias"), ("readout", "readout"))
                                 for k, a, b in ((1, "full", "bandit"), (2, "bandit", "right-only"), (3, "bandit", "flat"), (2, "bandit", "msr"))))
        print(f"== {dom}: paired bootstrap under natural replay")
        r = subprocess.run(["python3", "scripts/bootstrap_listwise.py", "--pairs", str(pairs), "--results", str(d), "--inputs", INPUTS[dom],
                            "--out", str(d / "listwise-bootstrap.json")], check=True, capture_output=True, text=True)
        tests = json.loads((d / "listwise-bootstrap.json").read_text())["tests"]
        for t in tests:
            if t["metric"] in ("flip", "accuracy"):
                lo, hi = t["episode_ci95"]
                print(f"  {t['comparison']:40s} {t['metric']:8s} {t['difference']:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] Holm {t['holm']:.4f}")
        print(f"== {dom}: accuracy / flip rate (%), balanced (the paper's runs) | natural")
        for name in ("bias-full", "bias-bandit", "bias-right-only", "bias-flat", "bias-msr", "readout-full", "readout-bandit",
                     "readout-right-only", "readout-flat", "readout-msr"):
            o = orig[dom][name]
            bal = agg(RJ.sel(RESULTS[dom], o)) if o else None
            nat = agg(d / f"listwise-NR-{name}.json")
            fb = f"{100 * bal['heldout_final']:5.1f} / {100 * bal['flip_rate']:5.1f}" if bal else "   -- /   --"
            print(f"  {name:20s} {fb} | {100 * nat['heldout_final']:5.1f} / {100 * nat['flip_rate']:5.1f}")


COMPARISONS = [  # label, domain, A, B (run stems; sel: = validation-selected rate)
    ("OneJev / AC, readout: unlikelihood -> MSR", "ac", "B-readout-bandit", "B-readout-ips"),
    ("decider / AC, readout: unlikelihood -> MSR", "decider", "sel:D-readout-bandit", "sel:D-readout-ips"),
    ("Mistral / ML, readout + MLP: gold -> unlikelihood", "mistral", "sel:D-mlp-full", "sel:D-mlp-bandit"),
    ("Mistral / ML, readout + MLP: unlikelihood -> MSR", "mistral", "sel:D-mlp-bandit", "sel:D-mlp-ips"),
    ("Mistral / ML, readout + MLP: unlikelihood -> right-only", "mistral", "sel:D-mlp-bandit", "sel:P-mlp"),
    ("OneJev / ML, readout + MLP: unlikelihood -> MSR", "movielens", "sel:D-mlp-bandit", "sel:D-mlp-ips"),
    ("Llama / ML, readout + MLP: gold -> unlikelihood", "llama", "sel:D-mlp-full", "sel:D-mlp-bandit"),
    ("Llama / ML, readout + MLP: unlikelihood -> flat", "llama", "sel:D-mlp-bandit", "sel:D-mlp-flat"),
    ("Llama / ML, readout + MLP: unlikelihood -> MSR", "llama", "sel:D-mlp-bandit", "sel:D-mlp-ips"),
]


def per_record_flips(dom: str, src: Path):
    """[seed, record] 0/1 flips under reversal for seeds 0-5, and the cluster id of every record."""
    H = torch.load(Path(INPUTS[dom]) / "listwise-ac-test_idd.pt", weights_only=False)
    Hr = torch.load(Path(INPUTS[dom]) / "listwise-ac-test_idd-reverse.pt", weights_only=False)
    seeds = list(agg(src)["per_seed"]) + [agg(ROOT / "extra-seeds" / dom / src.name.replace(".json", f".s{s}.json"))["per_seed"][0] for s in (3, 4, 5)]
    rows = []
    for ps in seeds:
        f = ps["heldout_slots"]; r = ps["heldout_rev_slots"]
        fo = np.array([-1 if p == 0 else H["order"][i][p - 1] for i, p in enumerate(f)])
        ro = np.array([-1 if p == 0 else Hr["order"][i][p - 1] for i, p in enumerate(r)])
        rows.append((fo != ro).astype(float))
    clusters = np.array([str(i).rsplit(":", 1)[0] for i in H["ids"]])
    return np.stack(rows), clusters, [100 * ps["flip_rate"] for ps in seeds]


def seeds() -> None:
    print("comparison: flip-rate difference B - A per seed (0-5); same sign; exact sign-flip p; two-level bootstrap 95%")
    for label, dom, a, b in COMPARISONS:
        A, cl, fa = per_record_flips(dom, RJ.sel(RESULTS[dom], a)); Bm, _, fb = per_record_flips(dom, RJ.sel(RESULTS[dom], b))
        d = np.array(fb) - np.array(fa); m = d.mean()
        same = int(((d > 0) == (m > 0)).sum())
        p = np.mean([abs(np.mean(d * np.array(sg))) >= abs(m) - 1e-12 for sg in itertools.product([1, -1], repeat=len(d))])
        ids = sorted(set(cl)); idx = {u: np.where(cl == u)[0] for u in ids}; rng = np.random.default_rng(0); D = Bm - A; boots = []
        for _ in range(4000):
            ss = rng.integers(0, len(d), len(d)); us = rng.choice(len(ids), len(ids))
            ix = np.concatenate([idx[ids[u]] for u in us]); boots.append(100 * D[ss][:, ix].mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"  {label:55s} {' '.join(f'{x:+5.1f}' for x in d)} | mean {m:+5.2f} | {same}/6 | p {p:.3f} | [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    {"replay": replay, "seeds": seeds}[sys.argv[1]]()
