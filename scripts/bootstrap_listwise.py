"""Episode-clustered uncertainty for the direction-A comparisons of the paper (Table 1).

    bash scripts/run_listwise_control.sh boot        # reruns the rows below with --keep-predictions, then this script
    python3 scripts/bootstrap_listwise.py [--resamples 2000] [--flips 10000]

Each row of Table 1 is rerun at its validation-selected learning rate (best mean validation accuracy over three seeds
in the `ips` / `neg` sweeps, ties to the smaller rate; checked here against results/online/listwise-{A,N}-*.json) with
the final decisions of every seed on test_idd and on its reversed twin kept.  For each comparison A -> B this prints
B - A of
  accuracy   share of held-out records decided right,
  flip       share of records whose decision changes when the candidates are listed in reverse (listwise only),
  TV         position gap: total variation between the relative-position quarters of chosen and right candidates,
averaged over the three seeds (a record's correctness and flip are averaged over seeds first, so seed-to-seed
variation is not part of the error), with a 95% percentile interval from a record-level bootstrap and from an
episode-level bootstrap (AndroidControl steps of one episode share the goal and the app; 2,421 records, ids
"episode:step"), and a two-sided p-value: for accuracy and flip an episode-level sign-flip permutation test, for TV
twice the smaller tail of the episode-level bootstrap around zero.  Multiplicity as in scripts/cluster_bootstrap.py:
Holm within each family (one per question of Section 4, fixed before the results), Benjamini-Hochberg q over all.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multiple_testing import bh, holm  # noqa: E402

RESULTS = Path("results/online")
INPUTS = Path("results/head_inputs")
# name: (feedback, policy, learning rate, extra simulator args, sweep prefix the rate was selected from)
RUNS = {
    "readout-full": ("full", "lw-readout", "3e-5", "", "A-readout-full"),
    "readout-bandit": ("bandit", "lw-readout", "3e-5", "", "A-readout-bandit"),
    "readout-ips": ("bandit", "lw-readout", "1e-5", "--ips", "A-readout-bandit-ips"),
    "readout-uniform": ("bandit", "lw-readout", "1e-5", "--bandit-negative uniform-mass", "N-readout-bandit-uniform-mass"),
    "readout-flat": ("bandit", "lw-readout", "3e-5", "--bandit-negative flat", "N-readout-bandit-flat"),
    "mlp-full": ("full", "lw-mlp", "1e-5", "", "A-mlp-full"),
    "mlp-bandit": ("bandit", "lw-mlp", "1e-5", "", "A-mlp-bandit"),
    "mlp-ips": ("bandit", "lw-mlp", "3e-5", "--ips", "A-mlp-bandit-ips"),
    "mlp-uniform": ("bandit", "lw-mlp", "1e-5", "--bandit-negative uniform-mass", "N-mlp-bandit-uniform-mass"),
    "mlp-flat": ("bandit", "lw-mlp", "1e-5", "--bandit-negative flat", "N-mlp-bandit-flat"),
    "span-bandit": ("bandit", "lw-span-mlp", "1e-2", "", None),
    "span-flat": ("bandit", "lw-span-mlp", "1e-2", "--bandit-negative flat", None),
    "iris-bandit": ("bandit", "proj", "3e-4", "", None),
    "iris-uniform": ("bandit", "proj", "3e-4", "--bandit-negative uniform-mass", None),
    "iris-flat": ("bandit", "proj", "3e-4", "--bandit-negative flat", None),
}
# The Iris rows, once `run_listwise_control.sh iris-lr` has swept them (with --keep-predictions), are read from the
# sweep at their validation-selected rate instead of from the single-rate listwise-B-iris-* runs.
IRIS_SWEEP = {"iris-bandit": "I-iris-bandit", "iris-uniform": "I-iris-uniform-mass", "iris-flat": "I-iris-flat"}


def result_file(name: str) -> Path:
    sweep = IRIS_SWEEP.get(name)
    if sweep is not None and any(RESULTS.glob(f"listwise-{sweep}-lr*.json")):
        return RESULTS / f"listwise-{sweep}-lr{selected_lr(sweep)}.json"
    if name in RUNS:
        return RESULTS / f"listwise-B-{name}.json"
    return RESULTS / f"listwise-{name}.json"  # any other run kept with --keep-predictions, by its file stem
COMPARISONS = [  # family (one per question), label, A, B
    ("1 amplification", "readout: gold answers -> bandit", "readout-full", "readout-bandit"),
    ("1 amplification", "readout + MLP: gold answers -> bandit", "mlp-full", "mlp-bandit"),
    ("2 selection (IPS)", "readout: bandit -> bandit + IPS", "readout-bandit", "readout-ips"),
    ("2 selection (IPS)", "readout + MLP: bandit -> bandit + IPS", "mlp-bandit", "mlp-ips"),
    ("3 the fix", "readout: bandit -> uniform-mass", "readout-bandit", "readout-uniform"),
    ("3 the fix", "readout: bandit -> flat", "readout-bandit", "readout-flat"),
    ("3 the fix", "readout + MLP: bandit -> uniform-mass", "mlp-bandit", "mlp-uniform"),
    ("3 the fix", "readout + MLP: bandit -> flat", "mlp-bandit", "mlp-flat"),
    ("4 fix vs gold answers", "readout: gold answers -> flat", "readout-full", "readout-flat"),
    ("4 fix vs gold answers", "readout + MLP: gold answers -> flat", "mlp-full", "mlp-flat"),
    ("5 controls", "span probe: bandit -> flat", "span-bandit", "span-flat"),
    ("5 controls", "Iris: bandit -> uniform-mass", "iris-bandit", "iris-uniform"),
    ("5 controls", "Iris: bandit -> flat", "iris-bandit", "iris-flat"),
]
BINS = 4


def selected_lr(prefix: str) -> str:
    """Best mean validation accuracy over seeds in the sweep, ties to the smaller learning rate."""
    best = None
    for f in sorted(RESULTS.glob(f"listwise-{prefix}-lr*.json"), key=lambda q: float(q.stem.rsplit("-lr", 1)[1])):
        (_, split), = json.loads(f.read_text())["results"].items(); (_, agg), = split.items()
        val = sum(s["validation_final"] for s in agg["per_seed"]) / len(agg["per_seed"])
        if best is None or val > best[0] + 1e-12:
            best = (val, f.stem.rsplit("-lr", 1)[1])
    return best[1] if best else None


def list_runs() -> None:
    """One line per run for scripts/run_listwise_control.sh boot: name|feedback|policy|lr|extra|train|heldout."""
    for name, (feedback, policy, lr, extra, sweep) in RUNS.items():
        if sweep is not None and selected_lr(sweep) not in (None, lr):
            raise SystemExit(f"{name}: lr {lr} is not the validation-selected {selected_lr(sweep)} of {sweep}")
        iris = name.startswith("iris")
        train = INPUTS / ("zeroshot-ac-train30k-pre.pt" if iris else "listwise-ac-train30k.pt")
        held = INPUTS / ("zeroshot-ac-test_idd-pre.pt" if iris else "listwise-ac-test_idd.pt")
        print(f"{name}|{feedback}|{policy}|{lr}|{extra}|{train}|{held}")


def load_heldout(path: Path) -> dict:
    import torch
    d = torch.load(path, weights_only=False)
    out = {"ids": list(d["ids"]), "gold": d["gold"].numpy(), "k": d["mask"].sum(1).numpy(), "order": d.get("order")}
    rev = path.with_name(path.stem + "-reverse.pt")
    if rev.exists():
        r = torch.load(rev, weights_only=False)
        assert list(r["ids"]) == out["ids"]
        out["order_rev"] = r["order"]
    return out


def run_arrays(name: str, held: dict) -> dict:
    """Per seed: correct, flipped (listwise) and the displayed slots, from listwise-B-<name>.json (or the Iris sweep)."""
    (_, split), = json.loads(result_file(name).read_text())["results"].items(); (_, agg), = split.items()
    seeds = []
    for s in agg["per_seed"]:
        slots = np.array(s["heldout_slots"])
        if len(slots) != len(held["gold"]):
            raise SystemExit(f"{result_file(name)}: {len(slots)} held-out decisions, the export has {len(held['gold'])}")
        seed = {"slots": slots, "correct": (slots == held["gold"]).astype(float)}
        if "heldout_rev_slots" in s and held.get("order") is not None:
            fwd = [-1 if p == 0 else held["order"][r][p - 1] for r, p in enumerate(slots)]
            rev = [-1 if p == 0 else held["order_rev"][r][p - 1] for r, p in enumerate(s["heldout_rev_slots"])]
            seed["flip"] = (np.array(fwd) != np.array(rev)).astype(float)
        seeds.append(seed)
    return {"seeds": seeds, "correct": np.mean([s["correct"] for s in seeds], 0),
            "flip": np.mean([s["flip"] for s in seeds], 0) if all("flip" in s for s in seeds) else None}


def tv(slots_by_seed, gold, k, idx) -> float:
    """Position gap on the records idx (with repeats), averaged over seeds."""
    g = gold[idx]; kk = k[idx]; vals = []
    for slots in slots_by_seed:
        p = slots[idx]; both = (p > 0) & (g > 0)
        if not both.any():
            return float("nan")
        pb = np.minimum(BINS - 1, (p[both] - 1) * BINS // kk[both]); gb = np.minimum(BINS - 1, (g[both] - 1) * BINS // kk[both])
        vals.append(0.5 * np.abs(np.bincount(pb, minlength=BINS) - np.bincount(gb, minlength=BINS)).sum() / both.sum())
    return float(np.mean(vals))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list-runs", action="store_true", help="print the runs for run_listwise_control.sh boot")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--flips", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="default: <results>/listwise-bootstrap.json")
    ap.add_argument("--results", type=Path, default=RESULTS, help="simulator outputs (listwise-{A,N,B}-*.json)")
    ap.add_argument("--inputs", type=Path, default=INPUTS, help="exports (listwise-ac-*.pt, zeroshot-ac-*-pre.pt)")
    ap.add_argument("--pairs", type=Path, default=None,
                    help="compare these instead of Table 1: one 'family|label|A|B' per line, A and B a Table 1 row name or "
                         "the stem of a results file without 'listwise-' (e.g. F-readout-noise0.2-flat)")
    args = ap.parse_args()
    globals()["RESULTS"], globals()["INPUTS"] = args.results, args.inputs
    args.out = args.out or args.results / "listwise-bootstrap.json"
    if args.list_runs:
        list_runs(); return
    helds = {"listwise": load_heldout(INPUTS / "listwise-ac-test_idd.pt")}
    if (INPUTS / "zeroshot-ac-test_idd-pre.pt").exists():  # the candidate-memory control (AndroidControl only)
        helds["iris"] = load_heldout(INPUTS / "zeroshot-ac-test_idd-pre.pt")
    for h in helds.values():
        ep = np.array([i.rsplit(":", 1)[0] for i in h["ids"]]); _, h["ep"] = np.unique(ep, return_inverse=True)
        h["members"] = [np.flatnonzero(h["ep"] == e) for e in range(h["ep"].max() + 1)]
    comparisons = COMPARISONS
    if args.pairs:
        comparisons = [tuple(x.strip() for x in line.split("|")) for line in args.pairs.read_text().splitlines() if line.strip()]
    print("reruns against their sweep (mean held-out accuracy over seeds; should match exactly):")
    for name, (_, _, lr, _, sweep) in ([] if args.pairs else RUNS.items()):
        if sweep is None:
            continue
        def mean_acc(f):
            (_, split), = json.loads(f.read_text())["results"].items(); (_, agg), = split.items()
            return 100 * sum(x["heldout_final"] for x in agg["per_seed"]) / len(agg["per_seed"])
        a, b = mean_acc(RESULTS / f"listwise-B-{name}.json"), mean_acc(RESULTS / f"listwise-{sweep}-lr{lr}.json")
        print(f"  {name:<18} rerun {a:6.2f}  sweep {b:6.2f}{'' if abs(a - b) < 0.05 else '   <-- differs'}")
    for name in ([] if args.pairs else IRIS_SWEEP):
        print(f"  {name:<18} read from {result_file(name).name}")
    cache = {}
    print(f"\nB - A; [record-level 95% CI] [episode-level 95% CI] p (episode-level); {args.resamples} resamples, mean of 3 seeds")
    tests = []; family = None
    for fam, label, a, b in comparisons:
        h = helds["iris" if a.startswith("iris") else "listwise"]
        for n in (a, b):
            if n not in cache:
                cache[n] = run_arrays(n, h)
        A, B = cache[a], cache[b]
        if fam != family:
            print(f"\n== {fam}"); family = fam
        rng = np.random.default_rng(args.seed); n_rec = len(h["ids"]); n_ep = len(h["members"])
        parts = []
        metrics = [("accuracy", 100 * (B["correct"] - A["correct"]))]
        if A["flip"] is not None and B["flip"] is not None:
            metrics.append(("flip", 100 * (B["flip"] - A["flip"])))
        for name, d in metrics:  # per-record differences, averaged over seeds
            est = d.mean()
            rec = [d[rng.integers(0, n_rec, n_rec)].mean() for _ in range(args.resamples)]
            e_sum = np.bincount(h["ep"], weights=d, minlength=n_ep); e_n = np.bincount(h["ep"], minlength=n_ep).astype(float)
            epi = [e_sum[pick].sum() / e_n[pick].sum() for pick in (rng.integers(0, n_ep, n_ep) for _ in range(args.resamples))]
            perm = np.abs(rng.choice((-1.0, 1.0), size=(args.flips, n_ep)) @ e_sum) / e_n.sum()
            p = (1 + (perm >= abs(est) - 1e-12).sum()) / (args.flips + 1)
            tests.append((fam, label, name, est, p, (np.percentile(epi, 2.5), np.percentile(epi, 97.5))))
            parts.append(f"{name} {est:+6.2f} [{np.percentile(rec, 2.5):+6.2f},{np.percentile(rec, 97.5):+6.2f}] "
                         f"[{np.percentile(epi, 2.5):+6.2f},{np.percentile(epi, 97.5):+6.2f}] p {p:.4f}")
        sa = [s["slots"] for s in A["seeds"]]; sb = [s["slots"] for s in B["seeds"]]; all_idx = np.arange(n_rec)
        est = tv(sb, h["gold"], h["k"], all_idx) - tv(sa, h["gold"], h["k"], all_idx)
        rec, epi = [], []
        for _ in range(args.resamples):
            i = rng.integers(0, n_rec, n_rec); rec.append(tv(sb, h["gold"], h["k"], i) - tv(sa, h["gold"], h["k"], i))
            i = np.concatenate([h["members"][e] for e in rng.integers(0, n_ep, n_ep)])
            epi.append(tv(sb, h["gold"], h["k"], i) - tv(sa, h["gold"], h["k"], i))
        epi = np.array(epi)
        p = max(min(1.0, 2 * min((epi <= 0).mean(), (epi >= 0).mean())), 1 / (len(epi) + 1))
        tests.append((fam, label, "TV", est, p, (np.percentile(epi, 2.5), np.percentile(epi, 97.5))))
        parts.append(f"TV {est:+.3f} [{np.percentile(rec, 2.5):+.3f},{np.percentile(rec, 97.5):+.3f}] "
                     f"[{np.percentile(epi, 2.5):+.3f},{np.percentile(epi, 97.5):+.3f}] p {p:.4f}")
        print(f"  {label}  ({n_ep} episodes)\n    " + "\n    ".join(parts))

    q_all = bh([t[4] for t in tests]); adj = {}
    for f in dict.fromkeys(t[0] for t in tests):
        idx = [i for i, t in enumerate(tests) if t[0] == f]
        for i, v in zip(idx, holm([tests[i][4] for i in idx])):
            adj[i] = v
    print(f"\n== multiplicity: {len(tests)} tests; Holm within family, Benjamini-Hochberg q over all")
    print(f"  {'family':<24}{'comparison':<42}{'metric':<10}{'B-A':>8}{'p':>9}{'Holm':>9}{'BH q':>9}")
    rows = []
    for i, (f, label, m, est, p, ci) in enumerate(tests):
        flag = " *" if adj[i] < 0.05 else ""
        print(f"  {f:<24}{label[:41]:<42}{m:<10}{est:+8.3f}{p:9.4f}{adj[i]:9.4f}{q_all[i]:9.4f}{flag}")
        rows.append({"family": f, "comparison": label, "metric": m, "difference": est, "episode_ci95": [float(ci[0]), float(ci[1])], "p": p, "holm": adj[i], "bh_q": q_all[i]})
    print("  * Holm-adjusted p < 0.05 within its family")
    args.out.write_text(json.dumps({"resamples": args.resamples, "flips": args.flips, "tests": rows}, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
