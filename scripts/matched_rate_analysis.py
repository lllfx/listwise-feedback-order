"""Matched-rate comparison of gold answers and the unlikelihood loss (the paper, post hoc; not part of the
pre-specified natural-replay extension).

    python3 scripts/matched_rate_analysis.py jobs      # reruns of the OneJev/AC readout and readout + MLP rate grid
                                                       # with --keep-predictions (the stored A-* runs keep no decisions)
    python3 scripts/matched_rate_analysis.py analyze   # writes results/online/matched-rate/summary.json
    python3 scripts/matched_rate_analysis.py table [OUT_DIR]   # writes OUT_DIR/tab_matched_rate.tex (default the paper/mlj)

The paper's comparisons pair each loss at its own validation-selected rate.  Here gold answers and the unlikelihood
loss are compared at the same learning rate, for every rate of the grid (slot bias 1e-3, 3e-3, 1e-2; readout and
readout + MLP 1e-5, 3e-5, 1e-4), every judge and learned part, under balanced replay (the stored grid runs, three
seeds) and natural-frequency replay (the rate grid of the extension, seeds 0-2).  Metric: reversed-order flip rate,
unlikelihood minus gold, per record averaged over seeds; episode- (AC) or user-clustered (MovieLens) bootstrap
(2,000 resamples, 95% percentile interval) and cluster sign-flip test (10,000 draws), Holm within each replay rule
and domain; also the number of seeds with the sign of the mean and gold answers' held-out accuracy at that rate.
"""
from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_from_json as R  # noqa: E402
import replay_extension_jobs as E  # noqa: E402
import scale_control_jobs as J  # noqa: E402

ROOT = Path("results/online")
OUT = ROOT / "matched-rate"
GRID = E.GRID
DOMAIN = {"ac": "AC", "decider": "AC", "movielens": "ML", "mistral": "ML", "llama": "ML"}
RESAMPLES, FLIPS = 2000, 10000
# balanced-replay grid runs: judge -> part -> loss -> file stem pattern with {lr}
BAL = {"ac": {"bias": {"full": "L-bias-full-lr{lr}", "bandit": "L-bias-bandit-lr{lr}"},
              "readout": {"full": "A-readout-full-lr{lr}", "bandit": "A-readout-bandit-lr{lr}"},
              "mlp": {"full": "A-mlp-full-lr{lr}", "bandit": "A-mlp-bandit-lr{lr}"}}}
for _d in ("movielens", "decider", "mistral", "llama"):
    BAL[_d] = {p: {loss: f"D-{p}-{loss}-lr{{lr}}" for loss in ("full", "bandit")} for p in E.PARTS}
RERUN = {("ac", "readout"), ("ac", "mlp")}  # stored runs without per-record decisions


def bal_files(dom: str, part: str, loss: str, lr: str) -> list[Path]:
    stem = BAL[dom][part][loss].format(lr=lr)
    if (dom, part) in RERUN:
        return [OUT / "reruns" / dom / f"listwise-{stem}.s{s}.json" for s in range(3)]
    return [J.PERM_JUDGES[dom][0] / f"listwise-{stem}.json"]


def jobs():
    for dom, part in sorted(RERUN):
        for loss in ("full", "bandit"):
            for lr in GRID[part]:
                src = J.PERM_JUDGES[dom][0] / f"listwise-{BAL[dom][part][loss].format(lr=lr)}.json"
                for s in range(3):
                    o = OUT / "reruns" / dom / f"listwise-{BAL[dom][part][loss].format(lr=lr)}.s{s}.json"
                    ov = {"device": "cuda", "threads": 2, "seeds": 1, "seed-start": s, "keep-predictions": "True", "out": o}
                    yield o, R.command(str(src), {k: str(v) for k, v in ov.items()})


def per_seed(files: list[Path]) -> list[dict]:
    out = []
    for f in files:
        (_, s), = json.loads(f.read_text())["results"].items(); (_, a), = s.items()
        out += a["per_seed"]
    return out


def flips(seeds: list[dict], orig: list, rev: list) -> np.ndarray:
    to = lambda slots, order: np.array([-1 if x == 0 else order[r][x - 1] for r, x in enumerate(slots)])
    return np.stack([(to(p["heldout_slots"], orig) != to(p["heldout_rev_slots"], rev)).astype(float) for p in seeds])


def analyze() -> None:
    import torch
    from multiple_testing import holm
    rng = np.random.default_rng(20261206)
    rows = []
    for dom in E.JUDGES:
        inputs = Path(J.PERM_JUDGES[dom][1])
        base = torch.load(inputs / "listwise-ac-test_idd.pt", weights_only=False)
        rev = torch.load(inputs / "listwise-ac-test_idd-reverse.pt", weights_only=False)
        ids = [i.rsplit(":", 1)[0] for i in base["ids"]]; _, cl = np.unique(ids, return_inverse=True)
        n_cl = cl.max() + 1; members = np.bincount(cl, minlength=n_cl).astype(float)
        for part in E.PARTS:
            for lr in GRID[part]:
                for replay in ("balanced", "natural"):
                    if replay == "balanced":
                        g, b = per_seed(bal_files(dom, part, "full", lr)), per_seed(bal_files(dom, part, "bandit", lr))
                    else:
                        g = per_seed([E.path(dom, "tuned", part, "full", s, lr) for s in range(3)])
                        b = per_seed([E.path(dom, "tuned", part, "bandit", s, lr) for s in range(3)])
                    D = 100 * (flips(b, base["order"], rev["order"]) - flips(g, base["order"], rev["order"]))
                    d = D.mean(0); est = float(d.mean()); e_sum = np.bincount(cl, weights=d, minlength=n_cl)
                    boot = [e_sum[k].sum() / members[k].sum() for k in (rng.integers(0, n_cl, n_cl) for _ in range(RESAMPLES))]
                    null = np.abs(rng.choice((-1.0, 1.0), size=(FLIPS, n_cl)) @ e_sum) / members.sum()
                    seed_d = D.mean(1)
                    rows.append({"replay": replay, "judge": dom, "domain": DOMAIN[dom], "part": part, "lr": lr,
                                 "difference": est, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                 "p": float((1 + (null >= abs(est) - 1e-12).sum()) / (FLIPS + 1)),
                                 "same_sign_seeds": int(np.sum(np.sign(seed_d) == np.sign(est))), "n_seeds": len(seed_d),
                                 "gold_accuracy": float(100 * np.mean([p["heldout_final"] for p in g])),
                                 "bandit_accuracy": float(100 * np.mean([p["heldout_final"] for p in b])),
                                 "stored_flip_check": [float(100 * np.mean([p["flip_rate"] for p in x])) for x in (g, b)]})
    for key in dict.fromkeys((r["replay"], r["domain"]) for r in rows):
        idx = [i for i, r in enumerate(rows) if (r["replay"], r["domain"]) == key]
        for i, v in zip(idx, holm([rows[i]["p"] for i in idx])):
            rows[i]["holm"] = float(v)
    for replay in ("balanced", "natural"):
        sub = [r for r in rows if r["replay"] == replay]
        pos = sum(r["ci95"][0] > 0 for r in sub); neg = sum(r["ci95"][1] < 0 for r in sub)
        hpos = sum(r["holm"] < 0.05 and r["difference"] > 0 for r in sub); hneg = sum(r["holm"] < 0.05 and r["difference"] < 0 for r in sub)
        print(f"== {replay}: {len(sub)} matched-rate comparisons; CI above zero {pos}, below zero {neg}, unresolved {len(sub) - pos - neg}; "
              f"Holm p<0.05 positive {hpos}, negative {hneg}")
        for r in sub:
            lo, hi = r["ci95"]; tag = "+" if lo > 0 else ("-" if hi < 0 else "0")
            print(f"  {r['judge']:9s} {r['part']:7s} lr {r['lr']:5s} {r['difference']:+6.2f} [{lo:+6.2f},{hi:+6.2f}] {tag} "
                  f"Holm {r['holm']:.4f} seeds {r['same_sign_seeds']}/{r['n_seeds']} | gold acc {r['gold_accuracy']:5.1f} unlik acc {r['bandit_accuracy']:5.1f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"resamples": RESAMPLES, "flips": FLIPS, "tests": rows}, indent=1))
    print(f"wrote {OUT / 'summary.json'}")


def table(out_dir: Path) -> None:
    """LaTeX table from the summary: one row per judge and learned part, the difference at each rate of the grid
    (low to high) under balanced and natural replay; bold where the clustered 95% interval excludes zero."""
    rows = json.loads((OUT / "summary.json").read_text())["tests"]
    num = lambda x: (f"{x:+.1f}".replace("-", "$-$") if abs(x) >= 0.05 else "0.0")
    names = {"ac": r"\onejev{} / AC", "decider": "decider / AC", "mistral": "Mistral / ML", "movielens": r"\onejev{} / ML",
             "llama": "Llama / ML"}
    parts = {"bias": "slot bias", "readout": "readout", "mlp": "readout + MLP"}
    lines = []
    for dom in ("ac", "decider", "mistral", "movielens", "llama"):
        for k, part in enumerate(E.PARTS):
            cells = []
            for replay in ("balanced", "natural"):
                for lr in sorted(GRID[part], key=float):
                    r = next(x for x in rows if (x["replay"], x["judge"], x["part"], x["lr"]) == (replay, dom, part, lr))
                    v = num(r["difference"]); lo, hi = r["ci95"]
                    cells.append(r"\textbf{" + v + "}" if lo > 0 or hi < 0 else v)
            first = (r"\multirow{3}{*}{" + names[dom] + "}") if k == 0 else ""
            lines.append(f"{first} & {parts[part]} & " + " & ".join(cells) + r" \\")
        lines[-1] += r"\midrule" if dom != "llama" else ""
    (out_dir / "tab_matched_rate.tex").write_text(
        "% generated by scripts/matched_rate_analysis.py table from " + str(OUT / "summary.json") + "\n"
        r"\begin{tabular}{llcccccc}\toprule" "\n"
        r"& & \multicolumn{3}{c}{balanced replay} & \multicolumn{3}{c}{natural replay} \\" "\n"
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n"
        r"Judge / domain & Learned part & low & mid & high & low & mid & high \\\midrule" "\n"
        + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}" "\n")
    print("wrote", out_dir / "tab_matched_rate.tex")


def main() -> None:
    if sys.argv[1] == "table":
        table(Path(sys.argv[2]) if len(sys.argv) > 2 else Path("the paper/mlj"))
    elif sys.argv[1] == "jobs":
        for o, cmd in jobs():
            print(f"{o}\t{shlex.join(cmd)}")
    else:
        analyze()


if __name__ == "__main__":
    main()
