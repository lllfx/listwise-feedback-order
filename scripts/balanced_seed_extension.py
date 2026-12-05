"""Six seeds for the balanced-replay gold vs unlikelihood comparisons of tab:families (a) (the paper; added after the
pre-specified natural-replay extension, at a reviewer's request, so that both replay rules are judged by the same
criterion).

    python3 scripts/balanced_seed_extension.py jobs      # seeds 3-5 of gold answers and the unlikelihood loss, balanced
                                                         # replay, each judge and learned part at its selected rate
    python3 scripts/balanced_seed_extension.py analyze   # writes results/online/balanced-6seed/summary.json
    python3 scripts/balanced_seed_extension.py table [OUT_DIR]   # writes OUT_DIR/tab_balanced_6seed.tex

Seeds 0-2 are the reruns of results/online/multi-perm (same runs as the paper's, with per-record decisions in the
original, reversed and four random orders); seeds 3-5 rerun the same stored arguments with --seed-start 3..5.  The
analysis is replay_extension_analysis.stats: per-record difference averaged over the six seeds with an episode- (AC)
or user-clustered (MovieLens) bootstrap and sign-flip test, Holm within each domain and metric, the exact sign-flip
test over the six per-seed differences, and the two-level bootstrap over seeds and clusters, whose interval is the
criterion of the natural-replay extension.
"""
from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_from_json as R  # noqa: E402
import replay_extension_analysis as A  # noqa: E402
import replay_extension_jobs as E  # noqa: E402
import scale_control_analysis as S  # noqa: E402
import scale_control_jobs as J  # noqa: E402

ROOT = Path("results/online")
OUT = ROOT / "balanced-6seed"


def seed_file(dom: str, part: str, loss: str, s: int) -> Path:
    src, _ = E.sources(dom)[part][loss]
    stem = src.name[len("listwise-"):-len(".json")]
    if s < 3:
        return ROOT / "multi-perm" / dom / f"listwise-{stem}.s{s}.json"
    return OUT / dom / f"listwise-{stem}.s{s}.json"


def jobs():
    for dom in E.JUDGES:
        for part in E.PARTS:
            for loss in ("full", "bandit"):
                src, extra = E.sources(dom)[part][loss]
                for s in (3, 4, 5):
                    o = seed_file(dom, part, loss, s)
                    ov = {"device": "cuda", "threads": 2, "seeds": 1, "seed-start": s, "keep-predictions": "True",
                          "heldout-perms": E.perms_for(src), **extra, "out": o}
                    yield o, R.command(str(src), {k: str(v) for k, v in ov.items()})


def analyze() -> None:
    from multiple_testing import holm
    exports = S.perm_exports(); rng = np.random.default_rng(20261206); tests = []
    for dom in E.JUDGES:
        ds = exports[dom]
        ids = [i.rsplit(":", 1)[0] for i in ds["original"]["ids"]]; _, clusters = np.unique(ids, return_inverse=True)
        for part in E.PARTS:
            g = A.per_record([seed_file(dom, part, "full", s) for s in range(6)], ds)
            b = A.per_record([seed_file(dom, part, "bandit", s) for s in range(6)], ds)
            for metric in ("rev", "perm", "acc"):
                tests.append({"judge": dom, "domain": A.DOMAIN[dom], "part": part, "metric": metric,
                              **A.stats(b[metric] - g[metric], clusters, rng)})
    for key in dict.fromkeys((t["domain"], t["metric"]) for t in tests):
        idx = [i for i, t in enumerate(tests) if (t["domain"], t["metric"]) == key]
        for name, field in (("record_holm", "record_p"), ("seed_holm", "seed_p")):
            for i, v in zip(idx, holm([tests[i][field] for i in idx])):
                tests[i][name] = float(v)
    for metric in ("rev", "perm"):
        sub = [t for t in tests if t["metric"] == metric]
        up = sum(t["two_level_ci95"][0] > 0 for t in sub); down = sum(t["two_level_ci95"][1] < 0 for t in sub)
        print(f"== balanced replay, six seeds, gold -> unlik., {metric}: two-level interval above zero {up}, below {down}, "
              f"unresolved {len(sub) - up - down}; all six seeds positive {sum(t['same_sign_seeds'] == 6 and t['difference'] > 0 for t in sub)}")
        for t in sub:
            lo, hi = t["two_level_ci95"]
            print(f"  {t['judge']:9s} {t['part']:7s} {t['difference']:+6.2f} two-level [{lo:+6.2f},{hi:+6.2f}] seeds {t['same_sign_seeds']}/6 "
                  f"exact p {t['seed_p']:.3f} | record Holm {t['record_holm']:.4f}")
    # reruns of seeds 3-5 that already exist in results/online/extra-seeds must be identical
    same = differ = 0
    for dom in E.JUDGES:
        for part in E.PARTS:
            for loss in ("full", "bandit"):
                for s in (3, 4, 5):
                    new = seed_file(dom, part, loss, s); old = ROOT / "extra-seeds" / dom / new.name
                    if old.exists():
                        a, b = S.agg(old)["per_seed"][0], S.agg(new)["per_seed"][0]
                        ok = abs(a["flip_rate"] - b["flip_rate"]) < 1e-9 and abs(a["heldout_final"] - b["heldout_final"]) < 1e-9
                        same += ok; differ += not ok
    print(f"  reproduction of earlier seed-3-5 runs: {same} identical, {differ} differ")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"tests": tests}, indent=1))
    print(f"wrote {OUT / 'summary.json'}")


def table(out_dir: Path) -> None:
    tests = json.loads((OUT / "summary.json").read_text())["tests"]
    rows = []
    for j, jl in A_JUDGES:
        for k, (p, pl) in enumerate(A_PARTS):
            t = {m: next(x for x in tests if (x["judge"], x["part"], x["metric"]) == (j, p, m)) for m in ("rev", "perm")}
            first = (r"\multirow{3}{*}{" + jl + "}") if k == 0 else ""
            rows.append(f"{first} & {pl} & {cellfmt(t['rev'], True)} & {cellfmt(t['perm'], False)} \\\\")
        rows[-1] += r"\midrule" if j != A_JUDGES[-1][0] else ""
    (out_dir / "tab_balanced_6seed.tex").write_text(
        "% generated by scripts/balanced_seed_extension.py table from " + str(OUT / "summary.json") + "\n"
        r"\begin{tabular}{llcc}\toprule" "\n"
        r"Judge / domain & Learned part & reversal (seeds) & random orders \\\midrule" "\n"
        + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n")
    print("wrote", out_dir / "tab_balanced_6seed.tex")


A_JUDGES = (("ac", r"\onejev{} / AC"), ("decider", "decider / AC"), ("mistral", "Mistral / ML"),
            ("movielens", r"\onejev{} / ML"), ("llama", "Llama / ML"))
A_PARTS = (("bias", "slot bias"), ("readout", "readout"), ("mlp", "readout + MLP"))


def cellfmt(t: dict, seeds: bool) -> str:
    num = lambda x: (f"{x:+.1f}".replace("-", "$-$") if abs(x) >= 0.05 else "0.0")
    lo, hi = t["two_level_ci95"]; v = num(t["difference"])
    v = (r"\textbf{" + v + "}") if lo > 0 or hi < 0 else v
    return v + f" [{num(lo)}, {num(hi)}]" + (f" ({t['same_sign_seeds']}/6)" if seeds else "")


def main() -> None:
    mode = sys.argv[1]
    if mode == "jobs":
        for o, cmd in jobs():
            print(f"{o}\t{shlex.join(cmd)}")
    elif mode == "analyze":
        analyze()
    else:
        table(Path(sys.argv[2]) if len(sys.argv) > 2 else Path("the paper/mlj"))


if __name__ == "__main__":
    main()
