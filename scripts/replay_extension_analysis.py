"""Analysis of the natural-replay extension of the paper (docs/the paper-replay-extension-preregistration.md).

    python3 scripts/replay_extension_analysis.py

For each judge, learned part and condition (fixed: balanced-selected rates; tuned: rates re-selected on validation under
natural replay), the paired comparisons gold -> unlikelihood, unlikelihood -> flat, -> MSR and -> right-only, B - A in
points, for three metrics: reversed-order flip rate (rev), mean flip rate over the four random orders (perm) and held-out
accuracy (acc), each on six training seeds.

Two analyses per difference, both fixed in the preregistration:
  record level   per-record difference averaged over the six seeds; 95% percentile interval from an episode- (AC) or
                 user-clustered (MovieLens) bootstrap (2,000 resamples); two-sided cluster sign-flip p (10,000 draws);
                 Holm within each (domain, condition, comparison, metric) across judges and parts, as in the paper.
  seed level     per-seed differences; exact two-sided sign-flip p over the six seeds (64 sign patterns), and a two-level
                 bootstrap resampling seeds and clusters (5,000 resamples), 95% percentile interval.
Also: whether reruns reproduce the earlier natural-replay runs and right-only runs that exist for the same settings.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_extension_jobs as E  # noqa: E402
import scale_control_analysis as S  # noqa: E402
from multiple_testing import holm  # noqa: E402

ROOT = Path("results/online")
CMPS = (("gold -> unlik.", "full", "bandit"), ("unlik. -> flat", "bandit", "flat"),
        ("unlik. -> MSR", "bandit", "msr"), ("unlik. -> right-only", "bandit", "right-only"))
DOMAIN = {"ac": "AC", "decider": "AC", "movielens": "ML", "mistral": "ML", "llama": "ML"}
RESAMPLES, FLIPS, TWO_LEVEL = 2000, 10000, 5000


def seed_files(dom: str, cond: str, part: str, loss: str, sel: dict) -> list[Path]:
    if loss == "right-only":
        return [E.path(dom, "right-only", part, loss, s) for s in E.SEEDS_ALL]
    if cond == "fixed":
        return [E.path(dom, "fixed", part, loss, s) for s in E.SEEDS_ALL]
    return [E.path(dom, "tuned", part, loss, s, sel[(dom, part, loss)]) for s in E.SEEDS_ALL]


def per_record(files: list[Path], ds: dict) -> dict:
    """metric -> array (seeds x records)."""
    rows = {"rev": [], "perm": [], "acc": []}
    gold = np.asarray(ds["original"]["gold"])  # displayed slot of the right answer (0 = null), as in simulate_online_head.evaluate
    for f in files:
        x = S.perm_flips(f, ds)
        rows["rev"].append(x["rev"]); rows["perm"].append(x["perm"])
        p = S.agg(f)["per_seed"][0]
        right = (np.asarray(p["heldout_slots"]) == gold).astype(float)
        if abs(right.mean() - p["heldout_final"]) > 1e-9:
            raise SystemExit(f"{f}: per-record accuracy {right.mean():.5f} differs from the stored {p['heldout_final']:.5f}")
        rows["acc"].append(right)
    return {k: 100 * np.stack(v) for k, v in rows.items()}


def stats(D: np.ndarray, clusters: np.ndarray, rng: np.random.Generator) -> dict:
    """D: seeds x records of B - A (points)."""
    n_cl = clusters.max() + 1; members = np.bincount(clusters, minlength=n_cl).astype(float)
    d = D.mean(0); est = float(d.mean()); e_sum = np.bincount(clusters, weights=d, minlength=n_cl)
    boot = [e_sum[k].sum() / members[k].sum() for k in (rng.integers(0, n_cl, n_cl) for _ in range(RESAMPLES))]
    null = np.abs(rng.choice((-1.0, 1.0), size=(FLIPS, n_cl)) @ e_sum) / members.sum()
    p_rec = float((1 + (null >= abs(est) - 1e-12).sum()) / (FLIPS + 1))
    seed_d = D.mean(1); m = abs(float(seed_d.mean())); k = len(seed_d)
    p_seed = sum(abs(float(np.mean(seed_d * np.array(sg)))) >= m - 1e-12 for sg in itertools.product((1, -1), repeat=k)) / 2 ** k
    rows_of = [np.flatnonzero(clusters == c) for c in range(n_cl)]
    two = np.empty(TWO_LEVEL)
    for b in range(TWO_LEVEL):
        ss = rng.integers(0, k, k); cs = rng.integers(0, n_cl, n_cl); rows = np.concatenate([rows_of[c] for c in cs])
        two[b] = D[np.ix_(ss, rows)].mean()
    return {"difference": est, "record_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "record_p": p_rec, "seed_differences": [float(x) for x in seed_d],
            "same_sign_seeds": int(np.sum(np.sign(seed_d) == np.sign(est))), "seed_p": float(p_seed),
            "two_level_ci95": [float(np.percentile(two, 2.5)), float(np.percentile(two, 97.5))]}


def reproduction(exports: dict) -> list[str]:
    """Compare reruns with earlier runs of the same settings (held-out accuracy and reversed-order flip rate)."""
    checks = []
    nr = {"ac": ROOT / "natural-replay" / "ac", "movielens": ROOT / "natural-replay" / "movielens"}
    for dom, d in nr.items():
        for part in ("bias", "readout"):
            for loss in E.LOSSES:
                for s in range(3):
                    checks.append((d / f"listwise-NR-{part}-{loss}.s{s}.json", E.path(dom, "fixed", part, loss, s)))
    ext = ROOT / "natural-replay-extra-seeds" / "movielens"
    for old, loss in (("gold", "full"), ("unlikelihood", "bandit")):
        for s in (3, 4, 5):
            checks.append((ext / f"listwise-NR-bias-{old}.s{s}.json", E.path("movielens", "fixed", "bias", loss, s)))
    nt = ROOT / "natural-replay-tuned" / "movielens"
    for part in ("bias", "readout"):
        for loss in E.LOSSES:
            for lr in E.GRID[part]:
                for s in range(3):
                    checks.append((nt / f"listwise-NT-{part}-{loss}-lr{lr}.s{s}.json", E.path("movielens", "tuned", part, loss, s, lr)))
    for dom in E.JUDGES:
        table = S.J.perm_table(dom)
        for part in E.PARTS:
            stem = table[part]["right-only"]
            for s in range(3):
                checks.append((ROOT / "multi-perm" / dom / f"listwise-{stem}.s{s}.json", E.path(dom, "right-only", part, "right-only", s)))
    same = differ = missing = 0; lines = []
    for old, new in checks:
        if not old.exists() or not new.exists():
            missing += 1; continue
        a, b = S.agg(old)["per_seed"][0], S.agg(new)["per_seed"][0]
        ok = abs(a["flip_rate"] - b["flip_rate"]) < 1e-9 and abs(a["heldout_final"] - b["heldout_final"]) < 1e-9
        same += ok; differ += not ok
        if not ok:
            lines.append(f"    differs: {new} vs {old} (flip {100 * b['flip_rate']:.2f} vs {100 * a['flip_rate']:.2f}, "
                         f"acc {100 * b['heldout_final']:.2f} vs {100 * a['heldout_final']:.2f})")
    return [f"  reproduction of earlier runs: {same} identical, {differ} differ, {missing} without an earlier run"] + lines


def main() -> None:
    exports = S.perm_exports()
    sel = {(dom, part, loss): E.selected_rate(dom, part, loss) for dom in E.JUDGES for part in E.PARTS for loss in E.LOSSES}
    rng = np.random.default_rng(20261206)
    tests = []
    print("== natural-replay extension: selected rates (tuned condition), balanced-selected rate in brackets")
    for dom in E.JUDGES:
        src = E.sources(dom)
        for part in E.PARTS:
            cells = []
            for loss in E.LOSSES:
                f, extra = src[part][loss]
                bal = json.loads(f.read_text())["args"]["lr"]
                cells.append(f"{loss} {sel[(dom, part, loss)]} ({float(bal):g})")
            print(f"  {dom:9s} {part:7s} " + ", ".join(cells))
    for dom in E.JUDGES:
        ds = exports[dom]
        ids = [i.rsplit(":", 1)[0] for i in ds["original"]["ids"]]; _, clusters = np.unique(ids, return_inverse=True)
        for cond in ("fixed", "tuned"):
            for part in E.PARTS:
                runs = {loss: per_record(seed_files(dom, cond, part, loss, sel), ds) for loss in (*E.LOSSES, "right-only")}
                for cmp, a, b in CMPS:
                    for metric in ("rev", "perm", "acc"):
                        D = runs[b][metric] - runs[a][metric]
                        tests.append({"judge": dom, "domain": DOMAIN[dom], "condition": cond, "part": part, "comparison": cmp,
                                      "metric": metric, "levels": {loss: float(runs[loss][metric].mean()) for loss in (a, b)},
                                      **stats(D, clusters, rng)})
    for key in dict.fromkeys((t["domain"], t["condition"], t["comparison"], t["metric"]) for t in tests):
        idx = [i for i, t in enumerate(tests) if (t["domain"], t["condition"], t["comparison"], t["metric"]) == key]
        for i, v in zip(idx, holm([tests[i]["record_p"] for i in idx])):
            tests[i]["record_holm"] = float(v)
        for i, v in zip(idx, holm([tests[i]["seed_p"] for i in idx])):
            tests[i]["seed_holm"] = float(v)
    print("\n== B - A (points), six seeds. rec: [clustered 95% CI] Holm; seed: same-sign seeds/6, exact p, two-level [95% CI]")
    for cond in ("fixed", "tuned"):
        for metric in ("rev", "perm", "acc"):
            print(f"-- condition {cond}, metric {metric}")
            for t in tests:
                if (t["condition"], t["metric"]) != (cond, metric):
                    continue
                lo, hi = t["record_ci95"]; tlo, thi = t["two_level_ci95"]
                print(f"  {t['judge']:9s} {t['part']:7s} {t['comparison']:20s} {t['difference']:+6.2f} "
                      f"rec [{lo:+6.2f},{hi:+6.2f}] Holm {t['record_holm']:.4f} | seed {t['same_sign_seeds']}/6 p {t['seed_p']:.3f} "
                      f"two-level [{tlo:+6.2f},{thi:+6.2f}]")
    print("\n== primary (preregistered): gold -> unlik., reversed-order flip, tuned condition")
    for t in tests:
        if (t["comparison"], t["metric"], t["condition"]) == ("gold -> unlik.", "rev", "tuned"):
            tlo, thi = t["two_level_ci95"]
            verdict = "higher under bandit" if tlo > 0 else ("lower under bandit" if thi < 0 else "not resolved")
            print(f"  {t['judge']:9s} {t['part']:7s} {t['difference']:+6.2f} two-level [{tlo:+6.2f},{thi:+6.2f}] -> {verdict}")
    print()
    for line in reproduction(exports):
        print(line)
    out = ROOT / "replay-ext" / "summary.json"
    out.write_text(json.dumps({"selected": {"/".join(k): v for k, v in sel.items()}, "resamples": RESAMPLES, "flips": FLIPS,
                               "two_level": TWO_LEVEL, "tests": tests}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
