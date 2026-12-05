"""Analysis of the controls added after the second review of the paper (scripts/run_scale_controls.sh).

    python3 scripts/scale_control_analysis.py temperature   # T = 8 at matched update scale against T = 1 and the original T = 8
    python3 scripts/scale_control_analysis.py replay        # natural replay with re-selected rates against fixed rates
    python3 scripts/scale_control_analysis.py clamp         # clipped wrong choices during training; reruns reproduce the stored runs

temperature: merges the seeds, selects each loss's rate on validation within the scaled grid, and runs the paired bootstrap
(bootstrap_listwise.py, Holm within the file) twice: each loss at its validation-selected scaled rate, and each loss at
exactly its T = 1 selected rate divided by 8 (MSR at the unlikelihood loss's, as in the T = 1 runs).  Also the mean
optimiser step of the slot bias in the units of the original logits (T times the step on b), from --log-train-stats.
replay: merges the seeds, selects each loss's rate on validation under natural replay, copies the balanced right-only runs,
and runs the paired bootstrap; prints it next to the fixed-rate natural-replay results of results/online/natural-replay.
clamp: per run and seed, the share of the wrong chosen candidates in the update batches with q > 1 - 1e-4, by third of the
stream, and whether the instrumented rerun reproduces the stored run's held-out accuracy and flip rate.
perm-export: checks the random-order exports (same records and checkpoint as the original export; no record left in its
original order unless it has one candidate) and prints the zero-shot judge's flip rate in each order.
perm: for every comparison of tab:families (a), the paired difference of the flip rate under reversal (the paper's), of
the mean flip rate over the random orders and of the share of records whose decision changes in any order, with
episode- (user-) clustered bootstrap intervals and sign-flip tests, Holm within each question of a domain as in the
paper; and whether the reruns reproduce the stored runs.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_listwise as B  # noqa: E402
import review_jobs as RJ  # noqa: E402
import scale_control_jobs as J  # noqa: E402

ROOT = Path("results/online")
DIV8 = {"1e-3": "1.25e-4", "3e-3": "3.75e-4", "1e-2": "1.25e-3"}


def agg(path: Path):
    (_, s), = json.loads(path.read_text())["results"].items(); (_, a), = s.items()
    return a


def merge(out: Path, parts: list[Path]) -> None:
    if not out.exists():
        subprocess.run(["python3", "scripts/merge_seed_runs.py", str(out), *map(str, parts)], check=True, capture_output=True)


def selected(res: Path, prefix: str) -> str:
    """bootstrap_listwise.selected_lr (best mean validation accuracy over seeds, ties to the smaller rate) over the merged
    files only: the per-seed files (<name>-lr<x>.s<k>.json) sit in the same directory and match its pattern."""
    best = None
    files = [f for f in res.glob(f"listwise-{prefix}-lr*.json") if ".s" not in f.stem.rsplit("-lr", 1)[1]]
    for f in sorted(files, key=lambda q: float(q.stem.rsplit("-lr", 1)[1])):
        ps = agg(f)["per_seed"]; val = sum(s["validation_final"] for s in ps) / len(ps)
        if best is None or val > best[0] + 1e-12:
            best = (val, f.stem.rsplit("-lr", 1)[1])
    return best[1] if best else None


def summary(path: Path) -> str:
    a = agg(path); ps = a["per_seed"]
    acc = sum(p["heldout_final"] for p in ps) / len(ps); flips = [100 * p["flip_rate"] for p in ps]
    gap = sum(p["position_tv_curve"][-1][1] for p in ps) / len(ps)
    return f"acc {100 * acc:5.1f} flip {sum(flips) / len(flips):5.1f} gap {gap:.3f}"


def step_norm(path: Path, T: float) -> str:
    ps = [p for p in agg(path)["per_seed"] if p.get("train_stats")]
    if not ps:
        return "--"
    s = sum(p["train_stats"]["step_norm_mean"] for p in ps) / len(ps)
    return f"step {T * s:.2e}"


def bootstrap(pairs: Path, res: Path, inputs: str, out: Path) -> list:
    subprocess.run(["python3", "scripts/bootstrap_listwise.py", "--pairs", str(pairs), "--results", str(res), "--inputs", inputs,
                    "--out", str(out)], check=True, capture_output=True, text=True)
    return json.loads(out.read_text())["tests"]


def show(tests: list) -> None:
    for t in tests:
        if t["metric"] in ("flip", "accuracy"):
            lo, hi = t["episode_ci95"]
            print(f"  {t['comparison']:44s} {t['metric']:8s} {t['difference']:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] Holm {t['holm']:.4f}")


def temperature() -> None:
    res = ROOT / "ac-temperature-T8-scaled"
    for loss in J.TEMP_LOSSES:
        for lr in J.T8_GRID:
            merge(res / f"listwise-T8s-bias-{loss}-lr{lr}.json", [res / f"listwise-T8s-bias-{loss}-lr{lr}.s{s}.json" for s in range(3)])
    sel = {loss: selected(res, f"T8s-bias-{loss}") for loss in J.TEMP_LOSSES}
    t1 = {"full": selected(ROOT, "L-bias-full"), "bandit": selected(ROOT, "L-bias-bandit"), "right-only": selected(ROOT, "P-bias"),
          "uniform-mass": selected(ROOT, "L-bias-uniform-mass")}
    t1["ips"] = t1["bandit"]
    matched = {loss: DIV8[lr] for loss, lr in t1.items()}
    print("rates: T = 1 selected " + ", ".join(f"{k} {v}" for k, v in t1.items()))
    print("       T = 8 scaled grid, validation-selected " + ", ".join(f"{k} {v}" for k, v in sel.items()))
    print("       T = 8 matched (T = 1 rate / 8) " + ", ".join(f"{k} {v}" for k, v in matched.items()))
    print("== held-out results, T = 8 scaled grid (step: mean optimiser step of the slot bias in original-logit units)")
    for loss in J.TEMP_LOSSES:
        for lr in J.T8_GRID:
            f = res / f"listwise-T8s-bias-{loss}-lr{lr}.json"
            mark = ("S" if lr == sel[loss] else " ") + ("M" if lr == matched[loss] else " ")
            print(f"  {loss:13s} lr {lr:8s} {mark} {summary(f)}  {step_norm(f, 8.0)}")
    ref = {"T = 1": (ROOT / "train-stats" / "ac", 1.0, "listwise-L-bias-bandit-lr1e-3"),
           "T = 8 original": (ROOT / "train-stats" / "ac-T8", 8.0, None)}
    for label, (d, T, stem) in ref.items():
        files = sorted(d.glob(f"{stem or 'listwise-T8-bias-bandit'}*.s*.json")) if d.exists() else []
        if files:
            st = [agg(f)["per_seed"][0]["train_stats"]["step_norm_mean"] for f in files]
            print(f"  unlikelihood, {label} (reruns with --log-train-stats): step {T * sum(st) / len(st):.2e} in original-logit units")
    for name, rates in (("selected", sel), ("matched", matched)):
        pairs = res / f"pairs-{name}.txt"; r = lambda loss: f"T8s-bias-{loss}-lr{rates[loss]}"
        pairs.write_text(f"1 T8 scaled|slot bias: full -> unlikelihood|{r('full')}|{r('bandit')}\n"
                         f"2 T8 scaled|slot bias: unlikelihood -> right-only|{r('bandit')}|{r('right-only')}\n"
                         f"2 T8 scaled|slot bias: unlikelihood -> MSR|{r('bandit')}|{r('ips')}\n"
                         f"3 T8 scaled|slot bias: unlikelihood -> uniform-mass|{r('bandit')}|{r('uniform-mass')}\n")
        print(f"== paired bootstrap, T = 8 at matched scale, rates {name}")
        show(bootstrap(pairs, res, J.AC, res / f"listwise-bootstrap-{name}.json"))
    # The cleanest design: every loss at the same rate, T = 8 at x / 8 against T = 1 at x (the T = 1 runs of
    # run_temperature_ac.sh, listwise-T1-bias-*), so that the step of the slot bias in original-logit units is the same
    # across losses and across temperatures.  Holm within each (T, x).
    print("== same rate for every loss, T = 1 at x against T = 8 at x / 8 (matched step in original-logit units)")
    for x, x8 in DIV8.items():
        for label, d, r in (("T = 1", ROOT / "ac-temperature-T1", lambda loss: f"T1-bias-{loss}-lr{x}"), ("T = 8", res, lambda loss: f"T8s-bias-{loss}-lr{x8}")):
            if not (d / f"listwise-{r('bandit')}.json").exists():
                print(f"  {label} x {x}: missing"); continue
            pairs = d / f"pairs-fixed-{label.replace(' ', '').replace('=', '')}-{x}.txt"
            pairs.write_text(f"1 fixed|full -> unlikelihood|{r('full')}|{r('bandit')}\n2 fixed|unlikelihood -> right-only|{r('bandit')}|{r('right-only')}\n"
                             f"2 fixed|unlikelihood -> MSR|{r('bandit')}|{r('ips')}\n3 fixed|unlikelihood -> uniform-mass|{r('bandit')}|{r('uniform-mass')}\n")
            tests = bootstrap(pairs, d, J.AC, d / f"listwise-bootstrap-fixed-{label.replace(' ', '').replace('=', '')}-{x}.json")
            print(f"  {label}, rate {x if label == 'T = 1' else x8} (original-unit step ~{x}):")
            show([t for t in tests if t["metric"] == "flip"])
    orig = ROOT / "ac-temperature-T8" / "listwise-bootstrap.json"
    if orig.exists():
        print("== for reference: T = 8 at the original rates (Table tab:conf)")
        show(json.loads(orig.read_text())["tests"])


def replay() -> None:
    res = ROOT / "natural-replay-tuned" / "movielens"; bal = ROOT / "movielens"
    print("== MovieLens, natural replay, learning rate re-selected on validation")
    for (part, loss) in J.ML_SRC:
        for lr in J.ML_GRID[part]:
            merge(res / f"listwise-NT-{part}-{loss}-lr{lr}.json", [res / f"listwise-NT-{part}-{loss}-lr{lr}.s{s}.json" for s in range(3)])
        lr = selected(res, f"NT-{part}-{loss}")
        src_stem, _ = J.ML_SRC[(part, loss)]
        b_lr = selected(bal, src_stem[4:])
        shutil.copy(res / f"listwise-NT-{part}-{loss}-lr{lr}.json", res / f"listwise-NT-{part}-{loss}.json")
        grid = "  ".join(f"{x}: {summary(res / f'listwise-NT-{part}-{loss}-lr{x}.json')}" for x in J.ML_GRID[part])
        print(f"  {part:7s} {loss:7s} selected {lr} (balanced selected {b_lr}) | {grid}")
    for p in ("bias", "readout"):
        shutil.copy(RJ.sel(bal, f"sel:P-{p}"), res / f"listwise-NT-{p}-right-only.json")
    pairs = res / "pairs.txt"
    pairs.write_text("".join(f"{k} natural replay tuned|{P}: {a} -> {b}|NT-{p}-{a}|NT-{p}-{b}\n"
                             for p, P in (("bias", "slot bias"), ("readout", "readout"))
                             for k, a, b in ((1, "full", "bandit"), (2, "bandit", "right-only"), (3, "bandit", "flat"), (2, "bandit", "msr"))))
    print("== paired bootstrap, natural replay, re-selected rates")
    show(bootstrap(pairs, res, "results/head_inputs/movielens", res / "listwise-bootstrap.json"))
    fixed = ROOT / "natural-replay" / "movielens" / "listwise-bootstrap.json"
    if fixed.exists():
        print("== for reference: natural replay at the balanced runs' rates (Table tab:replay)")
        show(json.loads(fixed.read_text())["tests"])


def clamp() -> None:
    print("== clipped wrong choices (q > 1 - 1e-4) in the update batches, and reproduction of the stored runs")
    for dom, res, stem in J.CLAMP:
        src = RJ.sel(res, stem); stored = agg(src)["per_seed"]
        for s in range(3):
            f = ROOT / "train-stats" / dom / src.name.replace(".json", f".s{s}.json")
            if not f.exists():
                print(f"  {dom:10s} {src.stem:34s} seed {s}: missing"); continue
            p = agg(f)["per_seed"][0]; ts = p["train_stats"]
            same = abs(p["flip_rate"] - stored[s]["flip_rate"]) < 1e-9 and abs(p["heldout_final"] - stored[s]["heldout_final"]) < 1e-9
            ph = " ".join(f"{100 * x['clamped'] / max(x['wrong_rows'], 1):.3f}%" for x in ts["phases"])
            print(f"  {dom:10s} {src.stem:34s} seed {s}: clamped {int(ts['clamped'])}/{int(ts['wrong_rows'])} = "
                  f"{100 * ts['clamped_share']:.3f}% (thirds: {ph}); reproduces stored run: {'yes' if same else 'NO'} "
                  f"(flip {100 * p['flip_rate']:.2f} vs {100 * stored[s]['flip_rate']:.2f})")


def zero_shot(d: dict) -> list:
    """The zero-shot judge's decision per record (argmax of the exported slot logits over the record's candidates and,
    if allowed, null) as an original candidate index, -1 = null."""
    import torch
    L = torch.nan_to_num(d["slot_logits"].float(), nan=-1e9); k = d["mask"].sum(1); out = []
    for r in range(len(k)):
        n = int(k[r]) + int(d["allow_null"][r]); j = int(L[r, :n].argmax())
        out.append(-1 if j == int(k[r]) else d["order"][r][j])
    return out


def perm_exports() -> dict:
    """Per judge: the original, reversed and random-order exports of test_idd (same records; same judge, checked by its
    output-head slot rows, since a checkpoint can be named by a Hub id in one export and a local copy in another)."""
    import torch
    out = {}
    for dom, (_, inputs, *_r) in J.PERM_JUDGES.items():
        base = Path(inputs) / "listwise-ac-test_idd.pt"
        names = [("original", base), ("reverse", base.with_name("listwise-ac-test_idd-reverse.pt"))] + \
                [(f"perm{S}", base.with_name(f"listwise-ac-test_idd-perm{S}.pt")) for S in J.PERM_SEEDS]
        ds = {n: torch.load(p, weights_only=False) for n, p in names if p.exists()}
        if len(ds) < len(names):
            print(f"  {dom}: missing {[n for n, _ in names if n not in ds]}"); continue
        for n, d in ds.items():
            if list(d["ids"]) != list(ds["original"]["ids"]) or not torch.equal(d["slot_w"], ds["original"]["slot_w"]):
                raise SystemExit(f"{dom} {n}: records or the judge's slot rows differ from the original export")
        out[dom] = {n: {"order": d["order"], "zero_shot": zero_shot(d), "gold": d["gold"].tolist(), "ids": list(d["ids"])} for n, d in ds.items()}
    return out


def perm_export() -> None:
    print("== random-order exports of test_idd: zero-shot judge (argmax of the slot logits), against the original order")
    for dom, ds in perm_exports().items():
        o = ds["original"]; n = len(o["ids"]); zs = o["zero_shot"]
        line = f"  {dom:10s} {n} records, same judge | flip vs original: reverse {100 * sum(a != b for a, b in zip(zs, ds['reverse']['zero_shot'])) / n:5.1f}"
        for S in J.PERM_SEEDS:
            p = ds[f"perm{S}"]; ident = sum(x == sorted(x) for x in p["order"])
            line += f" | perm{S} {100 * sum(a != b for a, b in zip(zs, p['zero_shot'])) / n:5.1f} ({ident} unpermuted)"
        print(line)


def perm_flips(f: Path, ds: dict) -> dict:
    """Per record, from one seed's rerun: decision changed under reversal; share of the random orders in which it
    changes; changed in any order (reversal included)."""
    import numpy as np
    p = agg(f)["per_seed"][0]
    to_orig = lambda slots, order: [-1 if s == 0 else order[r][s - 1] for r, s in enumerate(slots)]
    a = np.array(to_orig(p["heldout_slots"], ds["original"]["order"]))
    rev = np.array(to_orig(p["heldout_rev_slots"], ds["reverse"]["order"]))
    perms = np.array([to_orig(sl, ds[f"perm{S}"]["order"]) for S, sl in zip(J.PERM_SEEDS, p["heldout_perm_slots"])])
    return {"rev": (rev != a).astype(float), "perm": (perms != a).mean(0), "any": ((perms != a).any(0) | (rev != a)).astype(float),
            "flip_rate": p["flip_rate"], "perm_flip": p["perm_flip"], "heldout_final": p["heldout_final"]}


def perm() -> None:
    import numpy as np
    from multiple_testing import holm
    exports = perm_exports(); rows = []; resamples, flips = 2000, 10000
    print("== reruns of tab:families (a) with 4 random orders; reproduction of the stored runs (reversed-order flip, accuracy)")
    for dom, (res, *_r) in J.PERM_JUDGES.items():
        if dom not in exports:
            continue
        ds = exports[dom]; table = J.perm_table(dom); runs = {}
        ep = np.array([i.rsplit(":", 1)[0] for i in ds["original"]["ids"]]); _, ep = np.unique(ep, return_inverse=True)
        n_ep = ep.max() + 1; members = np.bincount(ep, minlength=n_ep).astype(float)
        bad = 0
        for stem in dict.fromkeys(s for losses in table.values() for s in losses.values()):
            stored = agg(res / f"listwise-{stem}.json")["per_seed"]; seeds = []
            for s in range(3):
                x = perm_flips(ROOT / "multi-perm" / dom / f"listwise-{stem}.s{s}.json", ds); seeds.append(x)
                bad += abs(x["flip_rate"] - stored[s]["flip_rate"]) > 1e-9 or abs(x["heldout_final"] - stored[s]["heldout_final"]) > 1e-9
            runs[stem] = {m: np.mean([x[m] for x in seeds], 0) for m in ("rev", "perm", "any")}
        print(f"  {dom}: {len(runs)} runs x 3 seeds, {bad} seeds differ from the stored run")
        for part, losses in table.items():
            line = f"    {part:8s}" + "".join(f" {loss} rev {100 * runs[st]['rev'].mean():.1f} perm {100 * runs[st]['perm'].mean():.1f} any {100 * runs[st]['any'].mean():.1f} |"
                                          for loss, st in losses.items())
            print(line)
        rng = np.random.default_rng(0)
        for cmp, (la, lb) in zip(J.CMPS, (("full", "bandit"), ("bandit", "flat"), ("bandit", "msr"), ("bandit", "right-only"))):
            for part, losses in table.items():
                if la not in losses or lb not in losses:
                    continue
                for metric in ("rev", "perm", "any"):
                    d = 100 * (runs[losses[lb]][metric] - runs[losses[la]][metric]); est = d.mean()
                    e_sum = np.bincount(ep, weights=d, minlength=n_ep)
                    epi = [e_sum[pk].sum() / members[pk].sum() for pk in (rng.integers(0, n_ep, n_ep) for _ in range(resamples))]
                    null = np.abs(rng.choice((-1.0, 1.0), size=(flips, n_ep)) @ e_sum) / members.sum()
                    rows.append({"domain": dom, "part": part, "comparison": cmp, "metric": metric, "difference": float(est),
                                 "episode_ci95": [float(np.percentile(epi, 2.5)), float(np.percentile(epi, 97.5))],
                                 "p": float((1 + (null >= abs(est) - 1e-12).sum()) / (flips + 1))})
    for key in dict.fromkeys((r["domain"], r["comparison"], r["metric"]) for r in rows):  # Holm within a question of a domain
        idx = [i for i, r in enumerate(rows) if (r["domain"], r["comparison"], r["metric"]) == key]
        for i, v in zip(idx, holm([rows[i]["p"] for i in idx])):
            rows[i]["holm"] = float(v)
    print("\n== paired flip-rate differences B - A (points), mean of 3 seeds; reversal / mean over 4 random orders / any order;"
          " [episode-clustered 95% CI of the random-order difference]; * Holm p < 0.05 within each question of a domain")
    for dom in dict.fromkeys(r["domain"] for r in rows):
        print(f"  {dom}")
        for part in PART_ORDER:
            cells = []
            for cmp in J.CMPS:
                m = {r["metric"]: r for r in rows if (r["domain"], r["part"], r["comparison"]) == (dom, part, cmp)}
                if not m:
                    cells.append(f"{cmp}: --"); continue
                star = lambda r: "*" if r["holm"] < 0.05 else " "
                lo, hi = m["perm"]["episode_ci95"]
                cells.append(f"{cmp}: {m['rev']['difference']:+5.1f}{star(m['rev'])} / {m['perm']['difference']:+5.1f}{star(m['perm'])} "
                             f"[{lo:+5.1f},{hi:+5.1f}] / {m['any']['difference']:+5.1f}{star(m['any'])}")
            print(f"    {part:8s} " + " | ".join(cells))
    agree = [(r, next(q for q in rows if (q["domain"], q["part"], q["comparison"], q["metric"]) == (r["domain"], r["part"], r["comparison"], "perm")))
             for r in rows if r["metric"] == "rev"]
    same = sum(np.sign(a["difference"]) == np.sign(b["difference"]) for a, b in agree)
    sig = sum((a["holm"] < 0.05) == (b["holm"] < 0.05) for a, b in agree)
    print(f"\n  reversal vs random orders: same sign in {same}/{len(agree)} comparisons, same Holm significance in {sig}/{len(agree)}")
    out = ROOT / "multi-perm" / "summary.json"; out.write_text(json.dumps({"resamples": resamples, "flips": flips, "tests": rows}, indent=1))
    print(f"wrote {out}")


PART_ORDER = ("bias", "readout", "mlp")


if __name__ == "__main__":
    {"temperature": temperature, "replay": replay, "clamp": clamp, "perm-export": perm_export, "perm": perm}[sys.argv[1]]()
