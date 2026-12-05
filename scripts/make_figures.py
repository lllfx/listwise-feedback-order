"""Figures for the paper , in the house style of scripts/figure_style.py.

    python3 scripts/make_figures.py --out the paper \\
        --full results/online/coldstart30k-pre-full.json --bandit results/online/coldstart30k-pre-bandit.json \\
        --lora 9600:76.1 19200:77.1 38400:79.1 46030:79.6 --ceiling 64.5

fig_coldstart.pdf : held-out accuracy on AndroidControl test_idd against decisions with feedback -- zero-shot
                    (reference), online head and head+proj (full and bandit feedback), the batch-trained
                    ceiling (dashed) and the GPU LoRA fine-tune at its sample counts (markers).
fig_headroom.pdf  : the same procedure on the saturated Mind2Web judge vs. the cold-start judge: gain over
                    static per split (bars), with the oracle-calibration bound.
fig_curves.pdf    : direction A (`--only curves`, no other input needed): flip rate under reversal and position gap
                    along the 30k stream for the listwise slot readout and readout + MLP -- full feedback, bandit with
                    the proportional loss, with marginal slot reweighting (MSR), and with the flat complementary-label target; each row at its
                    validation-selected learning rate (results/online/listwise-{A,N}-*.json); zero-shot at 0 decisions.
                    Colours: the first three slots of the dataviz reference palette (validated all-pairs) for the
                    bandit variants, neutral grey for the full-feedback reference; line style and marker repeat them.
fig_trade.pdf     : `--only trade`: the remedies trade places with the judge's response around the even-choice point.  For
                    the slot readout of every listwise judge and domain (OneJev on AndroidControl and MovieLens, Llama
                    and Mistral on MovieLens, decider on AndroidControl), the held-out flip-rate difference against the
                    unlikelihood loss of the flat target, of marginal slot reweighting and of right-only learning,
                    each run at its validation-selected learning rate, against (x) the growth rate of a small slot bias
                    around the judge's even-choice point b* under right-only learning, relative to the gold-answer
                    restoring force (stability_analysis.py: results/online/stability-spectrum/<pair>.json, the mean
                    eigenvalue at b*, eps 0.1).  Paired intervals are in the tables; the points are differences of
                    means over seeds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import P, apply_publication_style, finalize  # noqa: E402


def curve(report: dict, policy: str):
    split = next(iter(report["results"].values()))
    pts = split[policy]["heldout_curve"]
    return [t for t, _ in pts], [100 * a for _, a in pts]


def coldstart(args, out: Path) -> None:
    full = json.loads(Path(args.full).read_text()); bandit = json.loads(Path(args.bandit).read_text()) if args.bandit else None
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    x0, y0 = curve(full, "static")
    ax.plot([0] + x0, [y0[0]] + y0, color=P["neutral"], linewidth=3, label="zero-shot (no learning)")
    styles = {"head": (P["blue_secondary"], "head (57M, CPU)"), "proj": (P["blue_main"], "head + projections (61M, CPU)")}
    for policy, (color, label) in styles.items():
        if policy in next(iter(full["results"].values())):
            x, y = curve(full, policy); ax.plot([0] + x, [y0[0]] + y, color=color, linewidth=3, marker="o", markersize=6, label=f"{label}, full feedback")
            if bandit is not None and policy in next(iter(bandit["results"].values())):
                xb, yb = curve(bandit, policy); ax.plot([0] + xb, [y0[0]] + yb, color=color, linewidth=3, linestyle="--", marker="s", markersize=6, label=f"{label}, bandit feedback")
    if args.ceiling:
        ax.axhline(args.ceiling, color=P["gray_dark"], linewidth=2, linestyle=":", label="batch-trained head+proj (frozen-feature ceiling)")
    if args.lora:
        lx = [int(s.split(":")[0]) for s in args.lora]; ly = [float(s.split(":")[1]) for s in args.lora]
        ax.plot(lx, ly, color=P["red_strong"], linewidth=0, marker="D", markersize=10, markeredgecolor="black", label="LoRA fine-tune (backbone, GPU)")
    ax.set_xlabel("decisions with feedback (training samples for LoRA)")
    ax.set_ylabel("held-out accuracy, AndroidControl IDD (%)")
    ax.set_xlim(0, max(x0[-1], max((int(s.split(":")[0]) for s in args.lora), default=0)) * 1.03)
    ax.set_ylim(25, 85)
    ax.legend(fontsize=11, loc="lower right")
    finalize(fig, out / "fig_coldstart.pdf")


def headroom(args, out: Path) -> None:
    """Gain over static, saturated judge (Mind2Web) vs. cold-start judge (AndroidControl)."""
    groups = [("Mind2Web\nwebsite", 0.7, 2.0, 0.1), ("Mind2Web\ntask", -0.5, 1.1, 0.0), ("Mind2Web\ndomain", 0.7, 1.9, 0.6),
              ("AndroidControl\n(cold start)", None, None, 34.2)]
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    width = 0.26
    for i, (name, calib, oracle, head) in enumerate(groups):
        if calib is not None:
            ax.bar(i - width, calib, width, color=P["green_2"], edgecolor="black", label="online calibration" if i == 0 else None)
            ax.bar(i, oracle, width, color=P["neutral"], edgecolor="black", label="oracle calibration (bound)" if i == 0 else None)
        ax.bar(i + width if calib is not None else i, head, width, color=P["blue_main"], edgecolor="black", label="online head (full feedback)" if i == 0 else None)
        ax.annotate(f"+{head:.1f}" if head >= 0 else f"{head:.1f}", (i + (width if calib is not None else 0), head), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=12)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=13)
    ax.set_ylabel("gain over the static judge (points)")
    ax.set_yscale("symlog", linthresh=2); ax.set_ylim(-1.5, 60)
    ax.legend(fontsize=11, loc="upper left")
    finalize(fig, out / "fig_headroom.pdf")


CURVE_SERIES = [  # label, sweep prefix, rerun name (bootstrap_listwise.py, per-seed curves), colour, line style, marker
    ("full feedback (reference)", "A-{part}-full", "{part}-full", "#4D4D4D", (0, (6, 3)), "o"),
    ("bandit, $-\\log(1-q_{\\hat y})$", "A-{part}-bandit", "{part}-bandit", "#eb6834", "-", "s"),
    ("bandit + MSR", "A-{part}-bandit-ips", "{part}-ips", "#1baf7a", (0, (2, 2)), "^"),
    ("bandit, flat target (fix)", "N-{part}-bandit-flat", "{part}-flat", "#2a78d6", "-", "D"),
]


def selected_run(results: Path, prefix: str):
    """The run of `prefix` whose learning rate has the best mean validation accuracy over seeds (ties: the smaller rate)."""
    best = None
    for f in sorted(results.glob(f"listwise-{prefix}-lr*.json"), key=lambda q: float(q.stem.rsplit("-lr", 1)[1])):
        (_, split), = json.loads(f.read_text())["results"].items(); (_, agg), = split.items()
        val = sum(s["validation_final"] for s in agg["per_seed"]) / len(agg["per_seed"])
        if best is None or val > best[0]:
            best = (val, f.stem.rsplit("-lr", 1)[1], agg)
    if best is None:
        raise SystemExit(f"no results for {prefix} in {results}")
    return best[1], best[2]


def zero_shot_position(heldout: Path):
    """Flip rate and position gap of the zero-shot listwise judge from its exports (slot argmax)."""
    import torch
    from simulate_online_head import position_profile
    def slots(d):
        out = []
        for r in range(len(d["ids"])):
            k = int(d["mask"][r].sum()); n = k + int(d["allow_null"][r])
            p = int(torch.nan_to_num(d["slot_logits"][r, :n], nan=-1e9).argmax())
            out.append(0 if p == k else p + 1)
        return out
    fwd = torch.load(heldout, weights_only=False); rev = torch.load(heldout.with_name(heldout.stem + "-reverse.pt"), weights_only=False)
    a, b = slots(fwd), slots(rev)
    orig = lambda d, s: [-1 if p == 0 else d["order"][r][p - 1] for r, p in enumerate(s)]
    flip = sum(x != y for x, y in zip(orig(fwd, a), orig(rev, b))) / len(a)
    return flip, position_profile(a, fwd["gold"].tolist(), fwd["mask"].sum(1).tolist())["tv"]


def curves(args, out: Path) -> None:
    flip0, tv0 = zero_shot_position(args.heldout)
    parts = [("readout", "slot readout"), ("mlp", "readout + MLP (21M)")]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.8), sharex=True, sharey="row")
    for col, (part, title) in enumerate(parts):
        axes[0, col].set_title(title, fontsize=10)
        for label, prefix, rerun, color, style, marker in CURVE_SERIES:
            lr, agg = selected_run(args.results, prefix.format(part=part))
            b = args.results / f"listwise-B-{rerun.format(part=part)}.json"
            if b.exists():  # the rerun of the selected rate with per-seed curves (same numbers, checked by bootstrap_listwise.py)
                (_, split), = json.loads(b.read_text())["results"].items(); (_, agg), = split.items()
            for row, key, scale, zero in ((0, "flip_curve", 100, flip0), (1, "position_tv_curve", 1, tv0)):
                ax = axes[row, col]
                xs = [0] + [t for t, _ in agg[key]]; ys = [scale * zero] + [scale * v for _, v in agg[key]]
                seeds = [s[key] for s in agg["per_seed"] if key in s]
                if seeds:  # min-max over seeds, when the run kept per-seed curves
                    lo = [scale * zero] + [scale * min(s[i][1] for s in seeds) for i in range(len(seeds[0]))]
                    hi = [scale * zero] + [scale * max(s[i][1] for s in seeds) for i in range(len(seeds[0]))]
                    ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
                ax.plot(xs, ys, color=color, linestyle=style, linewidth=1.6, marker=marker, markersize=4.5,
                        markeredgecolor="white", markeredgewidth=0.6, label=f"{label}" if row == 0 and col == 0 else None)
            print(f"  {part:8s} {prefix.format(part=part):28s} lr {lr}")
        for row, zero, scale in ((0, flip0, 100), (1, tv0, 1)):
            axes[row, col].axhline(scale * zero, color="#9a9a9a", linewidth=1.2, linestyle=":", zorder=0)
        axes[1, col].set_xlabel("decisions with feedback", fontsize=9)
        axes[1, col].set_xticks([0, 10000, 20000, 30000]); axes[1, col].set_xticklabels(["0", "10k", "20k", "30k"])
    axes[0, 0].set_ylabel("flip rate under reversal (%)", fontsize=9)
    axes[1, 0].set_ylabel("position gap (TV)", fontsize=9)
    for ax in axes.flat:
        ax.tick_params(labelsize=9)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#9a9a9a", linewidth=1.2, linestyle=":")); labels.append("zero-shot")
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.1)
    fig.tight_layout(pad=0.8, rect=(0, 0, 1, 0.88))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_curves.pdf", dpi=300); fig.savefig(out / "fig_curves.png", dpi=150)
    plt.close(fig)

# judge/domain: label, marker, results dir, inputs dir, runs (unlikelihood, flat, IPS, right-only) by file stem or
# validation-selected sweep prefix ("sel:<prefix>")
SPECTRUM = {"OneJev / AndroidControl": "onejev-ac", "OneJev / MovieLens": "onejev-ml", "Llama / MovieLens": "llama-ml",
            "Mistral / MovieLens": "mistral-ml", "decider / AndroidControl": "decider-ac"}
TRADE = [
    ("OneJev / AndroidControl", "o", "results/online", "results/head_inputs",
     ("B-readout-bandit", "B-readout-flat", "B-readout-ips", "sel:P-readout")),
    ("OneJev / MovieLens", "s", "results/online/movielens", "results/head_inputs/movielens",
     ("sel:D-readout-bandit", "sel:D-readout-flat", "sel:D-readout-ips", "sel:P-readout")),
    ("Llama / MovieLens", "^", "results/online/movielens-llama", "results/head_inputs/movielens-llama",
     ("sel:D-readout-bandit", "sel:D-readout-flat", "sel:D-readout-ips", "sel:P-readout")),
    ("Mistral / MovieLens", "D", "results/online/movielens-mistral", "results/head_inputs/movielens-mistral",
     ("sel:D-readout-bandit", "sel:D-readout-flat", "sel:D-readout-ips", "sel:P-readout")),
    ("decider / AndroidControl", "P", "results/online/ac-decider", "results/head_inputs/ac-decider",
     ("sel:D-readout-bandit", "sel:D-readout-flat", "sel:D-readout-ips", "sel:P-readout")),
]


def trade(args, out: Path) -> None:
    import torch
    import bootstrap_listwise as B
    import meanfield_bias as MF

    def flip(results: Path, run: str):
        if run.startswith("sel:"):
            B.RESULTS = results; lr = B.selected_lr(run[4:])
            if lr is None:
                return None
            run = f"{run[4:]}-lr{lr}"
        f = results / f"listwise-{run}.json"
        if not f.exists():
            return None
        (_, split), = json.loads(f.read_text())["results"].items(); (_, agg), = split.items()
        return 100 * agg["flip_rate"]

    panels = [("uniform target\n(flat)", "#2a78d6"), ("marginal slot\nreweighting", "#1baf7a"),
              ("right-only\n(no negative term)", "#9A4D8E")]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.0), sharey=False)
    for label, marker, res, inp, runs in TRADE:
        res, inp = Path(res), Path(inp)
        if not (inp / "listwise-ac-test_idd-reverse.pt").exists():
            continue
        flips = [flip(res, r) for r in runs]
        if flips[0] is None:
            print(f"  {label}: no unlikelihood run yet, skipped"); continue
        (_, srow), = json.loads((Path("results/online/stability-spectrum") / f"{SPECTRUM[label]}.json").read_text())["pairs"].items()
        pt = srow["points"]["b*"]; gap0 = pt["right-only"]["eps=0.1"]["mean_real"] / abs(pt["gold"]["eps=0.1"]["mean_real"])
        for ax, (title, color), f in zip(axes, panels, flips[1:]):
            if f is None:
                continue
            pts = ax.scatter([gap0], [f - flips[0]], s=65, marker=marker, color=color, edgecolor="white", linewidth=1.2, zorder=3)
            pts._trade_label = label
        print(f"  {label}: right-only growth at b* {gap0:+.2f}, flip differences vs unlikelihood "
              + " ".join("--" if f is None else f"{f - flips[0]:+.1f}" for f in flips[1:]))
    shown = []
    for label, marker, res, inp, runs in TRADE:  # one legend entry per judge drawn, in neutral grey (shape = judge)
        if any(c.get_paths() and getattr(c, "_trade_label", None) == label for ax in axes for c in ax.collections):
            shown.append((label, marker))
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, linestyle="", markersize=10, color="#4D4D4D", markeredgecolor="white") for _, m in shown]
    fig.legend(handles, [l.replace("AndroidControl", "AC").replace("MovieLens", "ML") for l, _ in shown], loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    for ax, (title, _) in zip(axes, panels):
        lo, hi = ax.get_ylim(); pad = 0.12 * (hi - lo); ax.set_ylim(lo - pad, hi + pad)
        ax.axhline(0, color="#9a9a9a", linewidth=1.2, linestyle=":", zorder=0)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=8)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
        ax.axvline(0, color="#9a9a9a", linewidth=1.2, linestyle=":", zorder=0)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("flip rate minus unlikelihood (points)", fontsize=9)
    fig.supxlabel("right-only growth at $b^*$ (relative to gold)", fontsize=9, y=0.02)
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.22, top=0.70, wspace=0.45)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_trade.pdf", dpi=300); fig.savefig(out / "fig_trade.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("the paper"))
    parser.add_argument("--full", default=None, help="simulate_online_head.py --out json, full feedback (coldstart)")
    parser.add_argument("--bandit", default=None, help="the same with bandit feedback")
    parser.add_argument("--lora", nargs="*", default=[], help="samples:accuracy markers for the LoRA fine-tune")
    parser.add_argument("--ceiling", type=float, default=None, help="batch-trained head+proj held-out accuracy")
    parser.add_argument("--only", nargs="*", default=["coldstart", "headroom"], help="coldstart, headroom, curves, trade")
    parser.add_argument("--results", type=Path, default=Path("results/online"), help="curves: the listwise-{A,N}-*.json runs")
    parser.add_argument("--heldout", type=Path, default=Path("results/head_inputs/listwise-ac-test_idd.pt"),
                        help="curves: the zero-shot listwise export (and its -reverse twin) for the 0-decision point")
    args = parser.parse_args()
    apply_publication_style()
    args.out.mkdir(parents=True, exist_ok=True)
    if "coldstart" in args.only:
        coldstart(args, args.out)
    if "headroom" in args.only:
        headroom(args, args.out)
    if "curves" in args.only:
        curves(args, args.out)
    if "trade" in args.only:
        trade(args, args.out)
    print("wrote", " ".join(f"fig_{n}.pdf" for n in args.only), "->", args.out)


if __name__ == "__main__":
    main()
