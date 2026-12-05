"""Job lists for the natural-replay extension of the paper (E1-E4 of docs/the paper-replay-extension-preregistration.md).

    python3 scripts/replay_extension_jobs.py stage1   # fixed rates (seeds 0-5), rate grid (seeds 0-2), right-only (seeds 0-5)
    python3 scripts/replay_extension_jobs.py stage2   # seeds 3-5 at each loss's rate selected on validation from stage 1
    python3 scripts/replay_extension_jobs.py selected # print the selected rates (needs stage 1)

Each line is "<out json><TAB><command>": a stored balanced-replay run's own arguments (scripts/rerun_from_json.py) with
one seed per job, --replay natural, --keep-predictions and --heldout-perms on the four random-order exports of the judge's
held-out split, so every run also yields the random-order flip rate (E3).

Judges and learned parts: OneJev on AndroidControl ("ac") and MovieLens ("movielens"), decider (AndroidControl), Mistral
and Llama (MovieLens); slot bias, readout and readout + MLP.  Losses: gold answers ("full"), the unlikelihood loss
("bandit"), the flat target ("flat") and marginal slot reweighting ("msr"); the source run of each is the one behind
tab:families (a) (scale_control_jobs.perm_table), MSR on the slot bias being the unlikelihood run with --ips, as in the
paper.  Right-only learning keeps only right decisions in its buffer, so replay does not change it: its balanced runs are
rerun for seeds 0-5 with the random-order evaluation and serve both conditions.

Conditions: "fixed" (RF) keeps each source run's balanced-selected rate, seeds 0-5; "tuned" (RT) runs the balanced grid
(slot bias 1e-3, 3e-3, 1e-2; readout and readout + MLP 1e-5, 3e-5, 1e-4) with seeds 0-2, selects the rate with the best
mean validation accuracy over those seeds (ties to the smaller rate, as bootstrap_listwise.selected_lr), and adds seeds
3-5 at that rate in stage 2.
"""
from __future__ import annotations

import copy
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_from_json as R  # noqa: E402
import scale_control_jobs as J  # noqa: E402

OUT = Path("results/online/replay-ext")
JUDGES = ("ac", "movielens", "decider", "mistral", "llama")
PARTS = ("bias", "readout", "mlp")
LOSSES = ("full", "bandit", "flat", "msr")
GRID = {"bias": ("1e-3", "3e-3", "1e-2"), "readout": ("1e-5", "3e-5", "1e-4"), "mlp": ("1e-5", "3e-5", "1e-4")}
SEEDS_ALL = tuple(range(6))
SEEDS_SELECT = (0, 1, 2)
SEEDS_ADD = (3, 4, 5)


def sources(dom: str) -> dict:
    """part -> loss -> (source result file, extra overrides); 'right-only' included."""
    res = J.PERM_JUDGES[dom][0]
    table = copy.deepcopy(J.perm_table(dom))
    out = {}
    for part in PARTS:
        losses = table[part]
        if "msr" not in losses:  # slot bias: MSR is the unlikelihood run with --ips, at its rate
            losses["msr"] = (losses["bandit"], {"ips": "True"})
        out[part] = {}
        for loss in (*LOSSES, "right-only"):
            stem, extra = losses[loss] if isinstance(losses[loss], tuple) else (losses[loss], {})
            out[part][loss] = (res / f"listwise-{stem}.json", extra)
    return out


def perms_for(src: Path) -> str:
    held = Path(json.loads(src.read_text())["args"]["heldout"])
    return repr([str(held.with_name(f"{held.stem}-perm{S}.pt")) for S in J.PERM_SEEDS])


def path(dom: str, cond: str, part: str, loss: str, seed: int, lr: str | None = None) -> Path:
    if cond == "right-only":
        return OUT / dom / f"listwise-RO-{part}.s{seed}.json"
    tag = "RF" if cond == "fixed" else "RT"
    return OUT / dom / f"listwise-{tag}-{part}-{loss}{f'-lr{lr}' if lr else ''}.s{seed}.json"


def job(src: Path, extra: dict, seed: int, out: Path, natural: bool = True, lr: str | None = None):
    ov = {"device": "cuda", "threads": 2, "seeds": 1, "seed-start": seed, "keep-predictions": "True",
          "heldout-perms": perms_for(src), **extra, "out": out}
    if natural:
        ov["replay"] = "natural"
    if lr is not None:
        ov["lr"] = lr
    return out, R.command(str(src), {k: str(v) for k, v in ov.items()})


def validation(f: Path) -> float:
    (_, s), = json.loads(f.read_text())["results"].items(); (_, a), = s.items()
    return a["per_seed"][0]["validation_final"]


def selected_rate(dom: str, part: str, loss: str) -> str:
    best = None
    for lr in sorted(GRID[part], key=float):  # ascending, strict improvement: ties go to the smaller rate
        files = [path(dom, "tuned", part, loss, s, lr) for s in SEEDS_SELECT]
        missing = [f for f in files if not f.exists()]
        if missing:
            raise SystemExit(f"stage 1 incomplete: {missing[0]}")
        v = sum(validation(f) for f in files) / len(files)
        if best is None or v > best[0] + 1e-12:
            best = (v, lr)
    return best[1]


def stage1():
    for dom in JUDGES:
        for part, losses in sources(dom).items():
            for loss in LOSSES:
                src, extra = losses[loss]
                for s in SEEDS_ALL:
                    yield job(src, extra, s, path(dom, "fixed", part, loss, s))
                for lr in GRID[part]:
                    for s in SEEDS_SELECT:
                        yield job(src, extra, s, path(dom, "tuned", part, loss, s, lr), lr=lr)
            src, extra = losses["right-only"]
            for s in SEEDS_ALL:
                yield job(src, extra, s, path(dom, "right-only", part, "right-only", s), natural=False)


def stage2():
    for dom in JUDGES:
        for part, losses in sources(dom).items():
            for loss in LOSSES:
                src, extra = losses[loss]; lr = selected_rate(dom, part, loss)
                for s in SEEDS_ADD:
                    yield job(src, extra, s, path(dom, "tuned", part, loss, s, lr), lr=lr)


def main() -> None:
    mode = sys.argv[1]
    if mode == "selected":
        for dom in JUDGES:
            for part in PARTS:
                print(dom, part, " ".join(f"{loss}={selected_rate(dom, part, loss)}" for loss in LOSSES))
        return
    for o, cmd in {"stage1": stage1, "stage2": stage2}[mode]():
        print(f"{o}\t{shlex.join(cmd)}")


if __name__ == "__main__":
    main()
