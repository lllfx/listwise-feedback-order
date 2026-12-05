"""Two checks asked for by the second pre-submission review of the paper, read from the cached zero-shot slot logits.

    CUDA_VISIBLE_DEVICES=1 python3 scripts/clamp_and_ties.py            # a few minutes; writes results/online/clamp_ties.json

1. Clamp rate.  simulate_online_head.feedback_loss computes the unlikelihood loss as -log(1 - min(q, 1 - 1e-4)), so a
   wrong choice made with q > 0.9999 gets no gradient.  For every judge/domain pair (and the temperatures of Section 4.4)
   we report the share of the wrong choices, and of all records, with q_chosen > 1 - 1e-4, at b = 0 (the zero-shot judge,
   all records) and at b* (K = 16 records).  This is the start of training only: the learned heads move q, so it does not
   bound the rate over a whole run (that needs the online simulator's logs).

2. Near ties with and without labels.  The paper's measure ("right decisions won by less than 0.5 logit", stability_checks
   score_stats) is P(decision right and top-1 minus top-2 logit < 0.5) over all K = 16 records at b*: it needs the gold.
   The label-free version is P(a candidate is chosen and its margin over the runner-up < 0.5) over the same records.
   Both are printed side by side, and the share of near ties among the right decisions, so the three can be compared.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meanfield_bias as M  # noqa: E402
import stability_analysis as SA  # noqa: E402
import start_bias_intervention as SB  # noqa: E402

CLAMP = 1 - 1e-4


def clamp_stats(D: dict, b) -> dict:
    out = M.outputs(D, b)
    pred = M.S.decide(out, 0.0)[0]
    chose = pred > 0
    wrong = chose & (pred != D["gold"])
    q = out["q"].gather(1, (pred - 1).clamp(min=0)[:, None])[:, 0]
    hit = wrong & (q > CLAMP)
    return {"records": int(len(pred)), "wrong_choices": int(wrong.sum()), "clamped": int(hit.sum()),
            "clamped_share_of_wrong": float(hit.sum()) / max(int(wrong.sum()), 1),
            "clamped_share_of_records": float(hit.float().mean())}


def tie_stats(D: dict, b, margin: float = 0.5) -> dict:
    out = M.outputs(D, b)
    pred = M.S.decide(out, 0.0)[0]
    z = (D["z"] + b)[:, :-1].masked_fill(~D["mask"], float("-inf"))
    top2 = z.topk(2, -1).values
    close = (top2[:, 0] - top2[:, 1]) < margin
    chose = pred > 0
    right = chose & (pred == D["gold"])
    return {"labelled_right_and_close": float((right & close).float().mean()),  # the paper's current measure
            "label_free_chosen_and_close": float((chose & close).float().mean()),
            "close_among_right": float((right & close).sum()) / max(int(right.sum()), 1)}


def row(D_all: dict, D16: dict) -> dict:
    bstar, _ = SA.unbiased_point(D16)
    zero = torch.zeros(D_all["z"].shape[1], device=D_all["z"].device)
    return {"clamp_b0_all": clamp_stats(D_all, zero), "clamp_bstar_k16": clamp_stats(D16, bstar), "ties_bstar_k16": tie_stats(D16, bstar)}


def show(name: str, r: dict) -> None:
    c0, cs, t = r["clamp_b0_all"], r["clamp_bstar_k16"], r["ties_bstar_k16"]
    print(f"  {name:34s} clamped wrong choices: b=0 {100 * c0['clamped_share_of_wrong']:6.3f}% ({c0['clamped']}/{c0['wrong_choices']}), "
          f"b* {100 * cs['clamped_share_of_wrong']:6.3f}% | near ties: labelled {100 * t['labelled_right_and_close']:5.1f}%, "
          f"label-free {100 * t['label_free_chosen_and_close']:5.1f}%, among right {100 * t['close_among_right']:5.1f}%", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--temps", default="ac:1,2,4,8,16 movielens:1,0.5,0.25,0.125")
    ap.add_argument("--out", type=Path, default=Path("results/online/clamp_ties.json"))
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {"pairs": {}, "temperature": {}}
    print("== five judge/domain pairs (T = 1)")
    for name, p in SA.PAIRS.items():
        D = M.prepare(Path(p) / "listwise-ac-train30k.pt", dev)
        report["pairs"][name] = r = row(D, M.subset(D, D["k"] == SA.K)); show(name, r)
    print("== OneJev, slot logits divided by T (the 'none' slot included)")
    for spec in args.temps.split():
        dom, ts = spec.split(":")
        D0 = M.prepare(SB.DOMAINS[dom] / "listwise-ac-train30k.pt", dev); report["temperature"][dom] = {}
        for T in (float(x) for x in ts.split(",")):
            D = {**D0, "z": D0["z"] / T}
            report["temperature"][dom][str(T)] = r = row(D, M.subset(D, D["k"] == SA.K)); show(f"{dom} T={T:g}", r)
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(report, indent=1)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
