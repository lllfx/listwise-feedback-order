"""Does the starting bias decide which mechanism dominates?  An intervention on the starting point (the paper).

    CUDA_VISIBLE_DEVICES=1 python3 scripts/start_bias_intervention.py --calibrate      # zero-shot metrics over the alpha grid
    CUDA_VISIBLE_DEVICES=1 python3 scripts/start_bias_intervention.py                  # the mean field over the grid

Within one judge and one domain, only the starting point changes: a fixed offset alpha * (1 - 2 j / (K - 1)) is added
to the zero-shot logit of candidate slot j (0-based) of a K-candidate record, the 'none' slot untouched; alpha > 0
favours the top of the list, alpha < 0 the bottom.  The offset is part of the judge and is not learned, so the learned
slot bias starts at 0 and can undo it (exactly for K = 16).  For each domain and alpha the mean field of the slot bias
(meanfield_bias.mean_field: the expected update over the 30k-record stream, plain gradient descent, step 1) is run
under gold answers, the unlikelihood loss, the uniform-mass target, right-only feedback (wrong decisions not learned
from) and the unlikelihood loss with inverse-propensity weights on both halves.  The prediction under test: where the
judge starts unbiased, right-only ends below the unlikelihood loss in flip rate and the uniform target helps; where it
starts biased, right-only ends above it and the uniform target hurts while IPS helps, whatever the domain.
Writes results/online/start-bias-intervention.json (--calibrate: start-bias-calibration.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meanfield_bias as M  # noqa: E402

DOMAINS = {"ac": Path("results/head_inputs"), "movielens": Path("results/head_inputs/movielens")}
GRID = {"ac": {"linear": [0.0, 0.5, 1.0, 1.5, 2.0, 3.0], "prior": [0.0]},
        "movielens": {"linear": [-0.25, 0.0], "prior": [0.0, 0.1, 0.2, 0.3, 0.4]}}
PROFILE = {"ac": "linear", "movielens": "prior"}
LOSSES = [("full", "full", "proportional", "none"), ("unlikelihood", "bandit", "proportional", "none"),
          ("uniform-mass", "bandit", "uniform-mass", "none"), ("right-only", "bandit", "none", "none"),
          ("unlikelihood + IPS", "bandit", "proportional", "both")]


def prior_profile(D: dict, rounds: int = 1):
    """[K_max + 1, K_max] offsets that make the zero-shot choices among the candidates uniform over the slots for each K
    (no labels): log-frequency corrections of the greedy choices on the stream (one round; iterating overshoots)."""
    km = D["mask"].shape[1]; prof = torch.zeros(km + 1, km, device=D["z"].device)
    for _ in range(rounds):
        pred = M.S.decide(M.outputs(apply(D, prof), torch.zeros(D["z"].shape[1], device=D["z"].device)), 0.0)[0]
        ch = pred > 0; cnt = torch.ones(km + 1, km, device=pred.device)
        cnt.index_put_((D["k"][ch], pred[ch] - 1), torch.ones(int(ch.sum()), device=pred.device), accumulate=True)
        valid = torch.arange(km, device=pred.device)[None] < torch.arange(km + 1, device=pred.device)[:, None]
        lf = torch.where(valid, cnt.log(), torch.zeros_like(cnt))
        lf = lf - lf.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp(min=1)
        prof = prof - torch.where(valid, lf, torch.zeros_like(lf))
    return prof


def apply(D: dict, prof) -> dict:
    z = D["z"].clone(); off = prof[D["k"]]
    z[:, :-1] += torch.where(D["mask"], off, torch.zeros_like(off))
    return {**D, "z": z}


def shifted(D: dict, alpha: float, prof=None) -> dict:
    """D with alpha * (1 - 2 j / (K - 1)) added to candidate slot j's logit, or with alpha * prof[K, j] if prof is given."""
    if prof is not None:
        return apply(D, alpha * prof)
    j = torch.arange(D["mask"].shape[1], device=D["z"].device, dtype=torch.float32)[None]
    k = D["k"][:, None].float()
    off = alpha * (1 - 2 * j / (k - 1).clamp(min=1))
    z = D["z"].clone(); z[:, :-1] += torch.where(D["mask"], off, torch.zeros_like(off))
    return {**D, "z": z}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true", help="only the zero-shot metrics over the grid")
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS))
    ap.add_argument("--alphas", type=float, nargs="+", default=None, help="instead of the grid")
    ap.add_argument("--profile", choices=["linear", "prior"], default=None,
                    help="the offset's shape (default: linear on ac, prior on movielens); prior: alpha = 1 removes the "
                         "zero-shot choice preference of each slot, fitted on the stream without labels")
    ap.add_argument("--save-offset", type=Path, default=None,
                    help="only write the offset of the first domain and alpha as a [K_max + 1, K_max] tensor for "
                         "simulate_online_head.py --start-offset, and its zero-shot metrics")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {}
    for dom in args.domains:
        p = DOMAINS[dom]
        D = M.prepare(p / "listwise-ac-train30k.pt", dev); V = M.prepare(p / "listwise-ac-validation.pt", dev)
        H = M.prepare(p / "listwise-ac-test_idd.pt", dev); R = M.prepare(p / "listwise-ac-test_idd-reverse.pt", dev)
        report[dom] = {}
        shape = args.profile or PROFILE[dom]
        prof = prior_profile(D) if shape == "prior" else None
        if args.save_offset is not None:
            a0 = (args.alphas or GRID[dom][shape])[0]; km = D["mask"].shape[1]
            if prof is None:
                j = torch.arange(km, device=dev, dtype=torch.float32)[None]; kk = torch.arange(km + 1, device=dev, dtype=torch.float32)[:, None]
                prof = 1 - 2 * j / (kk - 1).clamp(min=1)
            off = (a0 * prof).cpu(); args.save_offset.parent.mkdir(parents=True, exist_ok=True); torch.save(off, args.save_offset)
            zs = M.held_metrics(*(apply(x, off.to(dev)) for x in (H, R)), torch.zeros(D["z"].shape[1], device=dev))
            print(f"wrote {args.save_offset}: {dom} {shape} alpha {a0}, zero-shot TV {zs['tv']:.3f} flip {100 * zs['flip']:.1f}% "
                  f"acc {100 * zs['accuracy']:.1f}"); return
        for a in args.alphas or GRID[dom][shape]:
            Ds, Hs, Rs = (shifted(x, a, prof) for x in (D, H, R))
            zs = M.held_metrics(Hs, Rs, torch.zeros(D["z"].shape[1], device=dev))
            row = {"zero_shot": zs}
            line = f"{dom:9s} {shape:6s} alpha {a:+5.2f}  zero-shot TV {zs['tv']:.3f} flip {100 * zs['flip']:5.1f}% acc {100 * zs['accuracy']:.1f}"
            if args.calibrate:
                print(line, flush=True); report[dom][str(a)] = row; continue
            for name, mode, neg, ips in LOSSES:
                r = M.mean_field(Ds, Hs, Rs, mode, neg, ips, args.iters)
                row[name] = {"end": r["path"][args.iters], "path": r["path"], "grad_norm": r["grad_norm"]}
            e = {n: row[n]["end"] for n, *_ in LOSSES}
            print(line + "  | end flip: " + "  ".join(f"{n} {100 * e[n]['flip']:.1f}" for n in e)
                  + f"  | right-only - unlikelihood {100 * (e['right-only']['flip'] - e['unlikelihood']['flip']):+.1f}"
                  + f", uniform - unlikelihood {100 * (e['uniform-mass']['flip'] - e['unlikelihood']['flip']):+.1f}"
                  + f", IPS - unlikelihood {100 * (e['unlikelihood + IPS']['flip'] - e['unlikelihood']['flip']):+.1f}", flush=True)
            report[dom][str(a)] = row
    out = args.out or Path("results/online") / ("start-bias-calibration.json" if args.calibrate else "start-bias-intervention.json")
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(report, indent=1)); print(f"wrote {out}")


if __name__ == "__main__":
    main()
