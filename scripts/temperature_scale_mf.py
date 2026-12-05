"""Mean-field check of the temperature intervention at matched update scale (the paper, second review).

    CUDA_VISIBLE_DEVICES=2 python3 scripts/temperature_scale_mf.py      # writes results/online/temperature-scale-mf.json

At temperature T the simulator's logits are z/T + b (the learned slot bias added after the division).  Measured in the
units of the original logits (b' = T b), a step on b is T times larger than at T = 1, and its gradient is the same
softmax gradient; so the mean field of stability_checks.py temperature-mf (plain gradient steps of size 1 on b) moves
the T = 8 bias 8 times further per step than the T = 1 bias in original units, and with the bias placed before the
division ((z + b')/T, step 1 on b') the matched step on b is 1/T^2.  This script follows the mean-field path of each
loss at T = 1 (step 1, 3,000 steps) and at T = 8 with steps 1, 1/T and 1/T^2, running 3,000/step steps so that every
variant covers the same distance in its own units, and reports the held-out flip rate at the end, the norm of the
expected gradient there (how close the path is to a fixed point) and the right-only and MSR differences from the
unlikelihood loss.  End points that agree across step sizes show that the comparisons are robust to the step size at a
matched integration horizon; on their own they do not establish convergence to a common fixed point.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meanfield_bias as M  # noqa: E402
import start_bias_intervention as SB  # noqa: E402


def path_end(D, H, R, mode, neg, ips, eta, iters):
    b = torch.zeros(D["z"].shape[1], device=D["z"].device); marks = {}
    for it in range(1, iters + 1):
        b = b - eta * M.expected_grad(D, b, mode, neg, ips)
        if it in (iters // 2, iters):
            marks[it] = M.held_metrics(H, R, b)
    g = float(M.expected_grad(D, b, mode, neg, ips).norm())
    return {"half": marks[iters // 2], "end": marks[iters], "grad_norm_end": g}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--temps", type=float, nargs="+", default=[8.0])
    ap.add_argument("--base-iters", type=int, default=3000)
    ap.add_argument("--out", type=Path, default=Path("results/online/temperature-scale-mf.json"))
    ap.add_argument("--one", nargs=3, metavar=("T", "STEP", "LOSS"), default=None,
                    help="run one path only (T, step as a fraction like 1/64, loss name of start_bias_intervention.LOSSES) "
                         "and write it to --parts/<T>-<step>-<loss>.json; for running the variants in parallel")
    ap.add_argument("--merge", action="store_true", help="assemble --parts into --out and print the table")
    ap.add_argument("--parts", type=Path, default=Path("results/online/temperature-scale-mf"))
    args = ap.parse_args()
    if args.merge:
        report = {}
        for T, eta in [(1.0, 1.0)] + [(T, s) for T in args.temps for s in (1.0, 1.0 / T, 1.0 / T ** 2)]:
            key = f"T={T:g} step={eta:g}"; row = {}
            for name, *_ in SB.LOSSES:
                f = args.parts / f"{T:g}-{eta:g}-{name.replace(' ', '')}.json"
                if f.exists():
                    row[name] = json.loads(f.read_text())
            if len(row) < len(SB.LOSSES):
                print(f"  {key}: {len(row)}/{len(SB.LOSSES)} losses done"); continue
            e = {n: 100 * v["end"]["flip"] for n, v in row.items()}
            report[key] = {"T": T, "step": eta, "iters": int(round(args.base_iters / eta)), "losses": row}
            print(f"  {key:22s} ({report[key]['iters']} steps): end flip " + "  ".join(f"{n} {v:.1f}" for n, v in e.items())
                  + f" | right-only - UL {e['right-only'] - e['unlikelihood']:+.1f}, MSR - UL {e['unlikelihood + IPS'] - e['unlikelihood']:+.1f}"
                  + " | half-way flip right-only " + f"{100 * row['right-only']['half']['flip']:.1f}"
                  + " | |F| at end " + " ".join(f"{v['grad_norm_end']:.1e}" for v in row.values()), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(report, indent=1)); print(f"wrote {args.out}")
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); p = SB.DOMAINS["ac"]
    D0 = M.prepare(p / "listwise-ac-train30k.pt", dev)
    H0 = M.prepare(p / "listwise-ac-test_idd.pt", dev); R0 = M.prepare(p / "listwise-ac-test_idd-reverse.pt", dev)
    if args.one:
        T = float(args.one[0]); num, _, den = args.one[1].partition("/"); eta = float(num) / float(den or 1)
        (name, mode, neg, ips), = [x for x in SB.LOSSES if x[0].replace(" ", "") == args.one[2].replace(" ", "")]
        D, H, R = ({**x, "z": x["z"] / T} for x in (D0, H0, R0)); t0 = time.time()
        r = path_end(D, H, R, mode, neg, ips, eta, int(round(args.base_iters / eta)))
        args.parts.mkdir(parents=True, exist_ok=True)
        (args.parts / f"{T:g}-{eta:g}-{name.replace(' ', '')}.json").write_text(json.dumps(r, indent=1))
        print(f"T={T:g} step={eta:g} {name}: end flip {100 * r['end']['flip']:.1f} in {time.time() - t0:.0f} s"); return
    variants = [(1.0, 1.0)] + [(T, s) for T in args.temps for s in (1.0, 1.0 / T, 1.0 / T ** 2)]
    report = {}
    for T, eta in variants:
        D, H, R = ({**x, "z": x["z"] / T} for x in (D0, H0, R0)); iters = int(round(args.base_iters / eta)); row = {}
        t0 = time.time()
        for name, mode, neg, ips in SB.LOSSES:
            row[name] = path_end(D, H, R, mode, neg, ips, eta, iters)
        e = {n: 100 * v["end"]["flip"] for n, v in row.items()}
        key = f"T={T:g} step={eta:g}"; report[key] = {"T": T, "step": eta, "iters": iters, "losses": row}
        print(f"  {key:22s} ({iters} steps, {time.time() - t0:.0f} s): end flip " + "  ".join(f"{n} {v:.1f}" for n, v in e.items())
              + f" | right-only - UL {e['right-only'] - e['unlikelihood']:+.1f}, MSR - UL {e['unlikelihood + IPS'] - e['unlikelihood']:+.1f}"
              + " | |F| at end " + " ".join(f"{v['grad_norm_end']:.1e}" for v in row.values()), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(report, indent=1)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
