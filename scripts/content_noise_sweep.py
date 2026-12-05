"""Does weakening the content signal alone make the unbiased point unstable under right-only learning?  (the paper)

    CUDA_VISIBLE_DEVICES=1 python3 scripts/content_noise_sweep.py --calibrate      # zero-shot metrics over the sigma grid
    CUDA_VISIBLE_DEVICES=1 python3 scripts/content_noise_sweep.py --sigmas 0 1 2   # mean field and spectrum per sigma

On AndroidControl (OneJev), each candidate of a record gets a fixed N(0, sigma^2) offset on its zero-shot slot logit,
bound to the candidate (by its id in the record's display order), so the reversed list carries the same offsets and
the noise adds no order dependence of its own.  The 'none' logit is shifted by the change in the logsumexp of the
candidate logits, so the zero-shot coverage (abstain or not) is unchanged.  The stream and the held-out split draw
their offsets from separate seeds.  Per sigma: zero-shot accuracy, flip rate and position gap; the mean field of the
slot bias under five losses (start_bias_intervention.LOSSES) to 3,000 iterations; and on the K = 16 records the
spectrum of the expected update at the marginally unbiased point b* (stability_analysis: central differences,
zero-sum subspace, 100 record resamples).  Writes results/online/content-noise-sweep.json (--calibrate:
content-noise-calibration.json).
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

INPUTS = Path("results/head_inputs")


def noised(D: dict, sigma: float, seed: int) -> dict:
    """D with a fixed N(0, sigma^2) offset per candidate (by candidate id) and the 'none' logit moved with the
    candidates' logsumexp."""
    n, width = D["z"].shape
    E = torch.randn(n, width - 1, generator=torch.Generator().manual_seed(seed)).to(D["z"].device) * sigma
    order = torch.full((n, width - 1), 0, dtype=torch.long)
    for i, o in enumerate(D["order"]):
        order[i, :len(o)] = torch.tensor(o)
    off = E.gather(1, order.to(E.device)).masked_fill(~D["mask"], 0.0)
    z = D["z"].clone(); cand = z[:, :-1].masked_fill(~D["mask"], float("-inf"))
    shift = torch.logsumexp(cand + off, -1) - torch.logsumexp(cand, -1)
    z[:, :-1] += off
    z[torch.arange(n), D["k"]] += shift
    return {**D, "z": z}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D0 = M.prepare(INPUTS / "listwise-ac-train30k.pt", dev)
    H0 = M.prepare(INPUTS / "listwise-ac-test_idd.pt", dev); R0 = M.prepare(INPUTS / "listwise-ac-test_idd-reverse.pt", dev)
    assert H0["gold"].shape == R0["gold"].shape
    report = {}; gen = torch.Generator(device="cpu").manual_seed(0)
    for s in args.sigmas:
        D = noised(D0, s, 1); H = noised(H0, s, 2); R = noised(R0, s, 2)  # H and R: the same records, the same offsets
        zero = torch.zeros(D["z"].shape[1], device=dev)
        zs = M.held_metrics(H, R, zero); row = {"zero_shot": zs}
        line = f"sigma {s:4.2f}  zero-shot TV {zs['tv']:.3f} flip {100 * zs['flip']:5.1f}% acc {100 * zs['accuracy']:.1f}"
        if args.calibrate:
            print(line, flush=True); report[str(s)] = row; continue
        row["meanfield"] = {}
        for name, mode, neg, ips in SB.LOSSES:
            r = M.mean_field(D, H, R, mode, neg, ips, args.iters)
            row["meanfield"][name] = {"end": r["path"][args.iters], "path": r["path"], "grad_norm": r["grad_norm"]}
        e = {n: row["meanfield"][n]["end"]["flip"] for n in row["meanfield"]}
        print(line + "  | end flip: " + "  ".join(f"{n} {100 * v:.1f}" for n, v in e.items())
              + f"  | right-only - UL {100 * (e['right-only'] - e['unlikelihood']):+.1f}, uniform - UL {100 * (e['uniform-mass'] - e['unlikelihood']):+.1f}"
              + f", IPS - UL {100 * (e['unlikelihood + IPS'] - e['unlikelihood']):+.1f}", flush=True)
        D16 = M.subset(D, D["k"] == SA.K)
        bstar, tv = SA.unbiased_point(D16); _, acc16 = SA.choice_freq(D16, bstar)
        row["spectrum"] = {"accuracy_at_bstar": acc16, "tv_choices_at_bstar": tv, "ips_sd_right": SA.ips_sd(D16), "losses": {}}
        boots = [torch.randint(0, len(D16["gold"]), (len(D16["gold"]),), generator=gen).to(dev) for _ in range(args.boot)]
        parts = []
        for lname, mode, neg, ips in SA.LOSSES:
            F = M.expected_grad(D16, bstar, mode, neg, ips)
            main_ = SA.spectrum(SA.jacobian(D16, bstar, mode, neg, ips, 0.1), F)
            bs = [SA.spectrum(SA.jacobian(SA.resample(D16, ix), bstar, mode, neg, ips, 0.1), F) for ix in boots]
            qs = torch.tensor([0.025, 0.975], dtype=torch.float64); boot = {}
            for key in ("max_real", "mean_real"):
                x = torch.tensor([r[key] for r in bs], dtype=torch.float64); lo, hi = (float(v) for v in x.quantile(qs))
                boot[key] = {"bias_corrected": 2 * main_[key] - float(x.mean()), "ci": [2 * main_[key] - hi, 2 * main_[key] - lo]}
            row["spectrum"]["losses"][lname] = {**main_, "bootstrap": boot}
            parts.append(f"{lname} max {boot['max_real']['bias_corrected']:+.4f} [{boot['max_real']['ci'][0]:+.4f},{boot['max_real']['ci'][1]:+.4f}] "
                         f"mean {main_['mean_real']:+.4f} [{boot['mean_real']['ci'][0]:+.4f},{boot['mean_real']['ci'][1]:+.4f}]")
        print(f"sigma {s:4.2f}  spectrum at b* (K = 16, accuracy {100 * acc16:.1f}%, IPS s.d. {row['spectrum']['ips_sd_right']:.3f}): "
              + " | ".join(parts), flush=True)
        report[str(s)] = row
    out = args.out or Path("results/online") / ("content-noise-calibration.json" if args.calibrate else "content-noise-sweep.json")
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(report, indent=1)); print(f"wrote {out}")


if __name__ == "__main__":
    main()
