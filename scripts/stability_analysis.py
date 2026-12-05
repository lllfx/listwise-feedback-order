"""Stability of the unbiased point under each loss (the paper): which mechanism can make it unstable, read from zero-shot logits.

    CUDA_VISIBLE_DEVICES=1 python3 scripts/stability_analysis.py            # toy bifurcation + the five judge/domain pairs
    python3 scripts/stability_analysis.py --toy-only

Toy: the exchangeable model of meanfield_bias.toy (K = 16 scores, the right one shifted by mu, no position effect) over a
grid of mu; b = 0 is a fixed point of every loss, and its growth rate lambda (> 0: unstable) is reported per loss.

Real judges: the K = 16 records of each pair's 30k-record stream, with the zero-shot slot logits.  First the marginally
unbiased point b*: the slot bias under which the judge's greedy choices among the candidates are spread evenly over the
16 slots (damped log-frequency iteration, no labels; the 'none' slot untouched).  Then the Jacobian of the expected
update F_l(b) (meanfield_bias.expected_grad: the replay mix, greedy decisions) at b*, by central differences over the
16 candidate slots (step eps; autograd would miss the change of the decisions, which carries the selection), projected
on the zero-sum subspace.  Reported per loss: the largest real part of the eigenvalues of -J (> 0: a bias away from b*
grows), the growth rate along the top-versus-bottom direction d_j = 1 - 2 j / 15, and the component of the drift -F_l(b*)
along d (> 0: the update pushes towards the top).  Also the zero-shot accuracy at b* and the standard deviation of the
IPS weights on the right decisions at b = 0 (the paper's selection measure).  Writes results/online/stability.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meanfield_bias as M  # noqa: E402

PAIRS = {"OneJev / AndroidControl": "results/head_inputs", "decider / AndroidControl": "results/head_inputs/ac-decider",
         "OneJev / MovieLens": "results/head_inputs/movielens", "Llama / MovieLens": "results/head_inputs/movielens-llama",
         "Mistral / MovieLens": "results/head_inputs/movielens-mistral"}
LOSSES = [("gold", "full", "proportional", "none"), ("unlikelihood", "bandit", "proportional", "none"),
          ("uniform-mass", "bandit", "uniform-mass", "none"), ("flat", "bandit", "flat", "none"),
          ("right-only", "bandit", "none", "none"), ("unlikelihood + IPS", "bandit", "proportional", "both"),
          ("right-only + IPS", "bandit", "none", "right")]
MUS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
K = 16


def choice_freq(D: dict, b):
    pred = M.S.decide(M.outputs(D, b), 0.0)[0]
    ch = pred > 0
    f = torch.bincount(pred[ch] - 1, minlength=K).float()
    return f / f.sum().clamp(min=1), float((pred == D["gold"]).float().mean())


def unbiased_point(D: dict, iters: int = 300, eta: float = 0.3):
    b = torch.zeros(D["z"].shape[1], device=D["z"].device); best = (9.0, b.clone())
    for _ in range(iters):
        f, _ = choice_freq(D, b)
        tv = 0.5 * float((f - 1 / K).abs().sum())
        if tv < best[0]:
            best = (tv, b.clone())
        lf = (f + 1e-4).log(); b[:K] -= eta * (lf - lf.mean())
    return best[1], best[0]


def jacobian(D: dict, b, mode, neg, ips, eps):
    J = torch.zeros(K, K, device=b.device)
    for i in range(K):
        e = torch.zeros_like(b); e[i] = eps
        J[:, i] = (M.expected_grad(D, b + e, mode, neg, ips)[:K] - M.expected_grad(D, b - e, mode, neg, ips)[:K]) / (2 * eps)
    return J


def basis():
    """An orthonormal basis [K, K-1] of the zero-sum subspace (a shift of every candidate slot changes nothing)."""
    q, _ = torch.linalg.qr(torch.eye(K, dtype=torch.float64) - 1.0 / K)
    return q[:, :K - 1]


Q = basis()
D_TOP = 1 - 2 * torch.arange(K, dtype=torch.float64) / (K - 1)


def spectrum(J, F):
    """Of A = -Q^T J Q (the linearised update b <- b - F(b) on the zero-sum subspace): the eigenvalue of largest real part
    (> 0: a bias away from the point grows), whether it is complex, the slots that load most on its eigenvector (sign
    fixed so that the largest loading is positive), the growth along the top-versus-bottom direction, and the drift."""
    J = J.double().cpu(); A = -(Q.T @ J @ Q)
    ev, vec = torch.linalg.eig(A); i = int(ev.real.argmax())
    v = (Q @ vec[:, i].real); v = v / v.abs().max(); v = v * (1 if v.max() >= -v.min() else -1)
    top = [int(j) for j in v.argsort(descending=True)[:3]]
    return {"max_real": float(ev.real[i]), "mean_real": float(torch.trace(A) / (K - 1)), "imag": float(ev.imag[i].abs()), "eigvec": v.tolist(), "top_slots": top,
            "along_top": float(-(D_TOP @ J @ D_TOP) / (D_TOP @ D_TOP)),
            "drift_top": float(-(F[:K].double().cpu() @ D_TOP) / D_TOP.norm())}


def resample(D: dict, idx) -> dict:
    return {**{k: D[k][idx] for k in ("z", "mask", "k", "gold", "allow")}, "order": None}


def ips_sd(D: dict):
    b = torch.zeros(D["z"].shape[1], device=D["z"].device)
    pred = M.S.decide(M.outputs(D, b), 0.0)[0]; w = M.ips_weights(D, pred)
    right = (pred == D["gold"]) & (pred > 0)
    w = w[right]; w = w / w.mean()
    return float(w.std())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toy-only", action="store_true")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--boot", type=int, default=100, help="record resamples for the interval of the largest real part")
    ap.add_argument("--boot-eps", type=float, default=0.1)
    ap.add_argument("--skip-toy", action="store_true")
    ap.add_argument("--pairs", nargs="+", default=list(PAIRS))
    ap.add_argument("--out", type=Path, default=Path("results/online/stability.json"))
    args = ap.parse_args()
    report = {"toy": {} if args.skip_toy else M.toy(mus=MUS)}
    print("== toy (exchangeable, K = 16): growth rate of a small zero-sum bias at b = 0 (> 0 unstable)")
    for m, row in report["toy"].items():
        print(f"  {m:7s} acc {100 * row['accuracy']:5.1f}%  " + "  ".join(f"{k} {v:+.4f}" for k, v in row.items() if k != "accuracy"), flush=True)
    if args.toy_only:
        args.out.write_text(json.dumps(report, indent=1)); return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report["pairs"] = {}; gen = torch.Generator(device="cpu").manual_seed(0)
    for name in args.pairs:
        D = M.prepare(Path(PAIRS[name]) / "listwise-ac-train30k.pt", dev); D = M.subset(D, D["k"] == K)
        sd = ips_sd(D)
        b0 = torch.zeros(D["z"].shape[1], device=dev); f0, acc0 = choice_freq(D, b0)
        bstar, tv = unbiased_point(D); _, acc = choice_freq(D, bstar)
        row = {"records": len(D["gold"]), "accuracy_zero_shot": acc0, "tv_choices_zero_shot": 0.5 * float((f0 - 1 / K).abs().sum()),
               "choice_share_zero_shot": f0.tolist(), "accuracy_at_bstar": acc, "tv_choices_at_bstar": tv, "ips_sd_right": sd,
               "bstar": bstar.tolist(), "points": {}}
        print(f"== {name}: {row['records']} records with K = 16; zero-shot accuracy {100 * acc0:.1f}%, choice TV {row['tv_choices_zero_shot']:.3f}, "
              f"most chosen slots {[int(j) for j in f0.argsort(descending=True)[:3]]}; at b* accuracy {100 * acc:.1f}%, choice TV {tv:.3f}; "
              f"IPS weight s.d. on right decisions {sd:.3f}", flush=True)
        boots = [torch.randint(0, len(D["gold"]), (len(D["gold"]),), generator=gen).to(dev) for _ in range(args.boot)]
        for point, b in (("b*", bstar), ("zero-shot", b0)):
            row["points"][point] = {}
            for lname, mode, neg, ips in LOSSES:
                F = M.expected_grad(D, b, mode, neg, ips)
                res = {f"eps={e}": spectrum(jacobian(D, b, mode, neg, ips, e), F) for e in args.eps}
                bs = [spectrum(jacobian(resample(D, ix), b, mode, neg, ips, args.boot_eps), F) for ix in boots]
                main = res[f"eps={args.boot_eps}"]; qs = torch.tensor([0.025, 0.975], dtype=torch.float64)
                boot = {}
                for key in ("max_real", "mean_real"):  # basic bootstrap: the largest eigenvalue is biased upwards by noise
                    x = torch.tensor([r[key] for r in bs], dtype=torch.float64); lo, hi = (float(v) for v in x.quantile(qs))
                    boot[key] = {"bias_corrected": 2 * main[key] - float(x.mean()), "ci": [2 * main[key] - hi, 2 * main[key] - lo]}
                res["bootstrap"] = {"eps": args.boot_eps, "n": args.boot, **boot}
                row["points"][point][lname] = res
                mx, mn = boot["max_real"], boot["mean_real"]
                print(f"  {point:9s} {lname:20s} max {main['max_real']:+.4f}, corrected {mx['bias_corrected']:+.4f} "
                      f"[{mx['ci'][0]:+.4f}, {mx['ci'][1]:+.4f}]; mean {main['mean_real']:+.4f} [{mn['ci'][0]:+.4f}, {mn['ci'][1]:+.4f}]"
                      + (f" (complex, |im| {main['imag']:.4f})" if main["imag"] > 1e-6 else "")
                      + " | eps " + " ".join(f"{e}: {res[f'eps={e}']['max_real']:+.4f}" for e in args.eps)
                      + f" | eigvec top slots {main['top_slots']} | along top {main['along_top']:+.4f}, drift {main['drift_top']:+.5f}", flush=True)
        report["pairs"][name] = row
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(report, indent=1)); print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
