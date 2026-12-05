"""Checks of the stability analysis of the paper (stability_analysis.py), asked for by a pre-submission review.

    CUDA_VISIBLE_DEVICES=1 python3 scripts/stability_checks.py decompose     # J = J_smooth + J_sel at b*, five pairs
    CUDA_VISIBLE_DEVICES=1 python3 scripts/stability_checks.py noise-nonull  # content-noise sweep without the 'none' slot
    CUDA_VISIBLE_DEVICES=1 python3 scripts/stability_checks.py start-ac      # spectrum at b* for the AndroidControl start offsets
    CUDA_VISIBLE_DEVICES=1 python3 scripts/stability_checks.py budget        # labelled records needed for the diagnostic
    CUDA_VISIBLE_DEVICES=1 python3 scripts/stability_checks.py temperature   # logits divided by T: confidence without accuracy
    CUDA_VISIBLE_DEVICES=1 python3 scripts/stability_checks.py temperature-mf  # the mean-field end points at those temperatures

decompose: the Jacobian of the expected update at b* split into the part with the decisions held at those taken under
b* (J_smooth: the pull of the loss itself) and the rest (J_sel = J - J_smooth: what changing decisions add, the
selection), both by central differences; their mean eigenvalues on the zero-sum subspace add up to that of J.  Also
score statistics at b*: the share of records whose right candidate is the runner-up within a logit margin of 0.5 of the
choice, the share of right decisions won by less than 0.5, and the mean of 1 - q of the chosen candidate on the right
decisions (the softmax's pull).  noise-nonull: content_noise_sweep's offsets with every record's 'none' slot removed,
the spectrum at b* only.  start-ac: start_bias_intervention's linear AndroidControl offsets, the spectrum at the b* of
the shifted logits.  budget: the mean eigenvalue relative to gold at b* (b* from all records, no labels) on random
subsets of n labelled records, 20 subsets per n.  temperature: every slot logit (the 'none' slot included, so no
decision changes) divided by T, which leaves the zero-shot decisions, accuracy and flip rate unchanged and changes only
how confident the judge is; the spectrum and score statistics at the b* of the scaled logits, OneJev on AndroidControl
(T >= 1, flatter) and on MovieLens (T <= 1, sharper).  temperature-mf: the mean field of the slot bias (all records,
3,000 iterations, the five losses of start_bias_intervention) on the scaled logits, held-out end points.  Mean eigenvalues are reported relative to |gold|'s.
Writes results/online/stability-checks-<mode>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import content_noise_sweep as CN  # noqa: E402
import meanfield_bias as M  # noqa: E402
import stability_analysis as SA  # noqa: E402
import start_bias_intervention as SB  # noqa: E402

S = M.S
RIGHT_ONLY = ("bandit", "none", "none"); GOLD = ("full", "proportional", "none"); UL = ("bandit", "proportional", "none")


def grad_fixed(D: dict, b, pred, right, mode, neg):
    """meanfield_bias.expected_grad with the decisions given (no IPS)."""
    with torch.enable_grad():
        bb = b.clone().requires_grad_(True)
        per = S.feedback_loss(M.outputs(D, bb), D["gold"], pred, right, D["allow"], mode, neg)
        if mode == "full":
            loss = per.mean()
        elif neg == "none":
            loss = per[right].mean()
        else:
            loss = 0.5 * per[right].mean() + 0.5 * per[~right].mean()
        g, = torch.autograd.grad(loss, bb)
    return g.detach()


def jac_fixed(D, b, mode, neg, eps=0.1):
    with torch.no_grad():
        pred = S.decide(M.outputs(D, b), 0.0)[0]
    right = pred == D["gold"]; J = torch.zeros(SA.K, SA.K, device=b.device)
    for i in range(SA.K):
        e = torch.zeros_like(b); e[i] = eps
        J[:, i] = (grad_fixed(D, b + e, pred, right, mode, neg)[:SA.K] - grad_fixed(D, b - e, pred, right, mode, neg)[:SA.K]) / (2 * eps)
    return J


def mean_eig(J) -> float:
    return float(torch.trace(-(SA.Q.T @ J.double().cpu() @ SA.Q)) / (SA.K - 1))


def rel(D, b, loss, gold=None):
    g = gold if gold is not None else mean_eig(SA.jacobian(D, b, *GOLD, 0.1))
    return mean_eig(SA.jacobian(D, b, *loss, 0.1)) / abs(g), g


def score_stats(D, b):
    out = M.outputs(D, b); z = (D["z"] + b)[:, :-1].masked_fill(~D["mask"], float("-inf"))
    with torch.no_grad():
        pred = S.decide(out, 0.0)[0]
    top2 = z.topk(2, -1); right = (pred == D["gold"]) & (pred > 0); g = D["gold"]
    has = g > 0; zg = torch.where(has, z.gather(1, (g - 1).clamp(min=0)[:, None])[:, 0], torch.full_like(z[:, 0], float("-inf")))
    runner = has & (top2.indices[:, 1] == g - 1) & (pred > 0) & ((top2.values[:, 0] - zg) < 0.5)
    close_win = right & ((top2.values[:, 0] - top2.values[:, 1]) < 0.5)
    qc = out["q"].gather(1, (pred - 1).clamp(min=0)[:, None])[:, 0]
    return {"accuracy": float((pred == g).float().mean()), "runner_up_within_0.5": float(runner.float().mean()),
            "right_won_by_less_than_0.5": float(close_win.float().mean()), "pull_1_minus_q_right": float((1 - qc[right]).mean())}


def load16(path: Path, dev):
    D = M.prepare(path / "listwise-ac-train30k.pt", dev)
    return D, M.subset(D, D["k"] == SA.K)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["decompose", "noise-nonull", "start-ac", "budget", "temperature", "temperature-mf"])
    ap.add_argument("--temps", default="ac:1,2,4,8,16 movielens:1,0.5,0.25,0.125")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 3.0, 6.0, 10.0])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 1.0, 2.0, 3.0])
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 5000])
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); report = {}
    if args.mode == "decompose":
        print("pair: relative mean eigenvalue of right-only = smooth + selection (UL likewise); score statistics at b*")
        for name, p in SA.PAIRS.items():
            _, D = load16(Path(p), dev); bstar, _ = SA.unbiased_point(D)
            g = mean_eig(SA.jacobian(D, bstar, *GOLD, 0.1)); row = {"gold": g}
            for lname, loss in (("right-only", RIGHT_ONLY), ("unlikelihood", UL)):
                tot = mean_eig(SA.jacobian(D, bstar, *loss, 0.1)); sm = mean_eig(jac_fixed(D, bstar, loss[0], loss[1]))
                row[lname] = {"total": tot / abs(g), "smooth": sm / abs(g), "selection": (tot - sm) / abs(g)}
            row["gold_smooth"] = mean_eig(jac_fixed(D, bstar, "full", "proportional")) / abs(g)
            row["stats"] = score_stats(D, bstar); report[name] = row
            ro, ul, st = row["right-only"], row["unlikelihood"], row["stats"]
            print(f"  {name:26s} right-only {ro['total']:+.2f} = {ro['smooth']:+.2f} {ro['selection']:+.2f} | UL {ul['total']:+.2f} = "
                  f"{ul['smooth']:+.2f} {ul['selection']:+.2f} | gold smooth {row['gold_smooth']:+.2f} | acc {100 * st['accuracy']:.1f}% "
                  f"runner-up<0.5 {100 * st['runner_up_within_0.5']:.1f}% right-won<0.5 {100 * st['right_won_by_less_than_0.5']:.1f}% "
                  f"pull {st['pull_1_minus_q_right']:.3f}", flush=True)
    elif args.mode == "noise-nonull":
        D0 = M.prepare(CN.INPUTS / "listwise-ac-train30k.pt", dev)
        for s in args.sigmas:
            D = CN.noised(D0, s, 1); D = M.subset(D, D["k"] == SA.K); D = {**D, "allow": torch.zeros_like(D["allow"])}
            bstar, _ = SA.unbiased_point(D); _, acc = SA.choice_freq(D, bstar)
            g = mean_eig(SA.jacobian(D, bstar, *GOLD, 0.1)); ro, _ = rel(D, bstar, RIGHT_ONLY, g); ul, _ = rel(D, bstar, UL, g)
            ips = mean_eig(SA.jacobian(D, bstar, "bandit", "proportional", "both", 0.1)) / abs(g)
            sm = mean_eig(jac_fixed(D, bstar, "bandit", "none")) / abs(g)
            report[str(s)] = {"accuracy_at_bstar": acc, "gold": g, "right-only": ro, "right-only_smooth": sm, "unlikelihood": ul, "unlikelihood + IPS": ips}
            print(f"  sigma {s:4.1f} no 'none': accuracy at b* {100 * acc:.1f}%  right-only {ro:+.2f} (smooth {sm:+.2f}, selection {ro - sm:+.2f})  "
                  f"UL {ul:+.2f}  UL + IPS {ips:+.2f}", flush=True)
    elif args.mode == "start-ac":
        D0 = M.prepare(SB.DOMAINS["ac"] / "listwise-ac-train30k.pt", dev)
        for a in args.alphas:
            D = M.subset(SB.shifted(D0, a), D0["k"] == SA.K); bstar, tv = SA.unbiased_point(D)
            g = mean_eig(SA.jacobian(D, bstar, *GOLD, 0.1)); ro, _ = rel(D, bstar, RIGHT_ONLY, g); ul, _ = rel(D, bstar, UL, g)
            ips = mean_eig(SA.jacobian(D, bstar, "bandit", "proportional", "both", 0.1)) / abs(g)
            report[str(a)] = {"gold": g, "right-only": ro, "unlikelihood": ul, "unlikelihood + IPS": ips, "tv_at_bstar": tv}
            print(f"  AC alpha {a:3.1f}: right-only {ro:+.2f}  UL {ul:+.2f}  UL + IPS {ips:+.2f}  (choice TV at b* {tv:.3f})", flush=True)
    elif args.mode == "temperature":
        for spec in args.temps.split():
            dom, ts = spec.split(":"); _, D0 = load16(SB.DOMAINS[dom], dev); report[dom] = {}
            for T in (float(x) for x in ts.split(",")):
                D = {**D0, "z": D0["z"] / T}; bstar, _ = SA.unbiased_point(D)
                g = mean_eig(SA.jacobian(D, bstar, *GOLD, 0.1)); res = {"gold": g}
                for lname, loss in (("right-only", RIGHT_ONLY), ("unlikelihood", UL)):
                    tot = mean_eig(SA.jacobian(D, bstar, *loss, 0.1)); sm = mean_eig(jac_fixed(D, bstar, loss[0], loss[1]))
                    res[lname] = {"total": tot / abs(g), "smooth": sm / abs(g), "selection": (tot - sm) / abs(g)}
                res["unlikelihood + IPS"] = mean_eig(SA.jacobian(D, bstar, "bandit", "proportional", "both", 0.1)) / abs(g)
                res["stats"] = score_stats(D, bstar); report[dom][str(T)] = res; st = res["stats"]
                print(f"  {dom:9s} T {T:6.3f}: right-only {res['right-only']['total']:+.2f} (smooth {res['right-only']['smooth']:+.2f}, "
                      f"selection {res['right-only']['selection']:+.2f})  UL {res['unlikelihood']['total']:+.2f}  UL + IPS {res['unlikelihood + IPS']:+.2f} | "
                      f"acc {100 * st['accuracy']:.1f}% runner-up<0.5 {100 * st['runner_up_within_0.5']:.1f}% "
                      f"right-won<0.5 {100 * st['right_won_by_less_than_0.5']:.1f}% pull {st['pull_1_minus_q_right']:.3f}", flush=True)
    elif args.mode == "temperature-mf":
        for spec in args.temps.split():
            dom, ts = spec.split(":"); p = SB.DOMAINS[dom]; report[dom] = {}
            D0 = M.prepare(p / "listwise-ac-train30k.pt", dev)
            H0 = M.prepare(p / "listwise-ac-test_idd.pt", dev); R0 = M.prepare(p / "listwise-ac-test_idd-reverse.pt", dev)
            for T in (float(x) for x in ts.split(",")):
                D, H, R = ({**x, "z": x["z"] / T} for x in (D0, H0, R0)); row = {}
                for name, mode, neg, ips in SB.LOSSES:
                    r = M.mean_field(D, H, R, mode, neg, ips, 3000); row[name] = {"end": r["path"][3000], "grad_norm": r["grad_norm"]}
                e = {n: 100 * v["end"]["flip"] for n, v in row.items()}; report[dom][str(T)] = row
                print(f"  {dom:9s} T {T:6.3f}: end flip " + "  ".join(f"{n} {v:.1f}" for n, v in e.items())
                      + f"  | right-only - UL {e['right-only'] - e['unlikelihood']:+.1f}, IPS - UL {e['unlikelihood + IPS'] - e['unlikelihood']:+.1f}, "
                      f"uniform - UL {e['uniform-mass'] - e['unlikelihood']:+.1f}", flush=True)
    else:
        gen = torch.Generator(device="cpu").manual_seed(0)
        for name, p in SA.PAIRS.items():
            _, D = load16(Path(p), dev); bstar, _ = SA.unbiased_point(D); report[name] = {}
            for n in args.sizes:
                vals = []
                for _ in range(20):
                    ix = torch.randperm(len(D["gold"]), generator=gen)[:n].to(dev); sub = SA.resample(D, ix)
                    g = mean_eig(SA.jacobian(sub, bstar, *GOLD, 0.1)); vals.append(mean_eig(SA.jacobian(sub, bstar, *RIGHT_ONLY, 0.1)) / abs(g))
                v = torch.tensor(vals); report[name][str(n)] = vals
                print(f"  {name:26s} n {n:5d}: right-only relative mean {float(v.mean()):+.2f} (s.d. {float(v.std()):.2f}, "
                      f"range {float(v.min()):+.2f} to {float(v.max()):+.2f})", flush=True)
    out = Path(f"results/online/stability-checks-{args.mode}.json"); out.write_text(json.dumps(report, indent=1)); print(f"wrote {out}")


if __name__ == "__main__":
    main()
