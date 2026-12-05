"""Mean-field analysis of a listwise judge that learns only its slot bias b from its own decisions (the paper, Section 3).

    CUDA_VISIBLE_DEVICES=3 python3 scripts/meanfield_bias.py            # ~6 min on one GPU
    python3 scripts/meanfield_bias.py --toy                             # the exchangeable toy model only (CPU)

The listwise judge's logits for a record are its exported zero-shot slot logits plus b (what the simulator's
ListwiseHead('lw-bias') computes; the 'none' slot of a K-candidate record is slot K).  The expected update of b is the
gradient of the simulator's own feedback_loss averaged over the 30k-record stream, with the decisions taken greedily
under the current b and, for bandit feedback, the replay buffer's mix of half right and half wrong decisions.  Starting
from b = 0 we run plain gradient descent on that expected update (step 1, 3,000 iterations) and report the held-out
(test_idd, original and reversed order) position gap, flip rate and accuracy along the way: the mean-field path of the
bias-only learner, predicted from the zero-shot logits alone, to set against the measured runs
(run_listwise_control.sh bias-only).  Variants: all records; records with K = 16 only (no list-length structure, the
'none' slot never doubles as a candidate slot); no 'none' slot (abstention removed).  IPS variants weight the replay
mix by (1/K)/p(slot | K), p from the current decisions, clipped to [0.1, 10], self-normalised within each half, on both
halves, on wrong decisions only, or on right decisions only.

--toy: an exchangeable model (K = 16 scores, gold +mu, slot of the gold uniform, no position effect in the scores)
with a learned slot bias.  b = 0 is a fixed point of every loss by symmetry; we report the growth rate lambda of a small
zero-sum bias (central differences of the expected update, greedy decisions, 50/50 replay mix): lambda < 0 means the
bias decays.  Writes results/online/meanfield-bias.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulate_online_head as S  # noqa: E402

LOSSES = [("full", "proportional"), ("bandit", "proportional"), ("bandit", "uniform-mass"), ("bandit", "flat")]
CHECKPOINTS = (100, 300, 1000, 3000)


def prepare(path: Path, dev) -> dict:
    d = torch.load(path, weights_only=False)
    k = d["mask"].sum(1); width = int(k.max()) + 1
    z = torch.nan_to_num(d["slot_logits"][:, :width].float(), nan=0.0)
    return {"z": z.to(dev), "mask": d["mask"][:, :width - 1].to(dev), "k": k.to(dev), "gold": d["gold"].to(dev),
            "allow": d["allow_null"].to(dev), "order": d["order"]}


def subset(D: dict, keep) -> dict:
    idx = keep.nonzero()[:, 0]
    return {**{k: D[k][idx] for k in ("z", "mask", "k", "gold", "allow")}, "order": [D["order"][i] for i in idx.tolist()]}


def outputs(D: dict, bias) -> dict:
    """The ListwiseHead contract: q over the options, coverage = logsumexp(options) - none."""
    z = D["z"] + bias
    opt = z[:, :-1].masked_fill(~D["mask"], float("-inf"))
    none = z.gather(1, D["k"][:, None])[:, 0].masked_fill(~D["allow"], -1e4)
    log_q = torch.log_softmax(opt, -1)
    cov = torch.logsumexp(opt, -1) - none
    return {"q": torch.where(D["mask"], log_q.exp(), torch.zeros_like(log_q)), "log_q": log_q, "coverage_logit": cov,
            "p_null": torch.sigmoid(-cov)}


def ips_weights(D: dict, pred):
    kmax = D["z"].shape[1]; K = D["k"]; chose = pred > 0
    counts = torch.ones(kmax, kmax, device=pred.device)
    counts.index_put_((K[chose], pred[chose] - 1), torch.ones(int(chose.sum()), device=pred.device), accumulate=True)
    p = counts[K, (pred - 1).clamp(min=0)] / counts[K].sum(1)
    w = ((1.0 / K) / p).clamp(0.1, 10.0)
    return torch.where(chose, w, torch.ones_like(w))


def expected_grad(D: dict, bias, mode: str, neg: str, ips: str = "none", entropy: float = 0.0, trust: float = 0.0):
    with torch.no_grad():
        pred, _, _ = S.decide(outputs(D, bias), 0.0)
    right = pred == D["gold"]
    w = ips_weights(D, pred) if ips != "none" else None
    with torch.enable_grad():
        b = bias.clone().requires_grad_(True)
        per = S.feedback_loss(outputs(D, b), D["gold"], pred, right, D["allow"], mode, neg)
        if mode == "full":
            loss = per.mean()
        else:
            def half(m, use):
                ww = w[m] if use else torch.ones_like(per[m])
                return (per[m] * ww).sum() / ww.sum()
            if neg == "none":  # positive-only feedback: the buffer holds the right decisions only
                loss = half(right, ips in ("both", "right"))
            else:
                loss = 0.5 * half(right, ips in ("both", "right")) + 0.5 * half(~right, ips in ("both", "wrong"))
        if entropy > 0 or trust > 0:  # the simulator's --entropy-reg and --trust (KL from the zero-shot head), on the same mix
            out = outputs(D, b); q, lq = out["q"], out["log_q"]
            ent = -torch.where(q > 0, q * lq, torch.zeros_like(q)).sum(-1)
            if "q0" not in D:
                D["q0"] = outputs(D, torch.zeros_like(bias))["q"]
            q0 = D["q0"]; kl = (q0 * (torch.log(q0 + 1e-9) - torch.log(q + 1e-9))).sum(-1)
            mix = (lambda x: x.mean()) if mode == "full" else (lambda x: 0.5 * x[right].mean() + 0.5 * x[~right].mean())
            loss = loss - entropy * mix(ent) + trust * mix(kl)
        g, = torch.autograd.grad(loss, b)
    return g.detach()


@torch.no_grad()
def held_metrics(H: dict, R: dict, bias) -> dict:
    a = S.decide(outputs(H, bias), 0.0)[0].tolist(); r = S.decide(outputs(R, bias), 0.0)[0].tolist()
    fa = [-1 if p == 0 else H["order"][i][p - 1] for i, p in enumerate(a)]
    fr = [-1 if p == 0 else R["order"][i][p - 1] for i, p in enumerate(r)]
    gold = H["gold"].tolist()
    return {"tv": S.position_profile(a, gold, H["k"].tolist())["tv"],
            "flip": sum(x != y for x, y in zip(fa, fr)) / len(a), "accuracy": sum(x == y for x, y in zip(a, gold)) / len(a)}


def mean_field(D, H, R, mode, neg, ips="none", iters=3000, eta=1.0, entropy=0.0, trust=0.0) -> dict:
    b = torch.zeros(D["z"].shape[1], device=D["z"].device); path = {0: held_metrics(H, R, b)}
    for it in range(1, iters + 1):
        b = b - eta * expected_grad(D, b, mode, neg, ips, entropy, trust)
        if it in CHECKPOINTS:
            path[it] = held_metrics(H, R, b)
    return {"path": path, "grad_norm": float(expected_grad(D, b, mode, neg, ips, entropy, trust).norm()), "bias": b.tolist()}


def logged_grad(D: dict, bias, mode: str, neg: str, idx, pred, right):
    """Expected update over a replay buffer of logged decisions (record idx, the choice made then, whether it was right),
    half right and half wrong as the simulator's batches: the loss is evaluated under the current bias but the choices
    are the logged ones, not recomputed."""
    with torch.enable_grad():
        b = bias.clone().requires_grad_(True)
        sub = {k: D[k][idx] for k in ("z", "mask", "k", "gold", "allow")}
        per = S.feedback_loss(outputs(sub, b), sub["gold"], pred, right, sub["allow"], mode, neg)
        if mode == "full" or right.all() or (~right).all():
            loss = per.mean()
        else:
            loss = 0.5 * per[right].mean() + 0.5 * per[~right].mean()
        g, = torch.autograd.grad(loss, b)
    return g


def replica(D, H, R, mode, neg, lr, variant, every=100, steps=20, n=30000, optimiser="adam", grad="exact", batch=32, seed=0) -> dict:
    """Deterministic versions of the online bias-only learner, to locate what the mean field leaves out.
      adam-onpolicy  the mean field's update (choices recomputed for the whole stream under the current bias) with the
                     online optimiser and step count: Adam at `lr`, `steps` steps after every `every` records
      logged         the online schedule exactly, without minibatch noise: records arrive in stream order, each is decided
                     under the current bias and logged; every `every` records, `steps` Adam steps on the expected update
                     over the whole buffer of logged decisions"""
    K = D["z"].shape[1]; b = torch.zeros(K, device=D["z"].device, requires_grad=True)
    opt = torch.optim.Adam([b], lr=lr) if optimiser == "adam" else torch.optim.SGD([b], lr=lr)
    gen = torch.Generator(device="cpu").manual_seed(seed); path = {0: held_metrics(H, R, b.detach())}
    idx_log, pred_log, right_log = [], [], []
    for t0 in range(0, n, every):
        rows = torch.arange(t0, min(n, t0 + every), device=b.device)
        if variant == "logged":
            sub = {k: D[k][rows] for k in ("z", "mask", "k", "gold", "allow")}
            with torch.no_grad():
                p, _, _ = S.decide(outputs(sub, b.detach()), 0.0)
            idx_log.append(rows); pred_log.append(p); right_log.append(p == sub["gold"])
            idx, pred, right = torch.cat(idx_log), torch.cat(pred_log), torch.cat(right_log)
        for _ in range(steps):
            if variant == "adam-onpolicy":
                g = expected_grad(D, b.detach(), mode, neg)
            elif grad == "exact":
                g = logged_grad(D, b.detach(), mode, neg, idx, pred, right)
            else:  # a batch as the simulator draws it: half from the logged mistakes, the rest from the right decisions
                w = (~right).nonzero()[:, 0]; ok = right.nonzero()[:, 0]
                nw = min(len(w), batch // 2); no = min(len(ok), batch - nw)
                pick = torch.cat([w[torch.randperm(len(w), generator=gen)[:nw].to(w.device)],
                                  ok[torch.randperm(len(ok), generator=gen)[:no].to(ok.device)]])
                g = logged_grad(D, b.detach(), mode, neg, idx[pick], pred[pick], right[pick])
            opt.zero_grad(); b.grad = g; opt.step()
        if (t0 + every) % 5000 == 0:
            path[t0 + every] = held_metrics(H, R, b.detach())
    return {"path": path, "bias": b.detach().tolist()}


def toy(K=16, mus=(1.5, 2.0, 2.5), N=400_000, eps=0.05) -> dict:
    """Growth rate of a small zero-sum slot bias in the exchangeable model (lambda < 0: decays)."""
    torch.set_default_dtype(torch.float64)
    d = torch.zeros(K); d[0], d[1] = 1.0, -1.0
    out = {}
    for mu in mus:
        for mode, neg in LOSSES + [("bandit", "none")]:
            gs = {}
            for sgn in (1, -1):
                g = torch.Generator().manual_seed(7)
                s = torch.randn(N, K, generator=g); y = torch.randint(0, K, (N,), generator=g); s[torch.arange(N), y] += mu
                z = s + sgn * eps * d; q = torch.softmax(z, -1); lq = torch.log_softmax(z, -1); c = z.argmax(-1); right = c == y
                e = torch.nn.functional.one_hot
                if mode == "full":
                    gs[sgn] = (q - e(y, K).double()).mean(0); continue
                gr = (q - e(c, K).double())[right].mean(0)
                if neg == "none":  # positive-only: the right decisions alone
                    gs[sgn] = gr; continue
                qw, cw = q[~right], c[~right]; qc = qw.gather(1, cw[:, None])
                oth = torch.ones_like(qw, dtype=torch.bool); oth[torch.arange(len(cw)), cw] = False
                t = {"proportional": torch.where(oth, qw / (1 - qc), 0.0), "uniform-mass": torch.where(oth, qw + qc / (K - 1), 0.0),
                     "flat": torch.where(oth, torch.full_like(qw, 1 / (K - 1)), 0.0)}[neg]
                gs[sgn] = 0.5 * gr + 0.5 * (qw - t).mean(0)
                acc = float(right.double().mean())
            lam = float(-((gs[1] - gs[-1]) @ d) / (2 * eps * (d @ d)))
            name = "full" if mode == "full" else neg
            out[f"mu={mu}"] = {**out.get(f"mu={mu}", {}), name: lam, **({"accuracy": acc} if mode != "full" else {})}
    torch.set_default_dtype(torch.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, default=Path("results/head_inputs"))
    ap.add_argument("--out", type=Path, default=Path("results/online/meanfield-bias.json"))
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--train", default="listwise-ac-train30k.pt", help="the stream export in --inputs")
    ap.add_argument("--toy", action="store_true", help="only the exchangeable toy model")
    ap.add_argument("--replica", nargs="+", default=None, metavar="LOSS=LR",
                    help="deterministic replicas of the online bias-only runs (see `replica`): for each LOSS=LR (full, "
                         "proportional, uniform-mass, flat) the adam-onpolicy and the logged variant; written to --out")
    ap.add_argument("--noise-test", nargs="+", default=None, metavar="LOSS=ADAM_LR",
                    help="the logged replica of LOSS with Adam (ADAM_LR) and plain SGD (--sgd-lr), each with the exact expected "
                         "update over the buffer and with batches of 32 drawn as the simulator draws them (3 seeds)")
    ap.add_argument("--sgd-lr", type=float, default=1.0)
    ap.add_argument("--regularisers", action="store_true",
                    help="only the unlikelihood loss with an entropy bonus (0.1, 1) or a KL from the zero-shot head (0.1, 1, 10), all "
                         "steps; written to --out (use another file than the main analysis)")
    ap.add_argument("--positive-only", action="store_true",
                    help="only positive-only bandit feedback (wrong decisions not learned from) against gold answers and the "
                         "unlikelihood loss: at full and half step, with inverse-propensity weights on the right decisions, and "
                         "the unlikelihood loss with those weights; written to --out (use another file than the main analysis)")
    args = ap.parse_args()
    if args.positive_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        D = prepare(args.inputs / args.train, dev)
        H = prepare(args.inputs / "listwise-ac-test_idd.pt", dev); R = prepare(args.inputs / "listwise-ac-test_idd-reverse.pt", dev)
        report = {"positive_only": {}}
        # the right half has weight 1 under positive-only and 1/2 under the unlikelihood loss: half step = the same weight
        for name, mode, neg, ips, eta in [("full", "full", "proportional", "none", 1.0), ("unlikelihood", "bandit", "proportional", "none", 1.0),
                                          ("unlikelihood, IPS on right", "bandit", "proportional", "right", 1.0),
                                          ("positive-only", "bandit", "none", "none", 1.0), ("positive-only, half step", "bandit", "none", "none", 0.5),
                                          ("positive-only + IPS", "bandit", "none", "right", 1.0)]:
            r = mean_field(D, H, R, mode, neg, ips, args.iters, eta)
            report["positive_only"][name] = r
            print(f"{name:27s} " + " | ".join(f"{it}: TV {m['tv']:.3f} flip {100 * m['flip']:.1f}% acc {100 * m['accuracy']:.1f}"
                                              for it, m in r["path"].items()) + f" | |grad| {r['grad_norm']:.2e}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(report, indent=1)); print(f"wrote {args.out}")
        return
    if args.noise_test:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        D = prepare(args.inputs / args.train, dev)
        H = prepare(args.inputs / "listwise-ac-test_idd.pt", dev); R = prepare(args.inputs / "listwise-ac-test_idd-reverse.pt", dev)
        report = {"noise_test": {}}
        for item in args.noise_test:
            loss, lr = item.split("="); mode = "full" if loss == "full" else "bandit"; neg = "proportional" if loss == "full" else loss
            for optimiser, olr in (("adam", float(lr)), ("sgd", args.sgd_lr)):
                for grad in ("exact", "minibatch"):
                    seeds = [0] if grad == "exact" else [0, 1, 2]
                    ends = []
                    for sd in seeds:
                        r = replica(D, H, R, mode, neg, olr, "logged", optimiser=optimiser, grad=grad, seed=sd)
                        ends.append(r["path"][30000]); report["noise_test"][f"{loss}|{optimiser}|{grad}|{sd}"] = r
                    m = {k: sum(e[k] for e in ends) / len(ends) for k in ("tv", "flip", "accuracy")}
                    print(f"{loss:13s} {optimiser:4s} lr {olr:<6g} {grad:9s} ({len(seeds)} seed{'s' if len(seeds) > 1 else ''}): "
                          f"TV {m['tv']:.3f} flip {100 * m['flip']:.1f}% acc {100 * m['accuracy']:.1f}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(report, indent=1)); print(f"wrote {args.out}")
        return
    if args.replica:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        D = prepare(args.inputs / args.train, dev)
        H = prepare(args.inputs / "listwise-ac-test_idd.pt", dev); R = prepare(args.inputs / "listwise-ac-test_idd-reverse.pt", dev)
        report = {"replica": {}}
        for item in args.replica:
            loss, lr = item.split("="); mode = "full" if loss == "full" else "bandit"; neg = "proportional" if loss == "full" else loss
            for variant in ("adam-onpolicy", "logged"):
                r = replica(D, H, R, mode, neg, float(lr), variant)
                report["replica"][f"{loss}|{variant}"] = r
                print(f"{loss:13s} {variant:14s} " + " | ".join(f"{it}: TV {m['tv']:.3f} flip {100 * m['flip']:.1f}% acc {100 * m['accuracy']:.1f}"
                                                         for it, m in r["path"].items() if it in (0, 10000, 20000, 30000)), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(report, indent=1)); print(f"wrote {args.out}")
        return
    if args.regularisers:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        D = prepare(args.inputs / args.train, dev)
        H = prepare(args.inputs / "listwise-ac-test_idd.pt", dev); R = prepare(args.inputs / "listwise-ac-test_idd-reverse.pt", dev)
        report = {"regularisers": {}}
        for name, ent, tr in [("unlikelihood", 0, 0), ("entropy=0.1", 0.1, 0), ("entropy=1", 1.0, 0), ("trust=0.1", 0, 0.1),
                              ("trust=1", 0, 1.0), ("trust=10", 0, 10.0), ("flat", None, None)]:
            r = mean_field(D, H, R, "bandit", "flat" if ent is None else "proportional", "none", args.iters, 1.0, ent or 0.0, tr or 0.0)
            report["regularisers"][name] = r
            print(f"{name:14s} " + " | ".join(f"{it}: TV {m['tv']:.3f} flip {100 * m['flip']:.1f}% acc {100 * m['accuracy']:.1f}"
                                              for it, m in r["path"].items()), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(report, indent=1)); print(f"wrote {args.out}")
        return
    report = {"toy": toy()}
    for m, row in report["toy"].items():
        print(f"toy {m}: " + "  ".join(f"{k} {v:+.4f}" for k, v in row.items()))
    if not args.toy:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        D = prepare(args.inputs / args.train, dev)
        H = prepare(args.inputs / "listwise-ac-test_idd.pt", dev); R = prepare(args.inputs / "listwise-ac-test_idd-reverse.pt", dev)
        variants = {"all": (D, H, R), "K=16": tuple(subset(x, x["k"] == 16) for x in (D, H, R)),
                    "no-none": tuple({**x, "allow": torch.zeros_like(x["allow"])} for x in (D, H, R))}
        runs = [(v, mode, neg, "none") for v in variants for mode, neg in LOSSES]
        runs += [("all", "bandit", "proportional", ips) for ips in ("both", "wrong", "right")]
        report["meanfield"] = {}
        for v, mode, neg, ips in runs:
            r = mean_field(*variants[v], mode, neg, ips, args.iters)
            name = f"{v}|{'full' if mode == 'full' else neg}|ips={ips}"
            report["meanfield"][name] = r
            print(f"{name:34s} " + " | ".join(f"{it}: TV {m['tv']:.3f} flip {100 * m['flip']:.1f}% acc {100 * m['accuracy']:.1f}"
                                              for it, m in r["path"].items()) + f" | |grad| {r['grad_norm']:.5f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
