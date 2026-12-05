"""Which term of the bandit update reinforces the judge's position preference, on one action log (the paper, review check).

    CUDA_VISIBLE_DEVICES=1 python3 scripts/shared_log_diagnostic.py

The online slot-bias learner is replayed deterministically as in meanfield_bias.replica (logged decisions, Adam at the
online rate, 20 steps of balanced minibatches of 32 after every 100 decisions, seed 0).  At 5k, 15k and 30k decisions
the bias and the buffer are frozen and 200 balanced batches are drawn once; on these same batches the update is split
into its right half (the positive term, cross-entropy on the right decisions) and its wrong half (the term for the
wrong choices), each weighted one half as in the loss.  Each part's descent direction -g is projected on the judge's
current position preference, the centred log-share of its greedy choices over the 16 slots on the K = 16 records of
the stream (labels not used): a positive value means the term strengthens the preference the judge has at that point,
a negative one that it weakens it.  Units: change of that preference per unit step (inner product with the unit
preference vector).  Pairs: OneJev on AndroidControl at T = 1 and T = 8 (logits divided by T), OneJev, Llama and
Mistral on MovieLens; losses: unlikelihood and flat.  Writes results/online/shared-log-diagnostic.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meanfield_bias as M  # noqa: E402

S = M.S
PAIRS = [("OneJev / AndroidControl, T=1", "results/head_inputs", 1.0, 1e-3), ("OneJev / AndroidControl, T=8", "results/head_inputs", 8.0, 1e-3),
         ("OneJev / MovieLens", "results/head_inputs/movielens", 1.0, 1e-3), ("Llama / MovieLens", "results/head_inputs/movielens-llama", 1.0, 1e-3),
         ("Mistral / MovieLens", "results/head_inputs/movielens-mistral", 1.0, 1e-3)]
CHECKPOINTS = (5000, 15000, 30000)


def part_grad(D, b, idx, pred, right, neg, half):
    """Gradient of one half of the balanced loss (0.5 * mean over that half) on the given logged decisions."""
    with torch.enable_grad():
        bb = b.clone().requires_grad_(True)
        sub = {k: D[k][idx] for k in ("z", "mask", "k", "gold", "allow")}
        per = S.feedback_loss(M.outputs(sub, bb), sub["gold"], pred, right, sub["allow"], "bandit", neg)
        m = right if half == "right" else ~right
        loss = 0.5 * per[m].mean() if m.any() else per.sum() * 0
        g, = torch.autograd.grad(loss, bb)
    return g.detach()


def preference(D16, b):
    with torch.no_grad():
        pred = S.decide(M.outputs(D16, b), 0.0)[0]
    ch = pred > 0; f = torch.bincount(pred[ch] - 1, minlength=16).float() + 1
    lf = f.log(); lf = lf - lf.mean(); return lf / lf.norm()


def run(D, neg, lr, gen):
    D16 = M.subset(D, D["k"] == 16); K = D["z"].shape[1]
    b = torch.zeros(K, device=D["z"].device, requires_grad=True); opt = torch.optim.Adam([b], lr=lr)
    idx_log, pred_log, right_log = [], [], []; out = {}
    for t0 in range(0, 30000, 100):
        rows = torch.arange(t0, t0 + 100, device=b.device)
        sub = {k: D[k][rows] for k in ("z", "mask", "k", "gold", "allow")}
        with torch.no_grad():
            p = S.decide(M.outputs(sub, b.detach()), 0.0)[0]
        idx_log.append(rows); pred_log.append(p); right_log.append(p == sub["gold"])
        idx, pred, right = torch.cat(idx_log), torch.cat(pred_log), torch.cat(right_log)
        w = (~right).nonzero()[:, 0]; ok = right.nonzero()[:, 0]

        def batch():
            nw = min(len(w), 16); no = min(len(ok), 32 - nw)
            return torch.cat([w[torch.randperm(len(w), generator=gen)[:nw].to(w.device)], ok[torch.randperm(len(ok), generator=gen)[:no].to(ok.device)]])
        for _ in range(20):
            pick = batch()
            g = M.logged_grad(D, b.detach(), "bandit", neg, idx[pick], pred[pick], right[pick])
            opt.zero_grad(); b.grad = g; opt.step()
        if t0 + 100 in CHECKPOINTS:
            bd = b.detach(); pv = preference(D16, bd); gp = torch.zeros_like(bd); gn = torch.zeros_like(bd)
            for _ in range(200):
                pick = batch()
                gp += part_grad(D, bd, idx[pick], pred[pick], right[pick], neg, "right") / 200
                gn += part_grad(D, bd, idx[pick], pred[pick], right[pick], neg, "wrong") / 200
            out[t0 + 100] = {"right_term": float(-(gp[:16] @ pv)), "wrong_term": float(-(gn[:16] @ pv)),
                             "right_share_of_buffer": float(right.float().mean())}
    return out


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); report = {}
    for name, path, T, lr in PAIRS:
        D = M.prepare(Path(path) / "listwise-ac-train30k.pt", dev); D = {**D, "z": D["z"] / T}
        for neg in ("proportional", "flat"):
            r = run(D, neg, lr, torch.Generator().manual_seed(0)); report[f"{name}|{neg}"] = r
            loss = "unlikelihood" if neg == "proportional" else "flat"
            print(f"  {name:30s} {loss:12s} " + " | ".join(f"{t // 1000}k: right {v['right_term']:+.4f} wrong {v['wrong_term']:+.4f} "
                                                          f"(right share {100 * v['right_share_of_buffer']:.0f}%)" for t, v in r.items()), flush=True)
    Path("results/online/shared-log-diagnostic.json").write_text(json.dumps(report, indent=1)); print("wrote results/online/shared-log-diagnostic.json")


if __name__ == "__main__":
    main()
