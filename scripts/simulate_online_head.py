"""Deployment-time learning of the DECISION HEAD only, on a CPU, from the judge's own feedback.

    python3 scripts/export_head_inputs.py <iris-checkpoint> data/iris/mind2web/test_domain.jsonl \\
        --media-root data/iris/mind2web --out results/head_inputs/distill-test_domain.pt --group website
    python3 scripts/simulate_online_head.py results/head_inputs/distill-test_domain.pt --feedback full --order grouped
    python3 scripts/simulate_online_head.py results/head_inputs/distill-test_domain.pt --feedback bandit \\
        --policies static head --every 50 --steps 20 --lr 1e-4

The backbone is frozen and never run: the exported state / option vectors are what the head reads, so a
training step is a few matrix products on [B, K, d] -- milliseconds on a CPU.  Records stream in; every
decision gets feedback (full: the gold answer; bandit: only whether the decision was right); feedback is
accumulated in a replay buffer and every --every records the head is updated for --steps SGD steps on a
mistake-weighted sample of the buffer.  Order invariance is untouched: the head is permutation-equivariant
whatever its weights.

Policies
  static   the exported head, delta fixed (--delta0)
  delta    static head + the abstention margin re-chosen online (the calibration-only baseline)
  bias     a per-group bias vector added to every option vector (d parameters per group), trained
  adapter  a shared rank-r additive map on the option vectors u + u A B (2 r d parameters), trained
  head     the whole decision core, trained (with a KL trust region to the exported head and replay)
On a listwise export (scripts/export_listwise_inputs.py: OneJev, candidates in letter slots of one sequence) the
policies are what sits above that backbone instead: lw-static, lw-bias, lw-readout, lw-mlp (ListwiseHead),
lw-span-linear / lw-span-mlp (the pointwise probes on span vectors pooled out of the joint sequence, --spans
exports), and lw-offline-<p> (batch-trained).  With --heldout-reversed (the held-out split exported in reverse
order) every policy also reports its flip rate: a listwise decision can change with the order, learned or not.
  proj     core + the two projections (needs an export with --pre-projection: inputs are the backbone's hidden states)
  linear   per-candidate logistic probe (bilinear c-u score + null read) on the same vectors, from scratch: the
           control for the set-level head
  mlp      per-candidate MLP probe on [c, u, c*u] (non-linear, still pointwise): the second control
  linear-proj, mlp-proj: the probes with the two projections trainable too (the budget of `proj`)
  knn      non-parametric: k nearest stored candidate vectors vote (cosine, centred); the memory control
  offline  batch-trained head on the whole stream with gold labels (--offline-epochs, --wd, early stopping on
           --validation); offline-proj: the same with the projections; the accuracy column is in-sample, read the
           held-out value (the last curve entry, tagged 0, is the selected epoch's)
Loss: full feedback -> cross-entropy on the gold candidate + coverage BCE (the training loss);
      bandit        -> right: push the decision up; wrong candidate: push it down (gold unknown, null unknown);
                       wrong abstention: push coverage up.
Reports accuracy over the stream, accuracy on the second half relative to static on the same records, and
forgetting: accuracy of the final head on the first half, against what the online decisions achieved there.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iris._runtime.matrix_decision import MatrixDecisionStack  # noqa: E402

DELTAS = [round(-0.5 + 0.02 * i, 2) for i in range(76)]
DELTA_GRID = torch.tensor(DELTAS, dtype=torch.float64)


class Head(torch.nn.Module):
    def __init__(self, core_kwargs, core_state, policy, groups, rank, proj=None):
        super().__init__()
        self.core = MatrixDecisionStack(**core_kwargs); self.core.load_state_dict(core_state); self.core.float()
        self.base = copy.deepcopy(self.core).eval()
        for p in self.base.parameters():
            p.requires_grad_(False)
        d = core_kwargs["dim"]; self.policy = policy
        self.proj = None
        if proj is not None:  # pre-projection export: the inputs are hidden states, the projections are ours to train
            hidden = proj["option_proj"].shape[1]
            self.cproj = torch.nn.Linear(hidden, d, bias=False); self.oproj = torch.nn.Linear(hidden, d, bias=False)
            with torch.no_grad():
                self.cproj.weight.copy_(proj["context_proj"]); self.oproj.weight.copy_(proj["option_proj"])
            self.proj = (self.cproj, self.oproj)
            self.cproj_base = copy.deepcopy(self.cproj).requires_grad_(False); self.oproj_base = copy.deepcopy(self.oproj).requires_grad_(False)
            for p in (*self.cproj.parameters(), *self.oproj.parameters()):
                p.requires_grad_(policy == "proj")
        self.gid = {g: i for i, g in enumerate(sorted(groups))}
        self.bias = torch.nn.Parameter(torch.zeros(len(self.gid), d)) if policy == "bias" else None
        if policy == "adapter":
            self.A = torch.nn.Parameter(torch.randn(d, rank) * 0.01); self.B = torch.nn.Parameter(torch.zeros(rank, d))
        for p in self.core.parameters():
            p.requires_grad_(policy in ("head", "proj"))

    def transform(self, u, groups):
        if self.policy == "bias":
            return u + self.bias[[self.gid[g] for g in groups]][:, None, :]
        if self.policy == "adapter":
            return u + (u @ self.A) @ self.B
        return u

    def forward(self, c, u, mask, groups, base=False):
        core = self.base if base else self.core
        if self.proj is not None:
            cp, op = (self.cproj_base, self.oproj_base) if base else self.proj
            c, u = cp(c), op(u)
        return core(c, u if base else self.transform(u, groups), mask)


class LinearHead(torch.nn.Module):
    """Per-candidate logistic probe on the same cached vectors: score_i = c^T W u_i + w . u_i + b, independent of
    the other candidates; null from a separate linear read of c.  Trained from scratch (zero init = uniform)."""

    def __init__(self, d, proj=None, train_proj=False):
        super().__init__()
        self.proj = None
        if proj is not None:
            hidden = proj["option_proj"].shape[1]
            self.cproj = torch.nn.Linear(hidden, d, bias=False); self.oproj = torch.nn.Linear(hidden, d, bias=False)
            with torch.no_grad():
                self.cproj.weight.copy_(proj["context_proj"]); self.oproj.weight.copy_(proj["option_proj"])
            for q in (*self.cproj.parameters(), *self.oproj.parameters()):
                q.requires_grad_(train_proj)  # frozen: the probe sees the judge's own vectors; trainable: same budget as `proj`
            self.proj = (self.cproj, self.oproj)
        self.W = torch.nn.Parameter(torch.zeros(d, d)); self.w = torch.nn.Parameter(torch.zeros(d)); self.b = torch.nn.Parameter(torch.zeros(1))
        self.v = torch.nn.Parameter(torch.zeros(d)); self.bn = torch.nn.Parameter(torch.full((1,), 3.0))  # start by choosing, not abstaining
        self.gid = {"all": 0}

    def forward(self, c, u, mask, groups, base=False):
        if self.proj is not None:
            c, u = self.cproj(c), self.oproj(u)
        c = c / (c.norm(dim=-1, keepdim=True) + 1e-6); u = u / (u.norm(dim=-1, keepdim=True) + 1e-6)
        scores = torch.einsum("bd,de,bke->bk", c, self.W, u) + u @ self.w + self.b
        logits = scores.masked_fill(~mask, float("-inf"))
        log_q = torch.log_softmax(logits, -1); q = torch.where(mask, log_q.exp(), torch.zeros_like(log_q))
        coverage_logit = c @ self.v + self.bn + scores.masked_fill(~mask, -1e4).max(-1).values
        return {"q": q, "log_q": log_q, "coverage_logit": coverage_logit, "p_null": torch.sigmoid(-coverage_logit)}


class MLPHead(LinearHead):
    """Per-candidate non-linear probe: an MLP on [c, u_i, c*u_i] -> score_i, still independent of the other
    candidates; null from the same MLP's read of [c, 0, 0] plus the best score.  The pointwise-nonlinear control."""

    def __init__(self, d, proj=None, hidden=512, train_proj=False):
        super().__init__(d, proj, train_proj)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(3 * d, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1))
        torch.nn.init.zeros_(self.mlp[2].weight); torch.nn.init.zeros_(self.mlp[2].bias)

    def forward(self, c, u, mask, groups, base=False):
        if self.proj is not None:
            c, u = self.cproj(c), self.oproj(u)
        c = c / (c.norm(dim=-1, keepdim=True) + 1e-6); u = u / (u.norm(dim=-1, keepdim=True) + 1e-6)
        cb = c[:, None, :].expand(-1, u.shape[1], -1)
        scores = self.mlp(torch.cat([cb, u, cb * u], -1))[..., 0] + self.b
        logits = scores.masked_fill(~mask, float("-inf"))
        log_q = torch.log_softmax(logits, -1); q = torch.where(mask, log_q.exp(), torch.zeros_like(log_q))
        coverage_logit = c @ self.v + self.bn + scores.masked_fill(~mask, -1e4).max(-1).values
        return {"q": q, "log_q": log_q, "coverage_logit": coverage_logit, "p_null": torch.sigmoid(-coverage_logit)}


class ListwiseHead(torch.nn.Module):
    """What is above a listwise judge's backbone (scripts/export_listwise_inputs.py): the slot readout z = W h + b
    over the letter slots, slot j = displayed candidate j, slot K = "none" when the record allows null.  The inputs
    are prepared by `prepare_listwise`: c = [h, allow_null].  The same output contract as the Iris head (q over the
    candidates, coverage = logsumexp(candidates) - none), so `decide` with delta 0 is the slot argmax.
      lw-static   the released readout
      lw-bias     + a per-slot bias (what an API that returns slot logits lets one learn)
      lw-readout  the slot rows of the output head and their bias, trained
      lw-mlp      + a residual MLP on h (LayerNorm, H -> --lw-hidden -> H, zero-initialised output)"""

    def __init__(self, data, policy, hidden=4096):
        super().__init__()
        w = data["slot_w"].float(); b = data["slot_b"].float() if data.get("slot_b") is not None else torch.zeros(w.shape[0])
        if data["mask"].shape[1] + 1 > w.shape[0]:
            raise ValueError("more candidates than slots")
        self.policy = policy; self.gid = {"all": 0}
        self.softcap = data.get("softcap")  # Gemma's final-logit softcapping, applied after the readout (export_hf_listwise.py)
        self.W = torch.nn.Parameter(w.clone(), requires_grad=policy in ("lw-readout", "lw-mlp"))
        self.b = torch.nn.Parameter(b.clone(), requires_grad=policy in ("lw-readout", "lw-mlp"))
        self.register_buffer("W0", w.clone()); self.register_buffer("b0", b.clone())
        self.bias = torch.nn.Parameter(torch.zeros(w.shape[0])) if policy == "lw-bias" else None
        self.start_offset = None  # set by make_listwise from --start-offset
        self.temperature = None  # set by make_listwise from --slot-temperature
        self.mlp = None
        if policy == "lw-mlp":
            H = w.shape[1]
            self.mlp = torch.nn.Sequential(torch.nn.LayerNorm(H), torch.nn.Linear(H, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, H))
            torch.nn.init.zeros_(self.mlp[3].weight); torch.nn.init.zeros_(self.mlp[3].bias)
        elif policy not in ("lw-static", "lw-bias", "lw-readout"):
            raise ValueError(f"unknown listwise policy {policy}")

    def forward(self, c, u, mask, groups, base=False):
        h, allow = c[:, :-1], c[:, -1] > 0.5
        if base:
            z = h @ self.W0.T + self.b0
        else:
            if self.mlp is not None:
                h = h + self.mlp(h)
            z = h @ self.W.T + self.b + (self.bias if self.bias is not None and self.temperature is None else 0)
        if self.softcap:
            z = torch.tanh(z / self.softcap) * self.softcap
        if self.temperature is not None:  # --slot-temperature: the readout divided by T, the learned slot bias added after
            z = z / self.temperature + (self.bias if self.bias is not None and not base else 0)
        if self.start_offset is not None:  # --start-offset: a fixed part of the judge, not learned
            off = self.start_offset.to(z.device)[mask.sum(1)].masked_fill(~mask, 0.0)
            z = torch.cat([z[:, :off.shape[1]] + off, z[:, off.shape[1]:]], 1)
        k = mask.shape[1]
        opt = z[:, :k].masked_fill(~mask, float("-inf"))
        none = z.gather(1, mask.sum(1, keepdim=True))[:, 0].masked_fill(~allow, -1e4)  # no "none" slot without allow_null
        log_q = torch.log_softmax(opt, -1); q = torch.where(mask, log_q.exp(), torch.zeros_like(log_q))
        coverage_logit = torch.logsumexp(opt, -1) - none
        return {"q": q, "log_q": log_q, "coverage_logit": coverage_logit, "p_null": torch.sigmoid(-coverage_logit)}


class Calibrated(torch.nn.Module):
    """A trained head with a post-hoc additive correction c of its candidate logits (one value per displayed slot): the
    distribution over the candidates is renormalised, the coverage output is left as it is.  Fitted by `fit_posthoc`."""

    def __init__(self, head, cvec):
        super().__init__()
        self.head = head; self.gid = head.gid; self.register_buffer("cvec", cvec)

    def forward(self, c, u, mask, groups, base=False):
        out = dict(self.head(c, u, mask, groups, base))
        log_q = torch.log_softmax((out["log_q"] + self.cvec[: mask.shape[1]]).masked_fill(~mask, float("-inf")), -1)
        out["log_q"] = log_q; out["q"] = torch.where(mask, log_q.exp(), torch.zeros_like(log_q))
        return out


@torch.no_grad()
def fit_posthoc(head, data, kind, steps=300):
    """prior: label-free, on the stream's inputs -- c makes the mean predicted probability of every displayed slot equal
    to its share under a uniform choice (the order of the candidates is random, so the right one's slot is uniform);
    val: c minimises the cross-entropy of the right candidate on the labelled validation split."""
    c_, u_, mask = data["c"].float(), data["u"].float(), data["mask"]
    head.eval(); log_q = []
    for s in range(0, len(mask), 256):
        log_q.append(head(c_[s:s + 256], u_[s:s + 256], mask[s:s + 256], ["all"] * len(mask[s:s + 256]))["log_q"])
    log_q = torch.cat(log_q); K = mask.shape[1]
    cvec = torch.zeros(K, device=log_q.device)
    if kind == "prior":
        target = (mask.float() / mask.sum(1, keepdim=True)).sum(0) / mask.sum(0).clamp(min=1)
        for _ in range(steps):
            q = torch.softmax((log_q + cvec).masked_fill(~mask, float("-inf")), -1)
            mean = torch.where(mask, q, torch.zeros_like(q)).sum(0) / mask.sum(0).clamp(min=1)
            cvec += torch.where(mask.any(0), torch.log(target.clamp(min=1e-9) / mean.clamp(min=1e-9)), torch.zeros_like(cvec))
            cvec -= cvec[mask.any(0)].mean()
    else:
        gold = data["gold"]; pos = gold > 0
        cvec.requires_grad_(True)
        with torch.enable_grad():
            opt = torch.optim.Adam([cvec], lr=0.05)
            for _ in range(steps):
                lq = torch.log_softmax((log_q[pos] + cvec).masked_fill(~mask[pos], float("-inf")), -1)
                loss = -lq.gather(1, (gold[pos] - 1)[:, None]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        cvec = cvec.detach()
    return cvec


class DropLast(torch.nn.Module):
    """A probe on listwise data: c carries allow_null as its last column (prepare_listwise); the probe reads h."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner; self.gid = inner.gid

    def forward(self, c, u, mask, groups, base=False):
        return self.inner(c[:, :-1], u, mask, groups, base)


def prepare_listwise(data):
    """In memory only: c = [h, allow_null] so the listwise head knows which records have a "none" slot."""
    if data is not None and data.get("kind") == "listwise" and not data.get("_prepared"):
        data["c"] = torch.cat([data["c"].float(), data["allow_null"].float()[:, None]], 1)
        data["_prepared"] = True
    return data


def load(path, args):
    """An export, prepared (prepare_listwise) and moved to --device.  A listwise export's span vectors are dropped
    unless an lw-span policy is run: the other listwise heads never read them (they are 2.5 GB at 30k records)."""
    data = prepare_listwise(torch.load(path, weights_only=False))
    if data.get("kind") == "listwise" and not any(p.startswith(("lw-span", "lw-offline-span")) for p in args.policies):
        data["u"] = torch.zeros(*data["mask"].shape, 1, dtype=torch.float16)
    for key in ("c", "u", "mask", "gold", "allow_null"):
        data[key] = data[key].to(args.device)
        if key in ("c", "u"):
            data[key] = data[key].float()  # once here, so run() does not keep a second float copy
    return data


def make_listwise(policy, data, args):
    if policy in ("lw-span-linear", "lw-span-mlp"):
        if not data.get("spans"):
            raise SystemExit(f"{policy} needs an export with --spans")
        d = data["u"].shape[-1]
        return DropLast(LinearHead(d) if policy == "lw-span-linear" else MLPHead(d))
    head = ListwiseHead(data, policy, args.lw_hidden)
    if getattr(args, "start_offset", None) is not None:
        head.start_offset = torch.load(args.start_offset, weights_only=False).float()
    if getattr(args, "slot_temperature", None) is not None:
        head.temperature = float(args.slot_temperature)
    return head


class KNNHead:
    """Non-parametric: candidate vectors seen with feedback are stored with a label (gold / not gold); a new
    candidate's score is the mean label of its k nearest stored vectors (cosine on centred vectors).  Null when
    the best score is below --knn-null.  Falls back to the judge's own head until k vectors are stored.
    The store is a preallocated buffer of --knn-capacity normalised vectors with reservoir replacement once full;
    the centring mean is estimated from the first 2,000 vectors and refreshed every 10,000 (the store is
    re-normalised then), so a decision costs one [K, N] matrix product."""

    def __init__(self, base_head, k, null_threshold, pre_proj, capacity=60000, seed=0):
        self.base = base_head; self.k = k; self.null = null_threshold; self.pre = pre_proj; self.gid = base_head.gid
        self.cap = capacity; self.n = 0; self.seen = 0; self.keys = None; self.raw = []; self.labels = torch.zeros(capacity)
        self.rng = random.Random(seed); self.mean = None

    def _vec(self, u):
        return u @ self.pre.T if self.pre is not None else u

    def _put(self, v, lab):
        if self.keys is None:
            self.keys = torch.zeros(self.cap, v.shape[-1]); self.rawkeys = torch.zeros(self.cap, v.shape[-1])
        m = len(v); before = self.seen; self.seen += m
        if self.n + m <= self.cap:  # vectorised append (the common case)
            j = torch.arange(self.n, self.n + m); self.n += m
        else:  # reservoir replacement, one slot per row
            j = torch.tensor([self.rng.randrange(before + i + 1) for i in range(m)]); keep = j < self.cap
            j, v, lab = j[keep], v[keep], lab[keep]
            if len(j) == 0:
                return
        self.rawkeys[j] = v; self.labels[j] = lab
        if self.mean is not None:
            self.keys[j] = torch.nn.functional.normalize(v - self.mean, dim=-1)
        if (self.mean is None and self.n >= 2000) or (self.mean is not None and before // 10000 != self.seen // 10000):
            self.mean = self.rawkeys[:self.n].mean(0)
            self.keys[:self.n] = torch.nn.functional.normalize(self.rawkeys[:self.n] - self.mean, dim=-1)

    def add(self, u_row, mask_row, gold, pred=None, right=None):
        v = self._vec(u_row[mask_row])
        if gold is not None:  # full feedback: every candidate labelled
            lab = torch.zeros(len(v))
            if gold > 0:
                lab[gold - 1] = 1.0
            self._put(v, lab)
        elif pred is not None and pred > 0:  # bandit: only the chosen candidate is labelled
            self._put(v[pred - 1:pred], torch.tensor([1.0 if right else 0.0]))

    def scores(self, u_row, mask_row):
        if self.mean is None or self.n < self.k:
            return None
        q = torch.nn.functional.normalize(self._vec(u_row[mask_row]) - self.mean, dim=-1)
        sim = q @ self.keys[:self.n].T
        top = sim.topk(min(self.k, self.n), dim=-1).indices
        return self.labels[:self.n][top].mean(-1)

    def eval(self): return self
    def train(self): return self
    def parameters(self): return []


def decide(out, delta):
    p_null = out["p_null"]; q = out["q"]
    best = q.argmax(-1)
    p_best = (1 - p_null) * q.gather(1, best[:, None])[:, 0]
    return torch.where(p_null >= p_best + delta, torch.zeros_like(best), best + 1), p_null, q


def to_device(values, device):
    """A small host list as a tensor on `device` without blocking the host (pinned memory, asynchronous copy)."""
    t = torch.tensor(values)
    return t if str(device) == "cpu" else t.pin_memory().to(device, non_blocking=True)


def feedback_loss(out, gold, pred, right, allow_null, mode, negative="proportional"):
    """Per-record loss.  Written with masks instead of branches on the batch (no `if mask.any()`, no `int(sum)`), so a
    training step never waits for the GPU; the rows not selected by a mask contribute exactly 0."""
    log_q, cov = out["log_q"], out["coverage_logit"]
    zero = torch.zeros_like(cov)
    if mode == "full":
        pos = gold > 0
        nll = -log_q.gather(1, (gold - 1).clamp(min=0)[:, None])[:, 0]  # candidate 0 for null rows, masked out below
        return torch.where(pos, nll, zero) + F.binary_cross_entropy_with_logits(cov, pos.float(), reduction="none") * allow_null.float()
    # bandit: only (pred, right) is known
    chose = pred > 0
    chosen = log_q.gather(1, (pred - 1).clamp(min=0)[:, None])[:, 0]
    cover = F.binary_cross_entropy_with_logits(cov, torch.ones_like(cov), reduction="none")
    loss = torch.where(chose & right, -chosen + cover, zero)  # the chosen candidate was the gold: full positive signal
    # chose a wrong candidate: a complementary label ("not this one"); nothing is known about the others or about null.
    #   proportional  -log(1 - q_y): its gradient is that of cross-entropy to the target q_j / (1 - q_y), j != y, i.e. the
    #                 removed mass goes to the other candidates in proportion to the judge's current preferences
    #   uniform-mass  target q_j + q_y / (K-1), j != y: the removed mass is spread evenly, the rest of q is kept
    #   flat          target 1 / (K-1), j != y: the complementary label read as "uniform over the others"
    if negative == "none":  # positive-only feedback: wrong choices never reach the buffer; no term for them
        neg = zero
    elif negative == "proportional":
        neg = -torch.log1p(-chosen.exp().clamp(max=1 - 1e-4))
    else:
        valid = torch.isfinite(log_q)
        others = valid & (torch.arange(log_q.shape[1], device=log_q.device)[None, :] != (pred - 1).clamp(min=0)[:, None])
        k_other = others.sum(-1, keepdim=True).clamp(min=1)
        with torch.no_grad():
            if negative == "uniform-mass":
                target = torch.where(others, out["q"] + chosen.exp()[:, None] / k_other, torch.zeros_like(out["q"]))
            elif negative == "flat":
                target = torch.where(others, 1.0 / k_other, torch.zeros_like(out["q"]))
            else:
                raise ValueError(f"unknown --bandit-negative {negative}")
        neg = -(target * torch.where(valid, log_q, torch.zeros_like(log_q))).sum(-1)
    loss = loss + torch.where(chose & ~right, neg, zero)
    loss = loss + torch.where(~chose & ~right, cover, zero)  # should not have abstained: there was a gold candidate
    loss = loss + torch.where(~chose & right, F.binary_cross_entropy_with_logits(cov, zero, reduction="none"), zero)
    return loss


def evaluate(head, data, delta, groups_override=None):
    """Accuracy of the current head on a whole exported file (the held-out split), no learning."""
    c, u, mask, gold = data["c"].float(), data["u"].float(), data["mask"], data["gold"]
    groups = groups_override or data["group"]
    head.eval(); right = 0
    with torch.no_grad():
        for s in range(0, len(gold), 128):
            g = [groups[j] for j in range(s, min(s + 128, len(gold)))]
            g = [x if x in head.gid else next(iter(head.gid)) for x in g]  # unseen group -> any (bias policy only)
            out = head(c[s:s + 128], u[s:s + 128], mask[s:s + 128], g)
            p, _, _ = decide(out, delta)
            right += int((p == gold[s:s + 128]).sum())
    return right / len(gold)


def order_check(head, heldout, args, delta):
    out = {}
    if heldout is None:
        return out
    rev = getattr(args, "heldout_rev", None)
    if rev is not None:
        flips, acc = flip_rate(head, heldout, rev, delta)
        out.update({"flip_rate": flips, "heldout_reversed": acc})
    perm_sets = getattr(args, "heldout_perm_sets", None)
    if perm_sets:  # --heldout-perms: the decision in each random order against the one in the original order
        a = predictions(head, heldout, delta); alts = []
        for P in perm_sets:
            if P["ids"] != heldout["ids"]:
                raise SystemExit("--heldout-perms must hold the records of --heldout")
            alts.append(predictions(head, P, delta))
        rates = [sum(x != y for x, y in zip(a, b)) / len(a) for b in alts]
        every = alts + ([predictions(head, rev, delta)] if rev is not None else [])
        out.update({"perm_flip": sum(rates) / len(rates), "perm_flip_rates": rates,
                    "any_order_flip": sum(any(b[r] != a[r] for b in every) for r in range(len(a))) / len(a),
                    "perm_accuracy": [evaluate(head, P, delta) for P in perm_sets]})
    return out


def candidate_ranking(head, data, delta, top=3):
    """Per record: the displayed slots of the head's `top` most probable candidates (null ignored, 1-based) and the
    rank of the gold candidate among all candidates (1 = first; 0 when the gold is null)."""
    c, u, mask, gold = data["c"].float(), data["u"].float(), data["mask"], data["gold"]
    head.eval(); tops, ranks = [], []
    with torch.no_grad():
        for s in range(0, len(mask), 128):
            q = head(c[s:s + 128], u[s:s + 128], mask[s:s + 128], ["all"] * len(mask[s:s + 128]))["q"]
            q = q.masked_fill(~mask[s:s + 128], -1.0)
            tops += (q.topk(min(top, q.shape[1]), -1).indices + 1).tolist()
            g = gold[s:s + 128]
            qg = q.gather(1, (g - 1).clamp(min=0)[:, None])
            ranks += torch.where(g > 0, (q > qg).sum(1) + 1, torch.zeros_like(g)).tolist()
    return tops, ranks


def displayed_predictions(head, data, delta):
    """The head's decision per record as a displayed slot (0 = null, j = the j-th listed candidate)."""
    c, u, mask = data["c"].float(), data["u"].float(), data["mask"]
    head.eval(); out_idx = []
    with torch.no_grad():
        for s in range(0, len(mask), 128):
            p, _, _ = decide(head(c[s:s + 128], u[s:s + 128], mask[s:s + 128], ["all"] * len(mask[s:s + 128])), delta)
            out_idx += p.tolist()
    return out_idx


def predictions(head, data, delta):
    """The head's decision per record, as an original candidate index (-1 = null) through the export's display order."""
    return [-1 if p == 0 else data["order"][r][p - 1] for r, p in enumerate(displayed_predictions(head, data, delta))]


POSITION_BINS = 4


def position_bin(slot, k):
    """Relative position of displayed slot `slot` (1-based) among k candidates, in POSITION_BINS equal bins (0 = first)."""
    return min(POSITION_BINS - 1, (slot - 1) * POSITION_BINS // k)


def position_profile(slots, golds, ks):
    """Share of chosen candidates and of gold candidates per relative-position bin (records where both are a candidate),
    and the total-variation distance between the two: how far the judge's choices lean on position beyond the data."""
    chosen, gold = [0] * POSITION_BINS, [0] * POSITION_BINS
    for p, g, k in zip(slots, golds, ks):
        if p > 0 and g > 0:
            chosen[position_bin(p, k)] += 1; gold[position_bin(g, k)] += 1
    n = max(sum(chosen), 1)
    chosen = [x / n for x in chosen]; gold = [x / n for x in gold]
    return {"chosen": chosen, "gold": gold, "tv": 0.5 * sum(abs(a - b) for a, b in zip(chosen, gold))}


def diagnose(head, heldout, args, delta):
    """Held-out position profile of the current head and, with --heldout-reversed, its flip rate."""
    slots = displayed_predictions(head, heldout, delta)
    out = {"position": position_profile(slots, heldout["gold"].tolist(), heldout["mask"].sum(1).tolist())}
    if getattr(args, "heldout_rev", None) is not None and "order" in heldout:
        a = [-1 if p == 0 else heldout["order"][r][p - 1] for r, p in enumerate(slots)]
        b = predictions(head, args.heldout_rev, delta)
        out["flip"] = sum(x != y for x, y in zip(a, b)) / len(a)
    return out


def flip_rate(head, forward, reverse, delta):
    """Share of held-out records whose decision changes when the candidates are listed in reverse, and the accuracy
    in the reversed order (listwise exports: scripts/export_listwise_inputs.py --order reverse)."""
    if forward["ids"] != reverse["ids"]:
        raise SystemExit("--heldout-reversed must hold the records of --heldout")
    a, b = predictions(head, forward, delta), predictions(head, reverse, delta)
    return sum(x != y for x, y in zip(a, b)) / len(a), evaluate(head, reverse, delta)


def evaluate_knn(knn, data):
    """Batched: all candidates of 256 records against the store in one matrix product."""
    u, mask, gold = data["u"].float(), data["mask"], data["gold"]
    if knn.mean is None or knn.n < knn.k:
        return float((gold == 0).float().mean())  # the fallback head is the static one; approximate by abstention... use static below
    right = 0; keys = knn.keys[:knn.n]; labels = knn.labels[:knn.n]
    for s in range(0, len(gold), 256):
        ub = u[s:s + 256]; mb = mask[s:s + 256]; B, K, _ = ub.shape
        q = torch.nn.functional.normalize(knn._vec(ub.reshape(B * K, -1)) - knn.mean, dim=-1)
        sim = q @ keys.T
        sc = labels[sim.topk(min(knn.k, knn.n), dim=-1).indices].mean(-1).reshape(B, K).masked_fill(~mb, -1.0)
        best = sc.max(-1); pred = torch.where(best.values < knn.null, torch.zeros_like(best.indices), best.indices + 1)
        right += int((pred == gold[s:s + 256]).sum())
    return right / len(gold)


def run_offline(data, order, args, rng, heldout, policy="offline"):
    """Batch-trained reference for what the cached vectors support: the head (offline) or head + projections
    (offline-proj) trained on every record of the stream with gold labels, --offline-epochs epochs, weight decay
    --wd, early stopping on the --validation export (never on the held-out split): the epoch with the best
    validation accuracy is the one reported.  Without --validation the last epoch is reported.
    On a listwise export, lw-offline-<p> batch-trains the listwise policy lw-<p> the same way."""
    c, u, mask, gold, allow = data["c"].float(), data["u"].float(), data["mask"], data["gold"], data["allow_null"]
    proj = data.get("proj") if data.get("pre_projection") else None
    if policy.startswith("lw-offline-"):
        head = make_listwise("lw-" + policy[len("lw-offline-"):], data, args)
    else:
        head = Head(data["core_kwargs"], data["core_state"], "proj" if policy == "offline-proj" else "head", set(data["group"]), args.rank, proj)
    delta = 0.0 if data.get("kind") == "listwise" else args.delta0
    head.to(args.device)
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    idx_all = list(order); curve = []; best = (-1.0, None, 0)
    validation = load(args.validation, args) if args.validation else None
    for epoch in range(args.offline_epochs):
        rng.shuffle(idx_all); head.train()
        for s in range(0, len(idx_all), args.batch):
            idx = to_device(idx_all[s:s + args.batch], args.device)
            out = head(c[idx], u[idx], mask[idx], None)
            pred = gold[idx]; loss = feedback_loss(out, gold[idx], pred, torch.ones_like(idx, dtype=torch.bool), allow[idx], "full").mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        val = evaluate(head, validation, delta) if validation is not None else None
        held = evaluate(head, heldout, delta) if heldout is not None else None
        if held is not None:
            curve.append(((epoch + 1) * len(idx_all), held))
        score = val if val is not None else float(epoch)  # no validation split: the last epoch, never the held-out one
        if score > best[0]:
            best = (score, copy.deepcopy(head.state_dict()), epoch + 1)
        msg = f"    [{policy}] epoch {epoch + 1}:"
        if val is not None: msg += f" validation {100 * val:.2f}"
        if held is not None: msg += f" held-out {100 * held:.2f}"
        print(msg, flush=True)
    if best[1] is not None:
        head.load_state_dict(best[1])
    acc = evaluate(head, data, delta)  # in-sample
    final_held = evaluate(head, heldout, delta) if heldout is not None else None
    return {"accuracy": acc, "first_half": acc, "second_half": acc, "final_head_on_first_half": acc,
            "updates": best[2], "heldout_curve": curve + ([(0, final_held)] if final_held is not None else []),
            "heldout_final": final_held, "head": head, **order_check(head, heldout, args, delta)}


def run(policy, data, order, args, rng, heldout=None):
    listwise = data.get("kind") == "listwise"
    if listwise != policy.startswith("lw-"):
        raise SystemExit(f"policy {policy} does not fit a {'listwise' if listwise else 'candidate-memory'} export")
    if policy in ("offline", "offline-proj") or policy.startswith("lw-offline-"):
        return run_offline(data, order, args, rng, heldout, policy)
    n = len(order); c, u, mask, gold, allow = data["c"].float(), data["u"].float(), data["mask"], data["gold"], data["allow_null"]
    groups = data["group"]
    curve = []  # (feedbacks seen, held-out accuracy)
    proj = data.get("proj") if data.get("pre_projection") else None
    if listwise:
        head = make_listwise(policy, data, args)
    elif policy in ("linear", "linear-proj"):
        head = LinearHead(data["core_kwargs"]["dim"], proj, train_proj=policy.endswith("-proj"))
    elif policy in ("mlp", "mlp-proj"):
        head = MLPHead(data["core_kwargs"]["dim"], proj, train_proj=policy.endswith("-proj"))
    else:
        head = Head(data["core_kwargs"], data["core_state"], "static" if policy == "knn" else policy, set(groups), args.rank, proj)
    if policy == "knn" and args.device != "cpu":
        raise SystemExit("knn runs on the CPU only")
    head.to(args.device)
    knn = KNNHead(head, args.knn_k, args.knn_null, proj["option_proj"] if proj is not None else None, args.knn_capacity) if policy == "knn" else None
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr) if params else None
    episode_of = [str(i).rsplit(":", 1)[0] for i in data["ids"]]  # AndroidControl ids are episode:step
    pending = []  # decisions of the current episode, waiting for its end (feedback=episode)
    buffer = []  # (index, pred, right)
    delta_stats = torch.zeros(len(DELTAS)); delta_n = 0
    delta = 0.0 if policy.startswith(("linear", "mlp")) or listwise else args.delta0  # the released margin belongs to the judge's own head
    hits, preds = [], {}
    gold_list = gold.tolist()  # per-record bookkeeping stays on the host: no device sync per record
    k_list = mask.sum(1).tolist()
    # Position propensity of the judge's own choices, per number of candidates K: counts[K, j] of decisions that chose
    # displayed slot j+1 (Laplace prior 1).  Only the chosen slot receives bandit feedback, so the feedback is sampled by
    # this propensity; --ips weights a logged decision by (1/K) / p(slot | K), clipped, self-normalised in the loss.
    kmax = mask.shape[1]; counts = torch.ones(kmax + 1, kmax)
    window = {"chosen": [0] * POSITION_BINS, "gold": [0] * POSITION_BINS}; stream_profile = []; diag_curve = []

    def ips_weight(slot, k):
        if slot == 0 or not args.ips:
            return 1.0
        w = float(counts[k, :k].sum()) / (k * float(counts[k, slot - 1]))
        return min(max(w, 1.0 / args.ips_clip), args.ips_clip)
    # The head changes only at the update after every --every-th record, so the decisions of one block are made by
    # the same head and are computed in one batched forward (the feedback bookkeeping below stays per record).
    # delta and knn change their decision rule after every record and keep the one-record path.
    batched = policy not in ("delta", "knn"); block = {}
    # Imperfect feedback (bandit / episode): the observed outcome is flipped with probability --feedback-noise (its own
    # random stream, so the replay sampling is the same as without noise), and a decision's feedback reaches the replay
    # buffer only --feedback-delay decisions later.  The accuracy columns always score the true outcome.
    noise_rng = random.Random(1_000_003 + torch.initial_seed())
    noisy = lambda outcome: outcome != (noise_rng.random() < args.feedback_noise) if args.feedback_noise > 0 else outcome
    arriving = collections.deque()  # (decision at which the feedback arrives, buffer entry)
    # --log-train-stats: per third of the stream, on the update batches actually drawn: wrong chosen candidates, how many of
    # them have q > 1 - 1e-4 (where the clipped unlikelihood loss has no gradient), the gradient norm before clipping and
    # the norm of each optimiser step.  Accumulated on the device and read once at the end; no random draws, so the run
    # itself is unchanged.
    log_stats = getattr(args, "log_train_stats", False) and opt is not None
    if log_stats:
        dev_ = args.device if str(args.device) != "cpu" else "cpu"
        tstats = torch.zeros(3, 6, dtype=torch.float64, device=dev_)  # wrong rows, clamped, steps, grad norm sum, step norm sum, max step norm
    for t, i in enumerate(order, 1):
        if getattr(head, "training", False):  # only after an update: switching modes walks every submodule
            head.eval()
        with torch.no_grad():
            if batched:
                if t not in block:
                    end = min(n, ((t - 1) // args.every + 1) * args.every)
                    idx = torch.tensor(order[t - 1:end])
                    P, PN, Q = (x.cpu() for x in decide(head(c[idx], u[idx], mask[idx], [groups[j] for j in idx.tolist()]), delta))  # one sync per block
                    block = {t + r: (P[r:r + 1], PN[r:r + 1], Q[r:r + 1]) for r in range(len(idx))}
                pred, p_null, q = block.pop(t)
            else:
                out = head(c[i:i + 1], u[i:i + 1], mask[i:i + 1], [groups[i]])
                if policy == "delta" and delta_n >= args.min_feedback:
                    delta = DELTAS[int(delta_stats.argmax())]
                pred, p_null, q = decide(out, delta)
            if knn is not None:
                sc = knn.scores(u[i], mask[i])
                if sc is not None:
                    pred = torch.tensor([0 if float(sc.max()) < knn.null else int(sc.argmax()) + 1])
        pred = int(pred[0]); right = pred == gold_list[i]; hits.append(right); preds[i] = right
        seen = noisy(right) if args.feedback == "bandit" else right  # what the learner is told
        k_i = k_list[i]; w_i = ips_weight(pred, k_i)  # propensity at logging time, before this decision is counted
        if pred > 0:
            counts[k_i, pred - 1] += 1
            if gold_list[i] > 0:
                window["chosen"][position_bin(pred, k_i)] += 1; window["gold"][position_bin(gold_list[i], k_i)] += 1
        if args.feedback == "episode":  # the signal arrives when the episode ends: task success = every step right
            pending.append((i, pred, right, w_i))
            last = t == n or episode_of[order[t]] != episode_of[i]
            if last:
                success = noisy(all(r for _, _, r, _ in pending))
                if success or rng.random() < args.episode_failure_weight:  # failures: learned from with probability w (0 = only successes)
                    for j, pj, _, wj in pending:
                        buffer.append((j, pj, success, wj))  # every step receives the episode's outcome (noisy for right steps of a failed episode)
                        if knn is not None:
                            knn.add(u[j], mask[j], None, pj, success)
                pending = []
            if opt is not None and t % args.every == 0 and len(buffer) >= args.min_feedback:
                pass  # falls through to the update below with the buffer as it stands
        elif knn is not None:
            if args.feedback == "full":
                knn.add(u[i], mask[i], gold_list[i])
            else:
                knn.add(u[i], mask[i], None, pred, seen)
        # feedback bookkeeping
        if args.feedback == "full" or (args.feedback == "bandit" and not (pred > 0 and not seen)):
            best = int(q[0].argmax()); m = float(p_null[0] - (1 - p_null[0]) * q[0, best])
            delta_stats += (torch.where(m >= DELTA_GRID, 0, best + 1) == gold_list[i]).float()
            delta_n += 1
        # --bandit-negative none: a wrong decision is not learned from at all, a wrong abstention included (positive-only
        # bandit feedback: the same information about successes, no negative term, so no redistribution)
        skip = args.feedback == "bandit" and args.bandit_negative == "none" and not seen
        if args.feedback != "episode" and not skip:
            arriving.append((t + args.feedback_delay, (i, pred, seen, w_i)))
        while arriving and arriving[0][0] <= t:
            buffer.append(arriving.popleft()[1])
        if opt is not None and t % args.every == 0 and len(buffer) >= args.min_feedback:
            head.train()
            wrong = [b for b in buffer if not b[2]]; okay = [b for b in buffer if b[2]]
            for _ in range(args.steps):
                k = min(args.batch, len(buffer))
                if args.replay == "natural":  # the buffer's own mix of right and wrong decisions
                    sample = rng.sample(buffer, k)
                else:  # balanced: half mistakes (as many as there are), the rest right decisions
                    nw = min(len(wrong), max(1, k // 2)); sample = rng.sample(wrong, nw) + rng.sample(okay, min(len(okay), k - nw))
                idx, pr, rt = to_device([[s[0] for s in sample], [s[1] for s in sample], [int(s[2]) for s in sample]], args.device)
                rt = rt.bool()  # one host-to-device copy for the three columns
                out = head(c[idx], u[idx], mask[idx], [groups[s[0]] for s in sample])
                per = feedback_loss(out, gold[idx], pr, rt, allow[idx], "full" if args.feedback == "full" else "bandit", args.bandit_negative)
                if args.ips and args.feedback != "full":  # self-normalised inverse-propensity weighting
                    wt = to_device([s[3] for s in sample], args.device).float()
                    if args.ips_on != "both":  # weight only the right or only the wrong decisions of the batch
                        wt = torch.where(rt if args.ips_on == "right" else ~rt, wt, torch.ones_like(wt))
                    loss = (per * wt).sum() / wt.sum()
                else:
                    loss = per.mean()
                if args.trust > 0 and not policy.startswith(("linear", "mlp", "lw-span")):
                    with torch.no_grad():
                        ref = head(c[idx], u[idx], mask[idx], None, base=True)
                    kl = (ref["q"] * (torch.log(ref["q"] + 1e-9) - torch.log(out["q"] + 1e-9))).sum(-1).mean()
                    loss = loss + args.trust * kl
                if args.entropy_reg > 0:  # entropy bonus over the candidates: a generic pull towards uniform
                    ent = -torch.where(out["q"] > 0, out["q"] * out["log_q"], torch.zeros_like(out["q"])).sum(-1).mean()
                    loss = loss - args.entropy_reg * ent
                if log_stats:
                    ph = min(3 * (t - 1) // n, 2)
                    with torch.no_grad():
                        if args.feedback != "full":
                            wr = (pr > 0) & ~rt
                            qc = out["q"].gather(1, (pr - 1).clamp(min=0)[:, None])[:, 0]
                            tstats[ph, 0] += wr.sum(); tstats[ph, 1] += (wr & (qc > 1 - 1e-4)).sum()
                        before = [p.detach().clone() for p in params]
                opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                if log_stats:
                    with torch.no_grad():
                        sn = torch.sqrt(sum(((p.detach() - b0) ** 2).sum() for p, b0 in zip(params, before))).double()
                        tstats[ph, 2] += 1; tstats[ph, 3] += gn.double(); tstats[ph, 4] += sn; tstats[ph, 5] = torch.maximum(tstats[ph, 5], sn)
        if heldout is not None and (t % args.curve_every == 0 or t == n):
            curve.append((t, evaluate(head, heldout, delta) if knn is None else evaluate_knn(knn, heldout)))
            if knn is None:
                diag_curve.append((t, diagnose(head, heldout, args, delta)))
            m_ = max(sum(window["chosen"]), 1)
            stream_profile.append((t, {k_: [x / m_ for x in v] for k_, v in window.items()}))
            window = {"chosen": [0] * POSITION_BINS, "gold": [0] * POSITION_BINS}
    half = n // 2
    first, second = order[:half], order[half:]
    # forgetting: final head on the first half vs the online decisions there
    head.eval()
    with torch.no_grad():
        final_first = [preds[i] for i in first] if knn is not None else []
        for s in range(0, 0 if knn is not None else len(first), 64):
            idx = torch.tensor(first[s:s + 64])
            out = head(c[idx], u[idx], mask[idx], [groups[j] for j in idx.tolist()])
            p, _, _ = decide(out, delta)
            final_first += (p == gold[idx]).tolist()
    posthoc = {}
    if args.posthoc != "none":  # the final head with a post-hoc slot correction; the curves stay those of the raw head
        cal = Calibrated(head, fit_posthoc(head, data if args.posthoc == "prior" else args.val_data, args.posthoc))
        posthoc = {"heldout_final_raw": curve[-1][1] if curve else None, "posthoc_correction": cal.cvec.tolist(),
                   "posthoc_position_tv": diagnose(cal, heldout, args, delta)["position"]["tv"] if heldout is not None else None}
        head_final = cal
    else:
        head_final = head
    train_stats = None
    if log_stats:
        ts = tstats.cpu().tolist()
        train_stats = {"phases": [{"wrong_rows": r[0], "clamped": r[1], "steps": r[2], "grad_norm_mean": r[3] / max(r[2], 1),
                                   "step_norm_mean": r[4] / max(r[2], 1), "step_norm_max": r[5]} for r in ts]}
        w_, c_, s_ = (sum(r[j] for r in ts) for j in (0, 1, 2))
        train_stats.update({"wrong_rows": w_, "clamped": c_, "clamped_share": c_ / max(w_, 1), "steps": s_,
                            "grad_norm_mean": sum(r[3] for r in ts) / max(s_, 1), "step_norm_mean": sum(r[4] for r in ts) / max(s_, 1)})
    return {"accuracy": sum(hits) / n, "first_half": sum(preds[i] for i in first) / max(half, 1),
            **({"train_stats": train_stats} if train_stats is not None else {}),
            "second_half": sum(preds[i] for i in second) / max(n - half, 1),
            "final_head_on_first_half": sum(final_first) / max(half, 1), "updates": (n // args.every) if opt else 0,
            "heldout_curve": curve, "head": head, **order_check(head_final, heldout, args, delta),
            "heldout_final": (evaluate(head_final, heldout, delta) if posthoc else curve[-1][1]) if curve else None, **posthoc,
            "flip_curve": [(t_, d["flip"]) for t_, d in diag_curve if "flip" in d],
            "position_tv_curve": [(t_, d["position"]["tv"]) for t_, d in diag_curve],
            "heldout_position": diag_curve[-1][1]["position"] if diag_curve else None,
            "stream_position": stream_profile, "propensity": counts.tolist(),
            **({"validation_final": evaluate(head_final, args.val_data, delta)} if getattr(args, "val_data", None) is not None else {}),
            **({"heldout_slots": displayed_predictions(head_final, heldout, delta)} if args.keep_predictions and heldout is not None else {}),
            **(dict(zip(("heldout_top", "heldout_gold_rank"), candidate_ranking(head_final, heldout, delta)))
               if args.keep_ranking and heldout is not None else {}),
            **({"heldout_rev_slots": displayed_predictions(head_final, args.heldout_rev, delta)}
               if args.keep_predictions and getattr(args, "heldout_rev", None) is not None else {}),
            **({"heldout_perm_slots": [displayed_predictions(head_final, P, delta) for P in args.heldout_perm_sets]}
               if args.keep_predictions and getattr(args, "heldout_perm_sets", None) else {})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", type=Path, nargs="+", help="export_head_inputs.py files (one per split)")
    parser.add_argument("--policies", nargs="+", default=["static", "delta", "bias", "adapter", "head"])
    parser.add_argument("--feedback", choices=["full", "bandit", "episode"], default="full",
                        help="episode: one task-level outcome per episode (all steps right) delivered at its end to every step, bandit-censored")
    parser.add_argument("--feedback-noise", type=float, default=0.0,
                        help="bandit / episode: probability that the observed outcome (right / wrong, episode success) is flipped")
    parser.add_argument("--feedback-delay", type=int, default=0,
                        help="full / bandit: decisions between a decision and the arrival of its feedback in the replay buffer")
    parser.add_argument("--episode-failure-weight", type=float, default=0.0,
                        help="feedback=episode: probability of learning from a failed episode (0 = successes only, 1 = every episode)")
    parser.add_argument("--knn-k", type=int, default=20); parser.add_argument("--knn-null", type=float, default=0.15)
    parser.add_argument("--knn-capacity", type=int, default=60000, help="stored candidate vectors (reservoir replacement beyond)")
    parser.add_argument("--order", choices=["file", "grouped", "random"], default="grouped")
    parser.add_argument("--delta0", type=float, default=0.24)
    parser.add_argument("--every", type=int, default=50, help="records between head updates")
    parser.add_argument("--steps", type=int, default=20, help="SGD steps per update")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--trust", type=float, default=1.0, help="weight of the KL to the exported head (0 = off)")
    parser.add_argument("--min-feedback", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=3)  # per-seed finals are kept in the report (per_seed)
    parser.add_argument("--seed-start", type=int, default=0,
                        help="first seed: --seeds 1 --seed-start s runs seed s alone (one job per seed; scripts/merge_seed_runs.py "
                             "merges the per-seed reports into the report a --seeds n run would write)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu", help="cuda (or cuda:N) runs the heads and the data on a GPU; results match the CPU up to float rounding")
    parser.add_argument("--offline-epochs", type=int, default=5, help="epochs for the batch-trained references (offline, offline-proj)")
    parser.add_argument("--wd", type=float, default=0.0, help="weight decay for the batch-trained references")
    parser.add_argument("--validation", type=Path, default=None, help="exported validation split: early stopping for the batch-trained references")
    parser.add_argument("--heldout", type=Path, default=None, help="exported file of a held-out split: evaluate the head on it every --curve-every records")
    parser.add_argument("--curve-every", type=int, default=500)
    parser.add_argument("--heldout-reversed", type=Path, default=None,
                        help="the held-out records exported in reverse candidate order (listwise exports): reports the flip rate")
    parser.add_argument("--heldout-perms", type=Path, nargs="+", default=None,
                        help="the held-out records exported in random candidate orders (export_*listwise*.py --order random): "
                             "reports per order the share of decisions that differ from the original order (perm_flip_rates, "
                             "their mean perm_flip) and the share of records whose decision changes in any of the orders, the "
                             "reversed one included (any_order_flip); with --keep-predictions also the decisions (heldout_perm_slots)")
    parser.add_argument("--lw-hidden", type=int, default=4096, help="hidden width of the lw-mlp residual MLP")
    parser.add_argument("--ips", action="store_true",
                        help="bandit / episode feedback: weight each logged decision by the inverse of the judge's own propensity to "
                             "choose that displayed slot (per K, relative to uniform), clipped, self-normalised")
    parser.add_argument("--ips-clip", type=float, default=10.0, help="--ips weights are clipped to [1/c, c]")
    parser.add_argument("--ips-on", choices=["both", "right", "wrong"], default="both",
                        help="--ips: weight both halves of each batch, or only its right / only its wrong decisions")
    parser.add_argument("--entropy-reg", type=float, default=0.0,
                        help="weight of an entropy bonus over the candidates added to every update (a generic pull towards uniform)")
    parser.add_argument("--posthoc", choices=["none", "prior", "val"], default="none",
                        help="post-hoc slot correction of the final head: prior = label-free, mean predicted slot shares matched to "
                             "a uniform choice on the stream's inputs; val = cross-entropy on the labelled validation split. "
                             "Final held-out metrics, flip rate and kept predictions use the corrected head")
    parser.add_argument("--keep-ranking", action="store_true",
                        help="keep each seed's top-3 candidates and the gold's rank on the held-out split (runner-up analysis)")
    parser.add_argument("--keep-predictions", action="store_true",
                        help="keep each seed's final decisions on the held-out split (and its reversed twin) as displayed slots, "
                             "for paired / clustered bootstrap comparisons (scripts/bootstrap_listwise.py)")
    parser.add_argument("--replay", choices=["balanced", "natural"], default="balanced",
                        help="how update batches are drawn from the buffer: balanced (half mistakes, the default of every "
                             "run in the paper) or natural (uniformly, so right and wrong decisions in their logged proportion)")
    parser.add_argument("--slot-temperature", type=float, default=None,
                        help="divide the judge's slot readout (zero-shot and learned alike) by T, the learned slot bias added "
                             "after (as in stability_checks.py temperature-mf): the decisions and accuracy at zero shot are "
                             "unchanged, only the judge's confidence changes")
    parser.add_argument("--start-offset", type=Path, default=None,
                        help="a [K_max + 1, K_max] tensor (scripts/start_bias_intervention.py --save-offset) added to the slot "
                             "logits of the candidates of every K-candidate record, in the zero-shot and the learned listwise head "
                             "alike: a fixed change of the judge's starting point, not learned")
    parser.add_argument("--bandit-negative", choices=["proportional", "uniform-mass", "flat", "none"], default="proportional",
                        help="bandit / episode loss for a wrong chosen candidate (a complementary label): proportional = -log(1-q_y) "
                             "(removed mass follows the current preferences); uniform-mass = removed mass spread evenly; flat = uniform over the others; "
                             "none = wrong decisions, abstentions included, are not learned from (positive-only bandit feedback)")
    parser.add_argument("--log-train-stats", action="store_true",
                        help="record, per third of the stream, the wrong chosen candidates in the update batches, how many have "
                             "q > 1 - 1e-4 (clipped unlikelihood: no gradient), the gradient norm before clipping and the norm of each "
                             "optimiser step (per_seed[...]['train_stats']); the run itself is unchanged")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--save-head", type=Path, default=None, help="save the learned head (last seed) as <path>-<policy>.pt for scripts/install_online_head.py")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = {}
    heldout = load(args.heldout, args) if args.heldout else None
    args.heldout_rev = load(args.heldout_reversed, args) if args.heldout_reversed else None
    args.heldout_perm_sets = [load(p, args) for p in args.heldout_perms] if args.heldout_perms else None
    args.val_data = load(args.validation, args) if args.validation else None
    for path in args.inputs:
        data = load(path, args)
        n = len(data["ids"])
        print(f"\n== {path.name}: {n} records, {len(set(data['group']))} groups, feedback={args.feedback}, order={args.order}")
        print(f"  {'policy':<8} {'accuracy':>9} {'1st half':>9} {'2nd half':>9} {'final@1st':>10} {'updates':>8}")
        report[path.name] = {}
        for policy in args.policies:
            runs = []
            n_seeds = args.seeds if (args.order == "random" or policy not in ("static", "delta")) else 1
            for s in range(args.seed_start, args.seed_start + n_seeds):
                rng = random.Random(s); torch.manual_seed(s)
                order = list(range(n))
                if args.order == "random":
                    rng.shuffle(order)
                elif args.order == "grouped":
                    order.sort(key=lambda i: data["group"][i])
                runs.append(run(policy, data, order, args, rng, heldout))
            if args.save_head and policy != "static" and not hasattr(runs[-1]["head"], "core"):
                print(f"  --save-head: {policy} has no Iris decision core to install; not saved")
            elif args.save_head and policy != "static":
                h = runs[-1]["head"]; state = {"policy": policy, "core": h.core.state_dict(), "stream": str(path), "args": {k: str(v) for k, v in vars(args).items() if k not in ("heldout_rev", "heldout_perm_sets")}}
                if h.proj is not None:
                    state["context_proj"] = h.cproj.state_dict(); state["option_proj"] = h.oproj.state_dict()
                out = args.save_head.with_name(f"{args.save_head.stem}-{policy}{args.save_head.suffix}")
                out.parent.mkdir(parents=True, exist_ok=True); torch.save(state, out); print(f"  saved head -> {out}")
            agg = {k: sum(r[k] for r in runs) / len(runs) for k, v in runs[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            for k in runs[0]:
                if k.endswith("_curve"):
                    agg[k] = [(t, sum(r[k][i][1] for r in runs) / len(runs)) for i, (t, _) in enumerate(runs[0][k])]
            agg["heldout_position"] = runs[0].get("heldout_position"); agg["stream_position"] = runs[0].get("stream_position")
            agg["propensity"] = runs[0].get("propensity")
            agg["per_seed"] = [{k: r[k] for k in ("heldout_final", "flip_rate", "validation_final", "flip_curve", "position_tv_curve",
                                          "heldout_slots", "heldout_rev_slots", "heldout_top", "heldout_gold_rank", "train_stats",
                                          "perm_flip", "perm_flip_rates", "any_order_flip", "perm_accuracy", "heldout_perm_slots")
                                if r.get(k) is not None} for r in runs]
            line = (f"  {policy:<8} {100 * agg['accuracy']:9.2f} {100 * agg['first_half']:9.2f} {100 * agg['second_half']:9.2f} "
                    f"{100 * agg['final_head_on_first_half']:10.2f} {agg['updates']:8.0f}")
            if agg["heldout_curve"]:
                line += "   held-out: " + " ".join(f"{t}:{100 * a:.1f}" for t, a in agg["heldout_curve"])
            if "flip_rate" in agg:
                line += f"   flip {100 * agg['flip_rate']:.1f}% (reversed order {100 * agg['heldout_reversed']:.1f})"
            if "perm_flip" in agg:
                line += f"   random orders: flip {100 * agg['perm_flip']:.1f}%, any order {100 * agg['any_order_flip']:.1f}%"
            if "heldout_final_raw" in agg:
                line += f"   post-hoc ({args.posthoc}): held-out {100 * agg['heldout_final']:.1f} (raw {100 * agg['heldout_final_raw']:.1f}), position TV {agg['posthoc_position_tv']:.3f}"
            if agg.get("flip_curve"):
                line += "   flips: " + " ".join(f"{t}:{100 * a:.1f}" for t, a in agg["flip_curve"])
            if agg.get("position_tv_curve"):
                line += "   position TV: " + " ".join(f"{t}:{a:.3f}" for t, a in agg["position_tv_curve"])
            print(line)
            report[path.name][policy] = agg
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items() if k not in ("heldout_rev", "heldout_perm_sets")}, "results": report}, indent=1))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
