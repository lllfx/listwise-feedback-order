"""Learning the BACKBONE of a listwise judge online from its own decisions, with LoRA (the paper: does the effect of
bandit feedback survive when what is learned is the backbone rather than the head above it?).

    # 1. cache what the judge's own engine feeds its model: one pass of the OneJev engine per record (PYTHONPATH with
    #    the OneJev repository), recording the token ids, the position ids and the slot logits; the logits are checked
    #    against the frozen-head export of the same records (--check)
    PYTHONPATH=$ONEJEV_DIR CUDA_VISIBLE_DEVICES=1 python3 scripts/lora_online.py cache data/iris/movielens/train.jsonl \\
        --records 10000 --out results/lora/movielens/cache-train.pt
    PYTHONPATH=$ONEJEV_DIR CUDA_VISIBLE_DEVICES=1 python3 scripts/lora_online.py cache data/iris/movielens/validation.jsonl \\
        --out results/lora/movielens/cache-validation.pt
    PYTHONPATH=$ONEJEV_DIR CUDA_VISIBLE_DEVICES=1 python3 scripts/lora_online.py cache data/iris/movielens/test_idd.jsonl \\
        --users 150 --order original --out results/lora/movielens/cache-test.pt \\
        --check results/head_inputs/movielens/listwise-ac-test_idd.pt --subset-export results/head_inputs/movielens-lora
    ... the same with --order reverse --out .../cache-test-rev.pt --check .../listwise-ac-test_idd-reverse.pt

    # 2. online learning, LoRA on the language model (attention and linear-attention projections, MLP), the letter-slot
    #    readout frozen: the protocol of simulate_online_head.py (stream in file order, a decision per record by the
    #    current model, a replay buffer half of mistakes, `--steps` Adam steps every `--every` decisions, the same
    #    feedback_loss), evaluated on the cached test subset in both orders and on the validation split
    CUDA_VISIBLE_DEVICES=1 python3 scripts/lora_online.py run --cache-dir results/lora/movielens --feedback bandit \\
        --bandit-negative proportional --lr 1e-4 --seed 0 --out results/online/movielens-lora/listwise-L-bandit-lr1e-4.s0.json

The output is a simulate_online_head.py report (per-seed held-out slots in both orders), so merge_seed_runs.py and
bootstrap_listwise.py (--inputs the --subset-export directory) work on it unchanged.  Batches are right-padded and each
row is read at its last real token: the backbone has linear-attention layers, and padding after the answer position
cannot reach it.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iris.evaluation import permute_record, read_jsonl, validate_record  # noqa: E402

TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|out_proj)|mlp\.(gate_proj|up_proj|down_proj))"


# ---------------------------------------------------------------------------------------------------------- cache
def cache(args) -> None:
    import torch
    from eval_onejev import build_request
    from export_listwise_inputs import load_engine
    from qev.schema import SystemOneRequest

    rows = [validate_record(r) for r in read_jsonl(args.data)]
    rows = rows[:args.records] if args.records else rows
    if args.users:  # a seeded sample of users, every record of each, in file order
        users = sorted({r["user"] for r in rows}); keep = set(random.Random(args.seed).sample(users, args.users))
        rows = [r for r in rows if r["user"] in keep]
    engine = load_engine(args.model, "cuda:0", graphs=False)
    seen = []
    engine.model.model.register_forward_hook(
        lambda m, a, kw, out: seen.append((kw["input_ids"][0].cpu(), kw["position_ids"].cpu())), with_kwargs=True)
    out = {"ids": [], "user": [], "tokens": [], "pos": [], "n_slots": [], "k": [], "gold": [], "order": [], "allow": [],
           "logits": []}
    from tqdm import tqdm
    for row in tqdm(rows, unit="req"):
        k = len(row["options"]); order = list(range(k)) if args.order == "original" else list(range(k))[::-1]
        state, media, question = build_request(permute_record(row, order), "crops-in-state", args.data.parent)
        body = {"state": state, "model": "listwise", "questions": {"q": question}}
        if media:
            raise SystemExit("text candidates only")
        seen.clear()
        _, meta = engine.decide(SystemOneRequest.model_validate(body), debias=1, debug=True)
        if len(seen) != 1:
            raise SystemExit(f"{row['id']}: {len(seen)} model forwards for one request")
        ids, pos = seen[0]
        target = row["target_probs"]; g = max(range(len(target)), key=target.__getitem__)  # as export_listwise_inputs.py
        out["ids"].append(row["id"]); out["user"].append(row.get("user")); out["tokens"].append(ids.to(torch.int32))
        out["pos"].append(pos.to(torch.int32)); out["n_slots"].append(k + bool(row.get("allow_null"))); out["k"].append(k)
        out["gold"].append(0 if g == 0 else order.index(g - 1) + 1); out["order"].append(order)
        out["allow"].append(bool(row.get("allow_null"))); out["logits"].append(meta["diagnostics"]["q"]["slot_logits"][0])
    out.update({"slot_ids": list(engine.slot_ids), "model": args.model, "data": str(args.data), "display_order": args.order})
    if args.check:  # the engine's slot logits against the frozen-head export of the same records
        ref = torch.load(args.check, weights_only=False); pos_of = {r: i for i, r in enumerate(ref["ids"])}
        worst = max(float((torch.tensor(l) - ref["slot_logits"][pos_of[r]][:len(l)]).abs().max()) for r, l in zip(out["ids"], out["logits"]))
        print(f"max |slot logit| difference against {args.check}: {worst:.4f}")
        if worst > args.tolerance:
            raise SystemExit("the cached requests do not reproduce the export")
        if args.subset_export:  # the export restricted to these records, for bootstrap_listwise.py --inputs
            idx = [pos_of[r] for r in out["ids"]]; sub = dict(ref)
            for key in ("ids", "group", "order"):
                sub[key] = [ref[key][i] for i in idx]
            for key in ("c", "u", "mask", "gold", "allow_null", "slot_logits"):
                sub[key] = ref[key][idx]
            args.subset_export.mkdir(parents=True, exist_ok=True)
            torch.save(sub, args.subset_export / Path(args.check).name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"wrote {args.out}: {len(out['ids'])} records, mean length {sum(len(t) for t in out['tokens']) / len(out['tokens']):.0f} tokens")


# ---------------------------------------------------------------------------------------------------------- run
class Judge:
    """The Hugging Face model of the cached engine with LoRA on its language model; slot logits = final hidden state at
    the answer position times the frozen letter rows of the output head (the engine's readout)."""

    def __init__(self, model_path, slot_ids, rank, grad_ckpt):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText

        base = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16).cuda()
        base.requires_grad_(False)
        self.W = base.get_output_embeddings().weight.detach()[torch.tensor(slot_ids, device="cuda")].float()
        self.model = get_peft_model(base, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=TARGETS))
        if grad_ckpt:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.inner = self.model.base_model.model.model
        self.n_lora = sum(1 for n, _ in self.model.named_modules() if n.endswith(".lora_A"))

    def slot_logits(self, data, idx):
        import torch
        lens = [len(data["tokens"][i]) for i in idx]; L = max(lens); B = len(idx)
        ids = torch.zeros(B, L, dtype=torch.long); att = torch.zeros(B, L, dtype=torch.long)
        p0 = data["pos"][idx[0]]; pos = torch.zeros(*p0.shape[:-2], B, L, dtype=torch.long) if p0.dim() == 3 else torch.zeros(B, L, dtype=torch.long)
        for b, i in enumerate(idx):  # right padding; padded positions continue the row's last position
            n = lens[b]; ids[b, :n] = data["tokens"][i]; att[b, :n] = 1
            p = data["pos"][i].long()
            if p.dim() == 3:
                pos[:, b, :n] = p[:, 0]; pos[:, b, n:] = p[:, 0, -1:] + 1
            else:
                pos[b, :n] = p[0]; pos[b, n:] = p[0, -1] + 1
        from peft.helpers import disable_input_dtype_casting
        # fp32 adapters (Adam on small updates) inside bf16 autocast, without peft casting every activation to fp32:
        # the activations stay bf16 and only the adapter weights are cast (forward 1.64 s instead of 2.12 s, batch 32)
        with torch.autocast("cuda", dtype=torch.bfloat16), disable_input_dtype_casting(self.model):
            h = self.inner(input_ids=ids.cuda(), attention_mask=att.cuda(), position_ids=pos.cuda(), use_cache=False,
                           return_dict=True).last_hidden_state
        h = h[torch.arange(B, device="cuda"), torch.tensor(lens, device="cuda") - 1]
        return h.float() @ self.W.T


def listwise_out(z, data, idx):
    """The output contract of simulate_online_head.ListwiseHead.forward on slot logits z."""
    import torch
    K = max(data["k"][i] for i in idx)
    mask = torch.tensor([[j < data["k"][i] for j in range(K)] for i in idx], device=z.device)
    allow = torch.tensor([data["allow"][i] for i in idx], device=z.device)
    opt = z[:, :K].masked_fill(~mask, float("-inf"))
    none = z.gather(1, mask.sum(1, keepdim=True))[:, 0].masked_fill(~allow, -1e4)
    log_q = torch.log_softmax(opt, -1); q = torch.where(mask, log_q.exp(), torch.zeros_like(log_q))
    cov = torch.logsumexp(opt, -1) - none
    return {"q": q, "log_q": log_q, "coverage_logit": cov, "p_null": torch.sigmoid(-cov)}


def decisions(judge, data, batch):
    import torch
    import simulate_online_head as S
    judge.model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(data["ids"]), batch):
            idx = list(range(s, min(s + batch, len(data["ids"]))))
            out += S.decide(listwise_out(judge.slot_logits(data, idx), data, idx), 0.0)[0].tolist()
    return out


def cached_decisions(data):
    """The zero-shot decisions from the engine's own slot logits in the cache (the adapters start at zero)."""
    import torch
    import simulate_online_head as S
    idx = list(range(len(data["ids"]))); z = torch.full((len(idx), max(data["n_slots"]) + 1), -1e4)
    for i, l in enumerate(data["logits"]):
        z[i, :len(l)] = torch.tensor(l)
    return S.decide(listwise_out(z, data, idx), 0.0)[0].tolist()


def evaluate(judge, test, test_rev, batch, zero=False):
    import simulate_online_head as S
    a, r = (cached_decisions(test), cached_decisions(test_rev)) if zero else (decisions(judge, test, batch), decisions(judge, test_rev, batch))
    fa = [-1 if p == 0 else test["order"][i][p - 1] for i, p in enumerate(a)]
    fr = [-1 if p == 0 else test_rev["order"][i][p - 1] for i, p in enumerate(r)]
    return {"accuracy": sum(p == g for p, g in zip(a, test["gold"])) / len(a), "flip": sum(x != y for x, y in zip(fa, fr)) / len(a),
            "tv": S.position_profile(a, test["gold"], test["k"])["tv"], "slots": a, "rev_slots": r}


def run(args) -> None:
    import torch
    import simulate_online_head as S

    random.seed(args.seed); torch.manual_seed(args.seed); rng = random.Random(args.seed)
    load = lambda n: torch.load(args.cache_dir / f"cache-{n}.pt", weights_only=False)
    train, val, test, test_rev = load("train"), load("validation"), load("test"), load("test-rev")
    train = {k: (v[:args.records] if isinstance(v, list) and args.records else v) for k, v in train.items()}
    judge = Judge(train["model"] if Path(train["model"]).exists() else _local(train["model"]), train["slot_ids"], args.rank, args.grad_ckpt)
    params = [p for p in judge.model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    gold = torch.tensor(train["gold"], device="cuda")
    started = time.time(); log = lambda m: print(f"[{time.time() - started:7.0f}s] {m}", flush=True)
    log(f"LoRA modules {judge.n_lora}, trainable parameters {sum(p.numel() for p in params) / 1e6:.1f}M")
    zero = evaluate(judge, test, test_rev, args.eval_batch, zero=True)
    log(f"0: accuracy {100 * zero['accuracy']:.1f} flip {100 * zero['flip']:.1f} gap {zero['tv']:.3f}")
    curve = [(0, zero)]; buffer = []; hits = []; n = len(train["ids"])
    for start in range(0, n, args.every):
        block = list(range(start, min(start + args.every, n)))
        preds = []
        judge.model.eval()
        with torch.no_grad():
            for s in range(0, len(block), args.eval_batch):
                idx = block[s:s + args.eval_batch]
                preds += S.decide(listwise_out(judge.slot_logits(train, idx), train, idx), 0.0)[0].tolist()
        for i, p in zip(block, preds):
            right = p == train["gold"][i]; hits.append(right)
            if args.feedback == "full" or args.bandit_negative != "none" or right:  # right-only: wrong decisions dropped
                buffer.append((i, p, right))
        if len(buffer) >= args.min_feedback:
            judge.model.train()
            wrong = [b for b in buffer if not b[2]]; okay = [b for b in buffer if b[2]]
            for _ in range(args.steps):
                k = min(args.batch, len(buffer))
                nw = min(len(wrong), max(1, k // 2)); sample = rng.sample(wrong, nw) + rng.sample(okay, min(len(okay), k - nw))
                opt.zero_grad(set_to_none=True)
                for m in range(0, len(sample), args.micro_batch):  # gradient accumulation: the mean over the batch
                    part = sample[m:m + args.micro_batch]; idx = [s[0] for s in part]
                    out = listwise_out(judge.slot_logits(train, idx), train, idx)
                    per = S.feedback_loss(out, gold[idx], torch.tensor([s[1] for s in part], device="cuda"),
                                          torch.tensor([s[2] for s in part], device="cuda"), torch.tensor([train["allow"][i] for i in idx], device="cuda"),
                                          "full" if args.feedback == "full" else "bandit", args.bandit_negative)
                    (per.sum() / len(sample)).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        t = block[-1] + 1
        if t % args.eval_every == 0 or t == n:
            e = evaluate(judge, test, test_rev, args.eval_batch); curve.append((t, e))
            log(f"{t}: stream accuracy {100 * sum(hits) / len(hits):.1f} | held-out accuracy {100 * e['accuracy']:.1f} "
                f"flip {100 * e['flip']:.1f} gap {e['tv']:.3f}")
    final = curve[-1][1]
    v = decisions(judge, val, args.eval_batch); val_acc = sum(p == g for p, g in zip(v, val["gold"])) / len(v)
    log(f"validation accuracy {100 * val_acc:.1f}")
    seed = {"heldout_final": final["accuracy"], "flip_rate": final["flip"], "validation_final": val_acc, "accuracy": sum(hits) / n,
            "heldout_slots": final["slots"], "heldout_rev_slots": final["rev_slots"],
            "heldout_curve": [(t, e["accuracy"]) for t, e in curve], "flip_curve": [(t, e["flip"]) for t, e in curve],
            "position_tv_curve": [(t, e["tv"]) for t, e in curve]}
    agg = {k: v for k, v in seed.items() if not k.endswith("_slots")}; agg["per_seed"] = [seed]
    report = {"args": {**{k: str(v) for k, v in vars(args).items()}, "seeds": "1", "seed_start": str(args.seed)},
              "results": {"cache-train.pt": {"lora": agg}}}
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(report))
    log(f"wrote {args.out}")


def _local(model):
    from huggingface_hub import snapshot_download
    return snapshot_download(model, local_files_only=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("data", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--model", default="OmniJev/OneJev-4B")
    c.add_argument("--records", type=int, default=0)
    c.add_argument("--users", type=int, default=0, help="a seeded sample of this many users (all their records)")
    c.add_argument("--seed", type=int, default=2026)
    c.add_argument("--order", choices=["original", "reverse"], default="original")
    c.add_argument("--check", type=Path, default=None, help="the frozen-head export of the same split to compare with")
    c.add_argument("--subset-export", type=Path, default=None, help="write the --check export restricted to these records here")
    c.add_argument("--tolerance", type=float, default=0.05)
    r = sub.add_parser("run")
    r.add_argument("--cache-dir", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--feedback", choices=["full", "bandit"], default="bandit")
    r.add_argument("--bandit-negative", default="proportional", choices=["proportional", "uniform-mass", "flat", "none"])
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument("--rank", type=int, default=16)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--records", type=int, default=0, help="first N stream decisions (0 = the whole cache)")
    r.add_argument("--every", type=int, default=100)
    r.add_argument("--steps", type=int, default=20)
    r.add_argument("--batch", type=int, default=32)
    r.add_argument("--min-feedback", type=int, default=20)
    r.add_argument("--eval-every", type=int, default=2500)
    r.add_argument("--eval-batch", type=int, default=32)
    r.add_argument("--micro-batch", type=int, default=8, help="rows per forward/backward (gradients accumulated over --batch)")
    r.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less memory, about 1.7x slower)")
    args = ap.parse_args()
    cache(args) if args.cmd == "cache" else run(args)


if __name__ == "__main__":
    main()
