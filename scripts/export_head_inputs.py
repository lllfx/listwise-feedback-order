"""Export the decision head's inputs for every record of a split, so the head can be trained offline on a CPU
(deployment-time learning from feedback: scripts/simulate_online_head.py).

    python3 scripts/export_head_inputs.py <iris-checkpoint> data/iris/mind2web/test_website.jsonl \\
        --media-root data/iris/mind2web --out results/head_inputs/distill-test_website.pt --group website

Saves, per record: the state vector c (after context_proj), the option vectors u (after option_proj, what the
core reads), the option mask, the gold index (0 = null), allow_null, the group field, and the head's own
probabilities at export time (sanity check for the offline re-implementation).  Also saves the core's
constructor arguments and state dict, so the simulator rebuilds the exact head without the backbone.

With --token-layers (state-conditioned checkpoints), also saves every candidate's token states at those decoder
layers, for probing token-level readouts on frozen features (scripts/probe_token_readout.py):

    python3 scripts/export_head_inputs.py <iris-checkpoint> data/iris/mind2web/train.jsonl \
        --media-root data/iris/mind2web --out results/token_features/train.pt --token-layers 15,31

The states are the raw residual stream after each layer (hidden size, before the final norm and option_proj), so
a probe can learn its own map for an intermediate layer; option_proj and the final norm are saved with them, and
for the last layer final_norm + option_proj of the last token reproduces u.  They are streamed to
`<out>.L<l>.f16` (row-major [tokens, hidden], fp16; read with numpy.memmap), indexed by `token_offsets`
[candidates + 1] and `token_owner` [candidates, 2] = (record, candidate index) in the .pt, which also holds the
pooled hidden states `c_hidden` [records, hidden] and `u_hidden` [records, K, hidden] (fp16).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("data", type=Path)
    parser.add_argument("--media-root", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group", default="website", help="record field saved as the deployment group")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--records", type=int, default=0, help="0 = all")
    parser.add_argument("--shard", default="0/1", help="i/n: export records i, i+n, i+2n, ... (one process per GPU); merge with --merge")
    parser.add_argument("--merge", action="store_true", help="concatenate <out>.shard*-of-* files into <out> (no GPU)")
    parser.add_argument("--token-layers", default="",
                        help="comma-separated decoder layers whose candidate token states are saved too (e.g. 15,31)")
    parser.add_argument("--pre-projection", action="store_true",
                        help="export the backbone's pooled hidden states (before context_proj / option_proj) and the projection "
                             "weights, so the projections can be trained offline too (simulate_online_head.py --policies proj)")
    args = parser.parse_args()

    import torch
    if args.merge:
        parts = sorted(args.out.parent.glob(args.out.name + ".shard*-of-*"), key=lambda q: int(q.name.rsplit(".shard", 1)[1].split("-of-")[0]))
        if not parts:
            raise SystemExit(f"no shard files next to {args.out}")
        shards = [torch.load(q, weights_only=False) for q in parts]
        n = len(parts); order = []
        for i, sh in enumerate(shards):
            order += list(range(i, i + n * len(sh["ids"]), n))  # record index of every row of shard i
        rank = sorted(range(len(order)), key=order.__getitem__)
        kmax = max(sh["u"].shape[1] for sh in shards)
        def pad(t, width):
            return t if t.shape[1] == width else torch.cat([t, torch.zeros(t.shape[0], width - t.shape[1], *t.shape[2:], dtype=t.dtype)], 1)
        merged = dict(shards[0]); merged.pop("shard", None)
        for key in ("ids", "group"):
            merged[key] = [v for sh in shards for v in sh[key]]; merged[key] = [merged[key][i] for i in rank]
        for key in ("c", "gold", "allow_null"):
            merged[key] = torch.cat([sh[key] for sh in shards])[rank]
        for key, width in (("u", kmax), ("mask", kmax), ("probs", kmax + 1)):
            merged[key] = torch.cat([pad(sh[key], width) for sh in shards])[rank]
        torch.save(merged, args.out)
        print(f"wrote {args.out}: {len(merged['ids'])} records from {n} shards, u {tuple(merged['u'].shape)}")
        return
    from iris import Iris
    from iris.finetune import TrainingCollator, normalize_record
    from iris_head_io import candidate_vectors, decide

    device = torch.device("cuda")
    raw = [json.loads(l) for l in args.data.open(encoding="utf-8") if l.strip()]
    if args.records:
        raw = raw[: args.records]
    shard, shards = map(int, args.shard.split("/"))
    out_path = args.out if shards == 1 else args.out.with_name(f"{args.out.name}.shard{shard}-of-{shards}")
    raw = raw[shard::shards]
    records = [normalize_record(r) for r in raw]
    wrapper = Iris.from_pretrained(args.checkpoint, device="cuda", merge_lora=True, cache="none")
    model = wrapper.model.eval()
    if model.mixer is not None or model.late is not None or model.multi is not None:
        raise SystemExit("export supports the plain (last-token) head only")
    token_layers = [int(x) for x in args.token_layers.split(",") if x.strip()]
    if token_layers and (model.conditioning != "state" or args.pre_projection or shards != 1):
        raise SystemExit("--token-layers needs a state-conditioned checkpoint, no --pre-projection and no sharding")
    if token_layers:
        out_path.parent.mkdir(parents=True, exist_ok=True)   # the token files are written from the first batch on
    token_files = {l: open(f"{out_path}.L{l}.f16", "wb") for l in token_layers}
    token_offsets, token_owner, c_hidden, u_hidden = [0], [], [], []
    collator = TrainingCollator(model.batcher, 4096, 1024, "truncate", 64, 12288, args.media_root,
                                candidate_conditioning=model.conditioning,
                                align_chunks_to_rows=getattr(model, "encoder_interaction", None) is not None)
    proj = {"context_proj": model.context_proj.weight.detach().float().cpu(), "option_proj": model.option_proj.weight.detach().float().cpu()}
    if args.pre_projection:
        # swap the projections for identities: the "vectors" that come out are then the pooled hidden states
        hidden = model.option_proj.in_features
        eye = torch.nn.Linear(hidden, hidden, bias=False).to(device=device, dtype=model.option_proj.weight.dtype)
        with torch.no_grad():
            eye.weight.copy_(torch.eye(hidden))
        model.option_proj = eye; model.context_proj = eye
    cs, us, masks, golds, nulls, probs_all = [], [], [], [], [], []
    kmax = max(len(r.options) for r in records)
    for start in range(0, len(records), args.batch_size):
        chunk = records[start:start + args.batch_size]
        if token_layers:
            c, u, mask, target, tokens, pooled = conditioned_vectors_with_tokens(model, collator(chunk), device,
                                                                                 token_layers)
            for (record, k), per_layer in tokens:
                for l in token_layers:
                    token_files[l].write(per_layer[l].numpy().tobytes())
                token_offsets.append(token_offsets[-1] + per_layer[token_layers[0]].shape[0])
                token_owner.append((start + record, k))
            c_hidden.append(pooled[0])
            u_pad = torch.zeros(pooled[1].shape[0], kmax, pooled[1].shape[-1], dtype=pooled[1].dtype)
            u_pad[:, :pooled[1].shape[1]] = pooled[1]
            u_hidden.append(u_pad)
        else:
            c, u, mask, target = candidate_vectors(model, collator(chunk), device)
        if args.pre_projection:  # the head's probabilities, for the sanity check, from the projected vectors
            cp = c.to(proj["context_proj"].dtype) @ proj["context_proj"].to(device).T
            up = u.to(proj["option_proj"].dtype) @ proj["option_proj"].to(device).T
            q, p_null, _ = decide(model, cp, up, mask)
        else:
            q, p_null, _ = decide(model, c, u, mask)
        b, k, d = u.shape
        pad = torch.zeros(b, kmax, d, device=u.device); pad[:, :k] = u
        mpad = torch.zeros(b, kmax, dtype=torch.bool, device=u.device); mpad[:, :k] = mask
        qpad = torch.zeros(b, kmax, device=u.device); qpad[:, :k] = q
        cs.append(c.cpu().half()); us.append(pad.cpu().half()); masks.append(mpad.cpu())
        for i, rec in enumerate(chunk):
            golds.append(0 if rec.target_probs[0] >= 0.5 else int(max(range(1, len(rec.target_probs)), key=rec.target_probs.__getitem__)))
            nulls.append(bool(rec.allow_null))
        probs_all.append(torch.cat([p_null[:, None], (1 - p_null)[:, None] * qpad], dim=1).cpu())
        if (start // args.batch_size) % 25 == 0:
            print(f"  {start + b}/{len(records)}", flush=True)
    for f in (token_files.values() if token_layers else ()):
        f.close()
    cfg = model.model_cfg
    core_kwargs = dict(dim=int(cfg.projection_dim), depth=cfg.decision_depth, num_heads=cfg.decision_num_heads,
                       ffn_ratio=cfg.decision_ffn_ratio, tau_set_init=cfg.tau_set_init, tau_dec_init=cfg.tau_dec_init,
                       tau_cov_init=cfg.tau_cov_init, alpha_over_tau_init=cfg.alpha_over_tau_init,
                       coverage_bias_init=cfg.coverage_bias_init, min_temperature=cfg.min_temperature,
                       dropout=cfg.decision_dropout, zero_init_ffn=cfg.decision_zero_init_ffn,
                       normalize_initial_state=cfg.normalize_state, final_norm=cfg.decision_final_norm,
                       memory_slots=1, multi_vector_version=cfg.multi_vector_version)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"shard": args.shard, "ids": [r.get("id") for r in raw], "group": [str(r.get(args.group, "all")) for r in raw],
                "c": torch.cat(cs), "u": torch.cat(us), "mask": torch.cat(masks), "gold": torch.tensor(golds),
                "allow_null": torch.tensor(nulls), "probs": torch.cat(probs_all),
                "core_kwargs": core_kwargs, "core_state": {k: v.cpu() for k, v in model.core.state_dict().items()},
                "pre_projection": bool(args.pre_projection), "proj": proj,
                "checkpoint": args.checkpoint, "data": str(args.data),
                **({"token_layers": token_layers, "token_offsets": torch.tensor(token_offsets),
                    "token_owner": torch.tensor(token_owner), "hidden_size": model.option_proj.in_features,
                    "token_files": {l: f"{Path(args.out).name}.L{l}.f16" for l in token_layers},
                    "final_norm": final_norm_state(model),
                    "c_hidden": torch.cat(c_hidden), "u_hidden": torch.cat(u_hidden),
                    "truncated_option_tokens": int(getattr(collator, "truncated_option_tokens", 0) or 0)}
                   if token_layers else {})},
               out_path)
    print(f"wrote {out_path}: {len(raw)} records, u {tuple(torch.cat(us).shape)}")


def final_norm_state(model) -> dict:
    """The language model's final RMSNorm as x * rsqrt(mean(x^2) + eps) * scale, so a probe can apply it to
    exported raw states.  Qwen3.5's norm keeps a zero-centred weight and multiplies by (1 + weight); `scale` is
    that effective factor (checked against the module on a random input)."""
    import torch
    from iris._runtime.backbone import PrefixEncoder

    norm = PrefixEncoder(model.backbone)._inner().language_model.norm
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    weight = norm.weight.detach().float()
    x = torch.randn(4, weight.shape[0], device=weight.device)
    plain = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    reference = norm(x).float()
    for scale in (1.0 + weight, weight):
        if torch.allclose(plain * scale, reference, rtol=1e-3, atol=1e-3):
            return {"scale": scale.cpu(), "eps": eps}
    raise RuntimeError("could not express the final norm as x * rsqrt(mean(x^2) + eps) * scale")


def conditioned_vectors_with_tokens(model, batch, device, layers):
    """candidate_vectors for a state-conditioned model, plus every candidate's raw token states (the residual
    stream after each layer in `layers`): c [B, d], u [B, K, d], mask, target,
    [((record, k), {layer: [tokens_k, hidden] fp16 CPU})] in candidate order, and the pooled hidden states
    (c_hidden [B, hidden], u_hidden [B, K, hidden], fp16 CPU) that context_proj / option_proj map to c and u."""
    import torch
    from iris._runtime.backbone import PrefixEncoder
    from iris.finetune import _autocast, _to_device

    encoder = PrefixEncoder(model.backbone)
    decoder = encoder._decoder_layers()
    captured = {}
    hooks = [decoder[l].register_forward_hook(lambda module, inputs, output, l=l: captured.__setitem__(
        l, output[0] if isinstance(output, tuple) else output)) for l in layers]
    batch = dict(batch); batch.pop("size", None); batch.pop("truncated", None)
    batch = _to_device(batch, device)
    counts, mask = batch["option_counts"], batch["option_mask"]
    dtype = model.option_proj.weight.dtype
    try:
        with torch.no_grad(), _autocast(device):
            prefix = model.encode_prefix(batch["state_inputs"])
            c = model.context_proj(prefix.pooled.to(model.context_proj.weight.dtype))
            rows = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
            flat, pooled_all, tokens, offset = [], [], [], 0
            for chunk in batch["option_chunks"]:
                n = chunk["input_ids"].shape[0]
                captured.clear()
                pooled, _, tmask = model.backbone.encode_with_prefix(prefix, rows[offset:offset + n], chunk,
                                                                     return_tokens=True)
                flat.append(model.option_proj(pooled.to(dtype)))
                pooled_all.append(pooled)
                lengths = tmask.long().sum(-1).tolist()
                for i in range(n):
                    tokens.append({l: captured[l][i, :lengths[i]].float().cpu().half() for l in layers})
                offset += n
            u = model._pack(torch.cat(flat, dim=0), counts, mask.shape[1])
            u_hidden = model._pack(torch.cat(pooled_all, dim=0), counts, mask.shape[1])
    finally:
        for hook in hooks:
            hook.remove()
    owners = [(b, k) for b, n in enumerate(counts.tolist()) for k in range(n)]
    return (c.float(), u.float(), mask, batch["target_probs"], list(zip(owners, tokens)),
            (prefix.pooled.float().cpu().half(), u_hidden.float().cpu().half()))

if __name__ == "__main__":
    main()
