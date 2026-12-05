"""Export what a LISTWISE judge (OneJev, joint encoding through letter slots) exposes above its backbone, so the
deployment-time learning of scripts/simulate_online_head.py can be run on it: the listwise control for the paper.

    cd $ONEJEV_DIR && CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \\
      PYTHONPATH=$ONEJEV_DIR:scripts/conv3d_patch \\
      python3 scripts/export_listwise_inputs.py data/iris/android_control_v2/train.jsonl \\
        --media-root data/iris/android_control_v2 --model train/runs/onejev_4b_mind2web/merged \\
        --records 30000 --spans --out results/head_inputs/listwise-ac-train30k.pt

A listwise judge reads the request and every candidate in one sequence and answers with the logits of the
letter slots at the last position.  What exists above its backbone is therefore
  h        the final-norm hidden state at the decision position (one vector per request, [H])
  W, b     the output-head rows of the slot tokens ([S, H]): slot j is displayed candidate j, slot K is "none"
and that is what the `lw-*` policies of the simulator train (the slot bias, the readout, a residual MLP + readout).
With --spans the script also pools the final hidden states over each candidate's tokens (its crop's image tokens
and its label, up to the next candidate): per-candidate vectors dug out of the joint sequence, order-dependent
by construction (each has attended to the candidates listed before it).  They feed the `lw-span-*` probes, the
strongest thing a listwise judge offers to a head trained on cached vectors.  The engine always runs eagerly (no
CUDA graphs): the graph path differs from the eager one by bf16 noise (~0.06 in a logit, enough to flip near-ties),
and every split of one experiment must come from the same path.

Requests are exactly those of scripts/label_onejev.py (crops-in-state, debias=1, one branch per request), so the
slot logits are the ones OneJev answers with; each row's logits recomputed from (h, W, b) are checked against
the engine's.  --order reverse lists the candidates in reverse (for the flip rate: --heldout-reversed); --order random
--perm-seed S lists each record's candidates in a random order other than the original one, drawn from (S, record id)
(for the flip rate over several orders: simulate_online_head.py --heldout-perms).

Output: the layout of scripts/export_head_inputs.py with kind="listwise": c = h, u = span vectors (or a [N, K, 1]
placeholder), mask, gold (displayed index, 0 = null), allow_null, group, ids, order (display order per record),
slot_logits, slot_w, slot_b.  Several GPUs: --shard i/n per process, then --merge (no GPU).
"""
from __future__ import annotations

import argparse
import collections
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_onejev import build_request  # noqa: E402
from iris.evaluation import permute_record, read_jsonl, validate_record  # noqa: E402


def load_engine(model: str, device: str, graphs: bool):
    from qev.calibrate import Calibration
    from qev.mm_engine import MMDecisionEngine, local_model_dir

    path = local_model_dir(model)
    calibration = Path(path) / "calibration.json"
    return MMDecisionEngine(path, device=device, dtype="bfloat16",
                            calibration=Calibration.load(str(calibration)) if calibration.exists() else None,
                            fork_mode="auto", head_dtype="float32", media_root=None, allow_local_paths=False,
                            gpu_preprocess=True, cuda_graphs=graphs, quantize=None,
                            max_branch_tokens=32768, max_request_tokens=65536)


def display_order(k: int, mode: str, perm_seed: int, rid: str) -> list[int]:
    """Display order of a record's k candidates: original, reversed, or a random permutation other than the original
    one (k > 1), drawn from (perm_seed, record id) so that every export of one seed lists a record the same way."""
    if mode == "original":
        return list(range(k))
    if mode == "reverse":
        return list(range(k))[::-1]
    rng, order = random.Random(f"{perm_seed}:{rid}"), list(range(k))
    while k > 1:
        rng.shuffle(order)
        if order != sorted(order):
            break
    return order


def candidate_spans(ids: list[int], image_token: int, newline_ids: set[int], k: int) -> list[tuple[int, int]]:
    """Token ranges of the k candidates: run i of image tokens (candidate i's crop) and its label, up to the first
    newline after the crop (and never past the next crop), i.e. the line "<n>: <image> <label>" without its number.
    The state carries no image of its own here (AndroidControl and Mind2Web crop records), so the runs are the
    candidates in display order."""
    runs, i = [], 0
    while i < len(ids):
        if ids[i] == image_token:
            j = i
            while j < len(ids) and ids[j] == image_token:
                j += 1
            runs.append((i, j)); i = j
        else:
            i += 1
    if len(runs) != k:
        raise ValueError(f"{len(runs)} image runs for {k} candidates")
    spans = []
    for n, (start, end) in enumerate(runs):
        limit = runs[n + 1][0] if n + 1 < k else len(ids)
        while end < limit and ids[end] not in newline_ids:
            end += 1
        spans.append((start, end))
    return spans


def merge(out: Path) -> None:
    import torch

    parts = sorted(out.parent.glob(out.name + ".shard*-of-*"), key=lambda q: int(q.name.rsplit(".shard", 1)[1].split("-of-")[0]))
    if not parts:
        raise SystemExit(f"no shard files next to {out}")
    shards = [torch.load(q, weights_only=False) for q in parts]
    n = len(parts); index = []
    for i, sh in enumerate(shards):
        index += list(range(i, i + n * len(sh["ids"]), n))
    rank = sorted(range(len(index)), key=index.__getitem__)
    kmax = max(sh["mask"].shape[1] for sh in shards)

    def pad(t, width, value=0):
        if t.shape[1] == width:
            return t
        return torch.cat([t, torch.full((t.shape[0], width - t.shape[1], *t.shape[2:]), value, dtype=t.dtype)], 1)

    merged = dict(shards[0]); merged.pop("shard", None)
    for key in ("ids", "group", "order"):
        flat = [v for sh in shards for v in sh[key]]
        merged[key] = [flat[i] for i in rank]
    for key in ("c", "gold", "allow_null"):
        merged[key] = torch.cat([sh[key] for sh in shards])[rank]
    merged["mask"] = torch.cat([pad(sh["mask"], kmax, False) for sh in shards])[rank]
    merged["u"] = torch.cat([pad(sh["u"], kmax) for sh in shards])[rank]
    merged["slot_logits"] = torch.cat([pad(sh["slot_logits"], kmax + 1, float("nan")) for sh in shards])[rank]
    torch.save(merged, out)
    print(f"wrote {out}: {len(merged['ids'])} records from {n} shards, c {tuple(merged['c'].shape)}, u {tuple(merged['u'].shape)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--model", help="OneJev checkpoint directory (not needed with --merge)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--records", type=int, default=0, help="first N records (0 = all)")
    parser.add_argument("--order", choices=["original", "reverse", "random"], default="original")
    parser.add_argument("--perm-seed", type=int, default=0, help="--order random: seed of the per-record permutations")
    parser.add_argument("--spans", action="store_true", help="also export per-candidate span vectors")
    parser.add_argument("--show-spans", type=int, default=0, help="print the decoded span text of the first N records (check)")
    parser.add_argument("--group", default="decision_type", help="record field saved as the deployment group")
    parser.add_argument("--shard", default="0/1", help="i/n: export records i, i+n, ...; merge with --merge")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tolerance", type=float, default=0.05, help="max |logit| difference against the engine's")
    args = parser.parse_args()

    if args.merge:
        merge(args.out)
        return
    if not args.model:
        parser.error("--model is required unless --merge")
    import torch
    from qev.schema import SystemOneRequest

    rows = [validate_record(r) for r in read_jsonl(args.data)]
    rows = rows[:args.records] if args.records else rows
    if any(r["decision_type"] != "choice" for r in rows):
        raise SystemExit("only choice records are supported")
    shard, shards = map(int, args.shard.split("/"))
    out_path = args.out if shards == 1 else args.out.with_name(f"{args.out.name}.shard{shard}-of-{shards}")
    rows = rows[shard::shards]

    engine = load_engine(args.model, args.device, graphs=False)
    if max(len(r["options"]) + bool(r.get("allow_null")) for r in rows) > engine.max_slots:
        raise SystemExit(f"a record needs more than the engine's {engine.max_slots} slots (it would be chunked)")
    captured: dict = {}
    readout = engine._readout_rows

    def capture_readout(hidden, n_slots):
        captured.setdefault("hidden", []).append(hidden.detach().float().cpu())
        return readout(hidden, n_slots)
    engine._readout_rows = capture_readout
    if args.spans:
        image_token = engine.model.config.image_token_id
        tok = engine.processor.tokenizer if hasattr(engine, "processor") else engine.tokenizer
        newline_ids = {i for t, i in tok.get_vocab().items() if "\n" in tok.convert_tokens_to_string([t])}

        def capture_sequence(module, args_, kwargs, output):
            captured["ids"] = kwargs["input_ids"][0].tolist() if kwargs.get("input_ids") is not None else None
            captured["sequence"] = output.last_hidden_state[0].detach()
        engine.model.model.register_forward_hook(capture_sequence, with_kwargs=True)
    slot_w = engine._slot_w.float().cpu()
    slot_b = None if engine._slot_b is None else engine._slot_b.float().cpu()

    def request(row):
        k = len(row["options"])
        order = display_order(k, args.order, args.perm_seed, row["id"])
        state, media, question = build_request(permute_record(row, order), "crops-in-state", args.media_root)
        body = {"state": state, "model": "listwise", "questions": {"q": question}}
        if media:
            body["media"] = media
        return row, order, SystemOneRequest.model_validate(body)

    def prefetched(pool, window=8):
        queue = collections.deque()
        for row in rows:
            queue.append(pool.submit(request, row))
            if len(queue) >= window:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()

    from tqdm import tqdm
    kmax = max(len(r["options"]) for r in rows)
    H = slot_w.shape[1]
    cs, us, masks, golds, nulls, orders, logits_all = [], [], [], [], [], [], []
    worst = 0.0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for row, order, req in tqdm(prefetched(pool), total=len(rows), unit="req"):
            captured.clear()
            response, meta = engine.decide(req, debias=1, debug=True)
            if len(captured.get("hidden", [])) != 1 or captured["hidden"][0].shape[0] != 1:
                raise RuntimeError(f"{row['id']}: expected one decision row, got {[h.shape for h in captured.get('hidden', [])]}")
            h = captured["hidden"][0][0]
            k = len(row["options"]); n_slots = k + bool(row.get("allow_null"))
            engine_logits = torch.tensor(meta["diagnostics"]["q"]["slot_logits"][0])
            mine = h @ slot_w[:n_slots].T + (slot_b[:n_slots] if slot_b is not None else 0)
            worst = max(worst, float((mine - engine_logits).abs().max()))
            if worst > args.tolerance:
                raise RuntimeError(f"{row['id']}: recomputed slot logits differ from the engine's by {worst:.4f}")
            u = torch.zeros(kmax, H if args.spans else 1)
            if args.spans:
                seq, ids = captured["sequence"], captured["ids"]
                for n, (a, b) in enumerate(candidate_spans(ids, image_token, newline_ids, k)):
                    u[n] = seq[a:b].float().mean(0).cpu()
                    if len(cs) < args.show_spans:
                        text = tok.decode([t for t in ids[a:b] if t != image_token])
                        print(f"  {row['id']} slot {n}: {b - a} tokens, {sum(t == image_token for t in ids[a:b])} image | {text!r}")
            mask = torch.zeros(kmax, dtype=torch.bool); mask[:k] = True
            target = row["target_probs"]
            g = max(range(len(target)), key=target.__getitem__)  # 0 = null, else original index + 1
            gold = 0 if g == 0 else order.index(g - 1) + 1  # displayed index
            lg = torch.full((kmax + 1,), float("nan")); lg[:n_slots] = engine_logits
            cs.append(h.half()); us.append(u.half()); masks.append(mask); golds.append(gold)
            nulls.append(bool(row.get("allow_null"))); orders.append(order); logits_all.append(lg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "listwise", "shard": args.shard, "ids": [r["id"] for r in rows],
                "group": [str(r.get(args.group, "all")) for r in rows], "order": orders,
                "c": torch.stack(cs), "u": torch.stack(us), "mask": torch.stack(masks), "gold": torch.tensor(golds),
                "allow_null": torch.tensor(nulls), "slot_logits": torch.stack(logits_all),
                "slot_w": slot_w, "slot_b": slot_b, "spans": bool(args.spans),
                "display_order": args.order if args.order != "random" else f"random:{args.perm_seed}",
                "pre_projection": False, "checkpoint": args.model, "data": str(args.data)}, out_path)
    accuracy = sum(int(torch.nan_to_num(l[:int(m.sum()) + int(a)], nan=-1e9).argmax()) == (g - 1 if g else int(m.sum()))
                   for l, m, a, g in zip(logits_all, masks, nulls, golds)) / len(golds)
    print(f"wrote {out_path}: {len(rows)} records, slot-argmax accuracy {100 * accuracy:.2f}, max logit diff {worst:.4f}")


if __name__ == "__main__":
    main()
