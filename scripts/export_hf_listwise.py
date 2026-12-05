"""Export a Hugging Face chat model as a listwise letter-slot judge, in the layout of export_listwise_inputs.py, so the
simulator's lw-* policies (scripts/simulate_online_head.py) run on it unchanged.  Text candidates, or image candidates
(--media-root) for a decider image-text model (decider-12b-vision).

    CUDA_VISIBLE_DEVICES=1 python3 scripts/export_hf_listwise.py $MODELS/Mistral-7B-Instruct-v0.3 \\
        data/iris/movielens/test_idd.jsonl --out results/head_inputs/movielens-mistral/listwise-ac-test_idd.pt

Prompt (one user turn through the tokenizer's chat template, then the start of the assistant turn), the state-first
chat layout of decider (github.com/Mapika/decider, decider/prompt.py) with one question:

    Context:\\n<state>\\n\\nQuestion: <question>\\nOptions:\\n(A) <option>\\n(B) <option> ...   [chat template]   Answer: (

The answer is read at the final "(" token: the final-norm hidden state h there and the output-head rows W of the letter
tokens, slot j = the j-th listed candidate and, when the record allows null, slot K = an extra last option "None of the
above".  Logits z = W h (+ the model's final-logit softcap, stored as `softcap` and applied by the simulator), checked
against the model's own output logits at that position.  Each letter must be a single token after "Answer: (" (checked).
With image candidates (each option a crop and a label, as AndroidControl) the request is OneJev's crops-in-state request
(scripts/eval_onejev.py build_request) as decider's System One server would answer it (decider.serve_vllm, read from
github.com/Mapika/decider, checked out at --decider-src): the state text, then "\n\nCandidates:\n1: <crop> label ...",
each crop an image reference that becomes one <|image|> placeholder (decider.images.place_images); criteria "1".."k" =
"candidate j (label)" and, when the record allows null, "none" = "none of the above: no listed candidate is correct",
rendered as decider.systemone.render_question does ("name: description").  The token ids are built as
decider.prompt.build_chat builds them (ChatTemplate head, "Context:\n" + state, the question, decider's own option
rendering, wide labels beyond ten options, the template tail and "Answer: ("), the letters are decider's label tokens,
and every <|image|> is replaced by what the model's processor expands it to for that crop (boi, soft tokens, eoi).
One record per forward, as vLLM runs each row: left padding changes this model's answers.  Raw logits are stored
(decider's serving temperature is not applied).
--order reverse lists the candidates in reverse (flip rate); --order random --perm-seed S lists each record's
candidates in a random order other than the original one, drawn from (S, record id) as export_listwise_inputs.py
does (flip rate over several orders: simulate_online_head.py --heldout-perms).  Writes the export_listwise_inputs.py keys (kind="listwise",
c = h, u = a [N, K, 1] placeholder, mask, gold as a displayed index, allow_null, order, slot_logits, slot_w, slot_b).
"""
from __future__ import annotations

import argparse
import json
import random
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iris.evaluation import permute_record, read_jsonl, validate_record  # noqa: E402

NONE_TEXT = "None of the above"


def option_text(o) -> str:
    return o if isinstance(o, str) else (o.get("text") or "")


def state_text(s) -> str:
    return s if isinstance(s, str) else (s.get("text") or "")


class Prompter:
    def __init__(self, tok, kmax: int):
        self.tok = tok
        msgs = [{"role": "user", "content": "@@USER@@"}]
        kw = {"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        self.head_text, self.tail_text = text.split("@@USER@@")
        bos = tok.bos_token or ""
        if bos and self.head_text.startswith(bos):  # the BOS comes from add_special_tokens below, not twice
            self.head_text = self.head_text[len(bos):]
        self.answer = tok.encode("Answer: (", add_special_tokens=False)
        self.letters = list(string.ascii_uppercase[:kmax + 1])
        self.letter_ids = []
        for L in self.letters:
            ids = tok.encode(f"Answer: ({L}", add_special_tokens=False)
            if ids[:-1] != self.answer or len(ids) != len(self.answer) + 1:
                raise SystemExit(f"letter {L!r} is not one token after 'Answer: (' for this tokenizer")
            self.letter_ids.append(ids[-1])

    def body(self, state: str, question: str, options: list[str]) -> str:
        return f"Context:\n{state}\n\nQuestion: {question}\nOptions:" + "".join(
            f"\n({self.letters[j]}) {o}" for j, o in enumerate(options))

    def ids(self, state: str, question: str, options: list[str]) -> list[int]:
        ids = self.tok.encode(self.head_text + self.body(state, question, options) + self.tail_text, add_special_tokens=True)
        return ids + self.answer


class DeciderPrompter:
    """decider.prompt.build_chat for one question, without its option shuffle (the export lists the options itself)."""

    def __init__(self, tok, decider_src: Path, kmax: int):
        sys.path.insert(0, str(decider_src))
        from types import SimpleNamespace
        from decider.prompt import ChatTemplate, _options_ids, label_table
        self.tok, self.chat, self.options_ids, self.ns = tok, ChatTemplate(tok), _options_ids, SimpleNamespace
        self.letter_ids = label_table(tok)[1][:kmax + 1]

    def ids(self, state: str, question: str, options: list[str]) -> list[int]:
        tok, chat = self.tok, self.chat
        return (list(chat.head) + tok.encode("Context:\n" + state, add_special_tokens=False)
                + tok.encode(f"\n\nQuestion: {question}\nOptions:", add_special_tokens=False)
                + self.options_ids(tok, self.ns(options=options), range(len(options))) + chat.tail + chat.answer_ids(tok, 0, False))


def display_order(k: int, mode: str, perm_seed: int, rid: str) -> list[int]:
    """As export_listwise_inputs.display_order: original, reversed, or a random non-original permutation from
    (perm_seed, record id)."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--records", type=int, default=0)
    ap.add_argument("--order", choices=["original", "reverse", "random"], default="original")
    ap.add_argument("--perm-seed", type=int, default=0, help="--order random: seed of the per-record permutations")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--group", default="decision_type")
    ap.add_argument("--tolerance", type=float, default=0.15, help="max |logit| difference against the model's own (bf16)")
    ap.add_argument("--media-root", type=Path, default=None, help="image candidates: the directory their paths are relative to")
    ap.add_argument("--decider-src", type=Path, default=Path("third_party/decider"), help="a checkout of github.com/Mapika/decider")
    ap.add_argument("--workers", type=int, default=8,
                    help="image candidates: threads preparing the next records' inputs (crops and processor) while the GPU runs")
    args = ap.parse_args()

    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [validate_record(r) for r in read_jsonl(args.data)]
    rows = rows[:args.records] if args.records else rows
    if any(r["decision_type"] != "choice" for r in rows):
        raise SystemExit("only choice records are supported")
    images = any(not isinstance(o, str) and o.get("images") for r in rows for o in r["options"])
    if images and args.media_root is None:
        raise SystemExit("image candidates: pass --media-root")
    kmax = max(len(r["options"]) for r in rows)
    if images:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        processor = AutoProcessor.from_pretrained(args.model); tok = processor.tokenizer
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
        prompter = DeciderPrompter(tok, args.decider_src, kmax)
        image_id = tok.convert_tokens_to_ids(processor.image_token); boi = tok.convert_tokens_to_ids(processor.boi_token)
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
        prompter = Prompter(tok, kmax)
    W = model.get_output_embeddings().weight.detach()[torch.tensor(prompter.letter_ids, device="cuda")].float()  # [kmax+1, H]
    cfg = model.config
    softcap = next((float(v) for c in (cfg, getattr(cfg, "text_config", None)) if c is not None
                    for v in [getattr(c, "final_logit_softcapping", None)] if v), None)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    items = []
    for r in rows:
        k = len(r["options"]); order = display_order(k, args.order, args.perm_seed, r["id"])
        pr = permute_record(r, order)
        target = r["target_probs"]; g = max(range(len(target)), key=target.__getitem__)
        gold = 0 if g == 0 else order.index(g - 1) + 1
        if images:  # OneJev's crops-in-state request as decider renders it (module docstring)
            labels = [option_text(o) for o in pr["options"]]
            crops = [args.media_root / o["images"][0] for o in pr["options"]]
            state = state_text(r["state"]) + "\n\nCandidates:\n" + "\n".join(
                f"{j + 1}: {processor.image_token} {lab}".rstrip() for j, lab in enumerate(labels))
            opts = [f"{j + 1}: candidate {j + 1}" + (f" ({lab})" if lab else "") for j, lab in enumerate(labels)]
            opts += ["none: none of the above: no listed candidate is correct"] if r.get("allow_null") else []
            ids = prompter.ids(state, r["question"], opts)
            if ids.count(image_id) != len(crops):
                raise SystemExit(f"{r['id']}: {ids.count(image_id)} image placeholders for {len(crops)} crops")
            items.append((r, order, gold, ids, crops))
        else:
            opts = [option_text(o) for o in pr["options"]] + ([NONE_TEXT] if r.get("allow_null") else [])
            items.append((r, order, gold, prompter.ids(state_text(r["state"]), r["question"], opts)))

    H = W.shape[1]; cs, logits_all, worst = [], [], 0.0
    if images:
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        load = lambda paths: [Image.open(p).convert("RGB") for p in paths]
        # only the final-norm state at the answer position is needed: a hook on the final norm keeps it, instead of every
        # layer's states over ~5k tokens per record (output_hidden_states)
        last = {}
        model.get_decoder().norm.register_forward_hook(lambda m, i, o: last.__setitem__("h", o[:, -1]))

        def expand(ids, crops, proc):
            """Replace each <|image|> by the processor's expansion of its crop; -> the model's keyword inputs (one record)."""
            enc = proc(text=[proc.image_token * len(crops)], images=[crops], return_tensors="pt")
            e, t = enc["input_ids"][0].tolist(), enc["mm_token_type_ids"][0].tolist()
            starts = [j for j, x in enumerate(e) if x == boi] + [len(e)]
            segs = [(e[a:b], t[a:b]) for a, b in zip(starts, starts[1:])]
            if len(segs) != len(crops) or e[:starts[0]]:
                raise SystemExit("unexpected image expansion by the processor")
            full, types, k = [], [], 0
            for x in ids:
                if x == image_id:
                    full += segs[k][0]; types += segs[k][1]; k += 1
                else:
                    full.append(x); types.append(0)
            extra = {key: v for key, v in enc.items() if key not in ("input_ids", "attention_mask", "mm_token_type_ids")}
            return dict(input_ids=torch.tensor([full]), attention_mask=torch.ones(1, len(full), dtype=torch.long),
                        mm_token_type_ids=torch.tensor([types]), **extra)
        args.batch = 1  # one record per forward (module docstring)
        # The crops' loading and the processor run on the CPU, single-threaded, while the GPU waits: a pool of threads
        # prepares the next records' inputs (each thread with its own copy of the processor, whose fast tokenizer is
        # not safe to share across threads) while the GPU runs the current one.  The inputs are those of the
        # sequential loop, so the export is the same, value for value.
        import collections
        import copy
        import threading
        local = threading.local()
        main_processor = processor

        def prepare(it):
            if not hasattr(local, "processor"):
                local.processor = copy.deepcopy(main_processor)
            return expand(it[3], load(it[4]), local.processor)

        pool = ThreadPoolExecutor(args.workers); ahead = collections.deque(); queued = 0
    with torch.inference_mode():
        for s in tqdm(range(0, len(items), args.batch), unit="batch"):
            chunk = items[s:s + args.batch]
            if images:
                while queued < len(items) and queued < s + 2 * args.workers:
                    ahead.append(pool.submit(prepare, items[queued])); queued += 1
                inputs = ahead.popleft().result()
                out = model(**{k: v.cuda(non_blocking=True) for k, v in inputs.items()}, use_cache=False, logits_to_keep=1)
            else:
                T = max(len(it[3]) for it in chunk)
                ids = torch.full((len(chunk), T), pad, dtype=torch.long); att = torch.zeros_like(ids)
                for b, it in enumerate(chunk):  # left padding: the answer token is the last position of every row
                    ids[b, T - len(it[3]):] = torch.tensor(it[3]); att[b, T - len(it[3]):] = 1
                out = model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True, use_cache=False,
                            logits_to_keep=1)
            h = (last["h"] if images else out.hidden_states[-1][:, -1]).float()  # final-norm output at the answer position
            own = out.logits[:, -1].float()[:, prompter.letter_ids]
            mine = h @ W.T
            if softcap:
                mine = torch.tanh(mine / softcap) * softcap
            for b, it in enumerate(chunk):
                n = len(it[0]["options"]) + bool(it[0].get("allow_null"))
                worst = max(worst, float((mine[b, :n] - own[b, :n]).abs().max()))
                lg = torch.full((kmax + 1,), float("nan")); lg[:n] = own[b, :n].cpu(); logits_all.append(lg)
            cs.append(h.half().cpu())
    if worst > args.tolerance:
        raise SystemExit(f"recomputed letter logits differ from the model's by {worst:.4f}")
    N = len(items)
    mask = torch.zeros(N, kmax, dtype=torch.bool)
    for i, it in enumerate(items):
        mask[i, :len(it[0]["options"])] = True
    golds = torch.tensor([it[2] for it in items]); nulls = torch.tensor([bool(it[0].get("allow_null")) for it in items])
    L = torch.stack(logits_all); k_ = mask.sum(1)
    pred = [int(torch.nan_to_num(L[i, :int(k_[i]) + int(nulls[i])], nan=-1e9).argmax()) for i in range(N)]
    acc = sum((0 if p == int(k_[i]) else p + 1) == int(golds[i]) for i, p in enumerate(pred)) / N
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "listwise", "ids": [it[0]["id"] for it in items], "group": [str(it[0].get(args.group, "all")) for it in items],
                "order": [it[1] for it in items], "c": torch.cat(cs), "u": torch.zeros(N, kmax, 1, dtype=torch.float16),
                "mask": mask, "gold": golds, "allow_null": nulls, "slot_logits": L, "slot_w": W.cpu(), "slot_b": None,
                "softcap": softcap, "spans": False,
                "display_order": args.order if args.order != "random" else f"random:{args.perm_seed}", "pre_projection": False,
                "checkpoint": str(args.model), "data": str(args.data)}, args.out)
    print(f"wrote {args.out}: {N} records, letter-argmax accuracy {100 * acc:.2f}, max logit diff {worst:.4f}, softcap {softcap}")


if __name__ == "__main__":
    main()
