"""Evaluate a OneJev (qev) server on Iris JSONL with the same order protocol as iris-evaluate.

    # in the OneJev repo:  qev serve --model OmniJev/OneJev-4B --port 8000
    python scripts/eval_onejev.py data/iris/mind2web/test_task.jsonl --media-root data/iris/mind2web \
        --output results/onejev/test_task --permutations 3 --mode crops-in-state

OneJev cannot take image candidates, so two modes place the information where it can see it:
  crops-in-state   the state lists every candidate as "<n>: <image:n> <label>" and the question's
                   criteria are the candidate numbers.  This is joint encoding of visual candidates
                   through letter slots: the only way a letter-slot model can look at the crops.
  labels-only      candidates are their text labels; the page screenshot (state_images) if present
                   goes into the state.  Text candidates with a multimodal state, OneJev's native setting.
Null: OneJev has no null output; with allow_null a "none" criterion is appended ("none of the above").

Writes predictions.json / summary.json in the layout scripts/progress.py and the paper tables expect:
per (record, order) a row with accuracy, predicted_index (1-based, 0 = null), variant, order.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iris.evaluation import atomic_json, permutations, permute_record, validate_record  # noqa: E402


_URIS: dict[tuple[Path, int], str] = {}
_URIS_LOCK = __import__("threading").Lock()


def data_uri(path: Path, max_side: int = 448) -> str:
    """Base64 PNG of the image, memoised per path: the same crop appears in every order of a record
    (and across steps of a task), and re-encoding PNGs dominated the client.  An RGB PNG that already
    fits the side limit is sent byte-for-byte."""
    import base64
    import io
    from PIL import Image

    key = (path, max_side)
    with _URIS_LOCK:
        hit = _URIS.get(key)
    if hit is not None:
        return hit
    with Image.open(path) as im:
        if im.format == "PNG" and im.mode == "RGB" and max(im.size) <= max_side:
            data = path.read_bytes()
        else:
            im = im.convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            im.save(buf, format="PNG", compress_level=1)
            data = buf.getvalue()
    uri = "data:image/png;base64," + base64.b64encode(data).decode()
    with _URIS_LOCK:
        if len(_URIS) > 20000:
            _URIS.clear()
        _URIS[key] = uri
    return uri


def option_text(option) -> str:
    return option if isinstance(option, str) else (option.get("text") or "")


def option_image(option):
    return None if isinstance(option, str) else ((option.get("images") or [None])[0])


def build_request(row: dict, mode: str, root: Path) -> tuple[str, list[dict], dict]:
    media: list[dict] = []
    lines = []
    state_text = row["state"] if isinstance(row["state"], str) else row["state"].get("text", "")
    state_images = [] if isinstance(row["state"], str) else list(row["state"].get("images") or [])
    # the page screenshot, if the record carries one
    if state_images and mode in ("labels-only", "crops-in-state"):
        # rewrite the state's own placeholders to the running media index
        for ref in state_images:  # the state's own <image:n> already number these 1..m
            media.append({"type": "image", "data": data_uri(root / ref, max_side=1024)})
    criteria = {}
    for i, option in enumerate(row["options"]):
        label = option_text(option)
        if mode == "crops-in-state" and option_image(option):
            media.append({"type": "image", "data": data_uri(root / option_image(option))})
            lines.append(f"{i + 1}: <image:{len(media)}> {label}".rstrip())
            criteria[str(i + 1)] = f"candidate {i + 1}" + (f" ({label})" if label else "")
        else:
            criteria[str(i + 1)] = label or f"candidate {i + 1}"
    if lines:
        state_text = state_text + "\n\nCandidates:\n" + "\n".join(lines)
    if row.get("allow_null"):
        criteria["none"] = "none of the above: no listed candidate is correct"
    question = {"type": "choice", "instructions": row["question"], "criteria": criteria}
    return state_text, media, question


def canonical_probabilities(probs: dict, order) -> tuple[list[float], int]:
    """OneJev's answer probabilities (keyed "1".."k" in displayed order, plus "none") as [null, option 0..k-1]
    in the record's original order, and the original index (1-based, 0 = null) of the displayed argmax."""
    k = len(order)
    displayed = [float(probs.get("none", 0.0))] + [float(probs.get(str(i + 1), 0.0)) for i in range(k)]
    selected = max(range(len(displayed)), key=displayed.__getitem__)
    canonical = [displayed[0]] + [0.0] * k
    for display, original in enumerate(order):
        canonical[original + 1] = displayed[display + 1]
    return canonical, 0 if selected == 0 else order[selected - 1] + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", default="jev-latest")
    parser.add_argument("--mode", choices=["crops-in-state", "labels-only"], default="crops-in-state")
    parser.add_argument("--permutations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=4, help="requests in flight at once")
    args = parser.parse_args()

    import urllib.request

    def post(body: dict) -> dict:
        req = urllib.request.Request(args.base_url.rstrip("/") + "/v1/systemone", data=json.dumps(body).encode(),
                                     method="POST", headers={"Content-Type": "application/json",
                                                             "Authorization": "Bearer local"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read())

    rows = [validate_record(json.loads(l)) for l in args.data.open(encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r["decision_type"] == "choice"]
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    pred_path = args.output / "predictions.json"
    saved = json.loads(pred_path.read_text()) if pred_path.exists() else []
    done = {(r["id"], r["variant"]) for r in saved}
    atomic_json(args.output / "protocol.json", {"model": args.model, "mode": args.mode, "base_url": args.base_url,
                                                "random_permutations": args.permutations, "seed": args.seed,
                                                "null": "appended 'none' criterion when allow_null"})
    pending = []
    for row in rows:
        orders = permutations(len(row["options"]), args.permutations, args.seed)
        for variant, order in enumerate(orders):
            if (row["id"], variant) not in done:
                pending.append((row, variant, order))

    def run(task):
        row, variant, order = task
        item = permute_record(row, order)
        state, media, question = build_request(item, args.mode, args.media_root)
        body = {"state": state, "model": args.model, "questions": {"q": question}}
        if media:
            body["media"] = media
        started = time.perf_counter()
        answer = post(body)["answers"]["q"]
        elapsed = (time.perf_counter() - started) * 1000
        canonical, canonical_selected = canonical_probabilities(answer["probabilities"], order)
        target = row["target_probs"]
        gold = max(range(len(target)), key=target.__getitem__)
        return {"id": row["id"], "variant": variant, "order": list(order), "decision_type": "choice",
                "predicted_index": canonical_selected, "accuracy": float(canonical_selected == gold),
                "probabilities": canonical, "confidence": answer.get("confidence"),
                "request_ms": elapsed, "prompt_tokens": answer.get("usage", {}).get("input_tokens")}

    from concurrent.futures import ThreadPoolExecutor
    from tqdm import tqdm
    last_saved = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        # executor.map keeps submission order, so predictions.json stays in (record, order) order
        for result in tqdm(pool.map(run, pending), total=len(pending), unit="req", dynamic_ncols=True):
            saved.append(result)
            if time.perf_counter() - last_saved > 20:
                atomic_json(pred_path, saved, indent=None)
                last_saved = time.perf_counter()
    atomic_json(pred_path, saved, indent=None)
    originals = [r for r in saved if r["variant"] == 0]
    by_id: dict = {}
    for r in saved:
        by_id.setdefault(r["id"], set()).add(r["predicted_index"])
    flips = sum(1 for v in by_id.values() if len(v) > 1)
    all_order = sum(1 for rid in by_id if all(r["accuracy"] == 1.0 for r in saved if r["id"] == rid))
    summary = {"records": len(originals), "accuracy": sum(r["accuracy"] for r in originals) / max(len(originals), 1),
               "flip_rate": flips / max(len(by_id), 1), "all_order_accuracy": all_order / max(len(by_id), 1),
               "p50_request_ms": sorted(r["request_ms"] for r in saved)[len(saved) // 2] if saved else None,
               "mode": args.mode, "model": args.model}
    atomic_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
