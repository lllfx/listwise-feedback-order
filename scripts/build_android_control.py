"""Build the AndroidControl visual-candidate benchmark in the Mind2Web layout (K crops per step, one of
them the element the recorded action touched, or a null step).

    pip install android-env                           # the AndroidAccessibilityForest proto (TFRecords are read without TensorFlow)
    python scripts/build_android_control.py inspect $ANDROIDCONTROL/android_control          # schema check
    python scripts/build_android_control.py build $ANDROIDCONTROL/android_control --out data/iris/android_control \\
        --k 16 --allow-null --workers 20

Every step whose action is a click or long press becomes one record: the state is the episode goal and
the previous steps' instructions (the high-level setting; --step-instruction adds the current step's
instruction, the low-level setting), the candidates are crops of the screen's visible clickable elements
(from the accessibility forest), the gold candidate is the smallest clickable element containing the
touch point.  Element rectangles are clipped to the screen; the size and enabled filters apply to
negatives only, so a large or disabled clickable element can still be the gold.  When no clickable element
contains the touch point, the smallest visible element with text or a content description that contains
it becomes the gold (gold_source=text_fallback; --no-text-fallback disables this).  Touches that land only
on the status bar are dropped as annotation noise.  Steps with no gold left are kept as null records
(null_kind=natural) with --allow-null; --synthetic-null-rate p additionally removes the gold from a
seeded share p of the positive steps (null_kind=synthetic).  --legacy-filters reproduces the first build
(no clipping, filters on the gold, no fallback, no status-bar check).  Splits follow splits.json (train / validation / test) and test_subsplits.json
(test_<name>.jsonl for every sub-split: IDD, app-unseen, task-unseen, category-unseen).
Crops follow build_mind2web.py (6 px pad, min side 48, max side 336); byte-identical crops are deduplicated
inside a record; candidate order is shuffled with random.Random(f"{seed}:{id}").
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import random
import re
import struct
import sys
from collections import Counter
from pathlib import Path

CLICK_TYPES = ("click", "long_press")


# ----------------------------------------------------------------------------- TFRecord reading
def iter_tfrecords(path: Path):
    """Raw records of a GZIP TFRecord file: [u64 length][u32 crc][bytes][u32 crc]."""
    with gzip.open(path, "rb") as handle:
        while True:
            header = handle.read(12)
            if len(header) < 12:
                return
            (length,) = struct.unpack("<Q", header[:8])
            payload = handle.read(length)
            handle.read(4)
            yield payload


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        b = buf[i]; i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def _fields(buf: bytes):
    """(field number, wire type, value) triples of one protobuf message (no schema needed)."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 1:
            value, i = buf[i:i + 8], i + 8
        elif wire == 2:
            length, i = _varint(buf, i); value, i = buf[i:i + length], i + length
        elif wire == 5:
            value, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        yield number, wire, value


def parse_example(raw: bytes) -> dict:
    """tf.train.Example -> {name: [values]} without TensorFlow (Example.features(1) -> map<string, Feature>;
    Feature = bytes_list(1) | float_list(2) | int64_list(3), each a repeated `value` field 1)."""
    out = {}
    for n, _, features in _fields(raw):
        if n != 1:
            continue
        for m, _, entry in _fields(features):
            if m != 1:
                continue
            name, feature = None, b""
            for k, _, v in _fields(entry):
                if k == 1:
                    name = v.decode("utf-8")
                elif k == 2:
                    feature = v
            values = []
            for kind, _, payload in _fields(feature):
                for f, wire, v in _fields(payload):
                    if f != 1:
                        continue
                    if kind == 1:
                        values.append(v)
                    elif kind == 3:
                        if wire == 2:  # packed
                            j = 0
                            while j < len(v):
                                x, j = _varint(v, j); values.append(x - (1 << 64) if x >= 1 << 63 else x)
                        else:
                            values.append(v - (1 << 64) if v >= 1 << 63 else v)
                    elif kind == 2:
                        if wire == 2:
                            values.extend(struct.unpack(f"<{len(v) // 4}f", v))
                        else:
                            values.append(struct.unpack("<f", v)[0])
            out[name] = values
    return out


def text(values, index=0, default=""):
    v = values[index] if index < len(values) else default
    return v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else str(v)


# ----------------------------------------------------------------------------- accessibility forest
def parse_forest(blob: bytes) -> list[dict]:
    from android_env.proto.a11y import android_accessibility_forest_pb2 as pb

    forest = pb.AndroidAccessibilityForest.FromString(blob)
    elements = []
    for window in forest.windows:
        for node in window.tree.nodes:
            b = node.bounds_in_screen
            rect = (int(b.left), int(b.top), int(b.right), int(b.bottom))
            if rect[2] - rect[0] < 4 or rect[3] - rect[1] < 4:
                continue
            elements.append({
                "rect": rect,
                "clickable": bool(getattr(node, "is_clickable", False)) or bool(getattr(node, "is_long_clickable", False)),
                "visible": bool(getattr(node, "is_visible_to_user", True)),
                "enabled": bool(getattr(node, "is_enabled", True)),
                "class": str(getattr(node, "class_name", "")),
                "text": str(getattr(node, "text", "")),
                "desc": str(getattr(node, "content_description", "")),
                "res": str(getattr(node, "view_id_resource_name", "")),
                "id": int(getattr(node, "unique_id", len(elements))),
            })
    return elements


def element_label(e: dict, limit: int = 60) -> str:
    cls = e["class"].rsplit(".", 1)[-1] or "view"
    for key in ("text", "desc", "res"):
        v = e.get(key, "").strip()
        if v:
            if key == "res":
                v = v.rsplit("/", 1)[-1]
            return f"{cls} {key}={v[:limit]}"
    return cls


def area(r):
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])


def contains(r, x, y):
    return r[0] <= x < r[2] and r[1] <= y < r[3]


def clip(r, width, height):
    return (max(0, r[0]), max(0, r[1]), min(width, r[2]), min(height, r[3]))


# ----------------------------------------------------------------------------- crops
def crop(image, rect, *, pad: int, min_side: int, max_side: int):
    left, top, right, bottom = rect
    left, top = max(0, left - pad), max(0, top - pad)
    right, bottom = min(image.width, right + pad), min(image.height, bottom + pad)
    if right - left < 4 or bottom - top < 4:
        return None
    for axis in (0, 1):
        lo, hi, limit = (left, right, image.width) if axis == 0 else (top, bottom, image.height)
        if hi - lo < min_side:
            extra = (min_side - (hi - lo)) // 2
            lo, hi = max(0, lo - extra), min(limit, hi + extra)
            if axis == 0:
                left, right = lo, hi
            else:
                top, bottom = lo, hi
    out = image.crop((left, top, right, bottom))
    if max(out.size) > max_side:
        out.thumbnail((max_side, max_side))
    return out


# ----------------------------------------------------------------------------- records
def state_text(goal: str, history: list[str], instruction: str | None) -> str:
    parts = [f"Goal: {goal}"]
    if history:
        parts.append("Previous steps:\n" + "\n".join(f"- {h}" for h in history))
    if instruction:
        parts.append(f"Current step: {instruction}")
    parts.append("Next operation: CLICK")
    return "\n".join(parts)


def build_step(ex: dict, step: int, args, out: Path, split: str, stats: Counter) -> dict | None:
    from PIL import Image

    episode = int(ex["episode_id"][0])
    action = json.loads(text(ex["actions"], step, "{}"))
    if action.get("action_type") not in CLICK_TYPES:
        stats["skip_action"] += 1
        return None
    x, y = int(action.get("x", -1)), int(action.get("y", -1))
    try:
        elements = parse_forest(ex["accessibility_trees"][step])
    except Exception:  # noqa: BLE001
        stats["bad_tree"] += 1
        return None
    image = Image.open(io.BytesIO(ex["screenshots"][step])).convert("RGB")
    width, height = image.size
    max_area = args.max_area_fraction * width * height
    gold_source = None
    if args.legacy_filters:
        pool = [e for e in elements if e["visible"] and e["clickable"] and e["enabled"]
                and e["rect"][0] >= 0 and e["rect"][1] >= 0 and e["rect"][2] <= width and e["rect"][3] <= height
                and args.min_area <= area(e["rect"]) <= max_area]
        seen_rects = set()
        pool = [e for e in pool if not (e["rect"] in seen_rects or seen_rects.add(e["rect"]))]
        hits = [e for e in pool if contains(e["rect"], x, y)]
        gold = min(hits, key=lambda e: area(e["rect"])) if hits else None
        gold_source = "clickable" if gold else None
    else:
        visible = []
        for e in elements:
            r = clip(e["rect"], width, height)
            if e["visible"] and r[2] - r[0] >= 4 and r[3] - r[1] >= 4 and area(r) >= args.min_area:
                visible.append({**e, "rect": r})
        hits = [e for e in visible if e["clickable"] and contains(e["rect"], x, y)]
        gold = min(hits, key=lambda e: area(e["rect"])) if hits else None
        gold_source = "clickable" if gold else None
        if gold is None and args.text_fallback:
            labelled = [e for e in visible if (e["text"].strip() or e["desc"].strip()) and contains(e["rect"], x, y)
                        and area(e["rect"]) <= max_area]
            gold = min(labelled, key=lambda e: area(e["rect"])) if labelled else None
            gold_source = "text_fallback" if gold else None
        if gold is None and any("status_bar" in e["res"] for e in elements if contains(e["rect"], x, y)):
            stats["status_bar_touch"] += 1
            return None
        pool = [e for e in visible if e["clickable"] and e["enabled"] and area(e["rect"]) <= max_area]
        seen_rects = {gold["rect"]} if gold else set()
        pool = [e for e in pool if e is not gold and not (e["rect"] in seen_rects or seen_rects.add(e["rect"]))]
        pool = ([gold] if gold else []) + pool
    rid = f"{episode}:{step}"
    null_kind = None
    if gold is None:
        stats["no_gold"] += 1
        null_kind = "natural"
        if not args.allow_null:
            return None
    elif args.synthetic_null_rate > 0 and random.Random(f"{args.seed}:null:{rid}").random() < args.synthetic_null_rate:
        stats["synthetic_null"] += 1
        pool = [e for e in pool if e is not gold]
        gold, null_kind = None, "synthetic"
    if gold is not None:
        stats[f"gold_{gold_source}"] += 1
    rng = random.Random(f"{args.seed}:{rid}")
    negatives = [e for e in pool if e is not gold]
    rng.shuffle(negatives)
    need = (len(negatives) if args.k <= 0 else args.k) - (1 if gold else 0)
    candidates = ([gold] if gold else []) + negatives[:need]
    if len(candidates) < 2:
        stats["too_few"] += 1
        return None
    step_dir = out / "media" / split / f"{episode}_{step}"
    options, target_index, digests = [], None, set()
    for e in candidates:
        piece = crop(image, e["rect"], pad=args.pad, min_side=args.min_side, max_side=args.max_side)
        if piece is None:
            if e is gold:
                stats["bad_crop"] += 1
                return None
            continue
        buf = io.BytesIO(); piece.save(buf, format="PNG"); data = buf.getvalue()
        digest = hashlib.sha1(data).hexdigest()
        if digest in digests:  # byte-identical twin of an earlier candidate
            if e is gold:
                stats["gold_twin"] += 1
                return None
            stats["dedup"] += 1
            continue
        digests.add(digest)
        step_dir.mkdir(parents=True, exist_ok=True)
        rel = Path("media") / split / f"{episode}_{step}" / f"{e['id']}.png"
        (out / rel).write_bytes(data)
        if e is gold:
            target_index = len(options)
        options.append({"text": element_label(e), "images": [str(rel)]})
    if len(options) < 2 or (gold is not None and target_index is None):
        stats["too_few"] += 1
        return None
    order = list(range(len(options))); random.Random(f"{args.seed}:{rid}").shuffle(order)
    options = [options[i] for i in order]
    target_index = order.index(target_index) if target_index is not None else None
    instructions = [text(ex["step_instructions"], i) for i in range(len(ex.get("step_instructions", [])))]
    history = []
    for h in instructions[:step]:  # a multi-action step repeats its instruction (e.g. open_app + wait): keep it once
        if h and (not history or history[-1] != h):
            history.append(h)
    if args.history > 0:
        history = history[-args.history:]
    record = {"id": rid, "decision_type": "choice", "episode_id": episode, "step": step,
              "question": "Which element on the screen should be tapped next to complete the goal?",
              "state": state_text(text(ex["goal"]), history, instructions[step] if args.step_instruction and step < len(instructions) else None),
              "options": options, "allow_null": bool(args.allow_null), "target_index": target_index,
              "action_type": action.get("action_type"), "screen": [width, height],
              "gold_source": gold_source if gold else None, "null_kind": null_kind}
    stats["kept"] += 1
    if gold is None:
        stats["null"] += 1
    return record


def worker(task) -> tuple[str, Counter]:
    shard, args, out, split_of = task
    stats = Counter()
    part = out / "parts" / f"{shard.name}.jsonl"
    part.parent.mkdir(parents=True, exist_ok=True)
    with part.open("w", encoding="utf-8") as handle:
        for n, raw in enumerate(iter_tfrecords(shard)):
            if args.limit_episodes and n >= args.limit_episodes:
                break
            ex = parse_example(raw)
            episode = int(ex["episode_id"][0])
            splits = split_of.get(episode)
            if not splits:
                stats["unsplit_episode"] += 1
                continue
            stats["episodes"] += 1
            for step in range(len(ex.get("actions", []))):
                record = build_step(ex, step, args, out, splits[0], stats)
                if record is not None:
                    record["splits"] = splits
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return shard.name, stats


def load_splits(root: Path) -> dict[int, list[str]]:
    """episode -> [primary split (media folder), every split file it belongs to]."""
    split_of: dict[int, list[str]] = {}
    for name, ids in json.loads((root / "splits.json").read_text()).items():
        for e in ids:
            split_of.setdefault(int(e), []).append(name)
    sub = root / "test_subsplits.json"
    if sub.is_file():
        for name, ids in json.loads(sub.read_text()).items():
            tag = "test_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
            for e in ids:
                split_of.setdefault(int(e), []).append(tag)
    return split_of


def build(args) -> None:
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split_of = load_splits(root)
    shards = sorted(root.glob("android_control-*-of-*"))
    if args.shards:
        shards = shards[: args.shards]
    tasks = [(s, args, out, split_of) for s in shards]
    total = Counter()
    with mp.get_context("spawn").Pool(min(args.workers, len(tasks))) as pool:
        for name, stats in pool.imap_unordered(worker, tasks):
            total.update(stats)
            print(f"{name}: {dict(stats)}", flush=True)
    files = {}
    try:
        for part in sorted((out / "parts").glob("*.jsonl")):
            for line in part.open(encoding="utf-8"):
                record = json.loads(line)
                for split in record.pop("splits"):
                    if split not in files:
                        files[split] = (out / f"{split}.jsonl").open("w", encoding="utf-8")
                    files[split].write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        for f in files.values():
            f.close()
    counts = {s: sum(1 for _ in (out / f"{s}.jsonl").open(encoding="utf-8")) for s in files}
    print("totals:", dict(total)); print("records per split:", counts)
    (out / "build_stats.json").write_text(json.dumps({"stats": dict(total), "splits": counts, "args": vars(args)}, indent=1, default=str))


def inspect(args) -> None:
    root = Path(args.root)
    shard = sorted(root.glob("android_control-*-of-*"))[0]
    raw = next(iter_tfrecords(shard))
    ex = parse_example(raw)
    print(f"shard {shard.name}, first example:")
    for k, v in ex.items():
        sample = v[0] if v else None
        shown = (sample[:80] + b"...") if isinstance(sample, (bytes, bytearray)) and len(sample) > 80 else sample
        print(f"  {k}: {len(v)} values, first = {shown!r}")
    print("actions:", [json.loads(text(ex["actions"], i)) for i in range(min(4, len(ex["actions"])))])
    print("step_instructions:", [text(ex["step_instructions"], i) for i in range(min(4, len(ex["step_instructions"])))])
    elements = parse_forest(ex["accessibility_trees"][0])
    clickable = [e for e in elements if e["clickable"] and e["visible"]]
    print(f"forest 0: {len(elements)} nodes, {len(clickable)} visible clickable; first clickable: {clickable[:3]}")
    from android_env.proto.a11y import android_accessibility_forest_pb2 as pb
    forest = pb.AndroidAccessibilityForest.FromString(ex["accessibility_trees"][0])
    node = forest.windows[0].tree.nodes[0]
    print("node fields:", [f.name for f in node.DESCRIPTOR.fields])
    split_of = load_splits(root)
    print("splits:", Counter(s for v in split_of.values() for s in v))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect"); p.add_argument("root")
    b = sub.add_parser("build"); b.add_argument("root"); b.add_argument("--out", type=Path, required=True)
    b.add_argument("--k", type=int, default=16); b.add_argument("--allow-null", action="store_true")
    b.add_argument("--step-instruction", action="store_true", help="low-level setting: include the current step's instruction")
    b.add_argument("--history", type=int, default=8, help="previous step instructions kept in the state (0 = all)")
    b.add_argument("--pad", type=int, default=6); b.add_argument("--min-side", type=int, default=48); b.add_argument("--max-side", type=int, default=336)
    b.add_argument("--min-area", type=int, default=64, help="drop elements smaller than this many pixels")
    b.add_argument("--max-area-fraction", type=float, default=0.6, help="drop elements covering more than this share of the screen")
    b.add_argument("--text-fallback", action=argparse.BooleanOptionalAction, default=True,
                   help="gold = smallest labelled non-clickable element when no clickable element contains the touch")
    b.add_argument("--synthetic-null-rate", type=float, default=0.0, help="remove the gold from this share of positive steps")
    b.add_argument("--legacy-filters", action="store_true", help="reproduce the first build's filters exactly")
    b.add_argument("--seed", type=int, default=2026); b.add_argument("--workers", type=int, default=20)
    b.add_argument("--shards", type=int, default=0, help="only the first N shards (smoke test)")
    b.add_argument("--limit-episodes", type=int, default=0, help="episodes per shard (smoke test)")
    args = parser.parse_args()
    (inspect if args.cmd == "inspect" else build)(args)


if __name__ == "__main__":
    main()
