"""Segments: text with optional images, for both the state and every option.

Iris keeps Jeva's rule that the decision module never sees anything but one vector per
state and one vector per option. Everything about images lives here, before the encoder:

* A `Segment` is `text` plus an ordered tuple of `MediaItem`s.  The text refers to them
  with `<image:N>` placeholders (1-based, each item exactly once, in order of appearance,
  the OneJev convention).  A segment with images but no placeholder gets the placeholders
  prepended, so an image-only option such as a screenshot crop is simply
  `Segment("", (item,))`.
* `MediaItem` resolves a path / URL / data-URI / PIL image lazily and exposes a content
  digest, which is what the option cache keys on: two options with the same text and the
  same pixels share a memory entry regardless of where the bytes came from.
* `SegmentBatcher` turns a list of segments into processor inputs (`input_ids`,
  `attention_mask`, and `pixel_values` + `image_grid_thw` when any image is present).
  Text-only segments go through the same processor, so they tokenize exactly as Jeva's
  tokenizer path does.  Options are batched in chunks that keep every image's patches
  aligned with its own row; slicing a flattened `pixel_values` by row index would not.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Iterable, Sequence

PLACEHOLDER = re.compile(r"<image:(\d+)>")
VISION_START, VISION_END, IMAGE_PAD = "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"
VISION_BLOCK = VISION_START + IMAGE_PAD + VISION_END


class MediaError(ValueError):
    pass


_DIGESTS: dict = {}          # (resolved path, mtime_ns, size) -> sha256; bounded below
_DIGEST_CAP = 1 << 18


@dataclass(frozen=True)
class MediaItem:
    """One image.  Exactly one of `path`, `url`, `data` (base64 / data URI) or `image` (PIL)."""

    path: str | None = None
    url: str | None = None
    data: str | None = None
    image: Any = None
    root: str | None = None
    _digest: str | None = field(default=None, compare=False, repr=False)

    @classmethod
    def from_ref(cls, ref: Any, root: str | Path | None = None) -> "MediaItem":
        if isinstance(ref, MediaItem):
            return ref
        if isinstance(ref, str):
            if ref.startswith(("http://", "https://")):
                return cls(url=ref)
            if ref.startswith("data:"):
                return cls(data=ref)
            return cls(path=ref, root=str(root) if root is not None else None)
        if isinstance(ref, dict):
            kind = ref.get("type", "image")
            if kind != "image":
                raise MediaError(f"unsupported media type {kind!r}; Iris v0 handles images only")
            keys = [k for k in ("path", "url", "data") if ref.get(k)]
            if len(keys) != 1:
                raise MediaError("an image reference needs exactly one of path, url or data")
            return cls(**{keys[0]: ref[keys[0]]}, root=str(root) if root is not None else None)
        if hasattr(ref, "size") and hasattr(ref, "mode"):
            return cls(image=ref)
        raise MediaError(f"cannot interpret media reference {type(ref).__name__}")

    def _bytes(self) -> bytes:
        if self.path is not None:
            target = Path(self.path)
            if self.root is not None and not target.is_absolute():
                target = Path(self.root) / target
            return target.read_bytes()
        if self.data is not None:
            payload = self.data.split(",", 1)[1] if self.data.startswith("data:") else self.data
            return base64.b64decode(payload)
        if self.url is not None:
            with urllib.request.urlopen(self.url, timeout=30) as handle:  # noqa: S310
                return handle.read()
        if self.image is not None:
            buffer = io.BytesIO()
            self.image.save(buffer, format="PNG")
            return buffer.getvalue()
        raise MediaError("empty media item")

    def load(self):
        from PIL import Image

        if self.image is not None:
            return self.image.convert("RGB")
        return Image.open(io.BytesIO(self._bytes())).convert("RGB")

    def size(self) -> tuple[int, int]:
        """(width, height) without decoding pixels when the source is a file."""
        from PIL import Image

        if self.image is not None:
            return self.image.size
        with Image.open(io.BytesIO(self._bytes())) as handle:
            return handle.size

    def _path(self):
        if self.path is None:
            return None
        target = Path(self.path)
        if self.root is not None and not target.is_absolute():
            target = Path(self.root) / target
        return target

    @property
    def digest(self) -> str:
        if self._digest is None:
            path = self._path()
            key = None
            if path is not None:
                try:
                    st = path.stat()
                    key = (str(path), st.st_mtime_ns, st.st_size)
                except OSError:
                    key = None
                if key is not None and key in _DIGESTS:
                    object.__setattr__(self, "_digest", _DIGESTS[key])
                    return self._digest
            value = hashlib.sha256(self._bytes()).hexdigest()
            if key is not None:
                if len(_DIGESTS) >= _DIGEST_CAP:
                    _DIGESTS.clear()
                _DIGESTS[key] = value
            object.__setattr__(self, "_digest", value)
        return self._digest

    def to_ref(self) -> Any:
        for key in ("path", "url", "data"):
            value = getattr(self, key)
            if value is not None:
                return value
        return self.image


@dataclass(frozen=True)
class Segment:
    text: str
    images: tuple[MediaItem, ...] = ()

    @classmethod
    def from_value(cls, value: Any, root: str | Path | None = None) -> "Segment":
        """str -> text-only; {"text":..., "images":[...]} -> multimodal; Segment passes through."""
        if isinstance(value, Segment):
            return value
        if isinstance(value, str):
            return cls(value)
        if isinstance(value, dict):
            text = value.get("text", "")
            if not isinstance(text, str):
                raise MediaError("segment text must be a string")
            refs = value.get("images") or []
            if not isinstance(refs, (list, tuple)):
                raise MediaError("segment images must be a list")
            return cls(text, tuple(MediaItem.from_ref(ref, root) for ref in refs))
        raise MediaError(f"cannot interpret segment {type(value).__name__}")

    def is_empty(self) -> bool:
        return not self.text.strip() and not self.images

    @property
    def key(self) -> tuple:
        """Content identity: rendered text plus image digests.  Used by option caches."""
        return (self.rendered_text(), tuple(item.digest for item in self.images))

    def rendered_text(self) -> str:
        """Text with each `<image:N>` replaced by the backbone's vision block."""
        text = self.text
        seen = [int(m.group(1)) for m in PLACEHOLDER.finditer(text)]
        if self.images and not seen:
            text = "".join(f"<image:{i + 1}>" for i in range(len(self.images))) + ("\n" + text if text else "")
            seen = list(range(1, len(self.images) + 1))
        if seen != list(range(1, len(self.images) + 1)):
            raise MediaError(f"images must be referenced once each, in order, by <image:N>; saw {seen} for "
                             f"{len(self.images)} items")
        return PLACEHOLDER.sub(VISION_BLOCK, text)

    def with_text(self, text: str) -> "Segment":
        return Segment(text, self.images)


def segment_images(segments: Iterable[Segment]) -> list:
    return [item.load() for segment in segments for item in segment.images]


def apply_pixel_budget(processor, min_pixels: int | None, max_pixels: int | None) -> None:
    """Bound the per-image token count by setting the processor's smart_resize limits."""
    ip = getattr(processor, "image_processor", None)
    if ip is None or (min_pixels is None and max_pixels is None):
        return
    size = dict(getattr(ip, "size", None) or {})
    if min_pixels is not None:
        size["shortest_edge"] = int(min_pixels)
        if hasattr(ip, "min_pixels"):
            ip.min_pixels = int(min_pixels)
    if max_pixels is not None:
        size["longest_edge"] = int(max_pixels)
        if hasattr(ip, "max_pixels"):
            ip.max_pixels = int(max_pixels)
    ip.size = size


class SegmentBatcher:
    """Processor inputs for a list of segments, with token accounting and chunking.

    `processor` is a Hugging Face multimodal processor (Qwen3.5 / Qwen3-VL family) or any object
    exposing `tokenizer` and a `__call__(text=..., images=..., padding=..., return_tensors="pt")`.
    """

    def __init__(self, processor, *, image_tokens: int | None = None, pixel_cache_bytes: int = 512 << 20,
                 threads: int = 8):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        self.tokenizer.padding_side = "right"
        self._image_tokens_override = image_tokens
        self._vision_end_id = self.tokenizer.convert_tokens_to_ids(VISION_END)
        # Fast path: preprocess each image on its own (thread pool + LRU of preprocessed patches) and
        # expand <|image_pad|> ourselves, exactly as the Qwen processor does. Needs a Qwen-style
        # image_processor (patch/merge sizes); otherwise the whole processor call is used.
        ip = getattr(processor, "image_processor", None)
        self.fast = ip is not None and hasattr(ip, "merge_size")
        self._pixels: OrderedDict = OrderedDict()
        self._pixels_bytes = 0
        self._pixels_cap = int(pixel_cache_bytes)
        self._lock = RLock()
        self._threads = max(1, threads)
        self._pool = ThreadPoolExecutor(max_workers=self._threads) if self.fast else None
        self._pool_pid = os.getpid()
        self._token_counts: dict = {}
        self._lengths: dict = {}
        self._gpu_device = None  # set by inference (enable_gpu_preprocess); never in DataLoader workers
        self.prepare_inputs = None  # optional inference-only CPU metadata preparation, before the device transfer
        self._image_pad_id = self.tokenizer.convert_tokens_to_ids(IMAGE_PAD)
        self._wants_token_types = self.fast and self._probe_token_types()

    def _probe_token_types(self) -> bool:
        """Does this processor emit mm_token_type_ids?  Probe once on a text-only call."""
        try:
            return "mm_token_type_ids" in self.processor(text=["probe"], return_tensors="pt")
        except Exception:  # noqa: BLE001
            return False

    # ---- length accounting -------------------------------------------------------------
    def image_tokens(self, item: MediaItem) -> int:
        """Tokens one image occupies after the vision merger, without decoding more than its size."""
        if self._image_tokens_override is not None:
            return self._image_tokens_override
        key = item.digest
        hit = self._token_counts.get(key)
        if hit is not None:
            return hit
        n = self._image_tokens_uncached(item)
        if len(self._token_counts) > 1 << 18:
            self._token_counts.clear()
        self._token_counts[key] = n
        return n

    def _image_tokens_uncached(self, item: MediaItem) -> int:
        # From the image size (read from the header, no pixel decode) with the processor's own resize rule.
        # This gives the grid of a full preprocessing pass, so length accounting does not preprocess every
        # image serially before the batch is built; the batch then preprocesses them on the thread pool.
        ip = getattr(self.processor, "image_processor", None)
        try:
            from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

            width, height = item.size()
            patch = int(getattr(ip, "patch_size", 14))
            merge = int(getattr(ip, "merge_size", 2))
            size = getattr(ip, "size", {}) or {}
            h, w = smart_resize(height, width, factor=patch * merge,
                                min_pixels=int(size.get("shortest_edge", 56 * 56)),
                                max_pixels=int(size.get("longest_edge", 28 * 28 * 1280)))
            return (h // patch) * (w // patch) // (merge * merge)
        except Exception:  # noqa: BLE001 - fall back to the processor's own count
            out = self.processor(text=[VISION_BLOCK], images=[item.load()], return_tensors="pt")
            return int(out["input_ids"].shape[1]) - 2

    def lengths(self, segments: Sequence[Segment]) -> list[int]:
        """Token length of each rendered segment: text tokens plus image tokens.  Memoized per segment
        content key, so a candidate seen before costs a dict lookup rather than a tokenizer call."""
        keys = [segment.key for segment in segments]
        out: list = [self._lengths.get(key) for key in keys]
        missing = [i for i, n in enumerate(out) if n is None]
        if missing:
            texts = [segments[i].rendered_text() for i in missing]
            encoded = self.tokenizer(texts, padding=False, truncation=False, add_special_tokens=False)
            for i, row in zip(missing, encoded["input_ids"], strict=True):
                n = len(row)
                for item in segments[i].images:
                    n += self.image_tokens(item) - 1  # the single <|image_pad|> is already counted
                out[i] = n
                if len(self._lengths) > 1 << 18:
                    self._lengths.clear()
                self._lengths[keys[i]] = n
        return out

    def check_lengths(self, segments: Sequence[Segment], max_length: int, policy: str, *, field: str):
        """Apply Jeva's truncation contract.  Images are never truncated: with `policy="truncate"`
        only trailing text after the last image may be cut, and a segment whose images alone exceed
        the limit is an error under either policy."""
        if max_length < 1:
            raise ValueError("maximum token lengths must be positive")
        if policy not in {"error", "truncate"}:
            raise ValueError("truncation must be 'error' or 'truncate'")
        lengths = self.lengths(segments)
        truncated = 0
        for index, (segment, n) in enumerate(zip(segments, lengths, strict=True)):
            if n <= max_length:
                continue
            if policy == "error":
                raise ValueError(f"{field}[{index}] has {n} tokens; limit is {max_length}. Shorten the input, "
                                 "increase the configured limit, or explicitly set truncation='truncate'.")
            image_only = sum(self.image_tokens(item) + 2 for item in segment.images)
            if image_only > max_length:
                raise ValueError(f"{field}[{index}] images alone need {image_only} tokens; limit is {max_length}")
            truncated += n - max_length
        return lengths, truncated

    # DataLoader workers may pickle the collator that holds this batcher: drop the pool/lock/cache.
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pool"] = None
        state["_lock"] = None
        state["_pixels"] = OrderedDict()
        state["_pixels_bytes"] = 0
        state["_token_counts"] = {}
        state["_lengths"] = {}
        state["_gpu_device"] = None  # a pickled batcher lives in a DataLoader worker: preprocess on the CPU there
        # the inference-only metadata hook is a bound method of the backbone (and through it the model), which
        # cannot be pickled once training has wrapped the model; workers do not need it
        state["prepare_inputs"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = RLock()
        self._threads = getattr(self, "_threads", 4)
        self._pool = ThreadPoolExecutor(max_workers=self._threads) if self.fast else None
        self._pool_pid = os.getpid()

    # ---- per-image preprocessing (fast path) ----------------------------------------------
    def _preprocess(self, item: MediaItem):
        """(pixel_values [n_patches, D], grid_thw [1, 3]) for one image, from the LRU or the processor."""
        key = item.digest
        with self._lock:
            hit = self._pixels.get(key)
            if hit is not None:
                self._pixels.move_to_end(key)
                return hit
        out = self.processor.image_processor(images=[item.load()], return_tensors="pt")
        value = (out["pixel_values"], out["image_grid_thw"])
        size = value[0].numel() * value[0].element_size()
        with self._lock:
            if key not in self._pixels and size <= self._pixels_cap:
                self._pixels[key] = value
                self._pixels_bytes += size
                while self._pixels_bytes > self._pixels_cap:
                    _, (old, _) = self._pixels.popitem(last=False)
                    self._pixels_bytes -= old.numel() * old.element_size()
        return value

    def enable_gpu_preprocess(self, device) -> None:
        """Rescale, normalise and patch on `device`; images are still decoded and resized on the CPU, so the pixel
        values are identical to the CPU path (the resize kernel is the only step whose GPU version differs).  For
        inference: cached pixel tensors then live on the device, and a batcher pickled into a DataLoader worker
        falls back to the CPU."""
        import torch

        device = torch.device(device)
        if not self.fast or device.type != "cuda":
            return
        with self._lock:
            self._gpu_device = device
            self._pixels.clear()
            self._pixels_bytes = 0

    def _preprocess_many_gpu(self, items: Sequence[MediaItem]) -> list:
        """(pixel_values, grid_thw) per item: cached ones from the LRU, the others decoded on the thread pool and
        processed in ONE image-processor call whose rescale/normalise/patch step runs on the GPU."""
        import torch

        keys = [item.digest for item in items]
        out: list = [None] * len(items)
        todo: dict = {}
        with self._lock:
            for i, key in enumerate(keys):
                hit = self._pixels.get(key)
                if hit is not None:
                    self._pixels.move_to_end(key)
                    out[i] = hit
                else:
                    todo.setdefault(key, []).append(i)
        if not todo:
            return out
        unique = list(todo)
        images = list(self._executor().map(lambda key: items[todo[key][0]].load(), unique))
        ip = self.processor.image_processor
        original = ip.rescale_and_normalize
        device = self._gpu_device

        def on_device(batch, *args, **kwargs):
            return original(batch.to(device, non_blocking=True), *args, **kwargs)

        ip.rescale_and_normalize = on_device
        try:
            res = ip(images=images, return_tensors="pt")
        finally:
            ip.rescale_and_normalize = original
        grids = res["image_grid_thw"].cpu()
        pieces = torch.split(res["pixel_values"], [int(g.prod()) for g in grids])
        with self._lock:
            for key, pixels, grid in zip(unique, pieces, grids, strict=True):
                value = (pixels, grid.unsqueeze(0))
                for i in todo[key]:
                    out[i] = value
                size = pixels.numel() * pixels.element_size()
                if key not in self._pixels and size <= self._pixels_cap:
                    self._pixels[key] = value
                    self._pixels_bytes += size
                    while self._pixels_bytes > self._pixels_cap:
                        _, (old, _) = self._pixels.popitem(last=False)
                        self._pixels_bytes -= old.numel() * old.element_size()
        return out

    def clear_pixel_cache(self) -> None:
        with self._lock:
            self._pixels.clear()
            self._pixels_bytes = 0

    def _executor(self) -> ThreadPoolExecutor:
        """The thread pool of *this* process.  A forked DataLoader worker inherits the parent's pool
        object with its idle-thread bookkeeping but none of its threads: work submitted to it is
        queued for threads that do not exist, and the worker hangs forever.  So the pool (and the
        lock, which may be held mid-fork) is recreated the first time another process uses it."""
        if self._pool is None or self._pool_pid != os.getpid():
            self._pool = ThreadPoolExecutor(max_workers=self._threads)
            self._lock = RLock()
            self._pool_pid = os.getpid()
        return self._pool

    def _batch_fast(self, segments: Sequence[Segment]) -> dict[str, Any]:
        import torch

        items = [item for segment in segments for item in segment.images]
        if not items:
            feats = []
        elif getattr(self, "_gpu_device", None) is not None:
            feats = self._preprocess_many_gpu(items)
        else:
            feats = list(self._executor().map(self._preprocess, items))
        merge = int(self.processor.image_processor.merge_size) ** 2
        texts, index = [], 0
        for segment in segments:
            text = segment.rendered_text()
            for _ in segment.images:
                pixels, grid = feats[index]
                index += 1
                n = int(grid.prod()) // merge
                text = text.replace(IMAGE_PAD, "<|placeholder|>" * n, 1)
            texts.append(text.replace("<|placeholder|>", IMAGE_PAD))
        out = dict(self.tokenizer(texts, padding=True, return_tensors="pt"))
        if feats:
            out["pixel_values"] = torch.cat([f[0] for f in feats], dim=0)
            out["image_grid_thw"] = torch.cat([f[1] for f in feats], dim=0)
        if self._wants_token_types:
            # 0 = text, 1 = image token (2 would be video); the model derives M-RoPE positions from it
            out["mm_token_type_ids"] = (out["input_ids"] == self._image_pad_id).long()
        return out

    # ---- tensors -------------------------------------------------------------------------
    def batch(self, segments: Sequence[Segment], *, max_length: int | None = None,
              device=None, pad_to_multiple: int | None = None) -> dict[str, Any]:
        if self.fast:
            out = self._batch_fast(segments)
        else:
            texts = [segment.rendered_text() for segment in segments]
            images = segment_images(segments)
            kwargs = {"text": texts, "padding": True, "return_tensors": "pt"}
            if images:
                kwargs["images"] = images
            out = dict(self.processor(**kwargs))
        if max_length is not None and out["input_ids"].shape[1] > max_length:
            out = self._truncate(out, max_length)
        if pad_to_multiple and out["input_ids"].shape[1] % pad_to_multiple:
            # Right-pad the token axis to a multiple.  Pooling and attention use the mask, so the
            # outputs are unchanged; the point is that the Triton kernels of the linear-attention
            # layers autotune per distinct sequence length (and the padded length is what they see),
            # which with one new length per batch had them benchmarking configs on every step.
            import torch

            n = out["input_ids"].shape[1]
            extra = pad_to_multiple - n % pad_to_multiple
            for key, value in list(out.items()):
                if hasattr(value, "ndim") and value.ndim == 2 and value.shape[1] == n and key != "pixel_values":
                    fill = self.tokenizer.pad_token_id if key == "input_ids" else 0
                    pad = value.new_full((value.shape[0], extra), fill)
                    out[key] = torch.cat([value, pad], dim=1)
        if device is not None:
            if self.prepare_inputs is not None:
                out = self.prepare_inputs(out)
            # Precomputed SDPA vision boundaries are intentionally host metadata;
            # the reference vision attention reads them as Python split sizes.
            out = {k: v.to(device) if hasattr(v, "to") and k != "image_cu_seqlens" else v
                   for k, v in out.items()}
        return out

    def _truncate(self, out: dict[str, Any], max_length: int) -> dict[str, Any]:
        ids = out["input_ids"]
        keep = max_length
        if self._vision_end_id is not None and self._vision_end_id >= 0:
            ends = (ids == self._vision_end_id).nonzero()
            if ends.numel():
                keep = max(keep, int(ends[:, 1].max()) + 1)
        length = ids.shape[1]
        for key, value in list(out.items()):
            # every per-token tensor (input_ids, attention_mask, mm_token_type_ids, ...) is cut together;
            # pixel_values / image_grid_thw are per image and untouched
            if hasattr(value, "ndim") and value.ndim == 2 and value.shape[1] == length:
                out[key] = value[:, :keep]
        return out

    def grouped_chunks(self, segments: Sequence[Segment], counts: Sequence[int], *, max_rows: int, max_tokens: int,
                       lengths: Sequence[int] | None = None) -> list[tuple[int, int]]:
        """Chunks made of whole groups of `counts` consecutive segments (the candidates of one request): groups are
        added while the row count and padded token budget allow; a group larger than the budget is a chunk alone."""
        lengths = list(lengths) if lengths is not None else self.lengths(segments)
        bounds, offset = [], 0
        for count in counts:
            bounds.append((offset, offset + count))
            offset += count
        spans, current = [], None
        for start, end in bounds:
            longest = max(lengths[start:end], default=0)
            if current is not None:
                rows = end - current[0]
                width = max(current[2], longest)
                if rows <= max_rows and width * rows <= max_tokens:
                    current = (current[0], end, width)
                    continue
                spans.append(current[:2])
            current = (start, end, longest)
        if current is not None:
            spans.append(current[:2])
        return spans

    def chunks(self, segments: Sequence[Segment], *, max_rows: int, max_tokens: int,
               lengths: Sequence[int] | None = None) -> list[tuple[int, int]]:
        """Greedy [start, end) chunks bounded by row count and padded token budget."""
        lengths = list(lengths) if lengths is not None else self.lengths(segments)
        spans, start = [], 0
        while start < len(segments):
            end, longest = start, 0
            while end < len(segments) and end - start < max_rows:
                candidate = max(longest, lengths[end])
                if end > start and candidate * (end + 1 - start) > max_tokens:
                    break
                longest = candidate
                end += 1
            spans.append((start, end))
            start = end
        return spans
