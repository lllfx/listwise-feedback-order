from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
from typing import Any, Iterable, Mapping

import torch
import torch.utils.data
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TrainingRecord:
    """One labeled decision.  `state` and every option are JSON-able segment values: a plain string,
    or `{"text": ..., "images": [ref, ...]}` where refs are paths (relative to `media_root`), URLs or
    data URIs and the text refers to them with `<image:N>`.  `state_images` is shorthand for images
    attached to a string state."""
    state: Any
    question: str
    decision_type: str
    options: tuple[Any, ...]
    target_probs: tuple[float, ...]
    allow_null: bool = False
    values: tuple[float, ...] | None = None
    positive_index: int | None = None

    def state_segment(self, root=None):
        from ._runtime.media import Segment
        return Segment.from_value(self.state, root)

    def option_segments(self, root=None):
        from ._runtime.media import Segment
        return [Segment.from_value(option, root) for option in self.options]


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _segment_value(value: Any, name: str) -> Any:
    """Validate a segment value and return it in canonical JSON form (str, or {text, images})."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        text = value.get("text", "")
        refs = value.get("images") or []
        if not isinstance(text, str) or not isinstance(refs, list):
            raise ValueError(f"{name} must be a string or {{text, images}}")
        for ref in refs:
            in_memory = hasattr(ref, "digest") or (hasattr(ref, "size") and hasattr(ref, "mode"))  # MediaItem / PIL
            if not (isinstance(ref, str) or in_memory
                    or (isinstance(ref, Mapping) and ref.get("type", "image") == "image")):
                raise ValueError(f"{name} image references must be strings or image objects")
        if not text.strip() and not refs and name != "state":
            raise ValueError(f"{name} must contain text or at least one image")
        return {"text": text, "images": list(refs)}
    raise ValueError(f"{name} must be a string or {{text, images}}")


def normalize_record(row: Mapping[str, Any]) -> TrainingRecord:

    kind = row.get("decision_type", "choice")
    if kind not in {"choice", "noul", "score"}:
        raise ValueError("decision_type must be choice, noul, or score")
    state, question = row.get("state"), row.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonempty string")
    state = _segment_value(state, "state")
    if "state_images" in row:
        refs = row["state_images"]
        if not isinstance(refs, list) or not isinstance(state, str):
            raise ValueError("state_images must be a list attached to a string state")
        state = {"text": state, "images": list(refs)}
    options = row.get("options", ["false", "true"] if kind == "noul" else None)
    if not isinstance(options, (list, tuple)) or not options:
        raise ValueError("options must be a nonempty list")
    options = [_segment_value(option, "option") for option in options]
    if any(isinstance(option, str) and not option.strip() for option in options):
        raise ValueError("every option must be nonempty (text, image, or both)")
    k = len(options)
    allow_null = row.get("allow_null", False)
    if not isinstance(allow_null, bool):
        raise ValueError("allow_null must be a boolean")
    if kind != "choice" and allow_null:
        raise ValueError("allow_null is supported only for choice records")
    supplied = [name for name in ("target_index", "target_probs", "p_true", "score") if name in row]
    if len(supplied) != 1:
        raise ValueError("provide exactly one of target_index, target_probs, p_true, or score")
    label = supplied[0]
    values, positive_index = None, None
    if kind == "noul":
        if k != 2:
            raise ValueError("noul requires exactly two options")
        positive_index = row.get("positive_index", 1)
        if type(positive_index) is not int or positive_index not in (0, 1):
            raise ValueError("positive_index must be 0 or 1")
    if kind == "score":
        raw_values = row.get("values", list(range(k)))
        if not isinstance(raw_values, (list, tuple)) or len(raw_values) != k or k < 2:
            raise ValueError("score requires at least two options and one value per option")
        values = tuple(_finite(value, "values") for value in raw_values)
        if any(b <= a for a, b in zip(values, values[1:])):
            raise ValueError("score values must be strictly increasing in option order")
    probs = [0.0] * (k + 1)
    if label == "target_probs":
        raw_probs = row[label]
        if not isinstance(raw_probs, (list, tuple)) or len(raw_probs) != k + 1:
            raise ValueError("target_probs must contain null probability followed by one per option")
        probs = [_finite(value, "target_probs") for value in raw_probs]
        if min(probs) < 0 or not math.isclose(sum(probs), 1.0, rel_tol=0, abs_tol=1e-5):
            raise ValueError("target_probs must be nonnegative and sum to one")
        total = sum(probs)
        probs = [value / total for value in probs]
    elif label == "target_index":
        index = row[label]
        if index is None:
            if not allow_null:
                raise ValueError("a null target requires allow_null=true")
            probs[0] = 1.0
        elif type(index) is not int or not 0 <= index < k:
            raise ValueError("target_index must be a zero-based option index or null")
        else:
            probs[index + 1] = 1.0
    elif label == "p_true":
        if kind != "noul":
            raise ValueError("p_true is only valid for noul")
        probability = _finite(row[label], label)
        if not 0 <= probability <= 1:
            raise ValueError("p_true must be between zero and one")
        probs[positive_index + 1] = probability
        probs[2 - positive_index] = 1.0 - probability
    else:
        if kind != "score":
            raise ValueError("score is only valid for score records")
        score = _finite(row[label], label)
        if not values[0] <= score <= values[-1]:
            raise ValueError("score must fall within the supplied rubric values")
        for index, value in enumerate(values):
            if score <= value:
                if index == 0:
                    probs[1] = 1.0
                else:
                    fraction = (score - values[index - 1]) / (value - values[index - 1])
                    probs[index] = 1.0 - fraction
                    probs[index + 1] = fraction
                break
    if not allow_null and probs[0] != 0:
        raise ValueError("null target mass requires allow_null=true")
    return TrainingRecord(state, question, kind, tuple(options), tuple(probs),
                          allow_null, values, positive_index)


def read_jsonl(path: str | Path) -> list[TrainingRecord]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("each line must be a JSON object")
                records.append(normalize_record(row))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid training record at line {line_number}: {exc}") from exc
    if not records:
        raise ValueError("the dataset is empty")
    return records


def read_hf_dataset(dataset: str, *, split: str, columns: Mapping[str, str],
                    name: str | None = None) -> list[TrainingRecord]:

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Hugging Face datasets support requires pip install 'iris-model[train]'") from exc
    if not split:
        raise ValueError("an explicit dataset split is required")
    if not columns:
        raise ValueError("supply a column map from Jeva field names to dataset columns")
    dataset_rows = load_dataset(dataset, name=name, split=split)
    records = [normalize_record({field: row[column] for field, column in columns.items()})
               for row in dataset_rows]
    if not records:
        raise ValueError("the dataset split is empty")
    return records


def _digest(records: Iterable[TrainingRecord], *, labels: bool = True) -> str:
    digest = hashlib.sha256()
    for record in records:
        item = asdict(record)
        if not labels:
            for key in ("target_probs", "positive_index", "allow_null", "values"):
                item.pop(key)
            item["options"] = sorted(json.dumps(o, sort_keys=True, ensure_ascii=False) for o in item["options"])
        digest.update(json.dumps(item, sort_keys=True, ensure_ascii=False,
                                 separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


def validate_holdout(train: list[TrainingRecord], validation: list[TrainingRecord]) -> None:
    seen = {_digest([row], labels=False) for row in train}
    if any(_digest([row], labels=False) in seen for row in validation):
        raise ValueError("validation data overlaps training tasks; supply a separate holdout")


class TrainingCollator:
    """Builds `state_inputs` (one processor batch) and `option_chunks` (processor batches of at most
    `option_chunk_size` options each, in row order) from media-aware records."""

    def __init__(self, batcher, max_state_length: int, max_option_length: int,
                 truncation: str = "error", option_chunk_size: int = 8, option_batch_tokens: int = 16384,
                 media_root: str | None = None, pad_to_multiple: int | None = 128,
                 candidate_conditioning: str = "none", identify_duplicate_options: bool = False,
                 align_chunks_to_rows: bool = False):
        self.batcher = batcher
        self.align_chunks_to_rows = align_chunks_to_rows
        self.pad_to_multiple = pad_to_multiple
        self.candidate_conditioning = candidate_conditioning
        self.identify_duplicate_options = identify_duplicate_options
        self.max_state_length = max_state_length
        self.max_option_length = max_option_length
        self.truncation = truncation
        self.option_chunk_size = option_chunk_size
        self.option_batch_tokens = option_batch_tokens
        self.media_root = media_root
        self.truncated_state_tokens = 0
        self.truncated_option_tokens = 0

    def __call__(self, rows: list[TrainingRecord]) -> dict[str, Any]:
        from ._runtime.collate import (conditioned_option_segment, continuation_option_segment, option_segment,
                                       state_segment)
        counts = [len(row.options) for row in rows]
        kmax = max(counts)
        raw_states = [row.state_segment(self.media_root) for row in rows]
        states = [state_segment(st, row.question, row.decision_type) for st, row in zip(raw_states, rows)]
        if self.candidate_conditioning == "state_concat":
            # reference: every candidate is one [state ; option] sequence (collate.conditioned_option_segment)
            options = [conditioned_option_segment(st, option, row.question, row.decision_type)
                       for st, row in zip(raw_states, rows) for option in row.option_segments(self.media_root)]
            option_limit = self.max_state_length + self.max_option_length
        elif self.candidate_conditioning == "state":
            # prefix sharing: the model continues each option from its row's state pass
            options = [continuation_option_segment(option, row.decision_type)
                       for row in rows for option in row.option_segments(self.media_root)]
            option_limit = self.max_option_length
        else:
            options = [option_segment(option, row.decision_type)
                       for row in rows for option in row.option_segments(self.media_root)]
            option_limit = self.max_option_length
        _, state_truncated = self.batcher.check_lengths(states, self.max_state_length, self.truncation, field="state")
        lengths, option_truncated = self.batcher.check_lengths(
            options, option_limit, self.truncation, field="option")
        state_inputs = self.batcher.batch(states, max_length=self.max_state_length, pad_to_multiple=self.pad_to_multiple)
        if self.align_chunks_to_rows:  # encoder_interaction: a row's candidates are never split across chunks
            spans = self.batcher.grouped_chunks(options, counts, max_rows=self.option_chunk_size,
                                                max_tokens=self.option_batch_tokens, lengths=lengths)
        else:
            spans = self.batcher.chunks(options, max_rows=self.option_chunk_size,
                                        max_tokens=self.option_batch_tokens, lengths=lengths)
        option_chunks = [self.batcher.batch(options[s:e], max_length=option_limit,
                                            pad_to_multiple=self.pad_to_multiple) for s, e in spans]
        mask = torch.zeros((len(rows), kmax), dtype=torch.bool)
        target = torch.zeros((len(rows), kmax + 1), dtype=torch.float32)
        for index, row in enumerate(rows):
            mask[index, :counts[index]] = True
            target[index, :counts[index] + 1] = torch.tensor(row.target_probs)
        result = {"state_inputs": state_inputs, "option_chunks": option_chunks,
                "option_counts": torch.tensor(counts), "option_mask": mask,
                "target_probs": target,
                "allow_null": torch.tensor([row.allow_null for row in rows], dtype=torch.bool),
                "truncated": (state_truncated, option_truncated), "size": len(rows)}
        if self.identify_duplicate_options:
            groups = torch.full_like(mask, -1, dtype=torch.long)
            offset = 0
            for b, count in enumerate(counts):
                seen = {}
                for k, segment in enumerate(options[offset:offset + count]):
                    key = segment.key
                    groups[b, k] = seen.setdefault(key, len(seen))
                offset += count
            result["option_equivalence_groups"] = groups
        return result


def multi_content_logits(vectors: torch.Tensor, query: torch.Tensor, mask: torch.Tensor,
                         temperature: float = 0.05) -> torch.Tensor:
    """Added-content ranking [B, slots-1, K], without amplifying small residuals.

    Remove anchor scaling and the per-request mean. A constant offset cannot rank
    candidates. Detach the query so only moving the state/head cannot solve this task.
    """
    u = vectors.float()
    offsets = (u[:, :, 1:] - u[:, :, :1]) / u[:, :, :1].norm(dim=-1, keepdim=True).clamp_min(1e-6)
    valid = mask[:, :, None, None]
    mean = (offsets * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
    q = F.normalize(query.detach().float(), dim=-1, eps=1e-6)
    with torch.autocast(device_type=u.device.type, enabled=False):
        return torch.einsum("bd,bksd->bsk", q, offsets - mean) / temperature


def multi_content_ranking_loss(logits: torch.Tensor, batch: Mapping[str, Any]) -> torch.Tensor:
    """CE over distinct input groups. Duplicate multiplicity gives no advantage.

    Each group's logit is log-mean-exp over its members; targets in the same group
    are merged. Null-only and one-distinct-input requests have no ranking gradient.
    """
    mask = batch["option_mask"].bool()
    groups = batch.get("option_equivalence_groups")
    if groups is None:
        groups = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    same = (groups.unsqueeze(2) == groups.unsqueeze(1)) & mask.unsqueeze(2) & mask.unsqueeze(1)
    log_count = same.sum(-1).clamp_min(1).float().log()
    denominator = torch.logsumexp((logits - log_count[:, None]).masked_fill(~mask[:, None], -torch.inf), dim=-1)
    members = logits.unsqueeze(2).expand(-1, -1, mask.shape[1], -1)
    numerator = torch.logsumexp(members.masked_fill(~same[:, None], torch.finfo(logits.dtype).min), dim=-1)
    log_prob = (numerator - log_count[:, None] - denominator.unsqueeze(-1)).masked_fill(~mask[:, None], 0.)
    target = batch["target_probs"][:, 1:].float()
    positive_mass = target.sum(-1)
    target = target / positive_mass.unsqueeze(-1).clamp_min(1e-8)
    per_row = -(log_prob * target[:, None]).sum(-1).mean(-1)
    eligible = positive_mass > 0
    return (per_row * eligible).sum() / eligible.sum().clamp_min(1)


@torch.no_grad()
def multi_learning_stats(outputs, batch, model, temperature):
    """Batch-level learning evidence, separate from mere slot usage."""
    mask = batch["option_mask"].bool()
    u = outputs["multi_slot_vectors"].float()
    offsets = (u[:, :, 1:] - u[:, :, :1]) / u[:, :, :1].norm(dim=-1, keepdim=True).clamp_min(1e-6)
    valid = mask[:, :, None, None]
    mean = (offsets * valid).sum(1) / valid.sum(1).clamp_min(1)
    total = (offsets.square().sum(-1) * mask[:, :, None]).sum(1)
    constant = mask.sum(1)[:, None] * mean.square().sum(-1)
    fraction = (constant / total.clamp_min(1e-12)).clamp(0, 1).mean(0)
    logits = multi_content_logits(u, outputs["z_read"], mask, temperature).masked_fill(~mask[:, None], -torch.inf)
    pred = logits.argmax(-1)
    target = batch["target_probs"][:, 1:]
    positive = target.sum(-1) > 0
    gold = target.argmax(-1)
    groups = batch.get("option_equivalence_groups")
    correct = pred == gold[:, None] if groups is None else groups.gather(1, pred) == groups.gather(1, gold[:, None])
    accuracy = (correct * positive[:, None]).sum(0).float() / positive.sum().clamp_min(1)
    if groups is None:
        distinct = mask.sum(-1).float()
    else:
        same = (groups.unsqueeze(2) == groups.unsqueeze(1)) & mask.unsqueeze(2) & mask.unsqueeze(1)
        distinct = (mask.float() / same.sum(-1).clamp_min(1)).sum(-1)
    chance = ((1 / distinct.clamp_min(1)) * positive).sum() / positive.sum().clamp_min(1)
    count = positive.sum().expand_as(accuracy).float()
    parameter = model.multi.queries
    grad = parameter.grad.float().norm(dim=-1) if parameter.grad is not None else torch.zeros_like(fraction)
    rms = (total / mask.sum(-1)[:, None].clamp_min(1)).sqrt().mean(0)
    values = torch.stack([fraction, accuracy, count, grad, rms]).cpu().tolist()
    return {"slot_weights": model.core.slot_bias.float().softmax(-1).cpu().tolist(),
            "constant_offset_fraction": values[0], "content_rank_accuracy": values[1],
            "content_positive_rows": int(values[2][0]), "query_grad_norm": values[3],
            "offset_rms": values[4], "content_chance_accuracy": float(chance.cpu())}


def supervised_loss(outputs: Mapping[str, torch.Tensor], batch: Mapping[str, Any], *,
                    multi_content_loss_weight: float = 0.1, multi_attention_overlap_weight: float = 0.01,
                    multi_content_temperature: float = 0.05, return_components: bool = False):

    mask = batch["option_mask"]
    candidates = batch["target_probs"][:, 1:].float()

    log_q = outputs["log_q"].float().masked_fill(~mask, 0.0)
    candidate_loss = -(candidates * log_q).sum(dim=-1)
    coverage = candidates.sum(dim=-1)
    allow_null = batch["allow_null"]
    coverage_loss = candidate_loss.new_zeros(candidate_loss.shape)
    if bool(allow_null.any()):
        coverage_loss[allow_null] = F.binary_cross_entropy_with_logits(
            outputs["coverage_logit"][allow_null].float(), coverage[allow_null], reduction="none")
    main = (candidate_loss + coverage_loss).mean()
    content, overlap = main.new_zeros(()), main.new_zeros(())
    if "multi_slot_vectors" in outputs:
        if multi_content_loss_weight:
            logits = multi_content_logits(outputs["multi_slot_vectors"], outputs["z_read"], mask,
                                          multi_content_temperature)
            content = multi_content_ranking_loss(logits, batch)
        if multi_attention_overlap_weight:
            overlap = ((outputs["multi_attention_overlap"] * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()
    loss = main + multi_content_loss_weight * content + multi_attention_overlap_weight * overlap
    if return_components:
        return loss, {"main": main, "content": content, "overlap": overlap}
    return loss


@dataclass(frozen=True)
class TrainOptions:
    mode: str = "head"
    epochs: int = 1
    batch_size: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    gradient_accumulation: int = 1
    max_grad_norm: float = 1.0
    max_state_length: int | None = None
    max_option_length: int | None = None
    truncation: str = "error"
    option_chunk_size: int = 8
    option_batch_tokens: int = 16384
    media_root: str | None = None
    num_workers: int = 4
    save_every: int = 0
    gradient_checkpointing: bool = False
    bucket_by_length: bool = False
    candidate_conditioning: str | None = None  # None keeps the checkpoint's setting; none | state | state_concat overrides it
    candidate_interaction: str | None = None  # None keeps the checkpoint's setting; "set" adds a candidate set mixer
    encoder_interaction: str | None = None  # None keeps the checkpoint's setting; gdn | lastkv | both adds it (zero gates)
    max_pixels: int | None = None  # pixel budget per image for this run (saved into the checkpoint's data config)
    min_pixels: int | None = None  # minimum pixels per image (smaller images are upscaled); saved like max_pixels
    candidate_pooling: str | None = None  # None keeps the checkpoint's setting; last | mean | late | multi
    memory_slots: int | None = None  # vectors per candidate for candidate_pooling=multi (default: config's 4)
    multi_vector_version: int | None = None  # new multi heads default to v3; explicit override upgrades pooling
    multi_content_loss_weight: float = 0.1
    multi_attention_overlap_weight: float = 0.01
    multi_content_temperature: float = 0.05
    multi_log_every: int = 10  # optimizer updates; 0 disables detailed multi logging
    train_vision: bool = False  # add (or keep training) a LoRA on the vision tower (lora mode only)
    new_module_lr_scale: float = 20.0  # learning-rate multiplier for modules added in this run (late / mixer)
    vision_lr_scale: float = 1.0  # learning-rate multiplier for the vision-tower LoRA (--train-vision); it adapts a pretrained tower, so no boost
    seed: int = 42
    device: str = "cpu"

    def validate(self) -> None:
        if self.mode not in {"head", "lora"}:
            raise ValueError("mode must be head or lora")
        if self.truncation not in {"error", "truncate"}:
            raise ValueError("truncation must be error or truncate")
        for name in ("max_state_length", "max_option_length"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None")
        for name in ("epochs", "batch_size", "gradient_accumulation", "option_chunk_size", "option_batch_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.num_workers) is not int or self.num_workers < 0:
            raise ValueError("num_workers must be a nonnegative integer")
        if type(self.save_every) is not int or self.save_every < 0:
            raise ValueError("save_every must be a nonnegative integer (0 disables periodic saves)")
        if self.multi_vector_version is not None and self.multi_vector_version not in (1, 2, 3):
            raise ValueError("multi_vector_version must be 1, 2 or 3")
        if self.memory_slots is not None and (type(self.memory_slots) is not int or self.memory_slots < 2):
            raise ValueError("memory_slots must be an integer >= 2")
        if type(self.multi_log_every) is not int or self.multi_log_every < 0:
            raise ValueError("multi_log_every must be a nonnegative integer")
        for name in ("multi_content_loss_weight", "multi_attention_overlap_weight"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(self.multi_content_temperature) or self.multi_content_temperature <= 0:
            raise ValueError("multi_content_temperature must be finite and positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")


def configure_trainable(model: nn.Module, mode: str, gradient_checkpointing: bool = False,
                        train_vision: bool = False) -> list[tuple[str, nn.Parameter]]:
    """Gradient checkpointing recomputes the forward pass during backward (~1.5x step time); with a
    4B model at batch 1 on 80 GB it is not needed, so it is off unless asked for."""
    if mode not in {"head", "lora"}:
        raise ValueError("mode must be head or lora")
    model.requires_grad_(False)
    for module in (model.context_proj, model.option_proj, model.core, getattr(model, "mixer", None), getattr(model, "late", None),
                   getattr(model, "multi", None), getattr(model, "encoder_interaction", None)):
        if module is not None:
            module.requires_grad_(True)
    model.backbone.cfg.tune_mode = "frozen" if mode == "head" else "lora"
    if mode == "lora":
        lora_parameters = [(name, param) for name, param in model.backbone.model.named_parameters()
                           if ".lora_" in name]
        if not lora_parameters:
            raise ValueError("lora mode requires a checkpoint containing a loaded LoRA adapter")
        for name, parameter in lora_parameters:
            vision = ".visual." in f".{name}."
            parameter.requires_grad_((not vision) or train_vision)
        model.backbone.cfg.gradient_checkpointing = bool(gradient_checkpointing)  # read by the prefix-shared path
        if gradient_checkpointing and hasattr(model.backbone.model, "gradient_checkpointing_enable"):
            model.backbone.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        elif not gradient_checkpointing and hasattr(model.backbone.model, "gradient_checkpointing_disable"):
            # Updating the config alone does not turn off checkpointing enabled during loading.
            model.backbone.model.gradient_checkpointing_disable()
        if hasattr(model.backbone.model, "enable_input_require_grads"):
            model.backbone.model.enable_input_require_grads()
        # The adapter weights stay fp32 (the optimizer's master copy) but take bf16 inputs under the
        # autocast of train_epoch: without this, peft casts every layer's activations to fp32 and
        # back and runs the two small matmuls in fp32 -- about 40% of a training step on a 4B model
        # (fp32 GEMMs, casts, and ten thousand extra kernel launches).
        try:
            from peft.tuners.tuners_utils import BaseTunerLayer
            for module in model.backbone.model.modules():
                if isinstance(module, BaseTunerLayer) and hasattr(module, "cast_input_dtype_enabled"):
                    module.cast_input_dtype_enabled = False
        except ImportError:
            pass
    return [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]


def _autocast(device: torch.device):
    """bf16 autocast on CUDA (the backbone is bf16; fp32 adapter and head weights are cast per op)."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    import contextlib
    return contextlib.nullcontext()


def _to_device(batch, device: torch.device):
    if isinstance(batch, dict):
        return {key: _to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, list):
        return [_to_device(value, device) for value in batch]
    return batch.to(device, non_blocking=True) if torch.is_tensor(batch) else batch


class Distributed:
    """torchrun context: rank/world size, gradient averaging, scalar reduction. A no-op without torchrun."""

    def __init__(self):
        import os
        self.rank = int(os.environ.get("RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.active = self.world_size > 1
        if self.active:
            import torch.distributed as dist
            if torch.cuda.is_available():
                torch.cuda.set_device(self.local_rank)
            if not dist.is_initialized():
                if torch.cuda.is_available():
                    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{self.local_rank}"))
                else:
                    dist.init_process_group("gloo")

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def device(self, requested: str) -> str:
        if self.active and requested.startswith("cuda"):
            return f"cuda:{self.local_rank}"
        return requested

    def shard(self, items: list) -> list:
        return items[self.rank::self.world_size] if self.active else items

    def average_gradients(self, parameters) -> None:
        if not self.active:
            return
        import torch.distributed as dist
        for parameter in parameters:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.AVG)

    def reduce_max(self, value: int) -> int:
        if not self.active:
            return value
        import torch.distributed as dist
        tensor = torch.tensor([value], dtype=torch.int64, device="cuda" if torch.cuda.is_available() else "cpu")
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return int(tensor.item())

    def reduce_sum(self, *values: float) -> list[float]:
        if not self.active:
            return list(values)
        import torch.distributed as dist
        tensor = torch.tensor(values, dtype=torch.float64,
                              device="cuda" if torch.cuda.is_available() else "cpu")
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor.tolist()

    def barrier(self) -> None:
        if self.active:
            import torch.distributed as dist
            dist.barrier()


class _ListDataset(torch.utils.data.Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


def _loader(records: list[TrainingRecord], collator: TrainingCollator, options: TrainOptions,
            order: list[int]) -> torch.utils.data.DataLoader:
    """Batches in the given order; preprocessing (image decode, processor) runs in worker processes."""
    subset = [records[i] for i in order]
    # pin_memory=False: with pin_memory a pinning thread initialises a CUDA context in every worker
    # (on the process's default device, i.e. the first visible GPU), ~0.5 GB each -- 24 workers put
    # 12 GB of idle contexts on rank 0's card.  Host->device copies of a few MB per batch do not
    # need pinned memory.
    # multiprocessing_context="spawn": a *forked* worker inherits the parent's OpenMP and thread-pool
    # state (the parent has run torch CPU ops while loading the model) and deadlocks in the first
    # parallel region of the image processor; a spawned worker starts clean.  The collator and the
    # batcher are picklable for exactly this.
    return torch.utils.data.DataLoader(
        _ListDataset(subset), batch_size=options.batch_size, shuffle=False, collate_fn=collator,
        num_workers=options.num_workers, persistent_workers=False, pin_memory=False,
        prefetch_factor=4 if options.num_workers else None,
        multiprocessing_context="spawn" if options.num_workers else None,
        worker_init_fn=_worker_init if options.num_workers else None)


def _approx_tokens(value: Any) -> int:
    """Cheap size estimate of a segment value for length bucketing (no tokenizer, no image decode)."""
    if isinstance(value, str):
        return len(value) // 3 + 1
    if isinstance(value, Mapping):
        return len(str(value.get("text") or "")) // 3 + 1 + 320 * len(value.get("images") or ())
    return 1


def _record_size(record: TrainingRecord) -> int:
    """Estimated step cost, not token count: the state is one long sequence whose attention cost
    grows with its square, the options are many short ones, so a 4k-token state costs several times
    a 4k-token candidate set.  Rows bucketed by this land in batches of similar wall time."""
    state = _approx_tokens(record.state)
    return state + state * state // 1024 + sum(_approx_tokens(o) for o in record.options)


def _bucketed(records: list[TrainingRecord], order: list[int], batch_size: int, rng: random.Random,
              window: int = 64, world: int = 1, rank: int = 0) -> list[int]:
    """Reorder a shuffled epoch so that rows in one batch have similar size, and so that the `world`
    batches the ranks run at the same step have similar size too.  Within windows of `window`
    batches, sort by estimated size, cut batches, group `world` consecutive batches into one step,
    shuffle the steps, and hand batch `rank` of every step to this rank.  Padding drops from
    `max-length` to `near-equal-length`, and a data-parallel step no longer waits for whichever
    rank drew the heaviest batch (gradients are averaged every batch).  Deterministic in `rng`."""
    if batch_size <= 1 and world <= 1:
        return order
    span = batch_size * window
    batches = []
    for start in range(0, len(order), span):
        chunk = sorted(order[start:start + span], key=lambda i: -_record_size(records[i]))
        batches.extend(chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size))
    steps = [batches[i:i + world] for i in range(0, len(batches), world)]
    rng.shuffle(steps)
    mine = []
    for step in steps:
        if rank < len(step):  # the last step may be short; the step-count agreement below covers it
            mine.extend(step[rank])
    return mine


def _worker_init(_worker_id: int) -> None:
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the worker only decodes images and tokenises; never touch a GPU
    torch.set_num_threads(1)  # no OpenMP parallel regions in a worker; the batcher's own thread pool overlaps images


def save_light_checkpoint(wrapper, directory: str | Path, note: dict | None = None) -> Path:
    """Head + LoRA adapter + a config that points at the source backbone: loadable with
    Iris.from_pretrained, small enough to write every few hundred steps."""
    import yaml
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    model = wrapper.model
    config = copy.deepcopy(wrapper.config.to_dict())
    cfg = config["model"]
    cfg["backbone"] = str(Path(model.backbone.cfg.backbone).resolve()) if Path(model.backbone.cfg.backbone).exists() \
        else model.backbone.cfg.backbone
    cfg["head_path"] = "head.pt"
    cfg["gradient_checkpointing"] = False
    model.save_head(out / "head.pt")
    encoder = model.backbone.model
    if hasattr(encoder, "peft_config"):
        encoder.save_pretrained(out / "backbone_adapter", safe_serialization=True)
        cfg["tune_mode"], cfg["adapter_path"] = "lora", "backbone_adapter"
    else:
        cfg["tune_mode"], cfg["adapter_path"] = "frozen", None
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    if note:
        _write_json(out / "note.json", note)
    return out


def train_epoch(model: nn.Module, records: list[TrainingRecord], collator: TrainingCollator,
                optimizer: torch.optim.Optimizer, options: TrainOptions, epoch: int,
                dist: Distributed | None = None, truncation_counter: dict | None = None,
                on_step=None) -> float:
    dist = dist or Distributed()
    model.train()
    if options.mode == "head":
        model.backbone.eval()
    ordered = list(range(len(records)))
    rng = random.Random(options.seed + epoch)
    rng.shuffle(ordered)
    if options.bucket_by_length:
        # bucketing is done on the whole epoch with the same rng on every rank, so the ranks agree on
        # the step structure; each rank then takes its batch of every step
        mine = _bucketed(records, ordered, options.batch_size, random.Random(options.seed + epoch),
                         world=dist.world_size, rank=dist.rank)
    else:
        mine = dist.shard(ordered)
    trainable = [p for p in model.parameters() if p.requires_grad]
    device = torch.device(options.device)
    loader = _loader(records, collator, options, mine)
    from tqdm import tqdm
    progress = tqdm(total=len(mine), desc=f"epoch {epoch + 1}", unit="row", dynamic_ncols=True,
                    disable=not dist.is_main)
    total, seen, steps = 0.0, 0, 0
    component_totals = {name: 0.0 for name in ("main", "content", "overlap")}
    optimizer.zero_grad(set_to_none=True)
    group_rows = 0
    # Every rank must take part in the same number of gradient-averaging rounds: shards differ by up
    # to one row, so one rank can end the epoch with a partial accumulation group that another rank
    # does not have, and the gradient all-reduce then has no partner (an NCCL timeout at the end of
    # the epoch).  The number of optimizer steps is agreed up front; a rank that runs out of rows
    # joins the remaining rounds with a zero gradient.
    rows_per_step = options.batch_size * options.gradient_accumulation
    planned_steps = dist.reduce_max(-(-len(mine) // rows_per_step))
    import os
    from time import perf_counter
    profile = bool(os.environ.get("IRIS_PROFILE"))

    def log_multi(step):
        if not dist.is_main or "multi_slot_vectors" not in outputs or not options.multi_log_every:
            return
        if step != 1 and step % options.multi_log_every and step != planned_steps:
            return
        stats = multi_learning_stats(outputs, batch, model, options.multi_content_temperature)
        stats.update({"epoch": epoch + 1, "optimizer_step": step, "rows_seen": seen,
                      "scope": "last_microbatch_train_before_update",
                      "running_losses": {name: value / max(seen, 1) for name, value in component_totals.items()}})
        print("\n[multi] " + json.dumps(stats, allow_nan=False), flush=True)

    tick = perf_counter()
    for batch in loader:
        data_wait = perf_counter() - tick
        batch_rows = batch.pop("size")
        truncated = batch.pop("truncated")
        if truncation_counter is not None:
            truncation_counter["state"] += truncated[0]
            truncation_counter["option"] += truncated[1]
        batch = _to_device(batch, device)
        with _autocast(device):
            outputs = model(batch)
        loss, components = supervised_loss(
            outputs, batch, multi_content_loss_weight=options.multi_content_loss_weight,
            multi_attention_overlap_weight=options.multi_attention_overlap_weight,
            multi_content_temperature=options.multi_content_temperature, return_components=True)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("training produced a nonfinite loss; no checkpoint was written")
        # equal weight per row inside the accumulation group
        (loss * batch_rows / (options.batch_size * options.gradient_accumulation)).backward()
        if profile:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            compute = perf_counter() - data_wait - tick
            state_len = int(batch["state_inputs"]["attention_mask"].sum(-1).max())
            option_tokens = sum(int(c["attention_mask"].sum()) for c in batch["option_chunks"])
            images = sum(int(c.get("image_grid_thw", torch.zeros(0, 3)).shape[0]) for c in batch["option_chunks"]) \
                + int(batch["state_inputs"].get("image_grid_thw", torch.zeros(0, 3)).shape[0])
            print(f"[rank {dist.rank}] data_wait={data_wait:.2f}s compute={compute:.2f}s state_tokens={state_len} "
                  f"option_tokens={option_tokens} chunks={len(batch['option_chunks'])} images={images} "
                  f"mem={torch.cuda.max_memory_allocated(device) / 2**30:.1f}G" if device.type == "cuda" else "", flush=True)
        values = torch.stack([loss.detach(), *(components[name].detach() for name in component_totals)]).float().cpu().tolist()
        total += values[0] * batch_rows
        for name, value in zip(component_totals, values[1:]):
            component_totals[name] += value * batch_rows
        seen += batch_rows
        group_rows += 1
        progress.update(batch_rows)
        postfix = {"loss": f"{total / seen:.4f}"}
        if "multi_slot_vectors" in outputs:
            postfix.update({name: f"{value / seen:.4f}" for name, value in component_totals.items()})
        progress.set_postfix(**postfix)
        if group_rows == options.gradient_accumulation:
            dist.average_gradients(trainable)
            log_multi(steps + 1)
            torch.nn.utils.clip_grad_norm_(trainable, options.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            group_rows, steps = 0, steps + 1
            if on_step is not None:
                on_step(steps, total / max(seen, 1))
        tick = perf_counter()
    while steps < planned_steps:  # the trailing partial group, and the rounds other ranks still owe
        dist.average_gradients(trainable)
        if seen:
            log_multi(steps + 1)
        torch.nn.utils.clip_grad_norm_(trainable, options.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        group_rows, steps = 0, steps + 1
        if on_step is not None:
            on_step(steps, total / max(seen, 1))
    progress.close()
    total, seen = dist.reduce_sum(total, seen)
    return total / max(seen, 1)


@torch.no_grad()
def evaluate_loss(model: nn.Module, records: list[TrainingRecord], collator: TrainingCollator,
                  options: TrainOptions, dist: Distributed | None = None,
                  truncation_counter: dict | None = None) -> float:
    dist = dist or Distributed()
    model.eval()
    mine = dist.shard(list(range(len(records))))
    loader = _loader(records, collator, options, mine)
    from time import perf_counter
    from tqdm import tqdm
    if dist.is_main:
        print(f"validation: {len(records)} rows ({len(mine)} on this rank), forward only", flush=True)
    started = perf_counter()
    total, seen = 0.0, 0
    progress = tqdm(total=len(mine), desc="validation", unit="row", dynamic_ncols=True, disable=not dist.is_main)
    for batch in loader:
        batch_rows = batch.pop("size")
        truncated = batch.pop("truncated")
        if truncation_counter is not None:
            truncation_counter["state"] += truncated[0]
            truncation_counter["option"] += truncated[1]
        batch = _to_device(batch, torch.device(options.device))
        with _autocast(torch.device(options.device)):
            outputs = model(batch)
        total += float(supervised_loss(
            outputs, batch, multi_content_loss_weight=options.multi_content_loss_weight,
            multi_attention_overlap_weight=options.multi_attention_overlap_weight,
            multi_content_temperature=options.multi_content_temperature)) * batch_rows
        seen += batch_rows
        progress.update(batch_rows)
        progress.set_postfix(loss=f"{total / max(seen, 1):.4f}")
    progress.close()
    total, seen = dist.reduce_sum(total, seen)
    if dist.is_main:
        print(f"validation_loss {total / max(seen, 1):.4f} over {int(seen)} rows in {perf_counter() - started:.0f}s", flush=True)
    return total / max(seen, 1)


def _resume_settings(options: TrainOptions) -> dict[str, Any]:
    result = asdict(options)
    result.pop("epochs")
    return result


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _remove_source_paths(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _remove_source_paths(item) for key, item in value.items()
                if key not in {"_name_or_path", "name_or_path"}}
    if isinstance(value, list):
        return [_remove_source_paths(item) for item in value]
    return value


def _snapshot_backbone(source: str, destination: Path, revision: str | None = None) -> str:
    source_path = Path(source)
    if not source_path.is_dir():
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", source):
            raise ValueError("backbone must resolve to a local safetensors directory or a Hub repository ID")
        from huggingface_hub import snapshot_download
        source_path = Path(snapshot_download(
            repo_id=source, revision=revision,
            allow_patterns=["config.json", "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
                            "processor_config.json", "chat_template.json", "chat_template.jinja", "tokenizer.json",
                            "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                            "*.safetensors", "*.safetensors.index.json"]))
    if source_path.is_dir():


        assets = [path for path in source_path.iterdir() if path.is_file() and
                  (path.name in {"config.json", "generation_config.json", "preprocessor_config.json",
                                 "video_preprocessor_config.json", "processor_config.json", "chat_template.json",
                                 "chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                                 "merges.txt", "special_tokens_map.json"} or
                   path.name.endswith((".safetensors", ".safetensors.index.json")))]
        if not any(path.name.endswith(".safetensors") for path in assets):
            raise ValueError("local backbone export requires safetensors weights")
        destination.mkdir()
        for path in assets:
            if path.suffix == ".json" and path.name != "tokenizer.json":  # tokenizer.json is large and has no paths
                content = json.loads(path.read_text(encoding="utf-8"))

                _write_json(destination / path.name, _remove_source_paths(content))
            else:
                shutil.copy2(path, destination / path.name)
        return "backbone"
    raise ValueError("backbone snapshot could not be resolved")


def save_training_checkpoint(wrapper, output: str | Path, optimizer, options: TrainOptions,
                             train: list[TrainingRecord], validation: list[TrainingRecord],
                             history: list[dict[str, Any]], names: list[str]) -> Path:

    import yaml
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if any(p.is_file() for p in out.iterdir()):
        raise FileExistsError(f"{out} already holds files; choose a new directory")
    model = wrapper.model
    config = copy.deepcopy(wrapper.config.to_dict())
    cfg = config["model"]
    revision = getattr(getattr(model.backbone.model, "config", None), "_commit_hash", None)
    cfg["backbone"] = _snapshot_backbone(model.backbone.cfg.backbone, out / "backbone", revision)
    cfg["head_path"] = "head.pt"
    cfg["tokenizer_path"] = "tokenizer"
    cfg["train_vision"] = False
    cfg["gradient_checkpointing"] = options.mode == "lora"
    config["data"].update({"max_state_length": options.max_state_length,
                           "max_option_length": options.max_option_length,
                           "media_root": None})
    model.save_head(out / "head.pt")
    model.processor.save_pretrained(out / "tokenizer")
    tokenizer_config = out / "tokenizer" / "tokenizer_config.json"
    if tokenizer_config.exists():
        content = json.loads(tokenizer_config.read_text(encoding="utf-8"))
        _write_json(tokenizer_config, _remove_source_paths(content))
    encoder = model.backbone.model
    if hasattr(encoder, "peft_config"):
        encoder.save_pretrained(out / "backbone_adapter", safe_serialization=True)
        (out / "backbone_adapter" / "README.md").write_text(
            "# Iris adapter\n\nLoad this adapter through the parent Iris checkpoint.\n", encoding="utf-8")
        adapter_config = out / "backbone_adapter" / "adapter_config.json"
        content = json.loads(adapter_config.read_text(encoding="utf-8"))
        content["base_model_name_or_path"] = cfg["backbone"]
        _write_json(adapter_config, content)

        cfg["tune_mode"] = "lora"
        cfg["adapter_path"] = "backbone_adapter"
    else:
        cfg["tune_mode"] = "frozen"
        cfg["adapter_path"] = None
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    state = {"optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    torch.save(state, out / "trainer_state.pt")
    manifest = {"format_version": 1, "completed_epochs": options.epochs,
                "settings": _resume_settings(options), "train_digest": _digest(train),
                "validation_digest": _digest(validation), "parameter_names": names,
                "history": history,
                "files": {str(path.relative_to(out)): _file_sha256(path)
                          for path in out.rglob("*") if path.is_file()}}
    _write_json(out / "training.json", manifest)
    return out


def _load_resume(path: Path, options: TrainOptions, train: list[TrainingRecord],
                 validation: list[TrainingRecord], names: list[str], optimizer) -> dict[str, Any]:
    manifest = json.loads((path / "training.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError("unsupported training checkpoint format")
    # These options did not exist for v1/v2 checkpoints. Their defaults leave those
    # architectures/objectives unchanged, so old completed runs can still resume.
    stored_settings = dict(manifest.get("settings", {}))
    defaults = TrainOptions()
    for name in ("multi_vector_version", "multi_content_loss_weight", "multi_attention_overlap_weight",
                 "multi_content_temperature", "multi_log_every"):
        stored_settings.setdefault(name, getattr(defaults, name))
    for key, expected in (("settings", _resume_settings(options)), ("train_digest", _digest(train)),
                          ("validation_digest", _digest(validation)), ("parameter_names", names)):
        if (stored_settings if key == "settings" else manifest.get(key)) != expected:
            raise ValueError(f"resume verification failed: {key} differs")
    completed = manifest.get("completed_epochs")
    if type(completed) is not int or not 0 <= completed < options.epochs:
        raise ValueError("epochs must exceed the checkpoint's completed epoch count")
    files = manifest.get("files", {})
    if not {"config.yaml", "head.pt", "trainer_state.pt"}.issubset(files):
        raise ValueError("resume checkpoint has an incomplete file manifest")
    for relative, expected_hash in files.items():
        target = (path / relative).resolve()
        if not target.is_relative_to(path.resolve()) or not target.is_file():
            raise ValueError("resume manifest contains a missing or external file")
        if _file_sha256(target) != expected_hash:
            raise ValueError(f"resume checkpoint checksum mismatch: {relative}")
    state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        if not torch.cuda.is_available() or len(state["cuda_rng"]) != torch.cuda.device_count():
            raise ValueError("resume requires the saved CUDA device count")
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return manifest


def fine_tune(checkpoint: str | Path, train_data: str | Path | Iterable[Mapping[str, Any] | TrainingRecord],
              output_dir: str | Path, *, validation_data=None, options: TrainOptions | None = None,
              resume: bool = False) -> Path:

    from . import Iris
    options = options or TrainOptions()
    options.validate()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("output_dir already exists; choose a new directory")
    source = Path(checkpoint)
    if resume and (not source.is_dir() or not (source / "training.json").is_file()):
        raise ValueError("resume requires a local completed training output containing training.json")
    if source.exists() and (output_dir.resolve() == source.resolve()
                            or source.resolve() in output_dir.resolve().parents):
        raise ValueError("output_dir must be outside the source checkpoint")

    def records(data):
        if isinstance(data, (str, Path)):
            return read_jsonl(data)
        return [normalize_record(asdict(row) if isinstance(row, TrainingRecord) else row) for row in data]

    train = records(train_data)
    validation = records(validation_data) if validation_data is not None else []
    if not train:
        raise ValueError("training data is empty")
    if validation_data is not None and not validation:
        raise ValueError("validation data is empty")
    validate_holdout(train, validation)
    dist = Distributed()
    options = replace(options, device=dist.device(options.device))
    torch.manual_seed(options.seed)
    wrapper = Iris.from_pretrained(str(checkpoint), device=options.device,
                                  merge_lora=False, cache="none", max_pixels=options.max_pixels,
                                  min_pixels=options.min_pixels)
    options = replace(options,
                      max_state_length=options.max_state_length or wrapper.config.data.max_state_length,
                      max_option_length=options.max_option_length or wrapper.config.data.max_option_length)

    clear_cache = getattr(wrapper, "clear_cache", None)
    if clear_cache is not None:
        clear_cache()
    model = wrapper.model
    if options.candidate_conditioning is not None:
        model.model_cfg.candidate_conditioning = options.candidate_conditioning
        wrapper.config.model.candidate_conditioning = options.candidate_conditioning
    conditioning = model.model_cfg.candidate_conditioning
    if options.candidate_interaction is not None:
        model.model_cfg.candidate_interaction = options.candidate_interaction
        wrapper.config.model.candidate_interaction = options.candidate_interaction
        if options.candidate_interaction == "set" and model.mixer is None:
            from ._runtime.layers import CandidateSetMixer
            cfg = model.model_cfg
            model.mixer = CandidateSetMixer(int(cfg.projection_dim), depth=cfg.interaction_depth,
                                            num_heads=cfg.interaction_num_heads, ffn_ratio=cfg.decision_ffn_ratio,
                                            dropout=cfg.decision_dropout).to(model.context_proj.weight.device,
                                                                               model.context_proj.weight.dtype)
        elif options.candidate_interaction == "none":
            model.mixer = None
    fresh: set[str] = set()
    if options.encoder_interaction is not None and options.encoder_interaction != model.model_cfg.encoder_interaction:
        if options.encoder_interaction != "none":
            if conditioning != "state":
                raise ValueError("encoder_interaction needs candidate_conditioning=state")
            if model.encoder_interaction is not None:
                raise ValueError("this checkpoint already has a different encoder_interaction")
            model.enable_encoder_interaction(options.encoder_interaction)
            fresh.add("encoder_interaction")
        model.model_cfg.encoder_interaction = wrapper.config.model.encoder_interaction = options.encoder_interaction
    pooling_request = options.candidate_pooling
    if options.multi_vector_version is not None or options.memory_slots is not None:
        pooling_request = pooling_request or model.pooling
        if pooling_request != "multi":
            raise ValueError("multi_vector_version and memory_slots require candidate_pooling=multi")
    if pooling_request is not None:
        model.model_cfg.candidate_pooling = pooling_request
        wrapper.config.model.candidate_pooling = pooling_request
        dev, dt = model.context_proj.weight.device, model.context_proj.weight.dtype
        if pooling_request == "late" and model.late is None:
            from ._runtime.layers import LatePooling
            model.late = LatePooling(int(model.model_cfg.projection_dim), num_heads=model.model_cfg.late_num_heads).to(dev, dt)
            fresh.add("late")
        elif pooling_request == "multi":
            from ._runtime.layers import MultiVectorPooling
            slots = int(options.memory_slots or model.model_cfg.memory_slots)
            version = options.multi_vector_version or (model.multi.version if model.multi is not None else 3)
            model.model_cfg.memory_slots = wrapper.config.model.memory_slots = slots
            model.model_cfg.multi_vector_version = wrapper.config.model.multi_vector_version = version
            model.late = None
            if model.multi is None or model.multi.version != version or model.multi.slots != slots:
                model.multi = MultiVectorPooling(int(model.model_cfg.projection_dim), slots=slots,
                                                 num_heads=model.model_cfg.late_num_heads, version=version).to(dev, dt)
                model.core.configure_memory_slots(slots, version=version)
                fresh.add("multi"); fresh.add("core.slot_bias")
        if pooling_request in ("last", "mean"):
            model.late = None; model.multi = None
    if options.candidate_interaction == "set" and "mixer" not in fresh and model.mixer is not None and not any(
            p.abs().sum() > 0 for p in [model.mixer.blocks[0]["o_proj"].weight]):
        fresh.add("mixer")
    if options.train_vision:
        if options.mode != "lora":
            raise ValueError("--train-vision needs --mode lora")
        if model.backbone.add_vision_lora():
            fresh.add("backbone.model")  # only the vision adapter's parameters are fresh; filtered below
    parameters = configure_trainable(model, options.mode, options.gradient_checkpointing, options.train_vision)
    names = [name for name, _ in parameters]
    vision_names: set[str] = set()
    if "backbone.model" in fresh:
        fresh.discard("backbone.model")
        vision_names = {n for n in names if ".visual." in f".{n}." and ".lora_" in n}
    is_fresh = lambda name: any(name == f or name.startswith(f + ".") for f in fresh)  # noqa: E731
    groups = [{"params": [p for n, p in parameters if not is_fresh(n) and n not in vision_names], "lr": options.learning_rate}]
    if fresh:
        groups.append({"params": [p for n, p in parameters if is_fresh(n)], "lr": options.learning_rate * options.new_module_lr_scale})
        if dist.rank == 0:
            print(f"fresh modules {sorted(fresh)} at lr x{options.new_module_lr_scale:g}", flush=True)
    if vision_names:
        groups.append({"params": [p for n, p in parameters if n in vision_names], "lr": options.learning_rate * options.vision_lr_scale})
        if dist.rank == 0:
            print(f"vision LoRA: {len(vision_names)} tensors at lr x{options.vision_lr_scale:g}", flush=True)
            if "multi" in fresh:
                description = {1: "legacy pooling", 2: "centred token reads, weighted-mean fusion",
                               3: "competitive token reads, fp32 residuals, content ranking supervision"}
                print(f"multi-vector v{model.multi.version}: {description[model.multi.version]}", flush=True)
    multi_v3 = model.multi is not None and model.multi.version == 3
    if multi_v3 and dist.is_main:
        print(f"multi objectives: content_weight={options.multi_content_loss_weight:g} "
              f"overlap_weight={options.multi_attention_overlap_weight:g} "
              f"temperature={options.multi_content_temperature:g} log_every={options.multi_log_every} updates", flush=True)
    optimizer = torch.optim.AdamW(groups, lr=options.learning_rate, weight_decay=options.weight_decay)
    collator = TrainingCollator(model.batcher, options.max_state_length, options.max_option_length,
                                options.truncation, options.option_chunk_size, options.option_batch_tokens,
                                options.media_root or wrapper.media_root, candidate_conditioning=conditioning,
                                identify_duplicate_options=multi_v3,
                                align_chunks_to_rows=model.encoder_interaction is not None)
    start_epoch, history = 0, []
    if resume:
        manifest = _load_resume(wrapper.checkpoint_dir, options, train, validation, names, optimizer)
        start_epoch, history = manifest["completed_epochs"], manifest["history"]
    for epoch in range(start_epoch, options.epochs):
        counter = {"state": 0, "option": 0}

        def on_step(step: int, running_loss: float, _epoch=epoch):
            if options.save_every and step % options.save_every == 0 and dist.is_main:
                target = output_dir / f"epoch{_epoch + 1}-step{step}"
                save_light_checkpoint(wrapper, target, {"epoch": _epoch + 1, "step": step, "running_loss": running_loss})
                print(f"saved {target}", flush=True)

        loss = train_epoch(model, train, collator, optimizer, options, epoch, dist, counter, on_step)
        metrics = {"epoch": epoch + 1, "train_loss": loss}
        if options.truncation == "truncate":
            state_t, option_t = dist.reduce_sum(counter["state"], counter["option"])
            metrics["train_truncated_state_tokens"] = int(state_t)
            metrics["train_truncated_option_tokens"] = int(option_t)
        if validation:
            counter = {"state": 0, "option": 0}
            metrics["validation_loss"] = evaluate_loss(model, validation, collator, options, dist, counter)
            if options.truncation == "truncate":
                state_t, option_t = dist.reduce_sum(counter["state"], counter["option"])
                metrics["validation_truncated_state_tokens"] = int(state_t)
                metrics["validation_truncated_option_tokens"] = int(option_t)
        history.append(metrics)
        if dist.is_main:
            print(json.dumps(metrics, allow_nan=False), flush=True)
    model.eval()
    if clear_cache is not None:
        clear_cache()
    if not dist.is_main:
        dist.barrier()
        return output_dir
    result = save_training_checkpoint(wrapper, output_dir, optimizer, options, train,
                                      validation, history, names)
    dist.barrier()
    return result


def main(argv: list[str] | None = None) -> None:
    import faulthandler
    import signal
    import sys
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)  # `kill -USR1 <pid>`: where is it?
    parser = argparse.ArgumentParser(description="Fine-tune Iris on your own labeled examples")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Jeva or Iris checkpoint directory or Hub repository")
    source.add_argument("--resume-from", help="Completed training output to resume into a new directory")
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--train-data", help="Your training JSONL")
    data.add_argument("--dataset", help="Hugging Face dataset repository or local dataset")
    parser.add_argument("--dataset-name")
    parser.add_argument("--train-split", help="Explicit HF training split")
    parser.add_argument("--validation-split", help="Explicit separate HF validation split")
    parser.add_argument("--column-map", help='JSON object mapping canonical fields to HF columns')
    parser.add_argument("--validation-data", help="Separate validation JSONL; never selected automatically")
    parser.add_argument("--output-dir", required=True, help="New checkpoint directory")
    defaults = TrainOptions()
    for name in asdict(defaults):
        default = getattr(defaults, name)
        if isinstance(default, bool):
            parser.add_argument("--" + name.replace("_", "-"), action="store_true", default=default)
            continue
        kwargs = {"default": default, "type": type(default) if default is not None
                  else (str if name in ("media_root", "candidate_conditioning", "candidate_interaction", "candidate_pooling", "encoder_interaction") else int)}
        if name == "candidate_conditioning":
            kwargs["choices"] = ["none", "state", "state_concat"]
        if name == "candidate_interaction":
            kwargs["choices"] = ["none", "set"]
        if name == "candidate_pooling":
            kwargs["choices"] = ["last", "mean", "late", "multi"]
        if name == "encoder_interaction":
            kwargs["choices"] = ["none", "gdn", "lastkv", "both"]
        if name == "mode":
            kwargs["choices"] = ["head", "lora"]
        if name == "truncation":
            kwargs["choices"] = ["error", "truncate"]
        parser.add_argument("--" + name.replace("_", "-"), **kwargs)
    args = parser.parse_args(argv)
    if args.dataset:
        if not args.train_split or not args.column_map:
            parser.error("--dataset requires --train-split and --column-map")
        if args.validation_data and args.validation_split:
            parser.error("choose --validation-data or --validation-split")
        try:
            columns = json.loads(args.column_map)
            if not isinstance(columns, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                       for k, v in columns.items()):
                raise ValueError("--column-map must be an object of string values")
        except ValueError as exc:
            parser.error(str(exc))
        train = read_hf_dataset(args.dataset, name=args.dataset_name, split=args.train_split, columns=columns)
        validation = (read_hf_dataset(args.dataset, name=args.dataset_name, split=args.validation_split,
                                     columns=columns) if args.validation_split else args.validation_data)
    else:
        if args.train_split or args.validation_split or args.column_map or args.dataset_name:
            parser.error("HF mapping options require --dataset")
        train, validation = args.train_data, args.validation_data
    options = TrainOptions(**{name: getattr(args, name) for name in asdict(defaults)})
    output = fine_tune(args.resume_from or args.model, train, args.output_dir,
                       validation_data=validation, options=options, resume=bool(args.resume_from))
    import os
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"Saved checkpoint: {output}")


if __name__ == "__main__":
    main()
