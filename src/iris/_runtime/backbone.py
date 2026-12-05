"""Multimodal text encoder.

Jeva loads Qwen3.5 (a vision-language checkpoint) and keeps only `language_model`, discarding the
vision tower.  Iris keeps the whole model: `visual` encodes image patches that the processor
inserted at `<|image_pad|>` positions, `language_model` reads the mixed sequence, and the same
last-token pooling as Jeva produces one vector per segment.  The vision tower is frozen; LoRA
is restricted to `language_model` so a Jeva adapter (trained on the text-only layout) can be
loaded by remapping its keys under `language_model.`.
"""
from __future__ import annotations

import json
import re
import types
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
LM_PREFIX = "base_model.model.language_model."
TEXT_ONLY_PREFIX = "base_model.model."
VISUAL_PATTERN = re.compile(r"(^|\.)visual(\.|$)")


def _saved_adapter_keys(adapter_path: str) -> set[str]:
    safe_path = Path(adapter_path) / "adapter_model.safetensors"
    if safe_path.is_file():
        from safetensors import safe_open

        with safe_open(str(safe_path), framework="pt", device="cpu") as handle:
            return set(handle.keys())
    from peft.utils.save_and_load import load_peft_weights

    return set(load_peft_weights(adapter_path, device="cpu"))


def _lora_keys(keys) -> set[str]:
    return {key for key in keys if ".lora_" in key}


def adapter_layout(keys: set[str]) -> str:
    lora = _lora_keys(keys)
    if lora and all(key.startswith(LM_PREFIX) for key in lora):
        return "qwen35_wrapper"
    if lora and all(key.startswith(TEXT_ONLY_PREFIX + "layers.") for key in lora):
        return "qwen35_text_only"
    raise ValueError("Unsupported or mixed LoRA key hierarchy; refusing a partial load. "
                     f"Sample keys: {sorted(lora or keys)[:3]}")


def language_model_targets(target_modules) -> str:
    """A PEFT regex that matches the requested projections inside `language_model` only."""
    if isinstance(target_modules, str):
        return target_modules
    names = "|".join(re.escape(name) for name in target_modules)
    return rf".*language_model.*\.({names})"


def _patch_embed_as_linear(visual) -> bool:
    """Run the patch-embedding Conv3d as a matmul.

    The conv has kernel == stride (non-overlapping patches), so on the flattened [N, C*T*P*P]
    patches it is exactly `x @ W.view(out, -1).T + b`.  cuDNN's bf16 Conv3d for this shape can
    take seconds per image on some GPUs (observed: 5 s for 784 patches on an A800); the matmul
    takes milliseconds.  Weights and state_dict keys are untouched: only the module's forward
    is replaced.
    """
    proj = getattr(getattr(visual, "patch_embed", None), "proj", None)
    proj = getattr(proj, "base_layer", proj)  # a peft wrapper (checkpoints trained with a LoRA on the patch embedding)
    if not isinstance(proj, nn.Conv3d) or tuple(proj.kernel_size) != tuple(proj.stride) or proj.padding != (0, 0, 0):
        return False
    out_channels = proj.out_channels

    def forward(self, hidden_states):
        flat = hidden_states.reshape(hidden_states.shape[0], -1)
        weight = self.weight.reshape(out_channels, -1).to(flat.dtype)
        bias = self.bias.to(flat.dtype) if self.bias is not None else None
        return F.linear(flat, weight, bias).view(flat.shape[0], out_channels, 1, 1, 1)

    proj.forward = types.MethodType(forward, proj)
    return True


class MultimodalBackbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        dtype = DTYPES.get(cfg.torch_dtype, torch.bfloat16)

        from transformers import AutoModel, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            cfg.tokenizer_path or cfg.backbone, trust_remote_code=cfg.trust_remote_code,
            local_files_only=cfg.local_files_only)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        self.tokenizer.padding_side = "right"

        kwargs = dict(pretrained_model_name_or_path=cfg.backbone, trust_remote_code=cfg.trust_remote_code,
                      local_files_only=cfg.local_files_only)
        try:
            self.model = AutoModel.from_pretrained(dtype=dtype, **kwargs)
        except TypeError:
            self.model = AutoModel.from_pretrained(torch_dtype=dtype, **kwargs)
        if not hasattr(self.model, "visual") or not hasattr(self.model, "language_model"):
            raise ValueError(f"{cfg.backbone} is not a vision-language model with `visual` + `language_model`; "
                             "Iris needs one (Qwen3.5 / Qwen3-VL family)")
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
        if hasattr(self.model.language_model.config, "use_cache"):
            self.model.language_model.config.use_cache = False

        self._adapter_keys = None
        if cfg.tune_mode == "lora" and getattr(cfg, "adapter_path", None):
            self._adapter_keys = _saved_adapter_keys(cfg.adapter_path)

        if cfg.tune_mode == "frozen":
            self.model.requires_grad_(False)
        elif cfg.tune_mode == "lora":
            self._attach_lora(cfg)
        elif cfg.tune_mode == "full":
            self.model.requires_grad_(True)
        else:
            raise ValueError(f"unknown tune_mode={cfg.tune_mode}")
        self._freeze_visual(train_vision=getattr(cfg, "train_vision", False))
        self.patch_embed_as_linear = _patch_embed_as_linear(self.model.visual)

        if cfg.gradient_checkpointing and cfg.tune_mode != "frozen":
            if hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
        self.hidden_size = self._hidden_size()

    # ---- adapters ------------------------------------------------------------------------
    def _freeze_visual(self, *, train_vision: bool) -> None:
        if train_vision:
            return
        for name, parameter in self.model.named_parameters():
            if VISUAL_PATTERN.search(name) and f".{self.VISION_ADAPTER}." not in f".{name}.":
                parameter.requires_grad_(False)

    VISION_ADAPTER = "vision"
    # Transformer blocks and the merger only: the patch-embedding Conv3d (`visual.patch_embed.proj`) is excluded, since
    # a LoRA on it hides the module from the matmul fast path and adds a cuDNN Conv3d per image.
    VISION_TARGETS = r".*visual\.(blocks|merger)\..*(qkv|proj|linear_fc1|linear_fc2)$"

    def add_vision_lora(self, r: int = 16, alpha: int = 32, dropout: float = 0.0) -> bool:
        """Add a LoRA adapter on the vision tower's attention and MLP projections (a second peft
        adapter, active together with the language-model one).  Returns False if already present."""
        from peft import LoraConfig, TaskType

        model = self.model
        if not hasattr(model, "peft_config"):
            raise RuntimeError("vision LoRA requires the language-model LoRA to be attached first")
        if self.VISION_ADAPTER in model.peft_config:
            return False
        lcfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=self.VISION_TARGETS,
                          bias="none", task_type=TaskType.FEATURE_EXTRACTION)
        model.add_adapter(self.VISION_ADAPTER, lcfg)
        model.base_model.set_adapter(list(model.peft_config))
        for name, parameter in model.named_parameters():  # the new adapter's weights are trainable
            if ".lora_" in name and f".{self.VISION_ADAPTER}." in name:
                parameter.requires_grad_(True)
        return True

    def _load_vision_lora(self, adapter_path: str) -> None:
        """Load the vision adapter saved alongside the language-model one, if any."""
        vision = Path(adapter_path) / self.VISION_ADAPTER
        if (vision / "adapter_config.json").is_file() and self.VISION_ADAPTER not in self.model.peft_config:
            self.model.load_adapter(str(vision), adapter_name=self.VISION_ADAPTER, is_trainable=True)
            self.model.base_model.set_adapter(list(self.model.peft_config))

    def _attach_lora(self, cfg):
        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except ImportError as exc:
            raise RuntimeError("LoRA requested but peft is not installed") from exc

        if cfg.adapter_path:
            self._load_adapter(cfg.adapter_path)
            self._load_vision_lora(cfg.adapter_path)
            return
        lcfg = LoraConfig(r=cfg.lora.r, lora_alpha=cfg.lora.alpha, lora_dropout=cfg.lora.dropout,
                          target_modules=language_model_targets(cfg.lora.target_modules),
                          bias="none", task_type=TaskType.FEATURE_EXTRACTION)
        self.model = get_peft_model(self.model, lcfg)

    def _load_adapter(self, adapter_path: str) -> None:
        """Load a wrapper-layout adapter directly, or remap a Jeva text-only adapter into the full model."""
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model, set_peft_model_state_dict
        from peft.utils.save_and_load import get_peft_model_state_dict, load_peft_weights

        layout = adapter_layout(self._adapter_keys)
        if layout == "qwen35_wrapper":
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message=r".*missing adapter keys.*")
                try:
                    self.model = PeftModel.from_pretrained(self.model, adapter_path, is_trainable=True)
                except UserWarning as exc:
                    raise RuntimeError(f"Incomplete LoRA load from {adapter_path}: {str(exc)[:600]}") from exc
            self._verify(adapter_path, get_peft_model_state_dict(self.model, save_embedding_layers=False))
            return

        # Jeva text-only layout: base_model.model.layers.N... -> base_model.model.language_model.layers.N...
        raw = json.loads((Path(adapter_path) / "adapter_config.json").read_text(encoding="utf-8"))
        lcfg = LoraConfig(r=int(raw["r"]), lora_alpha=int(raw["lora_alpha"]),
                          lora_dropout=float(raw.get("lora_dropout", 0.0)),
                          target_modules=language_model_targets(raw["target_modules"]),
                          bias=raw.get("bias", "none"), task_type=TaskType.FEATURE_EXTRACTION,
                          use_rslora=bool(raw.get("use_rslora", False)))
        self.model = get_peft_model(self.model, lcfg)
        weights = load_peft_weights(adapter_path, device="cpu")
        remapped = {LM_PREFIX + key[len(TEXT_ONLY_PREFIX):]: value for key, value in weights.items()}
        result = set_peft_model_state_dict(self.model, remapped)
        unexpected = getattr(result, "unexpected_keys", None)
        if unexpected:
            raise RuntimeError(f"adapter keys not present in the multimodal model: {sorted(unexpected)[:3]}")
        actual = _lora_keys(get_peft_model_state_dict(self.model, save_embedding_layers=False))
        expected = {LM_PREFIX + key[len(TEXT_ONLY_PREFIX):] for key in _lora_keys(self._adapter_keys)}
        if actual != expected:
            raise RuntimeError(f"LoRA key mismatch after remapping: checkpoint-only={len(expected - actual)} "
                               f"{sorted(expected - actual)[:3]}, model-only={len(actual - expected)} "
                               f"{sorted(actual - expected)[:3]}")

    def _verify(self, adapter_path: str, state) -> None:
        actual, expected = _lora_keys(state), _lora_keys(self._adapter_keys)
        actual = {k for k in actual if ".visual." not in f".{k}."}; expected = {k for k in expected if ".visual." not in f".{k}."}
        if actual != expected:
            raise RuntimeError(f"LoRA key mismatch for {adapter_path}: checkpoint-only={len(expected - actual)}, "
                               f"model-only={len(actual - expected)}. Refusing a partial adapter load.")

    # ---- encoding ------------------------------------------------------------------------
    def prepare_inference_inputs(self, inputs: dict) -> dict:
        """Build image M-RoPE positions while the integer metadata is still on the CPU.

        Qwen's reference implementation loops over rows/images and reads scalar values.
        Running the same function after the transfer introduces a device synchronization
        for each read. No model computation or floating-point arithmetic is changed.
        """
        inner = self.model
        get_base = getattr(inner, "get_base_model", None)
        inner = get_base() if callable(get_base) else inner
        if (getattr(inner.config, "model_type", None) != "qwen3_5"
                or inputs.get("image_grid_thw") is None):
            return inputs
        positions, _ = inner.get_rope_index(
            inputs["input_ids"], mm_token_type_ids=inputs["mm_token_type_ids"],
            image_grid_thw=inputs["image_grid_thw"], attention_mask=inputs["attention_mask"])
        out = {**inputs, "position_ids": positions}
        from transformers.utils.generic import is_flash_attention_requested
        if not is_flash_attention_requested(inner.visual.config):
            from transformers.vision_utils import get_vision_cu_seqlens

            # SDPA splits Q/K/V by image in every vision layer. Keep its boundaries
            # on the CPU: the reference attention otherwise calls .tolist() on a
            # CUDA tensor three times per layer, serializing the entire pipeline.
            out["image_cu_seqlens"] = get_vision_cu_seqlens(inputs["image_grid_thw"])
        return out

    def _hidden_size(self) -> int:
        c = self.model.config
        for name in ("hidden_size", "d_model", "n_embd"):
            if hasattr(c, name):
                return int(getattr(c, name))
        if hasattr(c, "text_config") and hasattr(c.text_config, "hidden_size"):
            return int(c.text_config.hidden_size)
        raise ValueError("could not infer backbone hidden size")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.cfg.tune_mode == "frozen":
            self.model.eval()
        return self

    def _forward_hidden(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.model(**inputs, return_dict=True)
        hidden = getattr(out, "last_hidden_state", None)
        if hidden is None and getattr(out, "hidden_states", None):
            hidden = out.hidden_states[-1]
        if hidden is None:
            raise RuntimeError("backbone did not return last_hidden_state")
        return hidden

    def encode_tokens(self, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Last-layer hidden states [n, T, H] and the attention mask [n, T] (token-level candidate memory)."""
        if self.cfg.tune_mode == "frozen":
            with torch.no_grad():
                hidden = self._forward_hidden(inputs)
        else:
            hidden = self._forward_hidden(inputs)
        return hidden, inputs["attention_mask"]

    def encode(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.cfg.tune_mode == "frozen":
            with torch.no_grad():
                hidden = self._forward_hidden(inputs)
        else:
            hidden = self._forward_hidden(inputs)
        mask = inputs["attention_mask"]
        pooling = self.cfg.pooling
        if pooling == "last":
            last = mask.long().sum(dim=-1).sub(1).clamp_min(0)
            return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
        if pooling == "cls":
            return hidden[:, 0]
        if pooling == "mean":
            w = mask.to(dtype=hidden.dtype).unsqueeze(-1)
            return (hidden * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        raise ValueError(f"unknown pooling={pooling}")

    # ---- prefix-shared encoding (state-conditioned candidates) ----------------------------------
    def encode_prefix(self, inputs: dict) -> "Prefix":
        return PrefixEncoder(self).encode_prefix(inputs)

    def encode_with_prefix(self, prefix: "Prefix", rows: torch.Tensor, inputs: dict, *, return_tokens: bool = False):
        return PrefixEncoder(self).encode_with_prefix(prefix, rows, inputs, return_tokens=return_tokens)

    def prefix_language_model(self):
        """The Qwen3.5 text model the prefix-shared candidate pass runs (for encoder_interaction.py)."""
        return PrefixEncoder(self)._inner().language_model

    def save_adapter(self, path: str | Path):
        if self.cfg.tune_mode != "lora":
            return
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)

    def save_full_backbone(self, path: str | Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)


# ---- prefix-shared (state-conditioned) encoding --------------------------------------------------
# A candidate conditioned on the state is the sequence [state ; candidate].  Instead of re-running
# the state for every candidate, the state is run once with a KV/recurrent cache and every candidate
# continues from a *fork* of that cache (full-attention layers: the state's keys and values;
# linear-attention layers: the conv window and the recurrent state).  The fork is an index_select,
# so gradients from every candidate flow back into the shared state pass.  The state is left-padded
# so that the cached prefix of every row ends at the same column and contains no padding before the
# fork point; the candidates are right-padded as usual.  Positions continue from the state's last
# M-RoPE position, exactly as in the concatenated sequence.


@dataclass
class Prefix:
    """What a state leaves behind for its candidates."""
    pooled: torch.Tensor             # [B, H] hidden state of the state's last token
    mask: torch.Tensor               # [B, P] attention mask of the left-padded state
    next_position: torch.Tensor      # [B] first position id of a continuation token
    tensors: list                    # flat per-layer cache tensors (2 per layer, see `layout`)
    layout: tuple                    # per layer: ("attn", None) or ("linear", conv_kernel_size)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors) + self.pooled.numel() * self.pooled.element_size()

    def detach(self) -> "Prefix":
        return Prefix(self.pooled.detach(), self.mask, self.next_position, [t.detach() for t in self.tensors], self.layout)


class _RecordLinearLayer:
    """Mixin for `LinearAttentionLayer` during the state pass: the prefill's conv window and final
    recurrent state are *assigned* (not copied in place, so they stay in the autograd graph) and
    `has_previous_state` stays False, so re-running the layer under gradient checkpointing simply
    overwrites them -- the update is idempotent."""

    __slots__ = ()

    def update_conv_state(self, conv_states, state_idx: int = 0, conv_kernel_size=None, **kwargs):
        size = conv_kernel_size or self.conv_kernel_size.get(state_idx) or conv_states.shape[-1]
        full = conv_states
        if full.shape[-1] < size:
            full = F.pad(full, (size - full.shape[-1], 0), value=0)
        if self.device is None:
            self.dtype, self.device = conv_states.dtype, conv_states.device
        self.conv_kernel_size[state_idx] = size
        self.conv_states[state_idx] = full[..., -size:]
        self.is_conv_states_initialized[state_idx] = True
        return full

    def update_recurrent_state(self, recurrent_states, state_idx: int = 0, **kwargs):
        self.recurrent_states[state_idx] = recurrent_states
        self.is_recurrent_states_initialized[state_idx] = True
        return recurrent_states


class _ReadOnlyLinearLayer:
    """Mixin for `LinearAttentionLayer` during a candidate pass: the layer holds the forked state
    and is never written, so recomputing the layer under gradient checkpointing reads the same state."""

    __slots__ = ()

    def update_conv_state(self, conv_states, state_idx: int = 0, conv_kernel_size=None, **kwargs):
        return torch.cat([self.conv_states[state_idx], conv_states], dim=-1)

    def update_recurrent_state(self, recurrent_states, state_idx: int = 0, **kwargs):
        return recurrent_states


class _RecordAttnLayer:
    """Mixin for `DynamicLayer` during the state pass: assign (idempotent under recompute)."""

    __slots__ = ()

    def update(self, key_states, value_states, *args, **kwargs):
        self.dtype, self.device = key_states.dtype, key_states.device
        self.keys, self.values = key_states, value_states
        self.is_initialized = True
        return key_states, value_states


class _ReadOnlyAttnLayer:
    """Mixin for `DynamicLayer` during a candidate pass: concatenate without storing."""

    __slots__ = ()

    def update(self, key_states, value_states, *args, **kwargs):
        return torch.cat([self.keys, key_states], dim=-2), torch.cat([self.values, value_states], dim=-2)


_LAYER_TYPES: dict = {}


def _layer_type(base, mixin):
    key = (base, mixin)
    if key not in _LAYER_TYPES:
        _LAYER_TYPES[key] = type(mixin.__name__.strip("_") + base.__name__, (mixin, base), {})
    return _LAYER_TYPES[key]


def _specialise(layer, mode: str):
    """A fresh cache layer of `layer`'s kind with `mode` ("record" | "readonly") update semantics."""
    from transformers.cache_utils import LinearAttentionCacheLayerMixin

    linear = isinstance(layer, LinearAttentionCacheLayerMixin)
    mixin = {("record", True): _RecordLinearLayer, ("readonly", True): _ReadOnlyLinearLayer,
             ("record", False): _RecordAttnLayer, ("readonly", False): _ReadOnlyAttnLayer}[(mode, linear)]
    cls = _layer_type(layer.__class__, mixin)
    return cls(number_of_states=getattr(layer, "number_of_states", 1)) if linear else cls()


def left_pad(inputs: dict, pad_id: int) -> dict:
    """Move the right padding of every per-token tensor to the left (width unchanged)."""
    mask = inputs["attention_mask"]
    batch, width = mask.shape
    lengths = mask.long().sum(-1)
    cols = torch.arange(width, device=mask.device).unsqueeze(0)
    if not bool((mask.bool() == (cols < lengths.unsqueeze(1))).all()):
        raise ValueError("left_pad expects right-padded rows")
    shift = (width - lengths).unsqueeze(1)
    source = (cols - shift).clamp_min(0)
    valid = cols >= shift
    out = dict(inputs)
    for key, value in inputs.items():
        if key == "position_ids" and value.ndim == 3:
            moved = value.gather(2, source.unsqueeze(0).expand(value.shape[0], batch, width))
            out[key] = torch.where(valid.unsqueeze(0), moved, 0)
            continue
        if hasattr(value, "ndim") and value.ndim == 2 and value.shape == (batch, width) and key != "pixel_values":
            moved = value.gather(1, source.expand(batch, width))
            out[key] = torch.where(valid, moved, torch.full_like(moved, pad_id if key == "input_ids" else 0))
    return out


class PrefixEncoder:
    """Prefix-shared encoding on top of a `MultimodalBackbone`."""

    def __init__(self, backbone: "MultimodalBackbone"):
        self.backbone = backbone

    # -- helpers ----------------------------------------------------------------------------
    def _inner(self):
        model = self.backbone.model
        get_base = getattr(model, "get_base_model", None)
        return get_base() if callable(get_base) else model

    def _decoder_layers(self):
        return list(self._inner().language_model.layers)

    def _run(self, fn, *tensors):
        """Run `fn(*tensors)`.  Under training with gradient checkpointing, HF's per-layer checkpoints
        normally drop the cache; the decoder layers are told to keep it, which is safe because our
        cache layers are idempotent (state pass) or read-only (candidate pass) under recompute."""
        layers = self._decoder_layers()
        saved = [layer.__dict__.get("_can_checkpoint_with_cache") for layer in layers]
        for layer in layers:
            layer._can_checkpoint_with_cache = True
        try:
            interaction = self.backbone.__dict__.get("_encoder_interaction")
            trains_interaction = interaction is not None and any(p.requires_grad for p in interaction.parameters())
            if self.backbone.cfg.tune_mode == "frozen" and not (trains_interaction and torch.is_grad_enabled()):
                with torch.no_grad():
                    return fn(*tensors)
            return fn(*tensors)
        finally:
            for layer, flag in zip(layers, saved):
                if flag is None:
                    layer.__dict__.pop("_can_checkpoint_with_cache", None)
                else:
                    layer._can_checkpoint_with_cache = flag

    def _token_types(self, inner, inputs):
        types = inputs.get("mm_token_type_ids")
        if types is None:
            image_id = getattr(inner.config, "image_token_id", None)
            types = (inputs["input_ids"] == image_id).long() if image_id is not None else torch.zeros_like(inputs["input_ids"])
        return types

    def _positions(self, inner, inputs):
        """M-RoPE position ids [3, B, T] starting at 0 on each row's first real token, and the
        position that follows each row's last real token [B]."""
        mask = inputs["attention_mask"]
        if inputs.get("position_ids") is not None:
            positions = inputs["position_ids"]
        elif inputs.get("image_grid_thw") is not None and hasattr(inner, "get_rope_index"):
            positions, _ = inner.get_rope_index(inputs["input_ids"], image_grid_thw=inputs["image_grid_thw"],
                                                attention_mask=mask, mm_token_type_ids=self._token_types(inner, inputs))
        else:
            flat = (mask.long().cumsum(-1) - 1).clamp_min(0)
            positions = flat.unsqueeze(0).expand(3, -1, -1)
        positions = positions.to(mask.device)
        last = positions.masked_fill(~mask.bool().unsqueeze(0), -1).amax(dim=(0, 2))
        return positions, last + 1

    def _new_cache(self, inner, mode: str):
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache(config=inner.config)
        cache.layers = [_specialise(layer, mode) for layer in cache.layers]
        return cache

    @staticmethod
    def _flatten(cache):
        from transformers.cache_utils import LinearAttentionCacheLayerMixin

        tensors, layout = [], []
        for layer in cache.layers:
            if isinstance(layer, LinearAttentionCacheLayerMixin):
                tensors += [layer.conv_states[0], layer.recurrent_states[0]]
                layout.append(("linear", int(layer.conv_kernel_size[0])))
            else:
                tensors += [layer.keys, layer.values]
                layout.append(("attn", None))
        return tensors, tuple(layout)

    def _fork(self, inner, layout, tensors, rows):
        cache = self._new_cache(inner, "readonly")
        for layer, (kind, size), first, second in zip(cache.layers, layout, tensors[0::2], tensors[1::2], strict=True):
            a, b = first.index_select(0, rows), second.index_select(0, rows)
            layer.dtype, layer.device = a.dtype, a.device
            if kind == "linear":
                layer.conv_states[0], layer.recurrent_states[0] = a, b
                layer.conv_kernel_size[0] = size
                layer.has_previous_state[0] = True
                layer.is_conv_states_initialized[0] = layer.is_recurrent_states_initialized[0] = True
            else:
                layer.keys, layer.values = a, b
                layer.is_initialized = True
        return cache

    _MEDIA = ("pixel_values", "image_grid_thw", "mm_token_type_ids", "image_cu_seqlens")

    # -- public -----------------------------------------------------------------------------
    def encode_prefix(self, inputs: dict) -> Prefix:
        inner = self._inner()
        padded = left_pad(inputs, self.backbone.tokenizer.pad_token_id)
        keys = sorted(k for k, v in padded.items() if hasattr(v, "ndim"))

        def fn(*values):
            batch = dict(zip(keys, values))
            positions, next_position = self._positions(inner, batch)
            cache = self._new_cache(inner, "record")
            out = inner(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], position_ids=positions,
                        past_key_values=cache, use_cache=True, return_dict=True,
                        **{k: batch[k] for k in self._MEDIA if k in batch})
            tensors, _ = self._flatten(out.past_key_values)
            return (out.last_hidden_state[:, -1], next_position, *tensors)

        pooled, next_position, *tensors = self._run(fn, *[padded[k] for k in keys])
        layout = self._layout(inner, tensors)  # layer kinds and conv sizes, read off a probe cache
        return Prefix(pooled, padded["attention_mask"], next_position, list(tensors), layout)

    def _layout(self, inner, tensors):
        from transformers.cache_utils import LinearAttentionCacheLayerMixin

        probe = self._new_cache(inner, "readonly")
        layout = []
        for layer, conv in zip(probe.layers, tensors[0::2], strict=True):
            layout.append(("linear", int(conv.shape[-1])) if isinstance(layer, LinearAttentionCacheLayerMixin) else ("attn", None))
        return tuple(layout)

    def encode_with_prefix(self, prefix: Prefix, rows: torch.Tensor, inputs: dict, *, return_tokens: bool = False):
        """Pooled hidden state [n, H] of each candidate row continued from `prefix` row `rows[i]`;
        with `return_tokens`, (pooled [n, H], hidden [n, T, H], mask [n, T]) instead."""
        inner = self._inner()
        keys = sorted(k for k, v in inputs.items() if hasattr(v, "ndim"))
        n_prefix = len(prefix.tensors)

        def fn(*values):
            tensors, batch = list(values[:n_prefix]), dict(zip(keys, values[n_prefix:]))
            cache = self._fork(inner, prefix.layout, tensors, rows)
            interaction = self.backbone.__dict__.get("_encoder_interaction")
            if interaction is not None and interaction.enabled:
                # travels with the cache, which gradient-checkpointing recompute receives again
                cache.iris_ctx = interaction.context(rows, batch["attention_mask"], prefix.mask.index_select(0, rows),
                                                     prefix.next_position.index_select(0, rows) - 1)
            positions, _ = self._positions(inner, batch)
            positions = positions + prefix.next_position.index_select(0, rows).view(1, -1, 1)
            mask = torch.cat([prefix.mask.index_select(0, rows), batch["attention_mask"]], dim=1)
            out = inner(input_ids=batch["input_ids"], attention_mask=mask, position_ids=positions,
                        past_key_values=cache, use_cache=True, return_dict=True,
                        **{k: batch[k] for k in self._MEDIA if k in batch})
            last = batch["attention_mask"].long().sum(-1).sub(1).clamp_min(0)
            pooled = out.last_hidden_state[torch.arange(last.shape[0], device=last.device), last]
            if return_tokens:
                return pooled, out.last_hidden_state
            return pooled

        result = self._run(fn, *prefix.tensors, *[inputs[k] for k in keys])
        if return_tokens:
            return result[0], result[1], inputs["attention_mask"]
        return result
