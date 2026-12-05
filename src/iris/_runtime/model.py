from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from .backbone import MultimodalBackbone
from .layers import CandidateSetMixer, LatePooling, MultiVectorPooling, masked_mean
from .matrix_decision import MatrixDecisionStack
from .media import Segment, SegmentBatcher


class System1DecisionModel(nn.Module):
    """Jeva's decision model with segments (text + images) on both the state and the option side.

    The decision stack is untouched: it only ever sees `c` [B, d] and `u` [B, K, d].
    """

    def __init__(self, model_cfg, data_cfg=None, *, backbone: nn.Module | None = None):
        super().__init__()
        self.model_cfg = model_cfg
        self.data_cfg = data_cfg
        if model_cfg.decision_arch != "matrix_stack":
            raise ValueError("Iris requires decision_arch=matrix_stack")
        self.backbone = backbone if backbone is not None else MultimodalBackbone(model_cfg)
        self.batcher = SegmentBatcher(self.backbone.processor)
        d = int(model_cfg.projection_dim)
        self.context_proj = nn.Linear(self.backbone.hidden_size, d, bias=False)
        self.option_proj = nn.Linear(self.backbone.hidden_size, d, bias=False)
        self.core = MatrixDecisionStack(
            d, depth=model_cfg.decision_depth, num_heads=model_cfg.decision_num_heads,
            ffn_ratio=model_cfg.decision_ffn_ratio, tau_set_init=model_cfg.tau_set_init,
            tau_dec_init=model_cfg.tau_dec_init, tau_cov_init=model_cfg.tau_cov_init,
            alpha_over_tau_init=model_cfg.alpha_over_tau_init,
            coverage_bias_init=model_cfg.coverage_bias_init,
            min_temperature=model_cfg.min_temperature, dropout=model_cfg.decision_dropout,
            zero_init_ffn=model_cfg.decision_zero_init_ffn,
            normalize_initial_state=model_cfg.normalize_state,
            final_norm=model_cfg.decision_final_norm,
            memory_slots=int(getattr(model_cfg, "memory_slots", 4)) if getattr(model_cfg, "candidate_pooling", "last") == "multi" else 1,
            multi_vector_version=model_cfg.multi_vector_version,
        )
        self.late = None
        self.multi = None
        pooling = getattr(model_cfg, "candidate_pooling", "last")
        if pooling == "late":
            self.late = LatePooling(d, num_heads=getattr(model_cfg, "late_num_heads", 8))
        elif pooling == "multi":
            self.multi = MultiVectorPooling(d, slots=int(getattr(model_cfg, "memory_slots", 4)),
                                            num_heads=getattr(model_cfg, "late_num_heads", 8),
                                            version=model_cfg.multi_vector_version)
        self.encoder_interaction = None
        if getattr(model_cfg, "encoder_interaction", "none") != "none":
            self.enable_encoder_interaction(model_cfg.encoder_interaction)
        self.mixer = None
        if getattr(model_cfg, "candidate_interaction", "none") == "set":
            self.mixer = CandidateSetMixer(d, depth=getattr(model_cfg, "interaction_depth", 1),
                                           num_heads=getattr(model_cfg, "interaction_num_heads", 8),
                                           ffn_ratio=model_cfg.decision_ffn_ratio, dropout=model_cfg.decision_dropout)
        if model_cfg.head_path:
            self.load_head(model_cfg.head_path)

    def enable_encoder_interaction(self, mode: str):
        """Attach the equivariant in-encoder candidate interaction (encoder_interaction.py) with zero gates."""
        from .encoder_interaction import EncoderInteraction

        lm = self.backbone.prefix_language_model()
        module = EncoderInteraction(mode, list(lm.config.layer_types), int(lm.config.linear_num_value_heads))
        module.to(self.context_proj.weight.device)
        module.attach(lm)
        self.encoder_interaction = module
        self.backbone.__dict__["_encoder_interaction"] = module   # read by the candidate pass, not a submodule
        return module

    @property
    def tokenizer(self):
        return self.backbone.tokenizer

    @property
    def processor(self):
        return self.backbone.processor

    @property
    def device(self) -> torch.device:
        return self.context_proj.weight.device

    # ---- encoding ------------------------------------------------------------------------
    def encode_state_inputs(self, inputs: dict[str, Any]) -> torch.Tensor:
        h = self.backbone.encode(inputs)
        return self.context_proj(h.to(dtype=self.context_proj.weight.dtype))

    def encode_option_inputs(self, inputs: dict[str, Any]) -> torch.Tensor:
        """One already-batched chunk of options (rows aligned with their own image patches)."""
        h = self.backbone.encode(inputs)
        return self.option_proj(h.to(dtype=self.option_proj.weight.dtype))

    def encode_option_chunks(self, chunks: Sequence[dict[str, Any]]) -> torch.Tensor:
        return torch.cat([self.encode_option_inputs(chunk) for chunk in chunks], dim=0)

    def encode_segments(self, segments: Sequence[Segment], *, side: str, max_length: int | None = None,
                        option_chunk_size: int = 16, option_batch_tokens: int = 16384) -> torch.Tensor:
        """Encode raw segments end to end (processor -> backbone -> projection)."""
        if side == "state":
            return self.encode_state_inputs(self.batcher.batch(segments, max_length=max_length, device=self.device))
        if side != "option":
            raise ValueError("side must be 'state' or 'option'")
        spans = self.batcher.chunks(segments, max_rows=option_chunk_size, max_tokens=option_batch_tokens)
        return torch.cat([self.encode_option_inputs(self.batcher.batch(segments[s:e], max_length=max_length,
                                                                       device=self.device)) for s, e in spans], dim=0)

    @staticmethod
    def _pack(flat, counts, kmax):
        out = flat.new_zeros((len(counts), kmax, *flat.shape[1:]))
        offset = 0
        for b, k in enumerate(counts.tolist()):
            out[b, :k] = flat[offset:offset + k]
            offset += k
        return out

    @property
    def conditioning(self) -> str:
        return getattr(self.model_cfg, "candidate_conditioning", "none")

    def encode_prefix(self, state_inputs: dict[str, Any]):
        """State pass that candidates can continue from (`candidate_conditioning: state`)."""
        return self.backbone.encode_prefix(state_inputs)

    @property
    def pooling(self) -> str:
        if self.late is not None:
            return "late"
        if self.multi is not None:
            return "multi"
        return getattr(self.model_cfg, "candidate_pooling", "last") if getattr(self.model_cfg, "candidate_pooling", "last") == "mean" else "last"

    def _option_vectors(self, c_rows, pooled, tokens, token_mask, pooling_aux=None):
        """Project a chunk's candidate hidden states to option vectors ([n, d], or [n, slots, d] for
        multi-vector memory).  `last`: the candidate's last token; `mean`: mean of its own tokens;
        `late`: the state (`c_rows` [n, d]) reads the candidate's projected tokens; `multi`: learned
        queries read them into several vectors."""
        dtype = self.option_proj.weight.dtype
        pooling = self.pooling
        if pooling == "mean":
            return self.option_proj(masked_mean(tokens, token_mask).to(dtype))
        last = self.option_proj(pooled.to(dtype))
        if pooling == "late":
            return self.late(c_rows.to(dtype), self.option_proj(tokens.to(dtype)), token_mask, last)
        if pooling == "multi":
            if pooling_aux is not None:
                vectors, aux = self.multi(self.option_proj(tokens.to(dtype)), token_mask, last, return_aux=True)
                pooling_aux.append(aux["attention_overlap"])
                return vectors
            return self.multi(self.option_proj(tokens.to(dtype)), token_mask, last)
        return last

    def encode_options_after(self, prefix, rows: torch.Tensor, chunks: Sequence[dict[str, Any]], c=None,
                             pooling_aux=None) -> torch.Tensor:
        """Option vectors [N, d] for option chunks whose i-th row continues prefix row `rows[i]`.
        `c` [B, d] (the state vectors) is required for late pooling."""
        outputs, offset = [], 0
        for chunk in chunks:
            n = chunk["input_ids"].shape[0]
            r = rows[offset:offset + n]
            if self.encoder_interaction is not None and self.encoder_interaction.enabled:
                # the interaction reads all candidates of a request: no request may straddle two chunks
                end = offset + n
                if (offset > 0 and bool(rows[offset - 1] == rows[offset])) or (end < len(rows) and bool(rows[end - 1] == rows[end])):
                    raise ValueError("encoder_interaction needs option chunks aligned to requests "
                                     "(TrainingCollator(align_chunks_to_rows=True), or one chunk per request)")
            if self.pooling == "last":
                h = self.backbone.encode_with_prefix(prefix, r, chunk)
                outputs.append(self.option_proj(h.to(dtype=self.option_proj.weight.dtype)))
            else:
                pooled, tokens, mask = self.backbone.encode_with_prefix(prefix, r, chunk, return_tokens=True)
                outputs.append(self._option_vectors(c.index_select(0, r), pooled, tokens, mask, pooling_aux))
            offset += n
        return torch.cat(outputs, dim=0)

    def encode_option_chunks_with_state(self, c, rows: torch.Tensor, chunks: Sequence[dict[str, Any]],
                                        pooling_aux=None) -> torch.Tensor:
        """Independent encoding with late pooling: candidates are encoded alone, then read by their row's state."""
        outputs, offset = [], 0
        for chunk in chunks:
            n = chunk["input_ids"].shape[0]
            r = rows[offset:offset + n]
            tokens, mask = self.backbone.encode_tokens(chunk)
            last = mask.long().sum(-1).sub(1).clamp_min(0)
            pooled = tokens[torch.arange(n, device=tokens.device), last]
            outputs.append(self._option_vectors(c.index_select(0, r), pooled, tokens, mask, pooling_aux))
            offset += n
        return torch.cat(outputs, dim=0)

    def forward(self, batch, option_chunk_size=None):
        """`batch` carries `state_inputs` (one processor batch) and `option_chunks` (a list of processor
        batches whose concatenation enumerates every option of every row, in order).  With
        `candidate_conditioning: state` every option continues from its row's state pass (prefix
        sharing); otherwise states and options are encoded independently."""
        counts = batch["option_counts"]
        pooling_aux = [] if self.multi is not None and self.multi.version == 3 else None
        if self.conditioning == "state":
            prefix = self.encode_prefix(batch["state_inputs"])
            c = self.context_proj(prefix.pooled.to(dtype=self.context_proj.weight.dtype))
            rows = torch.repeat_interleave(torch.arange(len(counts), device=prefix.pooled.device), counts.to(prefix.pooled.device))
            flat = self.encode_options_after(prefix, rows, batch["option_chunks"], c, pooling_aux)
        else:
            c = self.encode_state_inputs(batch["state_inputs"])
            if self.pooling == "last":
                flat = self.encode_option_chunks(batch["option_chunks"])
            else:
                rows = torch.repeat_interleave(torch.arange(len(counts), device=c.device), counts.to(c.device))
                flat = self.encode_option_chunks_with_state(c, rows, batch["option_chunks"], pooling_aux)
        u = self._pack(flat, counts, batch["option_mask"].shape[1])
        out = self.decide_from_embeddings(c, u, batch["option_mask"])
        if pooling_aux is not None:
            out["multi_slot_vectors"] = u
            out["multi_attention_overlap"] = self._pack(torch.cat(pooling_aux), counts, u.shape[1])
        return out

    # ---- decision module pass-through (unchanged from Jeva) --------------------------------
    @property
    def interaction(self) -> str:
        return "set" if self.mixer is not None else "none"

    def mix_options(self, u, option_mask):
        """Candidate interaction (`candidate_interaction: set`): u [B, K, d] -> [B, K, d]; identity otherwise."""
        return u if self.mixer is None else self.mixer(u.to(self.option_proj.weight.dtype), option_mask)

    def decide_from_embeddings(self, c, u, option_mask):
        return self.core(c, self.mix_options(u, option_mask), option_mask)

    def prepare_option_kv_cache(self, u, option_mask, *, detach=True):
        return self.core.prepare_option_cache(self.mix_options(u, option_mask), option_mask, detach=detach)

    def decide_from_option_cache(self, c, cache):
        return self.core.forward_from_cache(c, cache)

    def compile_option_memory(self, u, *, detach=True):
        if self.mixer is not None or self.late is not None or self.multi is not None:
            raise RuntimeError("per-candidate option memory is undefined under candidate_interaction=set "
                               "(a candidate's entry depends on the set); use the set cache")
        return self.core.compile_option_memory(u, detach=detach)

    def assemble_option_memory(self, memories):
        return self.core.assemble_option_memory(memories)

    def head_state_dict(self):
        state = {"decision_arch": "matrix_stack", "context_proj": self.context_proj.state_dict(),
                 "option_proj": self.option_proj.state_dict(), "core": self.core.state_dict()}
        if self.mixer is not None:
            state["mixer"] = self.mixer.state_dict()
        if self.late is not None:
            state["late"] = self.late.state_dict()
        if self.multi is not None:
            state["multi"] = self.multi.state_dict()
        if self.encoder_interaction is not None:
            state["encoder_interaction"] = self.encoder_interaction.state_dict()
        return state

    def save_head(self, path: str | Path):
        torch.save(self.head_state_dict(), path)

    def load_head(self, path: str | Path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("decision_arch", "matrix_stack") != "matrix_stack":
            raise ValueError("head architecture does not match matrix_stack")
        for key in ("context_proj", "option_proj", "core"):
            # a head saved before the multi-vector memory existed lacks `slot_bias`: keep the init
            getattr(self, key).load_state_dict(state[key], strict=(key != "core"))
        if self.mixer is not None and "mixer" in state:
            self.mixer.load_state_dict(state["mixer"], strict=True)
        if self.late is not None and "late" in state:
            self.late.load_state_dict(state["late"], strict=True)
        if self.multi is not None and "multi" in state:
            self.multi.load_state_dict(state["multi"], strict=True)
        if self.encoder_interaction is not None and "encoder_interaction" in state:
            self.encoder_interaction.load_state_dict(state["encoder_interaction"], strict=True)
        # a head saved without a mixer loads into a model with one: the mixer starts as the identity
