from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import yaml

CONDITIONING_MODES = {"none", "state", "state_concat"}
INTERACTION_MODES = {"none", "set"}
ENCODER_INTERACTION_MODES = {"none", "gdn", "lastkv", "both"}
POOLING_MODES = {"last", "mean", "late", "multi"}


@dataclass
class LoRAConfig:
    r: int = 64
    alpha: int = 128
    dropout: float = 0.05
    target_modules: list[str] | str = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ])


@dataclass
class ModelConfig:
    backbone: str = "Qwen/Qwen3.5-4B"
    tokenizer_path: str | None = None
    trust_remote_code: bool = False
    local_files_only: bool = False
    tune_mode: str = "lora"
    train_vision: bool = False
    # "none": a candidate is encoded alone (cacheable across requests, Proposition 1).
    # "state": a candidate is encoded after the state (its tokens attend to the state's), so its
    # vector depends on the request; candidates still never see each other and share one position,
    # so order invariance and linear cost in K hold, but a candidate is cached per state only.
    candidate_conditioning: str = "none"  # none | state (prefix-shared) | state_concat (reference)
    # "set": a permutation-equivariant self-attention over the candidate vectors before the decision
    # stack, so candidates see each other; order invariance holds, per-candidate caching does not.
    candidate_interaction: str = "none"  # none | set
    # Interaction between the candidates of a request inside the encoder (state-conditioned only), equivariant
    # over the candidates: "gdn" injects the other candidates' Gated DeltaNet write terms (PICASO-weighted) into a
    # candidate's initial recurrent state, "lastkv" lets its tokens attend to the other candidates' last-token keys
    # in the full-attention layers, "both" does both (encoder_interaction.py).  Zero gates: plain Iris.
    encoder_interaction: str = "none"  # none | gdn | lastkv | both
    # "late": the state reads each candidate's token states (token-level late interaction) instead of
    # taking only the candidate's last token; per-candidate, so order invariance holds.
    # "mean": mean over the candidate's own tokens (not the state prefix); "multi": `memory_slots`
    # vectors per candidate read by learned queries (multi-vector option memory).
    candidate_pooling: str = "last"  # last | mean | late | multi
    late_num_heads: int = 8
    memory_slots: int = 4
    multi_vector_version: int = 2  # v1: legacy; v2: centred reads; v3: competitive content reads
    interaction_depth: int = 1
    interaction_num_heads: int = 8
    pooling: str = "last"
    projection_dim: int = 768
    normalize_state: bool = False
    decision_arch: str = "matrix_stack"
    decision_depth: int = 1
    decision_num_heads: int = 8
    decision_ffn_ratio: float = 4.0
    decision_dropout: float = 0.0
    decision_zero_init_ffn: bool = True
    decision_final_norm: bool = False
    gradient_checkpointing: bool = False
    torch_dtype: str = "bfloat16"
    tau_set_init: float = 0.15
    tau_dec_init: float = 0.10
    tau_cov_init: float = 0.10
    alpha_over_tau_init: float = 0.60
    coverage_bias_init: float = 0.0
    min_temperature: float = 1e-4
    head_path: str | None = None
    adapter_path: str | None = None
    lora: LoRAConfig = field(default_factory=LoRAConfig)


@dataclass
class DataConfig:
    max_state_length: int = 9000
    max_option_length: int = 8192
    # Pixel budget per image, forwarded to the processor (Qwen smart_resize). Smaller images mean
    # fewer tokens per option, which is what makes thousands of image options affordable.
    min_pixels: int | None = None
    max_pixels: int | None = 448 * 448
    media_root: str | None = None


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self):
        return asdict(self)


def load_config(path: str | Path) -> Config:
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict) or not isinstance(raw.get("model"), dict):
        raise ValueError("config.yaml must contain a model mapping")
    model = dict(raw["model"])
    # Existing checkpoints predate the v2 pooling and slot aggregation. Never silently
    # change their representations or predictions when loading them for comparison.
    model.setdefault("multi_vector_version", 1)
    lora = LoRAConfig(**(model.pop("lora", None) or {}))
    cfg = Config(model=ModelConfig(**model, lora=lora))
    data = raw.get("data", {}) or {}
    cfg.data = DataConfig(**{k: data[k] for k in DataConfig.__dataclass_fields__ if k in data})
    if cfg.model.decision_arch != "matrix_stack":
        raise ValueError("Iris requires decision_arch=matrix_stack")
    if cfg.model.torch_dtype not in {"float32", "float16", "bfloat16"}:
        raise ValueError("torch_dtype must be float32, float16, or bfloat16")
    if cfg.model.pooling not in {"last", "mean", "cls"}:
        raise ValueError("pooling must be last, mean, or cls")
    if cfg.model.candidate_conditioning not in CONDITIONING_MODES:
        raise ValueError(f"candidate_conditioning must be one of {sorted(CONDITIONING_MODES)}")
    if cfg.model.candidate_interaction not in INTERACTION_MODES:
        raise ValueError(f"candidate_interaction must be one of {sorted(INTERACTION_MODES)}")
    if cfg.model.encoder_interaction not in ENCODER_INTERACTION_MODES:
        raise ValueError(f"encoder_interaction must be one of {sorted(ENCODER_INTERACTION_MODES)}")
    if cfg.model.encoder_interaction != "none" and cfg.model.candidate_conditioning != "state":
        raise ValueError("encoder_interaction needs candidate_conditioning=state")
    if cfg.model.candidate_pooling not in POOLING_MODES:
        raise ValueError(f"candidate_pooling must be one of {sorted(POOLING_MODES)}")
    if cfg.model.multi_vector_version not in {1, 2, 3}:
        raise ValueError("multi_vector_version must be 1, 2 or 3")
    if cfg.model.tune_mode not in {"lora", "frozen", "full"}:
        raise ValueError("tune_mode must be lora, frozen, or full")
    return cfg
