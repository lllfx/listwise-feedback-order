from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class PositiveScalar(nn.Module):
    def __init__(self, init: float, minimum: float = 1e-4):
        super().__init__()
        self.minimum = float(minimum)
        value = max(float(init) - self.minimum, 1e-6)
        self.raw = nn.Parameter(torch.tensor(math.log(math.expm1(value))))

    def forward(self):
        return self.minimum + F.softplus(self.raw)


class SwiGLU(nn.Module):
    def __init__(self, dim, ffn_dim, *, dropout=0.0, zero_init_output=True):
        super().__init__()
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        if zero_init_output:
            nn.init.zeros_(self.down_proj.weight)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class CandidateSetMixer(nn.Module):
    """Permutation-equivariant interaction among the candidate vectors (`candidate_interaction: set`).

    `depth` pre-norm transformer blocks over the set {u_i}: multi-head self-attention with no
    positional encoding and a key-padding mask, then a SwiGLU feed-forward.  Attention over a set
    and a position-free feed-forward are equivariant to relabelling the candidates, so the decision
    stays exactly order-invariant (Proposition 1(a)); what changes is that u_i may now depend on
    the other candidates, which gives up per-candidate caching.  The output projections are
    zero-initialised, so a freshly added mixer is the identity and a trained head is unchanged
    until the mixer learns something.
    """

    def __init__(self, dim: int, depth: int = 1, num_heads: int = 8, ffn_ratio: float = 4.0, dropout: float = 0.0,
                 eps: float = 1e-6):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.dim, self.num_heads, self.head_dim = int(dim), int(num_heads), int(dim) // int(num_heads)
        self.blocks = nn.ModuleList()
        for _ in range(int(depth)):
            block = nn.ModuleDict({
                "attn_norm": nn.RMSNorm(dim, eps=eps),
                "qkv": nn.Linear(dim, 3 * dim, bias=False),
                "o_proj": nn.Linear(dim, dim, bias=False),
                "ffn_norm": nn.RMSNorm(dim, eps=eps),
                "ffn": SwiGLU(dim, int(dim * ffn_ratio), dropout=dropout, zero_init_output=True),
            })
            nn.init.zeros_(block["o_proj"].weight)
            self.blocks.append(block)
        self.dropout = nn.Dropout(dropout)

    def forward(self, u: torch.Tensor, option_mask: torch.Tensor) -> torch.Tensor:
        """u: [B, K, d]; option_mask: [B, K] bool.  Rows of padded options are returned unchanged."""
        if u.ndim != 3 or u.shape[-1] != self.dim:
            raise ValueError(f"u must be [B,K,{self.dim}], got {tuple(u.shape)}")
        batch, k, _ = u.shape
        valid = option_mask.bool()
        # keys that are padding are never attended to; a fully masked row cannot occur (>= 1 valid option)
        attn_mask = valid[:, None, None, :].expand(batch, self.num_heads, k, k)
        x = u
        for block in self.blocks:
            h = block["attn_norm"](x)
            q, kk, v = block["qkv"](h).view(batch, k, 3, self.num_heads, self.head_dim).unbind(dim=2)
            q, kk, v = (t.transpose(1, 2) for t in (q, kk, v))  # [B, H, K, hd]
            a = F.scaled_dot_product_attention(q, kk, v, attn_mask=attn_mask)
            a = a.transpose(1, 2).reshape(batch, k, self.dim)
            x = x + self.dropout(block["o_proj"](a))
            x = x + block["ffn"](block["ffn_norm"](x))
        return torch.where(valid.unsqueeze(-1), x, u)


class LatePooling(nn.Module):
    """Token-level late interaction (`candidate_pooling: late`): the state reads each candidate's
    tokens.  A candidate's vector is its last-token vector plus a multi-head attention read, with
    the query from the state vector and keys/values from the candidate's own projected token
    states.  Each candidate is read on its own, so order invariance (Proposition 1(a)) holds, and
    the token states can be cached per candidate; what the state gets is the chance to look at the
    part of the candidate that answers the request instead of a single pooled point.  The read is
    initialised small, not zero, so it trains from the first step.
    """

    def __init__(self, dim: int, num_heads: int = 8, eps: float = 1e-6, init_std: float = 0.02):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.dim, self.num_heads, self.head_dim = int(dim), int(num_heads), int(dim) // int(num_heads)
        self.norm = nn.RMSNorm(dim, eps=eps)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(dim))  # sigmoid(0) = 0.5; the small o_proj keeps the read modest at start
        nn.init.normal_(self.o_proj.weight, std=init_std)

    def forward(self, state: torch.Tensor, tokens: torch.Tensor, token_mask: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        """state [n, d] (the request vector, one copy per candidate row); tokens [n, T, d]; token_mask [n, T]; last [n, d]."""
        n, t, _ = tokens.shape
        h = self.norm(tokens)
        q = self.q_proj(state).view(n, self.num_heads, 1, self.head_dim)
        k = self.k_proj(h).view(n, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(n, t, self.num_heads, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=token_mask.bool()[:, None, None, :])
        read = self.o_proj(a.reshape(n, self.dim))
        return last + torch.sigmoid(self.gate) * read


def masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the valid tokens of each row: tokens [n, T, d], mask [n, T] -> [n, d]."""
    w = mask.to(dtype=tokens.dtype).unsqueeze(-1)
    return (tokens * w).sum(1) / w.sum(1).clamp_min(1.0)


class MultiVectorPooling(nn.Module):
    """Multi-vector candidate memory (`candidate_pooling: multi`): `slots` vectors per candidate.
    Slot 0 is the candidate's last-token vector; the others are reads of the candidate's own
    projected token states by learned queries (multi-head attention, no state involved), so they
    are still a function of the candidate alone: order invariance and caching hold, and the
    decision stack reads K x slots entries instead of K. Version 2 centres the tokens before
    attention and adds distinct reads to the last-token anchor. Version 3 adds competitive
    token assignments and keeps residuals in fp32. Version 1 preserves old checkpoints.
    """

    def __init__(self, dim: int, slots: int = 4, num_heads: int = 8, eps: float = 1e-6,
                 init_std: float = 0.02, version: int = 2):
        super().__init__()
        if slots < 2 or dim % num_heads:
            raise ValueError("slots must be >= 2 and dim divisible by num_heads")
        self.dim, self.slots, self.num_heads, self.head_dim = int(dim), int(slots), int(num_heads), int(dim) // int(num_heads)
        if version not in (1, 2, 3):
            raise ValueError("multi-vector pooling version must be 1, 2 or 3")
        self.version = version
        self.norm = nn.RMSNorm(dim, eps=eps)
        self.queries = nn.Parameter(torch.randn(self.slots - 1, dim) * 0.02)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.o_proj.weight, std=init_std)
        if self.version >= 2:
            # RMS-sized, orthogonal queries avoid near-uniform, identical attention at init.
            nn.init.orthogonal_(self.queries)
            with torch.no_grad():
                self.queries.mul_(math.sqrt(dim))
            for projection in (self.k_proj, self.v_proj, self.o_proj):
                nn.init.eye_(projection.weight)

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor, last: torch.Tensor,
                *, return_aux: bool = False):
        """tokens [n, T, d], token_mask [n, T], last [n, d] -> [n, slots, d]."""
        n, t, _ = tokens.shape
        if self.version == 1:
            h = self.norm(tokens)
        else:
            # Remove the common component before reading token differences. Compute the
            # subtraction in fp32 so bf16 rounding does not erase small crop differences.
            centred = tokens.float() - masked_mean(tokens.float(), token_mask).unsqueeze(1)
            h = self.norm(centred.to(self.norm.weight.dtype))
        m = self.slots - 1
        q = self.queries.to(h.dtype).view(1, m, self.num_heads, self.head_dim).transpose(1, 2).expand(n, -1, -1, -1)
        k = self.k_proj(h).view(n, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(n, t, self.num_heads, self.head_dim).transpose(1, 2)
        attention = None
        if self.version == 3:
            # Each token assigns mass across slots first; each slot then averages its
            # assigned tokens. Padding receives zero mass in both normalisations.
            with torch.autocast(device_type=h.device.type, enabled=False):
                logits = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(self.head_dim)
                assignment = logits.softmax(dim=-2) * token_mask.bool()[:, None, None, :]
                attention = assignment / assignment.sum(-1, keepdim=True).clamp_min(1e-6)
                a = (attention @ v.float()).to(h.dtype)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=token_mask.bool()[:, None, None, :])
        reads = self.o_proj(a.transpose(1, 2).reshape(n, m, self.dim))
        if self.version == 1:
            memories = reads + masked_mean(tokens, token_mask).unsqueeze(1)
        else:
            # Keep new slots in the trained head's coordinate system without drowning out
            # their token-specific content with the same mean vector in every slot.
            direction = F.normalize(reads.float(), dim=-1, eps=1.0)
            scale = 0.25 * last.float().norm(dim=-1, keepdim=True).unsqueeze(1)
            memories = last.float().unsqueeze(1) + scale * direction
            if self.version == 2:
                memories = memories.to(last.dtype)
        vectors = torch.cat([last.to(memories.dtype).unsqueeze(1), memories], dim=1)
        if return_aux:
            if attention is None:
                raise ValueError("pooling auxiliary outputs require version 3")
            with torch.autocast(device_type=attention.device.type, enabled=False):
                weights = F.normalize(attention, dim=-1, eps=1e-6)
                overlap = weights @ weights.transpose(-1, -2)
                off_diagonal = overlap.sum((-1, -2)) - overlap.diagonal(dim1=-2, dim2=-1).sum(-1)
                overlap_per_candidate = off_diagonal.mean(1) / max(m * (m - 1), 1)
            return vectors, {"attention_overlap": overlap_per_candidate, "attention": attention}
        return vectors
