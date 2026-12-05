"""Permutation-equivariant interaction between the candidates of a request inside the encoder.

With `candidate_conditioning: state` every candidate continues from a fork of its request's state cache and
never sees another candidate (Proposition 1).  `encoder_interaction` lets candidate i read a symmetric
leave-one-out aggregate of the other candidates of the same request in the same forward pass:

  gdn     Gated DeltaNet layers.  The recurrence S_t = e^{g_t}(I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T
          (state [d_k, d_v], HF layout) is affine in its initial state, so running candidate j from a zero
          state gives its write term B_j and running candidate i with v = 0 from S_prefix + gamma * A_i gives
          exactly the effect of starting it from that state:  o_i = o_i(0, v) + o_i(S_prefix + gamma A_i, 0).
          A_i = sum_{j != i} W_ij B_j, with W_ij the average, over every order of the other candidates placed
          before i, of the decay that the candidates after j in that order apply to B_j (PICASO-S, Liu et al.
          2025): exact for the scalar decay part of the recurrence, the delta (erase) term being ignored.
          Padding steps are made identity transitions (g = 0, b = 0) so that B_j stops at j's last token.
  lastkv  Full-attention layers.  Every token of candidate i also attends to the last-token key/value of
          each other candidate (Set-Encoder style summaries, Schlatt et al. 2025), all placed at the position
          of the state's last token so that their positions do not depend on the other candidates' lengths;
          o = o_own + theta * (o_joint - o_own), o_joint the attention over own keys and summaries together.
  both    both of the above.

Every aggregate is a function of the multiset of the other candidates, so each layer is permutation-equivariant
over the candidates of a request and so is their composition; with gamma = theta = 0 the model is the plain
state-conditioned Iris.  The per-call context (which rows form which request, lengths, the summary position)
travels on the read-only cache object of the candidate pass, which gradient-checkpointing recompute receives
again, so recomputed layers see the same context.  All candidates of a request must be in the same call.
"""
from __future__ import annotations

import math
import types
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

MODES = {"none", "gdn", "lastkv", "both"}


@dataclass
class InteractionContext:
    request: torch.Tensor          # [n] request (state row) of every candidate row
    valid: torch.Tensor            # [n, T] candidate tokens that are not padding
    prefix_valid: torch.Tensor     # [n, P] valid tokens of the forked state cache
    summary_cos: torch.Tensor      # [n, 1, rotary] rotary angles at the summary position
    summary_sin: torch.Tensor

    @property
    def others(self) -> torch.Tensor:
        """[n, n] j is another candidate of i's request."""
        same = self.request.view(-1, 1) == self.request.view(1, -1)
        return same & ~torch.eye(len(self.request), dtype=torch.bool, device=same.device)


def picaso_weights(decay: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
    """W[h, i, j]: mean over all orders of i's other candidates of the product of the decays of the candidates
    placed after j (Liu et al. 2025, Prop. 2), i.e. (1/n) sum_m e_m(decays of others(i) minus j) / C(n-1, m).
    decay [n, H] in (0, 1]; others [n, n] bool.  Rows with no other candidate get zero weights."""
    n, heads = decay.shape
    d = decay.float().t()                                                    # [H, n]
    eye = torch.eye(n, dtype=torch.bool, device=decay.device)
    keep = others.view(n, 1, n) & others.view(n, n, 1) & ~eye.view(1, n, n)  # [i, j, l]: l in others(i), l != j
    a = d.view(heads, 1, 1, n) * keep.view(1, n, n, n)                        # [H, i, j, l]
    e = torch.zeros(heads, n, n, n + 1, dtype=torch.float32, device=decay.device)
    e[..., 0] = 1.0
    for l in range(n):                                                       # elementary symmetric polynomials
        e = torch.cat([e[..., :1], e[..., 1:] + a[..., l:l + 1] * e[..., :-1]], dim=-1)
    count = others.sum(-1)                                                   # n_i
    m = torch.arange(n + 1, device=decay.device)
    top = (count - 1).clamp_min(0).view(n, 1)
    log_binom = (torch.lgamma(top + 1.0) - torch.lgamma(m + 1.0) - torch.lgamma((top - m).clamp_min(0) + 1.0))
    coef = torch.where(m.view(1, -1) <= top, torch.exp(-log_binom), torch.zeros_like(log_binom))  # [i, m]
    w = (e * coef.view(1, n, 1, n + 1)).sum(-1) / count.clamp_min(1).view(1, n, 1)
    return w * others.view(1, n, n)


class EncoderInteraction(nn.Module):
    def __init__(self, mode: str, layer_types: list[str], linear_heads: int):
        super().__init__()
        if mode not in MODES - {"none"}:
            raise ValueError(f"encoder_interaction must be one of {sorted(MODES)}")
        self.mode = mode
        self.layer_types = list(layer_types)
        self.linear_layers = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
        self.full_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
        # zero: the model starts as the plain state-conditioned Iris
        self.gamma = nn.Parameter(torch.zeros(len(self.linear_layers), linear_heads))
        self.theta = nn.Parameter(torch.zeros(len(self.full_layers)))
        self.enabled = True
        self._rotary = None

    @property
    def uses_gdn(self) -> bool:
        return self.mode in ("gdn", "both")

    @property
    def uses_lastkv(self) -> bool:
        return self.mode in ("lastkv", "both")

    # -- installation ----------------------------------------------------------------------------------------
    def attach(self, language_model) -> None:
        """Patch the decoder layers of a Qwen3.5 language model (instance-level, idempotent)."""
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

        self._rotary = language_model.rotary_emb
        for i, layer in enumerate(language_model.layers):
            if self.uses_gdn and hasattr(layer, "linear_attn") and not hasattr(layer.linear_attn, "_iris_original"):
                module = layer.linear_attn
                module._iris_original = module.forward
                module.forward = types.MethodType(_make_gdn_forward(self, self.linear_layers.index(i), qwen), module)
            if self.uses_lastkv and hasattr(layer, "self_attn") and not hasattr(layer.self_attn, "_iris_original"):
                module = layer.self_attn
                module._iris_original = module.forward
                module.forward = types.MethodType(_make_attention_forward(self, self.full_layers.index(i), qwen), module)

    def context(self, request, valid, prefix_valid, summary_position) -> InteractionContext:
        """`summary_position` [n]: the position the other candidates' summaries are placed at (state's last)."""
        pos = summary_position.view(1, -1, 1).expand(3, -1, 1).to(torch.long)
        probe = torch.zeros(len(request), 1, 1, device=valid.device, dtype=torch.float32)
        cos, sin = self._rotary(probe, pos)
        return InteractionContext(request=request, valid=valid.bool(), prefix_valid=prefix_valid.bool(),
                                  summary_cos=cos, summary_sin=sin)


def _context_of(cache) -> InteractionContext | None:
    return getattr(cache, "iris_ctx", None) if cache is not None else None


def _make_gdn_forward(owner: EncoderInteraction, index: int, qwen):
    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        ctx = _context_of(cache_params)
        if ctx is None or not owner.enabled or hidden_states.shape[1] == 1:
            return self._iris_original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
        original = qwen.torch_chunk_gated_delta_rule

        def kernel(query, key, value, g, beta, initial_state=None, output_final_state=False, **kw):
            valid = ctx.valid[:, : g.shape[1]].to(g.dtype).unsqueeze(-1)
            g, beta = g * valid, beta * valid.to(beta.dtype)                    # padding: identity transitions
            out0, write = original(query, key, value, g, beta, initial_state=None, output_final_state=True, **kw)
            decay = torch.exp(g.float().sum(1))                                 # [n, H] total scalar decay
            weights = picaso_weights(decay, ctx.others)                         # [H, n, n]
            aggregate = torch.einsum("hij,jhkv->ihkv", weights, write.float()).to(write.dtype)
            start = aggregate * owner.gamma[index].to(write.dtype).view(1, -1, 1, 1)
            if initial_state is not None:
                start = start + initial_state
            out1, final = original(query, key, torch.zeros_like(value), g, beta, initial_state=start,
                                   output_final_state=output_final_state, **kw)
            return out0 + out1, (final + write if output_final_state else None)

        qwen.torch_chunk_gated_delta_rule = kernel
        try:
            return self._iris_original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
        finally:
            qwen.torch_chunk_gated_delta_rule = original

    return forward


def _make_attention_forward(owner: EncoderInteraction, index: int, qwen):
    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        ctx = _context_of(past_key_values)
        theta = owner.theta[index]
        if ctx is None or not owner.enabled or (not torch.is_grad_enabled() and float(theta) == 0.0):
            return self._iris_original(hidden_states, position_embeddings, attention_mask,
                                       past_key_values=past_key_values, **kwargs)
        n, t = hidden_states.shape[:2]
        hidden_shape = (n, t, -1, self.head_dim)
        query, gate = torch.chunk(self.q_proj(hidden_states).view(n, t, -1, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(n, t, -1)
        query = self.q_norm(query.view(hidden_shape)).transpose(1, 2)
        key_raw = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query, key = qwen.apply_rotary_pos_emb(query, key_raw, cos, sin)
        keys, values = past_key_values.update(key, value, self.layer_idx)        # read-only: prefix ; own
        groups = self.num_key_value_groups
        keys_r, values_r = qwen.repeat_kv(keys, groups), qwen.repeat_kv(values, groups)
        p = keys.shape[2] - t
        # own keys: the state's valid tokens, then causal over the candidate's own valid tokens
        causal = torch.ones(t, t, dtype=torch.bool, device=query.device).tril()
        own = torch.cat([ctx.prefix_valid[:, None, None, :p].expand(n, 1, t, p),
                         (causal.view(1, 1, t, t) & ctx.valid[:, None, None, :t])], dim=-1)
        scores = torch.matmul(query.float(), keys_r.float().transpose(2, 3)) * self.scaling
        neg = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~own, neg)
        out_own = torch.matmul(torch.softmax(scores, -1), values_r.float())
        # summaries: every other candidate's last token, at the summary position
        last = ctx.valid[:, :t].long().sum(-1).sub(1).clamp_min(0)
        rows = torch.arange(n, device=query.device)
        k_sum = key_raw[rows, :, last].unsqueeze(2)                               # [n, kvh, 1, d]
        _, k_sum = qwen.apply_rotary_pos_emb(k_sum, k_sum, ctx.summary_cos.to(k_sum.dtype),
                                             ctx.summary_sin.to(k_sum.dtype))
        v_sum = value[rows, :, last].unsqueeze(2)
        k_sum = qwen.repeat_kv(k_sum, groups).squeeze(2).float()                  # [n(j), h, d]
        v_sum = qwen.repeat_kv(v_sum, groups).squeeze(2).float()
        s_other = torch.einsum("ihtd,jhd->ihtj", query.float(), k_sum) * self.scaling
        s_other = s_other.masked_fill(~ctx.others.view(n, 1, 1, n), neg)
        joint = torch.softmax(torch.cat([scores, s_other], dim=-1), dim=-1)
        out_joint = torch.matmul(joint[..., :keys.shape[2]], values_r.float()) + \
            torch.einsum("ihtj,jhd->ihtd", joint[..., keys.shape[2]:], v_sum)
        out = (out_own + theta.float() * (out_joint - out_own)).to(hidden_states.dtype)
        out = out.transpose(1, 2).reshape(n, t, -1).contiguous() * torch.sigmoid(gate)
        return self.o_proj(out), None

    return forward
