"""Reading a candidate-memory checkpoint's decision-head inputs and decisions on a collated batch."""
from __future__ import annotations


def candidate_vectors(model, batch, device):
    """c [B, d], u_pre [B, K, d] or [B, K, slots, d], mask [B, K]."""
    import torch
    from iris.finetune import _autocast, _to_device

    batch = dict(batch); batch.pop("size", None); batch.pop("truncated", None)
    batch = _to_device(batch, device)
    counts, mask = batch["option_counts"], batch["option_mask"]
    with torch.no_grad(), _autocast(device):
        if model.conditioning == "state":
            prefix = model.encode_prefix(batch["state_inputs"])
            c = model.context_proj(prefix.pooled.to(model.context_proj.weight.dtype))
            rows = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
            flat = model.encode_options_after(prefix, rows, batch["option_chunks"], c)
        else:
            c = model.encode_state_inputs(batch["state_inputs"])
            if model.pooling != "last":
                rows = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
                flat = model.encode_option_chunks_with_state(c, rows, batch["option_chunks"])
            else:
                flat = model.encode_option_chunks(batch["option_chunks"])
        u = model._pack(flat, counts, mask.shape[1])
    return c.float(), u.float(), mask, batch["target_probs"]


def decide(model, c, u, mask):
    import torch
    with torch.no_grad():
        out = model.core(c.to(model.context_proj.weight.dtype), u.to(model.context_proj.weight.dtype), mask)
    q = out["q"].float()
    p_null = out["p_null"].float() if "p_null" in out else torch.zeros(q.shape[0], device=q.device)
    return q, p_null, out.get("slot_weights")
