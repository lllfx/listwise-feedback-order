"""Check that the LoRA judge of lora_online.py, before any learning, reads the slot logits the engine read (the paper,
appendix app:lora): batch of one and batches of 32 (right-padded, read at each row's last real token) against the
engine's logits stored in the cache.

    CUDA_VISIBLE_DEVICES=1 python3 scripts/lora_readout_check.py results/lora/movielens/cache-test.pt
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora_online as LO  # noqa: E402


def main() -> None:
    data = torch.load(sys.argv[1], weights_only=False)
    n = len(data["ids"]) if len(sys.argv) < 3 else int(sys.argv[2])
    judge = LO.Judge(LO._local(data["model"]), data["slot_ids"], 16, False)
    judge.model.eval()
    engine = [torch.tensor(l) for l in data["logits"][:n]]
    with torch.no_grad():
        z1 = [judge.slot_logits(data, [i]).cpu()[0] for i in range(n)]
        z32 = []
        for s in range(0, n, 32):
            z32 += list(judge.slot_logits(data, list(range(s, min(s + 32, n)))).cpu())
    for name, z in (("batch 1", z1), ("batch 32", z32)):
        diff = max(float((z[i][:len(engine[i])] - engine[i]).abs().max()) for i in range(n))
        same = sum(int(z[i][:len(engine[i])].argmax()) == int(engine[i].argmax()) for i in range(n))
        print(f"{name}: {n} records, max |slot logit - engine| {diff:.4f}, same argmax {same}/{n}")


if __name__ == "__main__":
    main()
