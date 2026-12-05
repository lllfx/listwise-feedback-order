"""Evidence for two statements of the paper's appendix that no other script writes out (review checks).

    CUDA_VISIBLE_DEVICES=1 python3 scripts/review_evidence.py > logs/review-evidence.log

1. b* is not an equilibrium: the norm of the zero-sum part of the expected update F_l at b* and at b = 0, for gold
   answers, the unlikelihood loss and right-only learning, five judge-domain pairs (K = 16 records, b* from
   results/online/stability-spectrum/<pair>.json).
2. Decisions changed by the interventions at zero shot: the temperature (OneJev, AndroidControl T = 8, 16; MovieLens
   T = 0.25, 0.125) and the content noise (AndroidControl, sigma = 3, 6, 10; stream seed 1, test seed 2), with the
   records that switch between abstaining and choosing and the number of abstentions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import content_noise_sweep as CN  # noqa: E402
import meanfield_bias as M  # noqa: E402
import stability_analysis as SA  # noqa: E402

TAGS = {"OneJev / AndroidControl": "onejev-ac", "decider / AndroidControl": "decider-ac", "OneJev / MovieLens": "onejev-ml",
        "Llama / MovieLens": "llama-ml", "Mistral / MovieLens": "mistral-ml"}
LOSSES = {"gold": ("full", "proportional", "none"), "unlikelihood": ("bandit", "proportional", "none"), "right-only": ("bandit", "none", "none")}


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("== zero-sum norm of the expected update at b* and at b = 0 (K = 16 records)")
    for name, p in SA.PAIRS.items():
        D = M.prepare(Path(p) / "listwise-ac-train30k.pt", dev); D = M.subset(D, D["k"] == 16)
        (_, row), = json.loads(Path(f"results/online/stability-spectrum/{TAGS[name]}.json").read_text())["pairs"].items()
        bstar = torch.tensor(row["bstar"], device=dev); b0 = torch.zeros_like(bstar)
        cells = []
        for loss, (m, n, i) in LOSSES.items():
            f = lambda b: float((SA.Q.T @ M.expected_grad(D, b, m, n, i)[:16].double().cpu()).norm())
            cells.append(f"{loss} {f(bstar):.4f} (b=0 {f(b0):.4f})")
        print(f"  {name:26s} " + "  ".join(cells), flush=True)
    print("== decisions changed at zero shot by the interventions")
    dec = lambda D: M.S.decide(M.outputs(D, torch.zeros(D["z"].shape[1], device=dev)), 0.0)[0]
    for dom, path, temps in (("AndroidControl", "results/head_inputs", (8, 16)), ("MovieLens", "results/head_inputs/movielens", (0.25, 0.125))):
        for split, seed in (("listwise-ac-train30k.pt", 1), ("listwise-ac-test_idd.pt", 2)):
            D = M.prepare(Path(path) / split, dev); p0 = dec(D); n = len(p0); out = []
            for T in temps:
                p = dec({**D, "z": D["z"] / T}); out.append(f"T={T}: {int((p != p0).sum())}/{n} changed")
            if dom == "AndroidControl":
                for s in (3, 6, 10):
                    p = dec(CN.noised(D, s, seed)); ab = ((p == 0) != (p0 == 0))
                    out.append(f"noise sigma={s}: {int(ab.sum())}/{n} switch abstain<->choose ({100 * float(ab.float().mean()):.2f}%), "
                               f"abstentions {int((p0 == 0).sum())} -> {int((p == 0).sum())}")
            print(f"  {dom} {split}: " + " | ".join(out), flush=True)


if __name__ == "__main__":
    main()
