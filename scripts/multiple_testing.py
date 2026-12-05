"""Multiple-comparison adjustments of p-values (Holm step-down, Benjamini-Hochberg), shared by the paired tests."""
from __future__ import annotations


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0.0] * len(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); out[i] = run
    return out


def bh(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i], reverse=True); out = [0.0] * len(ps); run = 1.0
    for k, i in enumerate(order):
        run = min(run, ps[i] * len(ps) / (len(ps) - k)); out[i] = run
    return out
