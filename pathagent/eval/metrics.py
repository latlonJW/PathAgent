"""Filtered ranking metrics after reranking, with bootstrap CIs and paired tests.

Candidates are already filtered (other true answers removed), so:
  gold in top-K   -> rank = position of gold in the reranked list
  gold not in K   -> rank = RotatE filtered rank (reranking a top-K list cannot change it)
"""
from __future__ import annotations

import numpy as np

HITS = (1, 3, 10)


def rerank_rank(gold: str, candidates: list[str], ranking: list[str], rotate_rank: float) -> float:
    return float(ranking.index(gold) + 1) if gold in candidates else float(rotate_rank)


def summarize(ranks) -> dict:
    r = np.asarray(ranks, dtype=float)
    out = {"n": int(len(r)), "MRR": float(np.mean(1.0 / r)) if len(r) else float("nan")}
    out.update({f"H@{k}": float(np.mean(r <= k)) if len(r) else float("nan") for k in HITS})
    return out


def bootstrap_ci(values, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a, b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Δ = mean(a) - mean(b) on paired per-query values (e.g. reciprocal ranks); two-sided p."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    p = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))
    return {"delta": float(d.mean()), "ci": (float(np.quantile(boots, .025)), float(np.quantile(boots, .975))),
            "p": float(min(1.0, p))}
