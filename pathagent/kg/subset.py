"""Stratified query subset: relation category x direction x anchor-degree bucket."""
from __future__ import annotations

import random
from collections import defaultdict

import numpy as np

from .graph import KnowledgeGraph
from .types import Query, Triple


def relation_categories(train: list[Triple], thr: float = 1.5) -> dict[str, str]:
    """Bordes et al. 1-1 / 1-N / N-1 / N-N categories from average tails-per-head etc."""
    tails, heads = defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(set))
    for h, r, t in train:
        tails[r][h].add(t)
        heads[r][t].add(h)
    cats = {}
    for r in tails:
        tph = np.mean([len(v) for v in tails[r].values()])
        hpt = np.mean([len(v) for v in heads[r].values()])
        cats[r] = f"{'N' if hpt >= thr else '1'}-{'N' if tph >= thr else '1'}"
    return cats


def degree_buckets(values: list[int]) -> tuple[float, float]:
    lo, hi = np.quantile(values, [1 / 3, 2 / 3])
    return float(lo), float(hi)


def bucket(deg: int, cuts: tuple[float, float]) -> str:
    return "low" if deg <= cuts[0] else ("mid" if deg <= cuts[1] else "high")


def stratified_sample(queries: list[Query], kg: KnowledgeGraph, rel_cat: dict[str, str],
                      n: int, seed: int = 0) -> list[dict]:
    """Proportional stratified sample; returns rows with stratum annotations."""
    degs = [kg.degree(q.anchor) for q in queries]
    cuts = degree_buckets(degs)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for q, d in zip(queries, degs):
        row = {"qid": q.qid, "rel": q.rel, "direction": q.direction,
               "rel_cat": rel_cat.get(q.rel, "N-N"), "anchor_degree": d, "deg_bucket": bucket(d, cuts)}
        strata[(row["rel_cat"], row["direction"], row["deg_bucket"])].append(row)

    rng = random.Random(seed)
    total = len(queries)
    chosen: list[dict] = []
    leftovers: list[dict] = []
    for key in sorted(strata):
        rows = strata[key][:]
        rng.shuffle(rows)
        k = min(len(rows), max(1, int(n * len(rows) / total)))
        chosen += rows[:k]
        leftovers += rows[k:]
    rng.shuffle(leftovers)
    chosen += leftovers[: max(0, n - len(chosen))]
    return sorted(chosen[:n], key=lambda r: r["qid"])
