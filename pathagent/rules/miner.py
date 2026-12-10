"""Path-pattern mining:  conf(p => r) = supp(p => r) / supp(p).

1. Discovery: for sampled training pairs (x, y) with x -r-> y, enumerate paths x ~> y of
   length <= max_len that do NOT use the edge (x, r, y) itself; count each pattern once per pair.
2. Confidence: for sampled sources x of the pattern, Y = follow(x, p);
   supp(p) = sum |Y|,  supp(p => r) = sum |Y ∩ r(x)|.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from tqdm import tqdm

from ..kg.graph import KnowledgeGraph, pattern
from ..kg.types import canon


@dataclass
class Rule:
    head: str                # relation predicted
    body: tuple[str, ...]    # relation path
    conf: float
    support: int             # supp(p => r) in the confidence sample
    body_support: int        # supp(p) in the confidence sample
    discovered: int          # #sampled training pairs connected by the pattern


def estimate_confidence(kg: KnowledgeGraph, head: str, body: tuple[str, ...],
                        n_sources: int, cap: int, rng: random.Random) -> tuple[float, int, int]:
    sources = kg.sources(body[0])
    if len(sources) > n_sources:
        sources = rng.sample(sources, n_sources)
    supp = body_supp = 0
    for x in sources:
        ys = kg.follow(x, body, cap=cap)
        body_supp += len(ys)
        supp += len(ys & kg.neighbors(x, head))
    return (supp / body_supp if body_supp else 0.0), supp, body_supp


def mine_rules_for(kg: KnowledgeGraph, head: str, cfg: dict, rng: random.Random) -> list[Rule]:
    pairs = kg.pairs(head)
    if len(pairs) > cfg["pairs_per_relation"]:
        pairs = rng.sample(pairs, cfg["pairs_per_relation"])
    counts: Counter = Counter()
    for x, y in pairs:
        banned = {canon((x, head, y))}
        counts.update({pattern(p) for p in kg.paths(x, y, cfg["max_len"], banned)})
    rules = []
    for body, n in counts.most_common():
        if n < cfg["min_support"] or len(rules) >= 3 * cfg["top_rules_per_relation"]:
            break
        conf, s, bs = estimate_confidence(kg, head, body, cfg["conf_sample_sources"], cfg["follow_cap"], rng)
        if conf >= cfg["min_conf"]:
            rules.append(Rule(head, body, round(conf, 4), s, bs, n))
    rules.sort(key=lambda r: (-r.conf, -r.discovered))
    return rules[: cfg["top_rules_per_relation"]]


def mine_rules(kg: KnowledgeGraph, cfg: dict, relations: list[str] | None = None) -> "RuleBase":
    rng = random.Random(cfg.get("seed", 0))
    relations = relations or sorted(kg.relations())
    table = {r: mine_rules_for(kg, r, cfg, rng) for r in tqdm(relations, desc="mining rules")}
    return RuleBase(table)


class RuleBase:
    """Lookup table relation -> ranked rules (covers inverse relations too)."""

    def __init__(self, table: dict[str, list[Rule]]):
        self.table = table
        self._conf = {(r, rule.body): rule.conf for r, rules in table.items() for rule in rules}

    def rules_for(self, rel: str, top: int | None = None) -> list[Rule]:
        rules = self.table.get(rel, [])
        return rules[:top] if top else rules

    def conf(self, rel: str, body: tuple[str, ...]) -> float:
        return self._conf.get((rel, tuple(body)), 0.0)

    def save(self, path: str | Path) -> None:
        with open(path, "w") as f:
            json.dump({r: [asdict(x) for x in rules] for r, rules in self.table.items()}, f, indent=1)

    @classmethod
    def load(cls, path: str | Path) -> "RuleBase":
        with open(path) as f:
            raw = json.load(f)
        return cls({r: [Rule(**{**x, "body": tuple(x["body"])}) for x in rules] for r, rules in raw.items()})
