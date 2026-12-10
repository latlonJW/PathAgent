"""Evidence-removal interventions on the training graph.

Given an original PathAgent result for query q with top-1 prediction c*:
  cited   : delete the edges of the (valid) paths the agent cited for c*
  all     : delete every edge on every path (len <= 2) from E0 to c*   -> no path evidence left
  random  : control — delete the same number (= |cited|) of random edges incident to E0 or c*
            that are NOT on any E0 ~> candidate path
Then rerun the agent with these edges banned and compare top-1 (flip rate) and rank.
"""
from __future__ import annotations

import random

from ..kg.graph import KnowledgeGraph
from ..kg.types import canon
from .faithfulness import valid_paths_for

MODES = ("cited", "all", "random")


def banned_edges(kg: KnowledgeGraph, result: dict, anchor: str, mode: str, seed: int = 0) -> set | None:
    """Returns canonical triples to delete, or None if the intervention is undefined for this query."""
    top1 = result["ranking"][0]
    cited = {canon(tuple(e)) for p in valid_paths_for(kg, result, anchor, top1) for e in p}
    if not cited:
        return None  # nothing (valid) cited for top-1 -> skip this query
    if mode == "cited":
        return cited
    on_paths = {canon(e) for p in kg.paths(anchor, top1, 2) for e in p}
    if mode == "all":
        return on_paths
    if mode == "random":
        # Exclude edges on ANY E0 ~> candidate path: deleting those would also weaken competitors
        # and make the control less neutral.
        evidence = set(on_paths)
        for c in result.get("candidates", []):
            evidence |= {canon(e) for p in kg.paths(anchor, c, 2) for e in p}
        pool = sorted({canon(e) for x in (anchor, top1) for e in kg.incident_edges(x)} - evidence)
        rng = random.Random(f"{seed}-{result.get('qid')}")
        return set(rng.sample(pool, min(len(cited), len(pool))))
    raise ValueError(mode)
