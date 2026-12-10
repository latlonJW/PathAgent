"""Path faithfulness of agent citations.

For every cited path we check:
  exists    : every edge is in the training graph
  connects  : the edges chain from the query entity E0 to the cited candidate
  grounded  : every edge was actually shown to the agent by a tool in this episode
A citation is *valid* if exists & connects; *faithful* if also grounded.
"""
from __future__ import annotations

import numpy as np

from ..kg.graph import KnowledgeGraph
from ..kg.types import canon


def check_path(kg: KnowledgeGraph, edges, anchor: str, cand: str, seen: set) -> dict:
    if not edges:
        return {"parsed": False, "exists": False, "connects": False, "grounded": False}
    exists = all(kg.has_edge(a, r, b) for a, r, b in edges)
    connects = edges[0][0] == anchor and edges[-1][2] == cand and all(
        edges[i][2] == edges[i + 1][0] for i in range(len(edges) - 1))
    grounded = all(canon(tuple(e)) in seen for e in edges)
    return {"parsed": True, "exists": exists, "connects": connects, "grounded": grounded}


def valid_paths_for(kg: KnowledgeGraph, result: dict, anchor: str, cand: str) -> list[list]:
    """Cited edge lists for `cand` that exist and connect (used by evidence removal)."""
    seen = {tuple(e) for e in result.get("seen_edges", [])}
    out = []
    for cit in result.get("evidence", {}).get(cand, []):
        chk = check_path(kg, cit["edges"], anchor, cand, seen)
        if chk["exists"] and chk["connects"]:
            out.append(cit["edges"])
    return out


def faithfulness_report(kg: KnowledgeGraph, rows: list[dict]) -> dict:
    """rows: result records with keys anchor, ranking, evidence, seen_edges."""
    checks, top1_cited, top1_valid = [], [], []
    for row in rows:
        seen = {tuple(e) for e in row.get("seen_edges", [])}
        evidence = row.get("evidence", {})
        for cand, cits in evidence.items():
            for cit in cits:
                checks.append(check_path(kg, cit["edges"], row["anchor"], cand, seen))
        top1 = row["ranking"][0]
        top1_cited.append(bool(evidence.get(top1)))
        top1_valid.append(bool(valid_paths_for(kg, row, row["anchor"], top1)))
    rate = lambda key: float(np.mean([c[key] for c in checks])) if checks else float("nan")  # noqa: E731
    return {
        "n_citations": len(checks),
        "citations_per_query": len(checks) / max(1, len(rows)),
        "parse_rate": rate("parsed"),
        "exists_rate": rate("exists"),
        "valid_rate": float(np.mean([c["exists"] and c["connects"] for c in checks])) if checks else float("nan"),
        "grounded_rate": float(np.mean([c["exists"] and c["connects"] and c["grounded"] for c in checks]))
        if checks else float("nan"),
        "top1_cited_rate": float(np.mean(top1_cited)) if rows else float("nan"),
        "top1_valid_rate": float(np.mean(top1_valid)) if rows else float("nan"),
    }
