"""Turn LLM outputs (tool args or free text) into rankings and cited paths."""
from __future__ import annotations

import json

from ..tools.namer import EntityNamer


def parse_args(raw: str | dict) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        out = json.loads(raw or "{}")
        return out if isinstance(out, dict) else {}
    except json.JSONDecodeError:
        return extract_json(raw) or {}


def extract_json(text: str) -> dict | None:
    """First balanced {...} block in `text` that parses as JSON."""
    text = text or ""
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        depth = 0
        for end in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            if depth == 0:
                try:
                    obj = json.loads(text[start:end + 1])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
                break
    return None


def parse_ranking(tokens, namer: EntityNamer, candidates: list[str]) -> list[str]:
    """Map handle tokens to candidate entity ids (deduplicated, invalid dropped)."""
    cset, out = set(candidates), []
    for tok in tokens if isinstance(tokens, list) else []:
        e = namer.resolve(tok)
        if e in cset and e not in out:
            out.append(e)
    return out


def finalize_ranking(selected: list[str], candidates: list[str]) -> list[str]:
    """Agent's choices first, then the remaining candidates in RotatE order."""
    return selected + [c for c in candidates if c not in set(selected)]


def parse_evidence(items, namer: EntityNamer) -> dict[str, list[dict]]:
    """{candidate_id: [{"tokens": [...], "edges": [[a, r, b], ...] | None}]}"""
    out: dict[str, list[dict]] = {}
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        cand = namer.resolve(item.get("candidate", ""))
        tokens = item.get("path") or []
        if cand is None or not isinstance(tokens, list):
            continue
        out.setdefault(cand, []).append({"tokens": [str(t) for t in tokens], "edges": tokens_to_edges(tokens, namer)})
    return out


def tokens_to_edges(tokens: list, namer: EntityNamer) -> list[list[str]] | None:
    if len(tokens) < 3 or len(tokens) % 2 == 0:
        return None
    ents = [namer.resolve(t) for t in tokens[0::2]]
    if any(e is None for e in ents):
        return None
    rels = [str(r).strip() for r in tokens[1::2]]
    return [[ents[i], rels[i], ents[i + 1]] for i in range(len(rels))]
