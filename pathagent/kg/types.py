"""Core value types: triples, edges with inverse relations, and queries.

Inverse relations are written with a leading "~": the edge (a, "~r", b) means (b, r, a).
Every graph traversal works on this doubled edge set, so a head-prediction query
(?, r, t) is simply the tail query (t, ~r, ?).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

Triple = tuple[str, str, str]
Edge = tuple[str, str, str]

INV = "~"


def inv(rel: str) -> str:
    return rel[1:] if rel.startswith(INV) else INV + rel


def canon(edge: Edge) -> Triple:
    """Map a (possibly inverse) edge to the underlying stored triple."""
    a, r, b = edge
    return (b, r[1:], a) if r.startswith(INV) else (a, r, b)


@dataclass(frozen=True)
class Query:
    qid: str
    head: str
    rel: str
    tail: str
    direction: str  # "tail" -> (h, r, ?) ; "head" -> (?, r, t)

    @property
    def anchor(self) -> str:
        return self.head if self.direction == "tail" else self.tail

    @property
    def qrel(self) -> str:
        """Relation from anchor to answer (inverse for head queries)."""
        return self.rel if self.direction == "tail" else inv(self.rel)

    @property
    def answer(self) -> str:
        return self.tail if self.direction == "tail" else self.head

    def to_dict(self) -> dict:
        return asdict(self)
