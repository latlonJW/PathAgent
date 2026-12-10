"""In-memory training graph with inverse edges and short-path enumeration."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .types import Edge, Triple, canon, inv

Path_ = tuple[Edge, ...]  # a path is a chain of edges anchor -> ... -> target


class KnowledgeGraph:
    def __init__(self, triples: Iterable[Triple]):
        out: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        pair: dict[tuple[str, str], set[str]] = defaultdict(set)
        by_rel: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for h, r, t in set(triples):
            for a, rr, b in ((h, r, t), (t, inv(r), h)):
                out[a][rr].add(b)
                pair[(a, b)].add(rr)
                by_rel[rr].append((a, b))
        self._out = {e: dict(rels) for e, rels in out.items()}
        self._pair = dict(pair)
        self._by_rel = dict(by_rel)
        self._nbrs = {e: set().union(*rels.values()) for e, rels in self._out.items()}
        self._sources = {r: sorted({a for a, _ in ps}) for r, ps in self._by_rel.items()}

    # ---- basic lookups -------------------------------------------------
    def has_edge(self, a: str, r: str, b: str) -> bool:
        return r in self._pair.get((a, b), ())

    def neighbors(self, e: str, r: str | None = None) -> set[str]:
        if r is None:
            return self._nbrs.get(e, set())
        return self._out.get(e, {}).get(r, set())

    def degree(self, e: str) -> int:
        return sum(len(v) for v in self._out.get(e, {}).values())

    def incident_edges(self, e: str) -> list[Edge]:
        return [(e, r, b) for r, bs in self._out.get(e, {}).items() for b in bs]

    def relations(self) -> list[str]:
        return list(self._by_rel)

    def pairs(self, r: str) -> list[tuple[str, str]]:
        return self._by_rel.get(r, [])

    def sources(self, r: str) -> list[str]:
        return self._sources.get(r, [])

    # ---- paths ---------------------------------------------------------
    def paths(self, a: str, b: str, max_len: int = 2, banned: frozenset | set = frozenset()) -> list[Path_]:
        """All simple paths of length <= max_len (1 or 2) from a to b.

        `banned` holds canonical triples that must not be used (edge-deletion experiments).
        """
        ok = (lambda e: canon(e) not in banned) if banned else (lambda e: True)
        result: list[Path_] = [((a, r, b),) for r in self._pair.get((a, b), ()) if ok((a, r, b))]
        if max_len >= 2:
            for m in self.neighbors(a) & self.neighbors(b):
                if m == a or m == b:
                    continue
                first = [(a, r1, m) for r1 in self._pair[(a, m)] if ok((a, r1, m))]
                second = [(m, r2, b) for r2 in self._pair[(m, b)] if ok((m, r2, b))]
                result.extend((e1, e2) for e1 in first for e2 in second)
        return result

    def follow(self, a: str, body: tuple[str, ...], cap: int | None = None) -> set[str]:
        """Entities reachable from `a` by following the relation sequence `body`."""
        frontier = {a}
        for r in body:
            nxt: set[str] = set()
            for x in frontier:
                nxt |= self.neighbors(x, r)
                if cap and len(nxt) > cap:
                    break
            frontier = nxt
        frontier.discard(a)
        return frontier


def pattern(path: Path_) -> tuple[str, ...]:
    return tuple(r for _, r, _ in path)
