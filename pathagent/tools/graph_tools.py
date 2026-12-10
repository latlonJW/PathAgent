"""Deterministic graph tools over the TRAINING graph only.

`GraphEnv` holds the shared, read-only resources; `ToolSession` holds per-query state
(handles, banned edges, log of edges shown to the LLM), so sessions are thread-safe.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

from ..kg.dataset import KGDataset
from ..kg.graph import KnowledgeGraph, Path_, pattern
from ..kg.types import Query, canon
from ..rules.miner import RuleBase
from .namer import EntityNamer


@dataclass
class GraphEnv:
    dataset: KGDataset
    kg: KnowledgeGraph
    rules: RuleBase
    cfg: dict  # the `agent` config section

    def session(self, query: Query, candidates: list[str], banned=frozenset(),
                anonymize: bool = False) -> "ToolSession":
        return ToolSession(self, query, candidates, frozenset(banned), anonymize)

    def scored_paths(self, query: Query, cand: str, banned=frozenset()) -> list[tuple[float, Path_]]:
        ps = self.kg.paths(query.anchor, cand, max_len=2, banned=banned)
        scored = [(self.rules.conf(query.qrel, pattern(p)), p) for p in ps]
        scored.sort(key=lambda x: (-x[0], len(x[1])))
        return scored


@dataclass
class ToolSession:
    env: GraphEnv
    query: Query
    candidates: list[str]
    banned: frozenset
    anonymize: bool
    namer: EntityNamer = field(init=False)
    seen_edges: set = field(default_factory=set)   # canonical triples shown to the LLM
    log: list = field(default_factory=list)

    def __post_init__(self):
        self.namer = EntityNamer(self.env.dataset.names, self.anonymize)
        self.namer.handle(self.query.anchor)
        for c in self.candidates:
            self.namer.handle(c)

    # ---- prompt rendering --------------------------------------------
    def render_query(self) -> str:
        return f"{self.namer.show(self.query.anchor)} --{self.query.qrel}--> ?"

    def render_candidates(self) -> str:
        return "\n".join(f"{i + 1}. {self.namer.show(c)}" for i, c in enumerate(self.candidates))

    def render_path(self, path: Path_) -> list[str]:
        tokens = [self.namer.handle(path[0][0])]
        for a, r, b in path:
            tokens += [r, self.namer.handle(b)]
        return tokens

    # ---- dispatch ------------------------------------------------------
    def call(self, name: str, args: dict) -> str:
        fn = {"get_rules": self.get_rules, "find_paths": self.find_paths, "entity_info": self.entity_info}.get(name)
        try:
            out = fn(**args) if fn else {"error": f"unknown tool {name}"}
        except TypeError as exc:
            out = {"error": f"bad arguments: {exc}"}
        self.log.append({"tool": name, "args": args})
        return json.dumps(out, ensure_ascii=False)

    # ---- tools ---------------------------------------------------------
    def get_rules(self, relation: str | None = None, top: int = 10) -> dict:
        rel = relation or self.query.qrel
        if rel not in self.env.rules.table:  # LLMs often pass a truncated relation name
            rel = self.query.qrel
        rules = self.env.rules.rules_for(rel, top)
        return {"relation": rel, "rules": [
            {"pattern": " / ".join(r.body), "conf": r.conf, "support": r.support} for r in rules]}

    def find_paths(self, candidates: list[str]) -> dict:
        cfg = self.env.cfg
        return self.paths_report(candidates, cfg["max_paths_per_candidate"], cfg["max_candidates_per_call"])

    def paths_report(self, candidates: list[str], max_paths: int, max_cands: int) -> dict:
        """find_paths with explicit limits (also used to build static-evidence prompts)."""
        results, new_entities = [], {}
        for tok in list(candidates)[:max_cands]:
            cand = self.namer.resolve(tok)
            if cand not in self.candidates:
                results.append({"candidate": str(tok), "error": "not a candidate handle"})
                continue
            scored = self.env.scored_paths(self.query, cand, self.banned)
            shown = []
            for conf, p in scored[:max_paths]:
                before = set(self.namer.handle_of)
                shown.append({"path": self.render_path(p), "rule_conf": conf})
                self.seen_edges.update(canon(e) for e in p)
                for e in set(self.namer.handle_of) - before:
                    if not self.anonymize:
                        new_entities[self.namer.handle(e)] = self.namer.name(e)
            row = {"candidate": self.namer.handle(cand), "n_paths": len(scored), "paths": shown}
            if not self.anonymize:
                row["name"] = self.namer.name(cand)
            results.append(row)
        out = {"query": self.render_query(), "results": results}
        if new_entities:
            out["entities"] = new_entities
        return out

    def entity_info(self, entity: str) -> dict:
        e = self.namer.resolve(entity)
        if e is None:
            return {"error": f"unknown entity handle {entity}"}
        kg, cfg = self.env.kg, self.env.cfg
        # Respect deleted edges, otherwise degree / relation counts leak them in counterfactual runs.
        counts = Counter(r for _, r, b in kg.incident_edges(e)
                         if not self.banned or canon((e, r, b)) not in self.banned)
        out = {"entity": self.namer.handle(e), "degree": sum(counts.values()),
               "top_relations": counts.most_common(cfg["info_top_relations"])}
        if not self.anonymize:
            out["name"] = self.namer.name(e)
            desc = self.env.dataset.descs.get(e)
            if desc:
                out["description"] = desc[: cfg["desc_chars"]]
        return out
