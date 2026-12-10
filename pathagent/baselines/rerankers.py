"""Baselines sharing the PathAgent interface:  run(query, candidates, ...) -> {"ranking": [...], ...}

- RotatEOnly      : candidate order as retrieved (no reranking).
- PathReranker    : noisy-OR of rule confidences of all paths E0 ~> c (AnyBURL-style), ties -> RotatE.
- LLMReranker     : one LLM call, no tools. with_paths=True gives the "static evidence" variant
                    (KICGPT-like: the same path evidence is dumped into the prompt instead of retrieved).
"""
from __future__ import annotations

import json

from ..agent import prompts
from ..agent.parsing import extract_json, finalize_ranking, parse_ranking
from ..kg.graph import pattern
from ..kg.types import Query
from ..llm.base import LLMBackend
from ..tools.graph_tools import GraphEnv


class RotatEOnly:
    def run(self, query: Query, candidates: list[str], **_) -> dict:
        return {"ranking": list(candidates)}


class PathReranker:
    def __init__(self, env: GraphEnv):
        self.env = env

    def score(self, query: Query, cand: str, banned=frozenset()) -> float:
        confs = {}
        for conf, p in self.env.scored_paths(query, cand, banned):
            confs[pattern(p)] = conf  # each pattern counted once
        miss = 1.0
        for c in confs.values():
            miss *= 1.0 - c
        return 1.0 - miss

    def run(self, query: Query, candidates: list[str], banned=frozenset(), **_) -> dict:
        scores = {c: self.score(query, c, banned) for c in candidates}
        order = sorted(range(len(candidates)), key=lambda i: (-scores[candidates[i]], i))
        return {"ranking": [candidates[i] for i in order], "scores": [scores[candidates[i]] for i in order]}


class LLMReranker:
    def __init__(self, llm: LLMBackend, env: GraphEnv, cfg: dict, with_paths: bool = False):
        self.llm, self.env, self.cfg, self.with_paths = llm, env, cfg, with_paths

    def run(self, query: Query, candidates: list[str], banned=frozenset(), anonymize: bool = False) -> dict:
        sess = self.env.session(query, candidates, banned, anonymize)
        user = prompts.AGENT_USER.format(query=sess.render_query(), candidates=sess.render_candidates())
        if self.with_paths:
            evidence = sess.paths_report([sess.namer.handle(c) for c in candidates],
                                         self.cfg["static_paths_per_candidate"], len(candidates))
            user += prompts.STATIC_USER_SUFFIX.format(evidence=json.dumps(evidence, ensure_ascii=False))
        messages = [{"role": "system", "content": prompts.notools_system(len(candidates))},
                    {"role": "user", "content": user}]
        resp = self.llm.chat(messages)
        data = extract_json(resp.content) or {}
        selected = parse_ranking(data.get("ranking"), sess.namer, candidates)
        return {"ranking": finalize_ranking(selected, candidates), "selected": selected,
                "fallback": not selected, "usage": resp.usage, "raw": resp.content[:2000]}
