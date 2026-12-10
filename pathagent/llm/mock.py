"""Scripted LLM for offline smoke tests: rules -> paths(E1..E10) -> rank by best rule_conf.

It behaves like a path reranker, so it exercises the whole agent loop (tool calls,
citations, faithfulness checks, counterfactuals) without any GPU or API key.
"""
from __future__ import annotations

import json
import re

from .base import LLMResponse, ToolCall


class MockLLM:
    name = "mock"

    def chat(self, messages, tools=None, tool_choice=None) -> LLMResponse:
        tool_names = {t["function"]["name"] for t in tools or []}
        cands = re.findall(r"^\d+\. (E\d+)", messages[1]["content"], flags=re.M)
        if not tools:  # single-shot reranker baselines: keep order reversed-by-nothing
            return LLMResponse(json.dumps({"ranking": cands}))
        done = [tc["function"]["name"] for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls", [])]
        if "get_rules" not in done and "get_rules" in tool_names:
            return self._call("get_rules", {})
        if "find_paths" not in done and "find_paths" in tool_names:
            return self._call("find_paths", {"candidates": cands[:10]})
        best: dict[str, tuple[float, list]] = {}
        for m in messages:
            if m["role"] == "tool" and '"results"' in m["content"]:
                for row in json.loads(m["content"]).get("results", []):
                    if row.get("paths"):
                        p = row["paths"][0]
                        best[row["candidate"]] = (p["rule_conf"], p["path"])
        ranking = sorted(best, key=lambda c: (-best[c][0], cands.index(c)))
        evidence = [{"candidate": c, "path": best[c][1]} for c in ranking[:3]]
        return self._call("submit_ranking", {"ranking": ranking, "evidence": evidence})

    @staticmethod
    def _call(name: str, args: dict) -> LLMResponse:
        return LLMResponse("", [ToolCall(f"call_{name}", name, json.dumps(args))])
