"""ReAct-style PathAgent: the LLM calls graph tools (budget T) and then submits a ranking."""
from __future__ import annotations

import json

from ..kg.types import Query
from ..llm.base import LLMBackend
from ..tools.graph_tools import GraphEnv
from ..tools.schemas import EVIDENCE_TOOLS, SUBMIT_RANKING
from . import prompts
from .parsing import extract_json, finalize_ranking, parse_args, parse_evidence, parse_ranking


class PathAgent:
    def __init__(self, llm: LLMBackend, env: GraphEnv, cfg: dict):
        self.llm, self.env, self.cfg = llm, env, cfg
        self.tool_schemas = list(EVIDENCE_TOOLS.values())

    def run(self, query: Query, candidates: list[str], banned=frozenset(), anonymize: bool = False) -> dict:
        budget, cfg = self.cfg["max_tool_calls"], self.cfg
        sess = self.env.session(query, candidates, banned, anonymize)
        messages = [
            {"role": "system", "content": prompts.agent_system(len(candidates), budget, anonymize)},
            {"role": "user", "content": prompts.AGENT_USER.format(
                query=sess.render_query(), candidates=sess.render_candidates())},
        ]
        n_calls, submission, turns, usage = 0, None, 0, {"prompt": 0, "completion": 0}

        while submission is None and turns < cfg["max_turns"]:
            turns += 1
            tools = (self.tool_schemas + [SUBMIT_RANKING]) if n_calls < budget else [SUBMIT_RANKING]
            resp = self.llm.chat(messages, tools=tools)
            for k in usage:
                usage[k] += resp.usage.get(k, 0)
            messages.append(resp.to_message())

            if not resp.tool_calls:  # model answered in text: accept a JSON ranking, else nudge
                data = extract_json(resp.content)
                if data and "ranking" in data:
                    submission = data
                else:
                    messages.append({"role": "user", "content": prompts.NUDGE})
                continue

            for tc in resp.tool_calls:
                if tc.name == "submit_ranking":
                    submission = parse_args(tc.arguments)
                    out = json.dumps({"status": "received"})
                elif n_calls < budget and tc.name in EVIDENCE_TOOLS:
                    n_calls += 1
                    result = json.loads(sess.call(tc.name, parse_args(tc.arguments)))
                    result["tool_calls_left"] = budget - n_calls
                    out = json.dumps(result, ensure_ascii=False)
                else:
                    out = json.dumps({"error": "tool budget exhausted; call submit_ranking now"})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})

        submission = submission or {}
        selected = parse_ranking(submission.get("ranking"), sess.namer, candidates)
        return {
            "ranking": finalize_ranking(selected, candidates),
            "selected": selected,
            "evidence": parse_evidence(submission.get("evidence"), sess.namer),
            "fallback": not selected,                 # no usable ranking -> RotatE order
            "n_tool_calls": n_calls,
            "n_turns": turns,
            "tool_log": sess.log,
            "seen_edges": sorted(map(list, sess.seen_edges)),
            "usage": usage,
            "handles": sess.namer.handle_of,
            **({"messages": messages} if cfg.get("keep_messages") else {}),
        }
