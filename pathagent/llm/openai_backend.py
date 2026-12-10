"""Any OpenAI-compatible chat endpoint (OpenAI, vLLM `--enable-auto-tool-choice`, Ollama)."""
from __future__ import annotations

import os
import time

from .base import LLMResponse, ToolCall


class OpenAIBackend:
    def __init__(self, cfg: dict):
        from openai import OpenAI

        self.cfg = cfg
        self.name = cfg["model"]
        self.client = OpenAI(base_url=cfg.get("base_url"),
                             api_key=os.environ.get(cfg.get("api_key_env", "OPENAI_API_KEY"), "EMPTY"))

    def chat(self, messages, tools=None, tool_choice=None, retries: int = 5) -> LLMResponse:
        kwargs = dict(model=self.cfg["model"], messages=messages,
                      temperature=self.cfg.get("temperature", 0.0), max_tokens=self.cfg.get("max_tokens", 1024))
        if tools:
            kwargs.update(tools=tools, tool_choice=tool_choice or self.cfg.get("tool_choice", "auto"))
        for attempt in range(retries):
            try:
                r = self.client.chat.completions.create(**kwargs)
                break
            except Exception:  # rate limits / transient server errors
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
        msg = r.choices[0].message
        calls = [ToolCall(tc.id, tc.function.name, tc.function.arguments or "{}") for tc in (msg.tool_calls or [])]
        usage = {"prompt": r.usage.prompt_tokens, "completion": r.usage.completion_tokens} if r.usage else {}
        return LLMResponse(msg.content or "", calls, usage)
