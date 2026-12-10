"""LLM interface: OpenAI-style messages in, (text, tool_calls) out; plus a disk cache."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)

    def to_message(self) -> dict:
        msg: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": tc.id, "type": "function",
                                  "function": {"name": tc.name, "arguments": tc.arguments}}
                                 for tc in self.tool_calls]
        return msg

    @classmethod
    def from_dict(cls, d: dict) -> "LLMResponse":
        return cls(d.get("content", ""), [ToolCall(**tc) for tc in d.get("tool_calls", [])], d.get("usage", {}))


class LLMBackend(Protocol):
    name: str

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             tool_choice: str | None = None) -> LLMResponse: ...


class CachedLLM:
    """Deterministic cache keyed on (model, messages, tools, tool_choice). Thread-safe."""

    def __init__(self, inner: LLMBackend, path: str | Path):
        self.inner, self.name = inner, inner.name
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()

    def chat(self, messages, tools=None, tool_choice=None) -> LLMResponse:
        key = hashlib.sha256(json.dumps([self.name, messages, tools, tool_choice], sort_keys=True).encode()).hexdigest()
        with self._lock:
            row = self._db.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
        if row:
            return LLMResponse.from_dict(json.loads(row[0]))
        resp = self.inner.chat(messages, tools, tool_choice)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(asdict(resp))))
            self._db.commit()
        return resp


def build_llm(cfg: dict) -> LLMBackend:
    """cfg = the `llm` config section."""
    if cfg["backend"] == "mock":
        from .mock import MockLLM
        inner: LLMBackend = MockLLM()
    elif cfg["backend"] == "openai":
        from .openai_backend import OpenAIBackend
        inner = OpenAIBackend(cfg)
    else:
        raise ValueError(f"unknown llm backend {cfg['backend']}")
    return CachedLLM(inner, cfg["cache_path"]) if cfg.get("cache_path") else inner
