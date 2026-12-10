"""Per-query entity handles.

E0 = query (anchor) entity, E1..EK = candidates in RotatE order, later entities get the next
free handle as they appear in tool outputs. In anonymized mode the LLM sees only handles,
never names or descriptions; graph structure and relation names are unchanged.
"""
from __future__ import annotations

import re

HANDLE_RE = re.compile(r"\bE(\d+)\b")


class EntityNamer:
    def __init__(self, names: dict[str, str], anonymize: bool):
        self.names = names
        self.anonymize = anonymize
        self.handle_of: dict[str, str] = {}
        self.entity_of: dict[str, str] = {}

    def handle(self, e: str) -> str:
        if e not in self.handle_of:
            h = f"E{len(self.handle_of)}"
            self.handle_of[e] = h
            self.entity_of[h] = e
        return self.handle_of[e]

    def name(self, e: str) -> str | None:
        return None if self.anonymize else self.names.get(e, e)

    def show(self, e: str) -> str:
        """'E3 [Barack Obama]' normally, 'E3' when anonymized."""
        h = self.handle(e)
        return h if self.anonymize else f"{h} [{self.names.get(e, e)}]"

    def resolve(self, token) -> str | None:
        m = HANDLE_RE.search(str(token))
        return self.entity_of.get(f"E{m.group(1)}") if m else None
