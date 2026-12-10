"""Query construction and candidate-file I/O (JSONL, one record per query)."""
from __future__ import annotations

import json
from pathlib import Path

from ..kg.dataset import KGDataset
from ..kg.types import Query


def build_queries(ds: KGDataset, split: str, directions: list[str]) -> list[Query]:
    return [Query(f"{split}-{i}-{d}", h, r, t, d)
            for i, (h, r, t) in enumerate(ds.split(split)) for d in directions]


def save_jsonl(path: str | Path, rows) -> None:
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def record_to_query(rec: dict) -> Query:
    return Query(rec["qid"], rec["head"], rec["rel"], rec["tail"], rec["direction"])
