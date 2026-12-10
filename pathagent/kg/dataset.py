"""FB15k-237 splits + entity names, stored as plain TSV (MID strings everywhere)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .types import Triple, inv

SPLITS = ("train", "valid", "test")


def read_triples(path: Path) -> list[Triple]:
    with open(path) as f:
        return [tuple(line.rstrip("\n").split("\t")) for line in f if line.strip()]


def write_triples(path: Path, triples) -> None:
    with open(path, "w") as f:
        for h, r, t in triples:
            f.write(f"{h}\t{r}\t{t}\n")


def read_mapping(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                out[parts[0]] = parts[1]
    return out


@dataclass
class KGDataset:
    train: list[Triple]
    valid: list[Triple]
    test: list[Triple]
    names: dict[str, str] = field(default_factory=dict)
    descs: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, data_dir: str | Path) -> "KGDataset":
        d = Path(data_dir)
        return cls(
            *(read_triples(d / f"{s}.tsv") for s in SPLITS),
            names=read_mapping(d / "entity2text.txt"),
            descs=read_mapping(d / "entity2textlong.txt"),
        )

    def split(self, name: str) -> list[Triple]:
        return getattr(self, name)

    @cached_property
    def entities(self) -> list[str]:
        return sorted({x for s in SPLITS for h, _, t in self.split(s) for x in (h, t)})

    @cached_property
    def relations(self) -> list[str]:
        return sorted({r for s in SPLITS for _, r, _ in self.split(s)})

    @cached_property
    def true_answers(self) -> dict[tuple[str, str], set[str]]:
        """(anchor, qrel) -> all known answers over all splits (for filtered ranking)."""
        d: dict[tuple[str, str], set[str]] = defaultdict(set)
        for s in SPLITS:
            for h, r, t in self.split(s):
                d[(h, r)].add(t)
                d[(t, inv(r))].add(h)
        return d
