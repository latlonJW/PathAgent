"""Step 4: mine path patterns + confidences from the training graph (CPU, one-off)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathagent.config import base_parser, parse_config, work_path  # noqa: E402
from pathagent.kg.dataset import KGDataset  # noqa: E402
from pathagent.kg.graph import KnowledgeGraph  # noqa: E402
from pathagent.rules.miner import mine_rules  # noqa: E402


def main():
    _, cfg = parse_config(base_parser(__doc__))
    ds = KGDataset.load(cfg["paths"]["data_dir"])
    kg = KnowledgeGraph(ds.train)
    rb = mine_rules(kg, cfg["rules"])
    rb.save(work_path(cfg, "rules.json"))
    n = sum(len(v) for v in rb.table.values())
    covered = sum(bool(v) for v in rb.table.values())
    print(f"{n} rules for {covered}/{len(rb.table)} relations (incl. inverses)")
    for rel in list(rb.table)[:3]:
        for r in rb.rules_for(rel, 3):
            print(f"  {rel} <= {' / '.join(r.body)}  conf={r.conf}")


if __name__ == "__main__":
    main()
