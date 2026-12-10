"""Step 5: stratified query subsets (test ~1000 for final eval, valid ~200 for tuning)."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathagent.config import base_parser, parse_config, work_path  # noqa: E402
from pathagent.kg.dataset import KGDataset  # noqa: E402
from pathagent.kg.graph import KnowledgeGraph  # noqa: E402
from pathagent.kg.subset import relation_categories, stratified_sample  # noqa: E402
from pathagent.retrieval.candidates import load_jsonl, record_to_query, save_jsonl  # noqa: E402


def main():
    _, cfg = parse_config(base_parser(__doc__))
    ds = KGDataset.load(cfg["paths"]["data_dir"])
    kg = KnowledgeGraph(ds.train)
    cats = relation_categories(ds.train)
    for split, n in (("test", cfg["subset"]["n_test"]), ("valid", cfg["subset"]["n_valid"])):
        queries = [record_to_query(r) for r in load_jsonl(work_path(cfg, "candidates", f"{split}.jsonl"))]
        rows = stratified_sample(queries, kg, cats, n, cfg["subset"]["seed"])
        save_jsonl(work_path(cfg, "subsets", f"{split}.jsonl"), rows)
        print(f"[{split}] {len(rows)} queries |", dict(Counter(r["rel_cat"] for r in rows)),
              dict(Counter(r["deg_bucket"] for r in rows)), dict(Counter(r["direction"] for r in rows)))


if __name__ == "__main__":
    main()
