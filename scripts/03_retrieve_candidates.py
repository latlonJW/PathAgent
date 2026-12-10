"""Step 3: filtered top-K RotatE candidates for every valid/test query (both directions)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathagent.config import base_parser, parse_config, work_dir, work_path  # noqa: E402
from pathagent.eval.metrics import summarize  # noqa: E402
from pathagent.kg.dataset import KGDataset  # noqa: E402
from pathagent.retrieval.candidates import build_queries, record_to_query, save_jsonl  # noqa: E402
from pathagent.retrieval.rotate import retrieve_candidates  # noqa: E402


def main():
    p = base_parser(__doc__)
    p.add_argument("--splits", nargs="+", default=["valid", "test"])
    args, cfg = parse_config(p)
    ds = KGDataset.load(cfg["paths"]["data_dir"])
    rc = cfg["retrieval"]
    for split in args.splits:
        queries = build_queries(ds, split, rc["directions"])
        recs = retrieve_candidates(ds, queries, work_dir(cfg, "rotate"), rc["top_k"], rc["batch_size"])
        save_jsonl(work_path(cfg, "candidates", f"{split}.jsonl"), recs)
        m = summarize([r["rotate_rank"] for r in recs])
        oracle = sum(record_to_query(r).answer in r["candidates"] for r in recs) / len(recs)
        print(f"[{split}] n={m['n']} RotatE MRR={m['MRR']:.4f} H@1={m['H@1']:.4f} "
              f"H@10={m['H@10']:.4f} gold-in-top{rc['top_k']}={oracle:.4f}")


if __name__ == "__main__":
    main()
