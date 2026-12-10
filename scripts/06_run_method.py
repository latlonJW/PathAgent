"""Step 6: run one reranking method on a query subset.

  python scripts/06_run_method.py --method pathagent --split test
  python scripts/06_run_method.py --method pathagent --split test --anonymize
  python scripts/06_run_method.py --method pathagent --split valid --tag T3 --set agent.max_tool_calls=3

Output: outputs/runs/<exp>/<split>/<method>[_anon][_<tag>].jsonl  (resumable)
"""
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathagent.config import base_parser, parse_config, work_path  # noqa: E402
from pathagent.eval.metrics import summarize  # noqa: E402
from pathagent.runner import METHODS, build_env, build_method, evaluate_one, load_query_records, run_all  # noqa: E402


def run_name(method: str, anonymize: bool, tag: str | None) -> str:
    return method + ("_anon" if anonymize else "") + (f"_{tag}" if tag else "")


def main():
    p = base_parser(__doc__)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--anonymize", action="store_true")
    p.add_argument("--tag", default=None, help="suffix for ablation runs")
    p.add_argument("--limit", type=int, default=None, help="debug: first N queries")
    args, cfg = parse_config(p)

    env = build_env(cfg)
    method = build_method(args.method, cfg, env)
    records = load_query_records(cfg, args.split, limit=args.limit)
    kwargs = {"anonymize": True} if args.anonymize else {}
    out = work_path(cfg, "runs", cfg["run"]["exp"], args.split, run_name(args.method, args.anonymize, args.tag) + ".jsonl")
    workers = 1 if args.method in ("rotate", "path") else cfg["run"]["workers"]
    rows = run_all(partial(evaluate_one, method, **kwargs), records, out, workers)

    m = summarize([r["rank"] for r in rows])
    base = summarize([r["rotate_rank"] for r in rows])
    print(f"{out.name}: n={m['n']} MRR={m['MRR']:.4f} H@1={m['H@1']:.4f} H@3={m['H@3']:.4f} "
          f"H@10={m['H@10']:.4f}  (RotatE MRR={base['MRR']:.4f})")


if __name__ == "__main__":
    main()
