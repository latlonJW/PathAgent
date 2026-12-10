"""Step 7: evidence-removal counterfactuals on an existing PathAgent run.

  python scripts/07_counterfactual.py --split test --mode cited
  python scripts/07_counterfactual.py --split test --mode all
  python scripts/07_counterfactual.py --split test --mode random   # control

Reads  outputs/runs/<exp>/<split>/pathagent.jsonl
Writes outputs/runs/<exp>/<split>/cf_<mode>.jsonl
Queries whose top-1 has no valid cited path are skipped (reported as coverage).
"""
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathagent.config import base_parser, parse_config, work_path  # noqa: E402
from pathagent.eval.counterfactual import MODES, banned_edges  # noqa: E402
from pathagent.eval.metrics import rerank_rank  # noqa: E402
from pathagent.retrieval.candidates import load_jsonl, record_to_query  # noqa: E402
from pathagent.runner import build_env, build_method, run_all  # noqa: E402


def intervene(agent, kg, mode, orig: dict) -> dict:
    banned = banned_edges(kg, orig, orig["anchor"], mode)
    q = record_to_query(orig)
    anonymize = orig.get("anonymized", False)
    out = agent.run(q, orig["candidates"], banned=frozenset(banned), anonymize=anonymize)
    return {
        "qid": orig["qid"], "mode": mode, "n_banned": len(banned),
        "orig_top1": orig["ranking"][0], "new_top1": out["ranking"][0],
        "flip": out["ranking"][0] != orig["ranking"][0],
        "orig_rank": orig["rank"],
        "rank": rerank_rank(orig["gold"], orig["candidates"], out["ranking"], orig["rotate_rank"]),
        **{k: orig.get(k) for k in ("rel_cat", "deg_bucket", "direction", "gold", "candidates", "anchor")},
        **{k: out[k] for k in ("ranking", "evidence", "n_tool_calls", "fallback")},
    }


def main():
    p = base_parser(__doc__)
    p.add_argument("--split", default="test")
    p.add_argument("--mode", choices=MODES, required=True)
    args, cfg = parse_config(p)

    env = build_env(cfg)
    agent = build_method("pathagent", cfg, env)
    originals = load_jsonl(work_path(cfg, "runs", cfg["run"]["exp"], args.split, "pathagent.jsonl"))
    eligible = [r for r in originals if banned_edges(env.kg, r, r["anchor"], "cited") is not None]
    print(f"{len(eligible)}/{len(originals)} queries have a valid cited path for top-1")

    out = work_path(cfg, "runs", cfg["run"]["exp"], args.split, f"cf_{args.mode}.jsonl")
    rows = run_all(partial(intervene, agent, env.kg, args.mode), eligible, out, cfg["run"]["workers"])
    flip = sum(r["flip"] for r in rows) / max(1, len(rows))
    print(f"{out.name}: n={len(rows)} flip_rate={flip:.3f}")


if __name__ == "__main__":
    main()
