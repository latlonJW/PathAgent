"""Step 8: aggregate all runs of a split into outputs/runs/<exp>/report_<split>.md

Tables: (1) main results  (2) breakdowns (incl. gold-evidence availability)  (3) faithfulness  (4) graph dependence  (5) agent behaviour.
All method comparisons use the intersection of query ids, paired bootstrap vs RotatE.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathagent.config import base_parser, parse_config, work_dir, work_path  # noqa: E402
from pathagent.eval.faithfulness import faithfulness_report  # noqa: E402
from pathagent.eval.metrics import bootstrap_ci, paired_bootstrap, summarize  # noqa: E402
from pathagent.retrieval.candidates import load_jsonl, record_to_query  # noqa: E402
from pathagent.runner import build_env  # noqa: E402


def table(header: list[str], rows: list[list]) -> str:
    fmt = lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def rr(rows):
    return [1.0 / r["rank"] for r in rows]


def main():
    p = base_parser(__doc__)
    p.add_argument("--split", default="test")
    args, cfg = parse_config(p)
    run_dir = work_dir(cfg, "runs", cfg["run"]["exp"], args.split)
    runs = {f.stem: load_jsonl(f) for f in sorted(run_dir.glob("*.jsonl")) if not f.stem.startswith("cf_")}
    cfs = {f.stem: load_jsonl(f) for f in sorted(run_dir.glob("cf_*.jsonl"))}
    if not runs:
        sys.exit(f"no runs in {run_dir}")

    common = set.intersection(*({r["qid"] for r in rows} for rows in runs.values()))
    runs = {k: sorted((r for r in v if r["qid"] in common), key=lambda r: r["qid"]) for k, v in runs.items()}
    any_rows = next(iter(runs.values()))
    rotate_rr = [1.0 / r["rotate_rank"] for r in any_rows]
    out = [f"# PathAgent report — {args.split} ({len(common)} common queries)\n"]

    # (1) main results
    in_k = [r["gold_in_topk"] for r in any_rows]
    out.append(f"Gold in top-K (oracle reranking ceiling): **{np.mean(in_k):.3f}**\n")
    rows = []
    for name, rs in runs.items():
        m = summarize([r["rank"] for r in rs])
        lo, hi = bootstrap_ci(rr(rs))
        pb = paired_bootstrap(rr(rs), rotate_rr)
        sub = summarize([r["rank"] for r in rs if r["gold_in_topk"]])
        rows.append([name, m["MRR"], f"[{lo:.3f},{hi:.3f}]", m["H@1"], m["H@3"], m["H@10"],
                     f"{pb['delta']:+.4f}", f"{pb['p']:.3f}", sub["MRR"]])
    out.append("## 1. Main results (filtered)\n")
    out.append(table(["run", "MRR", "95% CI", "H@1", "H@3", "H@10", "ΔMRR vs RotatE", "p", "MRR (gold∈topK)"], rows))

    # (2) breakdowns. gold_evidence: is the gold answer reachable from E0 in the training graph?
    #   none = no path (graph cannot justify it) | weak = paths but max rule conf < 0.1 | strong = conf >= 0.1
    env = build_env(cfg)
    kg = env.kg
    for r in any_rows:
        scored = env.scored_paths(record_to_query(r), r["gold"])
        best = scored[0][0] if scored else None
        r["gold_evidence"] = "none" if best is None else ("strong" if best >= 0.1 else "weak")
    ev = {r["qid"]: r["gold_evidence"] for r in any_rows}
    for rs in runs.values():
        for r in rs:
            r["gold_evidence"] = ev[r["qid"]]
    for key in ("rel_cat", "direction", "deg_bucket", "gold_evidence"):
        groups = sorted({r.get(key) for r in any_rows})
        rows = [[name] + [summarize([r["rank"] for r in rs if r.get(key) == g])["MRR"] for g in groups]
                for name, rs in runs.items()]
        out.append(f"\n## 2. MRR by {key}\n")
        out.append(table(["run"] + [f"{g} (n={sum(r.get(key) == g for r in any_rows)})" for g in groups], rows))

    # (3) faithfulness (agent runs only)
    agent_runs = {k: v for k, v in runs.items() if k.startswith("pathagent")}
    if agent_runs:
        keys = ["citations_per_query", "parse_rate", "exists_rate", "valid_rate", "grounded_rate",
                "top1_cited_rate", "top1_valid_rate"]
        rows = [[name] + [faithfulness_report(kg, rs)[k] for k in keys] for name, rs in agent_runs.items()]
        out.append("\n## 3. Path faithfulness\n")
        out.append(table(["run"] + keys, rows))

    # (4) graph dependence
    out.append("\n## 4. Graph dependence\n")
    rows = []
    for name in runs:
        if name + "_anon" in runs:
            a, b = runs[name], runs[name + "_anon"]
            pb = paired_bootstrap(rr(a), rr(b))
            rows.append([name, summarize([r["rank"] for r in a])["MRR"], summarize([r["rank"] for r in b])["MRR"],
                         f"{pb['delta']:+.4f}", f"[{pb['ci'][0]:.3f},{pb['ci'][1]:.3f}]"])
    if rows:
        out.append("**Entity anonymization** (Δ_anon = MRR_original − MRR_anonymous)\n")
        out.append(table(["method", "MRR orig", "MRR anon", "Δ_anon", "95% CI"], rows))
    if cfs:
        rows = []
        for name, rs in cfs.items():
            flips = [float(r["flip"]) for r in rs]
            lo, hi = bootstrap_ci(flips) if rs else (float("nan"),) * 2
            rows.append([name, len(rs), float(np.mean(flips)), f"[{lo:.3f},{hi:.3f}]",
                         float(np.mean([r["n_banned"] for r in rs])),
                         summarize([r["orig_rank"] for r in rs])["MRR"], summarize([r["rank"] for r in rs])["MRR"]])
        out.append("\n**Evidence removal** (flip = top-1 changes; compare cited/all vs random control)\n")
        out.append(table(["intervention", "n", "flip rate", "95% CI", "#edges removed", "MRR before", "MRR after"], rows))

    # (5) agent behaviour
    if agent_runs:
        rows = []
        for name, rs in agent_runs.items():
            tools = Counter(t["tool"] for r in rs for t in r.get("tool_log", []))
            moved = np.mean([r["ranking"][0] != r["candidates"][0] for r in rs])
            rows.append([name, float(np.mean([r["n_tool_calls"] for r in rs])), float(np.mean([r["fallback"] for r in rs])),
                         float(moved), dict(tools)])
        out.append("\n## 5. Agent behaviour\n")
        out.append(table(["run", "avg tool calls", "fallback rate", "top-1 changed vs RotatE", "tool usage"], rows))

    path = work_path(cfg, "runs", cfg["run"]["exp"], f"report_{args.split}.md")
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nwritten to {path}")


if __name__ == "__main__":
    main()
