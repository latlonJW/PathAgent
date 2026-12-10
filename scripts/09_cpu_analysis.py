"""CPU-only analysis that needs neither RotatE nor an LLM (progress-report numbers).

1. Dataset / query statistics and relation categories (1-1 / 1-N / N-1 / N-N).
2. Mined-rule statistics (outputs/rules.json).
3. Gold-evidence coverage: for every query, the best rule confidence of any path (len <= 2)
   from the anchor to the gold answer in the TRAINING graph -> none / weak (<0.1) / strong (>=0.1).
4. A standalone rule ranker over ALL entities (noisy-OR of rule confidences, AnyBURL-style):
   filtered MRR / Hits@k and gold-in-top-K, overall and per slice.

    python scripts/09_cpu_analysis.py --split test [--limit 2000] [--workers 4]
Writes outputs/analysis/<split>_rows.jsonl and outputs/analysis/<split>_summary.json.
"""
import json
import sys
import time
from collections import Counter, defaultdict
import multiprocessing as mp
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathagent.config import base_parser, parse_config, work_dir, work_path  # noqa: E402
from pathagent.eval.metrics import bootstrap_ci, summarize  # noqa: E402
from pathagent.kg.dataset import KGDataset  # noqa: E402
from pathagent.kg.graph import KnowledgeGraph  # noqa: E402
from pathagent.kg.subset import bucket, degree_buckets, relation_categories, stratified_sample  # noqa: E402
from pathagent.retrieval.candidates import build_queries, save_jsonl  # noqa: E402
from pathagent.rules.miner import RuleBase  # noqa: E402
from pathagent.tools.graph_tools import GraphEnv  # noqa: E402

G = {}  # shared read-only state for forked workers
TOPKS = (10, 20, 30)


def evidence_label(best):
    return "none" if best is None else ("strong" if best >= 0.1 else "weak")


def analyse(q):
    env, ds, cap, n_ent = G["env"], G["ds"], G["cap"], G["n_ent"]
    kg = env.kg
    # (3) gold evidence
    scored = env.scored_paths(q, q.answer)
    best = max((c for c, _ in scored), default=None)
    # (4) rule ranker over all entities
    miss = defaultdict(lambda: 1.0)
    for rule in env.rules.rules_for(q.qrel):
        for y in kg.follow(q.anchor, rule.body, cap=cap):
            miss[y] *= 1.0 - rule.conf
    score = {e: 1.0 - m for e, m in miss.items() if m < 1.0}
    filt = ds.true_answers[(q.anchor, q.qrel)] - {q.answer}
    g = score.get(q.answer, 0.0)
    greater = ties = 0
    for e, s in score.items():
        if e == q.answer or e in filt or e == q.anchor:
            continue
        if s > g:
            greater += 1
        elif s == g:
            ties += 1
    if g == 0.0:  # gold unreached: tied with every unscored, unfiltered entity
        scored_unfilt = sum(1 for e in score if e not in filt and e != q.answer and e != q.anchor)
        ties = n_ent - 2 - len(filt) - scored_unfilt
    rank = 1 + greater + ties / 2.0
    return {"qid": q.qid, "rel": q.rel, "direction": q.direction, "anchor_degree": kg.degree(q.anchor),
            "n_paths": len(scored), "best_conf": best, "gold_evidence": evidence_label(best),
            "rule_rank": rank, "n_scored": len(score), "n_rules": len(env.rules.rules_for(q.qrel))}


def slice_table(rows, key):
    out = {}
    for val in sorted({r[key] for r in rows}):
        sub = [r for r in rows if r[key] == val]
        s = summarize([r["rule_rank"] for r in sub])
        s.update({f"top{k}": sum(r["rule_rank"] <= k for r in sub) / len(sub) for k in TOPKS})
        s["share"] = len(sub) / len(rows)
        s["evidence"] = {lab: sum(r["gold_evidence"] == lab for r in sub) / len(sub)
                         for lab in ("none", "weak", "strong")}
        out[val] = s
    return out


def main():
    p = base_parser(__doc__)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    args, cfg = parse_config(p)
    t0 = time.time()
    ds = KGDataset.load(cfg["paths"]["data_dir"])
    kg = KnowledgeGraph(ds.train)
    rules = RuleBase.load(work_path(cfg, "rules.json"))
    env = GraphEnv(ds, kg, rules, cfg["agent"])
    G.update(env=env, ds=ds, cap=cfg["rules"]["follow_cap"], n_ent=len(ds.entities))
    queries = build_queries(ds, args.split, cfg["retrieval"]["directions"])
    if args.limit:
        queries = queries[:: max(1, len(queries) // args.limit)][: args.limit]
    print(f"loaded in {time.time() - t0:.0f}s; {len(queries)} {args.split} queries")

    t1 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(analyse, queries, chunksize=64)
    print(f"analysed in {time.time() - t1:.0f}s")

    cats = relation_categories(ds.train)
    cuts = degree_buckets([r["anchor_degree"] for r in rows])
    for r in rows:
        r["rel_cat"] = cats.get(r["rel"], "N-N")
        r["deg_bucket"] = bucket(r["anchor_degree"], cuts)

    sub_ids = {s["qid"] for s in stratified_sample(queries, kg, cats, cfg["subset"]["n_test"], cfg["subset"]["seed"])}
    sub = [r for r in rows if r["qid"] in sub_ids]

    n_rules = [len(v) for v in rules.table.values()]
    confs = [x.conf for v in rules.table.values() for x in v]
    rr = [1.0 / r["rule_rank"] for r in rows]
    summary = {
        "split": args.split, "n_queries": len(rows), "n_entities": len(ds.entities),
        "triples": {s: len(ds.split(s)) for s in ("train", "valid", "test")},
        "relations": len(ds.relations),
        "relation_categories(train relations)": dict(Counter(cats.values())),
        "rules": {"relations_incl_inverse": len(rules.table), "with_rules": sum(n > 0 for n in n_rules),
                  "total_rules": sum(n_rules), "mean_conf": sum(confs) / len(confs),
                  "rules_conf_ge_0.5": sum(c >= 0.5 for c in confs)},
        "deg_cuts": cuts,
        "overall": {**summarize([r["rule_rank"] for r in rows]), "MRR_ci95": bootstrap_ci(rr),
                    **{f"top{k}": sum(r["rule_rank"] <= k for r in rows) / len(rows) for k in TOPKS},
                    "evidence": dict(Counter(r["gold_evidence"] for r in rows))},
        "subset_1000": {**summarize([r["rule_rank"] for r in sub]),
                        **{f"top{k}": sum(r["rule_rank"] <= k for r in sub) / len(sub) for k in TOPKS},
                        "evidence": dict(Counter(r["gold_evidence"] for r in sub)),
                        "rel_cat": dict(Counter(r["rel_cat"] for r in sub)),
                        "deg_bucket": dict(Counter(r["deg_bucket"] for r in sub))},
        "by": {k: slice_table(rows, k) for k in ("gold_evidence", "rel_cat", "direction", "deg_bucket")},
        "seconds": time.time() - t0,
    }
    out = work_dir(cfg, "analysis")
    save_jsonl(out / f"{args.split}_rows.jsonl", rows)
    with open(out / f"{args.split}_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("overall", "subset_1000", "rules")}, indent=1))


if __name__ == "__main__":
    main()
