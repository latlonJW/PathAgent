"""End-to-end smoke test on a synthetic KG with the mock LLM (no GPU, no API).

Planted rule:  born_in(x, c) ∧ city_of(c, k) => nationality(x, k)
Run:  python -m pytest tests -q     (or: python tests/test_pipeline.py)
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathagent.agent.pathagent import PathAgent  # noqa: E402
from pathagent.baselines.rerankers import LLMReranker, PathReranker, RotatEOnly  # noqa: E402
from pathagent.eval.counterfactual import banned_edges  # noqa: E402
from pathagent.eval.faithfulness import faithfulness_report  # noqa: E402
from pathagent.eval.metrics import summarize  # noqa: E402
from pathagent.kg.dataset import KGDataset  # noqa: E402
from pathagent.kg.graph import KnowledgeGraph  # noqa: E402
from pathagent.kg.types import Query, canon  # noqa: E402
from pathagent.llm.mock import MockLLM  # noqa: E402
from pathagent.rules.miner import mine_rules  # noqa: E402
from pathagent.runner import evaluate_one  # noqa: E402
from pathagent.tools.graph_tools import GraphEnv  # noqa: E402

AGENT_CFG = dict(max_tool_calls=6, max_turns=10, max_paths_per_candidate=5, max_candidates_per_call=10,
                 info_top_relations=8, desc_chars=300, static_paths_per_candidate=3, keep_messages=True)
RULE_CFG = dict(max_len=2, pairs_per_relation=500, min_support=3, top_rules_per_relation=10,
                conf_sample_sources=200, follow_cap=5000, min_conf=0.01, seed=0)


def toy_world(seed=0):
    rng = random.Random(seed)
    countries = [f"country{i}" for i in range(8)]
    cities = {f"city{i}": countries[i % 8] for i in range(32)}
    triples, test = [], []
    for c, k in cities.items():
        triples.append((c, "/city_of", k))
    for i in range(400):
        p, c = f"person{i}", rng.choice(list(cities))
        triples.append((p, "/born_in", c))
        triples.append((p, "/likes", rng.choice(countries)))  # noise relation
        fact = (p, "/nationality", cities[c])
        (test if i % 10 == 0 else triples).append(fact)
    names = {e: e.capitalize() for t in triples + test for e in (t[0], t[2])}
    return KGDataset(train=triples, valid=[], test=test, names=names), countries


def candidates_for(q: Query, countries, k=8):
    """Fake retriever: gold at a random position in a shuffled list of countries."""
    rng = random.Random(q.qid)
    cands = countries[:]
    rng.shuffle(cands)
    gold_pos = cands.index(q.answer)
    return cands[:k], float(gold_pos + 1)


def setup():
    ds, countries = toy_world()
    kg = KnowledgeGraph(ds.train)
    rules = mine_rules(kg, RULE_CFG, relations=["/nationality"])
    env = GraphEnv(ds, kg, rules, AGENT_CFG)
    recs = []
    for i, (h, r, t) in enumerate(ds.test):
        q = Query(f"test-{i}-tail", h, r, t, "tail")
        cands, rank = candidates_for(q, countries)
        recs.append({**q.to_dict(), "candidates": cands, "rotate_rank": rank, "rel_cat": "N-1", "deg_bucket": "low"})
    return ds, kg, rules, env, recs


def test_graph_and_rules():
    ds, kg, rules, env, _ = setup()
    top = rules.rules_for("/nationality")[0]
    assert top.body == ("/born_in", "/city_of") and top.conf > 0.85, top  # ~10% of facts held out as test
    assert kg.has_edge("country0", "~/city_of", "city0")
    p = kg.paths("person1", "country1", 2)
    assert all(len(x) <= 2 for x in p)


def test_methods_end_to_end():
    ds, kg, rules, env, recs = setup()
    llm = MockLLM()
    methods = {"rotate": RotatEOnly(), "path": PathReranker(env), "llm_notools": LLMReranker(llm, env, AGENT_CFG),
               "pathagent": PathAgent(llm, env, AGENT_CFG)}
    results = {n: [evaluate_one(m, r) for r in recs] for n, m in methods.items()}
    mrr = {n: summarize([r["rank"] for r in rows])["MRR"] for n, rows in results.items()}
    print(mrr)
    assert mrr["path"] > 0.99 and mrr["pathagent"] > 0.99 and mrr["rotate"] < 0.6

    faith = faithfulness_report(kg, results["pathagent"])
    print(faith)
    assert faith["valid_rate"] == 1.0 and faith["grounded_rate"] == 1.0

    # anonymization: handles only, no names in any message
    anon = evaluate_one(methods["pathagent"], recs[0], anonymize=True)
    assert all("Country" not in str(m.get("content")) for m in anon["messages"])

    # counterfactual: deleting the cited path removes the evidence -> agent falls back / flips
    orig = results["pathagent"][0]
    banned = banned_edges(kg, orig, orig["anchor"], "all")
    assert banned and all(isinstance(b, tuple) for b in banned)
    again = methods["pathagent"].run(Query(**{k: recs[0][k] for k in ("qid", "head", "rel", "tail", "direction")}),
                                     recs[0]["candidates"], banned=frozenset(banned))
    assert not any(canon(tuple(e)) in banned for e in again["seen_edges"])
    assert again["ranking"][0] != orig["ranking"][0] or again["fallback"]


if __name__ == "__main__":
    test_graph_and_rules()
    test_methods_end_to_end()
    print("OK")
