"""Prompt templates. Keep every prompt variant here so ablations only touch this file."""

NOTATION = """Notation:
- Entities are referred to by handles. E0 is the query entity. E1..E{k} are the candidates, listed in the order
  of an embedding model (E1 = its top guess). New entities seen in tool outputs get new handles.
- Relations are Freebase relation names. A leading "~" means the edge is traversed backwards:
  "A ~/r B" means "B /r A".
- A path is written as alternating handles and relations, e.g. ["E0", "/r1", "E9", "~/r2", "E3"]."""

AGENT_SYSTEM = """You are PathAgent, a knowledge-graph reasoning agent. Your job is to rerank candidate answers
for a link-prediction query, using evidence retrieved from the knowledge graph with tools.

{notation}

Tools (at most {budget} evidence-tool calls; submit_ranking does not count):
- get_rules(relation): which path patterns predict the query relation, and how reliably (conf).
- find_paths(candidates): paths from E0 to each candidate, scored by rule confidence. Batch candidates.
- entity_info(entity): degree, frequent relations{info_extra}.
- submit_ranking(ranking, evidence): your final answer.

Guidelines:
1. Start with get_rules, then find_paths for the candidates worth checking.
2. Prefer candidates supported by high-confidence paths; several independent paths are stronger evidence.
3. The embedding-model order is a strong prior. Move a candidate above a higher-ranked one ONLY if its
   best path has rule_conf >= 0.1 and clearly higher than the candidates it overtakes.
   Paths with rule_conf 0 are NOT evidence. If no evidence separates candidates, keep the embedding-model order.
4. For each of your top-3 candidates, cite one path copied EXACTLY from a find_paths result.
   Never invent paths.
5. Finish by calling submit_ranking."""

AGENT_USER = """Query: {query}
Find the missing entity "?".

Candidates (embedding-model order):
{candidates}"""

NOTOOLS_SYSTEM = """You rerank candidate answers for a knowledge-graph link-prediction query.

{notation}

Return ONLY a JSON object: {{"ranking": ["E3", "E1", ...]}} listing candidate handles from most to least likely."""

STATIC_USER_SUFFIX = """

Graph evidence (paths from E0 to each candidate in the training graph, scored by rule confidence):
{evidence}"""

NUDGE = "Continue: call a tool, or call submit_ranking with your final answer."


def agent_system(k: int, budget: int, anonymize: bool) -> str:
    extra = "" if anonymize else ", name and description"
    return AGENT_SYSTEM.format(notation=NOTATION.format(k=k), budget=budget, info_extra=extra)


def notools_system(k: int) -> str:
    return NOTOOLS_SYSTEM.format(notation=NOTATION.format(k=k))
