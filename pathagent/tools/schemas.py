"""OpenAI-format tool schemas exposed to the LLM."""


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


GET_RULES = _fn(
    "get_rules",
    "Rules(r): path patterns mined from the training graph that predict relation r, with confidence "
    "conf(p=>r)=supp(p=>r)/supp(p). Defaults to the query relation.",
    {"relation": {"type": "string", "description": "Relation name; omit for the query relation."}},
    [],
)

FIND_PATHS = _fn(
    "find_paths",
    "Paths(E0, c): relation paths (length <= 2) in the training graph from the query entity E0 to each "
    "candidate, sorted by rule confidence for the query relation. Batch several candidates per call.",
    {"candidates": {"type": "array", "items": {"type": "string"},
                    "description": "Candidate handles, e.g. [\"E1\", \"E4\"]."}},
    ["candidates"],
)

ENTITY_INFO = _fn(
    "entity_info",
    "Info(e): basic information about an entity: degree and most frequent relations "
    "(plus name/description when available).",
    {"entity": {"type": "string", "description": "Entity handle, e.g. \"E7\"."}},
    ["entity"],
)

SUBMIT_RANKING = _fn(
    "submit_ranking",
    "Submit the final answer. `ranking` lists candidate handles from most to least likely; unlisted "
    "candidates are appended in the original order. `evidence` cites, for your top candidates, one "
    "supporting path copied exactly from find_paths output.",
    {
        "ranking": {"type": "array", "items": {"type": "string"}},
        "evidence": {"type": "array", "items": {"type": "object", "properties": {
            "candidate": {"type": "string"},
            "path": {"type": "array", "items": {"type": "string"},
                     "description": "Alternating handles and relations, e.g. [\"E0\", \"/r1\", \"E9\", \"~/r2\", \"E3\"]."},
        }, "required": ["candidate", "path"]}},
    },
    ["ranking"],
)

EVIDENCE_TOOLS = {"get_rules": GET_RULES, "find_paths": FIND_PATHS, "entity_info": ENTITY_INFO}
