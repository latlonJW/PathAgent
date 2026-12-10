"""Glue: build the environment / methods from config and run them over a query set."""
from __future__ import annotations

import json
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from .agent.pathagent import PathAgent
from .baselines.rerankers import LLMReranker, PathReranker, RotatEOnly
from .config import work_path
from .eval.metrics import rerank_rank
from .kg.dataset import KGDataset
from .kg.graph import KnowledgeGraph
from .llm.base import build_llm
from .retrieval.candidates import load_jsonl, record_to_query
from .rules.miner import RuleBase
from .tools.graph_tools import GraphEnv

METHODS = ("rotate", "path", "llm_notools", "llm_static", "pathagent")


def build_env(cfg: dict) -> GraphEnv:
    ds = KGDataset.load(cfg["paths"]["data_dir"])
    kg = KnowledgeGraph(ds.train)          # tools only ever see the training graph
    rules = RuleBase.load(work_path(cfg, "rules.json"))
    return GraphEnv(ds, kg, rules, cfg["agent"])


def build_method(name: str, cfg: dict, env: GraphEnv):
    if name == "rotate":
        return RotatEOnly()
    if name == "path":
        return PathReranker(env)
    llm = build_llm(cfg["llm"])
    if name == "llm_notools":
        return LLMReranker(llm, env, cfg["agent"], with_paths=False)
    if name == "llm_static":
        return LLMReranker(llm, env, cfg["agent"], with_paths=True)
    if name == "pathagent":
        return PathAgent(llm, env, cfg["agent"])
    raise ValueError(f"unknown method {name}; choose from {METHODS}")


def load_query_records(cfg: dict, split: str, limit: int | None = None) -> list[dict]:
    """Candidate records of the stratified subset, annotated with their strata."""
    keep = {r["qid"]: r for r in load_jsonl(work_path(cfg, "subsets", f"{split}.jsonl"))}
    recs = [{**r, **keep[r["qid"]]} for r in load_jsonl(work_path(cfg, "candidates", f"{split}.jsonl"))
            if r["qid"] in keep]
    return recs[:limit] if limit else recs


def evaluate_one(method, rec: dict, **kwargs) -> dict:
    q = record_to_query(rec)
    out = method.run(q, rec["candidates"], **kwargs)
    return {
        **{k: rec[k] for k in ("qid", "head", "rel", "tail", "direction", "rotate_rank")},
        **{k: rec[k] for k in ("rel_cat", "deg_bucket", "anchor_degree") if k in rec},
        "anchor": q.anchor, "gold": q.answer, "candidates": rec["candidates"],
        "gold_in_topk": q.answer in rec["candidates"],
        "anonymized": bool(kwargs.get("anonymize", False)),
        "rank": rerank_rank(q.answer, rec["candidates"], out["ranking"], rec["rotate_rank"]),
        **out,
    }


def run_all(fn, records: list[dict], out_path: Path, workers: int = 1) -> list[dict]:
    """Apply fn(rec) -> row over records; append to JSONL; resume from existing rows."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["qid"]: r for r in load_jsonl(out_path)} if out_path.exists() else {}
    todo = [r for r in records if r["qid"] not in done]
    with open(out_path, "a") as f, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(fn, r): r["qid"] for r in todo}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=out_path.stem):
            try:
                row = fut.result()
            except Exception:
                print(f"[error] {futures[fut]}\n{traceback.format_exc()}")
                continue
            done[row["qid"]] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    return [done[r["qid"]] for r in records if r["qid"] in done]
