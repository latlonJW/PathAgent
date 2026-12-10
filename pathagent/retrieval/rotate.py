"""RotatE training (PyKEEN) and filtered top-K candidate retrieval.

torch / pykeen are imported lazily so the rest of the package runs without them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..kg.dataset import KGDataset
from ..kg.types import Query


def _factories(ds: KGDataset):
    from pykeen.triples import TriplesFactory

    e2id = {e: i for i, e in enumerate(ds.entities)}
    r2id = {r: i for i, r in enumerate(ds.relations)}
    make = lambda trips: TriplesFactory.from_labeled_triples(  # noqa: E731
        np.array(trips, dtype=str), entity_to_id=e2id, relation_to_id=r2id)
    return make(ds.train), make(ds.valid), make(ds.test), e2id, r2id


def train_rotate(ds: KGDataset, cfg: dict, out_dir: str | Path) -> dict:
    from pykeen.pipeline import pipeline

    out_dir = Path(out_dir)
    tf_train, tf_valid, tf_test, e2id, r2id = _factories(ds)
    result = pipeline(
        training=tf_train, validation=tf_valid, testing=tf_test,
        model="RotatE", model_kwargs=dict(embedding_dim=cfg["embedding_dim"]),
        loss="NSSALoss", loss_kwargs=dict(margin=cfg["margin"], adversarial_temperature=cfg["adv_temperature"]),
        training_loop="sLCWA",
        negative_sampler="basic", negative_sampler_kwargs=dict(num_negs_per_pos=cfg["num_negs"]),
        optimizer="Adam", optimizer_kwargs=dict(lr=cfg["lr"]),
        training_kwargs=dict(num_epochs=cfg["num_epochs"], batch_size=cfg["batch_size"]),
        stopper="early",
        stopper_kwargs=dict(frequency=cfg["eval_every"], patience=cfg["patience"],
                            metric="inverse_harmonic_mean_rank"),
        evaluator_kwargs=dict(filtered=True),
        random_seed=cfg["seed"],
    )
    result.save_to_directory(out_dir)
    with open(out_dir / "id_maps.json", "w") as f:
        json.dump({"entity_to_id": e2id, "relation_to_id": r2id}, f)
    metrics = {k: result.get_metric(k) for k in ("mrr", "hits@1", "hits@3", "hits@10")}
    with open(out_dir / "test_metrics_summary.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def retrieve_candidates(ds: KGDataset, queries: list[Query], model_dir: str | Path,
                        top_k: int, batch_size: int = 256, device: str | None = None) -> list[dict]:
    """Filtered top-K: other known answers (all splits) are removed, the gold answer is kept."""
    import torch

    model_dir = Path(model_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.load(model_dir / "trained_model.pkl", map_location=device, weights_only=False).eval()
    with open(model_dir / "id_maps.json") as f:
        maps = json.load(f)
    e2id, r2id = maps["entity_to_id"], maps["relation_to_id"]
    id2e = {i: e for e, i in e2id.items()}

    records = []
    for start in range(0, len(queries), batch_size):
        batch = queries[start:start + batch_size]
        tails = [q for q in batch if q.direction == "tail"]
        heads = [q for q in batch if q.direction == "head"]
        with torch.no_grad():
            scored = []
            if tails:
                hr = torch.tensor([[e2id[q.head], r2id[q.rel]] for q in tails], device=device)
                scored += zip(tails, model.score_t(hr_batch=hr).cpu())
            if heads:
                rt = torch.tensor([[r2id[q.rel], e2id[q.tail]] for q in heads], device=device)
                scored += zip(heads, model.score_h(rt_batch=rt).cpu())
        for q, scores in scored:
            scores = scores.clone().float()
            gold = e2id[q.answer]
            others = [e2id[e] for e in ds.true_answers[(q.anchor, q.qrel)] if e != q.answer]
            if others:
                scores[others] = float("-inf")
            g = scores[gold]
            rank = 1 + (scores > g).sum().item() + 0.5 * ((scores == g).sum().item() - 1)
            top = torch.topk(scores, top_k)
            records.append({
                **q.to_dict(),
                "candidates": [id2e[i] for i in top.indices.tolist()],
                "cand_scores": [round(s, 4) for s in top.values.tolist()],
                "rotate_rank": rank,
            })
    order = {q.qid: i for i, q in enumerate(queries)}
    return sorted(records, key=lambda r: order[r["qid"]])
