"""Offline v2 retrieval benchmark; real embeddings are read from cache only.

The embedder has a zero-request budget, so missing vectors fail closed and no
network call can occur. BM25 still completes when dense cache coverage is
incomplete. Query titles are excluded from the body corpus and must have zero
token overlap with the target body.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant.data import normalize_fa
from assistant.embedder import Embedder, MODEL
from src.text_utils import tokenize


def rrf(orders, k0=60):
    scores = {}
    for order in orders:
        for rank, pos in enumerate(order, 1):
            scores[pos] = scores.get(pos, 0.0) + 1 / (k0 + rank)
    return sorted(scores, key=lambda pos: (-scores[pos], pos))


def mmr(order, vectors, query, limit, lamb=0.7):
    selected, remaining = [], list(order)
    while remaining and len(selected) < limit:
        best, best_score = None, -float("inf")
        for pos in remaining:
            relevance = float(vectors[pos] @ query)
            redundancy = max((float(vectors[pos] @ vectors[s]) for s in selected), default=0.0)
            score = lamb * relevance - (1 - lamb) * redundancy
            if score > best_score:
                best, best_score = pos, score
        selected.append(best)
        remaining.remove(best)
    return selected


def measure(order, target, pool, cutoffs=(5, 10)):
    rank = order.index(target) + 1 if target in order else None
    row = {"MRR": 1 / rank if rank else 0.0, "candidate_pool": pool}
    for k in cutoffs:
        hit = int(rank is not None and rank <= k)
        row[f"Recall@{k}"] = hit
        row[f"HitRate@{k}"] = hit
        row[f"NDCG@{k}"] = 1 / np.log2(rank + 1) if hit else 0.0
    return row


def main():
    fixture = ROOT / "fixtures/v2"
    comments = pd.read_parquet(fixture / "reviews.parquet").drop_duplicates("id").copy()
    comments["title"] = comments.title.fillna("").astype(str)
    comments["body"] = comments.body.fillna("").astype(str)
    corpus = comments[comments.body.str.len() > 10].reset_index(drop=True)
    ids = corpus.id.astype(int).to_numpy()
    id_to_pos = {int(value): pos for pos, value in enumerate(ids)}
    products = corpus.product_id.astype(int).to_numpy()
    bm = BM25Okapi([tokenize(v) for v in corpus.body])
    corpus_set = set(ids.tolist())

    def terms(text):
        return set(tokenize(normalize_fa(text)))

    selected = []
    for row in comments.sort_values("id").itertuples():
        if int(row.id) in corpus_set and len(row.title.strip()) > 2 and not (terms(row.title) & terms(row.body)):
            selected.append(row)
        if len(selected) == 40:
            break
    if not selected:
        raise SystemExit("No title/body zero-overlap queries available")

    query_texts = [q.title for q in selected]
    query_products = [int(q.product_id) for q in selected]
    targets = [int(q.id) for q in selected]
    target_positions = [id_to_pos[value] for value in targets]
    bm_orders, candidate_positions, bm_latencies = [], [], []
    query_terms = []
    for q, product_id in zip(selected, query_products):
        candidates = np.flatnonzero(products == product_id)
        candidate_positions.append(candidates)
        query_terms.append(tokenize(q.title))
        start = time.perf_counter()
        order = candidates[np.argsort(-bm.get_scores(query_terms[-1])[candidates], kind="stable")].tolist()
        bm_latencies.append(time.perf_counter() - start)
        bm_orders.append(order)

    methods = {"bm25": []}
    dense_status = "not_available_cache_miss"
    cache_stats = None
    vectors = query_vectors = None
    try:
        # A supplied inert client plus max_requests=0 makes this cache-only.
        inert_client = object()
        cache_reader = Embedder(model=MODEL, batch_size=32, client=inert_client, max_requests=0)
        vectors = cache_reader.embed(corpus.body.tolist())
        query_vectors = cache_reader.embed(query_texts)
        if vectors.shape[0] != len(corpus) or query_vectors.shape[0] != len(selected) or vectors.shape[1] != query_vectors.shape[1]:
            raise ValueError("cached vector/ID/model dimensions do not match")
        if not np.isfinite(vectors).all() or not np.isfinite(query_vectors).all():
            raise ValueError("non-finite cached embeddings")
        vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        query_vectors = query_vectors / np.maximum(np.linalg.norm(query_vectors, axis=1, keepdims=True), 1e-12)
        dense_status = "complete_cache_only"
        cache_stats = cache_reader.stats
    except (RuntimeError, ValueError) as exc:
        dense_status = "unavailable_cache_only_" + type(exc).__name__
        vectors = query_vectors = None
        if "cache_reader" in locals():
            cache_stats = cache_reader.stats

    for i, target_pos in enumerate(target_positions):
        candidates = candidate_positions[i].tolist()
        bm_order = bm_orders[i]
        per_method = {"bm25": (bm_order, bm_latencies[i])}
        if vectors is not None:
            start = time.perf_counter()
            dense_scores = vectors[candidates] @ query_vectors[i]
            dense_order = [candidates[j] for j in np.argsort(-dense_scores, kind="stable")]
            dense_latency = time.perf_counter() - start
            hybrid_order = rrf([bm_order, dense_order])
            hybrid_latency = dense_latency
            start = time.perf_counter()
            mmr_order = mmr(hybrid_order, vectors, query_vectors[i], len(candidates))
            mmr_latency = time.perf_counter() - start
            per_method.update({"dense": (dense_order, dense_latency),
                               "hybrid_rrf": (hybrid_order, hybrid_latency),
                               "hybrid_rrf_mmr": (mmr_order, hybrid_latency + mmr_latency)})
        for method, (order, latency) in per_method.items():
            methods.setdefault(method, []).append({**measure(order, target_pos, len(candidates)), "latency_s": latency})

    summary = []
    for method, rows in methods.items():
        summary.append({"method": method, "queries": len(rows),
                        **{key: float(np.mean([r[key] for r in rows])) for key in
                           ("Recall@5", "Recall@10", "MRR", "NDCG@5", "NDCG@10", "HitRate@5", "HitRate@10", "candidate_pool", "latency_s")}})
    out = ROOT / "eval/results/retrieval_v2_cached"
    out.mkdir(parents=True, exist_ok=True)
    detail = []
    for i, target in enumerate(targets):
        item = {"query_id": target, "product_id": query_products[i], "target_review_id": target,
                "candidate_pool": len(candidate_positions[i]), "title_body_overlap_terms": 0}
        for method, rows in methods.items():
            item[method] = rows[i]
        detail.append(item)
    (out / "per_query.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
    report = {"scope": "v2 product-scoped source-review recovery; binary one-source labels; no API calls",
              "fixture": "fixtures/v2", "corpus_documents": len(corpus), "queries": len(selected),
              "mean_candidate_pool": float(np.mean([len(c) for c in candidate_positions])),
              "max_candidate_pool": int(max(map(len, candidate_positions))),
              "dense_status": dense_status, "embedding_model": MODEL if vectors is not None else None,
              "embedding_dimensions": int(vectors.shape[1]) if vectors is not None else None,
              "embedding_cache_stats": cache_stats, "results": summary,
              "reranking": "unavailable: no real scorer/model supplied",
              "mmr": "MMR over hybrid RRF candidate order with cached real dense vectors" if vectors is not None else "unavailable without complete dense cache",
              "monetary_cost": None,
              "limitations": ["Source-review recovery only; other relevant reviews are unlabeled.",
                              "Pool size is determined by sparse matched source comments per product.",
                              "Local rank latency excludes embedding generation and cache lookup time."]}
    (out / "aggregate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
