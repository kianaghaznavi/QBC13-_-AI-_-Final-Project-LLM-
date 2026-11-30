"""Product resolution and metadata-filtered lexical/dense RRF discovery."""
from __future__ import annotations

import numpy as np
import pandas as pd

from assistant.data import normalize_fa
from assistant.schemas import ModuleResult

_cards = None
_embedder = None
RESOLUTION_THRESHOLD = 0.38
RRF_K = 60


def configure_search(cards, embedder=None):
    global _cards, _embedder
    _cards = cards.reset_index(drop=True).copy()
    _embedder = embedder


def _lexical_score(query: str, title: str) -> float:
    q = set(normalize_fa(query).lower().split())
    t = set(normalize_fa(title).lower().split())
    if not q or not t:
        return 0.0
    overlap = len(q & t) / len(q | t)
    if normalize_fa(query).lower() in normalize_fa(title).lower():
        overlap = min(1.0, overlap + 0.15)
    return overlap


def _dense_scores(query: str, titles: list[str]) -> np.ndarray | None:
    if _embedder is None or not normalize_fa(query).strip() or not titles:
        return None
    vectors = np.asarray(_embedder.embed([query, *titles]), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(titles) + 1 or not np.isfinite(vectors).all():
        raise ValueError("embedder returned invalid product vectors")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        return np.zeros(len(titles), dtype=np.float32)
    normalized = vectors / norms[:, None]
    return normalized[1:] @ normalized[0]


def _rrf(lexical: np.ndarray, dense: np.ndarray | None) -> np.ndarray:
    """Reciprocal rank fusion; ties retain source order."""
    n = len(lexical)
    lex_order = np.argsort(-lexical, kind="stable")
    lex_rank = np.empty(n, dtype=np.int64)
    lex_rank[lex_order] = np.arange(1, n + 1)
    score = 1 / (RRF_K + lex_rank)
    if dense is not None:
        dense_order = np.argsort(-dense, kind="stable")
        dense_rank = np.empty(n, dtype=np.int64)
        dense_rank[dense_order] = np.arange(1, n + 1)
        score += 1 / (RRF_K + dense_rank)
    return score


def resolve_products(mentions):
    if _cards is None:
        return [None for _ in mentions]
    titles = _cards.title_fa.fillna("").map(normalize_fa).tolist()
    resolved = []
    for mention in mentions:
        query = normalize_fa(mention)
        if not query:
            resolved.append(None)
            continue
        lexical = np.asarray([_lexical_score(query, title) for title in titles], dtype=float)
        dense = _dense_scores(query, titles)
        if dense is None:
            scores = lexical
            best = int(np.argmax(scores)) if len(scores) else None
            confidence = float(scores[best]) if best is not None else 0.0
        else:
            fused = _rrf(lexical, dense)
            best = int(np.argmax(fused)) if len(fused) else None
            # Threshold uses the interpretable lexical/dense confidence, while
            # RRF selects the candidate. Generic/ambiguous mentions abstain.
            confidence = (0.7 * float(lexical[best]) + 0.3 * max(0.0, float(dense[best]))) if best is not None else 0.0
        resolved.append(int(_cards.iloc[best].product_id) if best is not None and confidence >= RESOLUTION_THRESHOLD else None)
    return resolved


def _get_filter(filters, *keys):
    for key in keys:
        if key in filters:
            return filters[key]
    return None


def search_products(route, k=5):
    if _cards is None:
        return ModuleResult("search", warnings=["Product cards not configured"])
    if type(k) is not int or k < 0:
        raise ValueError("k must be a non-negative integer")
    filters = getattr(route, "data_filters", {}) or {}
    query = normalize_fa(getattr(route, "semantic_query", "") or "")
    df = _cards.copy()
    minimum = _get_filter(filters, "min_price", "price_min")
    maximum = _get_filter(filters, "max_price", "price_max")
    brand = _get_filter(filters, "brand")
    category = _get_filter(filters, "category", "category1")
    if minimum is not None:
        df = df[pd.to_numeric(df.price, errors="coerce") >= float(minimum)]
    if maximum is not None:
        df = df[pd.to_numeric(df.price, errors="coerce") <= float(maximum)]
    if brand:
        df = df[df.brand.fillna("").map(normalize_fa).str.contains(normalize_fa(brand), case=False, regex=False)]
    if category:
        df = df[df.category.fillna("").map(normalize_fa).str.contains(normalize_fa(category), case=False, regex=False)]
    if df.empty or k == 0:
        return ModuleResult("search", answer="No products match the supplied filters.", warnings=["no_results"])

    df = df.reset_index(drop=True)
    titles = df.title_fa.fillna("").map(normalize_fa).tolist()
    lexical = np.asarray([_lexical_score(query, title) for title in titles], dtype=float)
    dense = _dense_scores(query, titles)
    rrf = _rrf(lexical, dense)

    # Ratings use only finite source values; recommendation ratio uses its
    # explicit decisive-label denominator already calculated by data prep.
    rates = pd.to_numeric(df.rate, errors="coerce")
    global_rates = pd.to_numeric(_cards.rate, errors="coerce")
    prior = float(global_rates.dropna().mean()) if global_rates.notna().any() else 50.0
    counts = pd.to_numeric(df.rate_cnt, errors="coerce").fillna(0).clip(lower=0)
    values = rates.fillna(prior)
    df["_bayes"] = (counts * values + 20 * prior) / (counts + 20)
    df["_rrf"] = rrf
    df["_dense"] = dense if dense is not None else np.zeros(len(df))
    if query and (dense is not None or np.any(lexical > 0)):
        df["_score"] = df._rrf + 1e-3 * (df._bayes / 100) + 1e-4 * df.rec_ratio.fillna(0.5)
    else:
        # Without a usable query, present the Bayesian product score as the
        # primary ranking; RRF only gives deterministic tie ordering.
        df["_score"] = df._bayes / 100 + 1e-3 * df._rrf + 1e-4 * df.rec_ratio.fillna(0.5)
    df = df.sort_values("_score", ascending=False, kind="stable").head(k)

    rows = []
    for _, row in df.iterrows():
        rows.append({
            "product_id": int(row.product_id), "title_fa": row.title_fa,
            "brand": row.brand, "category": row.category,
            "price": None if pd.isna(row.get("price")) else float(row.get("price")),
            "rate": None if pd.isna(row.get("rate")) else float(row.get("rate")),
            "rate_cnt": int(row.get("rate_cnt", 0)) if pd.notna(row.get("rate_cnt", 0)) else 0,
            "score": float(row["_score"]), "rrf_score": float(row["_rrf"]),
            "bayesian_rate": float(row["_bayes"]),
        })
    return ModuleResult("search", answer="Products ranked by filtered lexical and dense RRF with Bayesian rating tie-breaks.",
                        products=[r["product_id"] for r in rows], table=rows,
                        meta={"lexical_dense_rrf": dense is not None, "rrf_k": RRF_K,
                              "filters": dict(filters), "candidate_count": int(len(titles))})
