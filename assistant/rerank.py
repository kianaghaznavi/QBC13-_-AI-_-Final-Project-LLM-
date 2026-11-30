"""Adapter for teammate-provided rerankers; no model or quality is assumed."""
import math


def rerank(candidates, score_fn, top_k=None):
    """Rerank candidate mappings with a supplied scorer; stable on score ties.

    score_fn receives a candidate and returns a numeric score. This
    deliberately contains no default model and makes no evaluation claim.
    """
    indexed = list(enumerate(candidates))
    if top_k is not None and top_k < 0:
        raise ValueError('top_k must be non-negative')
    def score(item):
        value = float(score_fn(item[1]))
        if not math.isfinite(value):
            raise ValueError('reranker scores must be finite')
        return value
    ranked = sorted(indexed, key=lambda item: (-score(item), item[0]))
    return [candidate for _, candidate in ranked[:top_k]]
