"""Leakage-audited offline retrieval benchmark (review title query, body-only corpus)."""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant.data import load_data, normalize_fa
from src.text_utils import tokenize

_, comments, _, _ = load_data(write=False)
products = set(pd.read_parquet(ROOT / 'fixtures/products_mini.parquet').id)
comments = comments[comments.product_id.isin(products)].drop_duplicates('id').copy()
# Index only review bodies; query text (review titles) is never indexed.
corpus = comments[comments.body.str.len() > 10].reset_index(drop=True)
bm = BM25Okapi([tokenize(text) for text in corpus.body])

def terms(text):
    return set(tokenize(normalize_fa(text)))

# Keep title/body pairs with no shared lexical terms, so the known source review
# cannot be recovered by exact query-token leakage. This is a narrow proxy task.
candidates = comments[comments.title.str.len() > 2].sort_values('id')
queries = []
for row in candidates.itertuples():
    if len(terms(row.title) & terms(row.body)) == 0 and int(row.id) in set(corpus.id):
        queries.append(row)
    if len(queries) == 40:
        break

rows = []
for q in queries:
    start = time.perf_counter()
    scores = bm.get_scores(tokenize(q.title))
    scores[~corpus.product_id.eq(q.product_id).to_numpy()] = -1e12
    top = np.argsort(-scores)[:5]
    latency = time.perf_counter() - start
    ids = corpus.iloc[top].id.astype(int).tolist()
    rank = ids.index(int(q.id)) + 1 if int(q.id) in ids else None
    rows.append({
        'query_id': int(q.id), 'product_id': int(q.product_id), 'query_title': q.title,
        'relevant_ids': str(int(q.id)), 'query_body_exact_token_overlap': 0,
        'bm25_ids': '|'.join(map(str, ids)), 'bm25_recall_at_5': int(rank is not None),
        'bm25_mrr': 1 / rank if rank else 0, 'bm25_hit_at_5': int(rank is not None),
        'bm25_latency_s': latency, 'dense_ids': '', 'dense_recall_at_5': None,
        'dense_mrr': None, 'dense_hit_at_5': None, 'dense_latency_s': None,
        'hybrid_ids': '', 'hybrid_recall_at_5': None, 'hybrid_mrr': None,
        'hybrid_hit_at_5': None, 'hybrid_latency_s': None,
        'dense_status': 'blocked_no_api_key', 'hybrid_status': 'blocked_no_api_key',
    })

out = ROOT / 'eval/results'
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / 'retrieval_per_query.csv', index=False, encoding='utf-8-sig')
metric = lambda key: float(np.mean([row[key] for row in rows])) if rows else None
metrics = {
    'BM25': {'queries': len(rows), 'Recall@5': metric('bm25_recall_at_5'),
             'MRR': metric('bm25_mrr'), 'HitRate@5': metric('bm25_hit_at_5'),
             'mean_query_latency_s': metric('bm25_latency_s')},
    'Dense': None, 'Hybrid': None,
    'Dense_Hybrid_blocker': 'QBC13_API_KEY unavailable; no real embeddings generated.',
    'evaluation_note': ('Lexical query leakage controlled: queries use titles, the index contains bodies only, '
                        'and selected title/body pairs have zero shared tokenizer terms. One self-labelled review '
                        'per query; this remains a narrow proxy benchmark, not exhaustive topical relevance.'),
    'selection': {'candidate_queries': int(len(candidates)), 'zero_overlap_queries_evaluated': len(rows),
                  'index_documents': len(corpus), 'same_product_filter': True},
}
(out / 'retrieval_aggregate.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
pd.DataFrame([{'method': name, **values} for name, values in metrics.items() if isinstance(values, dict)]).to_csv(out / 'retrieval_aggregate.csv', index=False)
try:
    import matplotlib.pyplot as plt
    if rows:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(['BM25'], [metrics['BM25']['Recall@5']]); ax.set_ylim(0, 1)
        ax.set_ylabel('Recall@5 (title query / body corpus)'); fig.tight_layout()
        fig.savefig(ROOT / 'eval/plots/retrieval_recall.png', dpi=140); plt.close(fig)
except Exception:
    pass
print(json.dumps(metrics, ensure_ascii=False))
