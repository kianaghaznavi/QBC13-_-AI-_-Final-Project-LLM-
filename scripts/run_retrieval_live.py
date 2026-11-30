"""Real API retrieval benchmark; preserves previous offline outputs.
Run from repo: python scripts/run_retrieval_live.py --batch 16
"""
import argparse
import copy
import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def ranking(scores, eligible, ids):
    # Strict product filtering BEFORE top-k, deterministic tie break by ID.
    eligible = np.asarray(eligible, dtype=int)
    if not len(eligible):
        return []
    order = np.lexsort((ids[eligible], -np.asarray(scores)[eligible]))
    return eligible[order].tolist()


def rrf(a, b, ids, k0=60):
    scores = {}
    for order in (a, b):
        for rank, idx in enumerate(order, 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k0 + rank)
    return sorted(scores, key=lambda idx: (-scores[idx], int(ids[idx])))


def measures(order, target, k=5):
    rank = order[:k].index(target) + 1 if target in order[:k] else None
    hit = int(rank is not None)
    return {'Recall@5': hit, 'MRR@5': 1 / rank if rank else 0.0, 'HitRate@5': hit}


def normalize_vectors(value, expected):
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != expected or not arr.shape[1] or not np.isfinite(arr).all():
        raise ValueError('Invalid embedding shape or non-finite values')
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Zero embedding vector')
    return arr / norms


def json_write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def self_test():
    ids = np.array([11, 12, 13, 14])
    assert ranking([1, 100, 1, 100], [2, 0], ids) == [0, 2]
    assert ranking([1, 2, 3, 4], [], ids) == []
    assert rrf([0, 2], [2, 0], ids) == [0, 2]
    assert measures([11, 12], 12)['MRR@5'] == 0.5
    assert measures([11, 12], 13)['Recall@5'] == 0
    assert np.allclose(normalize_vectors([[3, 4]], 1), [[.6, .8]])
    print('6 deterministic helper checks passed; no live API calls in self-test.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--fixture', type=Path, default=ROOT / 'fixtures/v2')
    parser.add_argument('--max-requests', type=int, default=12)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not 1 <= args.batch <= 64 or args.max_requests < 1:
        parser.error('--batch must be in 1..64 and --max-requests positive')
    import pandas as pd
    from rank_bm25 import BM25Okapi
    from assistant.data import normalize_fa
    from src.text_utils import tokenize
    from assistant.embedder import Embedder, MODEL

    if not os.getenv('QBC13_API_KEY', '').startswith('sk-'):
        raise SystemExit('API key missing from current process; use the configured PowerShell.')
    # Store each experiment separately, never overwrite previous results.
    out = ROOT / 'eval' / 'results' / ('retrieval_live_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:5])
    out.mkdir(parents=True)
    print('Results:', out, flush=True)
    fixture = args.fixture
    if not (fixture / 'reviews.parquet').exists():
        fixture = ROOT / 'fixtures'
        review_file = fixture / 'comments_mini.parquet'
        products = set(pd.read_parquet(fixture / 'products_mini.parquet').id)
        comments = pd.read_parquet(review_file)
        comments = comments[comments.product_id.isin(products)].drop_duplicates('id').copy()
    else:
        comments = pd.read_parquet(fixture / 'reviews.parquet').drop_duplicates('id').copy()
    comments['body'] = comments.body.fillna('').astype(str)
    comments['title'] = comments.title.fillna('').astype(str)
    corpus = comments[comments.body.str.len() > 10].reset_index(drop=True)
    ids = corpus.id.astype('int64').to_numpy()
    if not len(ids):
        raise SystemExit('No eligible corpus documents')
    product_ids = corpus.product_id.to_numpy()
    bm = BM25Okapi([tokenize(t) for t in corpus.body])
    def terms(t):
        return set(tokenize(normalize_fa(t)))
    candidates = comments[comments.title.str.len() > 2].sort_values('id')
    corpus_ids = set(ids.tolist())
    queries = [q for q in candidates.itertuples() if int(q.id) in corpus_ids and not (terms(q.title) & terms(q.body))][:40]
    if not queries:
        raise SystemExit('No eligible queries')
    print(f'Corpus: {len(corpus)} reviews; queries: {len(queries)}', flush=True)
    rows, bm_orders, masks = [], [], []
    for q in queries:
        eligible = np.flatnonzero(product_ids == q.product_id)
        masks.append(eligible)
        start = time.perf_counter()
        order = ranking(bm.get_scores(tokenize(q.title)), eligible, ids)
        latency = time.perf_counter() - start
        bm_orders.append(order)
        hit_ids = ids[order[:5]].tolist()
        rows.append({'query_id': int(q.id), 'product_id': int(q.product_id), 'query_title': q.title,
                     'eligible_reviews': len(eligible), 'relevant_id': int(q.id),
                     'bm25_ids': '|'.join(map(str, hit_ids)), 'bm25_latency_s': latency,
                     **{'bm25_' + k: v for k, v in measures(hit_ids, int(q.id)).items()}})
    status = {'configured_embedding_model': MODEL, 'corpus_documents': len(corpus), 'queries': len(queries),
              'status': 'BM25_complete_dense_pending', 'api_embedding_elapsed_s': {},
              'note': 'Same product-filtered corpus for all methods. One known source review per title query; source recovery proxy, not exhaustive topical recall. Small candidate pools and zero token overlap can make lexical ties common. Latency of ranking excludes embedding API; API batch elapsed time is reported separately.'}
    def save(methods):
        pd.DataFrame(rows).to_csv(out / 'per_query.csv', index=False, encoding='utf-8-sig')
        summary = []
        for method in methods:
            entry = {'method': method, 'queries': len(rows)}
            for m in ['Recall@5', 'MRR@5', 'HitRate@5']:
                entry[m] = float(np.mean([r[method + '_' + m] for r in rows]))
            lat = [r[method + '_latency_s'] for r in rows]
            entry.update(mean_local_latency_s=float(np.mean(lat)), p50_local_latency_s=float(np.median(lat)), p95_local_latency_s=float(np.percentile(lat, 95)))
            summary.append(entry)
        pd.DataFrame(summary).to_csv(out / 'aggregate.csv', index=False)
        json_write(out / 'aggregate.json', summary)
        json_write(out / 'status.json', status)
        print(json.dumps(summary, indent=2), flush=True)
    save(['bm25'])
    embedder = Embedder(batch_size=args.batch, max_requests=args.max_requests)
    try:
        # Only the real Embedder, not FakeEmbedder, is used here.
        def embed_checked(texts, label):
            print(f'Embedding {label}: {len(texts)} texts', flush=True)
            started = time.perf_counter()
            arr = normalize_vectors(embedder.embed(texts), len(texts))
            status['api_embedding_elapsed_s'][label] = time.perf_counter() - started
            status['embedder_stats'] = copy.deepcopy(embedder.stats)
            json_write(out / 'status.json', status)
            print(f'{label} shape: {arr.shape}', flush=True)
            return arr
        model_before = getattr(embedder, 'model', MODEL)
        vectors = embed_checked(corpus.body.tolist(), 'corpus')
        model_corpus = getattr(embedder, 'model', MODEL)
        query_vectors = embed_checked([q.title for q in queries], 'queries')
        model_query = getattr(embedder, 'model', MODEL)
        if vectors.shape[1] != query_vectors.shape[1] or model_before != model_corpus or model_corpus != model_query:
            raise ValueError('Model/dimension changed; cannot compare vectors safely')
        status['embedder_model_attribute'] = model_query
        status['dimensions'] = int(vectors.shape[1])
        for i, q in enumerate(queries):
            started = time.perf_counter()
            scores = vectors @ query_vectors[i]
            dense = ranking(scores, masks[i], ids)
            dense_latency = time.perf_counter() - started
            started = time.perf_counter()
            hybrid = rrf(bm_orders[i], dense, ids)
            fusion_latency = time.perf_counter() - started
            for name, order, latency in [('dense', dense, dense_latency), ('hybrid', hybrid, rows[i]['bm25_latency_s'] + dense_latency + fusion_latency)]:
                hit_ids = ids[order[:5]].tolist()
                assert all(product_ids[j] == q.product_id for j in order[:5])
                rows[i].update({name + '_ids': '|'.join(map(str, hit_ids)), name + '_latency_s': latency,
                                **{name + '_' + k: v for k, v in measures(hit_ids, int(q.id)).items()}})
        status['status'] = 'retrieval_complete'
        status['hybrid_method'] = 'RRF k0=60 over all product-filtered candidates'
        save(['bm25', 'dense', 'hybrid'])
    except Exception as exc:
        status.update(status='dense_hybrid_failed', error_type=type(exc).__name__)
        status['embedder_stats'] = copy.deepcopy(embedder.stats)
        json_write(out / 'status.json', status)
        print('Dense/Hybrid failed:', type(exc).__name__, flush=True)
        raise SystemExit(1)
    # Controlled unique probes: first pass intended cold, second pass warm.
    # Raw counters allow verification of actual API/cache behavior; no assumed pricing.
    try:
        probe = ['cache benchmark ' + uuid.uuid4().hex, 'cache benchmark ' + uuid.uuid4().hex]
        before = copy.deepcopy(embedder.stats)
        start = time.perf_counter(); cold = normalize_vectors(embedder.embed(probe), len(probe)); cold_s = time.perf_counter() - start
        after_cold = copy.deepcopy(embedder.stats)
        start = time.perf_counter(); warm = normalize_vectors(embedder.embed(probe), len(probe)); warm_s = time.perf_counter() - start
        after_warm = copy.deepcopy(embedder.stats)
        cache = {'texts': len(probe), 'cold_intended_elapsed_s': cold_s, 'warm_intended_elapsed_s': warm_s,
                 'vectors_match': bool(np.allclose(cold, warm, atol=1e-6)), 'stats_before': before,
                 'stats_after_first': after_cold, 'stats_after_second': after_warm, 'monetary_cost': None,
                 'note': 'Confirm cold/warm behavior from actual counter changes; pricing not verified. Synthetic probes test infrastructure, not retrieval quality.'}
        json_write(out / 'cache_benchmark.json', cache)
        print(json.dumps(cache, indent=2, default=str), flush=True)
    except Exception as exc:
        json_write(out / 'cache_benchmark.json', {'status': 'failed', 'error_type': type(exc).__name__})
        print('Cache benchmark failed:', type(exc).__name__, flush=True)
    try:
        import matplotlib.pyplot as plt
        table = pd.read_csv(out / 'aggregate.csv').set_index('method')
        ax = table[['Recall@5', 'MRR@5', 'HitRate@5']].plot.bar(rot=0, figsize=(8, 4))
        ax.set_ylim(0, 1.05); ax.set_title('Product-filtered source-review recovery'); ax.set_ylabel('Score')
        ax.figure.tight_layout(); ax.figure.savefig(out / 'retrieval_comparison.png', dpi=160); plt.close(ax.figure)
    except Exception as exc:
        print('Chart failed:', type(exc).__name__, flush=True)
    print('Saved results:', out, flush=True)


if __name__ == '__main__':
    main()
