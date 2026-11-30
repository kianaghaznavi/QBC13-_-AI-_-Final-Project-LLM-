"""Offline retrieval evaluation from saved live rankings; no API calls."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

METHODS = ('bm25', 'dense', 'hybrid')


def metrics(ranked, relevant, k=5):
    if not relevant or len(ranked) != len(set(ranked)):
        raise ValueError('Missing relevance labels or duplicate ranking IDs')
    hits = [int(i in relevant) for i in ranked[:k]]
    dcg = sum(h / math.log2(r + 2) for r, h in enumerate(hits))
    idcg = sum(1 / math.log2(r + 2) for r in range(min(k, len(relevant))))
    return {f'Recall@{k}': sum(hits) / len(relevant),
            f'MRR@{k}': next((1 / (r + 1) for r, h in enumerate(hits) if h), 0.0),
            f'HitRate@{k}': int(any(hits)), f'NDCG@{k}': dcg / idcg}


def ids(value):
    return [int(i.strip()) for i in value.split('|') if i.strip()]


def evaluate(folder):
    folder = Path(folder)
    status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
    if status.get('status') != 'retrieval_complete':
        raise ValueError('Select a completed live retrieval run')
    with (folder / 'per_query.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) != status['queries']:
        raise ValueError('Query count mismatch')
    if len({r['query_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate query ID')
    results = []
    for row in rows:
        relevant = {int(row['relevant_id'])}
        n = int(row['eligible_reviews'])
        record = {'query_id': row['query_id'], 'eligible_reviews': n}
        for method in METHODS:
            ranked = ids(row[method + '_ids'])
            if len(ranked) != min(5, n):
                raise ValueError(f'Incomplete ranking: {method}, query {row["query_id"]}')
            got = metrics(ranked, relevant)
            for k, v in got.items():
                if k != 'NDCG@5' and not math.isclose(v, float(row[method + '_' + k]), abs_tol=1e-8):
                    raise ValueError(f'Saved metric mismatch: {method}, {k}')
                record[method + '_' + k] = v
        results.append(record)
    summary = []
    for method in METHODS:
        entry = {'method': method, 'queries': len(results)}
        for k in ('Recall@5', 'MRR@5', 'HitRate@5', 'NDCG@5'):
            entry[k] = mean(r[method + '_' + k] for r in results)
        summary.append(entry)
    diagnostic = {'queries': len(rows), 'corpus_documents': status['corpus_documents'],
                  'queries_with_at_most_5_eligible_reviews': sum(r['eligible_reviews'] <= 5 for r in results),
                  'mean_eligible_reviews': mean(r['eligible_reviews'] for r in results),
                  'label_scope': 'one known source review per title query; binary relevance; other relevant reviews may be unlabeled',
                  'hybrid_method': status.get('hybrid_method'), 'api_calls': 0}
    with (folder / 'metrics_with_ndcg.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    with (folder / 'per_query_with_ndcg.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    output = {'metrics': summary, 'diagnostics': diagnostic}
    (folder / 'metrics_with_ndcg.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(output, indent=2))
    return output


def self_test():
    assert metrics([10], {10})['NDCG@5'] == 1
    assert math.isclose(metrics([10, 11], {11})['NDCG@5'], 1 / math.log2(3))
    assert metrics([10], {11})['NDCG@5'] == 0
    assert metrics([10, 11], {10, 11})['NDCG@5'] == 1
    try:
        metrics([10, 10], {10})
    except ValueError:
        pass
    else:
        raise AssertionError('Duplicate IDs accepted')
    print('5 deterministic metric tests passed; no API calls.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--retrieval-dir', type=Path)
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.retrieval_dir:
        evaluate(args.retrieval_dir)
    else:
        ap.error('provide --retrieval-dir or --self-test')
