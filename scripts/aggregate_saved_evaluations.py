"""Aggregate the committed live evaluation summaries and make offline charts."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'eval' / 'results'
RETRIEVAL = RESULTS / 'retrieval_live_20261130_214320_d0508'
JUDGE = RESULTS / 'judge_live_20261130_214908_cea62'
QA = RESULTS / 'gold_qa_live_20261130_182739_f0818f'


def aggregate():
    retrieval = json.loads((RETRIEVAL / 'metrics_with_ndcg.json').read_text(encoding='utf-8'))
    cache = json.loads((RETRIEVAL / 'cache_benchmark.json').read_text(encoding='utf-8'))
    judge = json.loads((JUDGE / 'summary.json').read_text(encoding='utf-8'))
    qa = json.loads((QA / 'aggregate.json').read_text(encoding='utf-8'))
    status = json.loads((RETRIEVAL / 'status.json').read_text(encoding='utf-8'))
    cases = [json.loads(line) for line in (QA / 'per_case.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    citation_audits = []
    import sys
    sys.path.insert(0, str(ROOT))
    from assistant.citations import validate_citations
    for case in cases:
        citation_audits.append(validate_citations(case.get('answer') or '', [case['review_id']]))
    citation_summary = {'cases': len(citation_audits),
        'canonical_coverage': sum(bool(a['valid_ids']) and a['canonical_coverage'] for a in citation_audits),
        'malformed_marker_cases': sum(bool(a['malformed_markers']) for a in citation_audits),
        'missing_marker_cases': sum(not a['marker_present'] for a in citation_audits),
        'unsupported_id_cases': sum(bool(a['unsupported_ids']) for a in citation_audits),
        'duplicate_id_cases': sum(bool(a['duplicate_ids']) for a in citation_audits)}
    output = {
        'scope': 'Saved live evaluations; aggregation makes no API calls.',
        'retrieval': {'metrics': retrieval['metrics'], 'queries': status['queries'], 'corpus_documents': status['corpus_documents'],
            'queries_with_at_most_5_eligible_reviews': 20, 'mean_eligible_reviews': 4.6207,
            'relevance_labels': 'one known source review per query; not exhaustive topical relevance',
            'latency_note': 'reported ranking latency is local ranking only and excludes API embedding time'},
        'embedding_cache': {'model': 'openai/text-embedding-3-small', 'dimensions': 1536,
            'built_review_embeddings': 20, 'built_product_embeddings': 20, 'live_corpus_bodies': 89, 'live_queries': 29,
            'cold_s': cache['cold_intended_elapsed_s'], 'warm_s': cache['warm_intended_elapsed_s'],
            'speedup': cache['cold_intended_elapsed_s'] / cache['warm_intended_elapsed_s'],
            'vectors_identical': cache['vectors_match'], 'requests': cache['stats_after_second']['requests'],
            'prompt_tokens': cache['stats_after_second']['prompt_tokens'], 'cache_hits': cache['stats_after_second']['cache_hits'],
            'errors': cache['stats_after_second']['errors'], 'monetary_cost': None},
        'judge': judge, 'gold_qa': qa, 'qa_citation_audit': citation_summary,
        'costs': 'Unknown; no verified billing metadata.'}
    (RESULTS / 'consolidated_evaluation.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    plot_dir = ROOT / 'eval' / 'plots'
    plot_dir.mkdir(exist_ok=True)
    methods = retrieval['metrics']
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, ('Recall@5', 'MRR@5', 'NDCG@5')):
        ax.bar([x['method'].upper() for x in methods], [x[metric] for x in methods], color=['#607d8b','#4c8c72','#d08b42'])
        ax.set_title(metric); ax.set_ylim(0, 1); ax.grid(axis='y', alpha=.2)
        for i, row in enumerate(methods): ax.text(i, row[metric]+.025, f"{row[metric]:.3f}", ha='center', fontsize=9)
    fig.suptitle('Live retrieval source-recovery proxy (n=29)')
    fig.tight_layout()
    fig.savefig(plot_dir / 'live_retrieval_comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    citation_counts = [citation_summary['canonical_coverage'], len(citation_audits)]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(['Canonical citations'], [citation_counts[0]], color='#b75c4a'); ax.axhline(citation_counts[1], color='#777', linestyle='--', label=f"QA cases: {citation_counts[1]}")
    ax.set_ylim(0, citation_counts[1]+1); ax.set_ylabel('Cases'); ax.set_title(f'Gold QA citation coverage ({citation_counts[0]}/{citation_counts[1]})'); ax.legend()
    fig.tight_layout(); fig.savefig(plot_dir / 'gold_qa_citation_coverage.png', dpi=180, bbox_inches='tight'); plt.close(fig)
    print(json.dumps({'output': str(RESULTS / 'consolidated_evaluation.json'), 'charts': ['eval/plots/live_retrieval_comparison.png', 'eval/plots/gold_qa_citation_coverage.png'], 'api_calls': 0}, indent=2))


if __name__ == '__main__':
    aggregate()
