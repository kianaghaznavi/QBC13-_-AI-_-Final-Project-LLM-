# Safe Git staging manifest

Do not use `git add -A` for this checkout. Stage only reviewed code, documentation, sanitized aggregate metrics, and generated charts. No files have been staged by this sprint.

## Allowlist

- Root: `.gitignore`, `README.md`, `pytest.ini`, `requirements-eval.txt`.
- Code: `assistant/*.py`, `scripts/*.py`, `tests/*.py`.
- Prompts: `prompts/grounding_v1.txt`, `prompts/relevance_v1.txt`.
- Evaluation documentation: `eval/ARAZ_REPORT.md`, `eval/DEFENSE_FA.md`, `eval/DEFENSE_SPRINT_ADDENDUM.md`, `eval/EXECUTION.md`, `eval/INTEGRATION.md`, `eval/SLIDES_CONTENT.md`, `eval/TASK_TRACKER.md`, `eval/STAGING_MANIFEST.md`.
- Safe fixture metadata only: `fixtures/route_examples.json`, `fixtures/v2/manifest.json`.
- Safe model metadata only: `embeddings/artifacts/metadata.json`, `embeddings/artifacts/v2_openai_text_embedding_3_small/metadata.json`. Do not stage the adjacent `.npy`, ID lists, checkpoint, or progress files.
- Safe aggregate results only: `eval/results/consolidated_evaluation.json`, `eval/results/product_statistics_summary.json`, `eval/results/semantic_search_summary.json`, `eval/results/gold_qa_live_20261130_182739_f0818f/aggregate.json`, `eval/results/judge_live_20261130_214908_cea62/summary.json`, `eval/results/retrieval_live_20261130_214320_d0508/aggregate.json`, `eval/results/retrieval_live_20261130_214320_d0508/cache_benchmark.json`, `eval/results/retrieval_live_20261130_214320_d0508/metrics_with_ndcg.csv`, `eval/results/retrieval_live_20261130_214320_d0508/metrics_with_ndcg.json`, `eval/results/retrieval_live_20261130_214320_d0508/status.json`, `eval/results/retrieval_v2_cached/aggregate.json`, `eval/results/retrieval_live_20261130_231018_299cf/aggregate.json`, `eval/results/retrieval_live_20261130_231018_299cf/metrics_with_ndcg.json`, `eval/results/retrieval_live_20261130_231018_299cf/status.json`, `eval/results/retrieval_live_20261130_231018_299cf/cache_benchmark.json`, `eval/results/rag_qa_live_20261130_194028_daa0a9/aggregate.json`, `eval/results/semantic_products_cached_aggregate.json`, `eval/results/retrieval_mmr_cached_aggregate.json`.
- Charts checked against those saved metrics: `eval/plots/live_retrieval_comparison.png`, `eval/plots/gold_qa_citation_coverage.png`, `eval/plots/search_checks_v2.png`, `eval/plots/resolution_accuracy_v2.png`, `eval/plots/retrieval_v2_bm25.png`.
- `eval/retrieval_eval.ipynb` has zero saved code-cell outputs and may be staged if the notebook itself is needed.

## Exclude

- `data/**`; `fixtures/v2/*.parquet`; all review text, raw query rows, per-case API outputs, human-review sheets and gold CSVs (`eval/qa_gold.csv`, `eval/human_review_sheet.csv`); all result CSV/JSONL files except the exact aggregate allowlist above; raw RAG `per_case.jsonl`, retrieval per-query CSVs, embedding arrays, checkpoints, caches, and per-query IDs; `.env*`, credentials, keys, logs, and `.venv`.
- Do not stage `notebooks/cleaning.ipynb`, `notebooks/eda_v2.ipynb`, or `notebooks/retrieval_v0_bm25_faiss.ipynb` until their pre-existing saved outputs are sanitized. The publication audit found 25, 35, and 4 review-text-like outputs respectively. Their content was not rewritten in this sprint.
- Do not stage old `resolution_accuracy.png`, `search_checks.png`, or `retrieval_recall.png`; versioned v2 charts are the current ones.

## Pre-stage checks

Run `scripts/audit_publication.py`, `git diff --check`, and `git check-ignore -v eval/qa_gold.csv eval/human_review_sheet.csv fixtures/v2/reviews.parquet embeddings/artifacts/v2_openai_text_embedding_3_small/reviews_embeddings.npy`. The audit reported no potential secret patterns in scanned files; notebook output warnings are listed above. The ignored private inputs remain available locally.


## Final targeted additions

The new allowlisted result files contain aggregate metrics only. `semantic_products_cached_aggregate.json` reports a 20-product fixture-only self-retrieval integrity check and explicitly marks full-catalog semantic ranking unmeasured. `retrieval_mmr_cached_aggregate.json` reports aggregate metrics over the existing 30-query/86-body Retrieval V2 cache. The RAG aggregate includes sanitized counts and means; its raw `per_case.jsonl` remains excluded. The v2 embedding `metadata.json` contains model, counts, dimensions, finite flags, and source hashes; do not stage neighboring arrays, IDs, checkpoints, or progress log.
