# Reproducible evaluation commands

Environment recorded from the completed previous run: Python 3.12.1, Windows x64, `.venv\Scripts\python.exe`. Evaluation dependencies are listed in `requirements-eval.txt`. Existing environment was retained.

## Offline (default; zero API calls)

```powershell
.venv\Scripts\python.exe scripts\evaluate.py --mode offline
```

This runs the available tests, rebuilds the ignored local v2 fixture from ignored local source data, runs QA/retrieval self-checks, recalculates metrics from the preserved live retrieval run, evaluates the 10-case offline product-search suite, and rebuilds saved-result aggregates/charts. It does not initialize an API client.

It also runs `scripts/run_retrieval_cached_eval.py`, which sets a zero-request embedding budget and can only read existing cache entries. It calculates v2 BM25 metrics through @10; Dense/MMR are marked unavailable if any cached vector is missing.

Equivalent individual checks:

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts\prepare_eval_fixture_v2.py
.venv\Scripts\python.exe scripts\evaluate_product_statistics.py
.venv\Scripts\python.exe scripts\run_semantic_search_eval.py
.venv\Scripts\python.exe scripts\run_retrieval_cached_eval.py
.venv\Scripts\python.exe scripts\evaluate_saved_retrieval.py --retrieval-dir eval\results\retrieval_live_20261130_214320_d0508
.venv\Scripts\python.exe scripts\aggregate_saved_evaluations.py
```

The full unified offline acceptance run completed with **15 passed**. Search evaluation reported 10 cases, 6/6 machine-derived resolution checks, 3/3 exact-source ranking cases at Recall@5/MRR 1.0, no filter violations, no exceptions, mean local latency 0.0917 s, p95 0.1628 s, and zero API calls. It is lexical-only and not human judged.

## Live (explicit opt-in; bounded)

The execution environment did not expose `QBC13_API_KEY`. No secret was printed, requested, or copied into files, and no new API calls were made. To run later in the user's own PowerShell session after the key is already available in that process:

```powershell
.venv\Scripts\python.exe scripts\evaluate.py --mode live --max-qa-cases 3
```

The orchestrator stops before requests when the key is missing. It caps the full sequence at 8 embedding attempts for fixture artifacts + 12 embedding attempts for retrieval + 8 embedding attempts for QA retrieval + at most 10 generation/judge attempts (five QA cases maximum), for **38 attempts maximum**. The default three QA cases cap this at 34. Generation/judge requests have no retry; embedding retries count against their request budgets. Every live run writes a distinct result directory and checkpoints artifacts. Monetary cost remains unknown unless verified billing metadata is returned.

## Preserved experiment sources

- Retrieval: `results/retrieval_live_20261130_214320_d0508` (29 queries, 89 review bodies).
- Judge calibration: `results/judge_live_20261130_214908_cea62`.
- Oracle-evidence QA: `results/gold_qa_live_20261130_182739_f0818f`.

Aggregation and charts derive from these saved metrics. The oracle QA pilot is not end-to-end RAG. The new `run_rag_qa_live.py` uses actual product-scoped retrieved review evidence and is a local adapter, not full router integration.

## Publication exclusions

Do not stage `data/`, `fixtures/v2/*.parquet`, `eval/qa_gold.csv`, `eval/human_review_sheet.csv`, per-case API outputs, raw review text, `.env`/keys, embedding arrays/caches, logs, notebooks containing unsanitized outputs, or `.venv`. Safe Git staging is listed in `INTEGRATION.md` and the final sprint response.
