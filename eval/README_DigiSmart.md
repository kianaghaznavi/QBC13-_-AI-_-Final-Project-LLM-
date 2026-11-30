# DigiSmart Assistant

Smart e-commerce assistant for product discovery, review-grounded QA, comparison, and statistical reporting.

## Consolidated evaluation

Saved real API runs are recorded under `eval/results/`. Aggregate them and regenerate charts without network access:

```powershell
.venv\Scripts\python.exe scripts\aggregate_saved_evaluations.py
```

The latest retrieval run used 29 title queries over 89 review bodies, with one known relevant source review per query. At five results, BM25 scored Recall@5 0.8966, MRR@5 0.3885, NDCG@5 0.5146; dense scored 0.9310, 0.4437, 0.5648; hybrid reciprocal-rank fusion (k0=60) scored 1.0000, 0.4580, 0.5904. These are source-recovery proxy measurements, not exhaustive topical relevance. Twenty queries had at most five eligible reviews and the mean pool was 4.6207, so Recall@5 is frequently capped by the available pool and has limited discriminative value.

The real embedding model was `openai/text-embedding-3-small` (1536 dimensions). Twenty product and twenty review embeddings were built; the live run embedded 89 review bodies and 29 queries. The two-text cache probe took 2.242437 s cold and 0.0185974 s warm (about 120.6x), with identical vectors. The retrieval/cache run recorded 9 requests, 2651 prompt tokens, 11 cache hits, and zero errors. These cache timings are not end-to-end assistant latency. Monetary cost is unknown because verified billing metadata is unavailable.

Gemini 2.5 Flash Lite judge calibration returned 5/5 valid cases; 11/12 expected checks passed (7/8 score checks), including all deterministic citation checks. An unsupported claim received relevance 0.5 instead of the expected 1.0. Mean attempt latency was 1.6092 s across 1532 reported tokens. This is a small authored calibration, not production agreement.

The 10-case oracle-evidence QA pilot generated and judged all cases. Mean grounding, relevance, and reference match were each 1.0. Five cases were answerable and five evidence-scoped unanswerable. Gemini 2.5 Flash generated; Gemini 2.5 Flash Lite judged (same model family). There were 21 API attempts, 20 responses, one recovered InternalServerError, 7203 reported tokens, and 1.9092 s mean attempt latency. Only 4/5 answerable answers used correctly formatted citations; all five unanswerable answers mentioned the review ID in prose without canonical markers. Canonical citation coverage was 4/10. QA08 used malformed `[c:14323504 تخم مرغ‌ها نمی‌شکند]`. The added prompt and deterministic validator improve future runs; they do not retroactively fix that result. These are oracle-evidence results, not end-to-end RAG. Human validation is pending.

## Implementation status

See [eval/TASK_TRACKER.md](eval/TASK_TRACKER.md) for acceptance status and blockers, [eval/INTEGRATION.md](eval/INTEGRATION.md) for teammate interfaces, and [eval/ARAZ_REPORT.md](eval/ARAZ_REPORT.md) and [eval/DEFENSE_FA.md](eval/DEFENSE_FA.md) for the submission report and defense notes. Classification belongs to another team member. The router contract remains unavailable, and remote teammate branches were inspected read-only; they were not merged.

The final sprint added an ignored local v2 fixture manifest, bounded v2 embedding builder, Persian product-search evaluation, citation regression checks, product review statistics, and a retrieval-to-generation QA runner. Start with the zero-API offline entrypoint: `.venv\Scripts\python.exe scripts\evaluate.py --mode offline`. Live execution is explicitly opt-in via `--mode live`; see [eval/EXECUTION.md](eval/EXECUTION.md) for budgets and the exact PowerShell command. The current environment has no `QBC13_API_KEY`, so new real v2 embeddings and retrieval-to-generation QA were prepared but not run. The A1–A18 IDs in the tracker are explicitly reconstructed because the original ID mapping was absent from this checkout. See [eval/DEFENSE_SPRINT_ADDENDUM.md](eval/DEFENSE_SPRINT_ADDENDUM.md) for updated defense notes.

Local tests can be run with:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Do not stage raw datasets, credentials, virtual environments, embedding caches, or large embedding artifacts. Monetary API cost must remain unreported unless verified billing metadata is supplied.
