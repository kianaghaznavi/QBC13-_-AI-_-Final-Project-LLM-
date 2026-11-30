# Final acceptance matrix ? original assignment mapping

**Evidence date:** 2026-11-30. Task IDs below retain the original assignment mapping supplied for this submission. A15 was not assigned. Status reflects saved execution evidence and the user-confirmed 15/15 test result.

| Task | Original scope | Evidence and current status |
|---|---|---|
| A1 | Infrastructure and shared contracts | Local evaluator components and shared interfaces are present; **PARTIAL** because the teammate router contract is not integrated or verified. |
| A2 | Schemas | Shared result/schema contracts are exercised by the passing local suite; **DONE** for the local interfaces. |
| A3 | Fixtures | v2 has 20 products and 111 unique real reviews. A 600-review target is unavailable from the selected products; **PARTIAL**. |
| A4 | Data preparation/product cards | Source preparation, product cards, label/missingness audits are present; fixture constraints are recorded; **DONE** for the available sample. |
| A5 | Real embedding API | Saved live experiment used `openai/text-embedding-3-small`; latest retrieval and RAG runs recorded zero embedding requests because vectors were cached; **DONE** for bounded live API path. |
| A6 | Embedding artifacts | Real v2 artifacts: 111 review + 20 product vectors, 1536 dimensions, all finite; metadata at `embeddings/artifacts/v2_openai_text_embedding_3_small/metadata.json`; **DONE**. |
| A7 | Review index | Product-scoped local cosine search and deterministic MMR are implemented and covered by tests; **DONE** locally; router connection is tracked under A17. |
| A8 | Product resolution | 6/6 machine-derived resolution checks passed in the offline fixture; no human validation; **PARTIAL**. |
| A9 | Search/ranking | Lexical/dense RRF and metadata filtering are implemented. Real cached-vector evaluation is limited to the 20-product fixture self-match; full-catalog semantic quality is unmeasured; **PARTIAL**. |
| A10 | Search evaluation | Offline machine-derived search checks and the cached 20-product self-match check are saved; no human-labeled full-catalog semantic benchmark; **PARTIAL**. |
| A11 | LLM Judge | Latest bounded RAG experiment completed and judged 3/3; grounding, relevance, reference match means 1.0; four claims supported and zero unsupported/contradicted, all model-judged; **PARTIAL** pending human validation and independent judge calibration. |
| A12 | Gold Set | Three saved QA cases were run against reference answerability and source-review labels; reference set remains narrow and not human-validated; **PARTIAL**. |
| A13 | Retrieval evaluation | Retrieval V2: 30 queries, 86 bodies. BM25 0.9000/0.3850/0.5115908552; Dense 0.9333333333/0.4272222222/0.5524673347; Hybrid 1.0000/0.4327777778/0.5705164939 (Recall@5/MRR@5/NDCG@5). Hybrid+MMR measured 0.9666666667/0.4450/0.5743483162. Narrow source-recovery proxy; **PARTIAL**. |
| A14 | Latency/cost/cache | RAG mean total latency 4.266952 s. Retrieval embedding cache had 116 hits/0 requests; cache probe confirms vectors matched. Monetary cost unknown; **PARTIAL**. |
| A16 | Reporting | Aggregate reports, defense notes and sanitized staging allowlist updated with latest saved results; **DONE**. |
| A17 | Integration | Local bounded retrieval?generation?judge path succeeded 3/3. It is not full router integration; **PARTIAL**. |
| A18 | Reproducibility/security | Offline and live results are saved; artifact metadata and safe aggregate allowlist are documented; raw/private inputs remain excluded. User reports 15/15 passing tests; **PARTIAL** pending external integration. |

## Latest saved RAG behavior

The bounded local run completed retrieval, generation and judging in 3/3 cases. All three answers contain valid canonical citation markers and all citations resolve to retrieved evidence. The stricter aggregate citation criterion is 2/3 because QA06 repeats `[c:13462975]`; that duplicate is the sole strict-citation failure. Both unanswerable cases explicitly state that the exact purchase date is absent, and the answerable case gives a substantive response. Thus observed abstention behavior is 3/3 aligned with reference answerability; the phrase-based heuristic scores only 1/3, a heuristic false-negative rate of 2/3 on these responses. Judge scores are model judgments, not human validation.

See [ARAZ_REPORT.md](ARAZ_REPORT.md), [DEFENSE_SPRINT_ADDENDUM.md](DEFENSE_SPRINT_ADDENDUM.md), and [STAGING_MANIFEST.md](STAGING_MANIFEST.md) for latest metrics and safe publication scope.
