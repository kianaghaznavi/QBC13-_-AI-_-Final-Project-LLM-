# QBC13 DigiSmart Assistant — presentation content

## 1. Scope and status

- Product discovery, review QA, structured compare, and manager analytics are the team goals.
- This branch adds data preparation, local contracts, offline evaluation, and saved live experiments.
- The team router contract and classification ownership are outside this branch; classification belongs to another member.

## 2. Retrieval experiment

- 29 title queries; 89 review bodies; one known source review per query.
- Same product-filtered candidate pool, BM25 vs real dense embeddings vs RRF (k0=60).
- Recall@5: 0.8966 / 0.9310 / 1.0000.
- MRR@5: 0.3885 / 0.4437 / 0.4580.
- NDCG@5: 0.5146 / 0.5648 / 0.5904.
- Caveat: 20/29 pools contain at most five reviews; mean pool is 4.6207. Recall@5 is often capped; labels are not exhaustive topical judgments.
- Figure: `plots/live_retrieval_comparison.png`.

### Separate v2 BM25 check

- 30 queries and 86 body documents; zero title/body token overlap; mean product-scoped candidate pool 4.733 (maximum 6).
- Recall@5/@10 = 0.9000/1.0000; MRR = 0.4017; NDCG@5/@10 = 0.5116/0.5472; Hit Rate@5/@10 = 0.9000/1.0000.
- Cache-only attempt had 66/116 embedding cache hits and zero requests; Dense/Hybrid/MMR remain unavailable. Different query set; no improvement comparison.
- Figure: `plots/retrieval_v2_bm25.png`.

## 3. Embedding and cache

- `openai/text-embedding-3-small`, 1536 dimensions.
- Built 20 product and 20 review embeddings; live retrieval embedded 89 review bodies and 29 queries.
- Two-text cold/warm cache: 2.242437 s / 0.0185974 s, about 120.6x; vectors identical.
- Run counters: 9 requests, 2651 prompt tokens, 11 cache hits, zero errors.
- Cache timing is not end-to-end latency; ranker timings exclude embedding API latency.

## 4. Judge calibration

- Gemini 2.5 Flash Lite, 5/5 valid calibration cases.
- 11/12 checks passed (7/8 expected judge score checks).
- Unsupported claim got relevance 0.5 vs expected 1.0.
- 1532 reported tokens; mean attempt latency 1.6092 s.

## 5. Oracle-evidence QA

- Gemini 2.5 Flash generator; Gemini 2.5 Flash Lite judge; 10/10 generated and judged.
- Five answerable and five evidence-scoped unanswerable; all three mean judge scores were 1.0.
- 21 API attempts, 20 responses, one recovered InternalServerError, 7203 tokens, 1.9092 s mean attempt latency.
- Not end-to-end RAG; same model family and no human validation.
- Citation coverage 4/10. QA08 malformed its marker; all five unanswerable answers lack canonical citation markers. Prompt and deterministic validation are improved for future use; original result is unchanged.
- Figure: `plots/gold_qa_citation_coverage.png`.

## 5a. Final sprint additions

- Versioned local fixture: 20 products / 111 distinct matched real reviews. Six hundred reviews across 20 products cannot be selected from this source; no duplicates or synthetic comments were added. Unlabeled comments remain.
- Offline Persian discovery: 10 cases; exact, spelling variant, paraphrase-prefix, ambiguous, category, brand, price, combined filters, unknown, irrelevant. Machine-derived resolution 6/6; exact source ranking 3/3 Recall@5; zero filter violations. No human relevance review or dense product-vector evaluation.
- Charts: `plots/search_checks_v2.png`, `plots/resolution_accuracy_v2.png`.
- New retrieval-to-generation QA runner is prepared but unrun because the key is unavailable; local adapter is not the team router.

## 6. Integration plan and blockers

- Agree on router/RouteResult fields before connecting discovery, QA, compare, or manager.
- QA needs hybrid candidate retrieval, product-scoped MMR, teammate reranker, canonical citation IDs, and deterministic citation validation.
- Compare needs a structured schema that pairs each pro/con claim with product ID, review ID, and excerpt.
- Manager needs defined denominator, time/window, sample size, rate scale, and Wilson interval convention.
- Cost remains unknown without verified billing metadata. Do not claim zero.
