# QBC13 DigiSmart Assistant — consolidated evaluation report

**Branch:** `feature/evaluation`
**Evidence date:** 2026-11-30
**Live API calls during this consolidation:** none

## Retrieval

The saved run `retrieval_live_20261130_214320_d0508` evaluates 29 title queries over 89 review bodies, with one known relevant source review for each query. The same product-filtered candidate corpus was used for all methods; hybrid uses reciprocal-rank fusion with k0=60.

| Method | Recall@5 | MRR@5 | NDCG@5 |
|---|---:|---:|---:|
| BM25 | 0.8966 | 0.3885 | 0.5146 |
| Dense | 0.9310 | 0.4437 | 0.5648 |
| Hybrid RRF | 1.0000 | 0.4580 | 0.5904 |

Twenty of 29 queries have at most five eligible reviews; the mean eligible pool is 4.6207. For these small pools, Recall@5 is often a ceiling measure: returning all eligible reviews can recover the known source even without distinguishing it among a broad set of relevant documents. One known source label per query also leaves other relevant reviews unlabeled. Treat these numbers as a narrow source-recovery proxy, not comprehensive topical recall or production quality.

## Embedding and cache

The real model was `openai/text-embedding-3-small`, dimension 1536. Saved build metadata records 20 product and 20 review embeddings. The live retrieval run embedded 89 bodies and 29 queries. A two-text cold/warm cache probe took 2.242437 s cold and 0.0185974 s warm, about 120.6x; vectors matched exactly. Across the retrieval/cache run, counters show 9 requests, 2651 prompt tokens, 11 cache hits, and zero errors. These cache measurements do not represent end-to-end assistant latency. Reported ranker latency is local ranking only and excludes embedding API time.

## Judge calibration

The saved Gemini 2.5 Flash Lite calibration completed 5/5 cases. It passed 11/12 expected checks, comprising 7/8 judge-score checks plus deterministic checks. The unsupported-claim case received relevance 0.5 instead of expected 1.0. The run reported 1532 tokens and 1.6092 s mean attempt latency. It is a small authored calibration, not evidence of production judge agreement.

## Oracle-evidence QA pilot

The saved pilot generated and judged 10/10 cases using Gemini 2.5 Flash as generator and Gemini 2.5 Flash Lite as judge. Five questions were answerable from the supplied review; five asked for information scoped as absent from that review. Means for grounding, relevance, and reference match were all 1.0. The run made 21 API attempts, received 20 responses, recovered from one InternalServerError, reported 7203 tokens, and averaged 1.9092 s per attempt. Both models are in the Gemini family, so judge independence is limited.

These are **oracle-evidence QA results**, not end-to-end retrieval/router/RAG results. Reference criteria have not received human semantic validation. There were no invalid extracted citation IDs, but extraction missed malformed syntax: only 4/5 answerable cases have canonical citations. QA08 returned `[c:14323504 تخم مرغ‌ها نمی‌شکند]`, where prose was incorrectly placed inside the marker. All five unanswerable answers mention the review ID in prose but contain no canonical `[c:ID]` marker. Canonical coverage is 4/10. The generator prompt now requires an exact marker after each factual sentence and citations for abstentions; deterministic validation now flags malformed, missing, unsupported, and duplicate citations. This does not mean the original live failure was fixed experimentally.

## Cost, latency, and hygiene

No verified billing metadata is saved, so monetary costs are unknown. Do not infer zero cost from missing price data. Local ranking timing is not service latency. API attempt latencies above are from the saved judge/QA telemetry only.

The saved result directories and embedding metadata are the source of truth. Aggregate reports and charts can be rebuilt offline with `python scripts/aggregate_saved_evaluations.py`. Do not commit raw datasets, user review text, `.env`/keys, embedding arrays, cache contents, logs, or virtual environments. The existing `.gitignore` excludes these classes; generated aggregate JSON should be inspected for privacy before staging.

## Implementation and integration limits

The local checkout includes a product-isolated cosine `ReviewIndex`, offline MMR selection, an external-scorer reranker adapter, a Wilson interval helper, product discovery scaffolding, contracts, and citation ID filtering. These offline primitives are unit-tested but have no measured ranking gain or route integration. SQL discovery, evidence-backed compare, manager reporting, and router behavior remain incomplete or blocked. Remote review found BM25/FAISS search but no MMR/RRF/reranker in the inspected retrieval module; a potential FAISS `-1` position bug and missing product isolation require teammate review. The remote logger defaults absent costs to zero and does not record API exceptions. No router/RouteResult contract was found. No branches were merged.

See [TASK_TRACKER.md](TASK_TRACKER.md), [INTEGRATION.md](INTEGRATION.md), and [SLIDES_CONTENT.md](SLIDES_CONTENT.md) for acceptance state, interfaces, and presentation outline.

## Final sprint addendum (2026-11-30)

The existing live BM25/Dense/Hybrid results and the oracle-evidence QA results above were preserved without rerunning or rewriting their measurements. The refreshed remotes were inspected read-only; the router contract remains unavailable.

### Fixture and data quality

The source sample has 3,000 products and 50,000 comments, with 4,567 unique comments matching product IDs. A versioned local fixture was created at `fixtures/v2/`: 20 products and 111 distinct matched source comments. The requested 600 comments across 20 products is impossible from this sample: the combined top-20 coverage is 111 and each product has at most seven matched comments. All matched comments for the selected products remain, including 15 missing recommendation labels and 11 `no_idea` labels. The manifest records duplicate/product/text exclusion policies, field missingness, label counts, Persian normalization checks, and leakage-sensitive columns. Fixture parquet files contain raw review text and must not be published.

The full matched-product statistics audit counted 3,147 recommended and 372 not-recommended labels (denominator 3,519; ratio 0.8943; 95% Wilson interval 0.8837–0.9040). Missing labels (631) and `no_idea` (417) were excluded; 537 products had no decisive labels and were returned with a null ratio. All 3,000 products had at least one matched comment in this sample.

### Product discovery

Local lexical discovery now applies composed category, brand, and inclusive price filters; combines lexical/dense ranks with RRF when a real embedder is injected; and uses a global Bayesian rating prior as a ranking tie-break. Recommendation ratios and Wilson intervals use only decisive `recommended` and `not_recommended` labels. The final unified offline 10-case Persian search check measured 6/6 machine-derived resolution cases, 3/3 exact-source product ranking cases at Recall@5/MRR 1.0, zero metadata-filter violations, zero exceptions, 0.0917 s mean local latency, and 0.1628 s p95. These are not human judgments; there were no real dense product vectors in this run, so semantic ranking quality remains unmeasured.

### Retrieval, QA, and reproducibility

The preserved retrieval benchmark remains 29 queries over 89 review bodies: BM25 Recall@5/MRR/NDCG@5 = 0.8966/0.3885/0.5146; Dense = 0.9310/0.4437/0.5648; Hybrid RRF = 1.0000/0.4580/0.5904. Mean local rank latency was 0.0000488 s for BM25, 0.0000572 s for Dense, and 0.0001132 s for Hybrid; embedding API time is excluded. Twenty query pools have at most five eligible reviews and the mean pool is 4.6207. Labels identify one known source review per query; these results measure source recovery, not comprehensive relevance. MMR/reranking have no measured quality.

A separate zero-request cache-only v2 run evaluated BM25 over 86 review bodies and 30 zero-title/body-token-overlap queries. Mean candidate pool was 4.733 (maximum 6); Recall@5/@10 was 0.9000/1.0000, MRR 0.4017, NDCG@5/@10 0.5116/0.5472, Hit Rate@5/@10 0.9000/1.0000, and mean local rank latency 0.000044 s. The model cache had only 66 hits for the 116 required vectors, so Dense, Hybrid, and MMR were correctly marked unavailable with **zero API requests**. This query selection differs from the preserved 29-query run and does not support an improvement claim. No real reranker was available.

Added citation regression cases reject malformed, unsupported, missing, and duplicate citations. The bounded retrieval-to-generation-to-judge runner uses actual product-scoped retrieved evidence and separates retrieval failure, generation failure, judge scores, citation audit, abstention, and latency. It was not executed because `QBC13_API_KEY` is unavailable; therefore no end-to-end RAG metrics are claimed. The previous oracle QA pilot remains unchanged at 4/10 canonical citation coverage. Generator/judge share the Gemini family; human review is still pending.

The supplied execution environment did not expose `QBC13_API_KEY`; no secret was printed or requested. The prepared opt-in live entrypoint caps the unified run at 38 API attempts. Monetary cost remains unknown without verified billing records. Local validation completed with 15/15 tests passing; the unified offline entrypoint and current chart/report regeneration should be run after final edits.


## Latest targeted live results (2026-11-30)

The saved Retrieval V2 run `retrieval_live_20261130_231018_299cf` used 30 queries and 86 review bodies. BM25 Recall@5/MRR@5/NDCG@5 was 0.9/0.385/0.5115908552; Dense was 0.9333333333/0.4272222222/0.5524673347; Hybrid RRF was 1.0/0.4327777778/0.5705164939. Twenty-one queries had at most five eligible candidates. The benchmark labels one known source review per query and is a source-recovery proxy.

Using the same saved real cached review/query vectors, Hybrid+MMR (lambda 0.7, selecting up to five from each full product-filtered pool) measured Recall@5/MRR@5/NDCG@5 = 0.9666666667/0.445/0.5743483162. This is an actual cached-vector result on the same narrow proxy. It is not a full relevance benchmark.

The v2 embedding metadata records 111 review and 20 product vectors, 1536 dimensions, all finite, from `openai/text-embedding-3-small`. A separate exact-title self-retrieval integrity check over those 20 real product vectors is recorded in `semantic_products_cached_aggregate.json`; it is not a semantic quality evaluation. The earlier full-catalog product query labels do not map to this 20-product fixture, and full-catalog product embeddings are unavailable, so full-catalog semantic ranking remains unmeasured. Human validation and real reranking results are not claimed.

The bounded local retrieval?generation?judge RAG run completed 3/3 cases. Mean grounding, relevance, and reference match were each 1.0; four claims were supported and none unsupported or contradicted, all model-judged. All three responses have valid canonical citation markers, but strict citation compliance is 2/3 because QA06 repeats `[c:13462975]`, which the stricter duplicate check rejects. The two expected-unanswerable responses say the exact purchase date is not present; the answerable response answers substantively. Actual answerability alignment is 3/3, while the phrase heuristic scores 1/3 and misses two correct abstentions. Mean total latency was 4.266952 seconds. Monetary cost is unknown. This is bounded local integration and does not establish full router integration or human validation.
