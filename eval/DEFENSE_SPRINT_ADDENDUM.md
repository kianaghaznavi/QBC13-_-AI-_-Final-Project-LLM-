# Defense notes — final acceptance sprint

## What is measured

- Preserved retrieval proxy (29 queries, 89 review bodies, one known source review per query): BM25 Recall@5/MRR/NDCG@5 = 0.8966/0.3885/0.5146; Dense = 0.9310/0.4437/0.5648; Hybrid RRF = 1.0000/0.4580/0.5904.
- The pools are small: 20/29 queries have five or fewer eligible reviews; mean eligible pool 4.6207. These are source-review recovery results, not comprehensive semantic relevance.
- A distinct v2 BM25 cache-only benchmark covered 30 queries/86 bodies: mean pool 4.733 (max 6), Recall@5/@10 0.9000/1.0000, MRR 0.4017, NDCG@5/@10 0.5116/0.5472, Hit Rate@5/@10 0.9000/1.0000. The 116-vector cache had 66 hits and no requests; Dense/Hybrid/MMR were unavailable. The query sets differ, so this is not an improvement comparison.
- Offline Persian product discovery: 10 test cases; 6/6 machine-derived resolution checks, 3/3 exact-source product rankings at Recall@5/MRR 1.0, zero filter violations and exceptions, final unified run 0.0917 s mean local latency (p95 0.1628 s). Human review was not performed, and dense product search was unavailable.
- Source fixture: 3,000 products, 50,000 comments, 4,567 matched comments. Versioned local v2 selects 20 products/111 unique reviews. No product has more than seven matched comments; 600 reviews across 20 products is not feasible from these inputs.
- Matched-product recommendation stats: 3,147 recommended / 372 not recommended (decisive-label denominator 3,519), ratio 0.8943, Wilson 95% interval 0.8837–0.9040. The 631 missing and 417 `no_idea` labels were excluded; 537 products have no decisive labels; zero products have zero matched reviews.
- Existing oracle-evidence QA pilot remains 10/10 generated/judged with mean judge grounding/relevance/reference match 1.0; canonical citation coverage was 4/10. This is not retrieved RAG. QA08 was malformed; five no-answer cases lacked canonical citation markers.

## Likely questions

**Why did Hybrid reach 1.0 Recall@5?** It fused BM25 and dense rankings with RRF k0=60 over product-filtered candidates. The label is one known source review per query, and many pools are tiny. It does not establish full topical recall.

**Did the new prompt fix the original citations?** No new live regression was run. Deterministic validators now catch malformed, missing, unsupported, and duplicate markers. The original 4/10 measured result remains unchanged.

**Was end-to-end RAG evaluated?** A bounded local retrieval-to-generation-to-judge pipeline is implemented, but no new run occurred because `QBC13_API_KEY` was unavailable. It uses product-scoped local retrieval, not the teammate router. Do not present it as completed end-to-end quality evidence.

**Why no 600-review fixture?** Only 111 matched reviews are attached to the selected 20 products. Fabricating, duplicating, or using unmatched product IDs would violate the acceptance criteria.

**What is still needed?** A valid API key in the user's local PowerShell session for bounded real v2 embeddings and RAG QA; teammate router/result contracts and handler schemas; a real reranker if that metric is required; and human review of the prepared sheet. Monetary cost remains unknown without billing metadata.

Run `scripts\evaluate.py --mode offline` for zero-API reproduction. Run `scripts\evaluate.py --mode live --max-qa-cases 3` only when live credentials are configured locally.


### Final targeted cached/live results (2026-11-30)

- Embedding artifact metadata: 111 review + 20 product vectors; 1536 dimensions; all finite; real `openai/text-embedding-3-small` artifacts. Latest runs reused cache (116 hits and zero embedding API requests in Retrieval V2).
- Retrieval V2: 30 queries, 86 bodies; BM25 Recall/MRR/NDCG@5 = 0.9/0.385/0.5115908552; Dense = 0.9333333333/0.4272222222/0.5524673347; Hybrid = 1.0/0.4327777778/0.5705164939. 21/30 queries had at most five candidates.
- Hybrid+MMR on the same actual cached vectors and pools: Recall/MRR/NDCG@5 = 0.9666666667/0.445/0.5743483162 (lambda 0.7). This is a one-known-source-review proxy result only.
- Product ranking: the saved real product vectors cover only the 20-product fixture. Exact-title self-match was checked as artifact integrity; it is not independent semantic evaluation. Full-catalog semantic ranking is unmeasured because full-catalog vectors and matching judged labels are unavailable. No human validation or real reranking gain is claimed.
- Latest bounded local RAG completed retrieval, generation and judge in 3/3. Grounding, relevance and reference match means were 1.0; four claims supported, zero unsupported/contradicted, model-judged. All three answers had valid canonical citation markers. Strict citation compliance is 2/3 because QA06 duplicated citation ID 13462975.
- The two unanswerable cases correctly said the exact purchase date was absent, and the answerable case answered. Actual answerability alignment is 3/3; string heuristic is 1/3, with two false negatives. Mean total latency: 4.266952 s. Monetary cost unknown.
- This is not full router integration. User independently verified 15/15 tests and successful offline/live execution.
