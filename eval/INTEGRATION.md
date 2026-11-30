# Integration interfaces and review notes

Remote refs were refreshed with `git fetch --all --prune` and inspected read-only on 2026-11-30. No shared intent router or `RouteResult` schema exists in the current checkout or refreshed refs. `origin/feature/ranking:src/chat.py` is a product-search chat handler, not a multi-intent router. The contracts and gaps below are based on the actual files inspected; no branch was merged or modified.

## Local interfaces available

- `assistant.schemas.ProductCard`: `product_id`, `title_fa`, category fields, brand, price, rate/count, recommendation ratio, pros/cons.
- `assistant.schemas.ReviewHit`: `comment_id`, `product_id`, text, score, rate, recommendation status.
- `assistant.schemas.ModuleResult`: module, answer, evidence, evidence IDs, products, table, warnings, metadata. Its current `evidence_ids` field is derived from canonical citation markers and evidence membership.
- `assistant.search.configure_search(cards, embedder=None)` configures local discovery; `search_products(route, k=5)` expects `route.data_filters` and `route.semantic_query`.
- `ReviewIndex(reviews, embeddings, embedder).search(query, product_id, k=8)` returns product-scoped ReviewHit values.
- `assistant.citations.validate_citations(answer, evidence_ids)` performs deterministic syntax and ID auditing. It does not judge claim support.

## Inspected teammate contracts

| Area | Actual remote file and callable | Observed contract / data assumptions | Integration blocker |
|---|---|---|---|
| Discovery/chat | `origin/feature/ranking:src/chat.py`: `parse_query(text)`, `build_filters(d)`, `chat_answer(text, top_k=5)` | Parses `keyword/category/max_price/min_price/min_rate/brand`; prices described as tomans, rating input as 0–5; calls product search then generates an answer. | Handles product search only. No shared intent router or common result dataclass. LLM output parsing failures return `{}`. |
| Product discovery | `origin/feature/ranking:src/product_search.py`: `search_products(query="", filters=None, top_k=10)` | Expects processed product cards, uses title substring matching and filters for category/subcategory, brand, price, rate, min votes; excludes fake/extreme-price products. | Requires `data/processed/product_cards.parquet`; no hybrid RRF. Source price units must be confirmed before mapping current numeric units to tomans. |
| Compare | `origin/feature/ranking:src/compare.py`: `compare_table(product_ids)`, `get_evidence(product_id, top=3)`, `compare(product_ids, query="")` | Structured stats table plus frequent pros/cons phrase counts and sample comment IDs; loads product/pros-cons parquet files. | No returned review text for claim-level evidence and no canonical `[c:ID]` citation layer; needs leakage policy and result mapping. |
| Manager | `origin/feature/ranking:src/manager.py`: `low_recommend_products`, `brand_summary`, `top_complaints` | Reads ranking module's processed cards/pros-cons; uses labeled-review denominators. | No Wilson interval/zero-review contract or common manager result schema; thresholds and missing category semantics need confirmation. |
| Logger | `origin/feature/ranking:src/llm_logger.py`: `chat`, `embed` | Logs task/model/latency/tokens/USD/toman to `logs/api_log.csv`; retries requests. | Missing cost/usage defaults to zero and exceptions are raised without a failure row; do not treat absent billing as zero. |
| Review retrieval | `origin/feature/retrieval-engine:src/retrieval_search.py`: `search_bm25(query,k=5)`, `search_faiss(query,k=5)` | Returns comment/product IDs, title, brand/category, review text and score; uses BM25 pickle and FAISS index. | `search_faiss` passes every returned ID to `df.iloc`, so `-1` can select the last row; neither method filters by product; no RRF/MMR/reranker. |

Expected but absent from remote refs: a shared Router with intent classification/dispatch, a common `RouteResult`, typed filters with units, and an adapter from retrieval evidence into QA. The available chat module is not that router.

## Required shared route contract

Before integration, teammates should publish one shared dataclass or typed schema with: `intent` (`discovery|qa|compare|manager|clarify|out_of_scope`), normalized `query`, `product_ids`, typed `filters` (including documented price unit and inclusive/exclusive bounds), date/window fields, requested result count, and route confidence/clarification state. Each handler should accept this object and return a shared result with user-facing answer, structured payload, evidence objects, warnings, and telemetry. Explicitly define whether evidence text is returned, and preserve integer review/product IDs.

## Per-team acceptance interfaces

- **Discovery:** SQL filter stage followed by hybrid candidate retrieval and RRF. Return product cards and explainable score components. SQL predicates must be parameterized; price unit and missing-value semantics must be explicit.
- **QA:** product-scoped hybrid retrieval -> MMR selection -> reranker -> generator. Pass a list of `{comment_id, product_id, text, score}` records to generation. Require canonical `[c:INTEGER]` citations adjacent to claims; validate marker syntax, evidence membership, duplicates, and missing markers after generation. Preserve an audit per claim for semantic grounding evaluation.
- **Compare:** input ordered product IDs and requested dimensions; output a structured per-product comparison with every factual point linked to `{product_id, comment_id, excerpt}`. Do not place pros from one product under another, and apply the team's advantages/disadvantages leakage policy before generation.
- **Manager:** input metric, grouping, and time window; return count, denominator, estimate, interval method/level, and sample-size warning. Define Wilson lower bound convention and recommendation denominator before implementation.
- **Evaluation:** persist run ID, dataset/query IDs, candidate/ground-truth policy, model names, prompt/version, per-claim grounding labels, relevance, Recall@k, MRR, NDCG, attempt and end-to-end latency separately, token usage, errors, and verified monetary billing data when available. Never convert missing cost to zero.

## Exact integration checklist

Before merge/integration, request these exact team-owned pieces:

1. **Router owner:** publish the real router source file, intent enum, route input/output dataclasses, handler registration function, and error/clarification contract. Provide one invocation example per intent.
2. **Discovery owner:** confirm the schema and units for `data/processed/product_cards.parquet` (`id`, `title_fa`, `Category1`, `sub_category`, `Brand`, `Price`, `rate5`, `Rate_cnt`, label denominator fields), category vocabulary, fake/extreme-price policy, and callable `search_products` result contract.
3. **Compare/Manager owner:** provide `data/processed/product_pros_cons.parquet` schema (`product_id`, `side`, `phrase`, `count`, `example_comment_ids`), source review linkage, missing/zero denominator semantics, and intended result schema. Preserve per-product evidence ownership.
4. **Retrieval owner:** provide `data/indices/bm25.pkl`, `data/indices/faiss.index`, `data/processed/index_comments.parquet`, build command/model metadata, ID-position mapping, and product-filtered search. Fix `-1` filtering before `iloc`; define empty/unknown-product/fewer-than-k behavior.
5. **Logger owner:** define a nullable-cost telemetry schema and failure records. Keep unknown cost as null; record retries, errors, and request IDs without logging secrets or review text.
6. **QA owner:** connect `ReviewIndex.search(query, product_id, k)` or the shared retrieval callable to generation. Pass actual evidence objects; validate citations against evidence IDs; keep generator inference separate from direct evidence.
7. **Integration test:** add a local test that enters through the real router, exercises all intents, verifies product isolation/filters/citations, and checks errors are surfaced. Do not use mocks as the only evidence.

Files currently available locally for an adapter: `assistant/schemas.py`, `assistant/search.py`, `assistant/review_index.py`, `assistant/citations.py`, and `assistant/statistics.py`. No teammate files, schemas, indexes, or remote contracts were copied into this branch.
