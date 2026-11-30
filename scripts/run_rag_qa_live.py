"""Bounded real retrieval -> Gemini generation -> Gemini judge QA run.

This uses local product-scoped cosine retrieval, not the unavailable team
router. Gold review IDs are used only for evaluation and never sent to the
generator. API call ceiling is --max-cases * 2 plus --embedding-requests.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant.embedder import Embedder, MODEL
from assistant.review_index import ReviewIndex
from assistant.citations import validate_citations
from scripts.run_gold_qa_live import GEN, JUDGE, GEN_PROMPT, JUDGE_PROMPT, parse_judge, select_cases


def mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-cases", type=int, default=3)
    p.add_argument("--retrieval-k", type=int, default=8)
    p.add_argument("--embedding-requests", type=int, default=8)
    p.add_argument("--gold", type=Path, default=ROOT / "eval/qa_gold.csv")
    p.add_argument("--fixture", type=Path, default=ROOT / "fixtures/v2")
    a = p.parse_args()
    if not 1 <= a.max_cases <= 5 or not 1 <= a.retrieval_k <= 20 or a.embedding_requests < 1:
        p.error("max-cases must be 1..5, retrieval-k 1..20 and embedding-requests positive")
    key = os.getenv("QBC13_API_KEY")
    if not key:
        p.error("QBC13_API_KEY is unavailable; no API request was made")
    from openai import OpenAI

    products = pd.read_parquet(a.fixture / "products.parquet")
    reviews = pd.read_parquet(a.fixture / "reviews.parquet")
    if not products.id.is_unique or not reviews.id.is_unique or not reviews.product_id.isin(products.id).all():
        p.error("fixture identity/product relationship checks failed")
    review_ids = set(map(int, reviews.id))
    review_product = {int(row.id): int(row.product_id) for row in reviews.itertuples()}
    with a.gold.open(encoding="utf-8-sig", newline="") as stream:
        eligible = select_cases(csv.DictReader(stream), 5)
    # Bind each single-review gold row to its fixture product from the actual
    # review relationship, not from the gold table's multi-ID product_ids cell.
    candidates = [row for row in eligible if row["review_id"] in review_ids]
    # Interleave answerable/unanswerable items so a small bounded run covers
    # both classes whenever both are available.
    queues = {True: [r for r in candidates if r["unanswerable"]],
              False: [r for r in candidates if not r["unanswerable"]]}
    cases = []
    while len(cases) < a.max_cases and any(queues.values()):
        for group in (True, False):
            if queues[group] and len(cases) < a.max_cases:
                cases.append(queues[group].pop(0))
    if not cases:
        p.error("no gold questions map to review/product pairs in fixtures/v2")

    embedder = Embedder(model=MODEL, batch_size=32, max_requests=a.embedding_requests)
    vectors = embedder.embed(reviews.text.fillna("").astype(str).tolist())
    if vectors.ndim != 2 or vectors.shape[0] != len(reviews) or not np.isfinite(vectors).all():
        p.error("review embedding validation failed")
    index = ReviewIndex(reviews, vectors, embedder)
    client = OpenAI(api_key=key, base_url=os.getenv("QBC13_BASE_URL") or "https://193.93.169.12/v1",
                    timeout=45, max_retries=0)
    output = ROOT / "eval/results" / ("rag_qa_live_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6])
    output.mkdir(parents=True, exist_ok=False)
    results = []
    print(json.dumps({"selected_cases": len(cases), "max_total_api_calls": a.embedding_requests + 2 * len(cases),
                      "generator": GEN, "judge": JUDGE, "router_integrated": False}), flush=True)
    for number, row in enumerate(cases, 1):
        product_id = review_product[row["review_id"]]
        start = time.perf_counter()
        retrieved = index.search(row["question"], product_id, a.retrieval_k)
        retrieval_s = time.perf_counter() - start
        retrieved_ids = [hit.comment_id for hit in retrieved]
        target_retrieved = row["review_id"] in retrieved_ids
        result = {"question_id": row["question_id"], "product_id": product_id,
                  "target_review_id": row["review_id"], "retrieved_review_ids": retrieved_ids,
                  "expected_unanswerable": bool(row["unanswerable"]),
                  "retrieval_success": target_retrieved, "retrieval_latency_s": retrieval_s,
                  "retrieval_failure": None if target_retrieved else "target_not_in_top_k",
                  "answer": None, "generation_failure": None, "judge": None,
                  "citation_audit": None, "abstention": None, "total_latency_s": None}
        if retrieved:
            payload = {"question": row["question"], "evidence": [
                {"comment_id": h.comment_id, "text": h.text} for h in retrieved
            ]}
            t0 = time.perf_counter()
            try:
                response = client.chat.completions.create(model=GEN, temperature=0, max_tokens=700,
                    messages=[{"role": "system", "content": GEN_PROMPT},
                              {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
                answer = response.choices[0].message.content
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("empty generation response")
                result["answer"] = answer.strip()
                result["citation_audit"] = validate_citations(answer, retrieved_ids)
                result["abstention"] = any(x in answer for x in ("نمی‌توان", "اطلاعاتی در", "مشخص نیست"))
            except Exception as exc:
                result["generation_failure"] = type(exc).__name__
            result["generation_latency_s"] = time.perf_counter() - t0
            if result["answer"] is not None:
                judge_payload = {**payload, "answer": result["answer"],
                                 "reference_criteria": row["expected_answer_or_criteria"]}
                t0 = time.perf_counter()
                try:
                    judged = client.chat.completions.create(model=JUDGE, temperature=0, max_tokens=1000,
                        messages=[{"role": "system", "content": JUDGE_PROMPT},
                                  {"role": "user", "content": json.dumps(judge_payload, ensure_ascii=False)}])
                    result["judge"] = parse_judge(judged.choices[0].message.content, set(retrieved_ids), require_claim_type=True)
                except Exception as exc:
                    result["judge_failure"] = type(exc).__name__
                result["judge_latency_s"] = time.perf_counter() - t0
        result["total_latency_s"] = time.perf_counter() - start
        results.append(result)
        # Raw outputs/evidence are local and ignored by Git.
        (output / "per_case.jsonl").open("a", encoding="utf-8").write(json.dumps(result, ensure_ascii=False) + "\n")
        claim_rows = [claim for r in results if r["judge"] for claim in r["judge"].get("claims", [])]
        summary = {
            "scope": "bounded local retrieval -> generation -> judge; not router integration",
            "generator": GEN, "judge": JUDGE, "judge_shared_family_bias": True,
            "selected": len(cases), "completed": len(results),
            "retrieval_successes": sum(bool(r["retrieval_success"]) for r in results),
            "retrieval_failures": sum(not r["retrieval_success"] for r in results),
            "generation_failures": sum(r["generation_failure"] is not None for r in results),
            "judged": sum(r["judge"] is not None for r in results),
            "grounding_mean": mean([r["judge"]["grounding_score"] for r in results if r["judge"]]),
            "relevance_mean": mean([r["judge"]["relevance_score"] for r in results if r["judge"]]),
            "reference_match_mean": mean([r["judge"]["reference_match_score"] for r in results if r["judge"]]),
            "claim_grounding": {
                "claims": len(claim_rows),
                "supported": sum(c["judgment"] == "supported" for c in claim_rows),
                "unsupported": sum(c["judgment"] == "unsupported" for c in claim_rows),
                "contradicted": sum(c["judgment"] == "contradicted" for c in claim_rows),
                "direct_evidence_claims": sum(c["claim_type"] == "direct_evidence" for c in claim_rows),
                "model_inference_claims": sum(c["claim_type"] == "model_inference" for c in claim_rows),
            },
            "canonical_citation_cases": sum(bool(r["citation_audit"] and r["citation_audit"]["canonical_coverage"] and not r["citation_audit"]["duplicate_ids"]) for r in results),
            "citation_cases": sum(r["citation_audit"] is not None for r in results),
            "abstentions": sum(r["abstention"] is True for r in results),
            "abstention_quality": {
                "heuristic_correct": sum(r["abstention"] == r["expected_unanswerable"] for r in results if r["abstention"] is not None),
                "heuristic_scored": sum(r["abstention"] is not None for r in results),
                "method": "answer-string phrase heuristic vs gold answerability scope; judge relevance/reference_match are reported separately",
            },
            "retrieval_latency_mean_s": mean([r["retrieval_latency_s"] for r in results]),
            "generation_latency_mean_s": mean([r.get("generation_latency_s") for r in results]),
            "total_latency_mean_s": mean([r["total_latency_s"] for r in results]),
            "embedding_stats": embedder.stats, "monetary_cost": None,
            "limitations": ["Gold reference IDs are source-review recovery labels, not comprehensive semantic relevance.",
                            "Judge shares Gemini family with generator.",
                            "Claim-level labels are model-judged; human review pending."]}
        (output / "aggregate.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"case": row["question_id"], "retrieval_success": target_retrieved,
                          "generated": result["answer"] is not None, "judged": result["judge"] is not None,
                          "citation_audit": result["citation_audit"]}, ensure_ascii=False), flush=True)
    print(json.dumps({"output": str(output), "aggregate": str(output / "aggregate.json")}, indent=2))


if __name__ == "__main__":
    main()
