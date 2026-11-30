"""Offline 10-case Persian product discovery/resolution acceptance check.

No API is used. Without an embedder this evaluates lexical product resolution
and lexical-RRF ranking only; it does not measure semantic vector quality.
Outputs keep machine-derived labels separate from blank human-review fields.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant.data import load_data, normalize_fa
from assistant.search import configure_search, resolve_products, search_products


def main():
    _, _, cards, _ = load_data(write=False)
    cards = cards.sort_values("product_id", kind="stable").reset_index(drop=True)
    configure_search(cards)
    usable = cards[cards.title_fa.fillna("").str.strip().ne("")]
    targets = usable.head(3).to_dict("records")
    if len(targets) < 3:
        raise SystemExit("Need at least three titled product cards")
    p1, p2, p3 = targets
    variant = str(p1["title_fa"]).replace("ي", "ی").replace("ك", "ک")
    category_row = usable[usable.category.fillna("").str.strip().ne("")].iloc[0]
    brand_row = usable[usable.brand.fillna("").str.strip().ne("")].iloc[0]
    priced = usable[pd.to_numeric(usable.price, errors="coerce").notna()]
    price_mid = float(pd.to_numeric(priced.price).median())
    cases = [
        {"case_id":"S01","type":"exact_name","query":str(p1["title_fa"]),"expected_product_id":int(p1["product_id"]),"filters":{}},
        {"case_id":"S02","type":"Persian_spelling_variant","query":variant,"expected_product_id":int(p1["product_id"]),"filters":{}},
        {"case_id":"S03","type":"paraphrase_prefix","query":"می‌خواهم " + str(p2["title_fa"]),"expected_product_id":int(p2["product_id"]),"filters":{}},
        {"case_id":"S04","type":"ambiguous_generic","query":"محصول مناسب","expected_product_id":None,"filters":{}},
        {"case_id":"S05","type":"category_filter","query":"محصول برای دسته‌بندی","expected_product_id":None,"filters":{"category":str(category_row.category)}},
        {"case_id":"S06","type":"brand_filter","query":"محصول از برند مشخص","expected_product_id":None,"filters":{"brand":str(brand_row.brand)}},
        {"case_id":"S07","type":"price_range","query":"محصول اقتصادی","expected_product_id":None,"filters":{"min_price":0,"max_price":price_mid}},
        {"case_id":"S08","type":"combined_filters","query":"محصول پیشنهادی","expected_product_id":None,"filters":{"brand":str(brand_row.brand),"category":str(brand_row.category),"max_price":price_mid}},
        {"case_id":"S09","type":"unknown_product","query":"محصول تخیلی کوانتومی ۹۹۹","expected_product_id":None,"filters":{}},
        {"case_id":"S10","type":"irrelevant_request","query":"وضعیت آب و هوا در مریخ چیست","expected_product_id":None,"filters":{}},
    ]
    resolution_queries = [c for c in cases if c["type"] in {
        "exact_name", "Persian_spelling_variant", "paraphrase_prefix", "ambiguous_generic", "unknown_product", "irrelevant_request"
    }]
    predicted = resolve_products([c["query"] for c in resolution_queries])
    resolution = {c["case_id"]: int(p) if p is not None else None for c,p in zip(resolution_queries,predicted)}
    rows=[]
    for case in cases:
        route=SimpleNamespace(data_filters=case["filters"],semantic_query=case["query"])
        start=time.perf_counter()
        result=search_products(route,k=5)
        latency=time.perf_counter()-start
        violations=[]
        for product in result.table:
            f=case["filters"]
            if f.get("min_price") is not None and (product["price"] is None or product["price"]<float(f["min_price"])): violations.append("min_price")
            if f.get("max_price") is not None and (product["price"] is None or product["price"]>float(f["max_price"])): violations.append("max_price")
            if f.get("brand") and normalize_fa(f["brand"]) not in normalize_fa(product["brand"] or ""): violations.append("brand")
            if f.get("category") and normalize_fa(f["category"]) not in normalize_fa(product["category"] or ""): violations.append("category")
        expected=case["expected_product_id"]
        rank=(result.products.index(expected)+1) if expected in result.products else None
        rows.append({**case,"predicted_product_id":resolution.get(case["case_id"]),
                     "resolution_correct":resolution.get(case["case_id"])==expected if case["case_id"] in resolution else None,
                     "ranked_product_ids":result.products,"expected_product_rank":rank,
                     "recall_at_5":int(rank is not None) if expected is not None else None,
                     "reciprocal_rank":1/rank if rank else (0 if expected is not None else None),
                     "filter_violations":len(violations),"latency_s":latency,
                     "machine_label_policy":"exact source product ID for name cases; no target for abstention cases; filters are deterministic metadata predicates",
                     "human_review_label":"","human_reviewer":""})
    out=ROOT/"eval/results";out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"semantic_search_cases.csv",index=False,encoding="utf-8-sig")
    measured=[r for r in rows if r["expected_product_id"] is not None]
    exact=[r for r in resolution_queries]
    report={
        "scope":"10 offline Persian discovery cases; lexical-only because no embedder/API used",
        "query_types":[r["type"] for r in rows],"cases":len(rows),
        "resolution_cases":len(resolution_queries),
        "resolution_correct":sum(resolution[c["case_id"]]==c["expected_product_id"] for c in resolution_queries),
        "resolution_accuracy":float(np.mean([resolution[c["case_id"]]==c["expected_product_id"] for c in resolution_queries])),
        "ranking_labeled_cases":len(measured),"Recall@5":float(np.mean([r["recall_at_5"] for r in measured])) if measured else None,
        "MRR":float(np.mean([r["reciprocal_rank"] for r in measured])) if measured else None,
        "filter_violations":sum(r["filter_violations"] for r in rows),
        "exceptions":0,"mean_local_latency_s":float(np.mean([r["latency_s"] for r in rows])),
        "p95_local_latency_s":float(np.percentile([r["latency_s"] for r in rows],95)),
        "human_reviewed":False,"api_calls":0,
        "limitations":["Paraphrase case preserves the full product title and is not a broad semantic test.",
                        "Expected IDs are machine-derived from source product names; no human relevance adjudication.",
                        "No dense product vectors available in this run; semantic quality remains unmeasured."]}
    (out/"semantic_search_summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
