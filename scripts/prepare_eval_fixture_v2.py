"""Create a versioned, deterministic, real-review fixture without altering v1.

All comments attached to the selected products are retained, including rows
whose recommendation label is missing or inconclusive. Outputs contain raw
review text and are deliberately ignored by Git.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant.data import load_data, normalize_fa


def main() -> None:
    products, comments, _, join = load_data(write=False)
    matched = comments[comments.product_id.isin(products.id)].copy()
    matched = matched.drop_duplicates("id", keep="first")
    # Keep products with the most matched, unique source reviews. Stable ID
    # ordering makes ties reproducible. The source itself caps each product
    # at seven matched reviews, so 20 products cannot yield 600 reviews.
    counts = matched.groupby("product_id", sort=False).size().rename("matched_reviews")
    ranked = counts.rename_axis("product_id").reset_index().sort_values(
        ["matched_reviews", "product_id"], ascending=[False, True], kind="stable"
    )
    selected_ids = ranked.head(20).product_id.tolist()
    selected_products = products[products.id.isin(selected_ids)].copy().sort_values("id")
    selected_comments = matched[matched.product_id.isin(selected_ids)].copy()
    selected_comments = selected_comments.sort_values(["product_id", "id"], kind="stable")

    out = ROOT / "fixtures" / "v2"
    out.mkdir(parents=True, exist_ok=True)
    selected_products.to_parquet(out / "products.parquet", index=False)
    selected_comments.to_parquet(out / "reviews.parquet", index=False)

    labels = selected_comments.recommendation_status
    label_counts = {str(k): int(v) for k, v in labels.value_counts(dropna=False).items()}
    leak_cols = [c for c in (
        "title", "body", "text", "id", "product_id", "recommendation_status", "rate",
        "advantages", "disadvantages", "is_buyer", "likes", "dislikes",
        "body_dup_count", "is_repeat_in_product",
    ) if c in selected_comments]
    report = {
        "fixture_version": "v2",
        "source_products": int(len(products)),
        "source_reviews": int(len(comments)),
        "source_matched_reviews": int(len(matched)),
        "source_matched_products": int(matched.product_id.nunique()),
        "source_join": join,
        "selected_products": int(len(selected_products)),
        "selected_distinct_reviews": int(selected_comments.id.nunique()),
        "per_product_review_counts": {str(int(k)): int(v) for k, v in selected_comments.groupby("product_id").size().items()},
        "unique_product_ids": bool(selected_products.id.is_unique),
        "unique_review_ids": bool(selected_comments.id.is_unique),
        "all_reviews_have_selected_product": bool(selected_comments.product_id.isin(selected_products.id).all()),
        "missing_values": {c: int(selected_comments[c].isna().sum()) for c in selected_comments.columns},
        "product_missing_values": {c: int(selected_products[c].isna().sum()) for c in selected_products.columns},
        "blank_text_rows": int((selected_comments.text.fillna("").map(normalize_fa).str.len() == 0).sum()),
        "recommendation_label_counts_including_missing": label_counts,
        "leakage_sensitive_review_columns_retained_and_must_not_be_used_as_query_features": leak_cols,
        "normalization_checks": {
            "arabic_yeh_to_persian_yeh": normalize_fa("\u064a") == "\u06cc",
            "arabic_kaf_to_persian_kaf": normalize_fa("\u0643") == "\u06a9",
            "idempotent_for_sample_text": bool(all(normalize_fa(x) == normalize_fa(normalize_fa(x)) for x in selected_comments.text.head(100))),
        },
        "selection_rule": "Top 20 matched product IDs by distinct source review count; ties by ascending product ID; all matched reviews retained.",
        "exclusion_rules": [
            "Drop duplicate review IDs, keeping the first source row (prevents duplicate evidence).",
            "Exclude comments whose product_id is absent from the 3,000-product source table (cannot establish product relationship).",
            "Exclude products outside top 20 by matched unique review count (fixture size constraint).",
            "Do not exclude missing or inconclusive recommendation labels; retain all selected matched comments.",
            "Do not exclude text-empty rows from the fixture; report them so downstream retrieval may apply an explicit policy.",
        ],
        "target_shortfall_vs_600": max(0, 600 - int(selected_comments.id.nunique())),
        "600_review_target_feasible_for_20_products": bool((counts.nlargest(20).sum() >= 600)),
        "privacy": "Raw review text; local ignored fixture only, do not publish or stage.",
    }
    (out / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "selected_products", "selected_distinct_reviews", "target_shortfall_vs_600",
        "600_review_target_feasible_for_20_products", "unique_product_ids",
        "unique_review_ids", "all_reviews_have_selected_product", "recommendation_label_counts_including_missing",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
