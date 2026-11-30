"""Offline all-product denominator audit; writes aggregate counts only."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant.data import load_data
from assistant.statistics import product_review_statistics, wilson_interval


def main():
    products, comments, _, join = load_data(write=False)
    stats = product_review_statistics(products, comments)
    matched = comments[comments.product_id.isin(products.id)]
    yes = int(stats.recommended_count.sum())
    no = int(stats.not_recommended_count.sum())
    denom = yes + no
    low, high = wilson_interval(yes, denom) if denom else (None, None)
    out = {
        "scope": "all source products; comments restricted to valid product relationships",
        "products": int(len(products)), "matched_comments": int(len(matched)),
        "joined_review_count_sum": int(stats.review_count.sum()),
        "products_with_zero_reviews": int(stats.review_count.eq(0).sum()),
        "products_with_zero_decisive_labels": int(stats.recommendation_labeled_count.eq(0).sum()),
        "recommended_count": yes, "not_recommended_count": no,
        "recommendation_denominator": denom,
        "recommendation_ratio": yes / denom if denom else None,
        "wilson_95_lower": low, "wilson_95_upper": high,
        "missing_label_comments": int(matched.recommendation_status.isna().sum()),
        "no_idea_comments": int(matched.recommendation_status.eq("no_idea").sum()),
        "excluded_from_recommendation_denominator": int((~matched.recommendation_status.isin(["recommended", "not_recommended"])).sum()),
        "bayesian_rating_prior_mean": stats.bayesian_prior_mean.dropna().iloc[0] if stats.bayesian_prior_mean.notna().any() else None,
        "bayesian_average_nonnull_products": int(stats.bayesian_average_rate.notna().sum()),
        "join": join,
        "monetary_cost": None,
    }
    target = ROOT / "eval/results/product_statistics_summary.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
