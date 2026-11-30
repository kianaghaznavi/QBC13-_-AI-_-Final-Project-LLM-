"""Small deterministic statistical helpers for manager reports."""
import math


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if type(successes) is not int or type(trials) is not int or trials <= 0 or not 0 <= successes <= trials:
        raise ValueError('require integer 0 <= successes <= trials and trials > 0')
    if not math.isfinite(z) or z <= 0:
        raise ValueError('z must be finite and positive')
    p = successes / trials
    z2 = z * z
    den = 1 + z2 / trials
    center = (p + z2 / (2 * trials)) / den
    margin = z * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials * trials)) / den
    return max(0.0, center - margin), min(1.0, center + margin)


def wilson_lower_bound(successes: int, trials: int, z: float = 1.959963984540054) -> float:
    """Two-sided 95% Wilson lower endpoint by default."""
    return wilson_interval(successes, trials, z)[0]


def product_review_statistics(products, reviews, prior_strength: float = 20.0):
    """Return per-product review stats with explicit label denominators.

    Recommendation ratio is recommended / (recommended + not_recommended).
    Missing and ``no_idea`` labels do not enter that denominator. Products
    with no decisive labels have a null ratio and a null Wilson interval.
    Bayesian rating averages use nonmissing review ratings only; zero-review
    products remain in the output with null estimates.
    """
    import pandas as pd

    if prior_strength < 0 or not math.isfinite(prior_strength):
        raise ValueError("prior_strength must be finite and non-negative")
    required_products = {"id"}
    required_reviews = {"product_id", "recommendation_status", "rate"}
    if not required_products.issubset(products.columns) or not required_reviews.issubset(reviews.columns):
        raise ValueError("products/reviews missing required columns")

    rows = []
    reviews = reviews[reviews.product_id.isin(products.id)].copy()
    reviews["_numeric_rate"] = pd.to_numeric(reviews.rate, errors="coerce")
    reviews["_recommendation"] = reviews.recommendation_status.fillna("").astype(str).str.lower()
    reviews["_yes"] = reviews._recommendation.eq("recommended").astype(int)
    reviews["_no"] = reviews._recommendation.eq("not_recommended").astype(int)
    grouped = reviews.groupby("product_id", sort=False).agg(
        review_count=("product_id", "size"), rated_review_count=("_numeric_rate", "count"),
        mean_review_rate=("_numeric_rate", "mean"), recommended_count=("_yes", "sum"),
        not_recommended_count=("_no", "sum"),
    )
    rated = reviews["_numeric_rate"].dropna()
    prior = float(rated.mean()) if len(rated) else None
    for product_id in products.id:
        if product_id in grouped.index:
            stats = grouped.loc[product_id]
            review_count = int(stats.review_count)
            n_rated = int(stats.rated_review_count)
            local_mean = float(stats.mean_review_rate) if n_rated else None
            yes = int(stats.recommended_count)
            no = int(stats.not_recommended_count)
        else:
            review_count, n_rated, local_mean, yes, no = 0, 0, None, 0, 0
        denom = yes + no
        bayes = None
        if prior is not None and (n_rated + prior_strength) > 0:
            bayes = (n_rated * (local_mean or 0.0) + prior_strength * prior) / (n_rated + prior_strength)
        lower, upper = wilson_interval(yes, denom) if denom else (None, None)
        rows.append({
            "product_id": int(product_id), "review_count": review_count,
            "rated_review_count": n_rated, "recommendation_labeled_count": denom,
            "recommended_count": yes, "not_recommended_count": no,
            "recommendation_ratio": yes / denom if denom else None,
            "recommendation_wilson_lower": lower, "recommendation_wilson_upper": upper,
            "mean_review_rate": local_mean, "bayesian_average_rate": bayes,
            "bayesian_prior_mean": prior, "bayesian_prior_strength": prior_strength,
        })
    return pd.DataFrame(rows)
