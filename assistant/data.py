"""Parquet normalization and product-card preparation."""
from pathlib import Path
import json, re, unicodedata
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "evaluation_input"
OUT = DATA / "processed"

def normalize_fa(value):
    if pd.isna(value): return ""
    s = unicodedata.normalize("NFKC", str(value)).translate(str.maketrans("ي ك", "ی ک"))
    s = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", s).replace("\u200c", " ")
    return re.sub(r"\s+", " ", s).strip()

def load_data(products_path=None, comments_path=None, write=True):
    pp = Path(products_path) if products_path else DATA / "sample_products_3k.parquet"
    cp = Path(comments_path) if comments_path else DATA / "sample_comments_50k.parquet"
    products = pd.read_parquet(pp); comments = pd.read_parquet(cp)
    products = products.drop_duplicates("id", keep="first").copy()
    comments = comments.drop_duplicates("id", keep="first").copy()
    products["title_fa"] = products.title_fa.map(normalize_fa)
    for col in ["Category1", "Category2", "sub_category", "Brand"]:
        products[col] = products[col].map(normalize_fa)
    comments["title"] = comments.title.fillna("").map(normalize_fa)
    comments["body"] = comments.body.fillna("").map(normalize_fa)
    comments["text"] = (comments.title + " " + comments.body).str.strip()
    comments["recommendation_status"] = comments.recommendation_status.map(lambda x: normalize_fa(x).lower() or None)
    matched = comments.product_id.isin(products.id)
    join = {"comment_rows": int(len(comments)), "matched_rows": int(matched.sum()), "row_coverage": float(matched.mean()),
            "unique_products_in_comments": int(comments.product_id.nunique()), "matched_unique_products": int(comments.loc[matched,"product_id"].nunique()),
            "unique_product_coverage": float(comments.loc[matched,"product_id"].nunique()/max(1,comments.product_id.nunique()))}
    rec = comments.groupby("product_id").recommendation_status.agg(
        n_labeled=lambda s: int(s.isin(["recommended","not_recommended"]).sum()),
        n_recommended=lambda s: int(s.eq("recommended").sum()))
    rec["rec_ratio"] = rec.n_recommended / rec.n_labeled.replace(0, np.nan)
    avg = comments.groupby("product_id").rate.mean().rename("avg_comment_rate")
    pros = comments.groupby("product_id").advantages.apply(lambda s: [x for x in s.dropna().map(normalize_fa) if x][:3]).rename("top_pros")
    cons = comments.groupby("product_id").disadvantages.apply(lambda s: [x for x in s.dropna().map(normalize_fa) if x][:3]).rename("top_cons")
    cards = products.rename(columns={"id":"product_id","Category1":"category","Category2":"category2","Brand":"brand","Price":"price","Rate":"rate","Rate_cnt":"rate_cnt"})
    cards = cards.join(rec[["rec_ratio"]], on="product_id").join(avg,on="product_id").join(pros,on="product_id").join(cons,on="product_id")
    cards["top_pros"] = cards.top_pros.map(lambda x: x if isinstance(x,list) else [])
    cards["top_cons"] = cards.top_cons.map(lambda x: x if isinstance(x,list) else [])
    if write:
        OUT.mkdir(parents=True, exist_ok=True); cards.to_parquet(OUT/"product_cards.parquet", index=False)
        cats=cards.category.value_counts(dropna=False).rename_axis("category").reset_index(name="products")
        stats={"products":int(len(products)),"comments":int(len(comments)),"duplicate_product_ids_removed":int(pd.read_parquet(pp,columns=["id"]).id.duplicated().sum()),
          "duplicate_comment_ids_removed":int(pd.read_parquet(cp,columns=["id"]).id.duplicated().sum()),"join":join,
          "price_observed_min_max_median": [float(products.Price.min()),float(products.Price.max()),float(products.Price.median())],
          "price_unit":"Not specified in dataset; retained as source numeric units, no currency inferred.",
          "rating_scale":"Rate observed on 0 to 100 scale; original product rate retained.",
          "recommendation_ratio":"recommended / (recommended + not_recommended); no_idea and missing excluded from denominator; null if no decisive labels.",
          "recommendation_status_counts":{str(k):int(v) for k,v in comments.recommendation_status.value_counts(dropna=False).items()}}
        (OUT/"data_stats.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")
        cats.to_csv(OUT/"category_distribution.csv",index=False,encoding="utf-8-sig")
    return products, comments, cards, join
