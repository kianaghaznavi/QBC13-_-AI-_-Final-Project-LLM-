from pathlib import Path
import json
import sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assistant.data import load_data
products,comments,cards,join=load_data()
counts=comments[comments.product_id.isin(products.id)].groupby('product_id').size().sort_values(ascending=False)
ids=counts.head(20).index
mini_products=products[products.id.isin(ids)].copy()
mini_comments=comments[comments.product_id.isin(ids)].copy()
(ROOT/'fixtures').mkdir(exist_ok=True)
mini_products.to_parquet(ROOT/'fixtures/products_mini.parquet',index=False)
mini_comments.to_parquet(ROOT/'fixtures/comments_mini.parquet',index=False)
examples=[{'intent':x,'text':t,'data_filters':{},'semantic_query':t} for x,t in [
('search','گوشی برای عکاسی'),('qa','باتری این گوشی چطور است؟'),('compare','مقایسه دو گوشی'),('analytics','آمار نظرها'),('out_of_scope','وضعیت آب و هوا'),('clarify','کدام محصول؟')]]
(ROOT/'fixtures/route_examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'fixture_products':len(mini_products),'fixture_reviews':len(mini_comments),'target_shortfall':max(0,600-len(mini_comments)),'join':join},ensure_ascii=False))
