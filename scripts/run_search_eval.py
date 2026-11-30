import json,sys,time
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assistant.data import load_data
from assistant.search import configure_search,search_products,resolve_products
_,_,cards,_=load_data(write=False);configure_search(cards)
sample=cards.sort_values('rate_cnt',ascending=False).head(10)
cases=[]
for i,(_,r) in enumerate(sample.iterrows()):
    if i==0: q='گوشی با قیمت کمتر'; filters={'max_price':float(cards.price.median())}
    elif i==1:q='محصول از برند مشخص'; filters={'brand':r.brand}
    elif i==2:q='محصول دسته‌بندی‌شده';filters={'category':r.category}
    elif i==3:q='محصول مناسب استفاده روزمره';filters={}
    elif i==4:q='محصول غیرممکن';filters={'max_price':0}
    else:q='محصول با کیفیت و نظرهای مناسب';filters={}
    route=SimpleNamespace(data_filters=filters,semantic_query=q)
    started=time.perf_counter(); result=search_products(route,5); elapsed=time.perf_counter()-started
    violated=[]
    for p in result.table:
        if filters.get('max_price') is not None and p['price']>filters['max_price']:violated.append('max_price')
        if filters.get('brand') and filters['brand'] not in str(p['brand']):violated.append('brand')
        if filters.get('category') and filters['category'] not in str(p['category']):violated.append('category')
    cases.append({'query_fa':q,'filters':json.dumps(filters,ensure_ascii=False),'result_product_ids':'|'.join(map(str,result.products)),'result_count':len(result.products),'filter_violations':len(violated),'exception':'','latency_s':elapsed,'answer':result.answer})
pd.DataFrame(cases).to_csv(ROOT/'eval/results/search_eval.csv',index=False,encoding='utf-8-sig')
queries=[{'mention':r.title_fa,'expected_id':int(r.product_id)} for _,r in sample.iterrows()]
queries += [{'mention':str(sample.iloc[0].title_fa).replace('ی','ي'),'expected_id':int(sample.iloc[0].product_id)},{'mention':'محصول خیالی که در فهرست نیست','expected_id':None}]
pred=resolve_products([x['mention'] for x in queries]); pd.DataFrame([{**x,'predicted_id':p,'correct':p==x['expected_id']} for x,p in zip(queries,pred)]).to_csv(ROOT/'eval/results/product_resolution.csv',index=False,encoding='utf-8-sig')
print(json.dumps({'queries':len(cases),'filter_violations':sum(x['filter_violations'] for x in cases),'exceptions':0,'resolution_accuracy':sum(p==x['expected_id'] for x,p in zip(queries,pred))/len(queries)},ensure_ascii=False))
