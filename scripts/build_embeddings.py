"""Bounded, resumable real embedding artifact build (max 1000 by default)."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assistant.data import load_data
from assistant.embedder import Embedder,MODEL

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=500);ap.add_argument('--batch',type=int,default=64);a=ap.parse_args()
    products,comments,_,_=load_data(); ranked=comments[comments.product_id.isin(products.id)].groupby('product_id').size().sort_values(ascending=False).index
    order={int(pid):i for i,pid in enumerate(ranked)}; comments=comments.assign(_rank=comments.product_id.map(order)).sort_values(['_rank','id']).drop_duplicates('id').head(min(a.limit,1000)).reset_index(drop=True)
    products=products.sort_values('id').head(min(100,a.limit)).reset_index(drop=True)
    out=ROOT/'embeddings'/'artifacts';out.mkdir(parents=True,exist_ok=True); embedder=Embedder(batch_size=a.batch)
    for name,df,textcol,idcol in [('reviews',comments,'text','id'),('products',products,'title_fa','id')]:
        # Checkpoint is rewritten per batch; rows are deterministic for a given source file and limit.
        texts=df[textcol].fillna('').astype(str).tolist(); parts=[]
        for start in range(0,len(texts),a.batch):
            parts.append(embedder.embed(texts[start:start+a.batch])); np.save(out/f'{name}_checkpoint.npy',np.concatenate(parts))
            pd.DataFrame({idcol:df[idcol].iloc[:sum(len(x) for x in parts)].tolist()}).to_csv(out/f'{name}_ids.csv',index=False)
        np.save(out/f'{name}_embeddings.npy',np.concatenate(parts) if parts else np.empty((0,0),np.float32))
    meta={'model':MODEL,'reviews':len(comments),'products':len(products),'dimensions':int(parts[0].shape[1]) if parts else None,'stats':embedder.stats,'real_api':True,'bounded_limit':a.limit}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    with (out/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(meta)+'\n')
if __name__=='__main__': main()
