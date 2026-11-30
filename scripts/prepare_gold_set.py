"""Build a gold candidate set and verify every evidence link against source rows."""
import csv, json, re, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import pandas as pd
from assistant.data import load_data

_,comments,_,_=load_data(write=False)
comments=comments[comments.product_id.isin(pd.read_parquet(ROOT/'fixtures/products_mini.parquet').id)]
comments=comments.drop_duplicates('id').sort_values('id')
source=comments.set_index('id')
def review_text(row):
    title_value=row['title'] if isinstance(row,pd.Series) else row.title
    body_value=row['body'] if isinstance(row,pd.Series) else row.body
    title='' if pd.isna(title_value) else str(title_value)
    body='' if pd.isna(body_value) else str(body_value)
    return (title+' '+body).strip()
rows=[]
for i,r in enumerate(comments[comments.text.str.len()>0].head(30).itertuples(),1):
    text=review_text(r)
    rows.append({'question_id':f'QA{i:02d}','question':f'در متن نظر {int(r.id)} چه تجربه‌ای ثبت شده است؟','task_type':'qa','product_ids':str(int(r.product_id)),'difficulty':'easy','expected_answer_or_criteria':'پاسخ باید بازگویی مستقیم شواهد پیوست‌شده و ارجاع به شناسه همین نظر باشد.','relevant_review_ids':str(int(r.id)),'evidence_text':text,'validation_status':'evidence_verified'})
products=pd.read_parquet(ROOT/'fixtures/products_mini.parquet').set_index('id')
eligible=comments[comments.text.str.len()>0].reset_index(drop=True)
for i in range(10):
    a=eligible.iloc[30+i]; b=eligible.iloc[40+i]
    rows.append({'question_id':f'C{i+1:02d}','question':f'نظرهای {int(a.id)} و {int(b.id)} دربارهٔ {products.loc[a.product_id,"title_fa"]} و {products.loc[b.product_id,"title_fa"]} چه تفاوتی نشان می‌دهند؟','task_type':'compare','product_ids':f'{int(a.product_id)}|{int(b.product_id)}','difficulty':'medium','expected_answer_or_criteria':'مقایسه باید هر نکته را به شناسه نظر و محصول مربوط پیوند دهد و تفاوت را فقط از شواهد استخراج کند.','relevant_review_ids':f'{int(a.id)}|{int(b.id)}','evidence_text':review_text(a)+' || '+review_text(b),'validation_status':'evidence_verified'})
# These questions ask only whether the exact cited review states a purchase date.
date_pattern=re.compile(r'\b(?:19|20)\d{2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b')
digit_translation=str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩','01234567890123456789')
for row in rows[:5]:
    assert not date_pattern.search(row['evidence_text'].translate(digit_translation))
    row['question']=f'آیا متن نظر {row["relevant_review_ids"]} تاریخ دقیق خرید را ذکر می‌کند؟'
    row['expected_answer_or_criteria']='خیر؛ در متن همین نظر تاریخ دقیق خرید دیده نمی‌شود. این ادعا فقط دربارهٔ شاهد پیوست‌شده است.'
    row['difficulty']='unanswerable_within_cited_evidence'
    row['validation_status']='evidence_verified_unanswerable_within_cited_review'

# Ensure IDs/products align and exported excerpts exactly match normalized source text.
for row in rows:
    ids=[int(x) for x in row['relevant_review_ids'].split('|')]
    pids=[int(x) for x in row['product_ids'].split('|')]
    assert len(ids)==len(pids)
    excerpts=[]
    for cid,pid in zip(ids,pids):
        item=source.loc[cid]
        assert int(item.product_id)==pid
        excerpts.append(review_text(item))
    expected=' || '.join(excerpts) if len(excerpts)>1 else excerpts[0]
    assert row['evidence_text']==expected

out=ROOT/'eval'/'qa_gold.csv'
with out.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
sheet=ROOT/'eval'/'human_review_sheet.csv'
with sheet.open('w',encoding='utf-8-sig',newline='') as f:
    fields=['question_id','question','product_ids','relevant_review_ids','evidence_text','expected_answer_or_criteria','validation_status']
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows([{k:r[k] for k in fields} for r in rows])
print(json.dumps({'qa':sum(r['task_type']=='qa' for r in rows),'compare':sum(r['task_type']=='compare' for r in rows),'unanswerable_within_cited_review':5,'evidence_links_verified':len(rows),'semantic_human_review':'still recommended'},ensure_ascii=False))
