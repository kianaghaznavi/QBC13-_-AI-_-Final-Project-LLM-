"""Bounded, key-safe QBC13 connectivity and embedding diagnostics."""
import json, os, re, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
OUT=ROOT/'eval'/'results'/'embedding_smoke.json'

def main():
    result={'real_api':True,'timeout_s':90,'max_retries':2,'models_list_ok':False,'embedding_tests':[],'chat_test':{'ok':False}}
    try:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(); key=os.getenv('QBC13_API_KEY')
        if not key:
            result['error_type']='RuntimeError'; result['error']='QBC13_API_KEY missing'
            return save(result)
        client=OpenAI(base_url='https://193.93.169.12/v1',api_key=key,timeout=90,max_retries=0)
        try:
            models=client.models.list(); ids=[str(m.id) for m in models.data]
            result.update(models_list_ok=True,models_count=len(ids),model_ids=ids)
        except Exception as e:
            result['models_error_type']=type(e).__name__
            ids=[]
        # Chat connectivity is independent from embeddings and runs even if model listing failed.
        chat_ids=[m for m in ids if 'embed' not in m.lower()]
        preferred='openai/gpt-4o-mini'
        if preferred in chat_ids: chat_ids.remove(preferred); chat_ids.insert(0,preferred)
        for model in chat_ids[:1] or ['openai/gpt-4o-mini']:
            try:
                t=time.perf_counter()
                r=client.chat.completions.create(model=model,messages=[{'role':'user','content':'Reply with OK.'}],max_tokens=5)
                result['chat_test']={'ok':True,'model':model,'latency_s':time.perf_counter()-t,'prompt_tokens':getattr(r.usage,'prompt_tokens',None),'completion_tokens':getattr(r.usage,'completion_tokens',None)}
                break
            except Exception as e:
                result['chat_test']={'ok':False,'model':model,'error_type':type(e).__name__}
                break
        embed_ids=[m for m in ids if 'embed' in m.lower()]
        candidates=['openai/text-embedding-3-small']+[m for m in embed_ids if m!='openai/text-embedding-3-small']
        for model in candidates:
            item={'model':model,'ok':False}
            for attempt in range(2):
                try:
                    t=time.perf_counter(); r=client.embeddings.create(model=model,input=['آزمون کوتاه'])
                    item.update(ok=True,latency_s=time.perf_counter()-t,dimensions=len(r.data[0].embedding),prompt_tokens=getattr(r.usage,'prompt_tokens',None),attempt=attempt+1); break
                except Exception as e:
                    item.update(error_type=type(e).__name__,attempts=attempt+1)
                    if attempt==0: time.sleep(1)
            result['embedding_tests'].append(item)
            if item['ok']: break
        result['embedding_ok']=any(x['ok'] for x in result['embedding_tests'])
        result['model']=next((x['model'] for x in result['embedding_tests'] if x['ok']),candidates[-1] if candidates else None)
    except Exception as e:
        result['error_type']=type(e).__name__
    save(result)

def save(result):
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False)); return result

if __name__=='__main__': main()
