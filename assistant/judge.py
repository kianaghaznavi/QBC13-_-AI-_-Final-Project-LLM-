"""Structured LLM judge. Network API use is optional; errors are explicit."""
import json, os, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
JUDGE_MODEL='openai/gpt-4o-mini'
def _call(prompt, payload):
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv(); key=os.getenv('QBC13_API_KEY')
    if not key: raise RuntimeError('QBC13_API_KEY missing')
    client=OpenAI(base_url='https://193.93.169.12/v1',api_key=key,timeout=90,max_retries=0)
    last=None
    for attempt in range(2):
        try:
            r=client.chat.completions.create(model=JUDGE_MODEL,temperature=0,messages=[{'role':'system','content':prompt},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}],response_format={'type':'json_object'})
            return json.loads(r.choices[0].message.content)
        except Exception as exc:
            last=exc
            if attempt==0: time.sleep(1)
    raise RuntimeError(type(last).__name__ if last else 'APIError')
def judge_grounding(question, answer, evidence):
    prompt=(ROOT/'prompts'/'grounding_v1.txt').read_text(encoding='utf-8')
    try:
        result=_call(prompt,{'question':question,'answer':answer,'evidence':[e.__dict__ if hasattr(e,'__dict__') else e for e in evidence]})
        if not isinstance(result.get('claims'),list) or 'grounding_score' not in result: raise ValueError('invalid judge schema')
        return result
    except Exception as exc:return {'claims':[],'grounding_score':None,'explanation':'Judge unavailable or invalid output','error_type':type(exc).__name__,'real_api':False}
def judge_relevance(question, answer):
    prompt=(ROOT/'prompts'/'relevance_v1.txt').read_text(encoding='utf-8')
    try:
        result=_call(prompt,{'question':question,'answer':answer})
        if 'relevance_score' not in result: raise ValueError('invalid judge schema')
        return result
    except Exception as exc:return {'relevance_score':None,'explanation':'Judge unavailable or invalid output','error_type':type(exc).__name__,'real_api':False}
