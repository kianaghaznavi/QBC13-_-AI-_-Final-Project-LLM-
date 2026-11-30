"""QBC13 embedding client with bounded retries and a persistent content cache."""
import hashlib, json, os, re, time
from pathlib import Path
import numpy as np

MODEL='openai/text-embedding-3-small'
class Embedder:
    def __init__(self, model=MODEL, cache_dir=None, client=None, call_logger=None, batch_size=64, max_retries=3, timeout=90, max_requests=None):
        self.model=model
        base_cache=Path(cache_dir or Path(__file__).resolve().parents[1]/'embeddings'/'cache')
        model_slug=re.sub(r'[^A-Za-z0-9._-]+','_',model)
        self.cache_dir=base_cache/model_slug; self.cache_dir.mkdir(parents=True,exist_ok=True)
        self.batch_size=batch_size; self.max_retries=max_retries; self.client=client; self.call_logger=call_logger
        self.max_requests=max_requests
        self.stats={'requests':0,'prompt_tokens':0,'latency_s':0.0,'cache_hits':0,'errors':0}
        if self.client is None and self.call_logger is None:
            from openai import OpenAI
            from dotenv import load_dotenv
            load_dotenv(); key=os.getenv('QBC13_API_KEY')
            if not key: raise RuntimeError('QBC13_API_KEY missing; real embeddings unavailable')
            self.client=OpenAI(base_url='https://193.93.169.12/v1',api_key=key,timeout=timeout,max_retries=0)
    def _key(self,text): return hashlib.sha256((self.model+'\0'+text).encode()).hexdigest()
    def embed(self,texts):
        texts=[str(t) for t in texts]; out=[None]*len(texts); missing={}
        for i,t in enumerate(texts):
            p=self.cache_dir/(self._key(t)+'.npy')
            if p.exists(): out[i]=np.load(p).astype(np.float32); self.stats['cache_hits']+=1
            else: missing.setdefault(t,[]).append(i)
        unique=list(missing)
        for start in range(0,len(unique),self.batch_size):
            batch=unique[start:start+self.batch_size]; begin=time.perf_counter(); error=None
            if self.max_requests is not None and self.stats['requests'] >= self.max_requests:
                raise RuntimeError(f'embedding request budget exhausted ({self.max_requests})')
            for attempt in range(self.max_retries):
                try:
                    self.stats['requests']+=1
                    # Compatible with remote src.llm_logger.embed(texts, model, task) when injected.
                    resp=(self.call_logger(batch,model=self.model,task='embedding') if self.call_logger else
                          self.client.embeddings.create(model=self.model,input=batch))
                    self.stats['latency_s']+=time.perf_counter()-begin; self.stats['prompt_tokens']+=int(getattr(getattr(resp,'usage',None),'prompt_tokens',0) or 0); error=None; break
                except Exception as exc:
                    error=exc; self.stats['errors']+=1
                    if attempt+1<self.max_retries: time.sleep(min(2**attempt,8))
            if error: raise error
            for text,item in zip(batch,resp.data):
                v=np.asarray(item.embedding,dtype=np.float32); n=np.linalg.norm(v); v=v/max(n,1e-12)
                np.save(self.cache_dir/(self._key(text)+'.npy'),v)
                for i in missing[text]:out[i]=v
        d=len(next((v for v in out if v is not None),[]))
        return np.stack(out).astype(np.float32) if out else np.empty((0,d),np.float32)
