"""Write explicitly empty logger aggregates when no team CallLogger exists."""
from pathlib import Path
import pandas as pd,json
ROOT=Path(__file__).resolve().parents[1]; out=ROOT/'eval/results';out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(columns=['group_type','group','p50_latency_s','p95_latency_s','requests','input_tokens','output_tokens','cache_hits','error_rate','cost']).to_csv(out/'latency_aggregate.csv',index=False)
note={'status':'blocked_no_call_logger','requests_observed':0,'input_tokens':None,'output_tokens':None,'cache_hits':None,'error_rate':None,'cold_warm':'not run: QBC13_API_KEY missing; no real embeddings to measure','cost':'unavailable; verified pricing source not available'}
(out/'latency_status.json').write_text(json.dumps(note,indent=2),encoding='utf-8')
