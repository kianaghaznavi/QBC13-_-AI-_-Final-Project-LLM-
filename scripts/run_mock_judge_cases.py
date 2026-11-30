"""Five explicitly mocked schema/decision cases; no real judge API evaluation."""
import json,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assistant import judge
cases=[
 {'name':'supported claim','question':'کیفیت چطور بود؟','answer':'خوب بود [c:1]','evidence':[{'comment_id':1,'text':'کیفیت خوب است'}],'claims':[{'claim':'کیفیت خوب بود','supporting_evidence_ids':[1],'judgment':'supported'}],'grounding_score':1},
 {'name':'unsupported claim','question':'باتری چطور بود؟','answer':'باتری عالی است [c:1]','evidence':[{'comment_id':1,'text':'قیمت مناسب است'}],'claims':[{'claim':'باتری عالی است','supporting_evidence_ids':[],'judgment':'unsupported'}],'grounding_score':0},
 {'name':'fabricated citation','question':'نظر؟','answer':'عالی [c:999]','evidence':[{'comment_id':1,'text':'نظر'}],'claims':[{'claim':'عالی','supporting_evidence_ids':[999],'judgment':'fabricated_citation'}],'grounding_score':0},
 {'name':'irrelevant answer','question':'باتری؟','answer':'پایتخت ایران تهران است.','evidence':[],'claims':[],'grounding_score':None,'relevance_score':0},
 {'name':'appropriate abstention','question':'تاریخ دقیق خرید؟','answer':'شواهد کافی نیست.','evidence':[],'claims':[],'grounding_score':None,'relevance_score':1}]
outputs=[]
for c in cases:
    payload={'claims':c['claims'],'grounding_score':c['grounding_score'],'relevance_score':c.get('relevance_score'),'explanation':'mocked expected-case output','mocked':True,'real_api':False}
    with patch.object(judge,'_call',return_value=payload): got=judge.judge_grounding(c['question'],c['answer'],c['evidence'])
    outputs.append({'case':c['name'],'result':got,'mocked':True,'real_api':False})
(ROOT/'eval/results/judge_mock_cases.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'cases':len(outputs),'all_mocked':all(x['mocked'] for x in outputs),'real_api_calls':0},ensure_ascii=False))
