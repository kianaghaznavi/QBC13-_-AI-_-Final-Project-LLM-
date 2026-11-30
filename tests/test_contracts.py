import json
from pathlib import Path
import numpy as np, pandas as pd
from types import SimpleNamespace
from assistant.schemas import ProductCard,ReviewHit,ModuleResult,validate_citations
from assistant.citations import validate_citations as inspect_citations
from assistant.fake_embedder import FakeEmbedder
from assistant.review_index import ReviewIndex
from assistant.statistics import wilson_interval, wilson_lower_bound, product_review_statistics
from assistant.rerank import rerank
from assistant.search import configure_search,search_products,_rrf,resolve_products
ROOT=Path(__file__).resolve().parents[1]
def test_module_result_citations_filter_evidence_ids():
    ev=[ReviewHit(1,7,'x'),ReviewHit(2,7,'y')]
    r=ModuleResult('qa','نکته [c:1]',ev,[1,2,3]); assert r.evidence_ids==[1]
def test_fake_embedder_is_deterministic_and_marked_dev_only():
    e=FakeEmbedder(); assert e.development_only and np.array_equal(e.embed(['x']),e.embed(['x']))
def test_route_examples_cover_all_intents():
    routes=json.loads((ROOT/'fixtures/route_examples.json').read_text(encoding='utf-8'))
    assert {r['intent'] for r in routes}=={'search','qa','compare','analytics','out_of_scope','clarify'}
def test_review_index_never_crosses_product_boundary():
    df=pd.DataFrame([{'id':1,'product_id':10,'text':'alpha','rate':4,'recommendation_status':'recommended'}, {'id':2,'product_id':20,'text':'beta','rate':5,'recommendation_status':'recommended'}])
    e=FakeEmbedder(); ix=ReviewIndex(df,e.embed(df.text.tolist()),e)
    assert all(h.product_id==10 for h in ix.search('alpha',10,8))
    assert ix.search('x',999)==[] and ix.search('',10)==[]
    assert all(h.product_id==20 for h in ix.search('beta',20,8))
    assert len(ix.search('alpha',10,1))<=1
    assert all(h.product_id==10 for h in ix.search_mmr('alpha',10,8))
    try: ix.search_mmr('alpha',10,lambda_mult=1.1)
    except ValueError: pass
    else: raise AssertionError('invalid MMR lambda accepted')

def test_wilson_interval_is_bounded_and_monotone_at_extremes():
    lo,hi=wilson_interval(5,10)
    assert 0 < lo < .5 < hi < 1
    assert wilson_lower_bound(10,10) < 1 and wilson_lower_bound(0,10) >= 0
    try: wilson_interval(11,10)
    except ValueError: pass
    else: raise AssertionError('invalid binomial counts accepted')

def test_rerank_adapter_is_stable_and_requires_external_scorer():
    rows=[{'id':1,'score':.2},{'id':2,'score':.8},{'id':3,'score':.8}]
    assert [r['id'] for r in rerank(rows,lambda r:r['score'])]==[2,3,1]
    assert rerank(rows,lambda r:r['score'],top_k=1)==[rows[1]]
def test_minimal_product_and_review_records_have_unique_ids():
    p=pd.DataFrame([{'id':1},{'id':2}]); c=pd.DataFrame([{'id':11,'product_id':1},{'id':12,'product_id':2}])
    assert p.id.is_unique and c.id.is_unique and c.product_id.isin(p.id).all()

def test_bayesian_ranking_and_price_filter():
    cards=pd.DataFrame([
      {'product_id':1,'title_fa':'الف','category':'گوشی','category2':'','sub_category':'','brand':'الف','price':100,'rate':100,'rate_cnt':1,'n_comments':0,'rec_ratio':.5,'avg_comment_rate':None,'top_pros':[],'top_cons':[]},
      {'product_id':2,'title_fa':'ب','category':'گوشی','category2':'','sub_category':'','brand':'ب','price':90,'rate':95,'rate_cnt':1000,'n_comments':0,'rec_ratio':.5,'avg_comment_rate':None,'top_pros':[],'top_cons':[]},
      {'product_id':3,'title_fa':'ج','category':'گوشی','category2':'','sub_category':'','brand':'ج','price':1000,'rate':70,'rate_cnt':100,'n_comments':0,'rec_ratio':.5,'avg_comment_rate':None,'top_pros':[],'top_cons':[]},
    ])
    configure_search(cards)
    result=search_products(SimpleNamespace(data_filters={'max_price':100},semantic_query=''),k=5)
    assert result.products[0]==2 and 3 not in result.products

def test_search_filters_compose_and_are_inclusive():
    cards=pd.DataFrame([
      {'product_id':1,'title_fa':'one','category':'phone','brand':'A','price':100,'rate':80,'rate_cnt':10,'rec_ratio':.5},
      {'product_id':2,'title_fa':'two','category':'phone','brand':'B','price':100,'rate':90,'rate_cnt':10,'rec_ratio':.5},
      {'product_id':3,'title_fa':'three','category':'tablet','brand':'A','price':99,'rate':90,'rate_cnt':10,'rec_ratio':.5},
    ])
    configure_search(cards)
    route=SimpleNamespace(data_filters={'min_price':100,'max_price':100,'brand':'A','category':'phone'},semantic_query='')
    assert search_products(route).products==[1]
    route.data_filters={'brand':'absent'}
    assert search_products(route).products==[]

def test_citation_validation_rejects_uncited_unknown_and_unrequested_ids():
    evidence=[ReviewHit(1,7,'one'),ReviewHit(2,7,'two')]
    assert validate_citations('Claim [c:1] [c:99] [c:no]',evidence)==[1]
    assert validate_citations('Claim [c:1] [c:2]',evidence,[2])==[2]
    result=ModuleResult('qa','No citation',evidence,[1,2])
    assert result.evidence_ids==[]

def test_deterministic_citation_audit_handles_malformed_missing_unknown_and_duplicates():
    malformed=inspect_citations('Claim [c:14323504 evidence]',[14323504])
    assert malformed['malformed_markers']==['[c:14323504 evidence]'] and malformed['marker_present']
    assert inspect_citations('No marker here',[1])['missing_citations'] is True
    audit=inspect_citations('A [c:1] B [c:99] C [c:1]',[1])
    assert audit['valid_ids']==[1] and audit['unsupported_ids']==[99]
    assert audit['duplicate_ids']==[1] and not audit['canonical_coverage']
    assert inspect_citations('A [c:1]',[1])['canonical_coverage'] is True
    duplicate_only=inspect_citations('A [c:1] then [c:1]',[1])
    assert duplicate_only['duplicate_ids']==[1] and duplicate_only['canonical_coverage']

def test_embedder_mock_cache_normalization_and_usage(tmp_path):
    from assistant.embedder import Embedder
    class FakeEmbeddingAPI:
        def create(self,model,input):
            return SimpleNamespace(data=[SimpleNamespace(embedding=[3.0,4.0]) for _ in input],usage=SimpleNamespace(prompt_tokens=2))
    client=SimpleNamespace(embeddings=FakeEmbeddingAPI())
    e=Embedder(client=client,cache_dir=tmp_path)
    a=e.embed(['x','x']); b=e.embed(['x','x'])
    assert a.shape==(2,2) and np.allclose(np.linalg.norm(a,axis=1),1)
    assert np.array_equal(a,b) and e.stats['requests']==1 and e.stats['cache_hits']==2 and e.stats['prompt_tokens']==2

def test_product_statistics_use_decisive_label_denominator_and_keep_zero_review_products():
    products=pd.DataFrame({'id':[1,2,3]})
    reviews=pd.DataFrame([
      {'product_id':1,'recommendation_status':'recommended','rate':80},
      {'product_id':1,'recommendation_status':'not_recommended','rate':40},
      {'product_id':1,'recommendation_status':'no_idea','rate':None},
      {'product_id':1,'recommendation_status':None,'rate':None},
      {'product_id':999,'recommendation_status':'recommended','rate':1000},
    ])
    stats=product_review_statistics(products,reviews).set_index('product_id')
    assert stats.loc[1,'review_count']==4
    assert stats.loc[1,'recommendation_labeled_count']==2
    assert stats.loc[1,'recommendation_ratio']==.5
    assert stats.loc[1,'recommendation_wilson_lower']>0
    assert stats.loc[2,'review_count']==0 and pd.isna(stats.loc[2,'recommendation_ratio'])
    assert stats.loc[2,'review_count']==0 and stats.loc[2,'bayesian_average_rate']==60

def test_product_resolution_rrf_and_metadata_filters_are_deterministic():
    cards=pd.DataFrame([
      {'product_id':1,'title_fa':'alpha phone','category':'phone','brand':'A','price':100,'rate':80,'rate_cnt':10,'rec_ratio':.5},
      {'product_id':2,'title_fa':'alpha tablet','category':'tablet','brand':'A','price':200,'rate':90,'rate_cnt':20,'rec_ratio':.6},
      {'product_id':3,'title_fa':'beta phone','category':'phone','brand':'B','price':100,'rate':70,'rate_cnt':5,'rec_ratio':.4},
    ])
    configure_search(cards)
    assert resolve_products(['alpha phone',''])==[1,None]
    fused=_rrf(np.array([1.,0.]),np.array([0.,1.]))
    assert np.allclose(fused,[1/61+1/62,1/62+1/61])
    route=SimpleNamespace(data_filters={'brand':'A','category':'phone','min_price':100,'max_price':100},semantic_query='alpha phone')
    result=search_products(route,k=5)
    assert result.products==[1] and result.meta['candidate_count']==1
    assert search_products(route,k=0).products==[]

def test_review_index_empty_unknown_and_invalid_embedding_positions():
    df=pd.DataFrame([{'id':1,'product_id':10,'text':'alpha','rate':None,'recommendation_status':None}])
    e=FakeEmbedder(); ix=ReviewIndex(df,e.embed(['alpha']),e)
    assert ix.search('alpha',10,k=8)[0].comment_id==1
    assert ix.search('alpha',999,k=8)==[]
    assert ix.search('',10,k=8)==[]
    assert ix.search('alpha',10,k=0)==[]
    try: ReviewIndex(df,e.embed(['alpha','extra']),e)
    except ValueError: pass
    else: raise AssertionError('embedding/ID mismatch accepted')
