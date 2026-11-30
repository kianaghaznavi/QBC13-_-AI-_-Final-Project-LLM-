import numpy as np
import pandas as pd
from assistant.schemas import ReviewHit

class ReviewIndex:
    def __init__(self, reviews, embeddings, embedder):
        self.reviews=reviews.reset_index(drop=True).drop_duplicates('id').reset_index(drop=True)
        self.embeddings=np.asarray(embeddings,dtype=np.float32); self.embedder=embedder
        if self.embeddings.ndim != 2 or not np.isfinite(self.embeddings).all():
            raise ValueError('embeddings must be a finite 2D matrix')
        if len(self.reviews)!=len(self.embeddings): raise ValueError('review and embedding counts differ')
        norms=np.linalg.norm(self.embeddings,axis=1,keepdims=True); self.embeddings=np.divide(self.embeddings,norms,out=np.zeros_like(self.embeddings),where=norms>0)
    def search(self, query, product_id, k=8):
        if product_id is None or not str(query).strip() or k<=0: return []
        mask=self.reviews.product_id.eq(product_id).to_numpy()
        positions=np.flatnonzero(mask & (np.linalg.norm(self.embeddings,axis=1)>0))
        if not len(positions): return []
        q=np.asarray(self.embedder.embed([query])[0],dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self.embeddings.shape[1] or not np.isfinite(q).all():
            raise ValueError('query embedding shape or values are invalid')
        norm=np.linalg.norm(q)
        if not norm:return []
        scores=self.embeddings[positions]@(q/norm); order=np.argsort(-scores)[:k]; result=[]
        for ix in order:
            row=self.reviews.iloc[positions[ix]]
            rate=pd.to_numeric(row.get('rate'),errors='coerce')
            result.append(ReviewHit(int(row.id),int(row.product_id),str(row.get('text','')),float(scores[ix]),None if pd.isna(rate) else float(rate),row.get('recommendation_status')))
        return result

    def search_mmr(self, query, product_id, k=8, lambda_mult=0.7, candidate_k=None):
        """Return product-scoped MMR results; deterministic ties follow source order.

        This is an offline selection primitive, not a measured retrieval gain.
        """
        if not 0 <= lambda_mult <= 1:
            raise ValueError('lambda_mult must be in [0, 1]')
        pool = self.search(query, product_id, max(k, candidate_k or k))
        if not pool or k <= 0:
            return []
        positions = {int(row.id): i for i, row in self.reviews.iterrows()}
        q = np.asarray(self.embedder.embed([query])[0], dtype=np.float32)
        qn = np.linalg.norm(q)
        if not qn:
            return []
        q = q / qn
        remaining = [h for h in pool]
        selected = []
        while remaining and len(selected) < k:
            best = None
            best_score = -float('inf')
            for hit in remaining:
                v = self.embeddings[positions[hit.comment_id]]
                relevance = float(v @ q)
                redundancy = max((float(v @ self.embeddings[positions[s.comment_id]]) for s in selected), default=0.0)
                score = lambda_mult * relevance - (1 - lambda_mult) * redundancy
                if score > best_score:
                    best, best_score = hit, score
            selected.append(best)
            remaining.remove(best)
        return selected
