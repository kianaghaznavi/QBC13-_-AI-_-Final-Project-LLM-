"""retrieval.py - Evidence Retrieval & Selection for Digikala Shopping Assistant (QBC13).

Provides:
  1. `select_evidence(hits, query, cfg)` with two comparable strategies:
       - "simple_topk"    : Baseline (top-k by raw retrieval score, no dedupe/MMR/balance)
       - "smart_evidence" : Improved (filter short/empty -> near-duplicate removal ->
                            optional buyer/likes quality prior -> question-aware sentiment
                            balancing -> MMR diversification)
  2. `HybridReviewIndex`:
       - Offline lexical hybrid (char n-gram + word TF-IDF, fast & zero-API)
       - Optional dense embeddings via OpenAI-compatible API (`openai/text-embedding-3-small`)
         with per-product disk caching, combined via Reciprocal Rank Fusion (RRF) or weighted sum.
       - Implements `.search(query, product_id, k)` and `.count(product_id)` matching `qa.py`.
  3. `compare_selection_metrics(hits, query, ...)`:
       - Quantitative before/after metrics (redundancy, diversity, duplicate rate, short rate,
         sentiment balance, buyer ratio) for the evaluation report.
"""
import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field

# =====================================================================
# 0) Contract types (uses schemas.py if present)
# =====================================================================
try:                                                           # pragma: no cover
    from schemas import ReviewHit                              # type: ignore
except Exception:                                              # noqa: BLE001
    class ReviewHit(BaseModel):
        comment_id: Any
        product_id: Any = None
        text: str = ""
        score: float = 0.0
        rate: Optional[float] = None
        recommendation_status: Optional[str] = None
        likes: int = 0
        is_buyer: Optional[bool] = None


def _construct(cls, **kw):
    try:
        return cls(**kw)
    except Exception:                                          # noqa: BLE001
        names = set(getattr(cls, "model_fields", {}) or getattr(cls, "__dataclass_fields__", {}) or [])
        return cls(**{k: v for k, v in kw.items() if k in names}) if names else cls(**kw)


def _g(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _is_nan(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _cast_id(x: Any) -> Any:
    s = str(x).strip()
    return int(s) if re.fullmatch(r"-?\d+", s) else s


# =====================================================================
# 1) Persian text normalization & similarity utilities
# =====================================================================
_AR = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "أ": "ا", "إ": "ا", "ٱ": "ا"})
_DIG = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_DIACRITICS = re.compile("[\u064b-\u065f\u0670\u0640]")
_TOK = re.compile(r"[^\W\d_]+|\d+")

_NEG_STEMS = ("ایراد", "مشکل", "ضعف", "شکایت", "معایب", "عیب", "اشکال", "خراب", "نارضایت", "ناراضی", "پشیمون", "بد")
_POS_STEMS = ("راضی", "مزایا", "قوت", "مثبت", "تعریف", "رضایت", "عالی", "خوبی")


def normalize(s: Any) -> str:
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s)).translate(_AR).translate(_DIG)
    s = _DIACRITICS.sub("", s).replace("\u200c", " ")
    return re.sub(r"\s+", " ", s).strip()


def tokens(s: Any) -> List[str]:
    return _TOK.findall(normalize(s).lower())


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def question_focus(query: str) -> str:
    """Detect whether the user asks mainly about negatives ('neg'), positives ('pos'), or overall ('both')."""
    toks = tokens(query)
    neg = any(t.startswith(s) for t in toks for s in _NEG_STEMS if s != "بد") or "بد" in toks
    pos = any(t.startswith(s) for t in toks for s in _POS_STEMS)
    if neg and not pos:
        return "neg"
    if pos and not neg:
        return "pos"
    return "both"


def polarity_of(hit: Any) -> str:
    st = str(_g(hit, "recommendation_status", "") or "").lower()
    rate = _g(hit, "rate")
    if st == "not_recommended":
        return "neg"
    if st == "recommended":
        return "pos"
    if not _is_nan(rate):
        return "neg" if float(rate) <= 2 else ("pos" if float(rate) >= 4 else "neu")
    return "neu"


# =====================================================================
# 2) Config
# =====================================================================
@dataclass
class RetrievalConfig:
    strategy: str = "smart_evidence"        # "simple_topk" | "smart_evidence"
    k_fetch: int = 24                       # candidate pool size from index
    k_final: int = 8                        # final reviews passed to LLM
    min_review_chars: int = 15              # drop very short/uninformative reviews if enough remain
    dedupe_jaccard: float = 0.85            # near-duplicate threshold
    mmr_lambda: float = 0.70                # 1.0 = pure relevance, lower = more diversity
    balance_sentiment: bool = True          # preserve both pos & neg voices (question-aware)
    buyer_boost: float = 0.05               # small score boost for verified buyers (is_buyer=True)
    likes_boost: float = 0.03               # small log-scaled boost for helpful reviews (likes > 0)


# =====================================================================
# 3) Evidence selection (Baseline vs Smart Evidence)
# =====================================================================
def _mmr(
    cands: List[Tuple[Any, float, set]],
    n: int,
    already: List[Tuple[Any, float, set]],
    lam: float,
) -> List[Tuple[Any, float, set]]:
    picks: List[Tuple[Any, float, set]] = []
    pool = list(cands)
    chosen = list(already)
    while pool and len(picks) < n:
        best, best_val = None, -1e9
        for c in pool:
            red = max((jaccard(c[2], s[2]) for s in chosen), default=0.0)
            val = lam * c[1] - (1.0 - lam) * red
            if val > best_val:
                best, best_val = c, val
        picks.append(best)
        chosen.append(best)
        pool.remove(best)
    return picks


def _diversity_stats(selected: Sequence[Any], min_chars: int = 15, dedupe_thresh: float = 0.85) -> Dict[str, Any]:
    """Compute intrinsic quality metrics on a list of selected ReviewHits."""
    n = len(selected)
    if n == 0:
        return {
            "selected": 0, "n_pos": 0, "n_neg": 0, "n_neu": 0,
            "has_both_sides": False, "mean_pairwise_jaccard": 0.0,
            "diversity": 1.0, "duplicate_pairs": 0, "short_count": 0,
            "buyer_ratio": 0.0, "mean_score": 0.0,
        }
    tok_sets = [set(tokens(_g(h, "text", ""))) for h in selected]
    pair_sims = []
    dup_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            sim = jaccard(tok_sets[i], tok_sets[j])
            pair_sims.append(sim)
            if sim >= dedupe_thresh:
                dup_pairs += 1
    mean_sim = float(np.mean(pair_sims)) if pair_sims else 0.0
    n_pos = sum(polarity_of(h) == "pos" for h in selected)
    n_neg = sum(polarity_of(h) == "neg" for h in selected)
    n_neu = n - n_pos - n_neg
    short_cnt = sum(len(normalize(_g(h, "text", ""))) < min_chars for h in selected)
    buyers = [_g(h, "is_buyer") for h in selected if _g(h, "is_buyer") is not None]
    buyer_ratio = float(np.mean([bool(b) for b in buyers])) if buyers else 0.0
    scores = [float(_g(h, "score", 0.0) or 0.0) for h in selected]
    return {
        "selected": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_neu": n_neu,
        "has_both_sides": (n_pos > 0 and n_neg > 0),
        "mean_pairwise_jaccard": round(mean_sim, 4),
        "diversity": round(1.0 - mean_sim, 4),
        "duplicate_pairs": dup_pairs,
        "short_count": short_cnt,
        "buyer_ratio": round(buyer_ratio, 4),
        "mean_score": round(float(np.mean(scores)), 4),
    }


def select_evidence(
    hits: Sequence[Any],
    query: str,
    cfg: Any = None,
    strategy: Optional[str] = None,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Select final evidence reviews from candidate `hits`.

    Compatible with both `RetrievalConfig` and `qa.QAConfig`.
    """
    if cfg is None:
        cfg = RetrievalConfig()
    strat = strategy or getattr(cfg, "retrieval_strategy", None) or getattr(cfg, "strategy", "smart_evidence")
    k_final = int(getattr(cfg, "k_final", 8))
    min_chars = int(getattr(cfg, "min_review_chars", 15))
    dedupe_j = float(getattr(cfg, "dedupe_jaccard", 0.85))
    mmr_lam = float(getattr(cfg, "mmr_lambda", 0.70))
    balance = bool(getattr(cfg, "balance_sentiment", True))
    buyer_boost = float(getattr(cfg, "buyer_boost", 0.05))
    likes_boost = float(getattr(cfg, "likes_boost", 0.03))

    focus = question_focus(query)
    info: Dict[str, Any] = {
        "strategy": strat,
        "fetched": len(hits),
        "dropped_short": 0,
        "dropped_duplicates": 0,
        "focus": focus,
    }

    cleaned = [h for h in hits if normalize(_g(h, "text", ""))]
    cleaned = sorted(cleaned, key=lambda h: -float(_g(h, "score", 0.0) or 0.0))

    # ---- Baseline: simple top-k by raw score (no filtering, no dedupe, no MMR, no balance)
    if strat == "simple_topk":
        out = cleaned[:k_final]
        info.update(_diversity_stats(out, min_chars=min_chars, dedupe_thresh=dedupe_j))
        return out, info

    # ---- Improved: smart_evidence
    long_enough = [h for h in cleaned if len(normalize(_g(h, "text", ""))) >= min_chars]
    if len(long_enough) >= min(3, len(cleaned)):
        info["dropped_short"] = len(cleaned) - len(long_enough)
        cleaned = long_enough

    kept, kept_tok = [], []
    for h in cleaned:
        t = set(tokens(_g(h, "text", "")))
        if any(jaccard(t, u) >= dedupe_j for u in kept_tok):
            info["dropped_duplicates"] += 1
            continue
        kept.append(h)
        kept_tok.append(t)

    if not kept:
        info.update(_diversity_stats([], min_chars=min_chars, dedupe_thresh=dedupe_j))
        return [], info

    raw_scores = np.array([float(_g(h, "score", 0.0) or 0.0) for h in kept], dtype=float)
    if raw_scores.max() > raw_scores.min():
        rel = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())
    else:
        rel = np.ones_like(raw_scores)

    # Small quality prior: verified buyers + helpful likes (bounded so relevance stays dominant)
    adj_scores = []
    for h, r in zip(kept, rel):
        s = float(r)
        if buyer_boost > 0 and _g(h, "is_buyer") is True:
            s += buyer_boost
        if likes_boost > 0:
            lk = int(_g(h, "likes", 0) or 0)
            if lk > 0:
                s += likes_boost * min(1.0, math.log1p(lk) / 3.0)
        adj_scores.append(s)

    cands = [(h, adj_scores[i], kept_tok[i]) for i, h in enumerate(kept)]
    k = min(k_final, len(cands))
    sel: List[Tuple[Any, float, set]] = []

    if balance and len(cands) > 2:
        neg = [c for c in cands if polarity_of(c[0]) == "neg"]
        pos = [c for c in cands if polarity_of(c[0]) == "pos"]
        if focus == "neg":
            q_neg, q_pos = math.ceil(k / 2), 0
        elif focus == "pos":
            q_neg, q_pos = 0, math.ceil(k / 2)
        else:
            q_neg, q_pos = min(2, k // 3 or 1), min(2, k // 3 or 1)
        for grp, quota in ((neg, q_neg), (pos, q_pos)):
            if quota and grp:
                sel += _mmr(grp, min(quota, len(grp)), sel, mmr_lam)

    rest = [c for c in cands if all(c is not s for s in sel)]
    sel += _mmr(rest, k - len(sel), sel, mmr_lam)
    out = [c[0] for c in sel]
    info.update(_diversity_stats(out, min_chars=min_chars, dedupe_thresh=dedupe_j))
    return out, info


# =====================================================================
# 4) HybridReviewIndex (Lexical Hybrid + Optional Dense Embeddings via API)
# =====================================================================
class HybridReviewIndex:
    """Per-product review retriever supporting:
      - mode="char"   : char n-gram hashing (baseline lexical)
      - mode="hybrid" : char n-gram TF-IDF + word TF-IDF (default offline hybrid)
      - mode="dense"  : API embeddings (`openai/text-embedding-3-small`) with disk cache
      - mode="hybrid_dense": RRF fusion of lexical hybrid + dense embeddings

    Exposes `.search(query, product_id, k=8)` and `.count(product_id)` for `QAEngine`.
    """

    def __init__(
        self,
        comments,
        id_col: str = "id",
        text_col: str = "text",
        default_mode: str = "hybrid",
        embed_client: Any = None,
        embed_model: str = "openai/text-embedding-3-small",
        embed_cache_dir: Optional[str] = None,
        max_embed_per_product: int = 200,
    ):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.comments = comments.reset_index(drop=True)
        self.id_col = id_col
        self.text_col = text_col
        self.default_mode = default_mode
        self.embed_client = embed_client
        self.embed_model = embed_model
        self.embed_cache_dir = Path(embed_cache_dir) if embed_cache_dir else None
        self.max_embed_per_product = max_embed_per_product

        self.char_vec = HashingVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), n_features=2 ** 18,
            alternate_sign=False, norm="l2", preprocessor=lambda s: normalize(s).lower(),
        )
        self.word_vec = HashingVectorizer(
            analyzer="word", ngram_range=(1, 2), n_features=2 ** 17,
            alternate_sign=False, norm="l2", token_pattern=r"(?u)[^\W\d_]+|\d+",
            preprocessor=lambda s: normalize(s).lower(),
        )
        self._by_pid = self.comments.groupby("product_id").indices
        self._char_mat: Dict[Any, Any] = {}
        self._word_mat: Dict[Any, Any] = {}
        self._dense_mat: Dict[Any, np.ndarray] = {}
        self._q_embed_cache: Dict[str, np.ndarray] = {}

    def count(self, product_id) -> int:
        return len(self._by_pid.get(product_id, []))

    def _embed_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        if self.embed_client is None:
            raise RuntimeError("embed_client is required for dense/hybrid_dense mode")
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:1500] if t else " " for t in texts[i:i + batch_size]]
            resp = self.embed_client.embeddings.create(model=self.embed_model, input=batch)
            for item in resp.data:
                vecs.append(item.embedding)
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr / norms

    def _get_dense_matrix(self, product_id, texts: List[str]) -> np.ndarray:
        if product_id in self._dense_mat:
            return self._dense_mat[product_id]
        cache_file = None
        if self.embed_cache_dir is not None:
            self.embed_cache_dir.mkdir(parents=True, exist_ok=True)
            sig = hashlib.md5(f"{self.embed_model}:{product_id}:{len(texts)}".encode()).hexdigest()[:12]
            cache_file = self.embed_cache_dir / f"emb_{product_id}_{sig}.npy"
            if cache_file.exists():
                arr = np.load(cache_file)
                if len(arr) == len(texts):
                    self._dense_mat[product_id] = arr
                    return arr
        arr = self._embed_texts(texts)
        self._dense_mat[product_id] = arr
        if cache_file is not None:
            np.save(cache_file, arr)
        return arr

    @staticmethod
    def _rrf_combine(score_lists: List[np.ndarray], k_rrf: int = 60) -> np.ndarray:
        n = len(score_lists[0])
        fused = np.zeros(n, dtype=float)
        for sc in score_lists:
            order = np.argsort(-sc)
            ranks = np.empty(n, dtype=float)
            ranks[order] = np.arange(1, n + 1)
            fused += 1.0 / (k_rrf + ranks)
        return fused

    def search(self, query: str, product_id, k: int = 8, mode: Optional[str] = None) -> List[ReviewHit]:
        rows = self._by_pid.get(product_id)
        if rows is None or len(rows) == 0:
            return []
        m = mode or self.default_mode
        texts = self.comments.iloc[rows][self.text_col].fillna("").astype(str).tolist()

        if product_id not in self._char_mat:
            self._char_mat[product_id] = self.char_vec.transform(texts)
        char_sims = (self._char_mat[product_id] @ self.char_vec.transform([str(query)]).T).toarray().ravel()

        if m == "char":
            final_scores = char_sims
        else:
            if product_id not in self._word_mat:
                self._word_mat[product_id] = self.word_vec.transform(texts)
            word_sims = (self._word_mat[product_id] @ self.word_vec.transform([str(query)]).T).toarray().ravel()
            lex_scores = 0.55 * char_sims + 0.45 * word_sims

            if m == "hybrid" or self.embed_client is None or len(texts) > self.max_embed_per_product:
                final_scores = lex_scores
            else:
                mat = self._get_dense_matrix(product_id, texts)
                q_key = normalize(query)
                if q_key not in self._q_embed_cache:
                    self._q_embed_cache[q_key] = self._embed_texts([q_key])[0]
                dense_sims = mat @ self._q_embed_cache[q_key]
                if m == "dense":
                    final_scores = dense_sims
                else:
                    # hybrid_dense: Reciprocal Rank Fusion of lexical + dense
                    final_scores = self._rrf_combine([lex_scores, dense_sims])

        order = np.argsort(-final_scores)[:k]
        out: List[ReviewHit] = []
        for j in order:
            r = self.comments.iloc[rows[j]]
            out.append(_construct(
                ReviewHit,
                comment_id=_cast_id(r[self.id_col]),
                product_id=product_id,
                text=str(r[self.text_col]),
                score=float(final_scores[j]),
                rate=None if _is_nan(r.get("rate")) else float(r.get("rate")),
                recommendation_status=None if _is_nan(r.get("recommendation_status")) else str(r.get("recommendation_status")),
                likes=0 if _is_nan(r.get("likes")) else int(r.get("likes")),
                is_buyer=None if _is_nan(r.get("is_buyer")) else bool(r.get("is_buyer")),
            ))
        return out


# =====================================================================
# 5) Before / After comparison helper (for K4 evaluation notebook)
# =====================================================================
def compare_selection_strategies(
    hits: Sequence[Any],
    query: str,
    cfg_smart: Optional[RetrievalConfig] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run both `simple_topk` (before) and `smart_evidence` (after) on the same candidate pool."""
    cfg_smart = cfg_smart or RetrievalConfig(strategy="smart_evidence")
    cfg_base = RetrievalConfig(
        strategy="simple_topk",
        k_fetch=cfg_smart.k_fetch,
        k_final=cfg_smart.k_final,
        min_review_chars=cfg_smart.min_review_chars,
        dedupe_jaccard=cfg_smart.dedupe_jaccard,
    )
    sel_base, info_base = select_evidence(hits, query, cfg_base, strategy="simple_topk")
    sel_smart, info_smart = select_evidence(hits, query, cfg_smart, strategy="smart_evidence")
    return {
        "simple_topk": {"evidence": sel_base, "info": info_base},
        "smart_evidence": {"evidence": sel_smart, "info": info_smart},
    }
